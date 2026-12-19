//! Cheap cleanup of the entry function before it is written: unreachable
//! blocks emptied, trivial phis replaced by their single value, common
//! subexpressions merged (pure instructions along the dominator tree, wave
//! intrinsics within a block), dead instructions removed.
//!
//! The translator emits each guest instruction's per-lane expansion as is
//! (repeated lane-bit / ballot / extract sequences, operands of discarded
//! results); this pass removes the redundancy without changing what any
//! remaining instruction computes.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use super::{BinOp, Block, CastOp, FnAttrs, Module, Op, Pred, Ty, Value};

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

/// Deterministic multiplicative hasher for internal DXIL builder / optimizer
/// tables (avoids per-lookup SipHash overhead with zero external dependencies).
#[derive(Default, Clone, Copy)]
pub(in crate::gpu::dxil) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    #[inline]
    fn add_to_hash(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let chunk = u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            self.add_to_hash(chunk);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let chunk = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64;
            self.add_to_hash(chunk);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.add_to_hash(b as u64);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.add_to_hash(i as u32 as u64);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add_to_hash(i as u64);
    }
}

pub(in crate::gpu::dxil) type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub(in crate::gpu::dxil) type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;

impl Op {
    /// Calls `f` on every value operand.
    pub(super) fn for_each_operand(&self, mut f: impl FnMut(Value)) {
        match self {
            Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) | Op::Store(a, b, _) | Op::AtomicRmw(_, a, b) => {
                f(*a);
                f(*b)
            }
            Op::Cast(_, v, _) | Op::Extract(v, _) | Op::Load(v, _) | Op::Alloca(_, v, _) | Op::CondBr(v, ..) => f(*v),
            Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
                f(*a);
                f(*b);
                f(*c)
            }
            Op::Call(_, args) => args.iter().copied().for_each(f),
            Op::Phi(inc) => inc.iter().for_each(|p| f(p.0)),
            Op::Gep(p, idx) => {
                f(*p);
                idx.iter().copied().for_each(f)
            }
            Op::Switch(v, _, cases) => {
                f(*v);
                cases.iter().for_each(|c| f(c.0))
            }
            Op::Br(_) | Op::Ret | Op::Unreachable => {}
        }
    }

    /// Rewrites every value operand through `f`.
    pub(super) fn map_operands(&mut self, mut f: impl FnMut(Value) -> Value) {
        match self {
            Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) | Op::Store(a, b, _) | Op::AtomicRmw(_, a, b) => {
                *a = f(*a);
                *b = f(*b)
            }
            Op::Cast(_, v, _) | Op::Extract(v, _) | Op::Load(v, _) | Op::Alloca(_, v, _) | Op::CondBr(v, ..) => *v = f(*v),
            Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
                *a = f(*a);
                *b = f(*b);
                *c = f(*c)
            }
            Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
            Op::Phi(inc) => inc.iter_mut().for_each(|p| p.0 = f(p.0)),
            Op::Gep(p, idx) => {
                *p = f(*p);
                idx.iter_mut().for_each(|v| *v = f(*v))
            }
            Op::Switch(v, _, cases) => {
                *v = f(*v);
                cases.iter_mut().for_each(|c| c.0 = f(c.0))
            }
            Op::Br(_) | Op::Ret | Op::Unreachable => {}
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Tests can compare emitted code with the guarded-select fold disabled.
    pub(crate) static NO_SELECT_FOLD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tests can compare emitted code with V2 optimizer passes disabled without mutating process env.
    static NO_OPT_V2: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Parses `UCL_DXIL_OPT_V2`: enabled by default, disabled only when explicitly set to `"0"`.
fn parse_opt_v2_env(val: Option<&str>) -> bool {
    val.map_or(true, |v| v.trim() != "0")
}

/// Returns `true` if the 32-bit pattern `bits` can be represented as an `f32` constant
/// without risking NaN payload canonicalization or subnormal flushing (`±0.0`, normal
/// finite floats, and `±Inf`).
fn is_safe_i32_to_f32_bits(bits: u32) -> bool {
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    (exp != 0 && exp != 0xFF) || mant == 0
}

/// Whether block `a` dominates block `b` according to the immediate-dominator table `idom`.
fn dominates(idom: &[Option<usize>], a: usize, mut b: usize) -> bool {
    loop {
        if b == a {
            return true;
        }
        match idom[b] {
            Some(p) if p != b => b = p,
            _ => return false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BufferLoadClass {
    /// Cannot prove immutability or non-coherency (`IsGloballyCoherent`, `IsROV`, or
    /// unannotated / dynamic handle). Never CSE or coalesce.
    Volatile,
    /// Read-only CBV/SRV (`!IsUAV && !IsROV && !IsGloballyCoherent`).
    ReadOnly,
    /// Ordinary non-coherent, non-ROV UAV (`IsUAV && !IsROV && !IsGloballyCoherent`).
    Uav,
}

/// How an instruction may be merged with an identical one.
#[derive(PartialEq)]
enum Cse {
    No,
    /// pure: any dominating copy will do
    Dom,
    /// wave/quad/handle/non-const-GEP: same result only under the same active lanes (same block)
    Block,
}

/// Conservative `f32` interval facts derived from pure SSA definitions (FTZ-safe: subnormals
/// flush to sign-preserved `±0.0` under default D3D12 SM 6.6 float mode).
/// `no_nan` guarantees the value is never NaN; `no_neg_zero` guarantees the value never has
/// bit pattern `0x8000_0000` (`-0.0`) or a negative subnormal that flushes to `-0.0`.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::dxil) struct FloatRange {
    pub lo: f32,
    pub hi: f32,
    pub no_nan: bool,
    pub no_neg_zero: bool,
}

impl FloatRange {
    pub const fn unknown() -> Self {
        Self { lo: f32::NEG_INFINITY, hi: f32::INFINITY, no_nan: false, no_neg_zero: false }
    }
    pub fn is_finite(self) -> bool {
        self.no_nan && self.lo.is_finite() && self.hi.is_finite()
    }
    pub fn is_nonzero(self) -> bool {
        // Require normal thresholds so f32 subnormals (which flush to ±0.0 under FTZ) are not
        // treated as non-zero.
        self.no_nan && (self.lo >= f32::MIN_POSITIVE || self.hi <= -f32::MIN_POSITIVE)
    }
    pub fn is_finite_nonzero(self) -> bool {
        self.is_finite() && self.is_nonzero()
    }
    pub fn is_pos_finite(self) -> bool {
        self.is_finite() && self.lo >= f32::MIN_POSITIVE
    }
    pub fn is_nonneg_finite(self) -> bool {
        self.is_finite() && self.lo >= 0.0 && self.no_neg_zero
    }
}

/// GVN/CSE lookup key. Carries an explicit `non_uniform_handle` partition bit so
/// `UNIFORM_INDEX` and `NON_UNIFORM_INDEX` resource handles (and their annotations)
/// can never alias in GVN tables.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CseKey {
    op: Op,
    ty: Ty,
    non_uniform_handle: bool,
}

impl Module {
    fn wave_call(&self, f: u32) -> bool {
        let n = &self.funcs[f as usize].name;
        n.starts_with("dx.op.wave") || n.starts_with("dx.op.quad")
    }

    /// Whether `v` is a `NON_UNIFORM_INDEX` resource handle (`createHandleFromBinding` /
    /// `createHandleFromHeap` with `nonUniformIndex != false`, or an `annotateHandle`
    /// wrapping one).
    fn handle_is_nonuniform(&self, v: Value) -> bool {
        self.handle_is_nonuniform_depth(v, 4)
    }

    fn handle_is_nonuniform_depth(&self, v: Value, depth: u8) -> bool {
        if depth == 0 {
            return false;
        }
        let Value::Inst(i) = v else { return false };
        match &self.insts[i as usize].op {
            Op::Call(f, args) => match self.funcs[*f as usize].name.as_str() {
                "dx.op.createHandleFromBinding" | "dx.op.createHandleFromHeap" => {
                    args.get(3).and_then(|&a| self.const_u64(a)) != Some(0)
                }
                "dx.op.annotateHandle" => {
                    args.get(1).is_some_and(|&h| self.handle_is_nonuniform_depth(h, depth - 1))
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn op_nonuniform_handle(&self, op: &Op) -> bool {
        let Op::Call(f, args) = op else { return false };
        match self.funcs[*f as usize].name.as_str() {
            "dx.op.createHandleFromBinding" | "dx.op.createHandleFromHeap" => {
                args.get(3).and_then(|&a| self.const_u64(a)) != Some(0)
            }
            "dx.op.annotateHandle" => args.get(1).is_some_and(|&h| self.handle_is_nonuniform(h)),
            _ => false,
        }
    }

    fn is_const_global_ptr(&self, v: Value) -> bool {
        match v {
            Value::Global(g) => self.globals[g as usize].constant,
            Value::Inst(i) => match &self.insts[i as usize].op {
                Op::Gep(base, _) => self.is_const_global_ptr(*base),
                _ => false,
            },
            _ => false,
        }
    }

    fn is_local_alloca_ptr(&self, mut v: Value) -> bool {
        for _ in 0..8 {
            match v {
                Value::Inst(i) => match &self.insts[i as usize].op {
                    Op::Alloca(..) => return true,
                    Op::Gep(base, _) => v = *base,
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    /// True when a DXIL call has no memory ordering / visibility side effects and cannot
    /// change active lanes, so consecutive barriers across it remain redundant.
    fn is_barrier_transparent_call(&self, f: u32) -> bool {
        let func = &self.funcs[f as usize];
        if func.attrs == FnAttrs::ReadNone {
            return true;
        }
        let n = func.name.as_str();
        matches!(
            n,
            "dx.op.createHandleFromHeap"
                | "dx.op.createHandleFromBinding"
                | "dx.op.annotateHandle"
                | "dx.op.waveGetLaneIndex"
                | "dx.op.waveGetLaneCount"
                | "dx.op.legacyF16ToF32"
                | "dx.op.legacyF32ToF16"
        ) || n.starts_with("dx.op.cbufferLoadLegacy.")
            || n.starts_with("dx.op.loadInput.")
            || n.starts_with("dx.op.threadId.")
            || n.starts_with("dx.op.groupId.")
            || n.starts_with("dx.op.threadIdInGroup.")
            || n.starts_with("dx.op.flattenedThreadIdInGroup.")
    }

    /// Peels a redundant `bitcast(bitcast(f -> i32) -> f)` pair to recover the original `f32`
    /// SSA value before optimizer bitcast folding runs.
    fn peel_f32_value(&self, mut v: Value) -> Value {
        for _ in 0..4 {
            let Value::Inst(i) = v else { break };
            if let Op::Cast(CastOp::BitCast, inner, _) = self.insts[i as usize].op {
                if let Value::Inst(j) = inner {
                    if let Op::Cast(CastOp::BitCast, orig, _) = self.insts[j as usize].op {
                        if matches!(self.types[self.value_ty(orig).0 as usize], super::TypeDef::Float) {
                            v = orig;
                            continue;
                        }
                    }
                }
            }
            break;
        }
        v
    }

    /// True when two `f32` SSA values are guaranteed to hold identical bit patterns
    /// (same SSA value, same underlying `i32` bitcast source, or equal `f32` constant bits).
    pub(in crate::gpu::dxil) fn same_f32_value(&self, a: Value, b: Value) -> bool {
        let a = self.peel_f32_value(a);
        let b = self.peel_f32_value(b);
        if a == b {
            return true;
        }
        if let (Some(ca), Some(cb)) = (self.const_f32(a), self.const_f32(b)) {
            if ca.to_bits() == cb.to_bits() {
                return true;
            }
        }
        if let (Value::Inst(ia), Value::Inst(ib)) = (a, b) {
            if let (Op::Cast(CastOp::BitCast, sa, _), Op::Cast(CastOp::BitCast, sb, _)) =
                (&self.insts[ia as usize].op, &self.insts[ib as usize].op)
            {
                if sa == sb {
                    return true;
                }
            }
        }
        false
    }

    /// Bit-exact (IEEE-754 + D3D12 FTZ) predicate for eliding the `a == 0 || b == 0 ? +0.0` guard
    /// of RDNA2 `mul_legacy(a, b)`: true iff `fmul(a, b)` always produces identical bits (including
    /// `+0.0` vs `-0.0` sign bit, FTZ subnormals, `±Inf`, and `NaN`).
    pub(in crate::gpu::dxil) fn can_elide_mul_legacy_guard(&self, a: Value, b: Value) -> bool {
        if self.same_f32_value(a, b) {
            return true;
        }
        let ra = self.float_range_f32(a, 4);
        let rb = self.float_range_f32(b, 4);
        (ra.is_nonzero() && rb.is_nonzero())
            || (ra.is_nonneg_finite() && rb.is_nonneg_finite())
            || (ra.is_pos_finite() && rb.no_neg_zero)
            || (rb.is_pos_finite() && ra.no_neg_zero)
    }

    /// Bit-exact (IEEE-754 RNE + D3D12 FTZ) predicate for eliding the `a == 0 || b == 0 ? c` guard
    /// of RDNA2 `fma_legacy(a, b, c)`: true iff `fmad(a, b, c)` always produces identical bits
    /// (preserving `c = -0.0` whenever either `a` or `b` could flush to `±0.0`).
    pub(in crate::gpu::dxil) fn can_elide_fma_legacy_guard(&self, a: Value, b: Value, c: Value) -> bool {
        let ra = self.float_range_f32(a, 4);
        let rb = self.float_range_f32(b, 4);
        if ra.is_nonzero() && rb.is_nonzero() {
            return true;
        }
        let rc = self.float_range_f32(c, 4);
        rc.no_neg_zero
            && (self.same_f32_value(a, b)
                || ra.is_finite_nonzero()
                || rb.is_finite_nonzero()
                || (ra.is_finite() && rb.is_finite()))
    }

    /// Conservative `f32` interval analysis over pure DXIL definitions (bounded recursion, depth 4;
    /// intentionally does not propagate through `BinOp::Add`/`Sub`/`Mul`, `FMad`, or `Dot2..4`
    /// so `mul_legacy`/`fma_legacy` zero guards are never over-elided).
    pub(in crate::gpu::dxil) fn float_range_f32(&self, v: Value, depth: u8) -> FloatRange {
        let v = self.peel_f32_value(v);
        if let Some(c) = self.const_f32(v) {
            if c.is_finite() {
                return FloatRange {
                    lo: c,
                    hi: c,
                    no_nan: true,
                    // Negative subnormals flush to `-0.0` under D3D12 FTZ.
                    no_neg_zero: !c.is_sign_negative() || c <= -f32::MIN_POSITIVE,
                };
            }
            return FloatRange::unknown();
        }
        if depth == 0 {
            return FloatRange::unknown();
        }
        let Value::Inst(j) = v else { return FloatRange::unknown() };
        let d = depth - 1;
        match &self.insts[j as usize].op {
            Op::Cast(CastOp::UIToFP, inner, _) => {
                if self.int_width(self.value_ty(*inner)).is_some_and(|w| w <= 32) {
                    FloatRange { lo: 0.0, hi: 4_294_967_296.0, no_nan: true, no_neg_zero: true }
                } else {
                    FloatRange::unknown()
                }
            }
            Op::Cast(CastOp::SIToFP, inner, _) => {
                if self.int_width(self.value_ty(*inner)).is_some_and(|w| w <= 32) {
                    FloatRange { lo: -2_147_483_648.0, hi: 2_147_483_648.0, no_nan: true, no_neg_zero: true }
                } else {
                    FloatRange::unknown()
                }
            }
            Op::Select(_, t, f) => {
                let rt = self.float_range_f32(*t, d);
                let rf = self.float_range_f32(*f, d);
                if rt.no_nan && rf.no_nan {
                    FloatRange {
                        lo: rt.lo.min(rf.lo),
                        hi: rt.hi.max(rf.hi),
                        no_nan: true,
                        no_neg_zero: rt.no_neg_zero && rf.no_neg_zero,
                    }
                } else {
                    FloatRange::unknown()
                }
            }
            Op::Call(f, args) if args.len() == 2 && self.funcs[*f as usize].name == "dx.op.unary.f32" => {
                match self.const_u64(args[0]) {
                    // Saturate: D3D11.3 §3.2.4 guarantees finite `[0.0, 1.0]` (including NaN -> 0.0),
                    // but preserving `-0.0` on `Saturate(-0.0)` is permitted, so `no_neg_zero = false`.
                    Some(7) => FloatRange { lo: 0.0, hi: 1.0, no_nan: true, no_neg_zero: false },
                    // FAbs: clears sign bit (`no_neg_zero = true`); finite iff operand is finite.
                    Some(6) => {
                        let rx = self.float_range_f32(args[1], d);
                        if rx.no_nan {
                            let lo = if rx.lo >= f32::MIN_POSITIVE {
                                rx.lo
                            } else if rx.hi <= -f32::MIN_POSITIVE {
                                -rx.hi
                            } else {
                                0.0
                            };
                            FloatRange { lo, hi: rx.lo.abs().max(rx.hi.abs()), no_nan: true, no_neg_zero: true }
                        } else {
                            FloatRange::unknown()
                        }
                    }
                    _ => FloatRange::unknown(),
                }
            }
            Op::Call(f, args) if args.len() == 3 && self.funcs[*f as usize].name == "dx.op.binary.f32" => {
                match self.const_u64(args[0]) {
                    // FMax (D3D12 maxNum: returns the non-NaN operand if one is NaN).
                    Some(35) => {
                        let rx = self.float_range_f32(args[1], d);
                        let ry = self.float_range_f32(args[2], d);
                        match (rx.no_nan, ry.no_nan) {
                            (true, true) => FloatRange {
                                lo: rx.lo.max(ry.lo),
                                hi: rx.hi.max(ry.hi),
                                no_nan: true,
                                no_neg_zero: rx.lo >= f32::MIN_POSITIVE
                                    || ry.lo >= f32::MIN_POSITIVE
                                    || (rx.no_neg_zero && ry.no_neg_zero),
                            },
                            (false, true) => FloatRange { lo: ry.lo, hi: f32::INFINITY, no_nan: true, no_neg_zero: ry.lo >= f32::MIN_POSITIVE },
                            (true, false) => FloatRange { lo: rx.lo, hi: f32::INFINITY, no_nan: true, no_neg_zero: rx.lo >= f32::MIN_POSITIVE },
                            (false, false) => FloatRange::unknown(),
                        }
                    }
                    // FMin (D3D12 minNum: returns the non-NaN operand if one is NaN).
                    Some(36) => {
                        let rx = self.float_range_f32(args[1], d);
                        let ry = self.float_range_f32(args[2], d);
                        match (rx.no_nan, ry.no_nan) {
                            (true, true) => FloatRange {
                                lo: rx.lo.min(ry.lo),
                                hi: rx.hi.min(ry.hi),
                                no_nan: true,
                                no_neg_zero: rx.hi <= -f32::MIN_POSITIVE
                                    || ry.hi <= -f32::MIN_POSITIVE
                                    || (rx.no_neg_zero && ry.no_neg_zero),
                            },
                            (false, true) => FloatRange { lo: f32::NEG_INFINITY, hi: ry.hi, no_nan: true, no_neg_zero: ry.hi <= -f32::MIN_POSITIVE },
                            (true, false) => FloatRange { lo: f32::NEG_INFINITY, hi: rx.hi, no_nan: true, no_neg_zero: rx.hi <= -f32::MIN_POSITIVE },
                            (false, false) => FloatRange::unknown(),
                        }
                    }
                    _ => FloatRange::unknown(),
                }
            }
            _ => FloatRange::unknown(),
        }
    }

    fn cse_kind(&self, op: &Op) -> Cse {
        match op {
            Op::Gep(p, _) if !self.is_const_global_ptr(*p) => Cse::Block,
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => Cse::Dom,
            Op::Load(p, _) if self.is_const_global_ptr(*p) => Cse::Dom,
            Op::Phi(_) if cfg!(test) && std::env::var_os("UCL_SAMPLE_PHI_CSE").is_some() => Cse::Block,
            Op::Call(f, args) if self.funcs[*f as usize].attrs == FnAttrs::ReadNone => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.createHandleFromHeap"
                    || name == "dx.op.annotateHandle"
                    || (name == "dx.op.createHandleFromBinding" && self.op_nonuniform_handle(op))
                    || (name.starts_with("dx.op.unary.")
                        && args.first().and_then(|&a| self.const_u64(a)).is_some_and(|id| matches!(id, 83..=86)))
                {
                    Cse::Block
                } else {
                    Cse::Dom
                }
            }
            Op::Call(f, _) if self.wave_call(*f) && !self.funcs[*f as usize].name.starts_with("dx.op.waveIsFirstLane") => Cse::Block,
            _ => Cse::No,
        }
    }

    /// Conservative bitmask of bits provably `0` in an `i32` value, up to `depth` steps deep.
    pub(in crate::gpu::dxil) fn known_zero_bits_i32(&self, v: Value, depth: u8) -> u32 {
        if let Some(c) = self.const_u64(v) {
            return !(c as u32);
        }
        if depth == 0 {
            return 0;
        }
        let Value::Inst(j) = v else { return 0 };
        let d = depth - 1;
        let low_mask = |tz: u32| -> u32 {
            if tz >= 32 { !0u32 } else if tz == 0 { 0 } else { (1u32 << tz) - 1 }
        };
        match &self.insts[j as usize].op {
            Op::Bin(BinOp::And, x, y, 0) => {
                self.known_zero_bits_i32(*x, d) | self.known_zero_bits_i32(*y, d)
            }
            Op::Bin(BinOp::Or | BinOp::Xor, x, y, 0) => {
                self.known_zero_bits_i32(*x, d) & self.known_zero_bits_i32(*y, d)
            }
            Op::Bin(BinOp::Shl, x, sh, 0) => match self.const_u64(*sh) {
                Some(0) => self.known_zero_bits_i32(*x, d),
                Some(s) if s < 32 => {
                    (self.known_zero_bits_i32(*x, d) << s) | low_mask(s as u32)
                }
                _ => 0,
            },
            Op::Bin(BinOp::LShr, x, sh, 0) => match self.const_u64(*sh) {
                Some(0) => self.known_zero_bits_i32(*x, d),
                Some(s) if s < 32 => {
                    (self.known_zero_bits_i32(*x, d) >> s) | (!0u32 << (32 - s))
                }
                _ => 0,
            },
            Op::Bin(BinOp::Add | BinOp::Sub, x, y, 0) => {
                let tz = self
                    .known_zero_bits_i32(*x, d)
                    .trailing_ones()
                    .min(self.known_zero_bits_i32(*y, d).trailing_ones());
                low_mask(tz)
            }
            Op::Bin(BinOp::Mul, x, y, 0) => {
                let tz = self
                    .known_zero_bits_i32(*x, d)
                    .trailing_ones()
                    .saturating_add(self.known_zero_bits_i32(*y, d).trailing_ones());
                low_mask(tz)
            }
            Op::Select(_, t, f) => {
                self.known_zero_bits_i32(*t, d) & self.known_zero_bits_i32(*f, d)
            }
            Op::Cast(CastOp::ZExt, inner, _) => match self.int_width(self.value_ty(*inner)) {
                Some(iw) if iw < 32 => !((1u32 << iw) - 1),
                _ => 0,
            },
            Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.legacyF32ToF16" => 0xFFFF_0000,
            _ => 0,
        }
    }

    /// Conservative unsigned `[lo, hi]` value range of an `i32` value, up to `depth` steps deep.
    pub(in crate::gpu::dxil) fn unsigned_range_i32(&self, v: Value, depth: u8) -> (u32, u32) {
        if let Some(c) = self.const_u64(v) {
            let k = c as u32;
            return (k, k);
        }
        if depth == 0 {
            return (0, u32::MAX);
        }
        let Value::Inst(j) = v else { return (0, u32::MAX) };
        let d = depth - 1;
        match &self.insts[j as usize].op {
            Op::Bin(BinOp::And, x, y, 0) => {
                let (_, hx) = self.unsigned_range_i32(*x, d);
                let (_, hy) = self.unsigned_range_i32(*y, d);
                (0, hx.min(hy))
            }
            Op::Bin(BinOp::LShr, a, sh, 0) => match self.const_u64(*sh) {
                Some(s) if s < 32 => {
                    let (la, ha) = self.unsigned_range_i32(*a, d);
                    (la >> s, ha >> s)
                }
                _ => (0, u32::MAX),
            },
            Op::Bin(BinOp::Shl, a, sh, 0) => match self.const_u64(*sh) {
                Some(s) if s < 32 => {
                    let (la, ha) = self.unsigned_range_i32(*a, d);
                    if ((ha as u64) << s) <= u32::MAX as u64 {
                        (la << s, ha << s)
                    } else {
                        (0, u32::MAX)
                    }
                }
                _ => (0, u32::MAX),
            },
            Op::Bin(BinOp::Add, x, y, 0) => {
                let (lx, hx) = self.unsigned_range_i32(*x, d);
                let (ly, hy) = self.unsigned_range_i32(*y, d);
                if (hx as u64) + (hy as u64) <= u32::MAX as u64 {
                    (lx + ly, hx + hy)
                } else {
                    (0, u32::MAX)
                }
            }
            Op::Cast(CastOp::ZExt, inner, _) => match self.int_width(self.value_ty(*inner)) {
                Some(iw) if iw < 32 => (0, (1u32 << iw) - 1),
                _ => (0, u32::MAX),
            },
            Op::Select(_, t, f) => {
                let (lt, ht) = self.unsigned_range_i32(*t, d);
                let (lf, hf) = self.unsigned_range_i32(*f, d);
                (lt.min(lf), ht.max(hf))
            }
            Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.waveGetLaneIndex" => (0, 127),
            Op::Call(f, args) if args.len() == 2 && self.funcs[*f as usize].name == "dx.op.unaryBits.i32" && self.const_u64(args[0]) == Some(31) => (0, 32),
            Op::Call(f, args) if args.len() == 3 && self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                match self.const_u64(args[0]) {
                    Some(39) => {
                        let (la, ha) = self.unsigned_range_i32(args[1], d);
                        let (lb, hb) = self.unsigned_range_i32(args[2], d);
                        (la.max(lb), ha.max(hb))
                    }
                    Some(40) => {
                        let (la, ha) = self.unsigned_range_i32(args[1], d);
                        let (lb, hb) = self.unsigned_range_i32(args[2], d);
                        (la.min(lb), ha.min(hb))
                    }
                    _ => (0, u32::MAX),
                }
            }
            _ => (0, u32::MAX),
        }
    }

    /// Conservative signed `[lo, hi]` value range of an `i32` value, up to `depth` steps deep.
    fn signed_range_i32(&self, v: Value, depth: u8) -> (i32, i32) {
        if let Some(c) = self.const_u64(v) {
            let k = c as u32 as i32;
            return (k, k);
        }
        if depth == 0 {
            return (i32::MIN, i32::MAX);
        }
        let Value::Inst(j) = v else { return (i32::MIN, i32::MAX) };
        let d = depth - 1;
        match &self.insts[j as usize].op {
            Op::Bin(BinOp::And, x, y, 0) => match self.const_u64(*x).or_else(|| self.const_u64(*y)) {
                Some(m) if (m as u32) <= i32::MAX as u32 => (0, m as u32 as i32),
                _ => (i32::MIN, i32::MAX),
            },
            Op::Bin(BinOp::LShr, _, sh, 0) => match self.const_u64(*sh) {
                Some(s) if (1..32).contains(&s) => (0, (u32::MAX >> s) as i32),
                _ => (i32::MIN, i32::MAX),
            },
            Op::Bin(BinOp::AShr, _, sh, 0) => match self.const_u64(*sh) {
                Some(s) if (1..32).contains(&s) => (i32::MIN >> s, i32::MAX >> s),
                _ => (i32::MIN, i32::MAX),
            },
            Op::Cast(CastOp::ZExt, inner, _) => match self.int_width(self.value_ty(*inner)) {
                Some(iw) if iw < 32 => (0, ((1u32 << iw) - 1) as i32),
                _ => (i32::MIN, i32::MAX),
            },
            Op::Cast(CastOp::SExt, inner, _) => match self.int_width(self.value_ty(*inner)) {
                Some(iw) if (1..32).contains(&iw) => (-(1i32 << (iw - 1)), (1i32 << (iw - 1)) - 1),
                _ => (i32::MIN, i32::MAX),
            },
            Op::Select(_, t, f) => {
                let (lt, ht) = self.signed_range_i32(*t, d);
                let (lf, hf) = self.signed_range_i32(*f, d);
                (lt.min(lf), ht.max(hf))
            }
            Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.waveGetLaneIndex" => (0, 127),
            Op::Call(f, args) if args.len() == 2 && self.funcs[*f as usize].name == "dx.op.unaryBits.i32" => match self.const_u64(args[0]) {
                Some(31) => (0, 32),
                Some(32..=34) => (-1, 31),
                _ => (i32::MIN, i32::MAX),
            },
            Op::Call(f, args) if args.len() == 3 && self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                match self.const_u64(args[0]) {
                    Some(37) => {
                        let (la, ha) = self.signed_range_i32(args[1], d);
                        let (lb, hb) = self.signed_range_i32(args[2], d);
                        (la.max(lb), ha.max(hb))
                    }
                    Some(38) => {
                        let (la, ha) = self.signed_range_i32(args[1], d);
                        let (lb, hb) = self.signed_range_i32(args[2], d);
                        (la.min(lb), ha.min(hb))
                    }
                    _ => (i32::MIN, i32::MAX),
                }
            }
            _ => (i32::MIN, i32::MAX),
        }
    }

    /// Simplifies `dx.op.binary.i32` integer min/max (`IMax=37`, `IMin=38`, `UMax=39`, `UMin=40`)
    /// via operand identity, lattice absorption, and conservative `[lo, hi]` interval bounds.
    fn simplify_int_minmax(&self, op_code: u64, a: Value, b: Value) -> Option<Value> {
        let (is_signed, is_max, dual) = match op_code {
            37 => (true, true, 38u64),
            38 => (true, false, 37u64),
            39 => (false, true, 40u64),
            40 => (false, false, 39u64),
            _ => return None,
        };
        if a == b {
            return Some(a);
        }
        // Lattice idempotence & absorption: min(min(x,y), x) = min(x,y), min(max(x,y), x) = x, etc.
        for (cand, other) in [(a, b), (b, a)] {
            if let Value::Inst(j) = cand {
                if let Op::Call(f2, a2) = &self.insts[j as usize].op {
                    if a2.len() == 3 && self.funcs[*f2 as usize].name == "dx.op.binary.i32" {
                        let inner_op = self.const_u64(a2[0]);
                        if a2[1] == other || a2[2] == other {
                            if inner_op == Some(op_code) {
                                return Some(cand);
                            }
                            if inner_op == Some(dual) {
                                return Some(other);
                            }
                        }
                    }
                }
            }
        }
        if is_signed {
            let (la, ha) = self.signed_range_i32(a, 4);
            let (lb, hb) = self.signed_range_i32(b, 4);
            if is_max {
                if la >= hb {
                    return Some(a);
                }
                if lb >= ha {
                    return Some(b);
                }
            } else {
                if ha <= lb {
                    return Some(a);
                }
                if hb <= la {
                    return Some(b);
                }
            }
        } else {
            let (la, ha) = self.unsigned_range_i32(a, 4);
            let (lb, hb) = self.unsigned_range_i32(b, 4);
            if is_max {
                if la >= hb {
                    return Some(a);
                }
                if lb >= ha {
                    return Some(b);
                }
            } else {
                if ha <= lb {
                    return Some(a);
                }
                if hb <= la {
                    return Some(b);
                }
            }
        }
        None
    }

    /// Cheap algebraic & constant simplification on already-resolved operands.
    fn simplify_op(&mut self, op: &Op, ty: Ty) -> Option<Value> {
        // Keep 64-bit instructions intact so Int64Ops / Doubles shader flags stay consistent.
        if matches!(self.types[ty.0 as usize], super::TypeDef::Int(64) | super::TypeDef::Double) {
            return None;
        }
        if let Op::Call(f, args) = op {
            let fname = self.funcs[*f as usize].name.as_str();
            if args.len() == 3 && fname == "dx.op.binary.i32" {
                if let Some(op_code) = self.const_u64(args[0]) {
                    return self.simplify_int_minmax(op_code, args[1], args[2]);
                }
            } else if args.len() == 2 && fname == "dx.op.unaryBits.i32" {
                if let (Some(op_code), Some(c)) = (self.const_u64(args[0]), self.const_u64(args[1])) {
                    let x = c as u32;
                    let r = match op_code {
                        31 => Some(x.count_ones()),
                        32 => Some(if x == 0 { u32::MAX } else { x.trailing_zeros() }),
                        33 => Some(if x == 0 { u32::MAX } else { x.leading_zeros() }),
                        34 => {
                            let v = if (x as i32) < 0 { !x } else { x };
                            Some(if v == 0 { u32::MAX } else { v.leading_zeros() })
                        }
                        _ => None,
                    };
                    if let Some(r) = r {
                        return Some(self.const_int(ty, r as u64));
                    }
                }
            } else if args.len() == 2 && fname == "dx.op.unary.f32" {
                // Idempotent unary float ops: Saturate(Saturate(x)) -> Saturate(x),
                // FAbs(FAbs(x)) -> FAbs(x). (FAbs(Saturate(x)) is NOT folded because D3D11.3
                // permits Saturate(-0.0) to preserve -0.0 whereas FAbs clears the sign bit.)
                if let (Some(outer_op), Value::Inst(j)) = (self.const_u64(args[0]), args[1]) {
                    if let Op::Call(f2, a2) = &self.insts[j as usize].op {
                        if a2.len() == 2 && self.funcs[*f2 as usize].name == "dx.op.unary.f32" {
                            let inner_op = self.const_u64(a2[0]);
                            if (outer_op == 7 && inner_op == Some(7))
                                || (outer_op == 6 && inner_op == Some(6))
                            {
                                return Some(args[1]);
                            }
                        }
                    }
                }
            }
            return None;
        }
        match *op {
            Op::Select(c, t, f) => {
                if t == f {
                    return Some(t);
                }
                match self.const_u64(c) {
                    Some(1) => return Some(t),
                    Some(0) => return Some(f),
                    _ => {}
                }
                if self.int_width(ty) == Some(1) && self.const_u64(t) == Some(1) && self.const_u64(f) == Some(0) {
                    return Some(c);
                }
                // Post-opt legacy-mul guard elision: `select((a == 0 || b == 0), +0.0, a * b) -> a * b`
                // (and single-operand `select(a == 0, +0.0, a * b)`) once CFG/select folding exposes
                // bit-exact float bounds via `can_elide_mul_legacy_guard`.
                if super::super::prelude::rdna_float_enabled()
                    && self.const_f32(t).is_some_and(|z| z.to_bits() == 0)
                {
                    if let Value::Inst(pf) = f {
                        if matches!(self.types[self.insts[pf as usize].ty.0 as usize], super::TypeDef::Float) {
                            if let Op::Bin(BinOp::Mul, a, b, 0) = self.insts[pf as usize].op {
                                let is_eq_zero = |v: Value| -> Option<Value> {
                                    let Value::Inst(ci) = v else { return None };
                                    if let Op::Cmp(Pred::FOEq, x, y) = self.insts[ci as usize].op {
                                        if self.const_f32(y) == Some(0.0) {
                                            return Some(x);
                                        }
                                        if self.const_f32(x) == Some(0.0) {
                                            return Some(y);
                                        }
                                    }
                                    None
                                };
                                let can_elide = if let Some(x) = is_eq_zero(c) {
                                    if self.same_f32_value(x, a) {
                                        self.float_range_f32(a, 4).is_nonzero()
                                            || self.can_elide_mul_legacy_guard(a, b)
                                    } else if self.same_f32_value(x, b) {
                                        self.float_range_f32(b, 4).is_nonzero()
                                            || self.can_elide_mul_legacy_guard(a, b)
                                    } else {
                                        false
                                    }
                                } else if let Value::Inst(ci) = c {
                                    if let Op::Bin(BinOp::Or, l, r, 0) = self.insts[ci as usize].op {
                                        let both = match (is_eq_zero(l), is_eq_zero(r)) {
                                            (Some(x), Some(y)) => {
                                                (self.same_f32_value(x, a) && self.same_f32_value(y, b))
                                                    || (self.same_f32_value(x, b) && self.same_f32_value(y, a))
                                            }
                                            _ => false,
                                        };
                                        both && self.can_elide_mul_legacy_guard(a, b)
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                };
                                if can_elide {
                                    return Some(f);
                                }
                            }
                        }
                    }
                }
                None
            }
            Op::Bin(bop, a, b, 0) => {
                let w = self.int_width(ty)?;
                // avoid dropping 64-bit ops that keep Int64Ops shader flags consistent
                if w > 32 {
                    return None;
                }
                let mask = (1u64 << w) - 1;
                let (ca, cb) = (self.const_u64(a), self.const_u64(b));
                if let (Some(x), Some(y)) = (ca, cb) {
                    let r = match bop {
                        BinOp::Add => Some(x.wrapping_add(y)),
                        BinOp::Sub => Some(x.wrapping_sub(y)),
                        BinOp::Mul => Some(x.wrapping_mul(y)),
                        BinOp::And => Some(x & y),
                        BinOp::Or => Some(x | y),
                        BinOp::Xor => Some(x ^ y),
                        BinOp::Shl if y < w as u64 => Some(x << y),
                        BinOp::LShr if y < w as u64 => Some(x >> y),
                        BinOp::AShr if y < w as u64 => Some((((x << (64 - w)) as i64) >> (64 - w + y as u32)) as u64),
                        BinOp::UDiv if y != 0 => Some(x / y),
                        BinOp::URem if y != 0 => Some(x % y),
                        _ => None,
                    };
                    if let Some(r) = r {
                        return Some(self.const_int(ty, r & mask));
                    }
                }
                match (bop, cb) {
                    (BinOp::Add | BinOp::Sub | BinOp::Or | BinOp::Xor | BinOp::Shl | BinOp::LShr | BinOp::AShr, Some(0)) => return Some(a),
                    (BinOp::And, Some(m)) if m == mask => return Some(a),
                    (BinOp::Or, Some(m)) if m == mask => return Some(b),
                    (BinOp::And | BinOp::Mul, Some(0)) => return Some(b),
                    (BinOp::Mul, Some(1)) => return Some(a),
                    _ => {}
                }
                match (bop, ca) {
                    (BinOp::Add | BinOp::Or | BinOp::Xor, Some(0)) => return Some(b),
                    (BinOp::And, Some(m)) if m == mask => return Some(b),
                    (BinOp::Or, Some(m)) if m == mask => return Some(a),
                    (BinOp::And | BinOp::Mul | BinOp::Shl | BinOp::LShr | BinOp::AShr, Some(0)) => return Some(a),
                    (BinOp::Mul, Some(1)) => return Some(b),
                    _ => {}
                }
                if a == b {
                    match bop {
                        BinOp::And | BinOp::Or => return Some(a),
                        BinOp::Sub | BinOp::Xor => return Some(self.const_int(ty, 0)),
                        _ => {}
                    }
                }
                match bop {
                    BinOp::Add => {
                        if let Some((v, c2)) = cb.map(|m| (a, m)).or_else(|| ca.map(|m| (b, m))) {
                            if let Value::Inst(j) = v {
                                match self.insts[j as usize].op {
                                    Op::Bin(BinOp::Add, x, y, 0) => {
                                        if let Some((base, c1)) = self.const_u64(y).map(|c| (x, c)).or_else(|| self.const_u64(x).map(|c| (y, c))) {
                                            if c1.wrapping_add(c2) & mask == 0 {
                                                return Some(base);
                                            }
                                        }
                                    }
                                    Op::Bin(BinOp::Sub, x, y, 0) => {
                                        if self.const_u64(y).is_some_and(|c1| c2.wrapping_sub(c1) & mask == 0) {
                                            return Some(x);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    BinOp::Sub => {
                        if let Some(c2) = cb {
                            if let Value::Inst(j) = a {
                                if let Op::Bin(BinOp::Add, x, y, 0) = self.insts[j as usize].op {
                                    if let Some((base, c1)) = self.const_u64(y).map(|c| (x, c)).or_else(|| self.const_u64(x).map(|c| (y, c))) {
                                        if c1.wrapping_sub(c2) & mask == 0 {
                                            return Some(base);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    BinOp::Xor => {
                        for (cand, other) in [(a, b), (b, a)] {
                            if let Value::Inst(j) = cand {
                                if let Op::Bin(BinOp::Xor, x, y, 0) = self.insts[j as usize].op {
                                    if other == y {
                                        return Some(x);
                                    }
                                    if other == x {
                                        return Some(y);
                                    }
                                }
                            }
                        }
                    }
                    BinOp::And => {
                        if let Some((v, m)) = cb.map(|m| (a, m)).or_else(|| ca.map(|m| (b, m))) {
                            if w == 32 {
                                let m32 = m as u32;
                                let kz = self.known_zero_bits_i32(v, 4);
                                if (kz | m32) == u32::MAX {
                                    return Some(v);
                                }
                                if (kz & m32) == m32 {
                                    return Some(self.const_int(ty, 0));
                                }
                            }
                            if let Value::Inst(j) = v {
                                match self.insts[j as usize].op {
                                    Op::Bin(BinOp::LShr, _, sh, 0) => {
                                        if let Some(s) = self.const_u64(sh).filter(|&s| s < w as u64) {
                                            let known = mask >> s;
                                            if known & m == known {
                                                return Some(v);
                                            }
                                            if known & m == 0 {
                                                return Some(self.const_int(ty, 0));
                                            }
                                        }
                                    }
                                    Op::Bin(BinOp::Shl, _, sh, 0) => {
                                        if let Some(s) = self.const_u64(sh).filter(|&s| s < w as u64) {
                                            let known = (mask << s) & mask;
                                            if known & m == known {
                                                return Some(v);
                                            }
                                            if known & m == 0 {
                                                return Some(self.const_int(ty, 0));
                                            }
                                        }
                                    }
                                    Op::Bin(BinOp::And, x, y, 0) => {
                                        if let Some(c1) = self.const_u64(y).or_else(|| self.const_u64(x)) {
                                            if c1 & m == c1 {
                                                return Some(v);
                                            }
                                            if c1 & m == 0 {
                                                return Some(self.const_int(ty, 0));
                                            }
                                        }
                                    }
                                    Op::Bin(BinOp::Or, x, y, 0) if w == 32 => {
                                        let m32 = m as u32;
                                        let kzx = self.known_zero_bits_i32(x, 4);
                                        let kzy = self.known_zero_bits_i32(y, 4);
                                        if (kzy & m32) == m32 && (kzx | m32) == u32::MAX {
                                            return Some(x);
                                        }
                                        if (kzx & m32) == m32 && (kzy | m32) == u32::MAX {
                                            return Some(y);
                                        }
                                    }
                                    Op::Cast(CastOp::ZExt, inner, _) if self.int_width(self.value_ty(inner)) == Some(1) => {
                                        return Some(if m & 1 != 0 { v } else { self.const_int(ty, 0) });
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    BinOp::LShr if w == 32 => {
                        if let Some(s) = cb.filter(|&s| (1..32).contains(&s)) {
                            let s32 = s as u32;
                            let hi_mask = !0u32 << (32 - s32);
                            let kept_mask = !0u32 << s32;
                            if (self.known_zero_bits_i32(a, 4) & kept_mask) == kept_mask {
                                return Some(self.const_int(ty, 0));
                            }
                            if let Value::Inst(j) = a {
                                match self.insts[j as usize].op {
                                    Op::Bin(BinOp::Shl, y, sh2, 0)
                                        if self.const_u64(sh2) == Some(s)
                                            && (self.known_zero_bits_i32(y, 4) & hi_mask) == hi_mask =>
                                    {
                                        return Some(y);
                                    }
                                    Op::Bin(BinOp::Or, x, y, 0) => {
                                        for (low_side, high_side) in [(x, y), (y, x)] {
                                            if (self.known_zero_bits_i32(low_side, 4) & kept_mask) == kept_mask {
                                                if let Value::Inst(k) = high_side {
                                                    if let Op::Bin(BinOp::Shl, z, sh2, 0) = self.insts[k as usize].op {
                                                        if self.const_u64(sh2) == Some(s)
                                                            && (self.known_zero_bits_i32(z, 4) & hi_mask) == hi_mask
                                                        {
                                                            return Some(z);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    BinOp::Or => {
                        if let Some((v, m)) = cb.map(|m| (a, m)).or_else(|| ca.map(|m| (b, m))) {
                            if let Value::Inst(j) = v {
                                if let Op::Bin(BinOp::Or, x, y, 0) = self.insts[j as usize].op {
                                    if let Some(c1) = self.const_u64(y).or_else(|| self.const_u64(x)) {
                                        if c1 | m == c1 {
                                            return Some(v);
                                        }
                                        if (c1 | m) == mask {
                                            return Some(self.const_int(ty, mask));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                None
            }
            Op::Cmp(p, a, b) => {
                let at = self.value_ty(a);
                if matches!(self.types[at.0 as usize], super::TypeDef::Float) {
                    if matches!(p, Pred::FOEq | Pred::FONe) {
                        let nonz = if self.const_f32(b) == Some(0.0) {
                            self.float_range_f32(a, 4).is_nonzero()
                        } else if self.const_f32(a) == Some(0.0) {
                            self.float_range_f32(b, 4).is_nonzero()
                        } else {
                            false
                        };
                        if nonz {
                            return Some(self.const_int(ty, u64::from(p == Pred::FONe)));
                        }
                    }
                    return None;
                }
                let w = self.int_width(at)?;
                if w > 32 {
                    return None;
                }
                if let (Some(x), Some(y)) = (self.const_u64(a), self.const_u64(b)) {
                    let sx = |v: u64| ((v << (64 - w)) as i64) >> (64 - w);
                    let r = match p {
                        Pred::Eq => Some(x == y),
                        Pred::Ne => Some(x != y),
                        Pred::UGt => Some(x > y),
                        Pred::UGe => Some(x >= y),
                        Pred::ULt => Some(x < y),
                        Pred::ULe => Some(x <= y),
                        Pred::SGt => Some(sx(x) > sx(y)),
                        Pred::SGe => Some(sx(x) >= sx(y)),
                        Pred::SLt => Some(sx(x) < sx(y)),
                        Pred::SLe => Some(sx(x) <= sx(y)),
                        _ => None,
                    };
                    if let Some(r) = r {
                        return Some(self.const_int(ty, r as u64));
                    }
                }
                if a == b {
                    let r = match p {
                        Pred::Eq | Pred::ULe | Pred::UGe | Pred::SLe | Pred::SGe => Some(true),
                        Pred::Ne | Pred::ULt | Pred::UGt | Pred::SLt | Pred::SGt => Some(false),
                        _ => None,
                    };
                    if let Some(r) = r {
                        return Some(self.const_int(ty, r as u64));
                    }
                }
                None
            }
            Op::Cast(CastOp::BitCast, Value::Inst(j), to) => {
                if matches!(self.types[self.insts[j as usize].ty.0 as usize], super::TypeDef::Int(64) | super::TypeDef::Double) {
                    return None;
                }
                if let Op::Cast(CastOp::BitCast, inner, _) = self.insts[j as usize].op {
                    if self.value_ty(inner) == to {
                        return Some(inner);
                    }
                }
                None
            }
            Op::Cast(cop @ (CastOp::ZExt | CastOp::SExt | CastOp::Trunc), v, to) => {
                let sw = self.int_width(self.value_ty(v))?;
                let dw = self.int_width(to)?;
                if sw > 32 || dw > 32 {
                    return None;
                }
                let x = self.const_u64(v)?;
                let r = match cop {
                    CastOp::ZExt | CastOp::Trunc => x & ((1u64 << dw) - 1),
                    CastOp::SExt => ((((x << (64 - sw)) as i64) >> (64 - sw)) as u64) & ((1u64 << dw) - 1),
                    _ => unreachable!(),
                };
                Some(self.const_int(to, r))
            }
            _ => None,
        }
    }

    /// Whether an unused instruction can go. 64-bit values stay: helpers already set
    /// the Int64Ops / Doubles / DoubleExtensions flags for them.
    fn removable(&self, op: &Op, ty: Ty, wide: &[Ty]) -> bool {
        if wide.contains(&ty) {
            return false;
        }
        let mut w = false;
        op.for_each_operand(|v| w |= wide.contains(&self.value_ty(v)));
        if w {
            return false;
        }
        match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) | Op::Phi(_) | Op::Load(..) | Op::Alloca(..) => true,
            // Pure/side-effect-free DXIL calls. Shader feature flags (`WaveOps`,
            // `ResourceHeapIndexing`, `SamplerHeapIndexing`, etc.) are reconciled from
            // surviving instructions by `Shader::infer_type_features` after `optimize()`.
            Op::Call(f, args) => {
                let d = &self.funcs[*f as usize];
                // `dx.op.discard(i32 82, i1 false)` is a no-op; dropping it preserves hardware
                // Early-Z on opaque pixel shaders whose kill/VM mask folds to constant false.
                if d.name == "dx.op.discard"
                    && args.len() == 2
                    && self.const_u64(args[0]) == Some(82)
                    && self.const_u64(args[1]) == Some(0)
                {
                    return true;
                }
                if d.name.ends_with(".f64") {
                    return false;
                }
                let pure_read = matches!(d.attrs, FnAttrs::ReadNone | FnAttrs::ReadOnly)
                    && [
                        "dx.op.unary.",
                        "dx.op.unaryBits.",
                        "dx.op.binary.",
                        "dx.op.tertiary.",
                        "dx.op.quaternary.",
                        "dx.op.dot2.",
                        "dx.op.dot3.",
                        "dx.op.dot4.",
                        "dx.op.isSpecialFloat.",
                        "dx.op.loadInput.",
                        "dx.op.annotateHandle",
                        "dx.op.createHandleFromBinding",
                        "dx.op.createHandleFromHeap",
                        "dx.op.cbufferLoadLegacy.",
                        "dx.op.legacyF16ToF32",
                        "dx.op.rawBufferLoad.",
                        "dx.op.waveGetLaneIndex",
                        "dx.op.waveGetLaneCount",
                        "dx.op.threadId.",
                        "dx.op.groupId.",
                        "dx.op.threadIdInGroup.",
                        "dx.op.flattenedThreadIdInGroup.",
                    ]
                    .iter()
                    .any(|p| d.name.starts_with(p));
                // Wave/quad value queries carry `NoUnwind` (not `ReadNone`) in DXIL so passes
                // never move them across divergent control flow, but they have no memory or
                // control-flow side effects and are safe to drop when unused.
                let pure_wave = d.attrs == FnAttrs::NoUnwind
                    && [
                        "dx.op.waveIsFirstLane",
                        "dx.op.waveAnyTrue",
                        "dx.op.waveAllTrue",
                        "dx.op.waveActiveAllEqual",
                        "dx.op.waveActiveBallot",
                        "dx.op.waveReadLaneAt",
                        "dx.op.waveReadLaneFirst",
                        "dx.op.waveActiveOp",
                        "dx.op.waveActiveBit",
                        "dx.op.wavePrefixOp",
                        "dx.op.waveAllOp",
                        "dx.op.waveMatch",
                        "dx.op.waveMultiPrefixOp",
                        "dx.op.waveMultiPrefixBitCount",
                        "dx.op.quadReadLaneAt",
                        "dx.op.quadOp",
                    ]
                    .iter()
                    .any(|p| d.name.starts_with(p));
                pure_read || pure_wave
            }
            _ => false,
        }
    }

    /// Whether every non-phi operand of the reachable instructions is written before its
    /// use and has a value (what the writer checks).
    fn uses_well_formed(&self, order: &[u32]) -> bool {
        let mut at = vec![usize::MAX; self.insts.len()];
        let mut k = 0;
        for &b in order {
            for &i in &self.blocks[b as usize] {
                at[i as usize] = k;
                k += 1;
            }
        }
        let mut ok = true;
        for &b in order {
            for &i in &self.blocks[b as usize] {
                let op = &self.insts[i as usize].op;
                if matches!(op, Op::Phi(_)) {
                    continue;
                }
                op.for_each_operand(|v| {
                    if let Value::Inst(j) = v {
                        ok &= at[j as usize] < at[i as usize] && !matches!(self.types[self.insts[j as usize].ty.0 as usize], super::TypeDef::Void);
                    }
                });
            }
        }
        ok
    }

    /// Immediate dominators of the blocks in `order` (reverse postorder), by
    /// Cooper, Harvey and Kennedy's iteration ("A Simple, Fast Dominance Algorithm").
    pub(super) fn idoms(&self, order: &[u32]) -> Vec<Option<usize>> {
        let n = self.blocks.len();
        let mut rpo = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            rpo[b as usize] = k;
        }
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &b in order {
            for s in self.successors(b as usize) {
                preds[s.0 as usize].push(b as usize);
            }
        }
        let mut idom: Vec<Option<usize>> = vec![None; n];
        idom[0] = Some(0);
        let mut changed = true;
        while changed {
            changed = false;
            for &b in order.iter().skip(1) {
                let b = b as usize;
                let mut new: Option<usize> = None;
                for &p in &preds[b] {
                    if idom[p].is_none() {
                        continue;
                    }
                    new = Some(match new {
                        None => p,
                        Some(mut x) => {
                            let mut y = p;
                            while x != y {
                                while rpo[x] > rpo[y] {
                                    x = idom[x].unwrap();
                                }
                                while rpo[y] > rpo[x] {
                                    y = idom[y].unwrap();
                                }
                            }
                            x
                        }
                    });
                }
                if new.is_some() && idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        idom
    }

    /// Replace phis whose incoming values are only themselves and one other value. Repeat
    /// because resolving one phi may make another trivial, including across loop backedges.
    fn simplify_phis(&self, order: &[u32], inst_at: &[usize], repl: &mut [Option<Value>]) {
        loop {
            let mut changed = false;
            for &b in order {
                for &i in &self.blocks[b as usize] {
                    let i = i as usize;
                    if repl[i].is_some() {
                        continue;
                    }
                    let Op::Phi(inc) = &self.insts[i].op else { break };
                    let me = Value::Inst(i as u32);
                    let mut same: Option<Value> = None;
                    let mut trivial = true;
                    for &(v, _) in inc {
                        let v = resolve(repl, v);
                        if v == me || Some(v) == same {
                            continue;
                        }
                        if same.is_some() {
                            trivial = false;
                            break;
                        }
                        same = Some(v);
                    }
                    // A phi may refer to a value produced on a backedge. Replacing the phi
                    // with that value would make uses near the block header precede its
                    // definition in the serialized function.
                    let available = same.is_some_and(|v| match v {
                        Value::Inst(j) => inst_at[j as usize] < inst_at[i],
                        _ => true,
                    });
                    if let (true, true, Some(v)) = (trivial, available, same) {
                        repl[i] = Some(v);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Constants established by the control-flow edge that reaches each block. Facts are
    /// intersected at joins, so a value is kept only when every incoming edge proves the same
    /// value. Bounded to 16 RPO passes so giant shaders stay strictly linear.
    fn branch_facts(&self, order: &[u32]) -> Vec<FxHashMap<Value, u64>> {
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); self.blocks.len()];
        for &b in order {
            for s in self.successors(b as usize) {
                if !preds[s.0 as usize].contains(&(b as usize)) {
                    preds[s.0 as usize].push(b as usize);
                }
            }
        }
        let mut facts: Vec<FxHashMap<Value, u64>> = vec![FxHashMap::default(); self.blocks.len()];
        let max_iters = order.len().min(16);
        for _ in 0..=max_iters {
            let mut changed = false;
            for &b in order.iter().skip(1) {
                let b = b as usize;
                let mut incoming: Option<FxHashMap<Value, u64>> = None;
                for &p in &preds[b] {
                    let mut edge = facts[p].clone();
                    if let Some(&term) = self.blocks[p].last() {
                        match &self.insts[term as usize].op {
                            Op::CondBr(v, t, f) if t != f => {
                                if t.0 as usize == b {
                                    edge.insert(*v, 1);
                                } else if f.0 as usize == b {
                                    edge.insert(*v, 0);
                                }
                            }
                            Op::Switch(v, default, cases) if default.0 as usize != b => {
                                let matching: Vec<Value> = cases.iter().filter(|(_, t)| t.0 as usize == b).map(|(c, _)| *c).collect();
                                if let [case] = matching.as_slice() {
                                    if let Some(value) = self.const_u64(*case) {
                                        edge.insert(*v, value);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    incoming = Some(match incoming {
                        None => edge,
                        Some(mut common) => {
                            common.retain(|v, value| edge.get(v) == Some(value));
                            common
                        }
                    });
                }
                let next = incoming.unwrap_or_default();
                if facts[b] != next {
                    facts[b] = next;
                    changed = true;
                }
            }
            if !changed {
                return facts;
            }
        }
        vec![FxHashMap::default(); self.blocks.len()]
    }

    fn is_hoistable_readnone_call(&self, f: u32, args: &[Value], in_entry: &[bool]) -> bool {
        let fd = &self.funcs[f as usize];
        if fd.attrs != FnAttrs::ReadNone || fd.name.ends_with(".f64") {
            return false;
        }
        // Never hoist `createHandleFromHeap`, `annotateHandle`, or `getDimensions` across blocks
        // (AMD RDNA4 `amdxc64` requires heap handles / annotations / dimensions to stay block-local).
        // Also never hoist a `NON_UNIFORM_INDEX` `createHandleFromBinding` across divergent control flow.
        if fd.name == "dx.op.createHandleFromBinding"
            && args.get(3).and_then(|&a| self.const_u64(a)) != Some(0)
        {
            return false;
        }
        let ok_name = [
            "dx.op.groupId.",
            "dx.op.threadId.",
            "dx.op.threadIdInGroup.",
            "dx.op.flattenedThreadIdInGroup.",
            "dx.op.createHandleFromBinding",
        ]
        .iter()
        .any(|p| fd.name.starts_with(p));
        if !ok_name {
            return false;
        }
        args.iter().all(|a| match *a {
            Value::Const(_) => true,
            Value::Inst(j) => in_entry.get(j as usize).copied().unwrap_or(false),
            _ => false,
        })
    }

    /// Hoists duplicate entry-available `ReadNone` intrinsics (such as `dx.op.groupId` in
    /// compact switch arms, or uniform static `createHandleFromBinding`) into entry
    /// block 0 so every block shares a single dominating definition.
    fn hoist_entry_readnone(&mut self, order: &[u32], repl: &mut Vec<Option<Value>>) -> bool {
        if order.is_empty() || self.blocks[0].is_empty() {
            return false;
        }
        let mut any_changed = false;
        for _pass in 0..2 {
            let mut in_entry = vec![false; self.insts.len()];
            for &i in &self.blocks[0] {
                if repl[i as usize].is_none() {
                    in_entry[i as usize] = true;
                }
            }
            let mut counts: FxHashMap<(u32, Vec<Value>), usize> = FxHashMap::default();
            for &b in order {
                for k in 0..self.blocks[b as usize].len() {
                    let i = self.blocks[b as usize][k] as usize;
                    if repl[i].is_some() {
                        continue;
                    }
                    let (f, raw_args) = match &self.insts[i].op {
                        Op::Call(f, args) => (*f, args.clone()),
                        _ => continue,
                    };
                    let args: Vec<Value> = raw_args.into_iter().map(|a| resolve(repl, a)).collect();
                    if self.is_hoistable_readnone_call(f, &args, &in_entry) {
                        *counts.entry((f, args)).or_insert(0) += 1;
                    }
                }
            }
            let mut hoisted: FxHashMap<(u32, Vec<Value>), Value> = FxHashMap::default();
            // Reuse any call already in entry block 0 first.
            for k in 0..self.blocks[0].len() {
                let i = self.blocks[0][k] as usize;
                if repl[i].is_some() {
                    continue;
                }
                let (f, raw_args) = match &self.insts[i].op {
                    Op::Call(f, args) => (*f, args.clone()),
                    _ => continue,
                };
                let args: Vec<Value> = raw_args.into_iter().map(|a| resolve(repl, a)).collect();
                let key = (f, args);
                if counts.get(&key).copied().unwrap_or(0) >= 2 {
                    hoisted.entry(key).or_insert(Value::Inst(i as u32));
                }
            }
            let mut changed = false;
            let term = if self.blocks[0].last().is_some_and(|&t| {
                matches!(
                    self.insts[t as usize].op,
                    Op::Br(_) | Op::CondBr(..) | Op::Switch(..) | Op::Ret | Op::Unreachable
                )
            }) {
                self.blocks[0].pop()
            } else {
                None
            };
            for &b in order {
                for k in 0..self.blocks[b as usize].len() {
                    let i = self.blocks[b as usize][k] as usize;
                    if repl[i].is_some() {
                        continue;
                    }
                    let (f, raw_args, ty) = match &self.insts[i].op {
                        Op::Call(f, args) => (*f, args.clone(), self.insts[i].ty),
                        _ => continue,
                    };
                    let args: Vec<Value> = raw_args.into_iter().map(|a| resolve(repl, a)).collect();
                    if !self.is_hoistable_readnone_call(f, &args, &in_entry) {
                        continue;
                    }
                    let key = (f, args);
                    if counts.get(&key).copied().unwrap_or(0) < 2 {
                        continue;
                    }
                    let entry_val = *hoisted.entry(key.clone()).or_insert_with(|| {
                        let id = self.insts.len() as u32;
                        self.insts.push(super::InstDef { op: Op::Call(key.0, key.1), ty });
                        self.def_block.push(Block(0));
                        self.blocks[0].push(id);
                        repl.push(None);
                        Value::Inst(id)
                    });
                    if entry_val != Value::Inst(i as u32) {
                        repl[i] = Some(entry_val);
                        changed = true;
                    }
                }
            }
            if let Some(t) = term {
                self.blocks[0].push(t);
            }
            if !changed {
                break;
            }
            any_changed = true;
        }
        any_changed
    }

    /// Intra-block store-to-load forwarding and dead-store elimination for non-escaping scalar
    /// `alloca` slots (primarily the register slots of `compact.rs`), plus removal of stores to
    /// scalar allocas that have zero surviving loads anywhere in the function.
    fn opt_local_allocas(&mut self, order: &[u32], repl: &mut [Option<Value>]) -> bool {
        let mut scalar_allocas: Vec<bool> = vec![false; self.insts.len()];
        let mut any_alloca = false;
        for &b in order {
            for &i in &self.blocks[b as usize] {
                let idx = i as usize;
                if repl[idx].is_some() {
                    continue;
                }
                if let Op::Alloca(ty, n, _) = self.insts[idx].op {
                    if self.const_u64(n) == Some(1)
                        && !matches!(
                            self.types[ty.0 as usize],
                            super::TypeDef::Array(..) | super::TypeDef::Struct(..) | super::TypeDef::Int(64) | super::TypeDef::Double
                        )
                    {
                        scalar_allocas[idx] = true;
                        any_alloca = true;
                    }
                }
            }
        }
        if !any_alloca {
            return false;
        }
        // Disqualify any alloca whose address escapes (used anywhere except as ptr of Load/Store).
        for &b in order {
            for &i in &self.blocks[b as usize] {
                let idx = i as usize;
                if repl[idx].is_some() {
                    continue;
                }
                match &self.insts[idx].op {
                    Op::Load(p, _) => {
                        let _ = p; // pointer operand is valid
                    }
                    Op::Store(_p, v, _) => {
                        if let Value::Inst(j) = *v {
                            scalar_allocas[j as usize] = false;
                        }
                    }
                    other => other.for_each_operand(|v| {
                        if let Value::Inst(j) = v {
                            scalar_allocas[j as usize] = false;
                        }
                    }),
                }
            }
        }
        if !scalar_allocas.iter().any(|&x| x) {
            return false;
        }

        let mut dead_store = vec![false; self.insts.len()];
        let mut loaded = vec![false; self.insts.len()];
        let mut changed = false;

        for &b in order {
            let mut known: FxHashMap<u32, Value> = FxHashMap::default();
            let mut last_store: FxHashMap<u32, usize> = FxHashMap::default();
            let len = self.blocks[b as usize].len();
            for k in 0..len {
                let i = self.blocks[b as usize][k] as usize;
                if repl[i].is_some() {
                    continue;
                }
                match self.insts[i].op {
                    Op::Load(Value::Inst(a), _) if scalar_allocas[a as usize] => {
                        if let Some(&v) = known.get(&a) {
                            let v = resolve(repl, v);
                            if self.value_ty(v) == self.insts[i].ty {
                                repl[i] = Some(v);
                                changed = true;
                                continue;
                            }
                        }
                        loaded[a as usize] = true;
                        last_store.remove(&a);
                        known.insert(a, Value::Inst(i as u32));
                    }
                    Op::Store(Value::Inst(a), v, _) if scalar_allocas[a as usize] => {
                        let v = resolve(repl, v);
                        if known.get(&a).copied().map(|kv| resolve(repl, kv)) == Some(v) {
                            dead_store[i] = true;
                            changed = true;
                            continue;
                        }
                        if let Some(prev) = last_store.insert(a, i) {
                            dead_store[prev] = true;
                            changed = true;
                        }
                        known.insert(a, v);
                    }
                    _ => {}
                }
            }
        }

        // Any scalar alloca with zero surviving loads anywhere in the function needs no stores.
        for &b in order {
            for &i in &self.blocks[b as usize] {
                let idx = i as usize;
                if !dead_store[idx] {
                    if let Op::Store(Value::Inst(a), _, _) = self.insts[idx].op {
                        if scalar_allocas[a as usize] && !loaded[a as usize] {
                            dead_store[idx] = true;
                            changed = true;
                        }
                    }
                }
            }
        }

        if changed {
            for &b in order {
                self.blocks[b as usize].retain(|&i| !dead_store[i as usize]);
            }
        }
        changed
    }

    /// Removes immediately redundant `dx.op.barrier` calls within a basic block when no
    /// memory-visible side effect occurred since an equally-strong or stronger barrier.
    fn elim_redundant_barriers(&mut self, order: &[u32]) -> bool {
        let mut removed = false;
        for &b in order {
            let mut active_mask: Option<u64> = None;
            let mut keep: Vec<u32> = Vec::with_capacity(self.blocks[b as usize].len());
            for &i in &self.blocks[b as usize] {
                let op = &self.insts[i as usize].op;
                match op {
                    Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.barrier" => {
                        let mode = args.get(1).and_then(|&v| self.const_u64(v));
                        match (active_mask, mode) {
                            (Some(prev), Some(cur)) if (cur & !prev) == 0 => {
                                removed = true;
                                continue;
                            }
                            (Some(prev), Some(cur)) => active_mask = Some(prev | cur),
                            (None, Some(cur)) => active_mask = Some(cur),
                            _ => active_mask = None,
                        }
                    }
                    Op::Store(p, _, _) if self.is_local_alloca_ptr(*p) => {}
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => active_mask = None,
                    Op::Load(p, _) if !self.is_const_global_ptr(*p) && !self.is_local_alloca_ptr(*p) => active_mask = None,
                    Op::Call(f, _) if !self.is_barrier_transparent_call(*f) => active_mask = None,
                    _ => {}
                }
                keep.push(i);
            }
            if keep.len() != self.blocks[b as usize].len() {
                self.blocks[b as usize] = keep;
            }
        }
        removed
    }

    /// Return the underlying predicate only for an unflagged scalar i1 inversion.
    fn inverted_predicate(&self, v: Value) -> Option<Value> {
        let Value::Inst(i) = v else { return None };
        let inst = &self.insts[i as usize];
        let Op::Bin(BinOp::Xor, a, b, 0) = inst.op else { return None };
        if self.int_width(inst.ty) != Some(1) {
            return None;
        }
        if self.const_u64(b) == Some(1) {
            Some(a)
        } else if self.const_u64(a) == Some(1) {
            Some(b)
        } else {
            None
        }
    }

    /// Recursively derives implied constant facts from a known boolean value `v == val` (bounded
    /// depth so complex expressions stay strictly O(1)).
    fn record_fact(
        &self,
        v: Value,
        val: u64,
        depth: u8,
        facts: &mut FxHashMap<Value, u64>,
        undo: &mut Vec<(Value, Option<u64>)>,
    ) {
        if matches!(v, Value::Const(_)) {
            return;
        }
        if facts.get(&v) == Some(&val) {
            return;
        }
        let old = facts.insert(v, val);
        undo.push((v, old));
        if depth == 0 {
            return;
        }
        let Value::Inst(i) = v else { return };
        match self.insts[i as usize].op {
            Op::Bin(BinOp::And, a, b, 0) if val == 1 && self.int_width(self.insts[i as usize].ty) == Some(1) => {
                self.record_fact(a, 1, depth - 1, facts, undo);
                self.record_fact(b, 1, depth - 1, facts, undo);
            }
            Op::Bin(BinOp::Or, a, b, 0) if val == 0 && self.int_width(self.insts[i as usize].ty) == Some(1) => {
                self.record_fact(a, 0, depth - 1, facts, undo);
                self.record_fact(b, 0, depth - 1, facts, undo);
            }
            Op::Bin(BinOp::Xor, ..) => {
                if let Some(predicate) = self.inverted_predicate(v) {
                    self.record_fact(predicate, val ^ 1, depth - 1, facts, undo);
                }
            }
            Op::Cmp(Pred::Eq, a, b) if val == 1 => {
                if self.int_width(self.value_ty(a)).is_some_and(|w| w <= 32) {
                    if let Some(k) = self.const_u64(b) {
                        self.record_fact(a, k, depth - 1, facts, undo);
                    } else if let Some(k) = self.const_u64(a) {
                        self.record_fact(b, k, depth - 1, facts, undo);
                    }
                }
            }
            Op::Cmp(Pred::Ne, a, b) if val == 0 => {
                if self.int_width(self.value_ty(a)).is_some_and(|w| w <= 32) {
                    if let Some(k) = self.const_u64(b) {
                        self.record_fact(a, k, depth - 1, facts, undo);
                    } else if let Some(k) = self.const_u64(a) {
                        self.record_fact(b, k, depth - 1, facts, undo);
                    }
                }
            }
            _ => {}
        }
    }

    fn apply_facts_to_op(&mut self, op: &mut Op, facts: &FxHashMap<Value, u64>) -> bool {
        if facts.is_empty() {
            return false;
        }
        let mut changed = false;
        let lookup = |m: &mut Self, v: &mut Value, changed: &mut bool| {
            if let Some(&k) = facts.get(v) {
                let ty = m.value_ty(*v);
                if m.int_width(ty).is_some_and(|w| w <= 32) {
                    *v = m.const_int(ty, k);
                    *changed = true;
                }
            }
        };
        match op {
            Op::Select(c, t, f) => {
                lookup(self, c, &mut changed);
                lookup(self, t, &mut changed);
                lookup(self, f, &mut changed);
            }
            Op::CondBr(c, ..) => lookup(self, c, &mut changed),
            Op::Switch(v, ..) => lookup(self, v, &mut changed),
            Op::Bin(_, a, b, 0) | Op::Cmp(_, a, b) => {
                lookup(self, a, &mut changed);
                lookup(self, b, &mut changed);
            }
            Op::Cast(CastOp::ZExt | CastOp::SExt | CastOp::Trunc, v, _) => {
                lookup(self, v, &mut changed);
            }
            _ => {}
        }
        changed
    }

    /// Positions of the instructions of `order` in the serialized function (`usize::MAX` for
    /// the others), for the back-edge check of the trivial-phi passes.
    fn layout_positions(&self, order: &[u32]) -> Vec<usize> {
        let mut inst_at = vec![usize::MAX; self.insts.len()];
        let mut at = 0;
        for &b in order {
            for &i in &self.blocks[b as usize] {
                inst_at[i as usize] = at;
                at += 1;
            }
        }
        inst_at
    }

    /// Cleans up the entry function (see the module docs of `opt`). Values
    /// keep their identities; replaced ones simply lose their uses. The passes run again,
    /// up to `MAX_OPT_ITERS` times, while one of them still changes the function.
    ///
    /// `UCL_DXIL_NO_OPT=phi,cse,select,cfg,dce,merge,alloca,facts,hoist,barrier,load_cse,phi_retype,licm`
    /// (any subset, or `all`) skips passes, for bisecting.
    /// `UCL_DXIL_OPT_V2=0` disables the V2 passes (`load_cse`, `phi_retype`, `licm`) for A/B comparison.
    pub fn optimize(&mut self) {
        let off = std::env::var("UCL_DXIL_NO_OPT").unwrap_or_default();
        let skip = |p: &str| off.split(',').any(|x| x.trim() == p || x.trim() == "all");
        #[cfg(test)]
        let no_v2_tls = NO_OPT_V2.with(|c| c.get());
        #[cfg(not(test))]
        let no_v2_tls = false;
        let v2 = !no_v2_tls && parse_opt_v2_env(std::env::var("UCL_DXIL_OPT_V2").ok().as_deref());
        let order0: Vec<u32> = self.block_layout().0.into_iter().map(|b| b as u32).collect();
        // malformed IR (a use before its definition or of a void result) is left for the
        // writer to report, not cleaned away
        if !self.uses_well_formed(&order0) {
            return;
        }

        const MAX_OPT_ITERS: usize = 4;
        for _iter in 0..MAX_OPT_ITERS {
            let mut iter_changed = false;
            let mut v2_structural_change = false;
            let mut order: Vec<u32> = self.block_layout().0.into_iter().map(|b| b as u32).collect();
            let insts_before: usize = order.iter().map(|&b| self.blocks[b as usize].len()).sum();
            let blocks_before = order.len();

            // unreachable blocks: emptied (the writer drops them)
            let mut reach = vec![false; self.blocks.len()];
            for &b in &order {
                reach[b as usize] = true;
            }
            for (b, r) in reach.iter().enumerate() {
                if !r && !self.blocks[b].is_empty() {
                    self.blocks[b].clear();
                    iter_changed = true;
                }
            }
            for &b in &order {
                for k in 0..self.blocks[b as usize].len() {
                    let i = self.blocks[b as usize][k] as usize;
                    if let Op::Phi(inc) = &mut self.insts[i].op {
                        inc.retain(|p| reach[p.1 .0 as usize]);
                    }
                }
            }

            let mut repl: Vec<Option<Value>> = vec![None; self.insts.len()];
            let mut inst_at = self.layout_positions(&order);

            // trivial phis (all incoming values the phi itself or one value), to a fixed point
            if !skip("phi") {
                self.simplify_phis(&order, &inst_at, &mut repl);
            }

            // intra-block scalar alloca store->load forwarding & dead-store elimination
            if !skip("alloca") && self.opt_local_allocas(&order, &mut repl) {
                iter_changed = true;
            }

            // hoist repeated constant-argument ReadNone intrinsics (e.g. dx.op.groupId) to entry
            if !skip("hoist") && self.hoist_entry_readnone(&order, &mut repl) {
                repl.resize(self.insts.len(), None);
                inst_at = self.layout_positions(&order);
                iter_changed = true;
            }

            // CSE + branch-condition facts along the dominator tree (preorder walk with scoped tables)
            let idom = self.idoms(&order);
            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); self.blocks.len()];
            for &b in &order {
                for s in self.successors(b as usize) {
                    if !preds[s.0 as usize].contains(&(b as usize)) {
                        preds[s.0 as usize].push(b as usize);
                    }
                }
            }
            let mut kids: Vec<Vec<usize>> = vec![Vec::new(); self.blocks.len()];
            for &b in order.iter().skip(1) {
                if let Some(d) = idom[b as usize] {
                    kids[d].push(b as usize);
                }
            }
            let use_facts = !skip("facts");
            let mut table: FxHashMap<CseKey, Value> = FxHashMap::default();
            // undo logs of the scoped tables: keys to remove / restore when a subtree is left
            let mut undo: Vec<(CseKey, Option<Value>)> = Vec::new();
            let mut facts: FxHashMap<Value, u64> = FxHashMap::default();
            let mut fact_undo: Vec<(Value, Option<u64>)> = Vec::new();
            enum Step {
                Enter(usize),
                Leave(usize, usize),
            }
            let mut stack = if skip("cse") { Vec::new() } else { vec![Step::Enter(0)] };
            let mut cse_replaced = false;
            while let Some(step) = stack.pop() {
                let b = match step {
                    Step::Leave(mark, fmark) => {
                        while undo.len() > mark {
                            let (k, old) = undo.pop().unwrap();
                            match old {
                                Some(v) => table.insert(k, v),
                                None => table.remove(&k),
                            };
                        }
                        while fact_undo.len() > fmark {
                            let (k, old) = fact_undo.pop().unwrap();
                            match old {
                                Some(v) => facts.insert(k, v),
                                None => facts.remove(&k),
                            };
                        }
                        continue;
                    }
                    Step::Enter(b) => b,
                };
                stack.push(Step::Leave(undo.len(), fact_undo.len()));
                // Push dominating branch facts when `b` has a single CFG predecessor (`idom[b]`).
                if use_facts && preds[b].len() == 1 {
                    let p = preds[b][0];
                    if let Some(&term_i) = self.blocks[p].last() {
                        match self.insts[term_i as usize].op.clone() {
                            Op::CondBr(c, t, f) if t != f => {
                                let c = resolve(&mut repl, c);
                                if t.0 as usize == b {
                                    self.record_fact(c, 1, 4, &mut facts, &mut fact_undo);
                                } else if f.0 as usize == b {
                                    self.record_fact(c, 0, 4, &mut facts, &mut fact_undo);
                                }
                            }
                            Op::Switch(v, default, cases) if default.0 as usize != b => {
                                let matching: Vec<Value> = cases.iter().filter(|(_, t)| t.0 as usize == b).map(|(c, _)| *c).collect();
                                if let [case] = matching.as_slice() {
                                    if let Some(k) = self.const_u64(*case) {
                                        let v = resolve(&mut repl, v);
                                        self.record_fact(v, k, 2, &mut facts, &mut fact_undo);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let mut local: FxHashMap<CseKey, Value> = FxHashMap::default();
                for k in 0..self.blocks[b].len() {
                    let i = self.blocks[b][k] as usize;
                    let mut op = std::mem::replace(&mut self.insts[i].op, Op::Ret);
                    op.map_operands(|v| resolve(&mut repl, v));
                    if use_facts && !facts.is_empty() && self.apply_facts_to_op(&mut op, &facts) {
                        cse_replaced = true;
                    }
                    // Collapse chained EXEC-predicated VGPR selects under the same condition in place:
                    // `select(c, t, select(c, _, f2)) -> select(c, t, f2)` and
                    // `select(c, select(c, t2, _), f) -> select(c, t2, f)`.
                    if let Op::Select(c, ref mut t, ref mut f) = op {
                        if let Value::Inst(j) = *f {
                            if let Op::Select(c2, _, f2) = self.insts[j as usize].op {
                                if c2 == c {
                                    *f = resolve(&mut repl, f2);
                                    cse_replaced = true;
                                }
                            }
                        }
                        if let Value::Inst(j) = *t {
                            if let Op::Select(c2, t2, _) = self.insts[j as usize].op {
                                if c2 == c {
                                    *t = resolve(&mut repl, t2);
                                    cse_replaced = true;
                                }
                            }
                        }
                    }
                    // `dx.op.legacyF16ToF32` ignores upper 16 bits; strip redundant `(x & m)`
                    // when `(m & 0xFFFF) == 0xFFFF` (preserves sign-bit masks like `& 0x7FFF`),
                    // and peel `(x | y)` when one side has known-zero lower 16 bits (e.g. `hi << 16`).
                    if let Op::Call(f, ref mut args) = op {
                        if args.len() == 2 && self.funcs[f as usize].name == "dx.op.legacyF16ToF32" {
                            if let Value::Inst(j) = args[1] {
                                let stripped = match self.insts[j as usize].op {
                                    Op::Bin(BinOp::And, x, y, 0) => {
                                        if self.const_u64(y).is_some_and(|m| (m & 0xFFFF) == 0xFFFF) {
                                            Some(x)
                                        } else if self.const_u64(x).is_some_and(|m| (m & 0xFFFF) == 0xFFFF) {
                                            Some(y)
                                        } else {
                                            None
                                        }
                                    }
                                    Op::Bin(BinOp::Or, x, y, 0) => {
                                        if (self.known_zero_bits_i32(y, 4) & 0xFFFF) == 0xFFFF {
                                            Some(x)
                                        } else if (self.known_zero_bits_i32(x, 4) & 0xFFFF) == 0xFFFF {
                                            Some(y)
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                };
                                if let Some(src) = stripped {
                                    args[1] = resolve(&mut repl, src);
                                    cse_replaced = true;
                                }
                            }
                        }
                    }
                    // In-place bit-exact folds on `select(c, const, const)` and `icmp(zext(i1), 0|1)`:
                    // 1. `bin(k, select(c, ct, cf))` -> `select(c, bin(k, ct), bin(k, cf))` (i32)
                    // 2. `uitofp/sitofp(select(c, ct, cf) to f32)` -> `select(c, f32(ct), f32(cf))`
                    // 3. `icmp eq/ne (zext i1 x), 0|1` -> `x` or `xor(x, true)` (branch-foldable)
                    if let Op::Bin(bop, a, b, 0) = op {
                        if self.int_width(self.insts[i].ty) == Some(32)
                            && matches!(bop, BinOp::Xor | BinOp::Add | BinOp::Sub | BinOp::And | BinOp::Or)
                        {
                            let eval32 = |x: u32, y: u32| -> u32 {
                                match bop {
                                    BinOp::Xor => x ^ y,
                                    BinOp::Add => x.wrapping_add(y),
                                    BinOp::Sub => x.wrapping_sub(y),
                                    BinOp::And => x & y,
                                    BinOp::Or => x | y,
                                    _ => unreachable!(),
                                }
                            };
                            let sel_folded = if let (Some(k), Value::Inst(j)) = (self.const_u64(a), b) {
                                if let Op::Select(c, t, f) = self.insts[j as usize].op {
                                    if let (Some(ct), Some(cf)) = (self.const_u64(t), self.const_u64(f)) {
                                        Some((c, eval32(k as u32, ct as u32), eval32(k as u32, cf as u32)))
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else if let (Value::Inst(j), Some(k)) = (a, self.const_u64(b)) {
                                if let Op::Select(c, t, f) = self.insts[j as usize].op {
                                    if let (Some(ct), Some(cf)) = (self.const_u64(t), self.const_u64(f)) {
                                        Some((c, eval32(ct as u32, k as u32), eval32(cf as u32, k as u32)))
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            if let Some((c, nt, nf)) = sel_folded {
                                let c = resolve(&mut repl, c);
                                let vt = self.i32c(nt);
                                let vf = self.i32c(nf);
                                op = Op::Select(c, vt, vf);
                                cse_replaced = true;
                            }
                        }
                    } else if let Op::Cast(cop @ (CastOp::UIToFP | CastOp::SIToFP), v, dst_ty) = op {
                        if matches!(self.types[dst_ty.0 as usize], super::TypeDef::Float) {
                            if let Value::Inst(j) = v {
                                if self.int_width(self.insts[j as usize].ty) == Some(32) {
                                    if let Op::Select(c, t, f) = self.insts[j as usize].op {
                                        if let (Some(ct), Some(cf)) = (self.const_u64(t), self.const_u64(f)) {
                                            let c = resolve(&mut repl, c);
                                            let (bt, bf) = match cop {
                                                CastOp::UIToFP => ((ct as u32 as f32).to_bits(), (cf as u32 as f32).to_bits()),
                                                CastOp::SIToFP => ((ct as i32 as f32).to_bits(), (cf as i32 as f32).to_bits()),
                                                _ => unreachable!(),
                                            };
                                            let vt = self.f32c(bt);
                                            let vf = self.f32c(bf);
                                            op = Op::Select(c, vt, vf);
                                            cse_replaced = true;
                                        }
                                    }
                                }
                            }
                        }
                    } else if let Op::Cmp(pred @ (Pred::Eq | Pred::Ne), a, b) = op {
                        let unwrap_zext_i1 = |m: &Module, v: Value| -> Option<Value> {
                            let Value::Inst(j) = v else { return None };
                            if let Op::Cast(CastOp::ZExt, src, _) = m.insts[j as usize].op {
                                if m.int_width(m.value_ty(src)) == Some(1) {
                                    return Some(src);
                                }
                            }
                            None
                        };
                        let zext_cmp = if let (Some(x), Some(k)) = (unwrap_zext_i1(self, a), self.const_u64(b)) {
                            Some((x, k))
                        } else if let (Some(k), Some(x)) = (self.const_u64(a), unwrap_zext_i1(self, b)) {
                            Some((x, k))
                        } else {
                            None
                        };
                        if let Some((x, k)) = zext_cmp {
                            let x = resolve(&mut repl, x);
                            match (pred, k) {
                                (Pred::Ne, 0) | (Pred::Eq, 1) => {
                                    repl[i] = Some(x);
                                    cse_replaced = true;
                                }
                                (Pred::Eq, 0) | (Pred::Ne, 1) => {
                                    let one = self.i1c(true);
                                    op = Op::Bin(BinOp::Xor, x, one, 0);
                                    cse_replaced = true;
                                }
                                _ => {}
                            }
                        }
                    }
                    if repl[i].is_none() {
                        if let Some(s) = self.simplify_op(&op, self.insts[i].ty) {
                            repl[i] = Some(s);
                            cse_replaced = true;
                        } else {
                            let kind = self.cse_kind(&op);
                            if kind != Cse::No {
                                let key = CseKey {
                                    non_uniform_handle: self.op_nonuniform_handle(&op),
                                    op: op.clone(),
                                    ty: self.insts[i].ty,
                                };
                                let t = if kind == Cse::Dom { &mut table } else { &mut local };
                                if let Some(&v) = t.get(&key) {
                                    repl[i] = Some(v);
                                    cse_replaced = true;
                                } else {
                                    let old = t.insert(key.clone(), Value::Inst(i as u32));
                                    if kind == Cse::Dom {
                                        undo.push((key, old));
                                    }
                                }
                            } else if matches!(&op, Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.discard") {
                                // `dx.op.discard` demotes lanes mid-block, changing the active lane
                                // set for subsequent wave/quad intrinsics and non-uniform handles
                                // in the same basic block.
                                local.clear();
                            }
                        }
                    }
                    self.insts[i].op = op;
                }
                for &c in kids[b].iter().rev() {
                    stack.push(Step::Enter(c));
                }
            }
            if cse_replaced {
                iter_changed = true;
            }
            // second trivial-phi fixed point if CSE/simplification collapsed incoming values
            if cse_replaced && !skip("phi") {
                self.simplify_phis(&order, &inst_at, &mut repl);
            }
            // phis may name values defined later (back edges): resolve before CFG folding so
            // terminators see constants exposed by both CSE and the second trivial-phi pass.
            for &b in &order {
                for k in 0..self.blocks[b as usize].len() {
                    let i = self.blocks[b as usize][k] as usize;
                    self.insts[i].op.map_operands(|v| resolve(&mut repl, v));
                }
            }
            // CSE, trivial-phi folding, or dominating branches can prove a terminator constant. Fold
            // it before DCE, then rebuild reachability and predecessor edges so unreachable blocks and
            // obsolete PHI edges are pruned cleanly while preserving loop backedges.
            let mut cfg_folded = false;
            if !skip("cfg") {
                let bfacts = self.branch_facts(&order);
                for &b in &order {
                    let Some(&i) = self.blocks[b as usize].last() else { continue };
                    let replacement = match self.insts[i as usize].op.clone() {
                        Op::CondBr(c, t, f) => match self.const_u64(c).or_else(|| bfacts[b as usize].get(&c).copied()) {
                            Some(0) => Some(Op::Br(f)),
                            Some(1) => Some(Op::Br(t)),
                            _ if t != f => {
                                // Same edges and PHI inputs. DCE keeps the XOR if another user needs it.
                                if let Some(predicate) = self.inverted_predicate(c) {
                                    self.insts[i as usize].op = Op::CondBr(predicate, f, t);
                                    iter_changed = true;
                                }
                                None
                            }
                            _ => None,
                        },
                        Op::Switch(v, default, cases) => self.const_u64(v).or_else(|| bfacts[b as usize].get(&v).copied()).map(|needle| {
                            let target = cases.iter().find_map(|(case, target)| (self.const_u64(*case) == Some(needle)).then_some(*target)).unwrap_or(default);
                            Op::Br(target)
                        }),
                        _ => None,
                    };
                    if let Some(op) = replacement {
                        // phis have an entry per edge: the edges the fold removes from a target
                        // still reached (`CondBr(c, t, t)`, several cases to one block) lose theirs
                        let mut before: Vec<(Block, usize)> = Vec::new();
                        for s in self.successors(b as usize) {
                            if !before.iter().any(|e| e.0 == s) {
                                before.push((s, self.count_term_edges(b as usize, s)));
                            }
                        }
                        self.insts[i as usize].op = op;
                        for (s, n) in before {
                            let now = self.count_term_edges(b as usize, s);
                            self.drop_phi_edges(s.0 as usize, Block(b), n.saturating_sub(now));
                        }
                        cfg_folded = true;
                        iter_changed = true;
                    }
                }
            }
            if cfg_folded {
                order = self.block_layout().0.into_iter().map(|b| b as u32).collect();
                let mut reach = vec![false; self.blocks.len()];
                let mut preds: Vec<Vec<u32>> = vec![Vec::new(); self.blocks.len()];
                for &b in &order {
                    reach[b as usize] = true;
                    for succ in self.successors(b as usize) {
                        if let Some(p) = preds.get_mut(succ.0 as usize) {
                            if !p.contains(&b) {
                                p.push(b);
                            }
                        }
                    }
                }
                for (b, r) in reach.iter().enumerate() {
                    if !r {
                        self.blocks[b].clear();
                    }
                }
                for &b in &order {
                    for &i in &self.blocks[b as usize] {
                        let Op::Phi(inc) = &mut self.insts[i as usize].op else { break };
                        inc.retain(|p| preds[b as usize].contains(&p.1 .0));
                    }
                }
                if !skip("phi") {
                    // positions in the new layout, for the back-edge check
                    inst_at = self.layout_positions(&order);
                    self.simplify_phis(&order, &inst_at, &mut repl);
                    for &b in &order {
                        for k in 0..self.blocks[b as usize].len() {
                            let i = self.blocks[b as usize][k] as usize;
                            self.insts[i].op.map_operands(|v| resolve(&mut repl, v));
                        }
                    }
                }
            }

            #[cfg(test)]
            let skip_select = NO_SELECT_FOLD.with(|c| c.get());
            #[cfg(not(test))]
            let skip_select = false;
            if !skip("select") && !skip_select {
                self.fold_guarded_selects(&order, &repl);
            }
            // SSA phis and redundant adds may have hidden that the effective address
            // high dword is exactly one unsigned carry. With no carry, window zero is
            // always valid. With carry, all reads use the same entry-block calculation.
            if !self.flat_reads.is_empty() {
                let reads = std::mem::take(&mut self.flat_reads);
                let yes = self.i1c(true);
                let slot0 = self.i32c(crate::gpu::recomp::MEM_HEAP_BASE);
                let mut remaining = Vec::new();
                for r in reads {
                    let Some(carry) = self.zero_extended_bit(resolve(&mut repl, r.hi)) else {
                        remaining.push(r);
                        continue;
                    };
                    if repl[r.test as usize].is_none() {
                        self.insts[r.test as usize].op = Op::Select(carry, resolve(&mut repl, r.valid1), yes);
                    }
                    if repl[r.slot as usize].is_none() {
                        self.insts[r.slot as usize].op = Op::Select(carry, resolve(&mut repl, r.slot1), slot0);
                    }
                }
                self.flat_reads = remaining;
            }
            if !skip("barrier") && self.elim_redundant_barriers(&order) {
                iter_changed = true;
            }
            if v2 && !skip("load_cse") && self.opt_buffer_loads(&order, &mut repl) {
                for &b in &order {
                    for k in 0..self.blocks[b as usize].len() {
                        let i = self.blocks[b as usize][k] as usize;
                        self.insts[i].op.map_operands(|v| resolve(&mut repl, v));
                    }
                }
                iter_changed = true;
            }

            // dead instructions: live = side effects, terminators and their operands, transitively
            let (i64t, f64t) = self.existing_i64_f64();
            let wide: Vec<Ty> = i64t.into_iter().chain(f64t).collect();
            let mut live = vec![false; self.insts.len()];
            let mut work: Vec<u32> = Vec::new();
            for &b in &order {
                for &i in &self.blocks[b as usize] {
                    if repl[i as usize].is_none() && (skip("dce") || !self.removable(&self.insts[i as usize].op, self.insts[i as usize].ty, &wide)) {
                        live[i as usize] = true;
                        work.push(i);
                    }
                }
            }
            while let Some(i) = work.pop() {
                self.insts[i as usize].op.for_each_operand(|v| {
                    if let Value::Inst(j) = v {
                        if !live[j as usize] {
                            live[j as usize] = true;
                            work.push(j);
                        }
                    }
                });
            }
            // A raw load sets RawAndStructuredBuffers while the module is built:
            // when every raw load is dead, keep one so the shader flags stay valid.
            let flagged = |m: &Module, i: u32| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad."));
            let reachable: Vec<u32> = order.iter().flat_map(|&b| self.blocks[b as usize].iter().copied()).filter(|&i| repl[i as usize].is_none()).collect();
            if !reachable.iter().any(|&i| live[i as usize] && flagged(self, i)) {
                if let Some(&i) = reachable.iter().find(|&&i| flagged(self, i)) {
                    live[i as usize] = true;
                    work.push(i);
                    while let Some(i) = work.pop() {
                        self.insts[i as usize].op.for_each_operand(|v| {
                            if let Value::Inst(j) = v {
                                if !live[j as usize] {
                                    live[j as usize] = true;
                                    work.push(j);
                                }
                            }
                        });
                    }
                }
            }
            for b in &mut self.blocks {
                b.retain(|&i| live[i as usize]);
            }

            if !skip("merge") && self.simplify_cfg() {
                iter_changed = true;
                // merged blocks can leave trivial phis; fold them (back-edge safe) and drop what dies
                let order: Vec<u32> = self.block_layout().0.into_iter().map(|b| b as u32).collect();
                let inst_at = self.layout_positions(&order);
                let mut repl2: Vec<Option<Value>> = vec![None; self.insts.len()];
                if !skip("phi") {
                    self.simplify_phis(&order, &inst_at, &mut repl2);
                }
                if repl2.iter().any(Option::is_some) {
                    for &b in &order {
                        for k in 0..self.blocks[b as usize].len() {
                            let i = self.blocks[b as usize][k] as usize;
                            self.insts[i].op.map_operands(|v| resolve(&mut repl2, v));
                        }
                    }
                }
                if !skip("dce") {
                    live.fill(false);
                    work.clear();
                    for &b in &order {
                        for &i in &self.blocks[b as usize] {
                            if repl2[i as usize].is_none() && !self.removable(&self.insts[i as usize].op, self.insts[i as usize].ty, &wide) {
                                live[i as usize] = true;
                                work.push(i);
                            }
                        }
                    }
                    while let Some(i) = work.pop() {
                        self.insts[i as usize].op.for_each_operand(|v| {
                            if let Value::Inst(j) = v {
                                if !live[j as usize] {
                                    live[j as usize] = true;
                                    work.push(j);
                                }
                            }
                        });
                    }
                    for b in &mut self.blocks {
                        b.retain(|&i| live[i as usize]);
                    }
                }
            }

            if v2 && (!skip("phi_retype") || !skip("licm")) {
                let order_v2: Vec<u32> = self.block_layout().0.into_iter().map(|b| b as u32).collect();
                if !skip("phi_retype") && self.retype_bitcast_phis(&order_v2) {
                    iter_changed = true;
                    v2_structural_change = true;
                }
                if !skip("licm") && self.licm(&order_v2) {
                    iter_changed = true;
                    v2_structural_change = true;
                }
                if !skip("licm") && !skip("cfg") && self.elide_bounded_loop_watchdogs(&order_v2) {
                    iter_changed = true;
                    v2_structural_change = true;
                }
            }

            let order_after: Vec<u32> = self.block_layout().0.into_iter().map(|b| b as u32).collect();
            let insts_after: usize = order_after.iter().map(|&b| self.blocks[b as usize].len()).sum();
            debug_assert!(self.uses_well_formed(&order_after));
            if !iter_changed || (!v2_structural_change && insts_after == insts_before && order_after.len() == blocks_before) {
                break;
            }
        }
    }

    /// Classifies a resource handle for intra-block buffer-load CSE/coalescing from its
    /// `dx.op.annotateHandle` resource properties word. Unannotated, dynamic, `IsROV`
    /// (`0x2000`), and `IsGloballyCoherent` (`0x4000`) handles are treated as `Volatile`.
    fn buffer_load_class(&self, handle: Value) -> BufferLoadClass {
        let Value::Inst(i) = handle else {
            return BufferLoadClass::Volatile;
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return BufferLoadClass::Volatile;
        };
        if self.funcs[*f as usize].name != "dx.op.annotateHandle" || args.len() < 3 {
            return BufferLoadClass::Volatile;
        }
        let Value::Const(c) = args[2] else {
            return BufferLoadClass::Volatile;
        };
        let super::ConstDef::Aggregate(_, fields) = &self.consts[c as usize] else {
            return BufferLoadClass::Volatile;
        };
        let Some(props0) = fields.first().and_then(|&p0| self.const_u64(p0)) else {
            return BufferLoadClass::Volatile;
        };
        if props0 & (0x2000 | 0x4000) != 0 {
            return BufferLoadClass::Volatile;
        }
        if props0 & 0x1000 != 0 {
            BufferLoadClass::Uav
        } else {
            BufferLoadClass::ReadOnly
        }
    }

    /// Strictly intra-block read-only buffer-load CSE and `rawBufferLoad` mask coalescing.
    ///
    /// - Eliminates duplicate `cbufferLoadLegacy`, `bufferLoad`, and `rawBufferLoad` calls
    ///   within a basic block when the handle is verified non-volatile (`!IsROV && !IsGloballyCoherent`).
    /// - Coalesces same-address `rawBufferLoad` calls in the same block when one mask is a
    ///   subset of the other or both are valid DXIL prefix masks (`1 | 3 | 7 | 15`) with matching
    ///   alignment and no residency-status (extract index 4) uses.
    /// - Any intervening store, atomic, or non-`ReadNone`/`ReadOnly` call invalidates `bufferLoad`
    ///   and `rawBufferLoad` caches; any `barrier`, `discard`, or `NoDuplicate` call invalidates
    ///   all caches (including `cbufferLoadLegacy`).
    fn opt_buffer_loads(&mut self, order: &[u32], repl: &mut [Option<Value>]) -> bool {
        let mut uses_non_data = vec![false; self.insts.len()];
        for &b in order {
            for &u in &self.blocks[b as usize] {
                if repl[u as usize].is_some() {
                    continue;
                }
                match &self.insts[u as usize].op {
                    Op::Extract(Value::Inst(j), idx) => {
                        if *idx >= 4 {
                            uses_non_data[*j as usize] = true;
                        }
                    }
                    Op::Extract(..) => {}
                    other => other.for_each_operand(|v| {
                        if let Value::Inst(j) = v {
                            uses_non_data[j as usize] = true;
                        }
                    }),
                }
            }
        }
        for m in &self.md {
            if let super::MdDef::Val(_, Value::Inst(j)) = m {
                uses_non_data[*j as usize] = true;
            }
        }

        enum LoadAction {
            Cbuffer { f: u32, handle: Value, row: Value, ty: Ty },
            Buffer { f: u32, handle: Value, index: Value, undef_arg: Value, ty: Ty },
            RawBuffer { f: u32, handle: Value, index: Value, elem_off: Value, mask_val: Value, align_val: Value, ty: Ty },
            BarrierOrDiscard,
            WriteOrSideEffect,
            Pure,
        }

        let mut changed = false;
        for &b in order {
            let mut cbv_cache: FxHashMap<(u32, Value, Value, Ty, bool), u32> = FxHashMap::default();
            let mut buf_cache: FxHashMap<(u32, Value, Value, Value, Ty, bool), u32> = FxHashMap::default();
            let mut raw_cache: FxHashMap<(u32, Value, Value, Value, Ty, bool), (u32, Value, Option<u8>, Value, Option<u64>)> = FxHashMap::default();
            let len = self.blocks[b as usize].len();
            for k in 0..len {
                let i = self.blocks[b as usize][k] as usize;
                if repl[i].is_some() {
                    continue;
                }
                let action = match &self.insts[i].op {
                    Op::Store(p, _, _) if self.is_local_alloca_ptr(*p) => LoadAction::Pure,
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => LoadAction::WriteOrSideEffect,
                    Op::Call(f, args) => {
                        let fd = &self.funcs[*f as usize];
                        let name = fd.name.as_str();
                        if name == "dx.op.discard" || name == "dx.op.barrier" || fd.attrs == FnAttrs::NoDuplicate {
                            LoadAction::BarrierOrDiscard
                        } else if fd.attrs == FnAttrs::ReadOnly
                            && name.starts_with("dx.op.cbufferLoadLegacy.")
                            && args.len() == 3
                            && self.const_u64(args[0]) == Some(59)
                        {
                            LoadAction::Cbuffer { f: *f, handle: args[1], row: args[2], ty: self.insts[i].ty }
                        } else if fd.attrs == FnAttrs::ReadOnly
                            && name.starts_with("dx.op.bufferLoad.")
                            && args.len() == 4
                            && self.const_u64(args[0]) == Some(68)
                        {
                            LoadAction::Buffer { f: *f, handle: args[1], index: args[2], undef_arg: args[3], ty: self.insts[i].ty }
                        } else if fd.attrs == FnAttrs::ReadOnly
                            && name.starts_with("dx.op.rawBufferLoad.")
                            && args.len() == 6
                            && self.const_u64(args[0]) == Some(139)
                        {
                            LoadAction::RawBuffer {
                                f: *f,
                                handle: args[1],
                                index: args[2],
                                elem_off: args[3],
                                mask_val: args[4],
                                align_val: args[5],
                                ty: self.insts[i].ty,
                            }
                        } else if matches!(fd.attrs, FnAttrs::ReadNone | FnAttrs::ReadOnly) {
                            LoadAction::Pure
                        } else {
                            LoadAction::WriteOrSideEffect
                        }
                    }
                    _ => LoadAction::Pure,
                };
                match action {
                    LoadAction::BarrierOrDiscard => {
                        cbv_cache.clear();
                        buf_cache.clear();
                        raw_cache.clear();
                    }
                    LoadAction::WriteOrSideEffect => {
                        buf_cache.clear();
                        raw_cache.clear();
                    }
                    LoadAction::Cbuffer { f, handle, row, ty } => {
                        if self.buffer_load_class(handle) == BufferLoadClass::ReadOnly {
                            let key = (f, handle, row, ty, self.handle_is_nonuniform(handle));
                            if let Some(&prev) = cbv_cache.get(&key) {
                                repl[i] = Some(Value::Inst(prev));
                                changed = true;
                            } else {
                                cbv_cache.insert(key, i as u32);
                            }
                        }
                    }
                    LoadAction::Buffer { f, handle, index, undef_arg, ty } => {
                        if matches!(self.buffer_load_class(handle), BufferLoadClass::ReadOnly | BufferLoadClass::Uav) {
                            let key = (f, handle, index, undef_arg, ty, self.handle_is_nonuniform(handle));
                            if let Some(&prev) = buf_cache.get(&key) {
                                repl[i] = Some(Value::Inst(prev));
                                changed = true;
                            } else {
                                buf_cache.insert(key, i as u32);
                            }
                        }
                    }
                    LoadAction::RawBuffer { f, handle, index, elem_off, mask_val, align_val, ty } => {
                        if matches!(self.buffer_load_class(handle), BufferLoadClass::ReadOnly | BufferLoadClass::Uav) {
                            let key = (f, handle, index, elem_off, ty, self.handle_is_nonuniform(handle));
                            let cur_mask = self.const_u64(mask_val).and_then(|m| u8::try_from(m).ok());
                            let cur_align = self.const_u64(align_val);
                            if let Some((prev_id, prev_mask_val, prev_mask, prev_align_val, prev_align)) = raw_cache.get(&key).copied() {
                                if mask_val == prev_mask_val && align_val == prev_align_val {
                                    // Preserve any non-data (e.g. residency-status extract index 4) use
                                    // transferred onto `prev_id` so later loads cannot unsafely widen it.
                                    uses_non_data[prev_id as usize] |= uses_non_data[i];
                                    repl[i] = Some(Value::Inst(prev_id));
                                    changed = true;
                                } else if let (Some(pm), Some(cm), Some(pa), Some(ca)) = (prev_mask, cur_mask, prev_align, cur_align) {
                                    if (cm & !pm) == 0 && pa <= ca && !uses_non_data[i] {
                                        repl[i] = Some(Value::Inst(prev_id));
                                        changed = true;
                                    } else if pa == ca
                                        && matches!(pm, 1 | 3 | 7 | 15)
                                        && matches!(cm, 1 | 3 | 7 | 15)
                                        && !uses_non_data[prev_id as usize]
                                        && !uses_non_data[i]
                                    {
                                        let merged = pm | cm;
                                        let mask_ty = self.value_ty(prev_mask_val);
                                        let new_mask_val = self.const_int(mask_ty, merged as u64);
                                        if let Op::Call(_, ref mut args) = self.insts[prev_id as usize].op {
                                            args[4] = new_mask_val;
                                        }
                                        raw_cache.insert(key, (prev_id, new_mask_val, Some(merged), prev_align_val, prev_align));
                                        repl[i] = Some(Value::Inst(prev_id));
                                        changed = true;
                                    } else {
                                        raw_cache.insert(key, (i as u32, mask_val, cur_mask, align_val, cur_align));
                                    }
                                } else {
                                    raw_cache.insert(key, (i as u32, mask_val, cur_mask, align_val, cur_align));
                                }
                            } else {
                                raw_cache.insert(key, (i as u32, mask_val, cur_mask, align_val, cur_align));
                            }
                        }
                    }
                    LoadAction::Pure => {}
                }
            }
        }
        changed
    }

    fn phi_const_convertible(&self, v: Value, from_ty: Ty, to_float: bool) -> bool {
        let Value::Const(c) = v else { return false };
        match &self.consts[c as usize] {
            super::ConstDef::Undef(t) | super::ConstDef::Null(t) => *t == from_ty,
            super::ConstDef::Int(t, x) if to_float => *t == from_ty && is_safe_i32_to_f32_bits(*x as u32),
            super::ConstDef::Float(t, _) if !to_float => *t == from_ty,
            _ => false,
        }
    }

    fn convert_phi_const(&mut self, v: Value, to_ty: Ty, to_float: bool) -> Value {
        let Value::Const(c) = v else { unreachable!() };
        enum Conv {
            Undef,
            Zero,
            Bits(u64),
        }
        let conv = match &self.consts[c as usize] {
            super::ConstDef::Undef(_) => Conv::Undef,
            super::ConstDef::Null(_) => Conv::Zero,
            super::ConstDef::Int(_, x) => Conv::Bits((*x as u32) as u64),
            super::ConstDef::Float(_, bits) => Conv::Bits(*bits & 0xFFFF_FFFF),
            _ => unreachable!(),
        };
        match (conv, to_float) {
            (Conv::Undef, _) => self.undef(to_ty),
            (Conv::Zero, true) => self.const_float(to_ty, 0),
            (Conv::Zero, false) => self.const_int(to_ty, 0),
            (Conv::Bits(b), true) => self.const_float(to_ty, b),
            (Conv::Bits(b), false) => self.const_int(to_ty, b),
        }
    }

    /// Eliminates redundant `i32 <-> f32` `bitcast` round-trips across loop and branch PHIs
    /// when every incoming value and every surviving use of a PHI (or connected PHI group)
    /// agrees on the target type. Preserves NaN payloads and subnormals by refusing to convert
    /// NaN/subnormal `i32` constants into `f32` constants.
    fn retype_bitcast_phis(&mut self, order: &[u32]) -> bool {
        let (Some(i32_ty), Some(f32_ty)) = (
            self.type_ids.get(&super::TypeDef::Int(32)).copied(),
            self.type_ids.get(&super::TypeDef::Float).copied(),
        ) else {
            return false;
        };
        let c1 = self.retype_bitcast_phis_dir(order, i32_ty, f32_ty, true);
        let c2 = self.retype_bitcast_phis_dir(order, f32_ty, i32_ty, false);
        c1 || c2
    }

    /// Instructions referenced directly by module metadata or pending `flat_reads` records
    /// that must not be retyped or moved across blocks.
    fn pinned_insts(&self) -> Vec<bool> {
        let mut pinned = vec![false; self.insts.len()];
        for m in &self.md {
            if let super::MdDef::Val(_, Value::Inst(j)) = m {
                pinned[*j as usize] = true;
            }
        }
        for r in &self.flat_reads {
            pinned[r.test as usize] = true;
            pinned[r.slot as usize] = true;
            for v in [r.hi, r.valid1, r.slot1] {
                if let Value::Inst(j) = v {
                    pinned[j as usize] = true;
                }
            }
        }
        pinned
    }

    fn retype_bitcast_phis_dir(&mut self, order: &[u32], from_ty: Ty, to_ty: Ty, to_float: bool) -> bool {
        let n_insts = self.insts.len();
        let pinned = self.pinned_insts();

        let mut cand = vec![false; n_insts];
        let mut phi_list: Vec<usize> = Vec::new();
        for &b in order {
            for &i in &self.blocks[b as usize] {
                let idx = i as usize;
                let Op::Phi(inc) = &self.insts[idx].op else { break };
                if !pinned[idx] && self.insts[idx].ty == from_ty && !inc.is_empty() {
                    cand[idx] = true;
                    phi_list.push(idx);
                }
            }
        }
        if phi_list.is_empty() {
            return false;
        }

        let mut users: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for &b in order {
            for &u in &self.blocks[b as usize] {
                let u_idx = u as usize;
                self.insts[u_idx].op.for_each_operand(|v| {
                    if let Value::Inst(j) = v {
                        let j = j as usize;
                        if cand[j] && j != u_idx {
                            users.entry(j).or_default().push(u_idx);
                        }
                    }
                });
            }
        }

        let mut has_bc_in = vec![false; n_insts];
        let mut has_bc_out = vec![false; n_insts];
        loop {
            let mut dropped = false;
            loop {
                let mut step_dropped = false;
                for &p in &phi_list {
                    if !cand[p] {
                        continue;
                    }
                    let Op::Phi(inc) = &self.insts[p].op else {
                        cand[p] = false;
                        step_dropped = true;
                        dropped = true;
                        continue;
                    };
                    let inc_ok = inc.iter().all(|&(v, _)| match v {
                        Value::Inst(j) => {
                            let j = j as usize;
                            if cand[j] {
                                true
                            } else if let Op::Cast(CastOp::BitCast, src, _) = self.insts[j].op {
                                self.value_ty(src) == to_ty
                                    && !matches!(src, Value::Inst(k) if matches!(self.insts[k as usize].op, Op::Cast(CastOp::BitCast, ..)))
                            } else {
                                false
                            }
                        }
                        Value::Const(_) => self.phi_const_convertible(v, from_ty, to_float),
                        _ => false,
                    });
                    let p_val = Value::Inst(p as u32);
                    let users_ok = inc_ok
                        && users.get(&p).is_some_and(|us| {
                            !us.is_empty()
                                && us.iter().all(|&u| {
                                    cand[u]
                                        || (!pinned[u]
                                            && matches!(self.insts[u].op, Op::Cast(CastOp::BitCast, src, to) if src == p_val && to == to_ty))
                                })
                        });
                    if !users_ok {
                        cand[p] = false;
                        step_dropped = true;
                        dropped = true;
                    }
                }
                if !step_dropped {
                    break;
                }
            }

            has_bc_in.fill(false);
            has_bc_out.fill(false);
            for &p in &phi_list {
                if !cand[p] {
                    continue;
                }
                if let Op::Phi(inc) = &self.insts[p].op {
                    if inc.iter().any(|&(v, _)| {
                        matches!(v, Value::Inst(j) if !cand[j as usize] && matches!(self.insts[j as usize].op, Op::Cast(CastOp::BitCast, ..)))
                    }) {
                        has_bc_in[p] = true;
                    }
                }
                if users.get(&p).is_some_and(|us| us.iter().any(|&u| !cand[u])) {
                    has_bc_out[p] = true;
                }
            }
            loop {
                let mut prop = false;
                for &p in &phi_list {
                    if !cand[p] {
                        continue;
                    }
                    if !has_bc_in[p] {
                        if let Op::Phi(inc) = &self.insts[p].op {
                            if inc.iter().any(|&(v, _)| matches!(v, Value::Inst(j) if cand[j as usize] && has_bc_in[j as usize])) {
                                has_bc_in[p] = true;
                                prop = true;
                            }
                        }
                    }
                    if !has_bc_out[p] && users.get(&p).is_some_and(|us| us.iter().any(|&u| cand[u] && has_bc_out[u])) {
                        has_bc_out[p] = true;
                        prop = true;
                    }
                }
                if !prop {
                    break;
                }
            }
            for &p in &phi_list {
                if cand[p] && (!has_bc_in[p] || !has_bc_out[p]) {
                    cand[p] = false;
                    dropped = true;
                }
            }
            if !dropped {
                break;
            }
        }

        if !phi_list.iter().any(|&p| cand[p]) {
            return false;
        }

        let mut repl: Vec<Option<Value>> = vec![None; n_insts];
        let mut remove = vec![false; n_insts];
        for &p in &phi_list {
            if !cand[p] {
                continue;
            }
            if let Some(us) = users.get(&p) {
                for &u in us {
                    if !cand[u] {
                        repl[u] = Some(Value::Inst(p as u32));
                        remove[u] = true;
                    }
                }
            }
        }

        for &p in &phi_list {
            if !cand[p] {
                continue;
            }
            let mut op = std::mem::replace(&mut self.insts[p].op, Op::Ret);
            if let Op::Phi(ref mut inc) = op {
                for (v, _) in inc.iter_mut() {
                    match *v {
                        Value::Inst(j) if cand[j as usize] => {}
                        Value::Inst(j) => {
                            if let Op::Cast(CastOp::BitCast, src, _) = self.insts[j as usize].op {
                                *v = src;
                            }
                        }
                        Value::Const(_) => {
                            *v = self.convert_phi_const(*v, to_ty, to_float);
                        }
                        _ => {}
                    }
                }
            }
            self.insts[p].op = op;
            self.insts[p].ty = to_ty;
        }

        for &b in order {
            for k in 0..self.blocks[b as usize].len() {
                let i = self.blocks[b as usize][k] as usize;
                self.insts[i].op.map_operands(|v| resolve(&mut repl, v));
            }
            self.blocks[b as usize].retain(|&i| !remove[i as usize]);
        }
        true
    }

    /// Whether `op` is strictly pure, side-effect-free, non-trapping, non-subgroup, and
    /// non-memory-volatile for natural-loop LICM hoisting.
    fn licm_hoistable(&self, op: &Op, ty: Ty, always_executes: bool, hoist_uniform_handles: bool) -> bool {
        match op {
            Op::Bin(bop, _, rhs, flags) => {
                if self.is_float(ty) {
                    match bop {
                        BinOp::Add | BinOp::Sub | BinOp::Mul => true,
                        BinOp::SDiv | BinOp::SRem => always_executes,
                        _ => false,
                    }
                } else {
                    if *flags != 0 {
                        return false;
                    }
                    match bop {
                        BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::Shl
                        | BinOp::LShr
                        | BinOp::AShr
                        | BinOp::And
                        | BinOp::Or
                        | BinOp::Xor => true,
                        BinOp::UDiv | BinOp::URem => self.const_u64(*rhs).is_some_and(|d| d != 0),
                        BinOp::SDiv | BinOp::SRem => {
                            let Some(w) = self.int_width(ty).filter(|&w| w <= 64) else {
                                return false;
                            };
                            self.const_u64(*rhs).is_some_and(|d| {
                                let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                                let dm = d & mask;
                                dm != 0 && dm != mask
                            })
                        }
                    }
                }
            }
            Op::Cast(cop, _, _) => match cop {
                CastOp::Trunc
                | CastOp::ZExt
                | CastOp::SExt
                | CastOp::UIToFP
                | CastOp::SIToFP
                | CastOp::FPTrunc
                | CastOp::FPExt
                | CastOp::BitCast => true,
                CastOp::FPToUI | CastOp::FPToSI => always_executes,
            },
            Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let d = &self.funcs[*f as usize];
                if d.attrs != FnAttrs::ReadNone {
                    return false;
                }
                let name = d.name.as_str();
                if hoist_uniform_handles {
                    if name == "dx.op.createHandleFromHeap"
                        && args.len() == 4
                        && self.const_u64(args[3]) == Some(0)
                    {
                        return true;
                    }
                    if name == "dx.op.annotateHandle" && args.len() == 3 {
                        return true;
                    }
                }
                if name.starts_with("dx.op.unary.") {
                    // Explicitly exclude quad derivatives (`83..=86`).
                    return args.first().and_then(|&a| self.const_u64(a)).is_some_and(|id| matches!(id, 6..=30));
                }
                [
                    "dx.op.unaryBits.",
                    "dx.op.binary.",
                    "dx.op.tertiary.",
                    "dx.op.quaternary.",
                    "dx.op.dot2.",
                    "dx.op.dot3.",
                    "dx.op.dot4.",
                    "dx.op.dot4AddPacked.",
                    "dx.op.isSpecialFloat.",
                    "dx.op.legacyF32ToF16",
                    "dx.op.legacyF16ToF32",
                    "dx.op.makeDouble",
                    "dx.op.splitDouble",
                    "dx.op.threadId.",
                    "dx.op.groupId.",
                    "dx.op.threadIdInGroup.",
                    "dx.op.flattenedThreadIdInGroup.",
                ]
                .iter()
                .any(|p| name.starts_with(p))
            }
            _ => false,
        }
    }

    fn operands_dominate_preheader(
        &self,
        op: &Op,
        pre: usize,
        in_loop: &[bool],
        inst_block: &[usize],
        idom: &[Option<usize>],
    ) -> bool {
        let mut ok = true;
        op.for_each_operand(|v| {
            if let Value::Inst(j) = v {
                let db = inst_block[j as usize];
                if db == usize::MAX || in_loop[db] || !dominates(idom, db, pre) {
                    ok = false;
                }
            }
        });
        ok
    }

    /// Natural-loop LICM: detects single-entry natural loops via dominator back-edges
    /// and hoists strictly pure, non-trapping, lane-independent instructions whose operands
    /// all dominate the loop's unique preheader. Processes nested loops innermost-first.
    fn licm(&mut self, order: &[u32]) -> bool {
        self.licm_with_handles(order, false)
    }

    /// Post-refinement LICM pass hoisting loop-invariant provably wave-uniform
    /// `createHandleFromHeap(..., false)` and `annotateHandle` calls into natural-loop preheaders.
    pub(in crate::gpu::dxil) fn hoist_uniform_loop_handles(&mut self) -> bool {
        let order: Vec<u32> = self.block_layout().0.into_iter().map(|b| b as u32).collect();
        self.licm_with_handles(&order, true)
    }

    fn licm_with_handles(&mut self, order: &[u32], hoist_uniform_handles: bool) -> bool {
        let n_blocks = self.blocks.len();
        if order.len() < 2 {
            return false;
        }
        let idom = self.idoms(order);
        let mut rpo = vec![usize::MAX; n_blocks];
        for (k, &b) in order.iter().enumerate() {
            rpo[b as usize] = k;
        }

        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        let mut header_latches: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        let mut headers: Vec<usize> = Vec::new();
        for &b_u32 in order {
            let b = b_u32 as usize;
            for s in self.successors(b) {
                let s = s.0 as usize;
                if !preds[s].contains(&b) {
                    preds[s].push(b);
                }
                if s != 0 && dominates(&idom, s, b) {
                    let entry = header_latches.entry(s).or_insert_with(|| {
                        headers.push(s);
                        Vec::new()
                    });
                    if !entry.contains(&b) {
                        entry.push(b);
                    }
                }
            }
        }
        if headers.is_empty() {
            return false;
        }

        struct NaturalLoop {
            header: usize,
            pre: usize,
            blocks: Vec<usize>,
            in_loop: Vec<bool>,
        }

        let mut loops: Vec<NaturalLoop> = Vec::new();
        for h in headers {
            let mut in_loop = vec![false; n_blocks];
            in_loop[h] = true;
            let mut work: Vec<usize> = Vec::new();
            for &latch in &header_latches[&h] {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(x) = work.pop() {
                for &p in &preds[x] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let loop_blocks: Vec<usize> = order.iter().map(|&b| b as usize).filter(|&b| in_loop[b]).collect();
            // Reject multi-entry (irreducible) loops.
            if loop_blocks.iter().any(|&b| b != h && preds[b].iter().any(|&p| !in_loop[p])) {
                continue;
            }
            // Require a unique outside predecessor (the preheader) dominating `h`.
            let outside_preds: Vec<usize> = preds[h].iter().copied().filter(|&p| !in_loop[p]).collect();
            let [pre] = outside_preds.as_slice() else {
                continue;
            };
            let pre = *pre;
            if idom[h] != Some(pre) {
                continue;
            }
            let Some(&term_i) = self.blocks[pre].last() else {
                continue;
            };
            if !matches!(self.insts[term_i as usize].op, Op::Br(_) | Op::CondBr(..) | Op::Switch(..)) {
                continue;
            }
            loops.push(NaturalLoop { header: h, pre, blocks: loop_blocks, in_loop });
        }
        if loops.is_empty() {
            return false;
        }

        // Innermost loops first so doubly-invariant expressions hoist all the way out.
        loops.sort_by_key(|l| (l.blocks.len(), std::cmp::Reverse(rpo[l.header])));

        let pinned = self.pinned_insts();
        let mut inst_block = vec![usize::MAX; self.insts.len()];
        for &b in order {
            for &i in &self.blocks[b as usize] {
                inst_block[i as usize] = b as usize;
            }
        }

        let mut ever_hoisted = false;
        for lp in loops {
            let pre_unconditional = self.blocks[lp.pre]
                .last()
                .is_some_and(|&t| matches!(self.insts[t as usize].op, Op::Br(tgt) if tgt.0 as usize == lp.header));
            loop {
                let mut hoisted_round = false;
                for &b in &lp.blocks {
                    let always_executes = pre_unconditional && b == lp.header;
                    let len = self.blocks[b].len();
                    let mut keep = Vec::with_capacity(len);
                    let mut moved_here = false;
                    for k in 0..len {
                        let inst = self.blocks[b][k];
                        let can_hoist = {
                            let d = &self.insts[inst as usize];
                            !pinned[inst as usize]
                                && !self.is_void(d.ty)
                                && self.licm_hoistable(&d.op, d.ty, always_executes, hoist_uniform_handles)
                                && self.operands_dominate_preheader(&d.op, lp.pre, &lp.in_loop, &inst_block, &idom)
                        };
                        if can_hoist {
                            let insert_at = self.blocks[lp.pre].len() - 1;
                            self.blocks[lp.pre].insert(insert_at, inst);
                            self.def_block[inst as usize] = Block(lp.pre as u32);
                            inst_block[inst as usize] = lp.pre;
                            moved_here = true;
                            hoisted_round = true;
                            ever_hoisted = true;
                        } else {
                            keep.push(inst);
                        }
                    }
                    if moved_here {
                        self.blocks[b] = keep;
                    }
                }
                if !hoisted_round {
                    break;
                }
            }
        }
        ever_hoisted
    }

    /// Eliminates synthetic constant-capped loop watchdog checks (`cap = phi [C_cap, pre],
    /// [cap - 1, latch]; icmp eq cap, 0 -> exit`) on single-entry, single-latch natural loops
    /// whose own constant-step induction variable provably terminates the loop in `<= C_cap`
    /// iterations (verified by bounded exact 32-bit simulation). Removes dead watchdog exit edges
    /// and any phantom `dx.op.discard` caused by un-exported watchdog exits, exposing exact trip
    /// counts to downstream GPU shader compilers.
    fn elide_bounded_loop_watchdogs(&mut self, order: &[u32]) -> bool {
        let n_blocks = self.blocks.len();
        if order.len() < 2 {
            return false;
        }
        let idom = self.idoms(order);
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        let mut header_latches: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        let mut headers: Vec<usize> = Vec::new();
        for &b_u32 in order {
            let b = b_u32 as usize;
            for s in self.successors(b) {
                let s = s.0 as usize;
                if !preds[s].contains(&b) {
                    preds[s].push(b);
                }
                if s != 0 && dominates(&idom, s, b) {
                    let entry = header_latches.entry(s).or_insert_with(|| {
                        headers.push(s);
                        Vec::new()
                    });
                    if !entry.contains(&b) {
                        entry.push(b);
                    }
                }
            }
        }
        if headers.is_empty() {
            return false;
        }

        fn eval_icmp32(pred: Pred, a: u32, b: u32) -> Option<bool> {
            Some(match pred {
                Pred::Eq => a == b,
                Pred::Ne => a != b,
                Pred::ULt => a < b,
                Pred::ULe => a <= b,
                Pred::UGt => a > b,
                Pred::UGe => a >= b,
                Pred::SLt => (a as i32) < (b as i32),
                Pred::SLe => (a as i32) <= (b as i32),
                Pred::SGt => (a as i32) > (b as i32),
                Pred::SGe => (a as i32) >= (b as i32),
                _ => return None,
            })
        }
        fn invert_icmp(pred: Pred) -> Option<Pred> {
            Some(match pred {
                Pred::Eq => Pred::Ne,
                Pred::Ne => Pred::Eq,
                Pred::ULt => Pred::UGe,
                Pred::ULe => Pred::UGt,
                Pred::UGt => Pred::ULe,
                Pred::UGe => Pred::ULt,
                Pred::SLt => Pred::SGe,
                Pred::SLe => Pred::SGt,
                Pred::SGt => Pred::SLe,
                Pred::SGe => Pred::SLt,
                _ => return None,
            })
        }
        fn swap_icmp(pred: Pred) -> Option<Pred> {
            Some(match pred {
                Pred::Eq => Pred::Eq,
                Pred::Ne => Pred::Ne,
                Pred::ULt => Pred::UGt,
                Pred::ULe => Pred::UGe,
                Pred::UGt => Pred::ULt,
                Pred::UGe => Pred::ULe,
                Pred::SLt => Pred::SGt,
                Pred::SLe => Pred::SGe,
                Pred::SGt => Pred::SLt,
                Pred::SGe => Pred::SLe,
                _ => return None,
            })
        }

        let mut changed = false;
        for h in headers {
            // Require a single back-edge latch for exact trip-count proof.
            let [latch] = header_latches[&h].as_slice() else {
                continue;
            };
            let latch = *latch;
            let mut in_loop = vec![false; n_blocks];
            in_loop[h] = true;
            let mut work = Vec::new();
            if !in_loop[latch] {
                in_loop[latch] = true;
                work.push(latch);
            }
            while let Some(x) = work.pop() {
                for &p in &preds[x] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let loop_blocks: Vec<usize> = order.iter().map(|&b| b as usize).filter(|&b| in_loop[b]).collect();
            if loop_blocks.iter().any(|&b| b != h && preds[b].iter().any(|&p| !in_loop[p])) {
                continue;
            }
            let outside_preds: Vec<usize> = preds[h].iter().copied().filter(|&p| !in_loop[p]).collect();
            let [pre] = outside_preds.as_slice() else {
                continue;
            };
            let pre = *pre;
            if idom[h] != Some(pre) {
                continue;
            }

            // 1. Identify header watchdog `CondBr(wd_cmp, wd_exit, body)` where `cap_phi` starts at
            //    constant `c_cap > 0` from `pre` and decrements by 1 from `latch`.
            let Some(&h_term_i) = self.blocks[h].last() else { continue };
            let Op::CondBr(wd_cond, ht, hf) = self.insts[h_term_i as usize].op else { continue };
            let (wd_exit, body, exit_when_true) = if !in_loop[ht.0 as usize] && in_loop[hf.0 as usize] {
                (ht.0 as usize, hf, true)
            } else if in_loop[ht.0 as usize] && !in_loop[hf.0 as usize] {
                (hf.0 as usize, ht, false)
            } else {
                continue;
            };
            let Value::Inst(wd_cmp_i) = wd_cond else { continue };
            let Op::Cmp(wd_pred, wd_a, wd_b) = self.insts[wd_cmp_i as usize].op else { continue };
            let want_pred = if exit_when_true { Pred::Eq } else { Pred::Ne };
            if wd_pred != want_pred {
                continue;
            }
            let cap_val = if self.const_u64(wd_b) == Some(0) {
                wd_a
            } else if self.const_u64(wd_a) == Some(0) {
                wd_b
            } else {
                continue;
            };
            let Value::Inst(cap_phi_i) = cap_val else { continue };
            if self.def_block[cap_phi_i as usize].0 as usize != h
                || self.int_width(self.insts[cap_phi_i as usize].ty) != Some(32)
            {
                continue;
            }
            let Op::Phi(cap_inc) = &self.insts[cap_phi_i as usize].op else { continue };
            if cap_inc.len() != 2 {
                continue;
            }
            let Some(cap_init_v) = cap_inc.iter().find(|&&(_, b)| b.0 as usize == pre).map(|&(v, _)| v) else {
                continue;
            };
            let Some(cap_back_v) = cap_inc.iter().find(|&&(_, b)| b.0 as usize == latch).map(|&(v, _)| v) else {
                continue;
            };
            let Some(c_cap) = self.const_u64(cap_init_v).filter(|&c| c > 0) else {
                continue;
            };
            let Value::Inst(cap_back_i) = cap_back_v else { continue };
            let cap_dec_ok = match self.insts[cap_back_i as usize].op {
                Op::Bin(BinOp::Sub, x, y, 0) => x == cap_val && self.const_u64(y) == Some(1),
                Op::Bin(BinOp::Add, x, y, 0) => {
                    (x == cap_val && self.const_u64(y).map(|k| k as u32) == Some(u32::MAX))
                        || (y == cap_val && self.const_u64(x).map(|k| k as u32) == Some(u32::MAX))
                }
                _ => false,
            };
            if !cap_dec_ok {
                continue;
            }

            // 2. Inspect latch terminator `CondBr(l_cond, lt, lf)` where one edge jumps back to `h`
            //    and the other exits the loop.
            let Some(&l_term_i) = self.blocks[latch].last() else { continue };
            let Op::CondBr(mut l_cond, lt, lf) = self.insts[l_term_i as usize].op else { continue };
            let mut cont_when_true = if lt.0 as usize == h && !in_loop[lf.0 as usize] {
                true
            } else if lf.0 as usize == h && !in_loop[lt.0 as usize] {
                false
            } else {
                continue;
            };
            // Unwrap simple boolean inversions / `icmp eq/ne (zext i1), 0|1` wrappers.
            for _ in 0..3 {
                let Value::Inst(ci) = l_cond else { break };
                match self.insts[ci as usize].op {
                    Op::Bin(BinOp::Xor, a, b, 0) if self.int_width(self.insts[ci as usize].ty) == Some(1) => {
                        if self.const_u64(b) == Some(1) {
                            l_cond = a;
                            cont_when_true = !cont_when_true;
                        } else if self.const_u64(a) == Some(1) {
                            l_cond = b;
                            cont_when_true = !cont_when_true;
                        } else {
                            break;
                        }
                    }
                    Op::Cmp(p @ (Pred::Eq | Pred::Ne), a, b) => {
                        let zsrc = |v: Value| -> Option<Value> {
                            let Value::Inst(zi) = v else { return None };
                            if let Op::Cast(CastOp::ZExt, src, _) = self.insts[zi as usize].op {
                                if self.int_width(self.value_ty(src)) == Some(1) {
                                    return Some(src);
                                }
                            }
                            None
                        };
                        if let Some((src, k)) = zsrc(a).zip(self.const_u64(b)).or_else(|| zsrc(b).zip(self.const_u64(a))) {
                            match (p, k) {
                                (Pred::Ne, 0) | (Pred::Eq, 1) => l_cond = src,
                                (Pred::Eq, 0) | (Pred::Ne, 1) => {
                                    l_cond = src;
                                    cont_when_true = !cont_when_true;
                                }
                                _ => break,
                            }
                        } else {
                            break;
                        }
                    }
                    _ => break,
                }
            }
            let Value::Inst(l_cmp_i) = l_cond else { continue };
            let Op::Cmp(raw_pred, la, lb) = self.insts[l_cmp_i as usize].op else { continue };
            let Some(mut cont_pred) = (if cont_when_true { Some(raw_pred) } else { invert_icmp(raw_pred) }) else {
                continue;
            };
            let (tested_v, c_lim) = if let Some(k) = self.const_u64(lb) {
                (la, k as u32)
            } else if let Some(k) = self.const_u64(la) {
                let Some(sp) = swap_icmp(cont_pred) else { continue };
                cont_pred = sp;
                (lb, k as u32)
            } else {
                continue;
            };

            // 3. Match `tested_v` to a constant-step 32-bit induction variable phi in header `h`.
            let mut matched_iv: Option<(u32, u32, bool)> = None;
            for &pi in &self.blocks[h] {
                let Op::Phi(inc) = &self.insts[pi as usize].op else { break };
                if pi == cap_phi_i || inc.len() != 2 || self.int_width(self.insts[pi as usize].ty) != Some(32) {
                    continue;
                }
                let Some(init_v) = inc.iter().find(|&&(_, b)| b.0 as usize == pre).map(|&(v, _)| v) else {
                    continue;
                };
                let Some(back_v) = inc.iter().find(|&&(_, b)| b.0 as usize == latch).map(|&(v, _)| v) else {
                    continue;
                };
                let Some(c0) = self.const_u64(init_v) else { continue };
                let phi_v = Value::Inst(pi);
                let Value::Inst(back_i) = back_v else { continue };
                let step: Option<u32> = match self.insts[back_i as usize].op {
                    Op::Bin(BinOp::Add, x, y, 0) => {
                        if x == phi_v {
                            self.const_u64(y).map(|k| k as u32)
                        } else if y == phi_v {
                            self.const_u64(x).map(|k| k as u32)
                        } else {
                            None
                        }
                    }
                    Op::Bin(BinOp::Sub, x, y, 0) if x == phi_v => {
                        self.const_u64(y).map(|k| (0u32).wrapping_sub(k as u32))
                    }
                    _ => None,
                };
                let Some(step) = step.filter(|&s| s != 0) else { continue };
                if tested_v == back_v {
                    matched_iv = Some((c0 as u32, step, true));
                    break;
                } else if tested_v == phi_v {
                    matched_iv = Some((c0 as u32, step, false));
                    break;
                }
            }
            let Some((c0, step, uses_next)) = matched_iv else { continue };

            // 4. Bounded exact 32-bit simulation: if the loop exits on or before iteration
            //    `min(c_cap, 4096)`, `cap_phi` can never reach 0 at `h`.
            let max_sim = c_cap.min(4096);
            let mut v = c0;
            let mut trips = 0u64;
            let mut bounded = false;
            while trips < max_sim {
                trips += 1;
                let v_next = v.wrapping_add(step);
                let tested = if uses_next { v_next } else { v };
                let Some(cont) = eval_icmp32(cont_pred, tested, c_lim) else { break };
                if !cont {
                    bounded = true;
                    break;
                }
                v = v_next;
            }
            if !bounded {
                continue;
            }

            // Fold header terminator to unconditional jump to `body` and drop the dead edge's phis.
            self.insts[h_term_i as usize].op = Op::Br(body);
            self.drop_phi_edges(wd_exit, Block(h as u32), 1);
            changed = true;
        }
        changed
    }

    /// Whether `op` computes each lane from only that lane's operands. Operations whose
    /// evaluation observes other lanes, memory, or undefined integer division operands are
    /// deliberately excluded.
    fn lane_local(&self, op: &Op, ty: Ty) -> bool {
        match op {
            Op::Bin(BinOp::UDiv | BinOp::URem, ..) => false,
            Op::Bin(BinOp::SDiv | BinOp::SRem, ..) => self.is_float(ty),
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let d = &self.funcs[*f as usize];
                d.attrs == FnAttrs::ReadNone
                    && d.name.starts_with("dx.op.")
                    && args.first().and_then(|&a| self.const_u64(a)).is_some_and(|id| matches!(id, 6..=56 | 101 | 102 | 124..=132))
            }
            _ => false,
        }
    }

    /// Reads through `select(c, current, old)` only where the value is ultimately observed
    /// under the same `c`. This removes guest-EXEC preservation arms from chains of lane-local
    /// operations without changing inactive lanes. Phis and non-lane-local operations observe
    /// all lanes and stop the fold.
    fn fold_guarded_selects(&mut self, order: &[u32], repl: &[Option<Value>]) {
        #[derive(Clone, Copy, PartialEq)]
        enum Seen {
            Unused,
            Where(Value),
            All,
        }
        fn meet(s: &mut Seen, by: Seen) {
            *s = match (*s, by) {
                (x, Seen::Unused) => x,
                (Seen::Unused, y) => y,
                (Seen::Where(a), Seen::Where(b)) if a == b => Seen::Where(a),
                _ => Seen::All,
            }
        }

        let live = |i: u32| repl[i as usize].is_none();
        let mut seen = vec![Seen::Unused; self.insts.len()];
        for &b in order {
            for &i in &self.blocks[b as usize] {
                if let (true, Op::Phi(inc)) = (live(i), &self.insts[i as usize].op) {
                    for &(v, _) in inc {
                        if let Value::Inst(j) = v {
                            seen[j as usize] = Seen::All;
                        }
                    }
                }
            }
        }
        for &b in order.iter().rev() {
            for &i in self.blocks[b as usize].iter().rev() {
                if !live(i) {
                    continue;
                }
                let (op, ty) = (&self.insts[i as usize].op, self.insts[i as usize].ty);
                if matches!(op, Op::Phi(_)) {
                    continue;
                }
                let me = if self.lane_local(op, ty) { seen[i as usize] } else { Seen::All };
                if me == Seen::Unused {
                    continue;
                }
                let mut by = |v: Value, s: Seen| {
                    if let Value::Inst(j) = v {
                        meet(&mut seen[j as usize], s);
                    }
                };
                match *op {
                    Op::Select(c, a, b) => {
                        by(c, me);
                        by(a, Seen::Where(c));
                        by(b, me);
                    }
                    _ => op.for_each_operand(|v| by(v, me)),
                }
            }
        }
        for &b in order {
            for k in 0..self.blocks[b as usize].len() {
                let i = self.blocks[b as usize][k];
                let (op, ty) = (&self.insts[i as usize].op, self.insts[i as usize].ty);
                if !live(i) || seen[i as usize] == Seen::Unused || !self.lane_local(op, ty) {
                    continue;
                }
                let me = seen[i as usize];
                let outer_condition = if let Op::Select(c, ..) = *op { Some(c) } else { None };
                let mut op = op.clone();
                let mut pos = 0;
                op.map_operands(|mut v| {
                    let at = pos;
                    pos += 1;
                    while let Value::Inst(j) = v {
                        let Op::Select(c, t, f) = self.insts[j as usize].op else { break };
                        v = match (outer_condition, at) {
                            (Some(outer), 1) if outer == c => t,
                            (Some(outer), 2) if outer == c => f,
                            _ if me == Seen::Where(c) => t,
                            _ => break,
                        };
                    }
                    v
                });
                self.insts[i as usize].op = op;
            }
        }
    }

    /// Simplifies the CFG to a fixed point:
    /// 1. Collapses degenerate `CondBr(_, t, t)` and `Switch` cases matching the default target.
    /// 2. Bypasses empty trampoline blocks (`[Br(t)]`) whenever `t`'s phis allow it.
    /// 3. Merges single-predecessor blocks `a -> b` along unconditional branches.
    fn simplify_cfg(&mut self) -> bool {
        let mut ever_changed = false;
        let mut phi_repl: Vec<Option<Value>> = Vec::new();
        loop {
            let mut changed = false;
            let order: Vec<u32> = self.block_layout().0.into_iter().map(|b| b as u32).collect();

            // Step 0: simplify degenerate terminators (`CondBr(_, t, t)`, `Switch` cases -> default).
            for &b_u32 in &order {
                let b = b_u32 as usize;
                let Some(&term_i) = self.blocks[b].last() else { continue };
                let b_blk = Block(b_u32);
                match &mut self.insts[term_i as usize].op {
                    Op::CondBr(_, t, f) if *t == *f => {
                        let target = *t;
                        self.insts[term_i as usize].op = Op::Br(target);
                        self.drop_phi_edges(target.0 as usize, b_blk, 1);
                        changed = true;
                    }
                    Op::Switch(_, def, cases) => {
                        let def = *def;
                        let before = cases.len();
                        cases.retain(|&(_, target)| target != def);
                        let dropped = before - cases.len();
                        let became_empty = cases.is_empty();
                        if dropped > 0 {
                            self.drop_phi_edges(def.0 as usize, b_blk, dropped);
                            changed = true;
                        }
                        if became_empty {
                            self.insts[term_i as usize].op = Op::Br(def);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }

            // Step 1: bypass empty trampoline blocks (`[Br(t)]`, `b != 0`, `t != b`).
            // `preds[x]` is maintained as a superset of live blocks whose terminator targets `x`.
            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); self.blocks.len()];
            for &b_u32 in &order {
                let b = b_u32 as usize;
                for s in self.successors(b) {
                    let s = s.0 as usize;
                    if !preds[s].contains(&b) {
                        preds[s].push(b);
                    }
                }
            }
            for &b_u32 in &order {
                let b = b_u32 as usize;
                if b == 0 || self.blocks[b].len() != 1 {
                    continue;
                }
                let Op::Br(t_blk) = self.insts[self.blocks[b][0] as usize].op else { continue };
                let t = t_blk.0 as usize;
                if t == b || self.blocks[t].is_empty() {
                    continue;
                }
                let b_blk = Block(b_u32);
                let cand_preds = preds[b].clone();
                let target_has_phi = self.blocks[t]
                    .first()
                    .is_some_and(|&i| matches!(self.insts[i as usize].op, Op::Phi(_)));
                if target_has_phi {
                    // Bypassing a multi-edge trampoline into a phi block would duplicate phi
                    // operands for every phi in `t`; only bypass when `b` has a single incoming edge.
                    let total_edges: usize = cand_preds
                        .iter()
                        .filter(|&&p| p != b && !self.blocks[p].is_empty())
                        .map(|&p| self.count_term_edges(p, b_blk))
                        .sum();
                    if total_edges > 1 {
                        continue;
                    }
                }
                let mut all_redirected = true;
                let mut any_redirected = false;
                for p in cand_preds {
                    if p == b || self.blocks[p].is_empty() {
                        continue;
                    }
                    let edges = self.count_term_edges(p, b_blk);
                    if edges == 0 {
                        continue;
                    }
                    let p_blk = Block(p as u32);
                    if !self.phi_redirect_safe(t, b_blk, p_blk) {
                        all_redirected = false;
                        continue;
                    }
                    self.rewrite_term_target(p, b_blk, t_blk);
                    self.add_redirected_phi_edges(t, b_blk, p_blk, edges);
                    if !preds[t].contains(&p) {
                        preds[t].push(p);
                    }
                    any_redirected = true;
                    changed = true;
                }
                if any_redirected && all_redirected {
                    self.blocks[b].clear();
                    self.remove_all_phi_edges(t, b_blk);
                }
            }

            // Step 2: merge single-predecessor linear blocks (`a -> b`).
            let order: Vec<u32> = self.block_layout().0.into_iter().map(|b| b as u32).collect();
            let mut pred_edges = vec![0u32; self.blocks.len()];
            for &b_u32 in &order {
                for s in self.successors(b_u32 as usize) {
                    pred_edges[s.0 as usize] += 1;
                }
            }
            let mut any_phi_repl = false;
            for &a_u32 in &order {
                let a = a_u32 as usize;
                if self.blocks[a].is_empty() {
                    continue;
                }
                let a_blk = Block(a_u32);
                while let Some(&term_i) = self.blocks[a].last() {
                    let Op::Br(b_blk) = self.insts[term_i as usize].op else { break };
                    let b = b_blk.0 as usize;
                    if b == 0 || b == a || self.blocks[b].is_empty() || pred_edges[b] != 1 || self.preserve_block_boundary[b] {
                        break;
                    }
                    // Verify every leading phi in `b` has an incoming value from `a` before mutating.
                    let mut phis_ok = true;
                    for &inst in &self.blocks[b] {
                        let Op::Phi(inc) = &self.insts[inst as usize].op else { break };
                        if !inc.iter().any(|&(_, bb)| bb == a_blk) {
                            phis_ok = false;
                            break;
                        }
                    }
                    if !phis_ok {
                        break;
                    }
                    // Pop `Br(b)` from `a` and move `b`'s non-phi instructions into `a`.
                    self.blocks[a].pop();
                    let b_insts = std::mem::take(&mut self.blocks[b]);
                    for inst in b_insts {
                        if let Op::Phi(inc) = &self.insts[inst as usize].op {
                            let v = inc.iter().find(|&&(_, bb)| bb == a_blk).unwrap().0;
                            if phi_repl.is_empty() {
                                phi_repl.resize(self.insts.len(), None);
                            }
                            phi_repl[inst as usize] = Some(v);
                            any_phi_repl = true;
                        } else {
                            self.def_block[inst as usize] = a_blk;
                            self.blocks[a].push(inst);
                        }
                    }
                    // Update successor phis from `b` to `a`.
                    let mut seen_s = Vec::new();
                    for s_blk in self.successors(a) {
                        if seen_s.contains(&s_blk) {
                            continue;
                        }
                        seen_s.push(s_blk);
                        let s = s_blk.0 as usize;
                        for k in 0..self.blocks[s].len() {
                            let i = self.blocks[s][k] as usize;
                            let Op::Phi(inc) = &mut self.insts[i].op else { break };
                            for (_, bb) in inc.iter_mut() {
                                if *bb == b_blk {
                                    *bb = a_blk;
                                }
                            }
                        }
                    }
                    pred_edges[b] = 0;
                    changed = true;
                }
            }
            if any_phi_repl {
                let order: Vec<u32> = self.block_layout().0.into_iter().map(|b| b as u32).collect();
                for &b_u32 in &order {
                    let b = b_u32 as usize;
                    for k in 0..self.blocks[b].len() {
                        let i = self.blocks[b][k] as usize;
                        self.insts[i].op.map_operands(|v| resolve(&mut phi_repl, v));
                    }
                }
                phi_repl.fill(None);
            }

            if !changed {
                break;
            }
            ever_changed = true;
        }
        ever_changed
    }

    fn count_term_edges(&self, b: usize, target: Block) -> usize {
        let Some(&term_i) = self.blocks[b].last() else { return 0 };
        match &self.insts[term_i as usize].op {
            Op::Br(t) => usize::from(*t == target),
            Op::CondBr(_, t, f) => usize::from(*t == target) + usize::from(*f == target),
            Op::Switch(_, d, cases) => usize::from(*d == target) + cases.iter().filter(|&&(_, c)| c == target).count(),
            _ => 0,
        }
    }

    fn rewrite_term_target(&mut self, b: usize, from: Block, to: Block) {
        let Some(&term_i) = self.blocks[b].last() else { return };
        match &mut self.insts[term_i as usize].op {
            Op::Br(t) => {
                if *t == from {
                    *t = to;
                }
            }
            Op::CondBr(_, t, f) => {
                if *t == from {
                    *t = to;
                }
                if *f == from {
                    *f = to;
                }
            }
            Op::Switch(_, d, cases) => {
                if *d == from {
                    *d = to;
                }
                for (_, c) in cases.iter_mut() {
                    if *c == from {
                        *c = to;
                    }
                }
            }
            _ => {}
        }
    }

    fn phi_redirect_safe(&self, target: usize, via: Block, pred: Block) -> bool {
        for &i in &self.blocks[target] {
            let Op::Phi(inc) = &self.insts[i as usize].op else { break };
            let Some(&(v_via, _)) = inc.iter().find(|&&(_, bb)| bb == via) else {
                return false;
            };
            if inc.iter().any(|&(v_p, bb)| bb == pred && v_p != v_via) {
                return false;
            }
        }
        true
    }

    fn add_redirected_phi_edges(&mut self, target: usize, via: Block, pred: Block, count: usize) {
        for k in 0..self.blocks[target].len() {
            let i = self.blocks[target][k] as usize;
            let Op::Phi(inc) = &mut self.insts[i].op else { break };
            let v_via = inc.iter().find(|&&(_, bb)| bb == via).unwrap().0;
            for _ in 0..count {
                inc.push((v_via, pred));
            }
        }
    }

    fn remove_all_phi_edges(&mut self, target: usize, from: Block) {
        for k in 0..self.blocks[target].len() {
            let i = self.blocks[target][k] as usize;
            let Op::Phi(inc) = &mut self.insts[i].op else { break };
            inc.retain(|&(_, bb)| bb != from);
        }
    }

    fn drop_phi_edges(&mut self, target: usize, from: Block, count: usize) {
        if count == 0 {
            return;
        }
        for k in 0..self.blocks[target].len() {
            let i = self.blocks[target][k] as usize;
            let Op::Phi(inc) = &mut self.insts[i].op else { break };
            let mut rem = count;
            inc.retain(|&(_, bb)| {
                if rem > 0 && bb == from {
                    rem -= 1;
                    false
                } else {
                    true
                }
            });
        }
    }

    /// Post-`optimize()` per-handle SSA uniformity refinement pass: downgrades
    /// `dx.op.createHandleFromHeap(..., nonUniformIndex = true)` to `false` when the
    /// handle index is provably wave-uniform in post-optimization SSA form.
    ///
    /// Strictly fail-closed:
    /// - Cycles (loop-carried phis), `alloca`, non-`@ucl_rodata` memory loads, writes to `u0`,
    ///   `threadId*`, `waveGetLaneIndex`, `waveReadLaneAt`, `waveReadLaneFirst`,
    ///   `quadReadLaneAt`, `loadInput`, divergent `CondBr`/`Switch` phi predecessors, and all
    ///   unrecognized calls are treated as non-uniform.
    pub(in crate::gpu::dxil) fn refine_uniform_heap_handles(&mut self) -> (usize, usize) {
        let order: Vec<u32> = self.block_layout().0.into_iter().map(|b| b as u32).collect();
        if order.is_empty() || !self.uses_well_formed(&order) {
            return (0, 0);
        }

        let mut candidates: Vec<(u32, Value)> = Vec::new();
        for &b in &order {
            for &i in &self.blocks[b as usize] {
                if let Op::Call(f, args) = &self.insts[i as usize].op {
                    if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                        && args.len() == 4
                        && self.const_u64(args[0]) == Some(218)
                        && self.const_u64(args[3]) == Some(1)
                    {
                        candidates.push((i, args[1]));
                    }
                }
            }
        }
        let total_candidates = candidates.len();
        if candidates.is_empty() {
            self.cse_block_local_heap_handles(&order);
            return (0, 0);
        }

        fn peel_annotate(m: &Module, mut v: Value) -> Value {
            for _ in 0..4 {
                let Value::Inst(idx) = v else { break };
                if let Op::Call(f, args) = &m.insts[idx as usize].op {
                    if m.funcs[*f as usize].name == "dx.op.annotateHandle"
                        && args.len() >= 2
                        && m.const_u64(args[0]) == Some(216)
                    {
                        v = args[1];
                        continue;
                    }
                }
                break;
            }
            v
        }

        fn binding_info(m: &Module, inst: u32) -> Option<(u64, u64, u64, u64, Option<u64>)> {
            let Op::Call(f, args) = &m.insts[inst as usize].op else { return None };
            if m.funcs[*f as usize].name != "dx.op.createHandleFromBinding"
                || args.len() < 4
                || m.const_u64(args[0]) != Some(217)
            {
                return None;
            }
            let Value::Const(bind) = args[1] else { return None };
            let super::ConstDef::Aggregate(_, fields) = &m.consts[bind as usize] else { return None };
            let [lower, upper, space, class] = fields.as_slice() else { return None };
            Some((
                m.const_u64(*class)?,
                m.const_u64(*space)?,
                m.const_u64(*lower)?,
                m.const_u64(*upper)?,
                m.const_u64(args[2]),
            ))
        }

        // Collect static `u0, space0` raw UAV handles (`io` buffer) and static `u2..=u5, space0`
        // memory-window handles; verify zero writes before treating them as read-only uniform sources.
        let mut u0_handles: Vec<Value> = Vec::new();
        let mut static_mem_handles: Vec<Value> = Vec::new();
        for &b in &order {
            for &i in &self.blocks[b as usize] {
                match binding_info(self, i) {
                    Some((1, 0, 0, 0, Some(0))) => u0_handles.push(Value::Inst(i)),
                    Some((1, 0, lo, hi, Some(idx))) if (2..=5).contains(&lo) && hi == lo && idx == lo => {
                        static_mem_handles.push(Value::Inst(i));
                    }
                    _ => {}
                }
            }
        }
        if !u0_handles.is_empty() || !static_mem_handles.is_empty() {
            for &b in &order {
                for &i in &self.blocks[b as usize] {
                    let Op::Call(f, args) = &self.insts[i as usize].op else { continue };
                    let name = self.funcs[*f as usize].name.as_str();
                    let is_write = name.starts_with("dx.op.rawBufferStore.")
                        || name.starts_with("dx.op.bufferStore.")
                        || name.starts_with("dx.op.textureStore.")
                        || name.starts_with("dx.op.atomicBinOp.")
                        || name.starts_with("dx.op.atomicCompareExchange.");
                    if !is_write {
                        continue;
                    }
                    // Any buffer/atomic store anywhere conservatively clears `static_mem_handles`
                    // (since `u2..=u5` windows may alias each other or heap windows).
                    if !name.starts_with("dx.op.textureStore.") {
                        static_mem_handles.clear();
                    }
                    if u0_handles.is_empty() {
                        continue;
                    }
                    let Some(&h_arg) = args.get(1) else {
                        u0_handles.clear();
                        continue;
                    };
                    let base = peel_annotate(self, h_arg);
                    let may_alias_u0 = if u0_handles.contains(&base) {
                        true
                    } else if let Value::Inst(hi) = base {
                        match &self.insts[hi as usize].op {
                            Op::Call(hf, _) => match self.funcs[*hf as usize].name.as_str() {
                                "dx.op.createHandleFromHeap" => false,
                                "dx.op.createHandleFromBinding" => match binding_info(self, hi) {
                                    Some((class, space, lower, _, _)) => class == 1 && space == 0 && lower == 0,
                                    None => true,
                                },
                                _ => true,
                            },
                            _ => true,
                        }
                    } else {
                        true
                    };
                    if may_alias_u0 {
                        u0_handles.clear();
                    }
                }
            }
        }

        let nblocks = self.blocks.len();
        let idom = self.idoms(&order);
        let mut reach = vec![false; nblocks];
        for &b in &order {
            reach[b as usize] = true;
        }
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nblocks];
        for &b in &order {
            for s in self.successors(b as usize) {
                let su = s.0 as usize;
                if su < nblocks && reach[su] && !preds[su].contains(&(b as usize)) {
                    preds[su].push(b as usize);
                }
            }
        }
        const MEM_HEAP_BASE: u64 = crate::gpu::recomp::MEM_HEAP_BASE as u64;
        const SPARSE_WINS: u64 = crate::gpu::uma::MAX_RUNTIME_SPARSE_WINDOWS as u64;
        const MAX_HEAP_WINS: u64 = crate::gpu::uma::MAX_HEAP_WINDOWS as u64;
        const ALL_HEAP_SLOTS: u64 = u64::MAX;
        // Runtime coherent windows (`3..3+coh`) and GPU view windows (`3+coh..16`) can alias the
        // same physical pages (`gpu/uma.rs`), with a runtime-dependent split. Treat all slots in
        // `MAX_RUNTIME_SPARSE_WINDOWS..MAX_HEAP_WINDOWS` as one shared alias class while keeping
        // sparse VRAM windows (`0..3`) slot-precise and null load/store sinks disjoint.
        const COHERENT_VIEW_WIN_MASK: u64 =
            ((1u64 << MAX_HEAP_WINS) - 1) & !((1u64 << SPARSE_WINS) - 1);
        fn heap_slot_alias_mask(m: &Module, idx: Value) -> u64 {
            match m.const_u64(idx) {
                Some(k) if (MEM_HEAP_BASE..MEM_HEAP_BASE + SPARSE_WINS).contains(&k) => {
                    1u64 << (k - MEM_HEAP_BASE)
                }
                Some(k)
                    if (MEM_HEAP_BASE + SPARSE_WINS..MEM_HEAP_BASE + MAX_HEAP_WINS).contains(&k) =>
                {
                    COHERENT_VIEW_WIN_MASK
                }
                Some(k)
                    if k == crate::gpu::recomp::MEM_NULL_LOAD as u64
                        || k == crate::gpu::recomp::MEM_NULL_STORE as u64 =>
                {
                    1u64 << (k - MEM_HEAP_BASE)
                }
                _ => ALL_HEAP_SLOTS,
            }
        }
        let mut inst_block: Vec<usize> = vec![usize::MAX; self.insts.len()];
        let mut inst_pos: Vec<usize> = vec![usize::MAX; self.insts.len()];
        // Per-block list of `(pos, written_slot_mask)` for heap writes, plus the total mask
        // written anywhere in the block (`block_gen_write_mask`).
        let mut block_heap_writes: Vec<Vec<(usize, u64)>> = vec![Vec::new(); nblocks];
        let mut block_gen_write_mask: Vec<u64> = vec![0u64; nblocks];
        let mut heap_write_blocks: Vec<usize> = Vec::new();
        for &b in &order {
            let bu = b as usize;
            for (pos, &i) in self.blocks[bu].iter().enumerate() {
                inst_block[i as usize] = bu;
                inst_pos[i as usize] = pos;
                let Op::Call(f, args) = &self.insts[i as usize].op else { continue };
                let name = self.funcs[*f as usize].name.as_str();
                let is_write = name.starts_with("dx.op.rawBufferStore.")
                    || name.starts_with("dx.op.bufferStore.")
                    || name.starts_with("dx.op.atomicBinOp.")
                    || name.starts_with("dx.op.atomicCompareExchange.");
                if !is_write {
                    continue;
                }
                let write_mask = match args.get(1) {
                    None => ALL_HEAP_SLOTS,
                    Some(&h_arg) => match peel_annotate(self, h_arg) {
                        Value::Inst(hi) => match &self.insts[hi as usize].op {
                            Op::Call(hf, hargs) => match self.funcs[*hf as usize].name.as_str() {
                                "dx.op.createHandleFromBinding" => 0,
                                "dx.op.createHandleFromHeap" if hargs.len() == 4 => {
                                    heap_slot_alias_mask(self, hargs[1])
                                }
                                _ => ALL_HEAP_SLOTS,
                            },
                            _ => ALL_HEAP_SLOTS,
                        },
                        _ => ALL_HEAP_SLOTS,
                    },
                };
                if write_mask != 0 {
                    if block_gen_write_mask[bu] == 0 {
                        heap_write_blocks.push(bu);
                    }
                    block_gen_write_mask[bu] |= write_mask;
                    block_heap_writes[bu].push((pos, write_mask));
                }
            }
        }
        // Forward CFG reachability of written heap-slot masks from any block with a heap
        // store/atomic: preserves Volta+ ITS protection on writable heap buffers while avoiding
        // false poisoning across disjoint constant UMA heap windows (and never poisoning `u0` /
        // `GroupId` / constants / pre-store loads).
        let mut block_in_write_mask = vec![0u64; nblocks];
        let mut wf_work: Vec<usize> = Vec::new();
        for &wb in &heap_write_blocks {
            let out_m = block_in_write_mask[wb] | block_gen_write_mask[wb];
            for s in self.successors(wb) {
                let su = s.0 as usize;
                if su < nblocks && reach[su] {
                    let next = block_in_write_mask[su] | out_m;
                    if next != block_in_write_mask[su] {
                        block_in_write_mask[su] = next;
                        wf_work.push(su);
                    }
                }
            }
        }
        while let Some(u) = wf_work.pop() {
            let out_m = block_in_write_mask[u] | block_gen_write_mask[u];
            for s in self.successors(u) {
                let su = s.0 as usize;
                if su < nblocks && reach[su] {
                    let next = block_in_write_mask[su] | out_m;
                    if next != block_in_write_mask[su] {
                        block_in_write_mask[su] = next;
                        wf_work.push(su);
                    }
                }
            }
        }

        fn handle_is_coherent_or_rov(m: &Module, mut h: Value) -> bool {
            for _ in 0..8 {
                let Value::Inst(hi) = h else { break };
                let Op::Call(f, args) = &m.insts[hi as usize].op else { break };
                if m.funcs[*f as usize].name != "dx.op.annotateHandle" || args.len() < 3 {
                    break;
                }
                if let Value::Const(pc) = args[2] {
                    if let super::ConstDef::Aggregate(_, fields) = &m.consts[pc as usize] {
                        if let Some(word0) = fields.first().and_then(|&w| m.const_u64(w)) {
                            // ResourceProperties bit 13 = IsROV (0x2000), bit 14 = IsGloballyCoherent (0x4000).
                            if (word0 & 0x6000) != 0 {
                                return true;
                            }
                        }
                    }
                }
                h = args[1];
            }
            false
        }

        struct UniformityCtx<'a> {
            m: &'a Module,
            idom: &'a [Option<usize>],
            reach: &'a [bool],
            preds: &'a [Vec<usize>],
            inst_block: &'a [usize],
            inst_pos: &'a [usize],
            block_heap_writes: &'a [Vec<(usize, u64)>],
            block_in_write_mask: &'a [u64],
            u0_handles: &'a [Value],
            static_mem_handles: &'a [Value],
            /// 0 = Unvisited, 1 = Visiting/Tentative in current query, 2 = Proven Uniform, 3 = NonUniform
            state: Vec<u8>,
            tentative: Vec<u32>,
            block_stamp: Vec<u32>,
            cur_stamp: u32,
        }

        impl<'a> UniformityCtx<'a> {
            fn is_undef(&self, v: Value) -> bool {
                matches!(v, Value::Const(c) if matches!(self.m.consts[c as usize], super::ConstDef::Undef(_)))
            }

            /// Top-level cycle-safe optimistic uniformity query: any loop-carried phi cycle whose
            /// entire dependency & control-dependence closure has zero non-uniform leaves is
            /// committed as uniform (`state = 2`); on failure, tentative nodes revert to `0` while
            /// the failed root is cached as `3`.
            fn query_uniform(&mut self, v: Value) -> bool {
                self.tentative.clear();
                let ok = self.is_uniform(v, 0);
                if ok {
                    for idx in self.tentative.drain(..) {
                        self.state[idx as usize] = 2;
                    }
                } else {
                    for idx in self.tentative.drain(..) {
                        if self.state[idx as usize] == 1 {
                            self.state[idx as usize] = 0;
                        }
                    }
                    if let Value::Inst(root) = v {
                        self.state[root as usize] = 3;
                    }
                }
                ok
            }

            fn is_uniform(&mut self, v: Value, depth: u16) -> bool {
                if depth >= 1024 {
                    return false;
                }
                let m = self.m;
                match v {
                    Value::Const(c) => match &m.consts[c as usize] {
                        super::ConstDef::Undef(_) => false,
                        super::ConstDef::Aggregate(_, elems) => {
                            elems.iter().all(|&e| self.is_uniform(e, depth + 1))
                        }
                        super::ConstDef::Int(..)
                        | super::ConstDef::Float(..)
                        | super::ConstDef::Null(..)
                        | super::ConstDef::DataI32(..) => true,
                    },
                    Value::Global(_) | Value::Func(_) => false,
                    Value::Inst(i) => {
                        let idx = i as usize;
                        match self.state[idx] {
                            2 => return true,
                            3 => return false,
                            1 => return true, // Optimistically assume cycle; committed only if whole closure succeeds.
                            _ => {}
                        }
                        if self.tentative.len() >= 1024 {
                            return false;
                        }
                        self.state[idx] = 1;
                        self.tentative.push(i);
                        let res = self.eval_inst(i, depth + 1);
                        if !res {
                            self.state[idx] = 3;
                        }
                        res
                    }
                }
            }

            fn eval_inst(&mut self, i: u32, depth: u16) -> bool {
                let m = self.m;
                match &m.insts[i as usize].op {
                    Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) => {
                        self.is_uniform(*a, depth) && self.is_uniform(*b, depth)
                    }
                    Op::Cast(_, v, _) | Op::Extract(v, _) => self.is_uniform(*v, depth),
                    Op::Select(c, t, f) => {
                        self.is_uniform(*c, depth)
                            && self.is_uniform(*t, depth)
                            && self.is_uniform(*f, depth)
                    }
                    Op::Gep(base, idx) => {
                        (matches!(*base, Value::Global(_)) || self.is_uniform(*base, depth))
                            && idx.iter().all(|&x| self.is_uniform(x, depth))
                    }
                    Op::Load(ptr, _) => {
                        let Value::Inst(gi) = *ptr else { return false };
                        let Op::Gep(Value::Global(g), idx) = &m.insts[gi as usize].op else {
                            return false;
                        };
                        let gd = &m.globals[*g as usize];
                        gd.constant
                            && gd.name == "ucl_rodata"
                            && idx.iter().all(|&x| self.is_uniform(x, depth))
                    }
                    Op::Phi(inc) => self.eval_phi(i, inc, depth),
                    Op::Call(f, args) => self.eval_call(i, *f, args, depth),
                    Op::Alloca(..)
                    | Op::Store(..)
                    | Op::AtomicRmw(..)
                    | Op::CmpXchg(..)
                    | Op::Br(..)
                    | Op::CondBr(..)
                    | Op::Switch(..)
                    | Op::Ret
                    | Op::Unreachable => false,
                }
            }

            fn eval_phi(&mut self, i: u32, inc: &[(Value, Block)], depth: u16) -> bool {
                let m = self.m;
                let b = self.inst_block[i as usize];
                if b == usize::MAX || b == 0 || inc.is_empty() {
                    return false;
                }
                let Some(dom) = self.idom[b] else { return false };
                if dom == b {
                    return false;
                }
                for &(val, pred) in inc {
                    let pu = pred.0 as usize;
                    if pu >= self.reach.len() || !self.reach[pu] {
                        return false;
                    }
                    if !self.is_uniform(val, depth) {
                        return false;
                    }
                }
                // Walk backward from every incoming predecessor to `dom = idom[b]`, collecting
                // branch/switch conditions before recursing so `block_stamp` is never re-entered.
                if self.cur_stamp == u32::MAX {
                    self.block_stamp.fill(0);
                    self.cur_stamp = 1;
                } else {
                    self.cur_stamp += 1;
                }
                let stamp = self.cur_stamp;
                let mut work: Vec<usize> = Vec::with_capacity(inc.len());
                for &(_, pred) in inc {
                    let pu = pred.0 as usize;
                    if self.block_stamp[pu] != stamp {
                        self.block_stamp[pu] = stamp;
                        work.push(pu);
                    }
                }
                let mut conds: Vec<Value> = Vec::new();
                let mut steps = 0usize;
                const MAX_PHI_CFG_STEPS: usize = 512;
                let preds = self.preds;
                let reach = self.reach;
                while let Some(u) = work.pop() {
                    steps += 1;
                    if steps > MAX_PHI_CFG_STEPS {
                        return false;
                    }
                    let Some(&term_i) = m.blocks[u].last() else {
                        return false;
                    };
                    match &m.insts[term_i as usize].op {
                        Op::Br(_) => {}
                        Op::CondBr(c, _, _) | Op::Switch(c, _, _) => conds.push(*c),
                        _ => return false,
                    }
                    if u == dom {
                        continue;
                    }
                    let ps = &preds[u];
                    if ps.is_empty() {
                        return false;
                    }
                    for &p in ps {
                        if !reach[p] {
                            return false;
                        }
                        if self.block_stamp[p] != stamp {
                            self.block_stamp[p] = stamp;
                            work.push(p);
                        }
                    }
                }
                for c in conds {
                    if !self.is_uniform(c, depth) {
                        return false;
                    }
                }
                true
            }

            fn heap_written_before(&self, inst_idx: u32, load_slot_idx: Value) -> bool {
                let b = self.inst_block[inst_idx as usize];
                if b == usize::MAX {
                    return true;
                }
                let mut written = self.block_in_write_mask[b];
                let pos = self.inst_pos[inst_idx as usize];
                for &(wpos, wmask) in &self.block_heap_writes[b] {
                    if wpos < pos {
                        written |= wmask;
                    } else {
                        break;
                    }
                }
                if written == 0 {
                    return false;
                }
                (written & heap_slot_alias_mask(self.m, load_slot_idx)) != 0
            }

            fn eval_call(&mut self, inst_idx: u32, f: u32, args: &[Value], depth: u16) -> bool {
                let m = self.m;
                let func = &m.funcs[f as usize];
                let name = func.name.as_str();
                let Some(op) = args.first().and_then(|&a| m.const_u64(a)) else {
                    return false;
                };
                if (name.starts_with("dx.op.groupId.") && op == 94)
                    || (name == "dx.op.waveGetLaneCount" && op == 112)
                {
                    return args[1..].iter().all(|&a| self.is_uniform(a, depth));
                }
                if name == "dx.op.annotateHandle" && op == 216 {
                    return args.get(1).is_some_and(|&h| self.is_uniform(h, depth));
                }
                if name == "dx.op.createHandleFromBinding" && op == 217 {
                    return args.get(2).is_some_and(|&idx| self.is_uniform(idx, depth));
                }
                if name == "dx.op.createHandleFromHeap" && op == 218 {
                    return args.get(1).is_some_and(|&idx| self.is_uniform(idx, depth));
                }
                if name.starts_with("dx.op.rawBufferLoad.") && op == 139 && args.len() >= 4 {
                    let handle = args[1];
                    let byte_off = args[2];
                    let elem_off = args[3];
                    if !(self.is_undef(elem_off) || self.is_uniform(elem_off, depth)) {
                        return false;
                    }
                    if !self.is_uniform(byte_off, depth) {
                        return false;
                    }
                    let base_h = peel_annotate(m, handle);
                    if self.u0_handles.contains(&base_h) {
                        return true;
                    }
                    if self.static_mem_handles.contains(&base_h) {
                        return !handle_is_coherent_or_rov(m, handle);
                    }
                    if let Value::Inst(hi) = base_h {
                        if let Op::Call(hf, hargs) = &m.insts[hi as usize].op {
                            if m.funcs[*hf as usize].name == "dx.op.createHandleFromHeap"
                                && hargs.len() == 4
                                && m.const_u64(hargs[0]) == Some(218)
                                && m.const_u64(hargs[2]) == Some(0)
                            {
                                // Fail closed on ROV / globallycoherent heap loads (which may poll
                                // cross-wave writes) and whenever any heap store/atomic can reach
                                // this load along the CFG (preventing Volta+ ITS divergent races).
                                if handle_is_coherent_or_rov(m, handle)
                                    || self.heap_written_before(inst_idx, hargs[1])
                                {
                                    return false;
                                }
                                return self.is_uniform(hargs[1], depth);
                            }
                        }
                    }
                    return false;
                }
                if func.attrs == FnAttrs::ReadNone {
                    let pure_math = name.starts_with("dx.op.binary.")
                        || name.starts_with("dx.op.binaryWithTwoOuts.")
                        || name.starts_with("dx.op.binaryWithCarryOrBorrow.")
                        || (name.starts_with("dx.op.unary.") && !matches!(op, 83..=86))
                        || name.starts_with("dx.op.tertiary.")
                        || name.starts_with("dx.op.quaternary.")
                        || name.starts_with("dx.op.dot2.")
                        || name.starts_with("dx.op.dot3.")
                        || name.starts_with("dx.op.dot4.")
                        || name.starts_with("dx.op.dot4AddPacked.")
                        || name.starts_with("dx.op.isSpecialFloat.")
                        || name.starts_with("dx.op.unaryBits.")
                        || name == "dx.op.legacyF16ToF32"
                        || name == "dx.op.legacyF32ToF16"
                        || name.starts_with("dx.op.makeDouble.")
                        || name.starts_with("dx.op.splitDouble.");
                    if pure_math {
                        return args[1..].iter().all(|&a| self.is_uniform(a, depth));
                    }
                }
                false
            }
        }

        let to_flip: Vec<u32> = {
            let mut ctx = UniformityCtx {
                m: self,
                idom: &idom,
                reach: &reach,
                preds: &preds,
                inst_block: &inst_block,
                inst_pos: &inst_pos,
                block_heap_writes: &block_heap_writes,
                block_in_write_mask: &block_in_write_mask,
                u0_handles: &u0_handles,
                static_mem_handles: &static_mem_handles,
                state: vec![0u8; self.insts.len()],
                tentative: Vec::new(),
                block_stamp: vec![0u32; nblocks],
                cur_stamp: 0,
            };
            candidates
                .into_iter()
                .filter_map(|(inst_idx, idx_val)| ctx.query_uniform(idx_val).then_some(inst_idx))
                .collect()
        };

        let promoted = to_flip.len();
        if !to_flip.is_empty() {
            let i1_false = self.i1c(false);
            for inst_idx in to_flip {
                if let Op::Call(_, args) = &mut self.insts[inst_idx as usize].op {
                    if args.len() == 4 {
                        args[3] = i1_false;
                    }
                }
            }
        }
        // Block-local CSE of identical `(index, is_sampler, nonUniform)` `createHandleFromHeap`
        // and `(handle, props)` `annotateHandle` calls (preserving RDNA4 block-locality).
        self.cse_block_local_heap_handles(&order);
        (promoted, total_candidates)
    }

    fn cse_block_local_heap_handles(&mut self, order: &[u32]) {
        let mut repl: FxHashMap<u32, Value> = FxHashMap::default();
        let mut dead: Vec<bool> = vec![false; self.insts.len()];
        let mut any_cse = false;
        for &b in order {
            let mut seen: FxHashMap<(u32, Vec<Value>), Value> = FxHashMap::default();
            let len = self.blocks[b as usize].len();
            for pos in 0..len {
                let i = self.blocks[b as usize][pos];
                if !repl.is_empty() {
                    self.insts[i as usize].op.map_operands(|v| match v {
                        Value::Inst(j) => repl.get(&j).copied().unwrap_or(v),
                        _ => v,
                    });
                }
                let Op::Call(f, args) = &self.insts[i as usize].op else { continue };
                let fname = self.funcs[*f as usize].name.as_str();
                if fname != "dx.op.createHandleFromHeap" && fname != "dx.op.annotateHandle" {
                    continue;
                }
                let key = (*f, args.clone());
                if let Some(&prev) = seen.get(&key) {
                    repl.insert(i, prev);
                    dead[i as usize] = true;
                    any_cse = true;
                } else {
                    seen.insert(key, Value::Inst(i));
                }
            }
        }
        if any_cse {
            for &b in order {
                for &i in &self.blocks[b as usize] {
                    if !dead[i as usize] {
                        self.insts[i as usize].op.map_operands(|v| match v {
                            Value::Inst(j) => repl.get(&j).copied().unwrap_or(v),
                            _ => v,
                        });
                    }
                }
                self.blocks[b as usize].retain(|&i| !dead[i as usize]);
            }
        }
    }
}

/// The value `v` stands for after replacements (path-compressing the chain).
fn resolve(repl: &mut [Option<Value>], v: Value) -> Value {
    let mut r = v;
    while let Value::Inst(i) = r {
        match repl[i as usize] {
            Some(n) => r = n,
            None => break,
        }
    }
    let mut c = v;
    while let Value::Inst(i) = c {
        match repl[i as usize] {
            Some(n) if n != r => {
                repl[i as usize] = Some(r);
                c = n;
            }
            _ => break,
        }
    }
    r
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-dxil")]
    use super::*;

    fn count_calls(m: &Module, target_fn: u32) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| b.iter())
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if f == target_fn))
            .count()
    }

    #[test]
    fn a_pointer_to_storage_is_made_again_in_each_block() {
        let mut m = Module::new();
        m.define_entry("main");
        let i32t = m.i32();
        let arr = m.array(2, i32t);
        let g = m.global("ucl_xs", arr, 3, None, false, 4);
        let (zero, one) = (m.i32c(0), m.i32c(1));
        let lane_ty = m.func_ty(i32t, &[]);
        let lane_fn = m.declare("dx.op.waveGetLaneIndex", lane_ty, FnAttrs::ReadNone);
        let next = m.new_block();
        let done = m.new_block();
        let b = m.entry_block();
        m.set_block(b);
        let lane = m.call(lane_fn, &[]);
        let go = m.cmp(Pred::Eq, lane, zero);
        for to in [Some(next), None] {
            let p = m.gep(g, &[zero, one]);
            m.store(p, zero, 4);
            let q = m.gep(g, &[zero, one]);
            m.store(q, one, 4);
            match to {
                Some(to) => {
                    m.cond_br(go, to, done);
                    m.set_block(to);
                }
                None => m.br(done),
            }
        }
        m.set_block(done);
        m.ret();
        m.optimize();
        let geps = |b: &Vec<u32>| b.iter().filter(|&&i| matches!(m.insts[i as usize].op, Op::Gep(..))).count();
        assert_eq!(m.blocks.iter().map(geps).collect::<Vec<_>>(), [1, 1, 0]);
    }

    #[test]
    fn block_cse_invalidates_wave_and_quad_calls_across_discard() {
        let build = |op_name: &str, with_discard: bool| -> (Module, u32) {
            let mut m = Module::new();
            m.define_entry("main");
            let b = m.entry_block();
            m.set_block(b);

            let void = m.void();
            let i1 = m.i1();
            let i32t = m.i32();

            let wave_ty = m.func_ty(i32t, &[i32t, i1]);
            let wave_fn = m.declare(op_name, wave_ty, FnAttrs::NoUnwind);
            let discard_ty = m.func_ty(void, &[i32t, i1]);
            let discard_fn = m.declare("dx.op.discard", discard_ty, FnAttrs::NoUnwind);
            let sink_ty = m.func_ty(void, &[i32t, i32t]);
            let sink_fn = m.declare("dx.op.storeOutput.i32", sink_ty, FnAttrs::NoUnwind);

            let c_op = m.i32c(116);
            let c_true = m.i1c(true);
            let c_discard_op = m.i32c(82);

            let first = m.call(wave_fn, &[c_op, c_true]);
            if with_discard {
                m.call(discard_fn, &[c_discard_op, c_true]);
            }
            let second = m.call(wave_fn, &[c_op, c_true]);
            m.call(sink_fn, &[first, second]);
            m.ret();
            m.optimize();
            (m, wave_fn)
        };

        // Without `dx.op.discard`, identical wave/quad calls in the same block still CSE to 1.
        let (m_no_discard, f_no_discard) = build("dx.op.waveActiveBallot", false);
        assert_eq!(count_calls(&m_no_discard, f_no_discard), 1);

        // Across `dx.op.discard`, active lanes change so both calls must be preserved.
        for op_name in ["dx.op.waveActiveBallot", "dx.op.quadReadLaneAt"] {
            let (m_with_discard, f_with_discard) = build(op_name, true);
            assert_eq!(
                count_calls(&m_with_discard, f_with_discard),
                2,
                "{op_name} must not be CSE-merged across dx.op.discard"
            );
        }
    }

    fn reachable_blocks(m: &Module) -> usize {
        m.block_layout().0.len()
    }

    #[test]
    fn simplify_cfg_collapses_trampoline_chain_and_merges_linear_blocks() {
        let mut m = Module::new();
        m.define_entry("main");
        let entry = m.entry_block();
        let t1 = m.new_block();
        let t2 = m.new_block();
        let mid = m.new_block();
        let exit = m.new_block();

        let void = m.void();
        let i32t = m.i32();
        let sink_ty = m.func_ty(void, &[i32t]);
        let sink = m.declare("dx.op.storeOutput.i32", sink_ty, FnAttrs::NoUnwind);

        m.set_block(entry);
        let c7 = m.i32c(7);
        m.br(t1);

        m.set_block(t1);
        m.br(t2);

        m.set_block(t2);
        m.br(mid);

        m.set_block(mid);
        let p = m.phi(i32t);
        m.add_incoming(p, c7, t2);
        let c3 = m.i32c(3);
        let sum = m.bin(BinOp::Add, p, c3);
        m.br(exit);

        m.set_block(exit);
        m.call(sink, &[sum]);
        m.ret();

        m.optimize();
        assert_eq!(reachable_blocks(&m), 1, "entire linear trampoline chain should collapse into entry");
        let order: Vec<u32> = m.block_layout().0.into_iter().map(|b| b as u32).collect();
        assert!(m.uses_well_formed(&order));
        assert_eq!(count_calls(&m, sink), 1);
    }

    #[test]
    fn simplify_cfg_keeps_preserved_block_boundary() {
        let mut m = Module::new();
        m.define_entry("main");
        let entry = m.entry_block();
        let guarded = m.new_block();
        let exit = m.new_block();
        m.preserve_block_boundary(guarded);

        let void = m.void();
        let sink_ty = m.func_ty(void, &[]);
        let sink = m.declare("dx.op.storeOutput.i32", sink_ty, FnAttrs::NoUnwind);

        m.set_block(entry);
        m.br(guarded);
        m.set_block(guarded);
        m.call(sink, &[]);
        m.br(exit);
        m.set_block(exit);
        m.ret();

        m.optimize();
        assert_eq!(reachable_blocks(&m), 2, "preserved boundary should survive linear block merging");
    }

    #[test]
    fn simplify_cfg_preserves_phi_conflict_trampoline() {
        let mut m = Module::new();
        m.define_entry("main");
        let entry = m.entry_block();
        let tramp = m.new_block();
        let join = m.new_block();

        let void = m.void();
        let i32t = m.i32();
        let src_ty = m.func_ty(i32t, &[]);
        let src = m.declare("dx.op.waveGetLaneIndex", src_ty, FnAttrs::ReadNone);
        let sink_ty = m.func_ty(void, &[i32t]);
        let sink = m.declare("dx.op.storeOutput.i32", sink_ty, FnAttrs::NoUnwind);

        m.set_block(entry);
        let lane = m.call(src, &[]);
        let z = m.i32c(0);
        let cond = m.cmp(Pred::Eq, lane, z);
        let v1 = m.i32c(1);
        let v2 = m.i32c(2);
        m.cond_br(cond, tramp, join);

        m.set_block(tramp);
        m.br(join);

        m.set_block(join);
        let p = m.phi(i32t);
        m.add_incoming(p, v1, entry);
        m.add_incoming(p, v2, tramp);
        m.call(sink, &[p]);
        m.ret();

        m.optimize();
        // `tramp` cannot be bypassed because `entry` already feeds a different value into `join`'s phi.
        assert_eq!(reachable_blocks(&m), 3);
        let order: Vec<u32> = m.block_layout().0.into_iter().map(|b| b as u32).collect();
        assert!(m.uses_well_formed(&order));
    }

    #[test]
    fn simplify_cfg_collapses_same_target_cond_br_and_switch() {
        let mut m = Module::new();
        m.define_entry("main");
        let entry = m.entry_block();
        let mid = m.new_block();
        let exit = m.new_block();

        let void = m.void();
        let i32t = m.i32();
        let src_ty = m.func_ty(i32t, &[]);
        let src = m.declare("dx.op.waveGetLaneIndex", src_ty, FnAttrs::ReadNone);
        let sink_ty = m.func_ty(void, &[i32t]);
        let sink = m.declare("dx.op.storeOutput.i32", sink_ty, FnAttrs::NoUnwind);

        m.set_block(entry);
        let lane = m.call(src, &[]);
        let z = m.i32c(0);
        let c1 = m.i32c(1);
        let cond = m.cmp(Pred::Eq, lane, z);
        let v = m.i32c(42);
        m.cond_br(cond, mid, mid);

        m.set_block(mid);
        let p = m.phi(i32t);
        m.add_incoming(p, v, entry);
        m.add_incoming(p, v, entry);
        m.switch(lane, exit, &[(z, exit), (c1, exit)]);

        m.set_block(exit);
        let p2 = m.phi(i32t);
        m.add_incoming(p2, p, mid);
        m.add_incoming(p2, p, mid);
        m.add_incoming(p2, p, mid);
        m.call(sink, &[p2]);
        m.ret();

        m.optimize();
        assert_eq!(reachable_blocks(&m), 1, "degenerate CondBr and Switch should collapse and merge");
        let order: Vec<u32> = m.block_layout().0.into_iter().map(|b| b as u32).collect();
        assert!(m.uses_well_formed(&order));
        assert_eq!(count_calls(&m, sink), 1);
    }

    #[test]
    fn simplify_cfg_merges_loop_latch_and_rewrites_header_phi() {
        let mut m = Module::new();
        m.define_entry("main");
        let entry = m.entry_block();
        let header = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();

        let void = m.void();
        let i32t = m.i32();
        let sink_ty = m.func_ty(void, &[i32t]);
        let sink = m.declare("dx.op.storeOutput.i32", sink_ty, FnAttrs::NoUnwind);

        m.set_block(entry);
        let z = m.i32c(0);
        let one = m.i32c(1);
        let limit = m.i32c(10);
        m.br(header);

        m.set_block(header);
        let iv = m.phi(i32t);
        m.add_incoming(iv, z, entry);
        m.br(latch);

        m.set_block(latch);
        let next = m.bin(BinOp::Add, iv, one);
        m.add_incoming(iv, next, latch);
        let cont = m.cmp(Pred::ULt, next, limit);
        m.cond_br(cont, header, exit);

        m.set_block(exit);
        m.call(sink, &[next]);
        m.ret();

        m.optimize();
        // `latch` merges into `header`, leaving `entry`, `header` (self-loop), `exit`.
        assert_eq!(reachable_blocks(&m), 3);
        let order: Vec<u32> = m.block_layout().0.into_iter().map(|b| b as u32).collect();
        assert!(m.uses_well_formed(&order));
        // Header phi's backedge predecessor must now be `header` itself.
        let Value::Inst(iv_i) = iv else { unreachable!() };
        let Op::Phi(inc) = &m.insts[iv_i as usize].op else { panic!("expected phi") };
        assert!(inc.iter().any(|&(_, b)| b == header), "header phi backedge should point to header after latch merge");
        assert!(!inc.iter().any(|&(_, b)| b == latch), "merged latch must not remain in header phi");
    }

    #[test]
    fn trivial_loop_phi_keeps_backedge_definition_after_header_uses() {
        let mut m = Module::new();
        m.define_entry("main");
        let entry = m.entry_block();
        let header = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();

        let void = m.void();
        let i32t = m.i32();
        let sink_ty = m.func_ty(void, &[i32t]);
        let sink = m.declare("dx.op.storeOutput.i32", sink_ty, FnAttrs::NoUnwind);

        m.set_block(entry);
        let one = m.i32c(1);
        let limit = m.i32c(10);
        m.br(header);

        m.set_block(header);
        let iv = m.phi(i32t);
        m.add_incoming(iv, iv, entry);
        m.br(latch);

        m.set_block(latch);
        let next = m.bin(BinOp::Add, iv, one);
        m.add_incoming(iv, next, latch);
        let cont = m.cmp(Pred::ULt, next, limit);
        m.cond_br(cont, header, exit);

        m.set_block(exit);
        m.call(sink, &[next]);
        m.ret();

        m.optimize();
        let order: Vec<u32> = m.block_layout().0.into_iter().map(|b| b as u32).collect();
        assert!(m.uses_well_formed(&order));
        let Value::Inst(iv_i) = iv else { unreachable!() };
        assert!(m.blocks.iter().any(|b| b.contains(&iv_i)), "the backedge value cannot replace the header phi");
    }

    #[test]
    fn simplify_cfg_does_not_inflate_multi_pred_phi_trampoline() {
        let mut m = Module::new();
        m.define_entry("main");
        let entry = m.entry_block();
        let left = m.new_block();
        let right = m.new_block();
        let other = m.new_block();
        let tramp = m.new_block();
        let join = m.new_block();

        let void = m.void();
        let i32t = m.i32();
        let src_ty = m.func_ty(i32t, &[]);
        let src = m.declare("dx.op.waveGetLaneIndex", src_ty, FnAttrs::ReadNone);
        let sink_ty = m.func_ty(void, &[i32t]);
        let sink = m.declare("dx.op.storeOutput.i32", sink_ty, FnAttrs::NoUnwind);

        m.set_block(entry);
        let lane = m.call(src, &[]);
        let c0 = m.i32c(0);
        let c1 = m.i32c(1);
        let v1 = m.i32c(11);
        let v2 = m.i32c(22);
        m.switch(lane, other, &[(c0, left), (c1, right)]);

        m.set_block(left);
        m.call(sink, &[c0]);
        m.br(tramp);

        m.set_block(right);
        m.call(sink, &[c1]);
        m.br(tramp);

        m.set_block(other);
        m.br(join);

        m.set_block(tramp);
        m.br(join);

        m.set_block(join);
        let p = m.phi(i32t);
        m.add_incoming(p, v1, tramp);
        m.add_incoming(p, v2, other);
        m.call(sink, &[p]);
        m.ret();

        m.optimize();
        // `other` (1 pred -> phi) IS bypassed into `entry -> join`, while `tramp` (2 preds -> phi) stays
        // so `join`'s phi stays at 2 entries instead of growing to 3.
        let Value::Inst(p_i) = p else { unreachable!() };
        let Op::Phi(inc) = &m.insts[p_i as usize].op else { panic!("expected phi") };
        assert_eq!(inc.len(), 2);
        let order: Vec<u32> = m.block_layout().0.into_iter().map(|b| b as u32).collect();
        assert!(m.uses_well_formed(&order));
    }

    #[test]
    fn simplify_op_folds_bitmasks_double_xor_and_all_ones_or() {
        let mut m = Module::new();
        m.define_entry("main");
        let entry = m.entry_block();
        m.set_block(entry);

        let void = m.void();
        let i32t = m.i32();
        let src_ty = m.func_ty(i32t, &[]);
        let src = m.declare("dx.op.waveGetLaneIndex", src_ty, FnAttrs::ReadNone);
        let sink_ty = m.func_ty(void, &[i32t]);
        let sink = m.declare("dx.op.storeOutput.i32", sink_ty, FnAttrs::NoUnwind);

        let x = m.call(src, &[]);
        let c0 = m.i32c(0);
        let c2 = m.i32c(2);
        let c24 = m.i32c(24);
        let all = m.i32c(u32::MAX);
        let mff = m.i32c(0xFF);
        let mhi = m.i32c(0xFFFF_0000);
        let mlo = m.i32c(0x0000_FFFF);
        let align4 = m.i32c(!3u32);
        let low2 = m.i32c(3);
        let k = m.i32c(0xA5A5_5A5A);

        // 1. All-ones `or` absorption + `ashr 0, x -> 0`
        let or_all = m.bin(BinOp::Or, x, all);
        let ashr_z = m.bin(BinOp::AShr, c0, x);
        // 2. Double `xor` cancellation
        let x1 = m.bin(BinOp::Xor, x, k);
        let x2 = m.bin(BinOp::Xor, x1, k);
        // 3. Redundant and disjoint masks on `lshr`
        let shr = m.bin(BinOp::LShr, x, c24);
        let shr_keep = m.bin(BinOp::And, shr, mff);
        let shr_zero = m.bin(BinOp::And, shr, mhi);
        // 4. Redundant and disjoint masks on `shl`
        let shl = m.bin(BinOp::Shl, x, c2);
        let shl_keep = m.bin(BinOp::And, shl, align4);
        let shl_zero = m.bin(BinOp::And, shl, low2);
        // 5. Nested `and` / `or` masks
        let a1 = m.bin(BinOp::And, x, mff);
        let a_keep = m.bin(BinOp::And, a1, mlo);
        let a_zero = m.bin(BinOp::And, a1, mhi);
        let o1 = m.bin(BinOp::Or, x, mlo);
        let o_keep = m.bin(BinOp::Or, o1, mff);
        let o_all = m.bin(BinOp::Or, o1, mhi);
        // 6. Mask on `zext(i1)`
        let cond = m.cmp(Pred::Eq, x, c0);
        let z = m.cast(CastOp::ZExt, cond, i32t);
        let z_keep = m.bin(BinOp::And, z, mff);
        let z_zero = m.bin(BinOp::And, z, mhi);

        for v in [or_all, ashr_z, x2, shr_keep, shr_zero, shl_keep, shl_zero, a_keep, a_zero, o_keep, o_all, z_keep, z_zero] {
            m.call(sink, &[v]);
        }
        m.ret();
        m.optimize();

        let args: Vec<Value> = m.blocks[entry.0 as usize]
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, a) if *f == sink => Some(a[0]),
                _ => None,
            })
            .collect();
        assert_eq!(args.len(), 13);
        assert_eq!(m.const_u64(args[0]), Some(u32::MAX as u64), "or(x, ~0) -> ~0");
        assert_eq!(m.const_u64(args[1]), Some(0), "ashr(0, x) -> 0");
        assert_eq!(args[2], x, "xor(xor(x, k), k) -> x");
        assert_eq!(args[3], shr, "and(lshr(x, 24), 0xFF) -> lshr(x, 24)");
        assert_eq!(m.const_u64(args[4]), Some(0), "and(lshr(x, 24), 0xFFFF0000) -> 0");
        assert_eq!(args[5], shl, "and(shl(x, 2), !3) -> shl(x, 2)");
        assert_eq!(m.const_u64(args[6]), Some(0), "and(shl(x, 2), 3) -> 0");
        assert_eq!(args[7], a1, "and(and(x, 0xFF), 0xFFFF) -> and(x, 0xFF)");
        assert_eq!(m.const_u64(args[8]), Some(0), "and(and(x, 0xFF), 0xFFFF0000) -> 0");
        assert_eq!(args[9], o1, "or(or(x, 0xFFFF), 0xFF) -> or(x, 0xFFFF)");
        assert_eq!(m.const_u64(args[10]), Some(u32::MAX as u64), "or(or(x, 0xFFFF), 0xFFFF0000) -> ~0");
        assert_eq!(args[11], z, "and(zext(i1), 0xFF) -> zext(i1)");
        assert_eq!(m.const_u64(args[12]), Some(0), "and(zext(i1), 0xFFFF0000) -> 0");
        let order: Vec<u32> = m.block_layout().0.into_iter().map(|b| b as u32).collect();
        assert!(m.uses_well_formed(&order));
    }
    #[test]
    fn guarded_selects_fold_only_for_same_condition_lane_local_uses() {
        let mut m = Module::new();
        m.define_entry("main");
        let entry = m.entry_block();
        m.set_block(entry);

        let void = m.void();
        let i32t = m.i32();
        let src_ty = m.func_ty(i32t, &[]);
        let src = m.declare("dx.op.waveGetLaneIndex", src_ty, FnAttrs::ReadNone);
        let sink_ty = m.func_ty(void, &[i32t]);
        let sink = m.declare("dx.op.storeOutput.i32", sink_ty, FnAttrs::NoUnwind);

        let x = m.call(src, &[]);
        let (one, three, five, sentinel) = (m.i32c(1), m.i32c(3), m.i32c(5), m.i32c(0xA5A5_5A5A));
        let exec = m.cmp(Pred::ULt, x, five);
        let old = m.bin(BinOp::Xor, x, sentinel);
        let current = m.bin(BinOp::Add, x, one);
        let saved = m.select(exec, current, old);
        let product = m.bin(BinOp::Mul, saved, three);
        let guarded = m.select(exec, product, saved);

        // A second preserved value is read by an all-lane observer and must remain intact.
        let must_stay = m.select(exec, current, x);
        let all_lane_use = m.bin(BinOp::Sub, must_stay, one);
        m.call(sink, &[guarded]);
        m.call(sink, &[all_lane_use]);
        m.ret();
        m.optimize();

        let Value::Inst(guarded_i) = guarded else { panic!() };
        let Value::Inst(product_i) = product else { panic!() };
        assert!(matches!(m.insts[guarded_i as usize].op, Op::Select(c, t, f) if c == exec && t == product && f == old));
        assert!(matches!(m.insts[product_i as usize].op, Op::Bin(BinOp::Mul, a, b, 0) if (a, b) == (current, three) || (a, b) == (three, current)));
        let body = &m.blocks[entry.0 as usize];
        let present = |v: Value| matches!(v, Value::Inst(i) if body.contains(&i));
        assert!(!present(saved), "the EXEC-preservation select should have no uses");
        assert!(present(must_stay), "an all-lane use must retain its preservation select");
        let order: Vec<u32> = m.block_layout().0.into_iter().map(|b| b as u32).collect();
        assert!(m.uses_well_formed(&order));
    }

    #[test]
    fn constant_conditional_removes_edge_and_trivial_phi() {
        let mut m = Module::new();
        let yes = m.new_block();
        let no = m.new_block();
        let join = m.new_block();
        let i32 = m.i32();
        let slot = m.alloca(i32, 4);
        let one = m.i32c(1);
        let cond = m.cmp(Pred::Eq, one, one);
        m.cond_br(cond, yes, no);
        m.set_block(yes);
        let live = m.i32c(7);
        m.br(join);
        m.set_block(no);
        let dead = m.i32c(9);
        m.br(join);
        m.set_block(join);
        let phi = m.phi(i32);
        m.add_incoming(phi, live, yes);
        m.add_incoming(phi, dead, no);
        m.store(slot, phi, 4);
        m.ret();

        m.optimize();

        let reachable = m.block_layout().0;
        assert!(reachable.iter().all(|&b| !m.blocks[b].iter().any(|&i| matches!(m.insts[i as usize].op, Op::CondBr(..)))));
        assert!(m.blocks[no.0 as usize].is_empty());
        assert!(!m.blocks[join.0 as usize].iter().any(|&i| matches!(m.insts[i as usize].op, Op::Phi(_))));
    }

    #[test]
    fn constant_switch_keeps_only_the_selected_predecessor() {
        let mut m = Module::new();
        let default = m.new_block();
        let selected = m.new_block();
        let join = m.new_block();
        let one = m.i32c(1);
        let two = m.i32c(2);
        let selector = m.bin(BinOp::Add, one, one);
        m.switch(selector, default, &[(two, selected)]);
        m.set_block(default);
        m.br(join);
        m.set_block(selected);
        m.br(join);
        m.set_block(join);
        m.ret();

        m.optimize();

        let reachable = m.block_layout().0;
        assert!(reachable.iter().all(|&b| !m.blocks[b].iter().any(|&i| matches!(m.insts[i as usize].op, Op::Switch(..)))));
        assert!(m.blocks[default.0 as usize].is_empty());
    }

    #[test]
    fn branch_xor_true_uses_the_original_predicate_and_exchanges_targets() {
        for reverse in [false, true] {
            let mut m = Module::new();
            let yes = m.new_block();
            let no = m.new_block();
            let i1 = m.i1();
            let ptr = m.alloca(i1, 1);
            let cond = m.load(ptr, 1);
            let one = m.i1c(true);
            let neg = if reverse { m.bin(BinOp::Xor, one, cond) } else { m.bin(BinOp::Xor, cond, one) };
            m.cond_br(neg, yes, no);
            m.set_block(yes);
            m.ret();
            m.set_block(no);
            m.ret();
            m.optimize();
            let last = *m.blocks[0].last().unwrap() as usize;
            assert!(matches!(m.insts[last].op, Op::CondBr(x, t, f) if (x,t,f) == (cond,no,yes)));
            assert!(!m.blocks[0].iter().any(|&i| matches!(m.insts[i as usize].op, Op::Bin(BinOp::Xor, ..))));
            m.optimize();
            let last = *m.blocks[0].last().unwrap() as usize;
            assert!(matches!(m.insts[last].op, Op::CondBr(x, t, f) if (x, t, f) == (cond, no, yes)));
        }
    }

    #[test]
    fn inverted_predicate_excludes_integer_and_dynamic_xors() {
        let mut m = Module::new();
        let i32 = m.i32();
        let ptr = m.alloca(i32, 4);
        let n = m.load(ptr, 4);
        let one = m.i32c(1);
        let x = m.bin(BinOp::Xor, n, one);
        assert_eq!(m.inverted_predicate(x), None);
        let i1 = m.i1();
        let p = m.alloca(i1, 1);
        let q = m.alloca(i1, 1);
        let a = m.load(p, 1);
        let b = m.load(q, 1);
        let x = m.bin(BinOp::Xor, a, b);
        assert_eq!(m.inverted_predicate(x), None);
        let one = m.i1c(true);
        let x = m.bin_flags(BinOp::Xor, a, one, 1);
        assert_eq!(m.inverted_predicate(x), None);
    }

    #[test]
    fn branch_condition_folds_a_dominated_branch() {
        let mut m = Module::new();
        let yes = m.new_block();
        let no = m.new_block();
        let proven = m.new_block();
        let impossible = m.new_block();
        let i1 = m.i1();
        let condition = m.alloca(i1, 1);
        let condition = m.load(condition, 1);
        m.cond_br(condition, yes, no);
        m.set_block(yes);
        m.cond_br(condition, proven, impossible);
        m.set_block(no);
        m.ret();
        m.set_block(proven);
        m.ret();
        m.set_block(impossible);
        m.ret();

        m.optimize();

        assert!(m.blocks[impossible.0 as usize].is_empty());
        assert!(m.blocks[yes.0 as usize]
            .iter()
            .all(|&i| !matches!(m.insts[i as usize].op, Op::CondBr(..))));
    }

    #[test]
    fn branch_condition_is_dropped_when_paths_reconverge() {
        let mut m = Module::new();
        let yes = m.new_block();
        let no = m.new_block();
        let join = m.new_block();
        let a = m.new_block();
        let b = m.new_block();
        let i1 = m.i1();
        let condition = m.alloca(i1, 1);
        let condition = m.load(condition, 1);
        m.cond_br(condition, yes, no);
        m.set_block(yes);
        m.br(join);
        m.set_block(no);
        m.br(join);
        m.set_block(join);
        m.cond_br(condition, a, b);
        m.set_block(a);
        m.ret();
        m.set_block(b);
        m.ret();

        m.optimize();

        let reachable = m.block_layout().0;
        assert!(reachable.contains(&(a.0 as usize)));
        assert!(reachable.contains(&(b.0 as usize)));
        assert!(reachable.iter().any(|&block| m.blocks[block]
            .iter()
            .any(|&i| matches!(m.insts[i as usize].op, Op::CondBr(..)))));
    }

    #[test]
    fn edge_trim_keeps_a_loop_phi_backedge() {
        let mut m = Module::new();
        let entry = m.entry_block();
        let dead = m.new_block();
        let lp = m.new_block();
        let exit = m.new_block();
        let i32 = m.i32();
        let i1 = m.i1();
        let result = m.alloca(i32, 4);
        let loop_cond = m.alloca(i1, 1);
        let zero = m.i32c(0);
        let one = m.i32c(1);
        let always = m.cmp(Pred::Eq, one, one);
        m.cond_br(always, lp, dead);
        m.set_block(dead);
        let discarded = m.i32c(99);
        m.br(lp);
        m.set_block(lp);
        let phi = m.phi(i32);
        m.add_incoming(phi, zero, entry);
        m.add_incoming(phi, discarded, dead);
        let next = m.bin(BinOp::Add, phi, one);
        m.add_incoming(phi, next, lp);
        let again = m.load(loop_cond, 1);
        m.cond_br(again, lp, exit);
        m.set_block(exit);
        m.store(result, phi, 4);
        m.ret();

        m.optimize();

        assert!(m.blocks[dead.0 as usize].is_empty());
        let incoming = m.phi_incoming(phi);
        assert_eq!(incoming.len(), 2);
        assert!(incoming.iter().any(|p| p.1 == entry));
        assert!(incoming.iter().any(|p| p.1 == lp));
    }

    #[test]
    fn dead_branch_i64_and_heap_handle_do_not_leave_stale_shader_flags() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::shader::{Feature, Shader};
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let live = s.m.new_block();
        let dead = s.m.new_block();
        let one = s.m.i32c(1);
        let cond = s.m.cmp(Pred::Eq, one, one);
        s.m.cond_br(cond, live, dead);
        s.m.set_block(dead);
        let i64 = s.m.i64();
        let z64 = s.m.cast(CastOp::ZExt, one, i64);
        let _ = s.m.bin(BinOp::Add, z64, z64);
        s.require(Feature::Int64Ops);
        let _ = s.handle_from_heap(one, false, false);
        s.m.ret();
        s.m.set_block(live);
        s.m.ret();

        s.m.optimize();
        s.infer_type_features();
        assert!(!s.features.contains(&Feature::Int64Ops), "pruned i64 branch must clear Int64Ops");
        assert!(!s.features.contains(&Feature::ResourceHeapIndexing), "pruned heap handle must clear ResourceHeapIndexing");
    }

    /// A constant switch with two cases to one block folds to one branch: the target's phi keeps
    /// one entry from it (an entry per edge, as `simplify_cfg` keeps them), not one per case.
    #[test]
    fn a_constant_switch_with_two_cases_to_one_block_leaves_one_phi_entry() {
        let mut m = Module::new();
        m.define_entry("main");
        let entry = m.entry_block();
        let header = m.new_block();
        let latch = m.new_block();
        let other = m.new_block();
        let exit = m.new_block();
        let void = m.void();
        let i32t = m.i32();
        let src_ty = m.func_ty(i32t, &[]);
        let src = m.declare("dx.op.waveGetLaneIndex", src_ty, FnAttrs::ReadNone);
        let sink_ty = m.func_ty(void, &[i32t]);
        let sink = m.declare("dx.op.storeOutput.i32", sink_ty, FnAttrs::NoUnwind);

        m.set_block(entry);
        let lane = m.call(src, &[]);
        let z = m.i32c(0);
        let one = m.i32c(1);
        m.switch(z, other, &[(z, header), (one, header)]);
        m.set_block(other);
        m.br(header);
        // a loop, so the header's phi stays
        m.set_block(header);
        let p = m.phi(i32t);
        m.add_incoming(p, z, entry);
        m.add_incoming(p, z, entry);
        m.add_incoming(p, one, other);
        let cond = m.cmp(Pred::Eq, p, lane);
        m.cond_br(cond, exit, latch);
        m.set_block(latch);
        let next = m.bin(BinOp::Add, p, one);
        m.add_incoming(p, next, latch);
        m.br(header);
        m.set_block(exit);
        m.call(sink, &[p]);
        m.ret();

        m.optimize();
        // the loop header: the block that still has a phi
        let (hb, pi) = (0..m.blocks.len())
            .find_map(|b| m.blocks[b].first().filter(|&&i| matches!(m.insts[i as usize].op, Op::Phi(_))).map(|&i| (b, i)))
            .expect("the loop's phi");
        let inc = m.phi_incoming(Value::Inst(pi));
        let mut got: Vec<u32> = inc.iter().map(|e| e.1 .0).collect();
        got.sort();
        let want: Vec<u32> = (0..m.blocks.len()).flat_map(|b| std::iter::repeat(b as u32).take(m.count_term_edges(b, Block(hb as u32)))).collect();
        assert_eq!(got, want, "one phi entry per edge into the loop header: {inc:?}");
        assert_eq!(got.len(), 2, "the switch's edge and the latch's: {inc:?}");
        let order: Vec<u32> = m.block_layout().0.into_iter().map(|b| b as u32).collect();
        assert!(m.uses_well_formed(&order));
    }

    /// A live 64-bit group-shared atomic keeps `AtomicInt64GroupShared`, the `cmpxchg` (typed
    /// as its `{ i64, i1 }` pair) as well as the `atomicrmw`; a 32-bit one does not set it.
    #[test]
    fn live_64_bit_group_shared_atomics_keep_their_shader_flag() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::module::RmwOp;
        use crate::gpu::dxil::shader::{Feature, Shader};
        for (wide, cmpxchg) in [(true, true), (true, false), (false, true)] {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let elem = if wide { s.m.i64() } else { s.m.i32() };
            let g = s.groupshared("g", elem, 4);
            let zero = s.m.i32c(0);
            let one = s.m.i32c(1);
            let v = if wide { s.m.cast(CastOp::ZExt, one, elem) } else { one };
            if cmpxchg {
                let _ = s.gs_cmpxchg(g, zero, v, v);
            } else {
                let _ = s.gs_atomic(RmwOp::Add, g, zero, v);
            }
            s.m.ret();
            s.m.optimize();
            s.infer_type_features();
            let what = format!("{} {}", if wide { "64-bit" } else { "32-bit" }, if cmpxchg { "cmpxchg" } else { "atomicrmw" });
            assert_eq!(s.features.contains(&Feature::AtomicInt64GroupShared), wide, "{what}");
        }
    }

    #[test]
    fn local_alloca_store_load_forwarding_and_dse() {
        let mut m = Module::new();
        m.define_entry("main");
        let i32 = m.i32();
        let slot = m.alloca(i32, 4);
        let out = m.global("out", i32, 3, None, false, 4);
        let c1 = m.i32c(11);
        let c2 = m.i32c(22);
        m.store(slot, c1, 4);
        let v1 = m.load(slot, 4);
        m.store(slot, c2, 4);
        let v2 = m.load(slot, 4);
        let sum = m.bin(BinOp::Add, v1, v2);
        m.store(out, sum, 4);
        m.ret();

        m.optimize();

        let ops: Vec<&Op> = m.blocks[0].iter().map(|&i| &m.insts[i as usize].op).collect();
        assert!(!ops.iter().any(|op| matches!(op, Op::Alloca(..))), "scalar alloca must be eliminated: {ops:?}");
        assert!(!ops.iter().any(|op| matches!(op, Op::Load(..))), "forwarded loads must be removed: {ops:?}");
        assert!(
            ops.iter().any(|op| matches!(op, Op::Store(p, v, _) if *p == out && m.const_u64(*v) == Some(33))),
            "store must fold forwarded 11 + 22 == 33: {ops:?}"
        );
    }

    #[test]
    fn hoist_entry_readnone_and_keep_heap_handles_unshared() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::shader::Shader;
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let i32 = s.m.i32();
        let cond_ptr = s.m.global("cond", i32, 3, None, false, 4);
        let out = s.m.global("out", i32, 3, None, false, 4);
        let cv = s.m.load(cond_ptr, 4);
        let zero = s.m.i32c(0);
        let cond = s.m.cmp(Pred::Ne, cv, zero);
        let b1 = s.m.new_block();
        let b2 = s.m.new_block();
        let join = s.m.new_block();
        s.m.cond_br(cond, b1, b2);

        s.m.set_block(b1);
        let g1 = s.group_id(0);
        let h1 = s.heap_raw_buffer_uav(zero, false);
        let r1 = s.raw_load(h1, zero, 1)[0];
        let v1 = s.m.bin(BinOp::Add, g1, r1);
        s.m.br(join);

        s.m.set_block(b2);
        let g2 = s.group_id(0);
        let h2 = s.heap_raw_buffer_uav(zero, false);
        let r2 = s.raw_load(h2, zero, 1)[0];
        let v2 = s.m.bin(BinOp::Add, g2, r2);
        s.m.br(join);

        s.m.set_block(join);
        let p = s.m.phi(i32);
        s.m.add_incoming(p, v1, b1);
        s.m.add_incoming(p, v2, b2);
        s.m.store(out, p, 4);
        s.m.ret();

        s.m.optimize();

        let count_calls = |prefix: &str| -> usize {
            s.m.blocks
                .iter()
                .flatten()
                .filter(|&&i| matches!(s.m.insts[i as usize].op, Op::Call(f, _) if s.m.funcs[f as usize].name.starts_with(prefix)))
                .count()
        };
        assert_eq!(count_calls("dx.op.groupId."), 1, "groupId must hoist to entry block");
        assert_eq!(count_calls("dx.op.createHandleFromHeap"), 2, "createHandleFromHeap must stay unshared across blocks for RDNA4");
        assert_eq!(count_calls("dx.op.annotateHandle"), 2, "annotateHandle must stay block-local for RDNA4");
    }

    #[test]
    fn redundant_barriers_eliminated_within_block() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::ops::barrier;
        use crate::gpu::dxil::shader::Shader;
        let mut s = Shader::new(Stage::Compute, (6, 6));
        s.barrier(barrier::ALL_SYNC);
        s.barrier(barrier::GROUP_SYNC);
        s.barrier(barrier::ALL_SYNC);
        s.m.ret();

        s.m.optimize();

        let barriers = s.m.blocks[0]
            .iter()
            .filter(|&&i| matches!(s.m.insts[i as usize].op, Op::Call(f, _) if s.m.funcs[f as usize].name == "dx.op.barrier"))
            .count();
        assert_eq!(barriers, 1, "adjacent covered barriers must collapse to one");
    }

    #[test]
    fn fx_hasher_is_deterministic_and_distinguishes_keys() {
        use std::hash::{Hash, Hasher};

        let hash_of = |v: &dyn Fn(&mut FxHasher)| -> u64 {
            let mut h = FxHasher::default();
            v(&mut h);
            h.finish()
        };

        // Determinism across fresh instances for every write width & tail length (0..=16).
        let sample = b"dxil-opt-fxhash-0123456789";
        for len in 0..=16usize {
            let a = hash_of(&|h| h.write(&sample[..len]));
            let b = hash_of(&|h| h.write(&sample[..len]));
            assert_eq!(a, b, "FxHasher must be deterministic for len={len}");
        }
        assert_ne!(
            hash_of(&|h| h.write(b"abcd")),
            hash_of(&|h| h.write(b"abce")),
            "distinct 4-byte slices must hash differently"
        );
        assert_ne!(
            hash_of(&|h| h.write(b"abcdefgh12345")),
            hash_of(&|h| h.write(b"abcdefgh12346")),
            "distinct 13-byte slices must hash differently"
        );
        assert_eq!(hash_of(&|h| h.write_u32(42)), hash_of(&|h| h.write_u32(42)));
        assert_ne!(hash_of(&|h| h.write_u32(42)), hash_of(&|h| h.write_u32(43)));
        assert_eq!(hash_of(&|h| h.write_u64(0xDEAD_BEEF_CAFE_BABE)), hash_of(&|h| h.write_u64(0xDEAD_BEEF_CAFE_BABE)));
        assert_eq!(hash_of(&|h| h.write_i32(-7)), hash_of(&|h| h.write_i32(-7)));
        assert_eq!(hash_of(&|h| h.write_i64(-99)), hash_of(&|h| h.write_i64(-99)));

        // CseKey must keep uniform and non-uniform partitions distinct in FxHashMap.
        let mut m = Module::new();
        let i32t = m.i32();
        let c0 = m.i32c(0);
        let k_u = CseKey { op: Op::Bin(BinOp::Add, c0, c0, 0), ty: i32t, non_uniform_handle: false };
        let k_nu = CseKey { op: Op::Bin(BinOp::Add, c0, c0, 0), ty: i32t, non_uniform_handle: true };
        assert_ne!(k_u, k_nu);
        let mut h1 = FxHasher::default();
        k_u.hash(&mut h1);
        let mut h2 = FxHasher::default();
        k_nu.hash(&mut h2);
        assert_ne!(h1.finish(), h2.finish());

        let mut map: FxHashMap<CseKey, Value> = FxHashMap::default();
        let v0 = m.i32c(10);
        let v1 = m.i32c(20);
        map.insert(k_u.clone(), v0);
        map.insert(k_nu.clone(), v1);
        assert_eq!(map.len(), 2);
        assert_eq!(map.get(&k_u), Some(&v0));
        assert_eq!(map.get(&k_nu), Some(&v1));
    }

    #[test]
    fn gvn_keeps_uniform_and_nonuniform_handles_separate_and_block_local() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::shader::{kind, RawUav, ResClass, Shader};

        let count_prefix = |m: &Module, prefix: &str| -> usize {
            m.blocks
                .iter()
                .flatten()
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if m.funcs[f as usize].name.starts_with(prefix)))
                .count()
        };

        // 1. Same block: uniform vs non-uniform `createHandleFromHeap` with identical index
        //    must NEVER merge; identical non-uniform pair with no discard merges to 1.
        {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let i32t = s.m.i32();
            let out = s.m.global("out", i32t, 3, None, false, 4);
            let idx = s.thread_id(0);
            let z = s.m.i32c(0);
            let b_u = s.heap_raw_buffer(idx, false, false);
            let b_nu1 = s.heap_raw_buffer(idx, false, true);
            let b_nu2 = s.heap_raw_buffer(idx, false, true);
            let r0 = s.raw_load(b_u, z, 1)[0];
            let r1 = s.raw_load(b_nu1, z, 1)[0];
            let r2 = s.raw_load(b_nu2, z, 1)[0];
            let s01 = s.m.bin(BinOp::Add, r0, r1);
            let sum = s.m.bin(BinOp::Add, s01, r2);
            s.m.store(out, sum, 4);
            s.m.ret();

            s.m.optimize();
            assert_eq!(
                count_prefix(&s.m, "dx.op.createHandleFromHeap"),
                2,
                "uniform and non-uniform heap handles must stay separate while duplicate non-uniform merges"
            );
            assert_eq!(
                count_prefix(&s.m, "dx.op.annotateHandle"),
                2,
                "annotateHandle on uniform vs non-uniform handle must stay separate"
            );
            let order: Vec<u32> = s.m.block_layout().0.into_iter().map(|b| b as u32).collect();
            assert!(s.m.uses_well_formed(&order));
        }

        // 2. Dominating block -> child block: `createHandleFromHeap` and `annotateHandle`
        //    must stay block-local (NOT merged across blocks by dominator-tree GVN).
        {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let i32t = s.m.i32();
            let out = s.m.global("out", i32t, 3, None, false, 4);
            let idx = s.thread_id(0);
            let z = s.m.i32c(0);
            let c1 = s.m.i32c(1);
            let cond = s.m.cmp(Pred::Ne, idx, z);
            let b_dom = s.heap_raw_buffer(idx, false, true);
            let r_dom = s.raw_load(b_dom, z, 1)[0];
            let child = s.m.new_block();
            let done = s.m.new_block();
            s.m.cond_br(cond, child, done);

            s.m.set_block(child);
            let b_child = s.heap_raw_buffer(idx, false, true);
            let r_child = s.raw_load(b_child, c1, 1)[0];
            let sum = s.m.bin(BinOp::Add, r_dom, r_child);
            s.m.store(out, sum, 4);
            s.m.br(done);

            s.m.set_block(done);
            s.m.ret();

            s.m.optimize();
            assert_eq!(
                count_prefix(&s.m, "dx.op.createHandleFromHeap"),
                2,
                "dominator-tree GVN must keep createHandleFromHeap block-local for RDNA4"
            );
            assert_eq!(
                count_prefix(&s.m, "dx.op.annotateHandle"),
                2,
                "dominator-tree GVN must keep annotateHandle block-local for RDNA4"
            );
        }

        // 3. `createHandleFromBinding`: uniform vs non-uniform in same block stay separate,
        //    and non-uniform binding handles in sibling blocks must NOT hoist to entry.
        {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let i32t = s.m.i32();
            let i8t = s.m.i8();
            let out = s.m.global("out", i32t, 3, None, false, 4);
            let tid = s.thread_id(0);
            let z = s.m.i32c(0);
            let c1 = s.m.i32c(1);
            let cond = s.m.cmp(Pred::Ne, tid, z);
            let bind_ty = s.m.named_struct("dx.types.ResBind", &[i32t, i32t, i32t, i8t]);
            let cl = s.m.i8c(ResClass::Srv as u8);
            let bind = s.m.aggregate(bind_ty, &[z, c1, z, cl]);
            let f_false = s.m.i1c(false);
            let f_true = s.m.i1c(true);
            let ht = s.handle_ty;

            let h_u_entry = s.op(217, "createHandleFromBinding", None, ht, &[bind, z, f_false], FnAttrs::ReadNone);
            let h_nu_entry = s.op(217, "createHandleFromBinding", None, ht, &[bind, z, f_true], FnAttrs::ReadNone);
            let a_u = s.annotate(h_u_entry, kind::RAW_BUFFER, 0);
            let a_nu = s.annotate(h_nu_entry, kind::RAW_BUFFER, 0);
            let r_u = s.raw_load(RawUav { handle: a_u, binding: None }, z, 1)[0];
            let r_nu = s.raw_load(RawUav { handle: a_nu, binding: None }, z, 1)[0];
            let base = s.m.bin(BinOp::Add, r_u, r_nu);

            let b1 = s.m.new_block();
            let b2 = s.m.new_block();
            let join = s.m.new_block();
            s.m.cond_br(cond, b1, b2);

            s.m.set_block(b1);
            let h1 = s.op(217, "createHandleFromBinding", None, ht, &[bind, c1, f_true], FnAttrs::ReadNone);
            let a1 = s.annotate(h1, kind::RAW_BUFFER, 0);
            let v1 = s.raw_load(RawUav { handle: a1, binding: None }, z, 1)[0];
            s.m.br(join);

            s.m.set_block(b2);
            let h2 = s.op(217, "createHandleFromBinding", None, ht, &[bind, c1, f_true], FnAttrs::ReadNone);
            let a2 = s.annotate(h2, kind::RAW_BUFFER, 0);
            let v2 = s.raw_load(RawUav { handle: a2, binding: None }, z, 1)[0];
            s.m.br(join);

            s.m.set_block(join);
            let p = s.m.phi(i32t);
            s.m.add_incoming(p, v1, b1);
            s.m.add_incoming(p, v2, b2);
            let res = s.m.bin(BinOp::Add, base, p);
            s.m.store(out, res, 4);
            s.m.ret();

            s.m.optimize();
            // 2 in entry (uniform + non-uniform at idx 0) + 2 in b1/b2 (non-uniform at idx 1, not hoisted) = 4.
            assert_eq!(
                count_prefix(&s.m, "dx.op.createHandleFromBinding"),
                4,
                "uniform and non-uniform binding handles must not merge, and non-uniform bindings must not hoist to entry"
            );
        }

        // 4. Same block across `dx.op.discard`: non-uniform heap handle must NOT merge across discard.
        {
            let mut s = Shader::new(Stage::Pixel, (6, 6));
            let i32t = s.m.i32();
            let void = s.m.void();
            let out = s.m.global("out", i32t, 3, None, false, 4);
            let z = s.m.i32c(0);
            let c1 = s.m.i32c(1);
            let t = s.m.i1c(true);
            let b1 = s.heap_raw_buffer(z, false, true);
            let r1 = s.raw_load(b1, z, 1)[0];
            s.op(82, "discard", None, void, &[t], FnAttrs::NoUnwind);
            let b2 = s.heap_raw_buffer(z, false, true);
            let r2 = s.raw_load(b2, c1, 1)[0];
            let sum = s.m.bin(BinOp::Add, r1, r2);
            s.m.store(out, sum, 4);
            s.m.ret();

            s.m.optimize();
            assert_eq!(
                count_prefix(&s.m, "dx.op.createHandleFromHeap"),
                2,
                "non-uniform heap handle must not merge across dx.op.discard"
            );
        }

        // 5. Uniform `createHandleFromBinding` (`nonUniformIndex = false`) in sibling blocks
        //    still hoists to entry as a single shared handle.
        {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let i32t = s.m.i32();
            let i8t = s.m.i8();
            let out = s.m.global("out", i32t, 3, None, false, 4);
            let tid = s.thread_id(0);
            let z = s.m.i32c(0);
            let c1 = s.m.i32c(1);
            let cond = s.m.cmp(Pred::Ne, tid, z);
            let bind_ty = s.m.named_struct("dx.types.ResBind", &[i32t, i32t, i32t, i8t]);
            let cl = s.m.i8c(ResClass::Srv as u8);
            let bind = s.m.aggregate(bind_ty, &[z, c1, z, cl]);
            let f_false = s.m.i1c(false);
            let ht = s.handle_ty;

            let b1 = s.m.new_block();
            let b2 = s.m.new_block();
            let join = s.m.new_block();
            s.m.cond_br(cond, b1, b2);

            s.m.set_block(b1);
            let h1 = s.op(217, "createHandleFromBinding", None, ht, &[bind, c1, f_false], FnAttrs::ReadNone);
            let a1 = s.annotate(h1, kind::RAW_BUFFER, 0);
            let v1 = s.raw_load(RawUav { handle: a1, binding: None }, z, 1)[0];
            s.m.br(join);

            s.m.set_block(b2);
            let h2 = s.op(217, "createHandleFromBinding", None, ht, &[bind, c1, f_false], FnAttrs::ReadNone);
            let a2 = s.annotate(h2, kind::RAW_BUFFER, 0);
            let v2 = s.raw_load(RawUav { handle: a2, binding: None }, z, 1)[0];
            s.m.br(join);

            s.m.set_block(join);
            let p = s.m.phi(i32t);
            s.m.add_incoming(p, v1, b1);
            s.m.add_incoming(p, v2, b2);
            s.m.store(out, p, 4);
            s.m.ret();

            s.m.optimize();
            assert_eq!(
                count_prefix(&s.m, "dx.op.createHandleFromBinding"),
                1,
                "uniform createHandleFromBinding should hoist to entry block"
            );
            assert_eq!(
                count_prefix(&s.m, "dx.op.annotateHandle"),
                2,
                "annotateHandle must remain block-local even when uniform binding hoists"
            );
        }

        // 6. Dominating `annotateHandle` on a shared uniform handle must NOT CSE into a child block.
        {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let i32t = s.m.i32();
            let out = s.m.global("out", i32t, 3, None, false, 4);
            let tid = s.thread_id(0);
            let z = s.m.i32c(0);
            let c4 = s.m.i32c(4);
            let cond = s.m.cmp(Pred::Ne, tid, z);
            let h_u = s.handle_from_binding(ResClass::Srv, 0, 0, 0, 0);
            let a_dom = s.annotate(h_u, kind::RAW_BUFFER, 0);
            let r_dom = s.raw_load(RawUav { handle: a_dom, binding: None }, z, 1)[0];
            let child = s.m.new_block();
            let done = s.m.new_block();
            s.m.cond_br(cond, child, done);

            s.m.set_block(child);
            let a_child = s.annotate(h_u, kind::RAW_BUFFER, 0);
            let r_child = s.raw_load(RawUav { handle: a_child, binding: None }, c4, 1)[0];
            let sum = s.m.bin(BinOp::Add, r_dom, r_child);
            s.m.store(out, sum, 4);
            s.m.br(done);

            s.m.set_block(done);
            s.m.ret();

            s.m.optimize();
            assert_eq!(
                count_prefix(&s.m, "dx.op.annotateHandle"),
                2,
                "annotateHandle on a dominating uniform handle must stay block-local for RDNA4"
            );
        }
    }

    #[test]
    fn phi_retype_eliminates_i32_f32_bitcast_roundtrip_and_preserves_nan_payloads() {
        let count_bitcasts = |m: &Module| -> usize {
            m.blocks
                .iter()
                .flatten()
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cast(CastOp::BitCast, ..)))
                .count()
        };

        // 1. Loop `phi i32` fed by `bitcast f32 -> i32` and used only by `bitcast i32 -> f32`
        //    must retype to `phi f32` and eliminate all bitcasts.
        {
            let mut m = Module::new();
            m.define_entry("main");
            let void = m.void();
            let i32t = m.i32();
            let f32t = m.f32();
            let fsrc_ty = m.func_ty(f32t, &[]);
            let isrc_ty = m.func_ty(i32t, &[]);
            let fsink_ty = m.func_ty(void, &[f32t]);
            let fsrc = m.declare("fsrc", fsrc_ty, FnAttrs::NoUnwind);
            let isrc = m.declare("isrc", isrc_ty, FnAttrs::NoUnwind);
            let fsink = m.declare("fsink", fsink_ty, FnAttrs::NoUnwind);

            let entry = m.entry_block();
            let header = m.new_block();
            let exit = m.new_block();
            m.set_block(entry);
            let f0 = m.call(fsrc, &[]);
            let step = m.f32c(1.0f32.to_bits());
            let b0 = m.bitcast(f0, i32t);
            let n = m.call(isrc, &[]);
            let c0 = m.i32c(0);
            let c1 = m.i32c(1);
            m.br(header);

            m.set_block(header);
            let iv = m.phi(i32t);
            let acc = m.phi(i32t);
            m.add_incoming(iv, c0, entry);
            m.add_incoming(acc, b0, entry);
            let acc_f = m.bitcast(acc, f32t);
            let sum_f = m.fbin(BinOp::Add, acc_f, step, 0);
            let b1 = m.bitcast(sum_f, i32t);
            let next_iv = m.bin(BinOp::Add, iv, c1);
            m.add_incoming(iv, next_iv, header);
            m.add_incoming(acc, b1, header);
            let cont = m.cmp(Pred::ULt, next_iv, n);
            m.cond_br(cont, header, exit);

            m.set_block(exit);
            let out_f = m.bitcast(acc, f32t);
            m.call(fsink, &[out_f]);
            m.ret();

            m.optimize();
            let Value::Inst(acc_i) = acc else { unreachable!() };
            assert_eq!(m.insts[acc_i as usize].ty, f32t, "loop phi must retype from i32 to f32");
            assert_eq!(count_bitcasts(&m), 0, "all i32<->f32 loop bitcasts must be eliminated");
            let order: Vec<u32> = m.block_layout().0.into_iter().map(|b| b as u32).collect();
            assert!(m.uses_well_formed(&order));
        }

        // 2. Branch `phi i32` with normal float constant (`1.0f32`) + `bitcast(f32 -> i32)` retypes cleanly.
        {
            let mut m = Module::new();
            m.define_entry("main");
            let void = m.void();
            let i32t = m.i32();
            let f32t = m.f32();
            let fsrc_ty = m.func_ty(f32t, &[]);
            let isrc_ty = m.func_ty(i32t, &[]);
            let fsink_ty = m.func_ty(void, &[f32t]);
            let fsrc = m.declare("fsrc", fsrc_ty, FnAttrs::NoUnwind);
            let isrc = m.declare("isrc", isrc_ty, FnAttrs::NoUnwind);
            let fsink = m.declare("fsink", fsink_ty, FnAttrs::NoUnwind);

            let entry = m.entry_block();
            let b1 = m.new_block();
            let b2 = m.new_block();
            let join = m.new_block();
            m.set_block(entry);
            let x = m.call(isrc, &[]);
            let c0 = m.i32c(0);
            let cond = m.cmp(Pred::Ne, x, c0);
            m.cond_br(cond, b1, b2);

            m.set_block(b1);
            let f0 = m.call(fsrc, &[]);
            let bi = m.bitcast(f0, i32t);
            m.br(join);

            m.set_block(b2);
            let k_one = m.i32c(1.0f32.to_bits());
            m.br(join);

            m.set_block(join);
            let p = m.phi(i32t);
            m.add_incoming(p, bi, b1);
            m.add_incoming(p, k_one, b2);
            let pf = m.bitcast(p, f32t);
            m.call(fsink, &[pf]);
            m.ret();

            m.optimize();
            let Value::Inst(p_i) = p else { unreachable!() };
            assert_eq!(m.insts[p_i as usize].ty, f32t, "branch phi with normal f32 constant must retype to f32");
            assert_eq!(count_bitcasts(&m), 0);
            let order: Vec<u32> = m.block_layout().0.into_iter().map(|b| b as u32).collect();
            assert!(m.uses_well_formed(&order));
        }

        // 3. Symmetric `phi f32` -> `phi i32` elimination.
        {
            let mut m = Module::new();
            m.define_entry("main");
            let void = m.void();
            let i32t = m.i32();
            let f32t = m.f32();
            let isrc_ty = m.func_ty(i32t, &[]);
            let isink_ty = m.func_ty(void, &[i32t]);
            let isrc = m.declare("isrc", isrc_ty, FnAttrs::NoUnwind);
            let isink = m.declare("isink", isink_ty, FnAttrs::NoUnwind);

            let entry = m.entry_block();
            let b1 = m.new_block();
            let b2 = m.new_block();
            let join = m.new_block();
            m.set_block(entry);
            let x = m.call(isrc, &[]);
            let c0 = m.i32c(0);
            let cond = m.cmp(Pred::Ne, x, c0);
            m.cond_br(cond, b1, b2);

            m.set_block(b1);
            let v1 = m.call(isrc, &[]);
            let f1 = m.bitcast(v1, f32t);
            m.br(join);

            m.set_block(b2);
            let v2 = m.call(isrc, &[]);
            let f2 = m.bitcast(v2, f32t);
            m.br(join);

            m.set_block(join);
            let p = m.phi(f32t);
            m.add_incoming(p, f1, b1);
            m.add_incoming(p, f2, b2);
            let pi = m.bitcast(p, i32t);
            m.call(isink, &[pi]);
            m.ret();

            m.optimize();
            let Value::Inst(p_i) = p else { unreachable!() };
            assert_eq!(m.insts[p_i as usize].ty, i32t, "symmetric f32 phi must retype to i32");
            assert_eq!(count_bitcasts(&m), 0);
            let order: Vec<u32> = m.block_layout().0.into_iter().map(|b| b as u32).collect();
            assert!(m.uses_well_formed(&order));
        }

        // 4. Nested loop PHI group (`p1 <-> p2`) retypes both PHIs together.
        {
            let mut m = Module::new();
            m.define_entry("main");
            let void = m.void();
            let i1t = m.i1();
            let i32t = m.i32();
            let f32t = m.f32();
            let fsrc_ty = m.func_ty(f32t, &[]);
            let bsrc_ty = m.func_ty(i1t, &[]);
            let fsink_ty = m.func_ty(void, &[f32t]);
            let fsrc = m.declare("fsrc", fsrc_ty, FnAttrs::NoUnwind);
            let bsrc = m.declare("bsrc", bsrc_ty, FnAttrs::NoUnwind);
            let fsink = m.declare("fsink", fsink_ty, FnAttrs::NoUnwind);

            let entry = m.entry_block();
            let outer = m.new_block();
            let inner = m.new_block();
            let inner_exit = m.new_block();
            let done = m.new_block();

            m.set_block(entry);
            let f0 = m.call(fsrc, &[]);
            let step = m.f32c(0.5f32.to_bits());
            let b0 = m.bitcast(f0, i32t);
            m.br(outer);

            m.set_block(outer);
            let p1 = m.phi(i32t);
            m.add_incoming(p1, b0, entry);
            m.br(inner);

            m.set_block(inner);
            let p2 = m.phi(i32t);
            m.add_incoming(p2, p1, outer);
            let p2f = m.bitcast(p2, f32t);
            let f_next = m.fbin(BinOp::Add, p2f, step, 0);
            let b_next = m.bitcast(f_next, i32t);
            m.add_incoming(p2, b_next, inner);
            let c_in = m.call(bsrc, &[]);
            m.cond_br(c_in, inner, inner_exit);

            m.set_block(inner_exit);
            m.add_incoming(p1, p2, inner_exit);
            let c_out = m.call(bsrc, &[]);
            m.cond_br(c_out, outer, done);

            m.set_block(done);
            let df = m.bitcast(p2, f32t);
            m.call(fsink, &[df]);
            m.ret();

            m.optimize();
            let (Value::Inst(p1_i), Value::Inst(p2_i)) = (p1, p2) else { unreachable!() };
            assert_eq!(m.insts[p1_i as usize].ty, f32t, "outer phi in group must retype to f32");
            assert_eq!(m.insts[p2_i as usize].ty, f32t, "inner phi in group must retype to f32");
            assert_eq!(count_bitcasts(&m), 0, "all bitcasts around nested phi group must be removed");
            let order: Vec<u32> = m.block_layout().0.into_iter().map(|b| b as u32).collect();
            assert!(m.uses_well_formed(&order));
        }

        // 5. Negative safety: NaN payload (`0x7FC0_1234`) and subnormal (`0x0000_0001`) i32 constants
        //    MUST NOT convert to f32 constants (preserves exact bit payloads).
        for bad_bits in [0x7FC0_1234u32, 0x0000_0001u32] {
            let mut m = Module::new();
            m.define_entry("main");
            let void = m.void();
            let i32t = m.i32();
            let f32t = m.f32();
            let fsrc_ty = m.func_ty(f32t, &[]);
            let isrc_ty = m.func_ty(i32t, &[]);
            let fsink_ty = m.func_ty(void, &[f32t]);
            let fsrc = m.declare("fsrc", fsrc_ty, FnAttrs::NoUnwind);
            let isrc = m.declare("isrc", isrc_ty, FnAttrs::NoUnwind);
            let fsink = m.declare("fsink", fsink_ty, FnAttrs::NoUnwind);

            let entry = m.entry_block();
            let b1 = m.new_block();
            let b2 = m.new_block();
            let join = m.new_block();
            m.set_block(entry);
            let x = m.call(isrc, &[]);
            let c0 = m.i32c(0);
            let cond = m.cmp(Pred::Ne, x, c0);
            m.cond_br(cond, b1, b2);

            m.set_block(b1);
            let f0 = m.call(fsrc, &[]);
            let bi = m.bitcast(f0, i32t);
            m.br(join);

            m.set_block(b2);
            let k_bad = m.i32c(bad_bits);
            m.br(join);

            m.set_block(join);
            let p = m.phi(i32t);
            m.add_incoming(p, bi, b1);
            m.add_incoming(p, k_bad, b2);
            let pf = m.bitcast(p, f32t);
            m.call(fsink, &[pf]);
            m.ret();

            m.optimize();
            let Value::Inst(p_i) = p else { unreachable!() };
            assert_eq!(m.insts[p_i as usize].ty, i32t, "phi with payload {bad_bits:#010x} must stay i32");
            assert!(
                m.phi_incoming(p).iter().any(|&(v, _)| m.const_u64(v) == Some(bad_bits as u64)),
                "exact i32 payload {bad_bits:#010x} must be preserved"
            );
        }

        // 6. Negative safety: mixed i32 + bitcast uses, and raw non-bitcast i32 incoming MUST NOT retype.
        for mixed_use in [true, false] {
            let mut m = Module::new();
            m.define_entry("main");
            let void = m.void();
            let i32t = m.i32();
            let f32t = m.f32();
            let fsrc_ty = m.func_ty(f32t, &[]);
            let isrc_ty = m.func_ty(i32t, &[]);
            let fsink_ty = m.func_ty(void, &[f32t]);
            let isink_ty = m.func_ty(void, &[i32t]);
            let fsrc = m.declare("fsrc", fsrc_ty, FnAttrs::NoUnwind);
            let isrc = m.declare("isrc", isrc_ty, FnAttrs::NoUnwind);
            let fsink = m.declare("fsink", fsink_ty, FnAttrs::NoUnwind);
            let isink = m.declare("isink", isink_ty, FnAttrs::NoUnwind);

            let entry = m.entry_block();
            let b1 = m.new_block();
            let b2 = m.new_block();
            let join = m.new_block();
            m.set_block(entry);
            let x = m.call(isrc, &[]);
            let c0 = m.i32c(0);
            let sign = m.i32c(0x8000_0000);
            let cond = m.cmp(Pred::Ne, x, c0);
            m.cond_br(cond, b1, b2);

            m.set_block(b1);
            let f0 = m.call(fsrc, &[]);
            let bi0 = m.bitcast(f0, i32t);
            m.br(join);

            m.set_block(b2);
            let v_b2 = if mixed_use {
                let f1 = m.call(fsrc, &[]);
                m.bitcast(f1, i32t)
            } else {
                m.call(isrc, &[])
            };
            m.br(join);

            m.set_block(join);
            let p = m.phi(i32t);
            m.add_incoming(p, bi0, b1);
            m.add_incoming(p, v_b2, b2);
            let pf = m.bitcast(p, f32t);
            m.call(fsink, &[pf]);
            if mixed_use {
                let flipped = m.bin(BinOp::Xor, p, sign);
                m.call(isink, &[flipped]);
            }
            m.ret();

            m.optimize();
            let Value::Inst(p_i) = p else { unreachable!() };
            assert_eq!(
                m.insts[p_i as usize].ty, i32t,
                "phi with mixed_use={mixed_use} must stay i32"
            );
        }
    }

    #[test]
    fn licm_hoists_pure_loop_invariants_and_blocks_unsafe_ops() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::ops::{barrier, AtomicOp, Binary};
        use crate::gpu::dxil::shader::Shader;

        // 1. Positive: single-entry natural loop hoists pure invariant chain (BinOp, Cmp, Select,
        //    Cast, BitCast, Extract, safe non-zero const UDiv/SDiv, ReadNone binary.i32) into entry.
        {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let i32t = s.m.i32();
            let f32t = s.m.f32();
            let pair_ty = s.m.named_struct("dx.types.twoi32", &[i32t, i32t]);
            let src_ty = s.m.func_ty(i32t, &[]);
            let pair_fn_ty = s.m.func_ty(pair_ty, &[]);
            let src = s.m.declare("src", src_ty, FnAttrs::NoUnwind);
            let pair_fn = s.m.declare("pair_src", pair_fn_ty, FnAttrs::NoUnwind);

            let entry = s.m.entry_block();
            let header = s.m.new_block();
            let exit = s.m.new_block();

            let u0 = s.raw_uav(0, 0);
            let a = s.m.call(src, &[]);
            let b = s.m.call(src, &[]);
            let pair = s.m.call(pair_fn, &[]);
            let z = s.m.i32c(0);
            let c1 = s.m.i32c(1);
            let c3 = s.m.i32c(3);
            let c5 = s.m.i32c(5);
            let limit = s.m.i32c(16);
            s.m.br(header);

            s.m.set_block(header);
            let iv = s.m.phi(i32t);
            let acc = s.m.phi(i32t);
            s.m.add_incoming(iv, z, entry);
            s.m.add_incoming(acc, z, entry);

            let inv_mul = s.m.bin(BinOp::Mul, a, b);
            let inv_shl = s.m.bin(BinOp::Shl, inv_mul, c1);
            let inv_cmp = s.m.cmp(Pred::UGt, inv_shl, a);
            let inv_sel = s.m.select(inv_cmp, inv_shl, b);
            let inv_fp = s.m.cast(CastOp::SIToFP, inv_sel, f32t);
            let inv_bc = s.m.bitcast(inv_fp, i32t);
            let inv_udiv = s.m.bin(BinOp::UDiv, a, c3);
            let inv_sdiv = s.m.bin(BinOp::SDiv, b, c3);
            let inv_sdiv5 = s.m.bin(BinOp::SDiv, a, c5);
            let inv_ext = s.m.extract(pair, 0);
            let inv_umax = s.binary(Binary::UMax, inv_udiv, inv_sdiv);
            let inv_t0 = s.m.bin(BinOp::Add, inv_bc, inv_ext);
            let inv_t1 = s.m.bin(BinOp::Add, inv_t0, inv_sdiv5);
            let inv_sum = s.m.bin(BinOp::Add, inv_t1, inv_umax);

            let step = s.m.bin(BinOp::Add, inv_sum, iv);
            let next_acc = s.m.bin(BinOp::Add, acc, step);
            let next_iv = s.m.bin(BinOp::Add, iv, c1);
            s.m.add_incoming(iv, next_iv, header);
            s.m.add_incoming(acc, next_acc, header);
            let cont = s.m.cmp(Pred::ULt, next_iv, limit);
            s.m.cond_br(cont, header, exit);

            s.m.set_block(exit);
            s.raw_store(u0, z, &[next_acc]);
            s.m.ret();

            s.m.optimize();

            let order: Vec<u32> = s.m.block_layout().0.into_iter().map(|bl| bl as u32).collect();
            assert!(s.m.uses_well_formed(&order));
            for inv in [inv_mul, inv_shl, inv_cmp, inv_sel, inv_fp, inv_bc, inv_udiv, inv_sdiv, inv_sdiv5, inv_ext, inv_umax, inv_sum] {
                let Value::Inst(id) = inv else { unreachable!() };
                assert!(s.m.blocks[entry.0 as usize].contains(&id), "invariant {id} must hoist into preheader");
                assert!(!s.m.blocks[header.0 as usize].contains(&id), "invariant {id} must leave loop header");
                assert_eq!(s.m.def_block(inv), Some(entry));
            }
            let Value::Inst(next_acc_id) = next_acc else { unreachable!() };
            assert!(s.m.blocks[header.0 as usize].contains(&next_acc_id), "loop-variant acc update must stay in header");
        }

        // 2. Positive: nested loops hoist doubly-invariant expression out of both loops into entry.
        {
            let mut m = Module::new();
            m.define_entry("main");
            let void = m.void();
            let i32t = m.i32();
            let src_ty = m.func_ty(i32t, &[]);
            let sink_ty = m.func_ty(void, &[i32t]);
            let src = m.declare("src", src_ty, FnAttrs::NoUnwind);
            let sink = m.declare("sink", sink_ty, FnAttrs::NoUnwind);

            let entry = m.entry_block();
            let outer = m.new_block();
            let inner = m.new_block();
            let outer_latch = m.new_block();
            let exit = m.new_block();

            m.set_block(entry);
            let a = m.call(src, &[]);
            let b = m.call(src, &[]);
            let n = m.call(src, &[]);
            let z = m.i32c(0);
            m.br(outer);

            m.set_block(outer);
            let oi = m.phi(i32t);
            m.add_incoming(oi, z, entry);
            m.br(inner);

            m.set_block(inner);
            let ii = m.phi(i32t);
            m.add_incoming(ii, z, outer);
            let inv_outer = m.bin(BinOp::Mul, a, b);
            let ii_next = m.bin(BinOp::Add, ii, inv_outer);
            m.add_incoming(ii, ii_next, inner);
            let c_in = m.cmp(Pred::ULt, ii_next, n);
            m.cond_br(c_in, inner, outer_latch);

            m.set_block(outer_latch);
            let oi_next = m.bin(BinOp::Add, oi, ii_next);
            m.add_incoming(oi, oi_next, outer_latch);
            let c_out = m.cmp(Pred::ULt, oi_next, n);
            m.cond_br(c_out, outer, exit);

            m.set_block(exit);
            m.call(sink, &[oi_next]);
            m.ret();

            m.optimize();
            let Value::Inst(id) = inv_outer else { unreachable!() };
            assert!(m.blocks[entry.0 as usize].contains(&id), "doubly-invariant mul must hoist all the way to entry");
            assert_eq!(m.def_block(inv_outer), Some(entry));
            let order: Vec<u32> = m.block_layout().0.into_iter().map(|bl| bl as u32).collect();
            assert!(m.uses_well_formed(&order));
        }

        // 3. Negative safety: variable divisions, `sdiv -1`, `udiv 0`, and conditional `fdiv`
        //    MUST NOT hoist out of a conditional loop / conditional block.
        {
            let mut m = Module::new();
            m.define_entry("main");
            let void = m.void();
            let i32t = m.i32();
            let f32t = m.f32();
            let src_ty = m.func_ty(i32t, &[]);
            let sink_ty = m.func_ty(void, &[i32t]);
            let src = m.declare("src", src_ty, FnAttrs::NoUnwind);
            let sink = m.declare("sink", sink_ty, FnAttrs::NoUnwind);

            let entry = m.entry_block();
            let header = m.new_block();
            let body = m.new_block();
            let latch = m.new_block();
            let exit = m.new_block();

            m.set_block(entry);
            let a = m.call(src, &[]);
            let b = m.call(src, &[]);
            let n = m.call(src, &[]);
            let fa = m.bitcast(a, f32t);
            let fb = m.bitcast(b, f32t);
            let z = m.i32c(0);
            let c1 = m.i32c(1);
            let neg1 = m.i32c(u32::MAX);
            let enter = m.cmp(Pred::Ne, b, z);
            m.cond_br(enter, header, exit);

            m.set_block(header);
            let iv = m.phi(i32t);
            let acc = m.phi(i32t);
            m.add_incoming(iv, z, entry);
            m.add_incoming(acc, z, entry);
            let guard = m.cmp(Pred::Ne, iv, z);
            m.cond_br(guard, body, latch);

            m.set_block(body);
            let d_udiv = m.bin(BinOp::UDiv, a, b);
            let d_urem = m.bin(BinOp::URem, a, b);
            let d_sdiv = m.bin(BinOp::SDiv, a, b);
            let d_srem = m.bin(BinOp::SRem, a, b);
            let d_sdiv_m1 = m.bin(BinOp::SDiv, a, neg1);
            let d_udiv_0 = m.bin(BinOp::UDiv, a, z);
            let d_srem_0 = m.bin(BinOp::SRem, a, z);
            let d_fdiv = m.fbin(BinOp::SDiv, fa, fb, 0);
            let d_fdiv_i = m.bitcast(d_fdiv, i32t);
            let mut s0 = m.bin(BinOp::Add, d_udiv, d_urem);
            s0 = m.bin(BinOp::Add, s0, d_sdiv);
            s0 = m.bin(BinOp::Add, s0, d_srem);
            s0 = m.bin(BinOp::Add, s0, d_sdiv_m1);
            s0 = m.bin(BinOp::Add, s0, d_udiv_0);
            s0 = m.bin(BinOp::Add, s0, d_srem_0);
            s0 = m.bin(BinOp::Add, s0, d_fdiv_i);
            let body_sum = m.bin(BinOp::Add, acc, s0);
            m.br(latch);

            m.set_block(latch);
            let next_acc = m.phi(i32t);
            m.add_incoming(next_acc, acc, header);
            m.add_incoming(next_acc, body_sum, body);
            let next_iv = m.bin(BinOp::Add, iv, c1);
            m.add_incoming(iv, next_iv, latch);
            m.add_incoming(acc, next_acc, latch);
            let again = m.cmp(Pred::ULt, next_iv, n);
            m.cond_br(again, header, exit);

            m.set_block(exit);
            let res = m.phi(i32t);
            m.add_incoming(res, z, entry);
            m.add_incoming(res, next_acc, latch);
            m.call(sink, &[res]);
            m.ret();

            m.optimize();
            for unsafe_div in [d_udiv, d_urem, d_sdiv, d_srem, d_sdiv_m1, d_udiv_0, d_srem_0, d_fdiv] {
                let Value::Inst(id) = unsafe_div else { unreachable!() };
                assert!(!m.blocks[entry.0 as usize].contains(&id), "unsafe div/rem {id} must NOT hoist into preheader");
                assert!(m.blocks[body.0 as usize].contains(&id), "unsafe div/rem {id} must stay in conditional body");
            }
            let order: Vec<u32> = m.block_layout().0.into_iter().map(|bl| bl as u32).collect();
            assert!(m.uses_well_formed(&order));
        }

        // 4. Negative safety: wave/lane, barrier, UAV load/store, atomic, non-const global
        //    Gep/Load, heap handle, annotateHandle, and quad derivative (`op 83`) MUST NOT hoist.
        {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let i32t = s.m.i32();
            let f32t = s.m.f32();
            let entry = s.m.entry_block();
            let header = s.m.new_block();
            let exit = s.m.new_block();

            let u0 = s.raw_uav(0, 0);
            let gs = s.groupshared("gs", i32t, 4);
            let z = s.m.i32c(0);
            let c1 = s.m.i32c(1);
            let c4 = s.m.i32c(4);
            let limit = s.m.i32c(8);
            let t = s.m.i1c(true);
            let tid = s.thread_id(0);
            let fx = s.m.bitcast(tid, f32t);
            s.m.br(header);

            s.m.set_block(header);
            let iv = s.m.phi(i32t);
            let acc = s.m.phi(i32t);
            s.m.add_incoming(iv, z, entry);
            s.m.add_incoming(acc, z, entry);

            let ballot = s.wave_ballot(t)[0];
            let lane = s.wave_lane_index();
            s.barrier(barrier::GROUP_SYNC);
            let h = s.heap_raw_buffer(z, false, true);
            let ld_u = s.raw_load(u0, z, 1)[0];
            let ld_h = s.raw_load(h, z, 1)[0];
            let at = s.raw_atomic(u0, AtomicOp::Add, z, c1);
            s.raw_store(u0, c4, &[acc]);
            let gs_v = s.gs_load(gs, z);
            let dx = s.op(83, "unary", Some(f32t), f32t, &[fx], FnAttrs::ReadNone);
            let dx_i = s.m.bitcast(dx, i32t);

            let mut sum = s.m.bin(BinOp::Add, ballot, lane);
            sum = s.m.bin(BinOp::Add, sum, ld_u);
            sum = s.m.bin(BinOp::Add, sum, ld_h);
            sum = s.m.bin(BinOp::Add, sum, at);
            sum = s.m.bin(BinOp::Add, sum, gs_v);
            sum = s.m.bin(BinOp::Add, sum, dx_i);
            let next_acc = s.m.bin(BinOp::Add, acc, sum);
            let next_iv = s.m.bin(BinOp::Add, iv, c1);
            s.m.add_incoming(iv, next_iv, header);
            s.m.add_incoming(acc, next_acc, header);
            let cont = s.m.cmp(Pred::ULt, next_iv, limit);
            s.m.cond_br(cont, header, exit);

            s.m.set_block(exit);
            s.raw_store(u0, z, &[next_acc]);
            s.m.ret();

            s.m.optimize();

            let header_has_call = |prefix: &str| -> bool {
                s.m.blocks[header.0 as usize]
                    .iter()
                    .any(|&i| matches!(s.m.insts[i as usize].op, Op::Call(f, _) if s.m.funcs[f as usize].name.starts_with(prefix)))
            };
            for must_stay in [
                "dx.op.waveActiveBallot",
                "dx.op.waveGetLaneIndex",
                "dx.op.barrier",
                "dx.op.createHandleFromHeap",
                "dx.op.annotateHandle",
                "dx.op.rawBufferLoad.",
                "dx.op.rawBufferStore.",
                "dx.op.atomicBinOp.",
                "dx.op.unary.f32",
            ] {
                assert!(header_has_call(must_stay), "{must_stay} must remain inside loop header");
            }
            assert!(
                s.m.blocks[header.0 as usize].iter().any(|&i| matches!(s.m.insts[i as usize].op, Op::Gep(..))),
                "non-const groupshared GEP must remain inside loop header"
            );
            assert!(
                s.m.blocks[header.0 as usize].iter().any(|&i| matches!(s.m.insts[i as usize].op, Op::Load(..))),
                "non-const groupshared Load must remain inside loop header"
            );
            let order: Vec<u32> = s.m.block_layout().0.into_iter().map(|bl| bl as u32).collect();
            assert!(s.m.uses_well_formed(&order));
        }

        // 5. Negative safety: loop without a unique preheader (two outside predecessors) MUST NOT hoist.
        {
            let mut m = Module::new();
            m.define_entry("main");
            let void = m.void();
            let i32t = m.i32();
            let src_ty = m.func_ty(i32t, &[]);
            let sink_ty = m.func_ty(void, &[i32t]);
            let src = m.declare("src", src_ty, FnAttrs::NoUnwind);
            let sink = m.declare("sink", sink_ty, FnAttrs::NoUnwind);

            let entry = m.entry_block();
            let p1 = m.new_block();
            let p2 = m.new_block();
            let header = m.new_block();
            let exit = m.new_block();

            m.set_block(entry);
            let a = m.call(src, &[]);
            let b = m.call(src, &[]);
            let n = m.call(src, &[]);
            let z = m.i32c(0);
            let c1 = m.i32c(1);
            let c2 = m.i32c(2);
            let cond = m.cmp(Pred::Ne, n, z);
            m.cond_br(cond, p1, p2);

            m.set_block(p1);
            m.call(sink, &[c1]);
            m.br(header);

            m.set_block(p2);
            m.call(sink, &[c2]);
            m.br(header);

            m.set_block(header);
            let iv = m.phi(i32t);
            m.add_incoming(iv, c1, p1);
            m.add_incoming(iv, c2, p2);
            let inv = m.bin(BinOp::Mul, a, b);
            let next_iv = m.bin(BinOp::Add, iv, inv);
            m.add_incoming(iv, next_iv, header);
            let again = m.cmp(Pred::ULt, next_iv, n);
            m.cond_br(again, header, exit);

            m.set_block(exit);
            m.call(sink, &[next_iv]);
            m.ret();

            m.optimize();
            let Value::Inst(inv_id) = inv else { unreachable!() };
            assert!(
                m.blocks[header.0 as usize].contains(&inv_id),
                "multi-predecessor loop header without unique preheader must not hoist"
            );
        }

        // 6. Negative safety (L1): metadata-pinned invariant instruction inside a loop MUST NOT
        //    hoist, while an unpinned pure sibling invariant in the same header DOES hoist.
        {
            let mut m = Module::new();
            m.define_entry("main");
            let void = m.void();
            let i32t = m.i32();
            let src_ty = m.func_ty(i32t, &[]);
            let sink_ty = m.func_ty(void, &[i32t]);
            let src = m.declare("src", src_ty, FnAttrs::NoUnwind);
            let sink = m.declare("sink", sink_ty, FnAttrs::NoUnwind);

            let entry = m.entry_block();
            let header = m.new_block();
            let exit = m.new_block();

            m.set_block(entry);
            let a = m.call(src, &[]);
            let b = m.call(src, &[]);
            let n = m.call(src, &[]);
            let z = m.i32c(0);
            let c1 = m.i32c(1);
            m.br(header);

            m.set_block(header);
            let iv = m.phi(i32t);
            let acc = m.phi(i32t);
            m.add_incoming(iv, z, entry);
            m.add_incoming(acc, z, entry);
            let inv_pinned = m.bin(BinOp::Mul, a, b);
            let _ = m.md_value(inv_pinned);
            let inv_free = m.bin(BinOp::Add, a, b);
            let both = m.bin(BinOp::Add, inv_pinned, inv_free);
            let next_acc = m.bin(BinOp::Add, acc, both);
            let next_iv = m.bin(BinOp::Add, iv, c1);
            m.add_incoming(iv, next_iv, header);
            m.add_incoming(acc, next_acc, header);
            let cont = m.cmp(Pred::ULt, next_iv, n);
            m.cond_br(cont, header, exit);

            m.set_block(exit);
            m.call(sink, &[next_acc]);
            m.ret();

            m.optimize();
            let (Value::Inst(pin_id), Value::Inst(free_id)) = (inv_pinned, inv_free) else { unreachable!() };
            assert!(m.blocks[entry.0 as usize].contains(&free_id), "unpinned invariant must hoist into entry");
            assert!(!m.blocks[entry.0 as usize].contains(&pin_id), "metadata-pinned instruction must NOT hoist out of loop");
            assert!(m.blocks[header.0 as usize].contains(&pin_id), "metadata-pinned instruction must stay in loop header");
            let order: Vec<u32> = m.block_layout().0.into_iter().map(|bl| bl as u32).collect();
            assert!(m.uses_well_formed(&order));
        }
    }

    #[test]
    fn buffer_load_cse_coalesces_readonly_and_respects_writes_barriers_and_coherent_handles() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::ops::{barrier, AtomicOp, CompType};
        use crate::gpu::dxil::shader::Shader;

        let count_prefix = |m: &Module, prefix: &str| -> usize {
            m.blocks
                .iter()
                .flatten()
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if m.funcs[f as usize].name.starts_with(prefix)))
                .count()
        };

        // 1. Duplicate CBV `cbufferLoadLegacy` CSEs within a block even across an unrelated UAV store.
        {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let i32t = s.m.i32();
            let cb = s.cbv(0, 0, 64);
            let uav = s.raw_uav(0, 0);
            let z = s.m.i32c(0);
            let c4 = s.m.i32c(4);
            let r1 = s.cbuffer_load_legacy(cb, z, i32t)[0];
            s.raw_store(uav, z, &[r1]);
            let r2 = s.cbuffer_load_legacy(cb, z, i32t)[1];
            s.raw_store(uav, c4, &[r2]);
            s.m.ret();

            s.m.optimize();
            assert_eq!(count_prefix(&s.m, "dx.op.cbufferLoadLegacy."), 1, "duplicate CBV loads must CSE");
        }

        // 2. SRV `rawBufferLoad` subset reuse (0xF then 0x3) and mask-widening coalescing (0x1 then 0x3).
        {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let srv = s.srv_raw(0, 0);
            let uav = s.raw_uav(0, 0);
            let z = s.m.i32c(0);
            let c16 = s.m.i32c(16);
            let a = s.raw_load(srv, z, 0xF);
            let b = s.raw_load(srv, z, 0x3);
            let narrow = s.raw_load(srv, c16, 0x1);
            let wide = s.raw_load(srv, c16, 0x3);
            let t0 = s.m.bin(BinOp::Add, a[0], a[3]);
            let t1 = s.m.bin(BinOp::Add, t0, b[1]);
            let t2 = s.m.bin(BinOp::Add, narrow[0], wide[1]);
            let sum = s.m.bin(BinOp::Add, t1, t2);
            s.raw_store(uav, z, &[sum]);
            s.m.ret();

            s.m.optimize();
            let raw_loads: Vec<&Op> = s.m.blocks[0]
                .iter()
                .map(|&i| &s.m.insts[i as usize].op)
                .filter(|op| matches!(op, Op::Call(f, _) if s.m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad.")))
                .collect();
            assert_eq!(raw_loads.len(), 2, "4 SRV rawBufferLoads across 2 offsets must coalesce to 2");
            let masks: Vec<Option<u64>> = raw_loads
                .iter()
                .map(|op| match op {
                    Op::Call(_, args) => s.m.const_u64(args[4]),
                    _ => None,
                })
                .collect();
            assert_eq!(masks, vec![Some(0xF), Some(0x3)], "narrow 0x1 load must widen to 0x3 and 0xF must satisfy 0x3");
        }

        // 3. Ordinary non-coherent UAV `rawBufferLoad` + typed SRV `bufferLoad` CSE without intervening writes.
        {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let uav = s.raw_uav(0, 0);
            let tb = s.srv_typed(0, 0, CompType::U32, 4);
            let z = s.m.i32c(0);
            let c4 = s.m.i32c(4);
            let r1 = s.raw_load(uav, z, 1)[0];
            let r2 = s.raw_load(uav, z, 1)[0];
            let t1 = s.buffer_load(tb, z)[0];
            let t2 = s.buffer_load(tb, z)[1];
            let s1 = s.m.bin(BinOp::Add, r1, r2);
            let s2 = s.m.bin(BinOp::Add, t1, t2);
            let sum = s.m.bin(BinOp::Add, s1, s2);
            s.raw_store(uav, c4, &[sum]);
            s.m.ret();

            s.m.optimize();
            assert_eq!(count_prefix(&s.m, "dx.op.rawBufferLoad."), 1);
            assert_eq!(count_prefix(&s.m, "dx.op.bufferLoad."), 1);
        }

        // 4. Negative safety: intervening UAV store, atomic, barrier, or discard invalidates loads.
        for kind_idx in 0..4u32 {
            let mut s = Shader::new(if kind_idx == 3 { Stage::Pixel } else { Stage::Compute }, (6, 6));
            let void = s.m.void();
            let i32t = s.m.i32();
            let uav = s.raw_uav(0, 0);
            let cb = s.cbv(0, 0, 64);
            let z = s.m.i32c(0);
            let c1 = s.m.i32c(1);
            let c4 = s.m.i32c(4);
            let t = s.m.i1c(true);

            let a = s.raw_load(uav, z, 1)[0];
            let ca = s.cbuffer_load_legacy(cb, z, i32t)[0];
            match kind_idx {
                0 => s.raw_store(uav, z, &[c1]),
                1 => {
                    let _ = s.raw_atomic(uav, AtomicOp::Add, z, c1);
                }
                2 => s.barrier(barrier::ALL_SYNC),
                _ => {
                    s.op(82, "discard", None, void, &[t], FnAttrs::NoUnwind);
                }
            }
            let b = s.raw_load(uav, z, 1)[0];
            let cb_v = s.cbuffer_load_legacy(cb, z, i32t)[0];
            let s1 = s.m.bin(BinOp::Add, a, b);
            let s2 = s.m.bin(BinOp::Add, ca, cb_v);
            let sum = s.m.bin(BinOp::Add, s1, s2);
            s.raw_store(uav, c4, &[sum]);
            s.m.ret();

            s.m.optimize();
            assert_eq!(
                count_prefix(&s.m, "dx.op.rawBufferLoad."),
                2,
                "rawBufferLoad must NOT CSE across hazard kind={kind_idx}"
            );
            let want_cbv = if kind_idx >= 2 { 2 } else { 1 };
            assert_eq!(
                count_prefix(&s.m, "dx.op.cbufferLoadLegacy."),
                want_cbv,
                "cbufferLoadLegacy invalidation mismatch for hazard kind={kind_idx}"
            );
        }

        // 5. Negative safety: `globallycoherent` UAV and `IsROV` UAV MUST NEVER CSE.
        for is_rov in [false, true] {
            let mut s = Shader::new(if is_rov { Stage::Pixel } else { Stage::Compute }, (6, 6));
            if is_rov {
                s.enable_rov();
            }
            let vol_uav = if is_rov { s.raw_uav(0, 0) } else { s.raw_uav_coherent(0, 0) };
            let out_uav = s.raw_uav(1, 0);
            let z = s.m.i32c(0);
            let a = s.raw_load(vol_uav, z, 1)[0];
            let b = s.raw_load(vol_uav, z, 1)[0];
            let sum = s.m.bin(BinOp::Add, a, b);
            s.raw_store(out_uav, z, &[sum]);
            s.m.ret();

            s.m.optimize();
            assert_eq!(
                count_prefix(&s.m, "dx.op.rawBufferLoad."),
                2,
                "volatile/coherent/ROV UAV (is_rov={is_rov}) must NEVER CSE"
            );
        }

        // 6. Negative safety: residency-status extract (index 4) prevents mask widening.
        {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let i32t = s.m.i32();
            let srv = s.srv_raw(0, 0);
            let uav = s.raw_uav(0, 0);
            let rt = s.res_ret(i32t);
            let undef = s.m.undef(i32t);
            let z = s.m.i32c(0);
            let m1 = s.m.i8c(1);
            let m3 = s.m.i8c(3);
            let al = s.m.i32c(4);
            let r1 = s.op(139, "rawBufferLoad", Some(i32t), rt, &[srv.handle, z, undef, m1, al], FnAttrs::ReadOnly);
            let v1 = s.m.extract(r1, 0);
            let status1 = s.m.extract(r1, 4);
            let r2 = s.op(139, "rawBufferLoad", Some(i32t), rt, &[srv.handle, z, undef, m3, al], FnAttrs::ReadOnly);
            let v2 = s.m.extract(r2, 1);
            let t0 = s.m.bin(BinOp::Add, v1, status1);
            let sum = s.m.bin(BinOp::Add, t0, v2);
            s.raw_store(uav, z, &[sum]);
            s.m.ret();

            s.m.optimize();
            assert_eq!(
                count_prefix(&s.m, "dx.op.rawBufferLoad."),
                2,
                "rawBufferLoad with residency-status extract (index 4) must not be widened"
            );
        }

        // 7. Negative safety: strictly intra-block (identical SRV loads in different blocks stay 2).
        {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let srv = s.srv_raw(0, 0);
            let uav = s.raw_uav(0, 0);
            let tid = s.thread_id(0);
            let z = s.m.i32c(0);
            let cond = s.m.cmp(Pred::Ne, tid, z);
            let r1 = s.raw_load(srv, z, 1)[0];
            let child = s.m.new_block();
            let done = s.m.new_block();
            s.m.cond_br(cond, child, done);

            s.m.set_block(child);
            let r2 = s.raw_load(srv, z, 1)[0];
            let sum = s.m.bin(BinOp::Add, r1, r2);
            s.raw_store(uav, z, &[sum]);
            s.m.br(done);

            s.m.set_block(done);
            s.m.ret();

            s.m.optimize();
            assert_eq!(
                count_prefix(&s.m, "dx.op.rawBufferLoad."),
                2,
                "buffer-load CSE must stay strictly intra-block"
            );
        }

        // 8. Negative safety (L2): exact CSE of a mask-1 load with residency-status extract (index 4)
        //    onto an earlier mask-1 data-only load must propagate `uses_non_data` so a subsequent
        //    mask-3 load cannot widen the merged mask-1 load and corrupt its residency status.
        {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let i32t = s.m.i32();
            let srv = s.srv_raw(0, 0);
            let uav = s.raw_uav(0, 0);
            let rt = s.res_ret(i32t);
            let undef = s.m.undef(i32t);
            let z = s.m.i32c(0);
            let m1 = s.m.i8c(1);
            let m3 = s.m.i8c(3);
            let al = s.m.i32c(4);

            // r1: mask 1, data-only; r2: mask 1, carries status extract (4); r3: mask 3, data-only.
            let r1 = s.op(139, "rawBufferLoad", Some(i32t), rt, &[srv.handle, z, undef, m1, al], FnAttrs::ReadOnly);
            let v1 = s.m.extract(r1, 0);
            let r2 = s.op(139, "rawBufferLoad", Some(i32t), rt, &[srv.handle, z, undef, m1, al], FnAttrs::ReadOnly);
            let v2 = s.m.extract(r2, 0);
            let status2 = s.m.extract(r2, 4);
            let r3 = s.op(139, "rawBufferLoad", Some(i32t), rt, &[srv.handle, z, undef, m3, al], FnAttrs::ReadOnly);
            let v3 = s.m.extract(r3, 1);

            let t0 = s.m.bin(BinOp::Add, v1, v2);
            let t1 = s.m.bin(BinOp::Add, t0, status2);
            let sum = s.m.bin(BinOp::Add, t1, v3);
            s.raw_store(uav, z, &[sum]);
            s.m.ret();

            s.m.optimize();
            let raw_loads: Vec<&Op> = s.m.blocks[0]
                .iter()
                .map(|&i| &s.m.insts[i as usize].op)
                .filter(|op| matches!(op, Op::Call(f, _) if s.m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad.")))
                .collect();
            assert_eq!(
                raw_loads.len(),
                2,
                "r2 must CSE into r1 (dropping from 3 to 2), while r1 must NOT widen into r3 (staying at 2)"
            );
            let masks: Vec<Option<u64>> = raw_loads
                .iter()
                .map(|op| match op {
                    Op::Call(_, args) => s.m.const_u64(args[4]),
                    _ => None,
                })
                .collect();
            assert_eq!(masks, vec![Some(1), Some(3)], "merged r1/r2 load must keep mask 1 alongside separate mask 3 load");
        }
    }

    #[test]
    fn opt_v2_kill_switch_disables_v2_passes() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::shader::Shader;

        assert!(parse_opt_v2_env(None));
        assert!(parse_opt_v2_env(Some("1")));
        assert!(parse_opt_v2_env(Some("")));
        assert!(!parse_opt_v2_env(Some("0")));
        assert!(!parse_opt_v2_env(Some(" 0 ")));

        let build = || -> (Shader, Value, Value, Block, Block, Ty, Ty) {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let i32t = s.m.i32();
            let f32t = s.m.f32();
            let entry = s.m.entry_block();
            let header = s.m.new_block();
            let exit = s.m.new_block();

            let srv = s.srv_raw(0, 0);
            let uav = s.raw_uav(0, 0);
            let z = s.m.i32c(0);
            let c1 = s.m.i32c(1);
            let limit = s.m.i32c(8);
            let step = s.m.f32c(1.0f32.to_bits());
            let a = s.raw_load(srv, z, 1)[0];
            let b = s.raw_load(srv, z, 1)[0];
            let f0 = s.m.cast(CastOp::SIToFP, a, f32t);
            let b0 = s.m.bitcast(f0, i32t);
            s.m.br(header);

            s.m.set_block(header);
            let iv = s.m.phi(i32t);
            let acc = s.m.phi(i32t);
            s.m.add_incoming(iv, z, entry);
            s.m.add_incoming(acc, b0, entry);
            let inv_mul = s.m.bin(BinOp::Mul, a, b);
            let acc_f = s.m.bitcast(acc, f32t);
            let sum_f = s.m.fbin(BinOp::Add, acc_f, step, 0);
            let b1 = s.m.bitcast(sum_f, i32t);
            let next_iv = s.m.bin(BinOp::Add, iv, c1);
            s.m.add_incoming(iv, next_iv, header);
            s.m.add_incoming(acc, b1, header);
            let cont = s.m.cmp(Pred::ULt, next_iv, limit);
            s.m.cond_br(cont, header, exit);

            s.m.set_block(exit);
            let out_f = s.m.bitcast(acc, f32t);
            let out_i = s.m.cast(CastOp::FPToSI, out_f, i32t);
            let total = s.m.bin(BinOp::Add, out_i, inv_mul);
            s.raw_store(uav, z, &[total]);
            s.m.ret();
            (s, acc, inv_mul, entry, header, i32t, f32t)
        };

        let count_raw_loads = |m: &Module| -> usize {
            m.blocks
                .iter()
                .flatten()
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if m.funcs[f as usize].name.starts_with("dx.op.rawBufferLoad.")))
                .count()
        };

        // V2 enabled (default): all three passes fire.
        let (mut s_on, acc_on, inv_on, entry_on, _hdr_on, _i32t, f32t) = build();
        s_on.m.optimize();
        let (Value::Inst(acc_on_i), Value::Inst(inv_on_i)) = (acc_on, inv_on) else { unreachable!() };
        assert_eq!(s_on.m.insts[acc_on_i as usize].ty, f32t, "V2 ON must retype bitcast PHI");
        assert!(s_on.m.blocks[entry_on.0 as usize].contains(&inv_on_i), "V2 ON must hoist loop-invariant mul");
        assert_eq!(count_raw_loads(&s_on.m), 1, "V2 ON must CSE duplicate SRV rawBufferLoad");

        // V2 disabled (`UCL_DXIL_OPT_V2=0` / `NO_OPT_V2`): all three V2 passes stay off.
        struct ResetV2;
        impl Drop for ResetV2 {
            fn drop(&mut self) {
                NO_OPT_V2.with(|c| c.set(false));
            }
        }
        let (mut s_off, acc_off, inv_off, entry_off, hdr_off, i32t, _f32t) = build();
        {
            let _guard = ResetV2;
            NO_OPT_V2.with(|c| c.set(true));
            s_off.m.optimize();
        }
        let (Value::Inst(acc_off_i), Value::Inst(inv_off_i)) = (acc_off, inv_off) else { unreachable!() };
        assert_eq!(s_off.m.insts[acc_off_i as usize].ty, i32t, "V2 OFF must keep PHI as i32");
        assert!(
            !s_off.m.blocks[entry_off.0 as usize].contains(&inv_off_i) && s_off.m.blocks[hdr_off.0 as usize].contains(&inv_off_i),
            "V2 OFF must not hoist loop-invariant mul"
        );
        assert_eq!(count_raw_loads(&s_off.m), 2, "V2 OFF must not CSE duplicate SRV rawBufferLoad");
    }
}

#[cfg(test)]
mod int_minmax_tests {
    #![cfg(feature = "t-dxil")]
    use super::*;
    use crate::gpu::dxil::{
        kernel::{self, KernelOptions},
        validate,
    };
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::runner;

    #[test]
    fn simplify_int_minmax_folds_bounds_absorption_and_clamps() {
        let mut m = Module::new();
        m.define_entry("main");
        let entry = m.entry_block();
        let i32t = m.i32();
        let void = m.void();
        let src_ty = m.func_ty(i32t, &[]);
        let sink_ty = m.func_ty(void, &[i32t]);
        let bin_ty = m.func_ty(i32t, &[i32t, i32t, i32t]);
        let src = m.declare("src", src_ty, FnAttrs::NoUnwind);
        let sink = m.declare("sink", sink_ty, FnAttrs::NoUnwind);
        let bin_fn = m.declare("dx.op.binary.i32", bin_ty, FnAttrs::ReadNone);
        m.set_block(entry);

        let x = m.call(src, &[]);
        let y = m.call(src, &[]);
        let imax = m.i32c(37);
        let imin = m.i32c(38);
        let umax = m.i32c(39);
        let umin = m.i32c(40);
        let c0 = m.i32c(0);
        let c16 = m.i32c(16);
        let c255 = m.i32c(255);
        let c100 = m.i32c(100);
        let cneg = m.i32c((-10i32) as u32);
        let cu_max = m.i32c(u32::MAX);
        let ci_min = m.i32c(i32::MIN as u32);
        let ci_max = m.i32c(i32::MAX as u32);
        let mff = m.i32c(0xFF);

        // 1. Constant folding & identity/absorbing bounds.
        let k_umin = m.call(bin_fn, &[umin, c255, c100]);
        let k_imax = m.call(bin_fn, &[imax, cneg, c100]);
        let umin_zero = m.call(bin_fn, &[umin, x, c0]);
        let umax_zero = m.call(bin_fn, &[umax, x, c0]);
        let umin_all = m.call(bin_fn, &[umin, x, cu_max]);
        let imin_min = m.call(bin_fn, &[imin, x, ci_min]);
        let imax_min = m.call(bin_fn, &[imax, x, ci_min]);
        let imin_max = m.call(bin_fn, &[imin, x, ci_max]);

        // 2. Lattice idempotence & absorption.
        let mxy = m.call(bin_fn, &[umin, x, y]);
        let idemp = m.call(bin_fn, &[umin, mxy, x]);
        let absorb = m.call(bin_fn, &[umax, mxy, x]);

        // 3. Range-based elision on masked byte (0..=255) and ashr16 (-32768..=32767).
        let byte = m.bin(BinOp::And, x, mff);
        let byte_imax0 = m.call(bin_fn, &[imax, byte, c0]);
        let byte_umin255 = m.call(bin_fn, &[umin, byte, c255]);
        let s16 = m.bin(BinOp::AShr, x, c16);
        let c_i16_lo = m.i32c((-32768i32) as u32);
        let c_i16_hi = m.i32c(32767);
        let s16_lo = m.call(bin_fn, &[imax, s16, c_i16_lo]);
        let s16_hi = m.call(bin_fn, &[imin, s16_lo, c_i16_hi]);

        // 4. Full 4-op med3_i32(x, 0, 255) collapses to 2 ops: imin(imax(x, 0), 255).
        let p = m.call(bin_fn, &[imin, x, c0]);
        let q = m.call(bin_fn, &[imax, x, c0]);
        let r = m.call(bin_fn, &[imin, q, c255]);
        let med = m.call(bin_fn, &[imax, p, r]);

        // 5. Soundness check: signed mask with bit 31 set MUST NOT fold imax(x & 0x8000_00FF, 0).
        let m_sign = m.i32c(0x8000_00FF);
        let signed_bits = m.bin(BinOp::And, x, m_sign);
        let must_stay = m.call(bin_fn, &[imax, signed_bits, c0]);

        for v in [
            k_umin,
            k_imax,
            umin_zero,
            umax_zero,
            umin_all,
            imin_min,
            imax_min,
            imin_max,
            idemp,
            absorb,
            byte_imax0,
            byte_umin255,
            s16_hi,
            med,
            must_stay,
        ] {
            m.call(sink, &[v]);
        }
        m.ret();
        m.optimize();

        let args: Vec<Value> = m.blocks[entry.0 as usize]
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, a) if *f == sink => Some(a[0]),
                _ => None,
            })
            .collect();
        assert_eq!(args.len(), 15);
        assert_eq!(m.const_u64(args[0]), Some(100), "umin(255, 100) -> 100");
        assert_eq!(m.const_u64(args[1]), Some(100), "imax(-10, 100) -> 100");
        assert_eq!(m.const_u64(args[2]), Some(0), "umin(x, 0) -> 0");
        assert_eq!(args[3], x, "umax(x, 0) -> x");
        assert_eq!(args[4], x, "umin(x, u32::MAX) -> x");
        assert_eq!(m.const_u64(args[5]), Some(i32::MIN as u32 as u64), "imin(x, i32::MIN) -> i32::MIN");
        assert_eq!(args[6], x, "imax(x, i32::MIN) -> x");
        assert_eq!(args[7], x, "imin(x, i32::MAX) -> x");
        assert_eq!(args[8], mxy, "umin(umin(x, y), x) -> umin(x, y)");
        assert_eq!(args[9], x, "umax(umin(x, y), x) -> x");
        assert_eq!(args[10], byte, "imax(x & 0xFF, 0) -> x & 0xFF");
        assert_eq!(args[11], byte, "umin(x & 0xFF, 255) -> x & 0xFF");
        assert_eq!(args[12], s16, "clamp(ashr(x, 16), -32768, 32767) -> ashr(x, 16)");
        assert_eq!(args[13], r, "med3_i32(x, 0, 255) collapses to imin(imax(x, 0), 255)");
        assert_eq!(args[14], must_stay, "imax(x & 0x800000FF, 0) must not fold");
    }

    #[test]
    fn med3_via_sgpr_bounds_collapses_and_matches_gpu() {
        // Real RDNA2 pattern: upper bound loaded into an SGPR (becomes constant only after mem2reg),
        // then fed into v_med3_i32 / v_med3_u32 in both bound orders.
        let mut code = Vec::new();
        code.extend(encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 255)], Some(255)).unwrap());
        code.extend(encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 3), ("SSRC0", 128)], None).unwrap()); // 0
        // v2 = med3_i32(v0, s3=0, s2=255) -> 2 ops (down from 4)
        code.extend(encode("V_MED3_I32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 256), ("SRC1", 3), ("SRC2", 2)], None).unwrap());
        // v3 = med3_i32(v0, s2=255, s3=0) -> 2 ops (reversed bounds, down from 4)
        code.extend(encode("V_MED3_I32", "ENC_VOP3", &[("VDST", 3), ("SRC0", 256), ("SRC1", 2), ("SRC2", 3)], None).unwrap());
        // v4 = med3_u32(v0, s3=0, s2=255) -> 1 op (umin(v0, 255), down from 4)
        code.extend(encode("V_MED3_U32", "ENC_VOP3", &[("VDST", 4), ("SRC0", 256), ("SRC1", 3), ("SRC2", 2)], None).unwrap());
        // v5 = med3_u32(v0, s3=0, v1) -> 1 op (umin(v0, v1), down from 4)
        code.extend(encode("V_MED3_U32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 256), ("SRC1", 3), ("SRC2", 257)], None).unwrap());
        code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

        let ko = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let dxil = kernel::translate(&code, ko).expect("translate sgpr med3");
        validate::validate(&dxil).expect("validate sgpr med3");
        let dis = validate::disassemble(&dxil).expect("disasm sgpr med3");
        let calls = dis.matches("call i32 @dx.op.binary.i32(").count();
        assert_eq!(calls, 6, "expected 6 binary.i32 calls (2+2+1+1, down from 16), got {calls}:\n{dis}");

        if !matches!(runner::wave32_supported(), Ok(true)) {
            runner::skip_test("no wave32");
            return;
        }
        let v0s: [u32; 10] = [0, 1, 128, 255, 256, 1000, (-1i32) as u32, (-255i32) as u32, i32::MIN as u32, i32::MAX as u32];
        let v1s: [u32; 10] = [10, 0, 200, 100, 300, 50, u32::MAX, 42, 0x8000_0001, 500];
        let mut st = runner::KernelState::default();
        for l in 0..v0s.len() {
            st.vgpr[l][0] = v0s[l];
            st.vgpr[l][1] = v1s[l];
        }
        let r = runner::run(&dxil, &st, &[]).expect("GPU run sgpr med3");
        for l in 0..v0s.len() {
            let (a, b) = (v0s[l], v1s[l]);
            let want_clamp_i = (a as i32).clamp(0, 255) as u32;
            assert_eq!(r.vgpr[l][2], want_clamp_i, "med3_i32(v0, 0, 255) lane {l}");
            assert_eq!(r.vgpr[l][3], want_clamp_i, "med3_i32(v0, 255, 0) lane {l}");
            assert_eq!(r.vgpr[l][4], a.min(255), "med3_u32(v0, 0, 255) lane {l}");
            assert_eq!(r.vgpr[l][5], a.min(b), "med3_u32(v0, 0, v1) lane {l}");
        }
    }

    #[test]
    fn dce_removes_dead_wave_quad_unary_bits_and_heap_handles_and_reconciles_flags() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::kernel::{self, KernelOptions};
        use crate::gpu::dxil::shader::Shader;
        use crate::gpu::dxil::validate;
        use crate::gpu::rdna2::encode;
        use crate::gpu::recomp::runner;

        // 1. Shader whose ONLY wave/quad/heap/unaryBits calls are dead: DCE deletes all of them
        //    and `infer_type_features` clears `WaveOps`, `ResourceHeapIndexing`, and
        //    `SamplerHeapIndexing` so the signed SM 6.6 container passes DXIL validation even
        //    when `wave_size: Some(32)` is declared.
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let u0 = s.raw_uav(0, 0);
        let z = s.m.i32c(0);
        let t = s.m.i1c(true);
        let lane = s.wave_lane_index();
        let _dead_ballot = s.wave_ballot(t);
        let _dead_rla = s.wave_read_lane_at(lane, z);
        let _dead_rlf = s.wave_read_lane_first(lane);
        let _dead_quad = s.quad_read_lane_at(lane, z);
        let i32t = s.m.i32();
        let _dead_fbl = s.op(32, "unaryBits", Some(i32t), i32t, &[lane], FnAttrs::ReadNone);
        let _dead_res_h = s.handle_from_heap(z, false, true);
        let _dead_smp_h = s.handle_from_heap(z, true, true);
        let k42 = s.m.i32c(42);
        s.raw_store(u0, z, &[k42]);
        let dxil_clean = s.try_finish([32, 1, 1], Some(32)).expect("finish dead-wave compute");
        validate::validate(&dxil_clean).expect("validate dead-wave compute");
        let dis_clean = validate::disassemble(&dxil_clean).expect("disasm dead-wave compute");
        for forbidden in [
            "dx.op.waveActiveBallot",
            "dx.op.waveReadLaneAt",
            "dx.op.waveReadLaneFirst",
            "dx.op.quadReadLaneAt",
            "dx.op.waveGetLaneIndex",
            "dx.op.unaryBits",
            "dx.op.createHandleFromHeap",
            "Wave level operations",
            "Resource descriptor heap indexing",
            "Sampler descriptor heap indexing",
        ] {
            assert!(!dis_clean.contains(forbidden), "expected `{forbidden}` to be eliminated:\n{dis_clean}");
        }

        // 2. Real RDNA2 compute pattern (`v_cmp_le_f32` feeding only `v_cndmask_b32`, then `vcc`
        //    overwritten so it is not live at the kernel epilogue): before wave-op DCE, the
        //    unused `vcc` `WaveActiveBallot` survived in every compute shader.
        let mut cmp_code = Vec::new();
        cmp_code.extend(encode("V_CMP_LE_F32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 1)], None).unwrap());
        cmp_code.extend(encode("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 256 + 3), ("VSRC1", 4)], None).unwrap());
        cmp_code.extend(encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 106), ("SSRC0", 128)], None).unwrap());
        cmp_code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let ko = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let dxil_cmp = kernel::translate(&cmp_code, ko).expect("translate cmp+cndmask");
        validate::validate(&dxil_cmp).expect("validate cmp+cndmask");
        let dis_cmp = validate::disassemble(&dxil_cmp).expect("disasm cmp+cndmask");
        assert_eq!(
            dis_cmp.matches("call %dx.types.fouri32 @dx.op.waveActiveBallot(").count(),
            0,
            "unused V_CMP ballot must be DCE'd:\n{dis_cmp}"
        );

        // 3. Wave32 `v_readfirstlane_b32`: the unused high-half `FirstbitLo(0)` (`dx.op.unaryBits`)
        //    must be eliminated (leaving only the single live `FirstbitLo`), while `WaveOps` stays.
        let mut rfl_code = Vec::new();
        rfl_code.extend(encode("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 256)], None).unwrap());
        rfl_code.extend(encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 4)], None).unwrap());
        rfl_code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let dxil_rfl = kernel::translate(&rfl_code, ko).expect("translate wave32 readfirstlane");
        validate::validate(&dxil_rfl).expect("validate wave32 readfirstlane");
        let dis_rfl = validate::disassemble(&dxil_rfl).expect("disasm wave32 readfirstlane");
        assert_eq!(
            dis_rfl.matches("call i32 @dx.op.unaryBits.i32(").count(),
            1,
            "dead high-half FirstbitLo(0) must be DCE'd:\n{dis_rfl}"
        );
        assert!(dis_rfl.contains("Wave level operations"), "live wave op must keep WaveOps flag:\n{dis_rfl}");

        // 4. Verify live GPU execution matches for both shaders.
        if !matches!(runner::wave32_supported(), Ok(true)) {
            runner::skip_test("no wave32");
            return;
        }
        let mut st = runner::KernelState::default();
        for l in 0..8usize {
            st.vgpr[l][0] = (l as f32).to_bits();
            st.vgpr[l][1] = 3.5f32.to_bits();
            st.vgpr[l][3] = 0x100 + l as u32;
            st.vgpr[l][4] = 0x200 + l as u32;
        }
        let r_cmp = runner::run(&dxil_cmp, &st, &[]).expect("GPU run cmp+cndmask");
        for l in 0..8usize {
            let want = if (l as f32) <= 3.5f32 { 0x200 + l as u32 } else { 0x100 + l as u32 };
            assert_eq!(r_cmp.vgpr[l][2], want, "cmp+cndmask lane {l}");
        }
        let mut st_rfl = runner::KernelState::default();
        for l in 0..8usize {
            st_rfl.vgpr[l][0] = 0xCAFE_0000 + l as u32;
        }
        let r_rfl = runner::run(&dxil_rfl, &st_rfl, &[]).expect("GPU run readfirstlane");
        for l in 0..8usize {
            assert_eq!(r_rfl.vgpr[l][5], 0xCAFE_0000, "readfirstlane lane {l}");
        }
    }

    #[test]
    fn fast_f32_to_f16_rne_matches_reference_bit_for_bit_on_gpu() {
        // `V_CVT_F16_F32` without `S_SETREG(MODE)` uses `f32_to_f16_rne`; with `S_SETREG_B32`
        // writing runtime SGPR s0 (= 0, RNE) into `MODE[3:2]` (f16/f64 rounding mode, `dp = 3`),
        // `lw.dyn_rm` is true and lowering uses `f32_to_f16_rm`.
        let mut fast_code = Vec::new();
        fast_code.extend(encode("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 256)], None).unwrap());
        fast_code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

        let mut ref_code = Vec::new();
        // `S_SETREG_B32 hwreg(HW_REG_MODE, 2, 2), s0` (`0x0881 = 1 | (2<<6) | (1<<11)`).
        ref_code.extend(encode("S_SETREG_B32", "ENC_SOPK", &[("SDST", 0), ("SIMM16", 0x0881)], None).unwrap());
        ref_code.extend(encode("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 256)], None).unwrap());
        ref_code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

        let ko = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let dxil_fast = kernel::translate(&fast_code, ko).expect("translate fast f32_to_f16_rne");
        let dxil_ref = kernel::translate(&ref_code, ko).expect("translate ref f32_to_f16_rm");
        validate::validate(&dxil_fast).expect("validate fast f32_to_f16_rne");
        validate::validate(&dxil_ref).expect("validate ref f32_to_f16_rm");
        let dis_fast = validate::disassemble(&dxil_fast).expect("disasm fast f32_to_f16_rne");
        let dis_ref = validate::disassemble(&dxil_ref).expect("disasm ref f32_to_f16_rm");
        assert!(
            dis_fast.contains("fadd float") && !dis_ref.contains("fadd float"),
            "fast path must use magic-fadd f32_to_f16_rne while ref path uses f32_to_f16_rm"
        );
        assert!(
            dxil_fast.len() < dxil_ref.len(),
            "fast f32_to_f16_rne ({} B) must be smaller than generic f32_to_f16_rm ({} B)",
            dxil_fast.len(),
            dxil_ref.len()
        );

        if !matches!(runner::wave32_supported(), Ok(true)) {
            runner::skip_test("no wave32");
            return;
        }
        // 32 exhaustive boundary f32 inputs: +/-0, f32 denormals, f16 subnormal ties, max subnormal
        // (`0x387F_DFFF -> 0x03FF`), sub->norm tie (`0x387F_E000 -> 0x0400`), normal ties, max
        // finite, 65520.0 overflow tie, Inf, sNaN, qNaN.
        const CASES: [u32; 32] = [
            0x0000_0000, 0x8000_0000, 0x0000_0001, 0x007F_FFFF,
            0x32FF_FFFF, 0x3300_0000, 0x3300_0001, 0xB300_0000,
            0xB300_0001, 0x3380_0000, 0x33C0_0000, 0x387F_DFFF,
            0x387F_E000, 0xB87F_E000, 0x387F_F000, 0x3880_0000,
            0x3880_1000, 0x3880_1001, 0x3880_3000, 0x3C00_0000,
            0x3F80_0000, 0x4540_3000, 0xC540_3000, 0x477F_E000,
            0x477F_F000, 0xC77F_F000, 0x4780_0000, 0x7F7F_FFFF,
            0x7F80_0000, 0xFF80_0000, 0x7F80_0001, 0x7FFF_FFFF,
        ];
        let mut st = runner::KernelState::default();
        for (l, &bits) in CASES.iter().enumerate() {
            st.vgpr[l][0] = bits;
        }
        let r_fast = runner::run(&dxil_fast, &st, &[]).expect("GPU run fast f32_to_f16_rne");
        let r_ref = runner::run(&dxil_ref, &st, &[]).expect("GPU run ref f32_to_f16_rm");
        for (l, &bits) in CASES.iter().enumerate() {
            assert_eq!(
                r_fast.vgpr[l][10], r_ref.vgpr[l][10],
                "f32_to_f16_rne mismatch at lane {l} input={bits:#010x}"
            );
        }
    }

    #[test]
    fn strips_low16_mask_before_legacy_f16_to_f32_and_folds_float_and_int_identities() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::ops::{Binary, BitCount, FUnary};
        use crate::gpu::dxil::shader::Shader;

        // 1. Direct Module optimizer tests: legacyF16ToF32 mask strip, unaryBits const fold
        //    (Countbits/FirstbitLo/FirstbitHi/FirstbitSHi), waveGetLaneIndex range,
        //    select(c, true, false), (x+c)-c, Saturate/FAbs idempotence (keeping FAbs(Saturate)),
        //    post-opt select guard (must NOT elide unrelated `x == 0`), and FTZ subnormal safety.
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let uav = s.raw_uav(0, 0);
        let z = s.m.i32c(0);
        let raw = s.raw_load(uav, z, 0x7);
        let x = raw[0];
        let y = raw[1];
        let w_raw = raw[2];
        let f32_ty = s.m.f32();
        let i32_ty = s.m.i32();

        let m_ffff = s.m.i32c(0xFFFF);
        let masked_ffff = s.m.bin(BinOp::And, x, m_ffff);
        let f_stripped = s.f16_to_f32(masked_ffff);
        let m_7fff = s.m.i32c(0x7FFF);
        let masked_7fff = s.m.bin(BinOp::And, y, m_7fff);
        let f_kept = s.f16_to_f32(masked_7fff);

        let k1777 = s.m.i32c(1777);
        let xp1777 = s.m.bin(BinOp::Add, x, k1777);
        let back = s.m.bin(BinOp::Sub, xp1777, k1777);

        let cmp = s.m.cmp(Pred::Eq, x, y);
        let t1 = s.m.i1c(true);
        let f0 = s.m.i1c(false);
        let sel_id = s.m.select(cmp, t1, f0);
        let sel_u32 = s.m.cast(CastOp::ZExt, sel_id, i32_ty);

        // 0x00F0_0010: count=5, firstbit_lo=4, firstbit_hi=8; 0xFFF0_0000: firstbit_shi=12 -> sum=29.
        let c_val = s.m.i32c(0x00F0_0010);
        let cb = s.bit_count(BitCount::Countbits, c_val);
        let flo = s.bit_count(BitCount::FirstbitLo, c_val);
        let fhi = s.bit_count(BitCount::FirstbitHi, c_val);
        let c_neg = s.m.i32c(0xFFF0_0000);
        let fshi = s.bit_count(BitCount::FirstbitSHi, c_neg);

        // `waveGetLaneIndex` range is `0..=127`, so `UMax(lane, 128)` folds to `128`.
        let lane = s.wave_lane_index();
        let k128 = s.m.i32c(128);
        let lane_max = s.binary(Binary::UMax, lane, k128);

        let sat1 = s.funary(FUnary::Saturate, f_stripped);
        let sat2 = s.funary(FUnary::Saturate, sat1);
        let abs1 = s.funary(FUnary::FAbs, sat2);
        let abs2 = s.funary(FUnary::FAbs, abs1);

        // Post-opt `select(f_u == 0.0, +0.0, f_a * f_a)` with unrelated `f_u`: MUST NOT elide!
        let f_u = s.m.cast(CastOp::BitCast, w_raw, f32_ty);
        let fz = s.m.f32c(0.0f32.to_bits());
        let fu_z = s.m.cmp(Pred::FOEq, f_u, fz);
        let sq = s.m.fbin(BinOp::Mul, f_kept, f_kept, 0);
        let guarded_unrelated = s.m.select(fu_z, fz, sq);

        // FTZ safety: `fcmp oeq float fmax(f_u, subnormal), 0.0` must NOT fold to `false`!
        let f_sub = s.m.f32c(0x0000_0001);
        let f_max_sub = s.binary(Binary::FMax, f_u, f_sub);
        let sub_is_zero = s.m.cmp(Pred::FOEq, f_max_sub, fz);
        let sub_u32 = s.m.cast(CastOp::ZExt, sub_is_zero, i32_ty);

        // Post-opt `fcmp oeq float fmax(f_u, 1.0), 0.0` IS provably normal > 0: folds to `false`!
        let f_one = s.m.f32c(1.0f32.to_bits());
        let f_max_one = s.binary(Binary::FMax, f_u, f_one);
        let one_is_zero = s.m.cmp(Pred::FOEq, f_max_one, fz);
        let one_u32 = s.m.cast(CastOp::ZExt, one_is_zero, i32_ty);

        let b0 = s.m.cast(CastOp::BitCast, abs2, i32_ty);
        let b1 = s.m.cast(CastOp::BitCast, guarded_unrelated, i32_ty);
        // Sum the folded constants together first so constant folding yields `157` directly.
        let csum = s.m.bin(BinOp::Add, cb, flo);
        let csum = s.m.bin(BinOp::Add, csum, fhi);
        let csum = s.m.bin(BinOp::Add, csum, fshi);
        let csum = s.m.bin(BinOp::Add, csum, lane_max);
        let csum = s.m.bin(BinOp::Add, csum, one_u32);
        let sum = s.m.bin(BinOp::Add, back, sel_u32);
        let sum = s.m.bin(BinOp::Add, sum, sub_u32);
        let sum = s.m.bin(BinOp::Add, sum, csum);
        let o0 = s.m.i32c(16);
        let o1 = s.m.i32c(20);
        let o2 = s.m.i32c(24);
        s.raw_store(uav, o0, &[b0]);
        s.raw_store(uav, o1, &[b1]);
        s.raw_store(uav, o2, &[sum]);
        s.m.ret();
        s.m.optimize();

        let dxil = s.finish([1, 1, 1], None);
        validate::validate(&dxil).expect("validate opt folds");
        let dis = validate::disassemble(&dxil).expect("disasm opt folds");
        assert!(!dis.contains("65535"), "& 0xFFFF before legacyF16ToF32 must be stripped:\n{dis}");
        assert!(dis.contains("32767"), "& 0x7FFF (sign-bit clear) before legacyF16ToF32 must be kept:\n{dis}");
        assert!(!dis.contains("1777"), "(x + 1777) - 1777 must fold to x:\n{dis}");
        assert!(!dis.contains("dx.op.unaryBits.i32"), "constant unaryBits calls must fold:\n{dis}");
        assert!(!dis.contains("dx.op.binary.i32"), "UMax(waveGetLaneIndex, 128) must fold to 128:\n{dis}");
        // Folded constant sum = 5 + 4 + 8 + 12 (unaryBits) + 128 (UMax(lane, 128)) + 0 (fmax(u,1)==0) = 157.
        assert!(
            dis.lines().any(|l| l.contains("add i32") && l.trim_end().ends_with(", 157")),
            "folded unaryBits + lane_max + one_is_zero sum must equal 157:\n{dis}"
        );
        assert_eq!(dis.matches("Saturate(value)").count(), 1, "Saturate(Saturate(x)) must fold to one Saturate:\n{dis}");
        assert_eq!(dis.matches("FAbs(value)").count(), 1, "FAbs(FAbs(Saturate(x))) must fold to one FAbs (keeping FAbs over Saturate):\n{dis}");
        assert!(!dis.contains("i1 true, i1 false"), "select(c, true, false) must fold to c:\n{dis}");
        assert!(dis.contains("select i1") && dis.contains("float 0.000000e+00"), "select(f_u == 0, +0.0, f_kept * f_kept) with unrelated f_u must NOT elide:\n{dis}");
        assert_eq!(dis.matches("fcmp oeq float").count(), 2, "subnormal fmax == 0.0 and f_u == 0.0 must stay while normal fmax(1.0) == 0.0 folds:\n{dis}");

        // 2. Live GPU test of `mul_legacy` and `fma_legacy` zero-guard elision vs bit-exact
        //    preservation of `-0.0` sign bits and `0 * Inf == 0`.
        const V: u64 = 256;
        let mut code = Vec::new();
        // Set EXEC_LO = -1 (`0xFFFF_FFFF`) so `act()` folds to constant `true` (as in real
        // compute/PS entrypoints) and VGPR writes expose `uitofp`/`Saturate` directly to `float_range_f32`.
        code.extend(encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 193)], None).unwrap());
        // v10 = v_mul_legacy_f32(v0, v0) -> elided (`same_f32_value`)
        code.extend(encode("V_MUL_LEGACY_F32", "ENC_VOP2", &[("VDST", 10), ("SRC0", V), ("VSRC1", 0)], None).unwrap());
        // v3 = uitof(v5), v4 = uitof(v6), v11 = v_mul_legacy_f32(v3, v4) -> elided (`is_nonneg_finite`)
        code.extend(encode("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 3), ("SRC0", V + 5)], None).unwrap());
        code.extend(encode("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 6)], None).unwrap());
        code.extend(encode("V_MUL_LEGACY_F32", "ENC_VOP2", &[("VDST", 11), ("SRC0", V + 3), ("VSRC1", 4)], None).unwrap());
        // v7 = saturate(v1 + 0.0), v8 = saturate(v2 + 0.0), v13 = v_fma_legacy_f32(v7, v8, 1.0) -> elided (`is_finite && rc.no_neg_zero`)
        code.extend(encode("V_ADD_F32", "ENC_VOP3", &[("VDST", 7), ("SRC0", V + 1), ("SRC1", 128), ("CLAMP", 1)], None).unwrap());
        code.extend(encode("V_ADD_F32", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 2), ("SRC1", 128), ("CLAMP", 1)], None).unwrap());
        code.extend(encode("V_FMA_LEGACY_F32", "ENC_VOP3", &[("VDST", 13), ("SRC0", V + 7), ("SRC1", V + 8), ("SRC2", 242)], None).unwrap());
        // v14 = v_fma_legacy_f32(-1.0, v1, v2) -> MUST keep guard (preserves `v2 = -0.0` when `v1 = +0.0`)
        code.extend(encode("V_FMA_LEGACY_F32", "ENC_VOP3", &[("VDST", 14), ("SRC0", 243), ("SRC1", V + 1), ("SRC2", V + 2)], None).unwrap());
        // v15 = v_mul_legacy_f32(-1.0, v1) -> MUST keep guard (preserves `+0.0` when `v1 = +0.0`, NOT `-0.0`)
        code.extend(encode("V_MUL_LEGACY_F32", "ENC_VOP2", &[("VDST", 15), ("SRC0", 243), ("VSRC1", 1)], None).unwrap());
        // v12 = v_mul_legacy_f32(v1, v2) -> MUST keep guard (`0 * Inf == 0`)
        code.extend(encode("V_MUL_LEGACY_F32", "ENC_VOP2", &[("VDST", 12), ("SRC0", V + 1), ("VSRC1", 2)], None).unwrap());
        code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

        let ko = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let dxil_m = kernel::translate(&code, ko).expect("translate mul/fma legacy cases");
        validate::validate(&dxil_m).expect("validate mul/fma legacy cases");
        let dis_m = validate::disassemble(&dxil_m).expect("disasm mul/fma legacy cases");
        if crate::gpu::dxil::prelude::rdna_float_enabled() {
            assert_eq!(
                dis_m.matches("select i1").count(),
                3,
                "only v12, v14, v15 should retain legacy zero-guard selects (v10, v11, v13 elided):\n{dis_m}"
            );
            assert_eq!(
                dis_m.matches("fcmp oeq float").count(),
                2,
                "only v1 == 0.0 and v2 == 0.0 checks (CSE'd) should remain:\n{dis_m}"
            );
        }

        if !matches!(runner::wave32_supported(), Ok(true)) {
            runner::skip_test("no wave32");
            return;
        }
        let mut st = runner::KernelState::default();
        // (v0, v1, v2, v5_u32, v6_u32)
        let inputs: [(u32, u32, u32, u32, u32); 6] = [
            (0x8000_0000, 0x0000_0000, 0x7F80_0000, 0, 5),       // (-0)*(-0)=+0; 0*Inf=+0; (-1)*+0=+0; fma(-1,+0,+Inf)=+Inf
            (0x7F80_0000, 0x7FC0_0000, 0x8000_0000, 3, 7),       // Inf*Inf=Inf; NaN*-0=+0; sat(NaN)*sat(-0)+1=1
            (0x7FC0_0001, 0x0000_0000, 0x8000_0000, 0, 0),       // NaN*NaN=NaN; fma(-1,+0,-0)=-0! mul(-1,+0)=+0!
            (0x3F80_0000, 0x3F00_0000, 0x3F00_0000, 4, 2),       // 1*1=1; sat(0.5)*sat(0.5)+1=1.25
            (0xBF80_0000, 0x4000_0000, 0x4040_0000, 10, 10),     // (-1)*(-1)=1; sat(2)*sat(3)+1=2.0
            (0x0000_0000, 0x8000_0000, 0x3F80_0000, 1, 0),       // 0*0=+0; (-0)*1=+0
        ];
        for (l, &(a, b, c, u5, u6)) in inputs.iter().enumerate() {
            st.vgpr[l][0] = a;
            st.vgpr[l][1] = b;
            st.vgpr[l][2] = c;
            st.vgpr[l][5] = u5;
            st.vgpr[l][6] = u6;
        }
        let r = runner::run(&dxil_m, &st, &[]).expect("GPU run mul/fma legacy cases");
        assert_eq!(r.vgpr[0][10], 0x0000_0000, "(-0.0)*(-0.0) must be +0.0");
        assert_eq!(r.vgpr[0][11], 0x0000_0000, "uitof(0)*uitof(5) must be +0.0");
        assert_eq!(r.vgpr[0][12], 0x0000_0000, "0 * +Inf must remain +0.0");
        assert_eq!(r.vgpr[0][15], 0x0000_0000, "mul_legacy(-1.0, +0.0) must be +0.0 (not -0.0)");
        assert_eq!(r.vgpr[1][10], 0x7F80_0000, "Inf * Inf must be +Inf");
        assert_eq!(r.vgpr[1][11], 21.0f32.to_bits());
        assert_eq!(r.vgpr[1][12], 0x0000_0000, "NaN * -0.0 must remain +0.0");
        assert_eq!(r.vgpr[1][13], 1.0f32.to_bits(), "sat(NaN)*sat(-0.0) + 1.0 must be 1.0");
        assert!(f32::from_bits(r.vgpr[2][10]).is_nan(), "NaN * NaN must be NaN");
        assert_eq!(r.vgpr[2][14], 0x8000_0000, "fma_legacy(-1.0, +0.0, -0.0) must preserve -0.0");
        assert_eq!(r.vgpr[2][15], 0x0000_0000, "mul_legacy(-1.0, +0.0) must be +0.0");
        assert_eq!(r.vgpr[3][13], 1.25f32.to_bits());
        assert_eq!(r.vgpr[4][13], 2.0f32.to_bits());
        assert_eq!(r.vgpr[5][12], 0x0000_0000, "(-0.0)*1.0 legacy mul must be +0.0");
    }

    #[test]
    fn redundant_barriers_collapse_across_local_alloca_and_readonly_calls_only() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::ops::barrier;
        use crate::gpu::dxil::shader::Shader;

        // 1. Two GROUP_SYNC barriers separated by a dynamically-indexed thread-local array alloca
        //    (NOT promoted by `opt_local_allocas`) and a `ReadOnly` (non-`ReadNone`)
        //    `dx.op.waveGetLaneIndex` call between the barriers MUST collapse to one barrier.
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let uav = s.raw_uav(0, 0);
        let i32_ty = s.m.i32();
        let arr_ty = s.m.array(4, i32_ty);
        let arr = s.m.alloca(arr_ty, 4);
        let z = s.m.i32c(0);
        let m3 = s.m.i32c(3);
        let tid = s.thread_id(0);
        let idx = s.m.bin(BinOp::And, tid, m3);
        s.barrier(barrier::GROUP_SYNC);
        let lane = s.wave_lane_index();
        let elem_ptr = s.m.gep(arr, &[z, idx]);
        s.m.store(elem_ptr, lane, 4);
        let loaded = s.m.load(elem_ptr, 4);
        s.barrier(barrier::GROUP_SYNC);
        s.raw_store(uav, z, &[loaded]);
        s.m.ret();
        s.m.optimize();
        let dxil = s.finish([32, 1, 1], None);
        validate::validate(&dxil).expect("validate local-alloca barrier elim");
        let dis = validate::disassemble(&dxil).expect("disasm local-alloca barrier elim");
        assert!(dis.contains("store i32"), "array alloca store must survive opt_local_allocas:\n{dis}");
        assert!(dis.contains("load i32"), "array alloca load must survive opt_local_allocas:\n{dis}");
        assert!(dis.contains("@dx.op.waveGetLaneIndex"), "waveGetLaneIndex call must stay live:\n{dis}");
        assert_eq!(
            dis.matches("call void @dx.op.barrier(").count(),
            1,
            "second GROUP_SYNC across thread-local array alloca + ReadOnly waveGetLaneIndex must be eliminated:\n{dis}"
        );

        // 2. Two GROUP_SYNC barriers separated by a UAV store MUST both be preserved.
        let mut s2 = Shader::new(Stage::Compute, (6, 6));
        let uav2 = s2.raw_uav(0, 0);
        let z2 = s2.m.i32c(0);
        let t2 = s2.thread_id(0);
        s2.barrier(barrier::GROUP_SYNC);
        s2.raw_store(uav2, z2, &[t2]);
        s2.barrier(barrier::GROUP_SYNC);
        let r2 = s2.raw_load(uav2, z2, 0x1);
        let o2 = s2.m.i32c(4);
        s2.raw_store(uav2, o2, &[r2[0]]);
        s2.m.ret();
        s2.m.optimize();
        let dxil2 = s2.finish([32, 1, 1], None);
        validate::validate(&dxil2).expect("validate uav-store barrier keep");
        let dis2 = validate::disassemble(&dxil2).expect("disasm uav-store barrier keep");
        assert_eq!(
            dis2.matches("call void @dx.op.barrier(").count(),
            2,
            "second GROUP_SYNC across UAV store must NOT be eliminated:\n{dis2}"
        );
    }

    /// Regression test: `float_range_f32` stays bounded at depth 4 and intentionally returns
    /// `FloatRange::unknown()` across `BinOp::Add`/`Sub`/`Mul`, `FMad`, and `Dot2..4` so
    /// `mul_legacy`/`fma_legacy` zero guards are never over-elided on arithmetic/dot chains.
    #[test]
    fn float_range_f32_stays_conservative_for_arith_and_dots() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::module::{BinOp, FnAttrs};
        use crate::gpu::dxil::ops::FUnary;
        use crate::gpu::dxil::shader::Shader;

        let mut s = Shader::new(Stage::Compute, (6, 6));
        let uav = s.raw_uav(0, 0);
        let z0 = s.m.i32c(0);
        let raw = s.raw_load(uav, z0, 0xF);
        let f32t = s.m.f32();
        let x0 = s.m.bitcast(raw[0], f32t);
        let x1 = s.m.bitcast(raw[1], f32t);
        let x2 = s.m.bitcast(raw[2], f32t);

        let sat0 = s.funary(FUnary::Saturate, x0);
        let sat1 = s.funary(FUnary::Saturate, x1);
        let abs_sat = s.funary(FUnary::FAbs, sat1); // [0, 1], finite, no_neg_zero=true
        let two = s.m.f32c(2.0f32.to_bits());
        let one = s.m.f32c(1.0f32.to_bits());

        // Direct Saturate/FAbs/const bounds at depth 4 remain recognized.
        let r_sat = s.m.float_range_f32(sat0, 4);
        assert!(r_sat.is_finite() && r_sat.lo == 0.0 && r_sat.hi == 1.0 && !r_sat.no_neg_zero);
        let r_abs = s.m.float_range_f32(abs_sat, 4);
        assert!(r_abs.is_nonneg_finite() && r_abs.lo == 0.0 && r_abs.hi == 1.0);
        assert!(s.m.can_elide_mul_legacy_guard(one, abs_sat));
        assert!(!s.m.can_elide_mul_legacy_guard(one, x2));

        // Arithmetic (`Add`/`Sub`/`Mul`), `FMad`, and `Dot2..4` must stay `FloatRange::unknown()`.
        let mul_sat = s.m.bin(BinOp::Mul, sat0, two);
        let add_sat = s.m.bin(BinOp::Add, sat0, one);
        let sub_sat = s.m.bin(BinOp::Sub, add_sat, sat1);
        let fmad_sat = s.op(46, "tertiary", Some(f32t), f32t, &[sat0, two, one], FnAttrs::ReadNone);
        let dot2 = s.op(54, "dot2", Some(f32t), f32t, &[sat0, sat1, one, one], FnAttrs::ReadNone);
        let dot3 = s.op(55, "dot3", Some(f32t), f32t, &[sat0, sat1, sat0, one, one, one], FnAttrs::ReadNone);
        let dot4 = s.op(56, "dot4", Some(f32t), f32t, &[sat0, sat1, sat0, sat1, one, one, one, one], FnAttrs::ReadNone);
        for (lbl, v) in [
            ("mul", mul_sat),
            ("add", add_sat),
            ("sub", sub_sat),
            ("fmad", fmad_sat),
            ("dot2", dot2),
            ("dot3", dot3),
            ("dot4", dot4),
        ] {
            let r = s.m.float_range_f32(v, 4);
            assert!(!r.no_nan && !r.is_finite(), "{lbl} must stay FloatRange::unknown(): {r:?}");
        }
        assert!(!s.m.can_elide_mul_legacy_guard(add_sat, abs_sat));
        assert!(!s.m.can_elide_fma_legacy_guard(mul_sat, sub_sat, one));
        assert!(!s.m.can_elide_fma_legacy_guard(dot3, dot4, one));
    }

    #[test]
    fn refine_uniform_heap_handles_fails_closed_on_divergent_alloca_wave_and_loop_sources() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::shader::Shader;
        use crate::gpu::dxil::validate;

        let count_heap_handles = |m: &Module| -> (usize, usize) {
            let (mut unif, mut nonunif) = (0usize, 0usize);
            for &i in m.blocks.iter().flatten() {
                if let Op::Call(f, args) = &m.insts[i as usize].op {
                    if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" && args.len() == 4 {
                        match m.const_u64(args[3]) {
                            Some(0) => unif += 1,
                            Some(1) => nonunif += 1,
                            _ => {}
                        }
                    }
                }
            }
            (unif, nonunif)
        };

        // 1. Cross-block alloca, divergent CondBr+Phi, threadId, waveReadLaneAt,
        //    waveReadLaneFirst, and loop-carried Phi MUST all remain nonUniform=true.
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let u0 = s.raw_uav(0, 0);
        let out = s.raw_uav(1, 0);
        let i32_ty = s.m.i32();
        let z0 = s.m.i32c(0);
        let c1 = s.m.i32c(1);
        let c2 = s.m.i32c(2);
        let c4 = s.m.i32c(4);
        let c8 = s.m.i32c(8);
        let c12 = s.m.i32c(12);
        let c16 = s.m.i32c(16);
        let c20 = s.m.i32c(20);

        let slot = s.m.alloca(i32_ty, 4);
        let u0_init = s.raw_load(u0, z0, 1)[0];
        let tid = s.thread_id(0);
        let div_cond = s.m.cmp(Pred::Eq, tid, z0);

        let then_b = s.m.new_block();
        let else_b = s.m.new_block();
        let join_b = s.m.new_block();
        let loop_hdr = s.m.new_block();
        let loop_body = s.m.new_block();
        let loop_exit = s.m.new_block();
        s.m.cond_br(div_cond, then_b, else_b);

        s.m.set_block(then_b);
        s.m.store(slot, c1, 4);
        s.m.br(join_b);

        s.m.set_block(else_b);
        s.m.store(slot, c2, 4);
        s.m.br(join_b);

        s.m.set_block(join_b);
        // (a) Divergent CondBr + Op::Phi([1, then_b], [2, else_b])
        let phi_div = s.m.phi(i32_ty);
        s.m.add_incoming(phi_div, c1, then_b);
        s.m.add_incoming(phi_div, c2, else_b);
        // (b) Cross-block alloca load
        let alloca_idx = s.m.load(slot, 4);
        // (c) waveReadLaneAt & waveReadLaneFirst
        let w_at = s.wave_read_lane_at(tid, z0);
        let w_first = s.wave_read_lane_first(tid);

        for (idx_val, dst_off) in [
            (alloca_idx, z0),
            (phi_div, c4),
            (tid, c8),
            (w_at, c12),
            (w_first, c16),
        ] {
            let h = s.heap_raw_buffer(idx_val, false, true);
            let v = s.raw_load(h, z0, 1)[0];
            s.raw_store(out, dst_off, &[v]);
        }
        s.m.br(loop_hdr);

        // (d) Divergent loop-carried Phi (`loop_phi < tid` -> must fail closed!)
        s.m.set_block(loop_hdr);
        let loop_phi = s.m.phi(i32_ty);
        s.m.add_incoming(loop_phi, u0_init, join_b);
        let cont = s.m.cmp(Pred::ULt, loop_phi, tid);
        s.m.cond_br(cont, loop_body, loop_exit);

        s.m.set_block(loop_body);
        let h_loop = s.heap_raw_buffer(loop_phi, false, true);
        let v_loop = s.raw_load(h_loop, z0, 1)[0];
        s.raw_store(out, c20, &[v_loop]);
        let next_idx = s.m.bin(BinOp::Add, loop_phi, c1);
        s.m.add_incoming(loop_phi, next_idx, loop_body);
        s.m.br(loop_hdr);

        s.m.set_block(loop_exit);
        s.m.ret();

        s.m.optimize();
        s.m.refine_uniform_heap_handles();

        let (unif, nonunif) = count_heap_handles(&s.m);
        assert_eq!(unif, 0, "divergent/alloca/wave/divergent-loop handles must NOT become uniform (unif={unif}, nonunif={nonunif})");
        assert_eq!(nonunif, 6, "all 6 non-uniform handles must survive with nonUniform=true");
        let dxil = s.finish_optimized([32, 1, 1], None).expect("finish fail-closed shader");
        validate::validate(&dxil).expect("validate fail-closed shader");

        // 1b. Uniform loop-carried Phi (`loop_phi = Phi(u0_init, loop_phi + 1)` with uniform
        //     `loop_phi < u0_lim`) MUST be promoted to `nonUniform=false` by cycle-safe phi analysis.
        let mut s_uloop = Shader::new(Stage::Compute, (6, 6));
        let u0_ul = s_uloop.raw_uav(0, 0);
        let out_ul = s_uloop.raw_uav(1, 0);
        let i32_ul = s_uloop.m.i32();
        let z0_ul = s_uloop.m.i32c(0);
        let c1_ul = s_uloop.m.i32c(1);
        let c4_ul = s_uloop.m.i32c(4);
        let init_ul = s_uloop.raw_load(u0_ul, z0_ul, 1)[0];
        let lim_ul = s_uloop.raw_load(u0_ul, c4_ul, 1)[0];
        let entry_ul = s_uloop.m.current_block();
        let hdr_ul = s_uloop.m.new_block();
        let body_ul = s_uloop.m.new_block();
        let exit_ul = s_uloop.m.new_block();
        s_uloop.m.br(hdr_ul);

        s_uloop.m.set_block(hdr_ul);
        let phi_ul = s_uloop.m.phi(i32_ul);
        s_uloop.m.add_incoming(phi_ul, init_ul, entry_ul);
        let cond_ul = s_uloop.m.cmp(Pred::ULt, phi_ul, lim_ul);
        s_uloop.m.cond_br(cond_ul, body_ul, exit_ul);

        s_uloop.m.set_block(body_ul);
        let h_ul = s_uloop.heap_raw_buffer(phi_ul, false, true);
        let v_ul = s_uloop.raw_load(h_ul, z0_ul, 1)[0];
        s_uloop.raw_store(out_ul, z0_ul, &[v_ul]);
        let next_ul = s_uloop.m.bin(BinOp::Add, phi_ul, c1_ul);
        s_uloop.m.add_incoming(phi_ul, next_ul, body_ul);
        s_uloop.m.br(hdr_ul);

        s_uloop.m.set_block(exit_ul);
        s_uloop.m.ret();

        s_uloop.m.optimize();
        s_uloop.m.refine_uniform_heap_handles();
        let (unif_ul, nonunif_ul) = count_heap_handles(&s_uloop.m);
        assert_eq!(
            (unif_ul, nonunif_ul),
            (1, 0),
            "uniform loop-carried phi handle must promote to nonUniform=false (unif={unif_ul}, nonunif={nonunif_ul})"
        );
        let dxil_ul = s_uloop.finish_optimized([32, 1, 1], None).expect("finish uniform-loop shader");
        validate::validate(&dxil_ul).expect("validate uniform-loop shader");

        // 2. Any write to `u0` clears `u0_handles`, so a `rawBufferLoad(u0, const)` handle stays nonUniform=true.
        let mut s2 = Shader::new(Stage::Compute, (6, 6));
        let u0_rw = s2.raw_uav(0, 0);
        let out2 = s2.raw_uav(1, 0);
        let z0_2 = s2.m.i32c(0);
        let c4_2 = s2.m.i32c(4);
        let c24_2 = s2.m.i32c(24);
        s2.raw_store(u0_rw, z0_2, &[c24_2]);
        let idx2 = s2.raw_load(u0_rw, c4_2, 1)[0];
        let h2 = s2.heap_raw_buffer(idx2, false, true);
        let v2 = s2.raw_load(h2, z0_2, 1)[0];
        s2.raw_store(out2, z0_2, &[v2]);
        s2.m.ret();

        s2.m.optimize();
        s2.m.refine_uniform_heap_handles();
        let (unif2, nonunif2) = count_heap_handles(&s2.m);
        assert_eq!((unif2, nonunif2), (0, 1), "writing to u0 must disable u0 uniformity");
        let dxil2 = s2.finish_optimized([32, 1, 1], None).expect("finish u0-write shader");
        validate::validate(&dxil2).expect("validate u0-write shader");

        // 3. `globallycoherent` heap load (cross-wave poll) and heap load reachable after a heap
        //    store (Volta+ ITS divergent-store race) MUST fail closed on the dependent handle.
        let mut s3 = Shader::new(Stage::Compute, (6, 6));
        let u0_3 = s3.raw_uav(0, 0);
        let out3 = s3.raw_uav(1, 0);
        let z0_3 = s3.m.i32c(0);
        let c4_3 = s3.m.i32c(4);
        let base_slot = s3.raw_load(u0_3, z0_3, 1)[0];
        let base_slot2 = s3.raw_load(u0_3, c4_3, 1)[0];
        let coh_buf = s3.heap_raw_buffer_uav_with_uniform(base_slot, true, true);
        let coh_idx = s3.raw_load(coh_buf, z0_3, 1)[0];
        let dep_coh = s3.heap_raw_buffer(coh_idx, false, true);
        let coh_val = s3.raw_load(dep_coh, z0_3, 1)[0];
        // Write to heap UAV, then read back at uniform address and use as handle index:
        let rw_buf = s3.heap_raw_buffer_uav_with_uniform(base_slot2, false, true);
        s3.raw_store(rw_buf, c4_3, &[coh_val]);
        let post_wr_idx = s3.raw_load(rw_buf, c4_3, 1)[0];
        let dep_wr = s3.heap_raw_buffer(post_wr_idx, false, true);
        let wr_val = s3.raw_load(dep_wr, z0_3, 1)[0];
        s3.raw_store(out3, z0_3, &[wr_val]);
        s3.m.ret();

        s3.m.optimize();
        s3.m.refine_uniform_heap_handles();
        // `coh_buf` and `rw_buf` use `base_slot` (from read-only u0 -> uniform), while `dep_coh`
        // (from globallycoherent load) and `dep_wr` (from post-heap-store load) MUST stay nonUniform=true!
        let (unif3, nonunif3) = count_heap_handles(&s3.m);
        assert_eq!(
            (unif3, nonunif3),
            (2, 2),
            "globallycoherent and post-heap-store dependent handles must stay nonUniform=true"
        );
        let dxil3 = s3.finish_optimized([32, 1, 1], None).expect("finish coherent/post-write shader");
        validate::validate(&dxil3).expect("validate coherent/post-write shader");
    }

    #[test]
    fn refine_uniform_heap_handles_promotes_uniform_chains_alongside_divergent_vmem() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::ops::{CompType, TexKind};
        use crate::gpu::dxil::shader::Shader;
        use crate::gpu::dxil::validate;

        let mut s = Shader::new(Stage::Compute, (6, 6));
        let u0 = s.raw_uav(0, 0);
        let out = s.raw_uav(1, 0);
        let i32_ty = s.m.i32();
        let z0 = s.m.i32c(0);
        let c1 = s.m.i32c(1);
        let c4 = s.m.i32c(4);
        let c8 = s.m.i32c(8);
        let c12 = s.m.i32c(12);
        let c16 = s.m.i32c(16);

        let u0_a = s.raw_load(u0, z0, 1)[0];
        let u0_b = s.raw_load(u0, c4, 1)[0];
        let gid = s.group_id(0);
        let u0_cond = s.m.cmp(Pred::Ne, u0_a, z0);

        // 1. SMEM heap handle from `rawBufferLoad(u0, const)` + `select`: flips to nonUniform=false.
        let sel_idx = s.m.select(u0_cond, u0_a, u0_b);
        let smem_buf = s.heap_raw_buffer(sel_idx, false, true);

        // 2. Uniform-`CondBr` diamond producing `Op::Phi`: stays a Phi after `optimize()`.
        let u_then = s.m.new_block();
        let u_else = s.m.new_block();
        let u_join = s.m.new_block();
        s.m.cond_br(u0_cond, u_then, u_else);

        s.m.set_block(u_then);
        s.raw_store(out, z0, &[u0_a]);
        let t_off = s.m.bin(BinOp::Add, u0_a, gid);
        s.m.br(u_join);

        s.m.set_block(u_else);
        s.raw_store(out, c4, &[u0_b]);
        let e_off = s.m.bin(BinOp::Add, u0_b, c4);
        s.m.br(u_join);

        s.m.set_block(u_join);
        let phi_unif = s.m.phi(i32_ty);
        s.m.add_incoming(phi_unif, t_off, u_then);
        s.m.add_incoming(phi_unif, e_off, u_else);

        // 3. Chained `rawBufferLoad(heap(uniform), uniform_phi)` -> Texture handle: flips to nonUniform=false.
        let desc_words = s.raw_load(smem_buf, phi_unif, 0x3);
        let tex = s.heap_texture(desc_words[0], TexKind::D2, false, CompType::F32, 4, true);
        let tex_val = s.texture_load(tex, Some(z0), &[z0, z0], &[])[0];
        let tex_bits = s.m.bitcast(tex_val, i32_ty);
        s.raw_store(out, c8, &[tex_bits]);

        // 4. Uniform `@ucl_rodata` load -> heap handle: flips to nonUniform=false.
        let ro_arr = s.m.array(2, i32_ty);
        let ro_init = s.m.aggregate(ro_arr, &[c4, c8]);
        let ro_g = s.m.global("ucl_rodata", ro_arr, 0, Some(ro_init), true, 4);
        let ro_elem = s.m.bin(BinOp::And, u0_a, c1);
        let ro_ptr = s.m.gep(ro_g, &[z0, ro_elem]);
        let ro_idx = s.m.load(ro_ptr, 4);
        let ro_buf = s.heap_raw_buffer(ro_idx, false, true);
        let ro_val = s.raw_load(ro_buf, z0, 1)[0];
        s.raw_store(out, c12, &[ro_val]);

        // 5. Divergent `threadId`-indexed VMEM handle in the same shader: MUST stay nonUniform=true!
        let tid = s.thread_id(0);
        let vmem_buf = s.heap_raw_buffer(tid, false, true);
        let vmem_val = s.raw_load(vmem_buf, z0, 1)[0];
        s.raw_store(out, c16, &[vmem_val]);
        s.m.ret();

        s.m.optimize();
        s.m.refine_uniform_heap_handles();

        let has_phi = s.m.blocks.iter().flatten().any(|&i| matches!(s.m.insts[i as usize].op, Op::Phi(_)));
        assert!(has_phi, "expected uniform CondBr Phi to survive optimize()");

        let (mut unif, mut nonunif) = (0usize, 0usize);
        for &i in s.m.blocks.iter().flatten() {
            if let Op::Call(f, args) = &s.m.insts[i as usize].op {
                if s.m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" && args.len() == 4 {
                    match s.m.const_u64(args[3]) {
                        Some(0) => unif += 1,
                        Some(1) => nonunif += 1,
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(
            (unif, nonunif),
            (3, 1),
            "expected SMEM + Texture + rodata handles uniform (3) and threadId VMEM handle non-uniform (1)"
        );

        let dxil = s.finish_optimized([32, 1, 1], None).expect("finish mixed uniformity shader");
        validate::validate(&dxil).expect("validate mixed uniformity shader");
    }

    #[test]
    fn refine_uniform_heap_handles_ignores_texture_store_and_cses_block_local_handles() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::ops::{CompType, TexKind};
        use crate::gpu::dxil::shader::Shader;
        use crate::gpu::dxil::validate;

        let count_heap_handles_in_block = |m: &Module, b: Block| -> (usize, usize) {
            let (mut unif, mut nonunif) = (0usize, 0usize);
            for &i in &m.blocks[b.0 as usize] {
                if let Op::Call(f, args) = &m.insts[i as usize].op {
                    if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" && args.len() == 4 {
                        match m.const_u64(args[3]) {
                            Some(0) => unif += 1,
                            Some(1) => nonunif += 1,
                            _ => {}
                        }
                    }
                }
            }
            (unif, nonunif)
        };

        // 1. `dx.op.textureStore` must NOT poison subsequent descriptor `rawBufferLoad` uniformity,
        //    and newly-uniform duplicate `(idx, is_sampler, false)` heap handles CSE within a block
        //    while staying separate across blocks (RDNA4 block-locality).
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let u0 = s.raw_uav(0, 0);
        let out = s.raw_uav(1, 0);
        let z0 = s.m.i32c(0);
        let c4 = s.m.i32c(4);
        let c8 = s.m.i32c(8);
        let f1 = s.m.f32c(1.0f32.to_bits());
        let slot_desc = s.raw_load(u0, z0, 1)[0];
        let slot_tex = s.raw_load(u0, c4, 1)[0];
        let cond_val = s.raw_load(u0, c8, 1)[0];
        let cond = s.m.cmp(Pred::Ne, cond_val, z0);

        // Emit a `textureStore` BEFORE reading a descriptor table from a heap raw buffer.
        let tex_uav = s.heap_texture(slot_tex, TexKind::D2, true, CompType::F32, 4, true);
        s.texture_store(tex_uav, &[z0, z0], [f1, f1, f1, f1]);

        // Two identical `(slot_desc, coherent=false)` handles in the entry block -> must CSE to 1!
        let desc_buf_a = s.heap_raw_buffer(slot_desc, false, true);
        let desc_buf_b = s.heap_raw_buffer(slot_desc, false, true);
        let idx_a = s.raw_load(desc_buf_a, z0, 1)[0];
        let idx_b = s.raw_load(desc_buf_b, c4, 1)[0];
        let dep_buf = s.heap_raw_buffer(idx_a, false, true);
        let v_entry = s.raw_load(dep_buf, z0, 1)[0];
        let sum_entry = s.m.bin(BinOp::Add, v_entry, idx_b);
        s.raw_store(out, z0, &[sum_entry]);

        let entry_b = s.m.current_block();
        let then_b = s.m.new_block();
        let done_b = s.m.new_block();
        s.m.cond_br(cond, then_b, done_b);

        // Separate block reusing the same `slot_desc` -> MUST keep its own block-local handle!
        s.m.set_block(then_b);
        let desc_buf_then = s.heap_raw_buffer(slot_desc, false, true);
        let v_then = s.raw_load(desc_buf_then, c8, 1)[0];
        s.raw_store(out, c4, &[v_then]);
        s.m.br(done_b);

        s.m.set_block(done_b);
        s.m.ret();

        s.m.optimize();
        s.m.refine_uniform_heap_handles();

        // Entry block had 4 heap handles (`tex_uav`, `desc_buf_a`, `desc_buf_b`, `dep_buf`).
        // All 4 become uniform (`textureStore` does NOT poison `dep_buf`!) and `desc_buf_a/b` CSE
        // into 1 -> exactly 3 uniform handles in `entry_b`, 0 non-uniform.
        assert_eq!(
            count_heap_handles_in_block(&s.m, entry_b),
            (3, 0),
            "textureStore must not poison rawBufferLoad uniformity and duplicate entry handles must CSE"
        );
        // `then_b` must retain its own block-local uniform handle (no cross-block CSE).
        assert_eq!(
            count_heap_handles_in_block(&s.m, then_b),
            (1, 0),
            "block-local heap handle CSE must not share handles across basic blocks"
        );

        let dxil = s.finish_optimized([32, 1, 1], None).expect("finish textureStore+CSE shader");
        validate::validate(&dxil).expect("validate textureStore+CSE shader");
    }

    #[test]
    fn refine_uniform_heap_handles_narrow_heap_written_before_preserves_u0_and_disjoint_slots() {
        use super::super::super::container::Stage;
        use super::super::super::shader::Shader;
        use super::super::super::validate;

        let count_heap_handles = |m: &Module| -> (usize, usize) {
            let (mut unif, mut nonunif) = (0usize, 0usize);
            for b in &m.blocks {
                for &i in b {
                    if let Op::Call(f, args) = &m.insts[i as usize].op {
                        if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" && args.len() == 4 {
                            match m.const_u64(args[3]) {
                                Some(0) => unif += 1,
                                Some(1) => nonunif += 1,
                                _ => {}
                            }
                        }
                    }
                }
            }
            (unif, nonunif)
        };

        let mut s = Shader::new(Stage::Compute, (6, 6));
        let u0 = s.raw_uav(0, 0);
        let out = s.raw_uav(1, 0);
        let z0 = s.m.i32c(0);
        let c4 = s.m.i32c(4);
        let c8 = s.m.i32c(8);
        let c12 = s.m.i32c(12);
        let base = crate::gpu::recomp::MEM_HEAP_BASE;
        let slot_written = s.m.i32c(base + 1);
        let slot_ro = s.m.i32c(base + 2);

        // Write to heap slot `base + 1` FIRST (UAV handle).
        let h_wr = s.heap_raw_buffer(slot_written, true, true);
        let u0_val = s.raw_load(u0, z0, 1)[0];
        s.raw_store(h_wr, z0, &[u0_val]);

        // (1) Handle from `u0` load AFTER heap store -> MUST promote to uniform!
        let idx_u0 = s.raw_load(u0, c4, 1)[0];
        let h_u0 = s.heap_raw_buffer(idx_u0, true, true);
        let v1 = s.raw_load(h_u0, z0, 1)[0];

        // (2) Handle from `GroupId` AFTER heap store -> MUST promote to uniform!
        let gid = s.group_id(0);
        let h_gid = s.heap_raw_buffer(gid, true, true);
        let v2 = s.raw_load(h_gid, z0, 1)[0];

        // (3) Handle loaded from DISJOINT constant heap slot `base + 2` AFTER store to `base + 1` -> MUST promote!
        let h_ro = s.heap_raw_buffer(slot_ro, true, true);
        let idx_ro = s.raw_load(h_ro, z0, 1)[0];
        let h_from_ro = s.heap_raw_buffer(idx_ro, true, true);
        let v3 = s.raw_load(h_from_ro, z0, 1)[0];

        // (4) Handle loaded from WRITTEN heap slot `base + 1` AFTER store to `base + 1` -> MUST stay nonUniform=true!
        let h_wr2 = s.heap_raw_buffer(slot_written, true, true);
        let idx_wr = s.raw_load(h_wr2, z0, 1)[0];
        let h_from_wr = s.heap_raw_buffer(idx_wr, true, true);
        let v4 = s.raw_load(h_from_wr, z0, 1)[0];

        s.raw_store(out, z0, &[v1]);
        s.raw_store(out, c4, &[v2]);
        s.raw_store(out, c8, &[v3]);
        s.raw_store(out, c12, &[v4]);
        s.m.ret();

        s.m.optimize();
        s.m.refine_uniform_heap_handles();

        // Expected: `h_wr` (CSE'd with `h_wr2`), `h_u0`, `h_gid`, `h_ro`, `h_from_ro` are uniform (5);
        // ONLY `h_from_wr` stays non-uniform (1)!
        let (unif, nonunif) = count_heap_handles(&s.m);
        assert_eq!(
            (unif, nonunif),
            (5, 1),
            "post-store u0/GroupId/disjoint-slot handles must promote while same-slot post-store load stays nonUniform (unif={unif}, nonunif={nonunif})"
        );
        let dxil = s.finish_optimized([32, 1, 1], None).expect("finish narrow heap_written_before shader");
        validate::validate(&dxil).expect("validate narrow heap_written_before shader");
    }

    #[test]
    fn refine_uniform_heap_handles_coherent_and_view_windows_share_alias_class() {
        use super::super::super::container::Stage;
        use super::super::super::shader::Shader;
        use super::super::super::validate;

        let check_pair = |write_win: u32, read_win: u32, expect_nonunif: usize, label: &str| {
            let mut s = Shader::new(Stage::Compute, (6, 6));
            let u0 = s.raw_uav(0, 0);
            let out = s.raw_uav(1, 0);
            let z0 = s.m.i32c(0);
            let c4 = s.m.i32c(4);
            let base = crate::gpu::recomp::MEM_HEAP_BASE;
            let slot_wr = s.m.i32c(base + write_win);
            let slot_rd = s.m.i32c(base + read_win);
            let slot_sparse = s.m.i32c(base + 1);

            // Store through `write_win` first.
            let h_wr = s.heap_raw_buffer(slot_wr, true, true);
            let val = s.raw_load(u0, z0, 1)[0];
            s.raw_store(h_wr, z0, &[val]);

            // Load a descriptor index through `read_win` (same coherent+view alias class).
            let h_rd = s.heap_raw_buffer(slot_rd, true, true);
            let idx_rd = s.raw_load(h_rd, z0, 1)[0];
            let h_from_rd = s.heap_raw_buffer(idx_rd, true, true);
            let v_rd = s.raw_load(h_from_rd, z0, 1)[0];

            // Load a descriptor index through disjoint sparse window 1 (must still promote!).
            let h_sp = s.heap_raw_buffer(slot_sparse, true, true);
            let idx_sp = s.raw_load(h_sp, z0, 1)[0];
            let h_from_sp = s.heap_raw_buffer(idx_sp, true, true);
            let v_sp = s.raw_load(h_from_sp, z0, 1)[0];

            s.raw_store(out, z0, &[v_rd]);
            s.raw_store(out, c4, &[v_sp]);
            s.m.ret();

            s.m.optimize();
            s.m.refine_uniform_heap_handles();

            let mut nonunif = 0usize;
            for b in &s.m.blocks {
                for &i in b {
                    if let Op::Call(f, args) = &s.m.insts[i as usize].op {
                        if s.m.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                            && args.len() == 4
                            && s.m.const_u64(args[3]) == Some(1)
                        {
                            nonunif += 1;
                        }
                    }
                }
            }
            assert_eq!(nonunif, expect_nonunif, "{label}: unexpected nonUniform heap handle count");
            let dxil = s.finish_optimized([32, 1, 1], None).expect("finish alias-class shader");
            validate::validate(&dxil).expect("validate alias-class shader");
        };

        // Coherent window (slot 3) -> GPU view window (slot 4) and reverse MUST stay poisoned.
        check_pair(3, 4, 1, "store coherent(3) -> load view(4)");
        check_pair(4, 3, 1, "store view(4) -> load coherent(3)");
        check_pair(3, 15, 1, "store coherent(3) -> load view(15)");
        // Disjoint sparse windows (slot 0 -> slot 2) remain slot-precise (unpoisoned).
        check_pair(0, 2, 0, "store sparse(0) -> load sparse(2)");
    }

    #[test]
    fn bitpack_16bit_known_zero_folds_eliminate_pack_unpack_and_legacy_f16_or() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::shader::Shader;
        use crate::gpu::dxil::validate;

        let mut s = Shader::new(Stage::Compute, (6, 6));
        let u0 = s.raw_uav(0, 0);
        let out = s.raw_uav(1, 0);
        let z0 = s.m.i32c(0);
        let c4 = s.m.i32c(4);
        let c8 = s.m.i32c(8);
        let c12 = s.m.i32c(12);
        let c16 = s.m.i32c(16);
        let m_ffff = s.m.i32c(0xFFFF);

        let raw = s.raw_load(u0, z0, 0x3);
        let f32t = s.m.f32();
        let i32t = s.m.i32();
        let f0 = s.m.cast(CastOp::BitCast, raw[0], f32t);
        let f1 = s.m.cast(CastOp::BitCast, raw[1], f32t);

        let h0 = s.f32_to_f16(f0);
        let h1 = s.f32_to_f16(f1);
        assert_eq!(s.m.known_zero_bits_i32(h0, 4), 0xFFFF_0000);

        // Pack `(h0 & 0xFFFF) | ((h1 & 0xFFFF) << 16)`, then unpack both halves.
        let lo_m = s.m.bin(BinOp::And, h0, m_ffff);
        let hi_m = s.m.bin(BinOp::And, h1, m_ffff);
        let hi_sh = s.m.bin(BinOp::Shl, hi_m, c16);
        let packed = s.m.bin(BinOp::Or, lo_m, hi_sh);

        let unp_lo = s.m.bin(BinOp::And, packed, m_ffff);
        let unp_hi = s.m.bin(BinOp::LShr, packed, c16);
        // Also feed `packed` directly into `legacyF16ToF32` (ignores upper 16 bits).
        let back_lo = s.f16_to_f32(packed);
        let back_hi = s.f16_to_f32(unp_hi);
        let back_lo_i = s.m.cast(CastOp::BitCast, back_lo, i32t);
        let back_hi_i = s.m.cast(CastOp::BitCast, back_hi, i32t);

        s.raw_store(out, z0, &[unp_lo]);
        s.raw_store(out, c4, &[unp_hi]);
        s.raw_store(out, c8, &[back_lo_i]);
        s.raw_store(out, c12, &[back_hi_i]);
        s.m.ret();

        let dxil = s.try_finish([32, 1, 1], None).expect("finish bitpack fold shader");
        validate::validate(&dxil).expect("validate bitpack fold shader");
        let dis = validate::disassemble(&dxil).expect("disassemble bitpack fold shader");
        assert!(!dis.contains(" shl i32 "), "dead shl must be folded and eliminated:\n{dis}");
        assert!(!dis.contains(" or i32 "), "dead pack or must be folded and eliminated:\n{dis}");
        assert!(!dis.contains(" lshr i32 "), "dead unpack lshr must be folded and eliminated:\n{dis}");
        assert!(!dis.contains("65535"), "redundant & 0xFFFF masks must be eliminated:\n{dis}");
    }

    #[test]
    fn select_xor_uitofp_and_zext_branch_fold_and_uniform_loop_handle_hoists() {
        use crate::gpu::dxil::container::Stage;
        use crate::gpu::dxil::shader::Shader;
        use crate::gpu::dxil::validate;

        let mut s = Shader::new(Stage::Compute, (6, 6));
        let u0 = s.raw_uav(0, 0);
        let out = s.raw_uav(1, 0);
        let z0 = s.m.i32c(0);
        let c1 = s.m.i32c(1);
        let c4 = s.m.i32c(4);
        let c127 = s.m.i32c(127);
        let f32t = s.m.f32();
        let i32t = s.m.i32();

        let idx = s.raw_load(u0, z0, 0x1)[0];
        let pre = s.m.entry_block();
        let hdr = s.m.new_block();
        let exit = s.m.new_block();
        s.m.br(hdr);

        s.m.set_block(hdr);
        let iv = s.m.phi(i32t);
        let acc = s.m.phi(f32t);
        // Loop-invariant uniform heap handle inside loop: must hoist when `hoist_uniform_loop_handles` runs.
        let h_raw = s.handle_from_heap(idx, false, false);
        let h_ann = s.annotate(h_raw, 11 | 0x1000, 0);
        let loaded = s.raw_load(crate::gpu::dxil::shader::RawUav { handle: h_ann, binding: None }, z0, 0x1)[0];
        let cmp = s.m.cmp(Pred::UGt, loaded, iv);
        // select(cmp, 1, 0) -> xor 1 -> uitofp f32 must fold to select(cmp, 0.0, 1.0).
        let sel_i = s.m.select(cmp, c1, z0);
        let inv_i = s.m.bin(BinOp::Xor, c1, sel_i);
        let w_f = s.m.cast(CastOp::UIToFP, inv_i, f32t);
        let acc_next = s.m.bin(BinOp::Add, acc, w_f);
        let iv_next = s.m.bin(BinOp::Add, iv, c1);
        // zext(icmp eq iv_next, 127) -> icmp eq 0 must fold directly onto CondBr.
        let done = s.m.cmp(Pred::Eq, iv_next, c127);
        let done_i = s.m.cast(CastOp::ZExt, done, i32t);
        let cont = s.m.cmp(Pred::Eq, done_i, z0);
        s.m.add_incoming(iv, z0, pre);
        s.m.add_incoming(iv, iv_next, hdr);
        let fz = s.m.f32c(0);
        s.m.add_incoming(acc, fz, pre);
        s.m.add_incoming(acc, acc_next, hdr);
        s.m.cond_br(cont, hdr, exit);

        s.m.set_block(exit);
        let bits = s.m.cast(CastOp::BitCast, acc_next, i32t);
        s.raw_store(out, c4, &[bits]);
        s.m.ret();

        s.m.optimize();
        assert!(s.m.hoist_uniform_loop_handles(), "uniform loop-invariant heap handle must hoist to preheader");
        let dxil = s.try_finish([32, 1, 1], None).expect("finish loop fold shader");
        validate::validate(&dxil).expect("validate loop fold shader");
        let dis = validate::disassemble(&dxil).expect("disassemble loop fold shader");
        assert!(!dis.contains("uitofp"), "select+xor+uitofp must collapse to float select:\n{dis}");
        assert!(!dis.contains("zext i1"), "zext i1 on loop latch must collapse:\n{dis}");
        // Verify `createHandleFromHeap` sits before the loop header label (in `%0`).
        let before_loop = dis.split("; <label>:").next().unwrap_or("");
        assert!(
            before_loop.contains("@dx.op.createHandleFromHeap(") && before_loop.contains("@dx.op.annotateHandle("),
            "uniform heap handle + annotate must hoist into preheader:\n{dis}"
        );
    }

}

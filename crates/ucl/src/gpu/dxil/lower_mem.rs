//! Memory lowering: scalar loads, buffer / typed buffer, flat / global, LDS,
//! atomics and kernel exports on the kernel ABI's flat `mem` window (port of
//! `recomp/emit.rs` `smem` / `mubuf` / `flat` / `ds` / `export` and
//! `PRELUDE_MEM`). Accesses of disabled lanes are real branches.

use super::lower::{err, Dst, LResult, Lw, VAR_VGPR};
use super::module::{BinOp, Pred, RmwOp, Value};
use super::ops::{AtomicOp, WaveBit};
use super::lower_window::Ea;
use super::shader::RawUav;
use crate::gpu::rdna2::{self, Decoded};
use crate::gpu::recomp::emit::buf_format_info;
use crate::gpu::recomp::{KERNEL_EXPORTS, KERNEL_LANES};

/// Temporary SSA variables (merged across guarded blocks, never loaded / stored).
pub const VAR_TMP: u32 = 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BufKind {
    Load,
    Store,
    FormatLoad,
    FormatStore,
}

fn buffer_op(name: &str) -> Option<(BufKind, u64)> {
    let n = |suffix: &str| -> Option<u64> {
        Some(match suffix {
            "dword" | "x" => 1,
            "dwordx2" | "xy" => 2,
            "dwordx3" | "xyz" => 3,
            "dwordx4" | "xyzw" => 4,
            _ => return None,
        })
    };
    if let Some(r) = name.strip_prefix("buffer_load_format_").or_else(|| name.strip_prefix("tbuffer_load_format_")) {
        return Some((BufKind::FormatLoad, n(r)?));
    }
    if let Some(r) = name.strip_prefix("buffer_store_format_").or_else(|| name.strip_prefix("tbuffer_store_format_")) {
        return Some((BufKind::FormatStore, n(r)?));
    }
    if let Some(r) = name.strip_prefix("buffer_load_") {
        return Some((BufKind::Load, n(r)?));
    }
    if let Some(r) = name.strip_prefix("buffer_store_") {
        return Some((BufKind::Store, n(r)?));
    }
    None
}

fn buffer_format_d16(name: &str) -> Option<(BufKind, u64, bool)> {
    let (kind, r) = if let Some(r) = name.strip_prefix("buffer_load_format_d16_").or_else(|| name.strip_prefix("tbuffer_load_format_d16_")) {
        (BufKind::FormatLoad, r)
    } else if let Some(r) = name.strip_prefix("buffer_store_format_d16_").or_else(|| name.strip_prefix("tbuffer_store_format_d16_")) {
        (BufKind::FormatStore, r)
    } else {
        return None;
    };
    let (components, high) = match r {
        "x" => (1, false),
        "xy" => (2, false),
        "xyz" => (3, false),
        "xyzw" => (4, false),
        "hi_x" => (1, true),
        _ => return None,
    };
    Some((kind, components, high))
}

fn d16_small(op: &str) -> Option<(u32, bool, bool, u32)> {
    Some(match op {
        "load_ubyte_d16" => (1, false, false, 0),
        "load_ubyte_d16_hi" => (1, false, false, 1),
        "load_sbyte_d16" => (1, true, false, 0),
        "load_sbyte_d16_hi" => (1, true, false, 1),
        "load_short_d16" => (2, false, false, 0),
        "load_short_d16_hi" => (2, false, false, 1),
        "store_byte_d16_hi" => (1, false, true, 1),
        "store_short_d16_hi" => (2, false, true, 1),
        _ => return None,
    })
}

fn flat_small(op: &str) -> Option<(u32, bool, bool, u32)> {
    Some(match op {
        "load_ubyte" => (1, false, false, 2),
        "load_sbyte" => (1, true, false, 2),
        "load_ushort" => (2, false, false, 2),
        "load_sshort" => (2, true, false, 2),
        "store_byte" => (1, false, true, 2),
        "store_short" => (2, false, true, 2),
        _ => return d16_small(op),
    })
}

fn ds_d16(name: &str) -> Option<(u32, bool, bool, u32)> {
    Some(match name {
        "ds_read_u8_d16" => (8, false, false, 0),
        "ds_read_u8_d16_hi" => (8, false, false, 1),
        "ds_read_i8_d16" => (8, true, false, 0),
        "ds_read_i8_d16_hi" => (8, true, false, 1),
        "ds_read_u16_d16" => (16, false, false, 0),
        "ds_read_u16_d16_hi" => (16, false, false, 1),
        "ds_write_b8_d16_hi" => (8, false, true, 1),
        "ds_write_b16_d16_hi" => (16, false, true, 1),
        _ => return None,
    })
}

/// Where a 32-bit atomic works.
#[derive(Clone, Copy)]
enum At {
    Mem(Value),
    Lds(Value),
}

/// Whether a single decoded RDNA2 instruction can lower through `Lw::st_bytes` with a 16-bit
/// (or runtime-sized formatted) store, which is the only codegen affected by
/// `UCL_NATIVE_16BIT_STORE=1`.
pub(crate) fn rdna2_op_uses_native_16bit_store(enc_name: &str, name: &str) -> bool {
    match enc_name {
        "ENC_MUBUF" | "ENC_MTBUF" => {
            if matches!(buffer_op(name), Some((BufKind::FormatStore, _)))
                || matches!(buffer_format_d16(name), Some((BufKind::FormatStore, _, _)))
            {
                return true;
            }
            let op = name.trim_start_matches("buffer_");
            op == "store_short" || matches!(d16_small(op), Some((2, _, true, _)))
        }
        "ENC_FLAT" | "ENC_FLAT_GLBL" => {
            let op = name.trim_start_matches("global_").trim_start_matches("flat_");
            matches!(flat_small(op), Some((2, _, true, _)))
        }
        _ => false,
    }
}

/// Scan decoded RDNA2 machine code bytes to determine whether `UCL_NATIVE_16BIT_STORE=1` can
/// alter the emitted DXIL. Skips counted rodata segments (`xbox::split_segments`) and only
/// inspects `ENC_MUBUF`/`ENC_MTBUF`/`ENC_FLAT`/`ENC_FLAT_GLBL` encodings.
pub(crate) fn code_uses_native_16bit_store(code: &[u8]) -> bool {
    for seg in crate::gpu::xbox::split_segments(code) {
        if seg.counted_data {
            continue;
        }
        let bytes = &code[seg.offset..seg.offset + seg.len];
        let mut off = 0usize;
        while off + 4 <= bytes.len() {
            match rdna2::decode(&bytes[off..], off as u64) {
                Ok(d) => {
                    if matches!(d.enc.name, "ENC_MUBUF" | "ENC_MTBUF" | "ENC_FLAT" | "ENC_FLAT_GLBL") {
                        let name = d.inst.name.to_ascii_lowercase();
                        if rdna2_op_uses_native_16bit_store(d.enc.name, &name) {
                            return true;
                        }
                    }
                    off += d.len.max(4);
                }
                Err(_) => off += 4,
            }
        }
    }
    false
}

/// Scan a console shader container's RDNA2 microcode for hardware stage `hw` (`4` = VS, `5` = PS,
/// `6` = CS, `7` = MS) to determine whether `UCL_NATIVE_16BIT_STORE=1` can alter its translated
/// DXIL. Shaders with zero 16-bit or formatted buffer stores return `false` and keep the base cache
/// identity and warm driver PSOs.
pub(crate) fn stage_blob_uses_native_16bit_store(blob: &[u8], hw: u8) -> bool {
    let Some(sh) = crate::gpu::xbox::parse(blob) else {
        return false;
    };
    let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == hw)) else {
        return false;
    };
    let Some(p) = f.programs.first() else {
        return false;
    };
    let Some(code) = f.data.get(p.offset..p.offset + p.len) else {
        return false;
    };
    code_uses_native_16bit_store(code)
}

/// Whether a single decoded RDNA2 instruction can lower through `Lw::st_bytes` /
/// `Lw::st_bytes_format` into `st_part` / `st_part_on`, which is the only codegen affected by
/// `UCL_BYTE_STORE_CHECK=1`.
pub(crate) fn rdna2_op_uses_subdword_store(enc_name: &str, name: &str) -> bool {
    match enc_name {
        "ENC_MUBUF" | "ENC_MTBUF" => {
            if matches!(buffer_op(name), Some((BufKind::FormatStore, _)))
                || matches!(buffer_format_d16(name), Some((BufKind::FormatStore, _, _)))
            {
                return true;
            }
            let op = name.trim_start_matches("buffer_");
            matches!(op, "store_byte" | "store_short")
                || matches!(d16_small(op), Some((_, _, true, _)))
        }
        "ENC_FLAT" | "ENC_FLAT_GLBL" => {
            let op = name.trim_start_matches("global_").trim_start_matches("flat_");
            matches!(flat_small(op), Some((_, _, true, _)))
        }
        _ => false,
    }
}

/// Scan decoded RDNA2 machine code bytes to determine whether `UCL_BYTE_STORE_CHECK=1` can alter
/// the emitted DXIL.
pub(crate) fn code_uses_subdword_store(code: &[u8]) -> bool {
    for seg in crate::gpu::xbox::split_segments(code) {
        if seg.counted_data {
            continue;
        }
        let bytes = &code[seg.offset..seg.offset + seg.len];
        let mut off = 0usize;
        while off + 4 <= bytes.len() {
            match rdna2::decode(&bytes[off..], off as u64) {
                Ok(d) => {
                    if matches!(d.enc.name, "ENC_MUBUF" | "ENC_MTBUF" | "ENC_FLAT" | "ENC_FLAT_GLBL") {
                        let name = d.inst.name.to_ascii_lowercase();
                        if rdna2_op_uses_subdword_store(d.enc.name, &name) {
                            return true;
                        }
                    }
                    off += d.len.max(4);
                }
                Err(_) => off += 4,
            }
        }
    }
    false
}

/// Scan a console shader container's RDNA2 microcode for hardware stage `hw` (`4` = VS, `5` = PS,
/// `6` = CS, `7` = MS) to determine whether `UCL_BYTE_STORE_CHECK=1` can alter its translated
/// DXIL.
pub(crate) fn stage_blob_uses_subdword_store(blob: &[u8], hw: u8) -> bool {
    let Some(sh) = crate::gpu::xbox::parse(blob) else {
        return false;
    };
    let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == hw)) else {
        return false;
    };
    let Some(p) = f.programs.first() else {
        return false;
    };
    let Some(code) = f.data.get(p.offset..p.offset + p.len) else {
        return false;
    };
    code_uses_subdword_store(code)
}

/// Scan a console compute shader container's RDNA2 microcode (`hw == 6`) to determine whether
/// `UCL_BYTE_STORE_CHECK=1` can alter its translated DXIL.
pub(crate) fn compute_blob_uses_subdword_store(blob: &[u8]) -> bool {
    stage_blob_uses_subdword_store(blob, 6)
}

/// Scan a console compute shader container's RDNA2 microcode (`hw == 6`) to determine whether
/// `UCL_NATIVE_16BIT_STORE=1` can alter its translated DXIL.
pub(crate) fn compute_blob_uses_native_16bit_store(blob: &[u8]) -> bool {
    stage_blob_uses_native_16bit_store(blob, 6)
}

/// Hoisted descriptor-level format info for `FormatLoad` / `FormatStore`.
#[derive(Clone, Copy)]
pub struct FmtDesc {
    pub info: Value,
    pub n: Value,
    pub ty: Value,
    pub isint: Value,
    pub nb: Value,
    pub has: Value,
    pub sign_bit: Value,
    pub normalized: Value,
    pub float_format: Value,
    /// True when `info` is one of the 12 exact 32-bit raw pass-through formats
    /// (`32`, `32_32`, `32_32_32`, `32_32_32_32` × `{UINT, SINT, FLOAT}`, `nb ∈ {4,8,12,16}`).
    pub raw32: Value,
    /// True when `info` is `8_8_8_8_UNORM` (format index 56, `nb == 4`).
    pub rgba8_unorm: Value,
}

/// IEEE-754 `f32` bits of `2^-k / (2^k - 1)` for normalized effective bit-width
/// `k = w - sign_bit` in `1..=16` (index `0` is `0.0` for non-normalized / missing
/// components). Paired with `s_hi = 2^-k` (`(127 - k) << 23`), every code
/// `x ∈ [-2^k, 2^k - 1]` satisfies `max(fma(x, s_lo, x * s_hi), -1.0) == max(x / (2^k - 1), -1.0)`
/// with 0-ULP bit-identity under both fused and unfused `FMad`.
const NORM_SCALE_LO_BITS: [u32; 17] = [
    0x0000_0000, // k = 0 (unused / non-normalized)
    0x3F00_0000, // k = 1:  2^-1  / 1
    0x3DAA_AAAB, // k = 2:  2^-2  / 3
    0x3C92_4925, // k = 3:  2^-3  / 7
    0x3B88_8889, // k = 4:  2^-4  / 15
    0x3A84_2108, // k = 5:  2^-5  / 31
    0x3982_0821, // k = 6:  2^-6  / 63
    0x3881_0204, // k = 7:  2^-7  / 127
    0x3780_8081, // k = 8:  2^-8  / 255
    0x3680_4020, // k = 9:  2^-9  / 511
    0x3580_2008, // k = 10: 2^-10 / 1023
    0x3480_1002, // k = 11: 2^-11 / 2047
    0x3380_0801, // k = 12: 2^-12 / 4095
    0x3280_0400, // k = 13: 2^-13 / 8191
    0x3180_0200, // k = 14: 2^-14 / 16383
    0x3080_0100, // k = 15: 2^-15 / 32767
    0x2F80_0080, // k = 16: 2^-16 / 65535
];

/// Hoisted single-component format decode parameters for `BUFFER_LOAD_FORMAT_X`
/// (and 1-component `d16` format loads), computed once in `d3`'s defining block.
#[derive(Clone, Copy)]
pub struct FmtComp1 {
    pub desc: FmtDesc,
    pub s0: Value,
    pub s1: Value,
    pub one_val: Value,
    pub off_bytes: Value,
    pub off_bits: Value,
    pub big: Value,
    pub sh: Value,
    pub mu: Value,
    pub norm_hi: Value,
    pub norm_lo: Value,
    pub w16: Value,
    pub w32: Value,
    pub half_shift: Value,
    pub cge: Value,
    pub dflt: Value,
}

#[derive(Clone, Copy)]
struct FmtEncodePrep {
    x: Value,
    sat: Value,
    n: Value,
    z: Value,
    m1: Value,
    p1: Value,
    cl: Value,
    e2: Value,
    e3: Value,
    h: Value,
    h4: Value,
    h5: Value,
    le0: Value,
}

impl Lw {
    /// Hoists a descriptor-heap buffer handle across active wave lanes when `nonuniform` is true,
    /// `allow_hoist` is true, and `can_wave_hoist_mem_handle()` holds: branches on
    /// `WaveActiveAllEqual(i)` into a uniform fast path (`WaveReadLaneFirst(i)`, `nonuniform=false`)
    /// and a non-uniform fallback (`nonuniform=true`), invoking `f` inside each branch so
    /// `%dx.types.Handle` never crosses a `phi` node.
    fn with_heap_uav_maybe_hoist(
        &mut self,
        i: Value,
        coherent: bool,
        nonuniform: bool,
        allow_hoist: bool,
        out_tys: &[super::module::Ty],
        f: &mut dyn FnMut(&mut Lw, RawUav) -> Vec<Value>,
    ) -> Vec<Value> {
        if !nonuniform || !allow_hoist || !self.can_wave_hoist_mem_handle() {
            let m = self.s.heap_raw_buffer_uav_with_uniform(i, coherent, nonuniform);
            let vals = f(self, m);
            debug_assert_eq!(vals.len(), out_tys.len());
            return vals;
        }
        let eq = self.s.wave_all_equal(i);
        let from = self.cur();
        let fast = self.block(None);
        let slow = self.block(None);
        let join = self.block(None);
        self.cond_br(eq, fast, slow);
        self.seal(fast);
        self.seal(slow);

        self.s.m.set_block(fast);
        #[cfg(debug_assertions)]
        self.ssa.begin_log();
        let ui = self.s.wave_read_lane_first(i);
        let m_fast = self.s.heap_raw_buffer_uav_with_uniform(ui, coherent, false);
        let fast_vals = f(self, m_fast);
        #[cfg(debug_assertions)]
        debug_assert!(self.ssa.end_log().is_empty(), "with_mem closure wrote SSA var");
        debug_assert_eq!(fast_vals.len(), out_tys.len());
        let fast_end = self.cur();
        self.s.m.br(join);

        self.s.m.set_block(slow);
        #[cfg(debug_assertions)]
        self.ssa.begin_log();
        let m_slow = self.s.heap_raw_buffer_uav_with_uniform(i, coherent, true);
        let slow_vals = f(self, m_slow);
        #[cfg(debug_assertions)]
        debug_assert!(self.ssa.end_log().is_empty(), "with_mem closure wrote SSA var");
        debug_assert_eq!(slow_vals.len(), out_tys.len());
        let slow_end = self.cur();
        self.s.m.br(join);

        self.ssa.seal_region_join(join, from, from, Vec::new());
        self.s.m.set_block(join);
        let mut out = Vec::with_capacity(out_tys.len());
        for (j, &ty) in out_tys.iter().enumerate() {
            let phi = self.s.m.phi(ty);
            self.s.m.add_incoming(phi, fast_vals[j], fast_end);
            self.s.m.add_incoming(phi, slow_vals[j], slow_end);
            out.push(phi);
        }
        out
    }

    /// Runs `f` on the active memory window (`mem`, `mem1`.. at u2.., or descriptor heap
    /// when `self.heap_mem` is set via `UCL_HEAP_WINDOWS`), returning `out_tys.len()` values
    /// merged across the window arms via a single `switch` (or single guarded heap lookup)
    /// and direct phis (`f` must not write SSA variables). Out-of-range windows (`w >= n`)
    /// jump to `join` (reads 0, stores and atomics dropped), matching `#1693` semantics.
    pub(crate) fn with_mem_many_tys(
        &mut self,
        guard: Option<Value>,
        out_tys: &[super::module::Ty],
        f: &mut dyn FnMut(&mut Lw, RawUav) -> Vec<Value>,
    ) -> Vec<Value> {
        self.with_mem_many_tys_opt(guard, true, out_tys, f)
    }

    /// Evaluates the fast-path branch condition and uniform `base_w` for [`BoundedFast`].
    fn eval_bounded_fast(
        &mut self,
        fast: super::lower::BoundedFast,
        w: Value,
        guard: Option<Value>,
    ) -> (Value, Value) {
        match fast {
            super::lower::BoundedFast::Uniform(no_carry, base_w) => (no_carry, base_w),
            super::lower::BoundedFast::WaveAllSame(base_w) => {
                let same = self.cmp(Pred::Eq, w, base_w);
                let lane_ok = match guard {
                    Some(g) => {
                        let ng = self.lnot(g);
                        self.lor(ng, same)
                    }
                    None => same,
                };
                if self.s.m.const_u64(lane_ok) == Some(1) {
                    (self.b(true), base_w)
                } else {
                    (self.s.wave_all_true(lane_ok), base_w)
                }
            }
        }
    }

    fn with_mem_many_tys_opt(
        &mut self,
        mut guard: Option<Value>,
        allow_wave_hoist: bool,
        out_tys: &[super::module::Ty],
        f: &mut dyn FnMut(&mut Lw, RawUav) -> Vec<Value>,
    ) -> Vec<Value> {
        if let Some(c) = guard {
            match self.s.m.const_u64(c) {
                Some(1) => guard = None,
                Some(0) => return out_tys.iter().map(|&t| self.s.m.const_int(t, 0)).collect(),
                _ => {}
            }
        }
        // Descriptor-heap windows (`#1693`, `UCL_HEAP_WINDOWS=1`): single guarded heap lookup
        // combined with `guard`, stacking cleanly with vector loads/stores & FormatLoad opt.
        if let Some(coherent) = self.heap_mem_coherent() {
            let windows = self.mems.len() as u32;
            let w = self.rd(super::lower::VAR_WIN);
            let nonuniform = !(self.uniform_mem_handles && (self.cur_win_uniform || self.s.m.const_u64(w).is_some()));
            if nonuniform && self.uniform_mem_handles {
                if let Some(bf) = self.cur_win_bounded_fast {
                    let prev_fast = self.cur_win_bounded_fast.take();
                    if super::single_window::use_slow(self, bf) {
                        // Same guarded fallback as the failed vote, including no secondary wave hoist.
                        let slow = self.with_mem_many_tys_opt(guard, false, out_tys, f);
                        self.cur_win_bounded_fast = prev_fast;
                        return slow;
                    }
                    let (no_carry, base_w) = self.eval_bounded_fast(bf, w, guard);
                    let from = self.cur();
                    let fast = self.block(None);
                    let slow = self.block(None);
                    let join = self.block(None);
                    self.cond_br(no_carry, fast, slow);
                    self.seal(fast);
                    self.seal(slow);

                    self.s.m.set_block(fast);
                    let prev_unif = self.cur_win_uniform;
                    self.cur_win_uniform = true;
                    let inside_f = self.cmpc(Pred::ULt, base_w, windows);
                    let cond_f = match guard {
                        Some(g) => self.and(g, inside_f),
                        None => inside_f,
                    };
                    let fast_vals = if self.s.m.const_u64(cond_f) == Some(0) {
                        out_tys.iter().map(|&t| self.s.m.const_int(t, 0)).collect()
                    } else if self.s.m.const_u64(cond_f) == Some(1) {
                        let i = self.addc(base_w, crate::gpu::recomp::MEM_HEAP_BASE);
                        let m = self.s.heap_raw_buffer_uav_with_uniform(i, coherent, false);
                        f(self, m)
                    } else {
                        let f_from = self.cur();
                        let f_then = self.block(None);
                        let f_join = self.block(None);
                        self.cond_br(cond_f, f_then, f_join);
                        self.seal(f_then);
                        self.s.m.set_block(f_then);
                        #[cfg(debug_assertions)]
                        self.ssa.begin_log();
                        let i = self.addc(base_w, crate::gpu::recomp::MEM_HEAP_BASE);
                        let m = self.s.heap_raw_buffer_uav_with_uniform(i, coherent, false);
                        let vals = f(self, m);
                        #[cfg(debug_assertions)]
                        debug_assert!(self.ssa.end_log().is_empty(), "with_mem closure wrote SSA var");
                        let f_end = self.cur();
                        self.s.m.br(f_join);
                        self.ssa.seal_region_join(f_join, f_from, f_from, Vec::new());
                        self.s.m.set_block(f_join);
                        let mut out = Vec::with_capacity(out_tys.len());
                        for (j, &ty) in out_tys.iter().enumerate() {
                            let z = self.s.m.const_int(ty, 0);
                            let phi = self.s.m.phi(ty);
                            self.s.m.add_incoming(phi, z, f_from);
                            self.s.m.add_incoming(phi, vals[j], f_end);
                            out.push(phi);
                        }
                        out
                    };
                    self.cur_win_uniform = prev_unif;
                    let fast_end = self.cur();
                    self.s.m.br(join);

                    self.s.m.set_block(slow);
                    let slow_vals = self.with_mem_many_tys_opt(guard, false, out_tys, f);
                    let slow_end = self.cur();
                    self.s.m.br(join);

                    self.ssa.seal_region_join(join, from, from, Vec::new());
                    self.s.m.set_block(join);
                    self.cur_win_bounded_fast = prev_fast;
                    let mut out = Vec::with_capacity(out_tys.len());
                    for (j, &ty) in out_tys.iter().enumerate() {
                        let phi = self.s.m.phi(ty);
                        self.s.m.add_incoming(phi, fast_vals[j], fast_end);
                        self.s.m.add_incoming(phi, slow_vals[j], slow_end);
                        out.push(phi);
                    }
                    return out;
                }
            }
            let inside = self.cmpc(Pred::ULt, w, windows);
            let cond = match guard {
                Some(g) => self.and(g, inside),
                None => inside,
            };
            if self.s.m.const_u64(cond) == Some(0) {
                return out_tys.iter().map(|&t| self.s.m.const_int(t, 0)).collect();
            }
            if self.s.m.const_u64(cond) == Some(1) {
                let i = self.addc(w, crate::gpu::recomp::MEM_HEAP_BASE);
                return self.with_heap_uav_maybe_hoist(i, coherent, nonuniform, allow_wave_hoist, out_tys, f);
            }
            let from = self.cur();
            let then = self.block(None);
            let join = self.block(None);
            self.cond_br(cond, then, join);
            self.seal(then);
            self.s.m.set_block(then);
            #[cfg(debug_assertions)]
            self.ssa.begin_log();
            let i = self.addc(w, crate::gpu::recomp::MEM_HEAP_BASE);
            let vals = self.with_heap_uav_maybe_hoist(i, coherent, nonuniform, allow_wave_hoist, out_tys, f);
            #[cfg(debug_assertions)]
            debug_assert!(self.ssa.end_log().is_empty(), "with_mem closure wrote SSA var");
            debug_assert_eq!(vals.len(), out_tys.len());
            let end = self.cur();
            self.s.m.br(join);
            self.ssa.seal_region_join(join, from, from, Vec::new());
            self.s.m.set_block(join);
            let mut out = Vec::with_capacity(out_tys.len());
            for (j, &ty) in out_tys.iter().enumerate() {
                let z = self.s.m.const_int(ty, 0);
                let phi = self.s.m.phi(ty);
                self.s.m.add_incoming(phi, z, from);
                self.s.m.add_incoming(phi, vals[j], end);
                out.push(phi);
            }
            return out;
        }
        // Single window, or window known at translation time: at most one branch for `guard`.
        let fixed_mem = if self.mems.len() <= 1 {
            Some(self.mems[0])
        } else {
            let w = self.rd(super::lower::VAR_WIN);
            if let Some(k) = self.s.m.const_u64(w) {
                if (k as usize) < self.mems.len() {
                    Some(self.mems[k as usize])
                } else {
                    return out_tys.iter().map(|&t| self.s.m.const_int(t, 0)).collect();
                }
            } else {
                None
            }
        };
        if let Some(m) = fixed_mem {
            let Some(cond) = guard else {
                let vals = f(self, m);
                debug_assert_eq!(vals.len(), out_tys.len());
                return vals;
            };
            let from = self.cur();
            let then = self.block(None);
            let join = self.block(None);
            self.cond_br(cond, then, join);
            self.seal(then);
            self.s.m.set_block(then);
            #[cfg(debug_assertions)]
            self.ssa.begin_log();
            let vals = f(self, m);
            #[cfg(debug_assertions)]
            debug_assert!(self.ssa.end_log().is_empty(), "with_mem closure wrote SSA var");
            debug_assert_eq!(vals.len(), out_tys.len());
            let end = self.cur();
            self.s.m.br(join);
            self.ssa.seal_region_join(join, from, from, Vec::new());
            self.s.m.set_block(join);
            let mut out = Vec::with_capacity(out_tys.len());
            for (j, &ty) in out_tys.iter().enumerate() {
                let z = self.s.m.const_int(ty, 0);
                let phi = self.s.m.phi(ty);
                self.s.m.add_incoming(phi, z, from);
                self.s.m.add_incoming(phi, vals[j], end);
                out.push(phi);
            }
            return out;
        }
        self.with_mem_switch(guard, out_tys, f)
    }

    /// Multi-window dispatch via a single LLVM `switch` (default -> `join` for out-of-range
    /// or inactive lanes). Each arm uses a fixed root UAV or a constant heap descriptor.
    fn with_mem_switch(
        &mut self,
        guard: Option<Value>,
        out_tys: &[super::module::Ty],
        f: &mut dyn FnMut(&mut Lw, RawUav) -> Vec<Value>,
    ) -> Vec<Value> {
        let w = self.rd(super::lower::VAR_WIN);
        let n = self.mems.len();
        let from = self.cur();
        let arms: Vec<super::module::Block> = (0..n).map(|_| self.block(None)).collect();
        let join = self.block(None);
        let w_eff = if let Some(cond) = guard {
            let skip = self.c(n as u32);
            self.sel(cond, w, skip)
        } else {
            w
        };
        let cases: Vec<(Value, super::module::Block)> = (0..n).map(|k| (self.c(k as u32), arms[k])).collect();
        self.s.m.switch(w_eff, join, &cases);
        for &arm in &arms {
            self.edge(from, arm);
            self.seal(arm);
        }
        let mut arm_vals: Vec<Vec<Value>> = Vec::with_capacity(n);
        let mut arm_ends: Vec<super::module::Block> = Vec::with_capacity(n);
        for (k, &arm) in arms.iter().enumerate() {
            self.s.m.set_block(arm);
            let m = if let Some(coherent) = self.heap_mem_coherent() {
                let i = self.c(crate::gpu::recomp::MEM_HEAP_BASE + k as u32);
                self.s.heap_raw_buffer_uav_with_uniform(i, coherent, false)
            } else {
                self.mems[k]
            };
            #[cfg(debug_assertions)]
            self.ssa.begin_log();
            let vals = f(self, m);
            #[cfg(debug_assertions)]
            debug_assert!(self.ssa.end_log().is_empty(), "with_mem closure wrote SSA var");
            debug_assert_eq!(vals.len(), out_tys.len());
            arm_ends.push(self.cur());
            arm_vals.push(vals);
            self.s.m.br(join);
        }
        self.ssa.seal_region_join(join, from, from, Vec::new());
        self.s.m.set_block(join);
        let mut out = Vec::with_capacity(out_tys.len());
        for (j, &ty) in out_tys.iter().enumerate() {
            let phi = self.s.m.phi(ty);
            let z = self.s.m.const_int(ty, 0);
            self.s.m.add_incoming(phi, z, from);
            for k in 0..n {
                self.s.m.add_incoming(phi, arm_vals[k][j], arm_ends[k]);
            }
            out.push(phi);
        }
        out
    }

    /// Pure read-only raw buffer loads across the active memory window (`loads` is a slice of
    /// `(aligned_byte_offset, component_mask)` pairs). For non-graphics stages with root UAV
    /// windows (`self.heap_mem.is_none() && self.gfx.is_none()`), emits branchless straight-line
    /// loads reading offset `0` on unselected windows / inactive lanes and merging with `select`,
    /// eliminating per-load `switch` / guard CFGs and `phi` nodes while preserving `#1693`
    /// semantics (out-of-range windows and inactive lanes yield `0`). Graphics stages (`VS`/`PS`)
    /// keep the `switch` form so non-coherent root UAV loads are not serialized in one basic block.
    pub(crate) fn with_mem_raw_loads(
        &mut self,
        mut guard: Option<Value>,
        loads: &[(Value, u8)],
    ) -> Vec<Value> {
        let total: usize = loads.iter().map(|&(_, mask)| mask.count_ones() as usize).sum();
        let z = self.c(0);
        if let Some(c) = guard {
            match self.s.m.const_u64(c) {
                Some(1) => guard = None,
                Some(0) => return vec![z; total],
                _ => {}
            }
        }
        if self.heap_mem.is_some() || self.gfx.is_some() {
            // the loads follow each other from the first
            let guard = match loads.first() {
                Some(&(a, _)) => self.guard_part(guard, a, 4 * total as u32),
                None => guard,
            };
            return self.with_mem_i32s(guard, total, &mut |lw, m, flat_ok| {
                let z = lw.c(0);
                let mut out = Vec::with_capacity(total);
                for &(a, mask) in loads {
                    let at = match flat_ok {
                        Some(ok) => lw.sel(ok, a, z),
                        None => a,
                    };
                    out.extend(lw.s.raw_load(m, at, mask));
                }
                out
            });
        }
        let fixed_mem = if self.mems.len() <= 1 {
            Some(self.mems[0])
        } else {
            let w = self.rd(super::lower::VAR_WIN);
            if let Some(k) = self.s.m.const_u64(w) {
                if (k as usize) < self.mems.len() {
                    Some(self.mems[k as usize])
                } else {
                    return vec![z; total];
                }
            } else {
                None
            }
        };
        if let Some(m) = fixed_mem {
            let mut out = Vec::with_capacity(total);
            if let Some(cond) = guard {
                for &(a, mask) in loads {
                    let at = self.sel(cond, a, z);
                    for v in self.s.raw_load(m, at, mask) {
                        out.push(self.sel(cond, v, z));
                    }
                }
            } else {
                for &(a, mask) in loads {
                    out.extend(self.s.raw_load(m, a, mask));
                }
            }
            return out;
        }
        let w = self.rd(super::lower::VAR_WIN);
        let mems = self.mems.clone();
        let n = mems.len();
        let w_eff = if let Some(cond) = guard {
            let skip = self.c(n as u32);
            self.sel(cond, w, skip)
        } else {
            w
        };
        let sels: Vec<Value> = (0..n).map(|k| self.cmpc(Pred::Eq, w_eff, k as u32)).collect();
        let mut out = Vec::with_capacity(total);
        for &(a, mask) in loads {
            let count = mask.count_ones() as usize;
            let mut acc = vec![z; count];
            for (k, &m) in mems.iter().enumerate() {
                let sel_k = sels[k];
                let at = self.sel(sel_k, a, z);
                let vals = self.s.raw_load(m, at, mask);
                for (dst, v) in acc.iter_mut().zip(vals) {
                    *dst = self.sel(sel_k, v, *dst);
                }
            }
            out.extend(acc);
        }
        out
    }

    pub(crate) fn with_mem_i32s(
        &mut self,
        guard: Option<Value>,
        n: usize,
        f: &mut dyn FnMut(&mut Lw, RawUav, Option<Value>) -> Vec<Value>,
    ) -> Vec<Value> {
        self.with_mem_i32s_opt(guard, true, n, f)
    }

    fn with_mem_i32s_opt(
        &mut self,
        guard: Option<Value>,
        allow_wave_hoist: bool,
        n: usize,
        f: &mut dyn FnMut(&mut Lw, RawUav, Option<Value>) -> Vec<Value>,
    ) -> Vec<Value> {
        if let (Some(coherent), true) = (self.heap_mem_coherent(), self.heap_flat) {
            let z = self.c(0);
            if guard.is_some_and(|g| self.s.m.const_u64(g) == Some(0)) {
                return vec![z; n];
            }
            let w = self.rd(super::lower::VAR_WIN);
            let guard = guard.filter(|&g| self.s.m.const_u64(g) != Some(1));
            let win_uniform = self.cur_win_uniform && self.can_trust_uniform_ssa();
            if !win_uniform && self.uniform_mem_handles {
                if let Some(bf) = self.cur_win_bounded_fast {
                    let prev_fast = self.cur_win_bounded_fast.take();
                    if super::single_window::use_slow(self, bf) {
                        // Same guarded fallback as the failed vote, including no secondary wave hoist.
                        let slow = self.with_mem_i32s_opt(guard, false, n, f);
                        self.cur_win_bounded_fast = prev_fast;
                        return slow;
                    }
                    let (no_carry, base_w) = self.eval_bounded_fast(bf, w, guard);
                    let from = self.cur();
                    let fast = self.block(None);
                    let slow = self.block(None);
                    let join = self.block(None);
                    self.cond_br(no_carry, fast, slow);
                    self.seal(fast);
                    self.seal(slow);

                    self.s.m.set_block(fast);
                    let inside_f = self.cmpc(Pred::ULt, base_w, self.mems.len() as u32);
                    let ok_f = if let Some(g) = guard { self.and(g, inside_f) } else { inside_f };
                    let safe_f = self.sel(inside_f, base_w, z);
                    let i_f = self.addc(safe_f, crate::gpu::recomp::MEM_HEAP_BASE);
                    let flat_ok_f = (self.s.m.const_u64(ok_f) != Some(1)).then_some(ok_f);
                    let m_f = self.s.heap_raw_buffer_uav_with_uniform(i_f, coherent, false);
                    let raw_f = f(self, m_f, flat_ok_f);
                    debug_assert_eq!(raw_f.len(), n);
                    let fast_vals: Vec<Value> = raw_f.into_iter().map(|v| self.sel(ok_f, v, z)).collect();
                    let fast_end = self.cur();
                    self.s.m.br(join);

                    self.s.m.set_block(slow);
                    let slow_vals = self.with_mem_i32s_opt(guard, false, n, f);
                    let slow_end = self.cur();
                    self.s.m.br(join);

                    self.ssa.seal_region_join(join, from, from, Vec::new());
                    self.s.m.set_block(join);
                    self.cur_win_bounded_fast = prev_fast;
                    let i32 = self.s.m.i32();
                    let mut out = Vec::with_capacity(n);
                    for j in 0..n {
                        let phi = self.s.m.phi(i32);
                        self.s.m.add_incoming(phi, fast_vals[j], fast_end);
                        self.s.m.add_incoming(phi, slow_vals[j], slow_end);
                        out.push(phi);
                    }
                    return out;
                }
            }
            let high = self.flat_read_high.filter(|&(window, _)| window == w && guard.is_none());
            let carry_case = high.filter(|&(_, hi)| matches!(hi, Value::Inst(_))).map(|(_, hi)| (hi, self.high_one_slot()));
            let inside = self.cmpc(Pred::ULt, w, self.mems.len() as u32);
            let ok = if let Some(g) = guard { self.and(g, inside) } else { inside };
            // When `w` is provably wave-uniform, keep `safe` uniform (`sel(inside, w, 0)`) instead
            // of tainting the heap index with per-lane `guard`; `flat_ok = Some(ok)` still clamps
            // byte offsets to 0 and zeroes outputs on `!ok` lanes.
            let safe = if win_uniform { self.sel(inside, w, z) } else { self.sel(ok, w, z) };
            let i = self.addc(safe, crate::gpu::recomp::MEM_HEAP_BASE);
            if let (Some((hi, (valid1, slot1))), Value::Inst(test), Value::Inst(slot)) = (carry_case, inside, i) {
                self.s.m.flat_reads.push(super::module::FlatRead { hi, test, slot, valid1, slot1 });
            }
            let nonuniform = !(self.uniform_mem_handles
                && (win_uniform || self.s.m.const_u64(safe).is_some()));
            // Pass `Some(ok)` so speculative flat loads clamp their byte offset to 0 on `!ok`
            // lanes instead of issuing unclamped/OOB reads into `mem[0]`.
            let flat_ok = (self.s.m.const_u64(ok) != Some(1)).then_some(ok);
            let i32 = self.s.m.i32();
            let tys = vec![i32; n];
            let vals = self.with_heap_uav_maybe_hoist(i, coherent, nonuniform, allow_wave_hoist, &tys, &mut |lw, m| {
                f(lw, m, flat_ok)
            });
            debug_assert_eq!(vals.len(), n);
            return vals.into_iter().map(|v| self.sel(ok, v, z)).collect();
        }
        let i32 = self.s.m.i32();
        let tys = vec![i32; n];
        self.with_mem_many_tys(guard, &tys, &mut |lw, m| f(lw, m, None))
    }

    pub(crate) fn with_mem_void(
        &mut self,
        guard: Option<Value>,
        f: &mut dyn FnMut(&mut Lw, RawUav),
    ) {
        self.with_mem_void_opt(guard, true, f);
    }

    fn with_mem_void_opt(
        &mut self,
        guard: Option<Value>,
        allow_wave_hoist: bool,
        f: &mut dyn FnMut(&mut Lw, RawUav),
    ) {
        if let (Some(coherent), true) = (self.heap_mem_coherent(), self.heap_flat) {
            if guard.is_some_and(|g| self.s.m.const_u64(g) == Some(0)) {
                return;
            }
            let w = self.rd(super::lower::VAR_WIN);
            let guard = guard.filter(|&g| self.s.m.const_u64(g) != Some(1));
            if !self.cur_win_uniform && self.uniform_mem_handles && self.s.m.const_u64(w).is_none() {
                if let Some(bf) = self.cur_win_bounded_fast {
                    let prev_fast = self.cur_win_bounded_fast.take();
                    if super::single_window::use_slow(self, bf) {
                        // Same guarded fallback as the failed vote, including no secondary wave hoist.
                        self.with_mem_void_opt(guard, false, f);
                        self.cur_win_bounded_fast = prev_fast;
                        return;
                    }
                    let (no_carry, base_w) = self.eval_bounded_fast(bf, w, guard);
                    let from = self.cur();
                    let fast = self.block(None);
                    let slow = self.block(None);
                    let join = self.block(None);
                    self.cond_br(no_carry, fast, slow);
                    self.seal(fast);
                    self.seal(slow);

                    self.s.m.set_block(fast);
                    let inside_f = self.cmpc(Pred::ULt, base_w, self.mems.len() as u32);
                    let ok_f = if let Some(g) = guard { self.and(g, inside_f) } else { inside_f };
                    let _ = self.guarded(ok_f, &mut |lw| {
                        let i = lw.addc(base_w, crate::gpu::recomp::MEM_HEAP_BASE);
                        let m = lw.s.heap_raw_buffer_uav_with_uniform(i, coherent, false);
                        f(lw, m);
                        Ok(())
                    });
                    self.s.m.br(join);

                    self.s.m.set_block(slow);
                    self.with_mem_void_opt(guard, false, f);
                    self.s.m.br(join);

                    self.ssa.seal_region_join(join, from, from, Vec::new());
                    self.s.m.set_block(join);
                    self.cur_win_bounded_fast = prev_fast;
                    return;
                }
            }
            let inside = self.cmpc(Pred::ULt, w, self.mems.len() as u32);
            let ok = if let Some(g) = guard { self.and(g, inside) } else { inside };
            let _ = self.guarded(ok, &mut |lw| {
                let i = lw.addc(w, crate::gpu::recomp::MEM_HEAP_BASE);
                let nonuniform = !(lw.uniform_mem_handles
                    && (lw.cur_win_uniform || lw.s.m.const_u64(w).is_some()));
                let _ = lw.with_heap_uav_maybe_hoist(
                    i,
                    coherent,
                    nonuniform,
                    allow_wave_hoist,
                    &[],
                    &mut |lw, m| {
                        f(lw, m);
                        Vec::new()
                    },
                );
                Ok(())
            });
            return;
        }
        let _ = self.with_mem_many_tys_opt(guard, allow_wave_hoist, &[], &mut |lw, m| {
            f(lw, m);
            Vec::new()
        });
    }
    /// Intel can combine atomics at the same byte offset across divergent heap
    /// descriptors. Use a constant descriptor per arm for arbitrary lane addresses.
    /// Leave the specialized uniform-base and bounded-window paths intact.
    fn with_atomic_mem(
        &mut self,
        ty: super::module::Ty,
        a: Value,
        f: &mut dyn FnMut(&mut Lw, RawUav) -> Vec<Value>,
    ) -> Value {
        let bytes = if ty == self.s.m.int(64) { 8 } else { 4 };
        let ready = self.guard_part(None, a, bytes);
        if self.heap_mem.is_some()
            && self.mems.len() > 1
            && !self.cur_win_uniform
            && self.cur_win_bounded_fast.is_none()
            && super::kernel::intel_workarounds_enabled()
        {
            let w = self.rd(super::lower::VAR_WIN);
            if self.s.m.const_u64(w).is_none() {
                return self.with_mem_switch(ready, &[ty], f)[0];
            }
        }
        self.with_mem_many_tys(ready, &[ty], f)[0]
    }

    fn mraw_atomic(&mut self, op: AtomicOp, a: Value, v: Value) -> Value {
        let prev = self.cur_mem_coherent;
        self.cur_mem_coherent = true;
        let ty = self.s.m.type_of(v);
        let out = self.with_atomic_mem(ty, a, &mut |lw, m| vec![lw.s.raw_atomic(m, op, a, v)]);
        self.cur_mem_coherent = prev;
        out
    }
    /// Raw buffer atomic preserving `self.cur_mem_coherent` so plain non-GLC `st_part` RMWs
    /// keep the plain (L1-cached) handle under `UCL_PER_ACCESS_COHERENT` (UAV atomics still
    /// execute atomically at L2 regardless of `globallycoherent`).
    fn mraw_atomic_non_glc(&mut self, op: AtomicOp, a: Value, v: Value) -> Value {
        let ty = self.s.m.type_of(v);
        let ready = self.guard_part(None, a, 4);
        self.with_mem_many_tys(ready, &[ty], &mut |lw, m| vec![lw.s.raw_atomic(m, op, a, v)])[0]
    }
    fn mraw_cmpxchg(&mut self, a: Value, c: Value, n: Value) -> Value {
        let prev = self.cur_mem_coherent;
        self.cur_mem_coherent = true;
        let ty = self.s.m.type_of(c);
        let out = self.with_atomic_mem(ty, a, &mut |lw, m| vec![lw.s.raw_cmpxchg(m, a, c, n)]);
        self.cur_mem_coherent = prev;
        out
    }
    /// `mem.Load(a & ~3)`
    pub fn mem_ld(&mut self, a: Value) -> Value {
        let a = self.andc(a, !3);
        self.with_mem_raw_loads(None, &[(a, 1)])[0]
    }
    /// `mem.Load2/3/4(a & ~3)` (1..=4 consecutive dwords across root or heap memory windows).
    pub(crate) fn mem_ld_n(&mut self, guard: Option<Value>, a: Value, count: u32) -> Vec<Value> {
        debug_assert!((1..=4).contains(&count));
        let a = self.andc(a, !3);
        let mask = ((1u32 << count) - 1) as u8;
        self.with_mem_raw_loads(guard, &[(a, mask)])
    }
    fn mem_ld_chunks(&mut self, base_aligned: Value, count: u32) -> Vec<Value> {
        let loads = self.dword_chunks(base_aligned, count);
        self.with_mem_raw_loads(None, &loads)
    }
    fn dword_chunks(&mut self, base_aligned: Value, count: u32) -> Vec<(Value, u8)> {
        let mut loads = Vec::new();
        let mut done = 0u32;
        while done < count {
            let chunk = (count - done).min(4);
            let at = self.addc(base_aligned, 4 * done);
            let mask = ((1u32 << chunk) - 1) as u8;
            loads.push((at, mask));
            done += chunk;
        }
        loads
    }
    /// `mem.Store(a & ~3, v)`
    pub fn mem_st(&mut self, a: Value, v: Value) {
        let a = self.andc(a, !3);
        let ready = self.guard_part(None, a, 4);
        self.with_mem_void(ready, &mut |lw, m| lw.s.raw_store(m, a, &[v]));
    }
    /// `mem.Store<uint16_t>(a, v)` at a 2-byte-aligned byte address `a`.
    fn mem_st_i16(&mut self, a: Value, v: Value) {
        let ready = self.guard_part(None, a, 4);
        self.with_mem_void(ready, &mut |lw, m| lw.s.raw_store_i16(m, a, v));
    }
    /// `mem.Store1..4(a & ~3, vals)` in one window switch.
    fn mem_st_n(&mut self, guard: Option<Value>, a: Value, vals: &[Value]) {
        debug_assert!((1..=4).contains(&vals.len()));
        let a = self.andc(a, !3);
        let guard = self.guard_part(guard, a, 4 * vals.len() as u32);
        self.with_mem_void(guard, &mut |lw, m| lw.s.raw_store(m, a, vals));
    }

    /// `ld_raw`: four dwords from an unaligned byte address (one Load4 + one Load1
    /// across memory windows, optionally combined with a lane guard).
    fn ld_raw_guarded(&mut self, guard: Option<Value>, a: Value) -> [Value; 4] {
        let b = self.andc(a, !3);
        let b16 = self.addc(b, 16);
        let s = self.andc(a, 3);
        let s = self.shlc(s, 3);
        let w = self.with_mem_raw_loads(guard, &[(b, 0xF), (b16, 1)]);
        let k32 = self.c(32);
        let inv = self.sub(k32, s);
        let inv = self.andc(inv, 31);
        let sz = self.cmpc(Pred::Eq, s, 0);
        let mut r = [w[0]; 4];
        for i in 0..4 {
            let lo = self.bin(BinOp::LShr, w[i], s);
            let hi = self.bin(BinOp::Shl, w[i + 1], inv);
            let x = self.or(lo, hi);
            r[i] = self.sel(sz, w[i], x);
        }
        r
    }

    /// One unaligned dword from byte address `a` (one Load2 across memory windows).
    fn ld_raw_u32_guarded(&mut self, guard: Option<Value>, a: Value) -> Value {
        let b = self.andc(a, !3);
        let s = self.andc(a, 3);
        let s = self.shlc(s, 3);
        let w = self.with_mem_raw_loads(guard, &[(b, 0x3)]);
        let k32 = self.c(32);
        let inv = self.sub(k32, s);
        let inv = self.andc(inv, 31);
        let sz = self.cmpc(Pred::Eq, s, 0);
        let lo = self.bin(BinOp::LShr, w[0], s);
        let hi = self.bin(BinOp::Shl, w[1], inv);
        let x = self.or(lo, hi);
        self.sel(sz, w[0], x)
    }
    /// Checked partial-dword store on an already-resolved handle `h`:
    /// loads `old` through `h`; one outer branch around both atomics skips everything when
    /// `((old ^ vm) & m) == 0`. Inside, `And(~m | vm)` runs only if `(old & m & ~vm) != 0`,
    /// followed by `Or(vm)` unconditionally so a concurrent clear on the same byte can never
    /// lose both writers. Uses raw CFG blocks with no SSA variable writes so it is
    /// safe inside `with_mem_void`.
    fn st_part_checked_with_handle(&mut self, h: RawUav, b: Value, m: Value, nm: Value, v: Value) {
        let old = self.s.raw_load(h, b, 1)[0];
        let vm = self.and(v, m);
        let diff = self.xor(old, vm);
        let diff_m = self.and(diff, m);
        let changed = self.cmpc(Pred::Ne, diff_m, 0);
        let from_outer = self.cur();
        let do_store = self.block(None);
        let after_store = self.block(None);
        self.cond_br(changed, do_store, after_store);
        self.seal(do_store);
        self.s.m.set_block(do_store);

        let old_m = self.and(old, m);
        let n_vm = self.not(vm);
        let clear_bits = self.and(old_m, n_vm);
        let need_and = self.cmpc(Pred::Ne, clear_bits, 0);
        let do_and = self.block(None);
        let after_and = self.block(None);
        self.cond_br(need_and, do_and, after_and);
        self.seal(do_and);
        self.s.m.set_block(do_and);
        let and_mask = self.or(nm, vm);
        self.s.raw_atomic(h, AtomicOp::And, b, and_mask);
        self.br(after_and);
        self.ssa.seal_region_join(after_and, do_store, do_and, Vec::new());
        self.s.m.set_block(after_and);

        self.s.raw_atomic(h, AtomicOp::Or, b, vm);
        self.br(after_store);
        self.ssa.seal_region_join(after_store, from_outer, after_and, Vec::new());
        self.s.m.set_block(after_store);
    }

    /// `st_part`: atomically replace the bits `m` of the dword at `b` by `v`.
    fn st_part(&mut self, b: Value, m: Value, v: Value) {
        let nm = self.not(m);
        if self.use_byte_store_check() {
            let ready = self.guard_part(None, b, 4);
            let prev_coh = self.force_mem_coherent;
            self.force_mem_coherent = true;
            self.with_mem_void(ready, &mut |lw, h| lw.st_part_checked_with_handle(h, b, m, nm, v));
            self.force_mem_coherent = prev_coh;
        } else if self.uniform_mem_handles {
            let vm = self.and(v, m);
            let ready = self.guard_part(None, b, 4);
            self.with_mem_void(ready, &mut |lw, h| {
                lw.s.raw_atomic(h, AtomicOp::And, b, nm);
                lw.s.raw_atomic(h, AtomicOp::Or, b, vm);
            });
        } else {
            self.mraw_atomic_non_glc(AtomicOp::And, b, nm);
            let vm = self.and(v, m);
            self.mraw_atomic_non_glc(AtomicOp::Or, b, vm);
        }
    }
    /// Odd-aligned 16-bit store (`(a & 1) == 1`) through atomic RMWs (`a & 3 == 1` touches one
    /// dword; `a & 3 == 3` splits across `b` and `b + 4`).
    fn st_short_rmw_odd(&mut self, a: Value, v: Value) -> LResult<()> {
        let b = self.andc(a, !3);
        let a2 = self.andc(a, 2);
        let at3 = self.cmpc(Pred::Ne, a2, 0);
        let a3 = self.andc(a, 3);
        let s = self.shlc(a3, 3);
        let m0_hi = self.c(0xFF00_0000);
        let m0_mid = self.c(0x00FF_FF00);
        let m0 = self.sel(at3, m0_hi, m0_mid);
        let v0 = self.bin(BinOp::Shl, v, s);
        self.st_part(b, m0, v0);
        self.guarded(at3, &mut |lw| {
            let b4 = lw.addc(b, 4);
            let m1 = lw.c(0x0000_00FF);
            let v1 = lw.lshrc(v, 8);
            lw.st_part(b4, m1, v1);
            Ok(())
        })
    }
    /// 16-bit store using native `rawBufferStore.i16` when 2-byte-aligned and atomic RMW when odd.
    fn st_short_native(&mut self, a: Value, v: Value) -> LResult<()> {
        if (self.s.m.known_zero_bits_i32(a, 8) & 1) == 1 {
            self.mem_st_i16(a, v);
            return Ok(());
        }
        let odd = self.andc(a, 1);
        let aligned = self.cmpc(Pred::Eq, odd, 0);
        self.guarded(aligned, &mut |lw| {
            lw.mem_st_i16(a, v);
            Ok(())
        })?;
        let unaligned = self.lnot(aligned);
        self.guarded(unaligned, &mut |lw| lw.st_short_rmw_odd(a, v))
    }
    /// `st_bytes`: store the low `n` bytes of `r` at byte address `a` (n ≤ 16; fast
    /// 4/8/12/16B `rawBufferStore.i32` when 4-byte aligned, plus race-free head / aligned-body /
    /// tail lowering using native `rawBufferStore.i16` when `native_16bit_store` is active
    /// and atomic RMW only for truly unaligned partial bytes).
    fn st_bytes(&mut self, a: Value, r: [Value; 4], n: Value) -> LResult<()> {
        self.st_bytes_inner(a, r, n, false)
    }
    /// `FormatStore` byte-store entry point: `n` is `desc.nb ∈ {0, 1, 2, 4, 8, 12, 16}`
    /// (bounded `<= 16` with no odd 5..15 sizes), enabling tighter aligned 4/8/12/16B fast paths.
    fn st_bytes_format(&mut self, a: Value, r: [Value; 4], n: Value) -> LResult<()> {
        self.st_bytes_inner(a, r, n, true)
    }
    fn st_bytes_inner(&mut self, a: Value, r: [Value; 4], n: Value, format_store: bool) -> LResult<()> {
        if self.s.m.const_u64(n) == Some(0) {
            return Ok(());
        }
        if self.native_16bit_store && self.s.m.const_u64(n) == Some(2) {
            return self.st_short_native(a, r[0]);
        }
        // Statically proven 4-byte alignment + 4/8/12/16-byte element size: emit a direct
        // coalesced `rawBufferStore.i32`, completely bypassing `st_bytes_rmw` and the 15-block
        // head/body/tail RMW CFG while permitting wave-uniform handle hoisting.
        if let Some(k) = self.s.m.const_u64(n) {
            if matches!(k, 4 | 8 | 12 | 16) && (self.s.m.known_zero_bits_i32(a, 8) & 3) == 3 {
                self.mem_st_n(None, a, &r[..(k as usize / 4)]);
                return Ok(());
            }
        }
        self.st_bytes_rmw_with_mode(a, r, n, format_store)
    }
    fn st_part_on(&mut self, hoisted: Option<RawUav>, b: Value, m: Value, v: Value) {
        match hoisted {
            Some(h) => {
                let nm = self.not(m);
                if self.use_byte_store_check() {
                    self.st_part_checked_with_handle(h, b, m, nm, v);
                } else {
                    let vm = self.and(v, m);
                    self.s.raw_atomic(h, AtomicOp::And, b, nm);
                    self.s.raw_atomic(h, AtomicOp::Or, b, vm);
                }
            }
            None => self.st_part(b, m, v),
        }
    }

    fn raw_store_i16_on(&mut self, hoisted: Option<RawUav>, a: Value, v: Value) {
        match hoisted {
            Some(h) => self.s.raw_store_i16(h, a, v),
            None => self.mem_st_i16(a, v),
        }
    }

    fn sel_dword(&mut self, r: [Value; 4], idx: Value) -> Value {
        if let Some(k) = self.s.m.const_u64(idx) {
            return r[(k as usize).min(3)];
        }
        let b0 = self.andc(idx, 1);
        let b0 = self.cmpc(Pred::Ne, b0, 0);
        let b1 = self.andc(idx, 2);
        let b1 = self.cmpc(Pred::Ne, b1, 0);
        let lo = self.sel(b0, r[1], r[0]);
        let hi = self.sel(b0, r[3], r[2]);
        self.sel(b1, hi, lo)
    }

    fn extract_bytes_at(&mut self, r: [Value; 4], off: Value) -> Value {
        let z = self.c(0);
        let idx = self.lshrc(off, 2);
        let b = self.andc(off, 3);
        let s = self.shlc(b, 3);
        let lo_word = self.sel_dword(r, idx);
        let next = [r[1], r[2], r[3], z];
        let hi_word = self.sel_dword(next, idx);
        let k32 = self.c(32);
        let inv = self.sub(k32, s);
        let inv = self.andc(inv, 31);
        let sz = self.cmpc(Pred::Eq, s, 0);
        let lo = self.bin(BinOp::LShr, lo_word, s);
        let hi = self.bin(BinOp::Shl, hi_word, inv);
        let shifted = self.or(lo, hi);
        self.sel(sz, lo_word, shifted)
    }

    fn extract_byte_at(&mut self, r: [Value; 4], off: Value) -> Value {
        let idx = self.lshrc(off, 2);
        let b = self.andc(off, 3);
        let s = self.shlc(b, 3);
        let word = self.sel_dword(r, idx);
        self.bin(BinOp::LShr, word, s)
    }

    fn st_whole_upto(
        &mut self,
        hoisted: Option<RawUav>,
        b: Value,
        r: [Value; 4],
        n: Value,
        max_dwords: usize,
        n_bounded_16: bool,
    ) {
        let emit = |lw: &mut Lw, count: usize| match hoisted {
            Some(m) => lw.s.raw_store(m, b, &r[..count]),
            None => lw.mem_st_n(None, b, &r[..count]),
        };
        let max_dwords = max_dwords.min(4);
        if let Some(k) = self.s.m.const_u64(n) {
            let dwords = ((k as u32) / 4).min(max_dwords as u32) as usize;
            if dwords > 0 {
                emit(self, dwords);
            }
            return;
        }
        if max_dwords == 0 {
            return;
        }
        if max_dwords == 1 {
            let do1 = self.cmpc(Pred::UGe, n, 4);
            let _ = self.guarded(do1, &mut |lw| {
                emit(lw, 1);
                Ok(())
            });
            return;
        }
        let max_bytes = (max_dwords * 4) as u32;
        let n_clamped = if (n_bounded_16 && max_dwords == 4)
            || self.s.m.unsigned_range_i32(n, 8).1 <= max_bytes
        {
            n
        } else {
            let k_max = self.c(max_bytes);
            self.umin(n, k_max)
        };
        let from = self.cur();
        let arms: Vec<_> = (0..max_dwords).map(|_| self.block(None)).collect();
        let join = self.block(None);
        let cases: Vec<_> = (0..max_dwords).map(|i| (self.c(((i + 1) * 4) as u32), arms[i])).collect();
        self.s.m.switch(n_clamped, join, &cases);
        for &arm in &arms {
            self.edge(from, arm);
            self.seal(arm);
        }
        for (idx, &arm) in arms.iter().enumerate() {
            self.s.m.set_block(arm);
            emit(self, idx + 1);
            self.s.m.br(join);
        }
        self.ssa.seal_region_join(join, from, from, Vec::new());
        self.s.m.set_block(join);
    }

    fn st_whole(&mut self, hoisted: Option<RawUav>, b: Value, r: [Value; 4], n: Value, n_bounded_16: bool) {
        self.st_whole_upto(hoisted, b, r, n, 4, n_bounded_16);
    }

    /// Lower non-`whole` byte stores (`n <= max_rem <= 16`) via race-free head / aligned-4B-body /
    /// tail segments, using pure SSA `Value`s so enclosing `with_mem_void` / `guarded` regions keep
    /// an empty SSA log.
    fn st_bytes_head_body_tail(
        &mut self,
        hoisted: Option<RawUav>,
        a: Value,
        r: [Value; 4],
        n: Value,
        max_rem: u32,
    ) -> LResult<()> {
        let mut cur = a;
        let mut rem = n;
        let mut off = self.c(0);
        let k1 = self.c(1);
        let k2 = self.c(2);

        let a_kz = self.s.m.known_zero_bits_i32(a, 8);
        let n_kz = self.s.m.known_zero_bits_i32(n, 8);
        let start_a2_aligned = (a_kz & 1) == 1;
        let start_a4_aligned = (a_kz & 3) == 3;
        let start_n_even = (n_kz & 1) == 1;

        if self.native_16bit_store {
            // 1. 1B head if `(cur & 1) != 0 && rem >= 1` -> aligns `cur` to 2B for any `rem > 0`.
            let do_h1 = if start_a2_aligned {
                self.b(false)
            } else {
                let odd = self.andc(cur, 1);
                let is_odd = self.cmpc(Pred::Ne, odd, 0);
                let has1 = self.cmpc(Pred::UGe, rem, 1);
                self.land(is_odd, has1)
            };
            if self.s.m.const_u64(do_h1) != Some(0) {
                self.guarded(do_h1, &mut |lw| {
                    let b = lw.andc(cur, !3);
                    let a3 = lw.andc(cur, 3);
                    let sh = lw.shlc(a3, 3);
                    let m0 = lw.c(0xFF);
                    let m = lw.bin(BinOp::Shl, m0, sh);
                    let v = lw.bin(BinOp::Shl, r[0], sh);
                    lw.st_part_on(hoisted, b, m, v);
                    Ok(())
                })?;
                let cur1 = self.addc(cur, 1);
                let rem1 = self.sub(rem, k1);
                let off1 = self.addc(off, 1);
                cur = self.sel(do_h1, cur1, cur);
                rem = self.sel(do_h1, rem1, rem);
                off = self.sel(do_h1, off1, off);
            }

            // 2. 2B head if `(cur & 2) != 0 && rem >= 2` -> aligns `cur` to 4B whenever `rem >= 4`.
            if max_rem >= 2 && !start_a4_aligned {
                let bit1 = self.andc(cur, 2);
                let at2 = self.cmpc(Pred::Ne, bit1, 0);
                let has2 = self.cmpc(Pred::UGe, rem, 2);
                let do_h2 = self.land(at2, has2);
                if self.s.m.const_u64(do_h2) != Some(0) {
                    self.guarded(do_h2, &mut |lw| {
                        // `off` is 0 or 1 here, so both bytes fit in `r[0]`.
                        let s = lw.shlc(off, 3);
                        let v16 = lw.bin(BinOp::LShr, r[0], s);
                        lw.raw_store_i16_on(hoisted, cur, v16);
                        Ok(())
                    })?;
                    let cur2 = self.addc(cur, 2);
                    let rem2 = self.sub(rem, k2);
                    let off2 = self.addc(off, 2);
                    cur = self.sel(do_h2, cur2, cur);
                    rem = self.sel(do_h2, rem2, rem);
                    off = self.sel(do_h2, off2, off);
                }
            }
        } else if !start_a4_aligned {
            // Unaligned 1..=3B head if `(cur & 3) != 0 && rem != 0` -> aligns `cur` to 4B whenever `rem > 0`.
            let mis = self.andc(cur, 3);
            let has_mis = self.cmpc(Pred::Ne, mis, 0);
            let has_rem = self.cmpc(Pred::Ne, rem, 0);
            let do_head = self.land(has_mis, has_rem);
            if self.s.m.const_u64(do_head) != Some(0) {
                let k4 = self.c(4);
                let head_space = self.sub(k4, mis);
                let take = self.umin(rem, head_space);
                self.guarded(do_head, &mut |lw| {
                    // When `do_head` is true, `1 <= mis <= 3` and `1 <= take <= 3` (single dword, no spill).
                    let b = lw.andc(cur, !3);
                    let sh = lw.shlc(mis, 3);
                    let t_bits = lw.shlc(take, 3);
                    let one = lw.c(1);
                    let raw_m = lw.bin(BinOp::Shl, one, t_bits);
                    let raw_m = lw.sub(raw_m, one);
                    let m = lw.bin(BinOp::Shl, raw_m, sh);
                    let v = lw.bin(BinOp::Shl, r[0], sh);
                    lw.st_part_on(hoisted, b, m, v);
                    Ok(())
                })?;
                let cur_h = self.add(cur, take);
                let rem_h = self.sub(rem, take);
                cur = self.sel(do_head, cur_h, cur);
                rem = self.sel(do_head, rem_h, rem);
                off = self.sel(do_head, take, off);
            }
        }

        // 3. Aligned 4B body (`rem & !3` bytes at 4B-aligned `cur`; `off` is in `0..=3`!).
        // Entered strictly on the `!whole` path (`(a & 3) != 0 || (n & 3) != 0`), so remaining
        // aligned body dwords cannot exceed `(max_rem - 1) / 4` (0 for `max_rem <= 4`, at most 3).
        let body_max_dwords = ((max_rem.saturating_sub(1)) / 4).min(3) as usize;
        if body_max_dwords > 0 {
            let body_bytes = self.andc(rem, !3);
            let has_body = self.cmpc(Pred::Ne, body_bytes, 0);
            if self.s.m.const_u64(has_body) != Some(0) {
                let k32 = self.c(32);
                let s = self.shlc(off, 3);
                let inv = self.sub(k32, s);
                let inv = self.andc(inv, 31);
                let sz = self.cmpc(Pred::Eq, s, 0);
                let mut body_vals = [r[0]; 4];
                for i in 0..4usize {
                    let lo = self.bin(BinOp::LShr, r[i], s);
                    body_vals[i] = if i < 3 {
                        let hi = self.bin(BinOp::Shl, r[i + 1], inv);
                        let mixed = self.or(lo, hi);
                        self.sel(sz, r[i], mixed)
                    } else {
                        self.sel(sz, r[i], lo)
                    };
                }
                self.st_whole_upto(hoisted, cur, body_vals, body_bytes, body_max_dwords, false);
                let cur_b = self.add(cur, body_bytes);
                let rem_b = self.andc(rem, 3);
                let off_b = self.add(off, body_bytes);
                cur = self.sel(has_body, cur_b, cur);
                rem = self.sel(has_body, rem_b, rem);
                off = self.sel(has_body, off_b, off);
            }
        }

        // 4. Tail (`0..=3` remaining bytes; when `native_16bit_store`, `(cur & 1) == 0` if `rem >= 2`).
        if self.native_16bit_store {
            if max_rem >= 2 {
                let do_t2 = self.cmpc(Pred::UGe, rem, 2);
                if self.s.m.const_u64(do_t2) != Some(0) {
                    self.guarded(do_t2, &mut |lw| {
                        let v16 = lw.extract_bytes_at(r, off);
                        lw.raw_store_i16_on(hoisted, cur, v16);
                        Ok(())
                    })?;
                    let cur2 = self.addc(cur, 2);
                    let rem2 = self.sub(rem, k2);
                    let off2 = self.addc(off, 2);
                    cur = self.sel(do_t2, cur2, cur);
                    rem = self.sel(do_t2, rem2, rem);
                    off = self.sel(do_t2, off2, off);
                }
            }
            let do_t1 = if start_a2_aligned && start_n_even {
                self.b(false)
            } else {
                self.cmpc(Pred::Eq, rem, 1)
            };
            if self.s.m.const_u64(do_t1) != Some(0) {
                self.guarded(do_t1, &mut |lw| {
                    let byte_val = lw.extract_byte_at(r, off);
                    let b = lw.andc(cur, !3);
                    let a3 = lw.andc(cur, 3);
                    let sh = lw.shlc(a3, 3);
                    let m0 = lw.c(0xFF);
                    let m = lw.bin(BinOp::Shl, m0, sh);
                    let v = lw.bin(BinOp::Shl, byte_val, sh);
                    lw.st_part_on(hoisted, b, m, v);
                    Ok(())
                })?;
            }
        } else {
            let has_tail = self.cmpc(Pred::Ne, rem, 0);
            if self.s.m.const_u64(has_tail) != Some(0) {
                self.guarded(has_tail, &mut |lw| {
                    // `(cur & 3) == 0` and `1 <= rem <= 3` whenever `has_tail` is true.
                    let t_bits = lw.shlc(rem, 3);
                    let one = lw.c(1);
                    let m = lw.bin(BinOp::Shl, one, t_bits);
                    let m = lw.sub(m, one);
                    let val = lw.extract_bytes_at(r, off);
                    lw.st_part_on(hoisted, cur, m, val);
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    fn st_bytes_rmw_body(
        &mut self,
        hoisted: Option<RawUav>,
        a: Value,
        r: [Value; 4],
        n: Value,
        format_store: bool,
    ) -> LResult<()> {
        if self.s.m.const_u64(n) == Some(0) {
            return Ok(());
        }
        let max_rem = self.s.m.const_u64(n).map(|k| (k as u32).min(16)).unwrap_or(16);
        let n_bounded_16 = format_store
            || self.s.m.const_u64(n).is_some_and(|k| k <= 16)
            || self.s.m.unsigned_range_i32(n, 8).1 <= 16;
        let n_clamped = if n_bounded_16 {
            n
        } else {
            let k16 = self.c(16);
            self.umin(n, k16)
        };
        if max_rem == 1 {
            let b = self.andc(a, !3);
            let a3 = self.andc(a, 3);
            let sh = self.shlc(a3, 3);
            let m0 = self.c(0xFF);
            let m = self.bin(BinOp::Shl, m0, sh);
            let v = self.bin(BinOp::Shl, r[0], sh);
            self.st_part_on(hoisted, b, m, v);
            return Ok(());
        }
        let a_kz = self.s.m.known_zero_bits_i32(a, 8);
        let n_kz = self.s.m.known_zero_bits_i32(n_clamped, 8);
        let a4_aligned = (a_kz & 3) == 3;
        let sz = if a4_aligned {
            self.b(true)
        } else {
            let a3 = self.andc(a, 3);
            self.cmpc(Pred::Eq, a3, 0)
        };
        let nz3 = if (n_kz & 3) == 3 {
            self.b(true)
        } else {
            let n3 = self.andc(n_clamped, 3);
            self.cmpc(Pred::Eq, n3, 0)
        };
        let whole = self.land(sz, nz3);
        // On a 4B-aligned `FormatStore` (`n ∈ {0,1,2,4,8,12,16}`), `!whole` implies `n ∈ {1,2}`,
        // collapsing the fallback CFG down to 1B/2B without any 4B head/body machinery.
        let non_whole_max_rem = if format_store && a4_aligned { max_rem.min(2) } else { max_rem };
        let emit_non_whole = |lw: &mut Lw| -> LResult<()> {
            // When `native_16bit_store` is active, short-circuit 2-byte-aligned 2B stores
            // (`(a & 1) == 0 && n == 2`, common in dynamic `FormatStore`) directly to a single
            // `rawBufferStore.i16` before entering the 15-block head/body/tail RMW CFG.
            if lw.native_16bit_store && non_whole_max_rem >= 2 {
                let a2_aligned = if (a_kz & 1) == 1 {
                    lw.b(true)
                } else {
                    let odd = lw.andc(a, 1);
                    lw.cmpc(Pred::Eq, odd, 0)
                };
                let is_n2 = lw.cmpc(Pred::Eq, n_clamped, 2);
                let fast_i16 = lw.land(a2_aligned, is_n2);
                let slow_max_rem = if format_store && a4_aligned { 1 } else { non_whole_max_rem };
                match lw.s.m.const_u64(fast_i16) {
                    Some(1) => {
                        lw.raw_store_i16_on(hoisted, a, r[0]);
                        return Ok(());
                    }
                    Some(0) => {}
                    _ => {
                        let from = lw.cur();
                        let t16 = lw.block(None);
                        let slow = lw.block(None);
                        let join = lw.block(None);
                        lw.cond_br(fast_i16, t16, slow);
                        lw.seal(t16);
                        lw.seal(slow);
                        lw.s.m.set_block(t16);
                        lw.raw_store_i16_on(hoisted, a, r[0]);
                        lw.s.m.br(join);
                        lw.s.m.set_block(slow);
                        lw.st_bytes_head_body_tail(hoisted, a, r, n_clamped, slow_max_rem)?;
                        lw.s.m.br(join);
                        lw.ssa.seal_region_join(join, from, from, Vec::new());
                        lw.s.m.set_block(join);
                        return Ok(());
                    }
                }
            }
            lw.st_bytes_head_body_tail(hoisted, a, r, n_clamped, non_whole_max_rem)
        };
        match self.s.m.const_u64(whole) {
            Some(1) => {
                self.st_whole(hoisted, a, r, n_clamped, n_bounded_16);
                Ok(())
            }
            Some(0) => emit_non_whole(self),
            _ => {
                let from = self.cur();
                let then = self.block(None);
                let els = self.block(None);
                let join = self.block(None);
                self.cond_br(whole, then, els);
                self.seal(then);
                self.seal(els);
                self.s.m.set_block(then);
                self.st_whole(hoisted, a, r, n_clamped, n_bounded_16);
                self.s.m.br(join);
                self.s.m.set_block(els);
                emit_non_whole(self)?;
                self.s.m.br(join);
                self.ssa.seal_region_join(join, from, from, Vec::new());
                self.s.m.set_block(join);
                Ok(())
            }
        }
    }

    #[cfg(test)]
    fn st_bytes_rmw(&mut self, a: Value, r: [Value; 4], n: Value) -> LResult<()> {
        self.st_bytes_rmw_with_mode(a, r, n, false)
    }

    fn st_bytes_rmw_with_mode(&mut self, a: Value, r: [Value; 4], n: Value, format_store: bool) -> LResult<()> {
        // Hoist one window check + UAV handle across the whole/part body whenever `with_mem_void`
        // emits a single arm (heap windows, single root window, or compile-time-constant window).
        // `VAR_WIN` is fixed for the access's 4 GiB UMA window (matching `mem_st_n` and `ld_raw`).
        // Keep `allow_wave_hoist = false` here: dynamic wave-uniform handle hoisting regresses
        // VGPR-addressed byte/format stores.
        let hoist = self.heap_mem.is_some()
            || self.mems.len() <= 1
            || {
                let w = self.rd(super::lower::VAR_WIN);
                self.s.m.const_u64(w).is_some()
            };
        if hoist {
            let mut res = Ok(());
            // up to 16 bytes from an unaligned address, in whole dwords
            let mut ready = None;
            if self.part_guard {
                let first = self.andc(a, !3);
                ready = self.guard_part(None, first, 20);
            }
            let prev_coh = self.force_mem_coherent;
            if self.use_byte_store_check() {
                self.force_mem_coherent = true;
            }
            self.with_mem_void_opt(ready, false, &mut |lw, m| {
                res = lw.st_bytes_rmw_body(Some(m), a, r, n, format_store);
            });
            self.force_mem_coherent = prev_coh;
            res
        } else {
            self.st_bytes_rmw_body(None, a, r, n, format_store)
        }
    }

    // ------------------------------------------------------------ formats

    /// `FMT_INFO[min(fmt, 77)]` (a constant table) for a dynamic format; constant-folded
    /// when `fmt` is known at translation time.
    pub(crate) fn fmt_info(&mut self, fmt: Value) -> Value {
        if let Some(k) = self.s.m.const_u64(fmt) {
            return self.c(buf_format_info(k.min(77) as usize));
        }
        let i32 = self.s.m.i32();
        let g = match self.fmt_table {
            Some(g) => g,
            None => {
                let vals: Vec<Value> = (0..78).map(|i| self.s.m.i32c(buf_format_info(i))).collect();
                let at = self.s.m.array(78, i32);
                let init = self.s.m.aggregate(at, &vals);
                let g = self.s.m.global("ucl_fmt_info", at, 0, Some(init), true, 4);
                self.fmt_table = Some(g);
                g
            }
        };
        let k = self.c(77);
        let i = self.umin(fmt, k);
        let z = self.c(0);
        let p = self.s.m.gep(g, &[z, i]);
        self.s.m.load(p, 4)
    }
    /// Two `f32` scale factors `(s_hi, s_lo)` such that `fma(x, s_lo, x * s_hi)`
    /// equals exact IEEE-754 `x / (2^k - 1)` (0 ULP, fused or unfused) for every
    /// normalized component of effective bit-width `k = w - sign_bit` (`1..=16`).
    /// Constant-folded when `w` and `sign_bit` are translation-time constants.
    fn norm_scales(&mut self, w: Value, sign_bit: Value) -> (Value, Value) {
        let k = self.sub(w, sign_bit);
        if let Some(v) = self.s.m.const_u64(k) {
            let idx = (v as u32).min(16);
            let hi = self.s.m.f32c((127 - idx) << 23);
            let lo = self.s.m.f32c(NORM_SCALE_LO_BITS[idx as usize]);
            return (hi, lo);
        }
        let k16 = self.c(16);
        let k = self.umin(k, k16);
        let k127 = self.c(127);
        let exp = self.sub(k127, k);
        let hi_bits = self.shlc(exp, 23);
        let hi = self.f(hi_bits);

        let i32 = self.s.m.i32();
        let g = match self.norm_lo_table {
            Some(g) => g,
            None => {
                let vals: Vec<Value> = NORM_SCALE_LO_BITS.iter().map(|&b| self.s.m.i32c(b)).collect();
                let at = self.s.m.array(NORM_SCALE_LO_BITS.len() as u64, i32);
                let init = self.s.m.aggregate(at, &vals);
                let g = self.s.m.global("ucl_norm_lo", at, 0, Some(init), true, 4);
                self.norm_lo_table = Some(g);
                g
            }
        };
        let z = self.c(0);
        let p = self.s.m.gep(g, &[z, k]);
        let lo_bits = self.s.m.load(p, 4);
        let lo = self.f(lo_bits);
        (hi, lo)
    }
    /// Emits pure instructions into `v`'s defining block (before its terminator if already
    /// terminated) so every use of `v` can share them without duplicating across branches.
    fn in_def_block<T>(&mut self, v: Value, f: impl FnOnce(&mut Lw) -> T) -> T {
        let Some(b) = self.s.m.def_block(v) else {
            return f(self);
        };
        let cur = self.cur();
        if b == cur {
            return f(self);
        }
        let prev_ins = self.s.m.set_insert_before_term(true);
        self.s.m.set_block(b);
        let r = f(self);
        self.s.m.set_block(cur);
        self.s.m.set_insert_before_term(prev_ins);
        r
    }
    /// A D16 format load's non-integer channel `s` (decoded f32 bits) of DST_SEL `sel` as f16.
    /// UNORM / SNORM data is `code / (2^w - 1)`, rounded once to nearest as RDNA2 does: its
    /// binary expansion repeats the w-bit code, so its first 32 bits decide the rounding (a tie
    /// cannot happen). Other channels truncate (`f16_rtz`), as RDNA2 does, whatever the host's
    /// `legacyF32ToF16` rounds to.
    fn d16_fmt(&mut self, s: Value, sel: Value, info: Value) -> Value {
        let f = self.f(s);
        let plain = self.f16_rtz(f);
        let ty = self.lshrc(info, 3);
        let ty = self.andc(ty, 7);
        let four = self.c(4);
        let k = self.sub(sel, four);
        let k = self.andc(k, 3);
        let six = self.c(6);
        let k6 = self.mul(k, six);
        let eight = self.c(8);
        let shift = self.add(k6, eight);
        let w = self.bin(BinOp::LShr, info, shift);
        let w = self.andc(w, 63);
        let snorm = self.cmpc(Pred::Eq, ty, 1);
        let one = self.c(1);
        let wm1 = self.sub(w, one);
        let we = self.sel(snorm, wm1, w);
        let dmax = self.bin(BinOp::Shl, one, we);
        let dmax = self.sub(dmax, one);
        // the code, back from the decoded value (within 2 ULP of exact)
        let zf = self.fc(0.0);
        let onef = self.fc(1.0);
        let a = self.fabs(f);
        let u = self.fmax(f, zf);
        let a = self.sel(snorm, a, u);
        let a = self.fmin(a, onef);
        let df = self.uitof(dmax);
        let y = self.fmul(a, df);
        let y = self.un(crate::gpu::dxil::ops_core::op::ROUND_NE, y);
        let y = self.ftoui(y);
        // first 32 bits of y / dmax
        let y64 = self.zext64(y);
        let k32 = self.c64(32);
        let y64 = self.bin(BinOp::Shl, y64, k32);
        let d64 = self.zext64(dmax);
        let p = self.bin(BinOp::UDiv, y64, d64);
        let p = self.trunc32(p);
        let lz = self.lzcnt(p);
        let fourteen = self.c(14);
        let e = self.sub(fourteen, lz);
        // normal: 11 bits after the leading one and the round bit
        let pn = self.bin(BinOp::Shl, p, lz);
        let b = self.lshrc(pn, 20);
        let half_ = self.lshrc(b, 1);
        let rb = self.andc(b, 1);
        let m = self.add(half_, rb);
        let em1 = self.sub(e, one);
        let eh = self.shlc(em1, 10);
        let normal = self.add(eh, m);
        // subnormal
        let s8 = self.lshrc(p, 8);
        let r7 = self.lshrc(p, 7);
        let r7 = self.andc(r7, 1);
        let sub = self.add(s8, r7);
        let is_normal = self.cmp(Pred::SGe, e, one);
        let h = self.sel(is_normal, normal, sub);
        let zero = self.c(0);
        let y0 = self.cmpc(Pred::Eq, y, 0);
        let h = self.sel(y0, zero, h);
        let full = self.cmp(Pred::UGe, y, dmax);
        let h = self.selc(full, 0x3C00, h);
        let neg = self.fcmp(Pred::FOLt, f, zf);
        let sbit = self.c(0x8000);
        let sgn = self.land(snorm, neg);
        let sgn = self.sel(sgn, sbit, zero);
        let h = self.or(h, sgn);
        // which channels: UNORM / SNORM (ty 0 / 1) of 2..16 bits, a component (sel >= 4)
        let is_norm = self.cmpc(Pred::ULe, ty, 1);
        let comp = self.cmpc(Pred::UGe, sel, 4);
        let w_lo = self.cmpc(Pred::UGe, w, 2);
        let w_hi = self.cmpc(Pred::ULe, w, 16);
        let use_n = self.land(is_norm, comp);
        let use_n = self.land(use_n, w_lo);
        let use_n = self.land(use_n, w_hi);
        self.sel(use_n, h, plain)
    }

    fn fmt_desc(&mut self, d3: Value, mtbuf_fmt: Option<u32>) -> FmtDesc {
        let key = (d3, mtbuf_fmt);
        if let Some(&cached) = self.fmt_desc_cache.get(&key) {
            return cached;
        }
        let anchor = if mtbuf_fmt.is_some() { self.c(0) } else { d3 };
        let desc = self.in_def_block(anchor, |lw| {
            let fmt = match mtbuf_fmt {
                Some(k) => lw.c(k),
                None => {
                    let x = lw.lshrc(d3, 12);
                    lw.andc(x, 0x7F)
                }
            };
            let info = lw.fmt_info(fmt);
            let n = lw.andc(info, 7);
            let ty = lw.lshrc(info, 3);
            let ty = lw.andc(ty, 7);
            let sign_bit = lw.andc(ty, 1);
            let integer_class = lw.andc(ty, 6);
            let isint = lw.cmpc(Pred::Eq, integer_class, 4);
            let normalized = lw.cmpc(Pred::ULt, ty, 2);
            let float_format = lw.cmpc(Pred::Eq, ty, 6);
            let nb = lw.fmt_bytes(info);
            let has = lw.nz(n);
            let w0 = lw.lshrc(info, 8);
            let w0 = lw.andc(w0, 63);
            let raw32 = lw.cmpc(Pred::Eq, w0, 32);
            let rgba8_unorm = lw.cmpc(Pred::Eq, info, buf_format_info(56));
            FmtDesc {
                info,
                n,
                ty,
                isint,
                nb,
                has,
                sign_bit,
                normalized,
                float_format,
                raw32,
                rgba8_unorm,
            }
        });
        self.fmt_desc_cache.insert(key, desc);
        desc
    }
    fn fmt_comp1(&mut self, d3: Value, mtbuf_fmt: Option<u32>) -> FmtComp1 {
        let key = (d3, mtbuf_fmt);
        if let Some(&cached) = self.fmt_comp1_cache.get(&key) {
            return cached;
        }
        let desc = self.fmt_desc(d3, mtbuf_fmt);
        let c1 = self.in_def_block(d3, |lw| {
            let sel = lw.andc(d3, 7);
            let s0 = lw.cmpc(Pred::Eq, sel, 0);
            let s1 = lw.cmpc(Pred::Eq, sel, 1);
            let one = lw.c(1);
            let onef = lw.c(0x3F80_0000);
            let one_val = lw.sel(desc.isint, one, onef);
            let k4 = lw.c(4);
            let ci = lw.sub(sel, k4);
            let ci = lw.andc(ci, 3);
            let z = lw.c(0);
            let w0 = lw.lshrc(desc.info, 8);
            let w0 = lw.andc(w0, 63);
            let w1 = lw.lshrc(desc.info, 14);
            let w1 = lw.andc(w1, 63);
            let w2 = lw.lshrc(desc.info, 20);
            let w2 = lw.andc(w2, 63);
            let gt0 = lw.cmpc(Pred::UGt, ci, 0);
            let gt1 = lw.cmpc(Pred::UGt, ci, 1);
            let gt2 = lw.cmpc(Pred::UGt, ci, 2);
            let o0 = lw.sel(gt0, w0, z);
            let o1 = lw.sel(gt1, w1, z);
            let o2 = lw.sel(gt2, w2, z);
            let off = lw.add(o0, o1);
            let off = lw.add(off, o2);
            let off_bytes = lw.lshrc(off, 3);
            let off_bits = lw.andc(off, 7);
            let k6 = lw.c(6);
            let c6 = lw.mul(ci, k6);
            let sh_info = lw.addc(c6, 8);
            let sh_info = lw.andc(sh_info, 31);
            let w = lw.bin(BinOp::LShr, desc.info, sh_info);
            let w = lw.andc(w, 63);
            let big = lw.cmpc(Pred::UGe, w, 32);
            let k32 = lw.c(32);
            let sh = lw.sub(k32, w);
            let sh = lw.andc(sh, 31);
            let w31 = lw.andc(w, 31);
            let mu = lw.bin(BinOp::Shl, one, w31);
            let mu = lw.sub(mu, one);
            let signed = lw.nz(desc.sign_bit);
            let zero = lw.c(0);
            let sh = lw.sel(signed, sh, zero);
            let (norm_hi, norm_lo) = lw.norm_scales(w, desc.sign_bit);
            let w11 = lw.cmpc(Pred::Eq, w, 11);
            let w16 = lw.cmpc(Pred::Eq, w, 16);
            let w32 = lw.cmpc(Pred::Eq, w, 32);
            let four = lw.c(4);
            let five = lw.c(5);
            let half_shift = lw.sel(w11, four, five);
            let cge = lw.cmp(Pred::ULe, desc.n, ci);
            let is3 = lw.cmpc(Pred::Eq, ci, 3);
            let dflt = lw.sel(is3, one_val, z);
            FmtComp1 { desc, s0, s1, one_val, off_bytes, off_bits, big, sh, mu, norm_hi, norm_lo, w16, w32, half_shift, cge, dflt }
        });
        self.fmt_comp1_cache.insert(key, c1);
        c1
    }
    fn fmt_bytes(&mut self, info: Value) -> Value {
        let mut t = self.c(0);
        for sh in [8, 14, 20, 26] {
            let w = self.lshrc(info, sh);
            let w = self.andc(w, 63);
            t = self.add(t, w);
        }
        self.lshrc(t, 3)
    }
    /// `r[i]` for a dynamic i (0..3)
    fn pick4(&mut self, r: &[Value; 4], i: Value) -> Value {
        let mut v = r[3];
        for k in (0..3).rev() {
            let is = self.cmpc(Pred::Eq, i, k);
            v = self.sel(is, r[k as usize], v);
        }
        v
    }
    fn bits_at(&mut self, r: &[Value; 4], off: Value, w: Value) -> Value {
        let i = self.lshrc(off, 5);
        let s = self.andc(off, 31);
        let lo = self.pick4(r, i);
        // Every component of a supported buffer format fits in one dword
        // after ld_raw_guarded has aligned the byte stream to the element.
        let v = self.bin(BinOp::LShr, lo, s);
        let w31 = self.andc(w, 31);
        let one = self.c(1);
        let m = self.bin(BinOp::Shl, one, w31);
        let m = self.sub(m, one);
        let vm = self.and(v, m);
        let big = self.cmpc(Pred::UGe, w, 32);
        self.sel(big, v, vm)
    }
    /// Decodes raw component bits `v` using pre-computed format parameters.
    #[allow(clippy::too_many_arguments)]
    fn fmt_decode_val(
        &mut self,
        v: Value,
        desc: &FmtDesc,
        sh: Value,
        norm_hi: Value,
        norm_lo: Value,
        w16: Value,
        w32: Value,
        half_shift: Value,
        cge: Value,
        dflt: Value,
    ) -> Value {
        let x = self.bin(BinOp::Shl, v, sh);
        let x = self.bin(BinOp::AShr, x, sh);
        // The sign-extension shift is zero for unsigned types. Normalized and
        // scaled components are at most 16 bits, so the signed conversion is
        // exact for both. Full-width integer and float formats bypass it.
        let scaled = self.sitof(x);
        // Division-free normalized decode: `scaled * 2^-k + scaled * (2^-k / (2^k - 1))`
        // matches exact IEEE-754 `scaled / (2^k - 1)` to 0 ULP for every code in
        // `[-2^k, 2^k - 1]` and `k ∈ 1..=16` under both fused and unfused `FMad`,
        // yielding exact +0.0 at 0 and exact ±1.0 at ±(2^k - 1); clamp SNORM `-2^k`.
        let hi = if super::kernel::intel_workarounds_enabled() {
            // Intel can factor the two products into scaled * (hi + lo),
            // rounding the reciprocal before the multiply. Scale by 2^-k
            // in the exponent instead. Nonzero integer codes stay normal
            // for k <= 16. Use this path for unknown targets as well.
            let one = self.c(0x3f80_0000);
            let scale = self.bits(norm_hi);
            let bias = self.sub(one, scale);
            let bits = self.bits(scaled);
            let adjusted = self.sub(bits, bias);
            let zero = self.cmpc(Pred::Eq, x, 0);
            let bits = self.selc(zero, 0, adjusted);
            self.f(bits)
        } else {
            self.fmul(scaled, norm_hi)
        };
        let q = self.fmad(scaled, norm_lo, hi);
        let m1 = self.fc(-1.0);
        let norm = self.fmax(q, m1);
        // Packed unsigned floats have the binary16 exponent and bias.
        // Zero-fill the low mantissa bits, preserving even subnormals.
        let widened = self.bin(BinOp::Shl, v, half_shift);
        let half = self.sel(w16, v, widened);
        let h = self.s.f16_to_f32(half);
        let hb = self.bits(h);
        let nan = self.cmpc(Pred::UGt, widened, 0x7c00);
        let packed = self.lnot(w16);
        let canonical = self.land(packed, nan);
        let qnan = self.c(0x7fc0_0000);
        let flt = self.sel(canonical, qnan, hb);
        let flt = self.sel(w32, v, flt);
        let converted = self.sel(desc.normalized, norm, scaled);
        let converted = self.bits(converted);
        let res = self.sel(desc.isint, x, converted);
        let res = self.sel(desc.float_format, flt, res);
        self.sel(cge, dflt, res)
    }
    fn fmt_comp(&mut self, r: &[Value; 4], desc: &FmtDesc, c: u32) -> Value {
        let mut off = self.c(0);
        for k in 0..c {
            let w = self.lshrc(desc.info, 8 + 6 * k);
            let w = self.andc(w, 63);
            off = self.add(off, w);
        }
        let w = self.lshrc(desc.info, (8 + 6 * c) & 31);
        let w = self.andc(w, 63);
        let v = self.bits_at(r, off, w);
        let k32 = self.c(32);
        let sh = self.sub(k32, w);
        let sh = self.andc(sh, 31);
        let signed = self.nz(desc.sign_bit);
        let zero = self.c(0);
        let sh = self.sel(signed, sh, zero);
        let (norm_hi, norm_lo) = self.norm_scales(w, desc.sign_bit);
        let w11 = self.cmpc(Pred::Eq, w, 11);
        let w16 = self.cmpc(Pred::Eq, w, 16);
        let w32 = self.cmpc(Pred::Eq, w, 32);
        let four = self.c(4);
        let five = self.c(5);
        let half_shift = self.sel(w11, four, five);
        let cge = self.cmpc(Pred::ULe, desc.n, c);
        let dflt = if c == 3 {
            let a = self.c(1);
            let b = self.c(0x3F80_0000);
            self.sel(desc.isint, a, b)
        } else {
            self.c(0)
        };
        self.fmt_decode_val(v, desc, sh, norm_hi, norm_lo, w16, w32, half_shift, cge, dflt)
    }
    /// Decodes a single dynamically chosen component `ci` (0..3) from `r` (used for
    /// 2- and 3-component `FormatLoad`s so unused channels are not decoded).
    fn fmt_comp_dyn(&mut self, r: &[Value; 4], desc: &FmtDesc, ci: Value) -> Value {
        let z = self.c(0);
        let w0 = self.lshrc(desc.info, 8);
        let w0 = self.andc(w0, 63);
        let w1 = self.lshrc(desc.info, 14);
        let w1 = self.andc(w1, 63);
        let w2 = self.lshrc(desc.info, 20);
        let w2 = self.andc(w2, 63);
        let gt0 = self.cmpc(Pred::UGt, ci, 0);
        let gt1 = self.cmpc(Pred::UGt, ci, 1);
        let gt2 = self.cmpc(Pred::UGt, ci, 2);
        let o0 = self.sel(gt0, w0, z);
        let o1 = self.sel(gt1, w1, z);
        let o2 = self.sel(gt2, w2, z);
        let off = self.add(o0, o1);
        let off = self.add(off, o2);
        let k6 = self.c(6);
        let c6 = self.mul(ci, k6);
        let sh_info = self.addc(c6, 8);
        let sh_info = self.andc(sh_info, 31);
        let w = self.bin(BinOp::LShr, desc.info, sh_info);
        let w = self.andc(w, 63);
        let v = self.bits_at(r, off, w);
        let k32 = self.c(32);
        let sh = self.sub(k32, w);
        let sh = self.andc(sh, 31);
        let signed = self.nz(desc.sign_bit);
        let zero = self.c(0);
        let sh = self.sel(signed, sh, zero);
        let (norm_hi, norm_lo) = self.norm_scales(w, desc.sign_bit);
        let w11 = self.cmpc(Pred::Eq, w, 11);
        let w16 = self.cmpc(Pred::Eq, w, 16);
        let w32 = self.cmpc(Pred::Eq, w, 32);
        let four = self.c(4);
        let five = self.c(5);
        let half_shift = self.sel(w11, four, five);
        let cge = self.cmp(Pred::ULe, desc.n, ci);
        let is3 = self.cmpc(Pred::Eq, ci, 3);
        let one = self.c(1);
        let onef = self.c(0x3F80_0000);
        let one_val = self.sel(desc.isint, one, onef);
        let dflt = self.sel(is3, one_val, z);
        self.fmt_decode_val(v, desc, sh, norm_hi, norm_lo, w16, w32, half_shift, cge, dflt)
    }
    fn dst_sel(&mut self, c: &[Value; 4], sel: Value, isint: Value) -> Value {
        let k4 = self.c(4);
        let i = self.sub(sel, k4);
        let i = self.andc(i, 3);
        let v = self.pick4(c, i);
        let one = self.c(1);
        let onef = self.c(0x3F80_0000);
        let o = self.sel(isint, one, onef);
        let s1 = self.cmpc(Pred::Eq, sel, 1);
        let v = self.sel(s1, o, v);
        let s0 = self.cmpc(Pred::Eq, sel, 0);
        self.selc(s0, 0, v)
    }
    fn fmt_encode_prep(&mut self, x: Value) -> FmtEncodePrep {
        let f = self.f(x);
        let sat = self.un(super::ops_core::op::SATURATE, f);
        let n = self.isnan(f);
        let z = self.fc(0.0);
        let m1 = self.fc(-1.0);
        let p1 = self.fc(1.0);
        let cl = self.fmax(f, m1);
        let cl = self.fmin(cl, p1);
        let cl = self.sel(n, z, cl);
        let e2 = self.ftoui(f);
        let e3 = self.ftosi(f);
        // floats (RTZ matches RDNA2 / HLSL fmt_encode so finite > 65504 saturates to max finite)
        let h = self.f16_rtz(f);
        let h4 = self.lshrc(h, 4);
        let h4 = self.andc(h4, 0x7FF);
        let h5 = self.lshrc(h, 5);
        let h5 = self.andc(h5, 0x3FF);
        let le0 = self.fcmp(Pred::FOLe, f, z);
        FmtEncodePrep { x, sat, n, z, m1, p1, cl, e2, e3, h, h4, h5, le0 }
    }
    fn fmt_encode_with_prep(&mut self, p: &FmtEncodePrep, w: Value, is_ty: &[(u32, Value); 6]) -> Value {
        let big = self.cmpc(Pred::UGe, w, 32);
        let one = self.c(1);
        let w31 = self.andc(w, 31);
        let mu = self.bin(BinOp::Shl, one, w31);
        let mu = self.sub(mu, one);
        let maxu = self.uitof(mu);
        let fmaxu = self.fc(4294967295.0);
        let maxu = self.sel(big, fmaxu, maxu);
        let wm1 = self.sub(w, one);
        let wm1 = self.andc(wm1, 31);
        let ms = self.bin(BinOp::Shl, one, wm1);
        let ms = self.sub(ms, one);
        let maxs = self.uitof(ms);
        let fmaxs = self.fc(2147483647.0);
        let maxs = self.sel(big, fmaxs, maxs);
        // ty 0: (uint)round(saturate(f) * maxu)
        let u0 = self.fmul(p.sat, maxu);
        let u0 = self.un(super::ops_core::op::ROUND_NE, u0);
        let e0 = self.ftoui(u0);
        // ty 1: (uint)(int)round((isnan(f) ? 0 : clamp(f, -1, 1)) * maxs)
        let s1 = self.fmul(p.cl, maxs);
        let rne = self.un(super::ops_core::op::ROUND_NE, s1);
        // a 2-bit component (+-1 / 0) rounds a half away from zero (RDNA2: 0.5 stores 1). Its
        // magnitude is at most 1, so compare it with 0.5 directly: floor(|s1| + 0.5) would store 1
        // for 0.49999997 (the f32 sum rounds to 1.0)
        let half = self.fc(0.5);
        let a1 = self.fabs(s1);
        let ge = self.fcmp(Pred::FOGe, a1, half);
        let neg = self.fcmp(Pred::FOLt, s1, p.z);
        let pm1 = self.sel(neg, p.m1, p.p1);
        let away = self.sel(ge, pm1, p.z);
        let w2 = self.cmpc(Pred::Eq, w, 2);
        let s1 = self.sel(w2, away, rne);
        let e1 = self.ftosi(s1);
        // ty 4/5: saturate UINT to [0, mu] and SINT to [!ms, ms] when w < 32
        let u4 = self.umin(p.x, mu);
        let e4 = self.sel(big, p.x, u4);
        let lo = self.not(ms);
        let s5 = self.imax(p.x, lo);
        let s5 = self.imin(s5, ms);
        let e5 = self.sel(big, p.x, s5);
        let w11 = self.cmpc(Pred::Eq, w, 11);
        let k3f0 = self.c(0x3F0);
        let nanv = self.selc(w11, 0x7E0, k3f0);
        let small = self.sel(w11, p.h4, p.h5);
        let small = self.selc(p.le0, 0, small);
        let small = self.sel(p.n, nanv, small);
        let w16 = self.cmpc(Pred::Eq, w, 16);
        let fl = self.sel(w16, p.h, small);
        let w32 = self.cmpc(Pred::Eq, w, 32);
        let r = self.sel(w32, p.x, fl);
        let vals = [e5, e4, p.e3, p.e2, e1, e0];
        let mut res = r;
        for (&(_, is), val) in is_ty.iter().zip(vals) {
            res = self.sel(is, val, res);
        }
        res
    }
    fn fmt_pack(&mut self, v: [Value; 4], info: Value) -> [Value; 4] {
        let z = self.c(0);
        let mut r = [z; 4];
        let n = self.andc(info, 7);
        let ty = self.lshrc(info, 3);
        let ty = self.andc(ty, 7);
        let is_ty = [
            (5u32, self.cmpc(Pred::Eq, ty, 5)),
            (4, self.cmpc(Pred::Eq, ty, 4)),
            (3, self.cmpc(Pred::Eq, ty, 3)),
            (2, self.cmpc(Pred::Eq, ty, 2)),
            (1, self.cmpc(Pred::Eq, ty, 1)),
            (0, self.cmpc(Pred::Eq, ty, 0)),
        ];
        // Deduplicate identical SSA channel values so replicated scalars (e.g. `v[k:k+3]` all
        // holding the same SSA value) run `fmt_encode` once across equal-width channels while
        // preserving exact per-channel widths for mixed formats (`R11G11B10`, `R10G10B10A2`, etc.).
        let mut preps: Vec<(Value, FmtEncodePrep)> = Vec::with_capacity(4);
        let mut encoded: [(Value, Value, Value); 4] = [(z, z, z); 4];
        let mut off = self.c(0);
        for c in 0..4u32 {
            let active = self.cmpc(Pred::UGt, n, c);
            let w = self.lshrc(info, 8 + 6 * c);
            let w = self.andc(w, 63);
            let vc = v[c as usize];
            let e = if self.s.m.const_u64(vc) == Some(0) || self.s.m.const_u64(active) == Some(0) {
                z
            } else {
                let mut exact = None;
                let mut same_val = None;
                let w_const = self.s.m.const_u64(w);
                for prev in 0..c as usize {
                    let (pv, pw, pe) = encoded[prev];
                    if pv == vc {
                        if pw == w || (w_const.is_some() && w_const == self.s.m.const_u64(pw)) {
                            exact = Some(pe);
                            break;
                        }
                        if same_val.is_none() {
                            same_val = Some((pw, pe));
                        }
                    }
                }
                if let Some(pe) = exact {
                    pe
                } else {
                    let prep_idx = match preps.iter().position(|(pv, _)| *pv == vc) {
                        Some(idx) => idx,
                        None => {
                            let p = self.fmt_encode_prep(vc);
                            preps.push((vc, p));
                            preps.len() - 1
                        }
                    };
                    let prep = preps[prep_idx].1;
                    if let Some((pw, pe)) = same_val {
                        let w_diff = self.cmp(Pred::Ne, w, pw);
                        let need = self.land(active, w_diff);
                        match self.s.m.const_u64(need) {
                            Some(0) => pe,
                            Some(1) => self.fmt_encode_with_prep(&prep, w, &is_ty),
                            _ => {
                                let from = self.cur();
                                let then = self.block(None);
                                let join = self.block(None);
                                self.cond_br(need, then, join);
                                self.seal(then);
                                self.s.m.set_block(then);
                                let enc_v = self.fmt_encode_with_prep(&prep, w, &is_ty);
                                let then_end = self.cur();
                                self.s.m.br(join);
                                self.ssa.seal_region_join(join, from, from, Vec::new());
                                self.s.m.set_block(join);
                                let i32 = self.s.m.i32();
                                let phi = self.s.m.phi(i32);
                                self.s.m.add_incoming(phi, pe, from);
                                self.s.m.add_incoming(phi, enc_v, then_end);
                                phi
                            }
                        }
                    } else {
                        self.fmt_encode_with_prep(&prep, w, &is_ty)
                    }
                }
            };
            encoded[c as usize] = (vc, w, e);
            // put_bits(r, off, w, e)
            let big = self.cmpc(Pred::UGe, w, 32);
            let one = self.c(1);
            let w31 = self.andc(w, 31);
            let m = self.bin(BinOp::Shl, one, w31);
            let m = self.sub(m, one);
            let all = self.c(u32::MAX);
            let m = self.sel(big, all, m);
            let e = self.and(e, m);
            let e = self.sel(active, e, z);
            let i = self.lshrc(off, 5);
            let s = self.andc(off, 31);
            let lo = self.bin(BinOp::Shl, e, s);
            let k32 = self.c(32);
            let inv = self.sub(k32, s);
            let inv = self.andc(inv, 31);
            let hi = self.bin(BinOp::LShr, e, inv);
            let snz = self.cmpc(Pred::Ne, s, 0);
            let sw = self.add(s, w);
            let over = self.cmpc(Pred::UGt, sw, 32);
            let spill = self.land(snz, over);
            let i3 = self.cmpc(Pred::ULt, i, 3);
            let spill = self.land(spill, i3);
            for j in 0..4u32 {
                let at = self.cmpc(Pred::Eq, i, j);
                let x = self.sel(at, lo, z);
                let mut nv = self.or(r[j as usize], x);
                if j > 0 {
                    let at1 = self.cmpc(Pred::Eq, i, j - 1);
                    let sp = self.land(at1, spill);
                    let y = self.sel(sp, hi, z);
                    nv = self.or(nv, y);
                }
                r[j as usize] = nv;
            }
            let wa = self.sel(active, w, z);
            off = self.add(off, wa);
        }
        r
    }

    /// Direct 4-byte `8_8_8_8_UNORM` packer (bit-identical to `fmt_pack(v, buf_format_info(56))`,
    /// deduplicating identical SSA channel values with zero `legacyF32ToF16` or bit-spill ops).
    fn fmt_pack_rgba8_unorm(&mut self, v: [Value; 4]) -> Value {
        let z = self.c(0);
        let f255 = self.fc(255.0);
        let mut enc = [z; 4];
        for c in 0..4usize {
            let vc = v[c];
            if self.s.m.const_u64(vc) == Some(0) {
                continue;
            }
            if let Some(prev) = (0..c).find(|&p| v[p] == vc) {
                enc[c] = enc[prev];
                continue;
            }
            let f = self.f(vc);
            let sat = self.un(super::ops_core::op::SATURATE, f);
            let scaled = self.fmul(sat, f255);
            let rounded = self.un(super::ops_core::op::ROUND_NE, scaled);
            let u = self.ftoui(rounded);
            enc[c] = self.andc(u, 0xFF);
        }
        let mut acc = enc[0];
        for c in 1..4usize {
            if self.s.m.const_u64(enc[c]) != Some(0) {
                let sh = self.shlc(enc[c], (8 * c) as u32);
                acc = self.or(acc, sh);
            }
        }
        acc
    }

    /// Fast-path format packing for `FormatStore`:
    /// - `desc.raw32` (`32*`, `32_32*`, `32_32_32*`, `32_32_32_32*` `{UINT, SINT, FLOAT}`):
    ///   zero conversion, returns `v` directly (`nb ∈ {4, 8, 12, 16}`).
    /// - `desc.rgba8_unorm` (`8_8_8_8_UNORM`, `nb == 4`): direct 4-byte UNORM packer.
    /// - Fallback: single general `fmt_pack(v, desc.info)` instance (pure SSA, empty var log).
    fn fmt_pack_fast(&mut self, v: [Value; 4], desc: &FmtDesc) -> [Value; 4] {
        let z = self.c(0);
        if self.s.m.const_u64(desc.raw32) == Some(1) {
            return v;
        }
        if self.s.m.const_u64(desc.rgba8_unorm) == Some(1) {
            return [self.fmt_pack_rgba8_unorm(v), z, z, z];
        }
        if self.s.m.const_u64(desc.raw32) == Some(0)
            && self.s.m.const_u64(desc.rgba8_unorm) == Some(0)
        {
            return self.fmt_pack(v, desc.info);
        }
        let from = self.cur();
        let b_rgba_check = self.block(None);
        let b_rgba = self.block(None);
        let b_gen = self.block(None);
        let join = self.block(None);

        self.cond_br(desc.raw32, join, b_rgba_check);
        self.seal(b_rgba_check);

        self.s.m.set_block(b_rgba_check);
        self.cond_br(desc.rgba8_unorm, b_rgba, b_gen);
        self.seal(b_rgba);
        self.seal(b_gen);

        self.s.m.set_block(b_rgba);
        let rgba0 = self.fmt_pack_rgba8_unorm(v);
        let rgba_vals = [rgba0, z, z, z];
        let b_rgba_end = self.cur();
        self.s.m.br(join);

        self.s.m.set_block(b_gen);
        let gen_vals = self.fmt_pack(v, desc.info);
        let b_gen_end = self.cur();
        self.s.m.br(join);

        self.ssa.seal_region_join(join, from, from, Vec::new());
        self.s.m.set_block(join);
        let i32 = self.s.m.i32();
        let mut out = [z; 4];
        for j in 0..4usize {
            if v[j] == rgba_vals[j] && v[j] == gen_vals[j] {
                out[j] = v[j];
            } else {
                let phi = self.s.m.phi(i32);
                self.s.m.add_incoming(phi, v[j], from);
                self.s.m.add_incoming(phi, rgba_vals[j], b_rgba_end);
                self.s.m.add_incoming(phi, gen_vals[j], b_gen_end);
                out[j] = phi;
            }
        }
        out
    }

    // ------------------------------------------------------------ d16

    fn d16_data(&mut self, v: Value, half: u32) -> Value {
        if half == 1 {
            self.lshrc(v, 16)
        } else {
            v
        }
    }
    fn d16_merge(&mut self, v: Value, raw: Value, n: u32, signed: bool, half: u32) -> Value {
        let bits = 8 * n;
        let val = if signed {
            let x = self.shlc(raw, 32 - bits);
            self.ashrc(x, 32 - bits)
        } else {
            self.andc(raw, ((1u64 << bits) - 1) as u32)
        };
        match half {
            0 => {
                let a = self.andc(v, 0xFFFF_0000);
                let b = self.andc(val, 0xFFFF);
                self.or(a, b)
            }
            1 => {
                let a = self.andc(v, 0xFFFF);
                let b = self.shlc(val, 16);
                self.or(a, b)
            }
            _ => val,
        }
    }

    /// Writes VGPR `n` in a block where this lane is known active.
    fn vset(&mut self, n: u64, v: Value) {
        self.wr(VAR_VGPR + n as u32, v);
    }

    // ------------------------------------------------------------ SMEM

    /// The descriptor and its two possible read windows are common subexpressions
    /// across scalar loads from the same SSA descriptor. Select on the low add's
    /// carry only after computing both safe slots (including the high-zero alias).
    fn scalar_flat_read(
        &mut self,
        hi: Value,
        carry: Value,
        aligned: Value,
        count: u32,
        limit: Value,
        coherent: bool,
        smem_uniform: bool,
    ) -> (Vec<Value>, Value) {
        let z = self.c(0);
        let uma = self.uma_base();
        let distance = self.sub(hi, uma);
        let null_hi = self.cmpc(Pred::Eq, hi, 0);
        let w0 = self.sel(null_hi, z, distance);
        // hi is the low 16 bits of V# word one: hi + 1 cannot alias high zero.
        let w1 = self.addc(distance, 1);
        let cases = [w0, w1].map(|w| {
            let valid = self.cmpc(Pred::ULt, w, self.mems.len() as u32);
            let slot = self.sel(valid, w, z);
            let slot = self.addc(slot, crate::gpu::recomp::MEM_HEAP_BASE);
            (valid, slot)
        });
        let [(ok0, slot0), (ok1, slot1)] = cases;
        let slot = self.sel(carry, slot1, slot0);
        let mut valid = self.sel(carry, ok1, ok0);
        let mut ready = None;
        if self.part_guard {
            let w = self.sel(carry, w1, w0);
            ready = self.part_ready(w, aligned, 4 * count);
            if let Some(r) = ready {
                valid = self.land(valid, r);
            }
        }
        // SMEM (`s_load_*` / `s_buffer_load_*`) addresses are SGPR-only and wave-uniform when
        // all input SGPRs (`sbase`, optional `soff`) are untainted by divergence.
        let nonuniform = !self.uniform_mem_handles || !smem_uniform;
        let m = self.s.heap_raw_buffer_uav_with_uniform(slot, coherent, nonuniform);
        let mut vals = Vec::with_capacity(count as usize);
        for (at, mask) in self.dword_chunks(aligned, count) {
            let safe_at = self.sel(valid, at, z);
            vals.extend(self.s.raw_load(m, safe_at, mask));
        }
        if self.rodata.iter().any(|b| !b.1.is_empty()) {
            // Code constants may replace a read even outside the UMA windows.
            let w = self.sel(carry, w1, w0);
            self.wr(super::lower::VAR_WIN, w);
            for v in &mut vals {
                *v = self.sel(valid, *v, z);
            }
            (self.rodata_loads(aligned, vals), limit)
        } else {
            // No unsigned byte offset is less than zero. A zero limit masks all
            // dwords of an invalid window with the ordinary SMEM bounds check.
            let lim0 = self.sel(ok0, limit, z);
            let lim1 = self.sel(ok1, limit, z);
            let lim = self.sel(carry, lim1, lim0);
            (vals, ready.map_or(lim, |r| self.sel(r, lim, z)))
        }
    }

    fn smem_load_vals(
        &mut self,
        d: &Decoded,
        name: &str,
        count: u32,
        sdata: u64,
        sbase: u64,
        imm: u32,
        soff: Value,
        smem_uniform: bool,
    ) -> LResult<Option<Vec<Value>>> {
        let vals = if name.starts_with("s_buffer_load") {
            let (d0, d1, d2) = (self.sreg(sbase), self.sreg(sbase + 1), self.sreg(sbase + 2));
            let k = self.c(imm);
            let off = self.add(k, soff);
            // When imm and soff are both nonzero, their sum can itself carry.
            // Keep the full address calculation for those loads.
            let flat = self.heap_mem_coherent().filter(|_| self.heap_flat && self.windowed()
                && (imm == 0 || self.s.m.const_u64(soff) == Some(0)));
            if flat.is_none() {
                self.buffer_window(d0, d1, &[Ea::U(k), Ea::U(soff)], false);
            }
            let st = self.lshrc(d1, 16);
            let st = self.andc(st, 0x3FFF);
            let sz = self.cmpc(Pred::Eq, st, 0);
            let lim = self.mul(d2, st);
            let lim = self.sel(sz, d2, lim);
            let base = self.add(d0, off);
            let base_aligned = self.andc(base, !3);
            let (raw, lim) = if let Some(coherent) = flat {
                let hi = self.andc(d1, 0xffff);
                let carry = self.cmp(Pred::ULt, base, d0);
                self.scalar_flat_read(hi, carry, base_aligned, count, lim, coherent, smem_uniform)
            } else {
                let prev_unif = self.cur_win_uniform;
                self.cur_win_uniform = smem_uniform;
                let raw = self.mem_ld_chunks(base_aligned, count);
                self.cur_win_uniform = prev_unif;
                let raw = if self.windowed() { self.rodata_loads(base_aligned, raw) } else { raw };
                (raw, lim)
            };
            let z = self.c(0);
            (0..count)
                .map(|i| {
                    let o = self.addc(off, 4 * i);
                    let ok = self.cmp(Pred::ULt, o, lim);
                    self.sel(ok, raw[i as usize], z)
                })
                .collect::<Vec<_>>()
        } else {
            // a repeat of a load nothing has changed since: its values (`reload`)
            let slot = self.reload.map(|r| super::reload::VAR_RELOAD + 16 * r.slot);
            if let (Some(var), Some(true)) = (slot, self.reload.map(|r| r.available)) {
                for i in 0..count {
                    let v = self.rd(var + i);
                    self.write32(&Dst::S(sdata + i as u64), v);
                }
                return Ok(None);
            }
            let imm = ((imm << 11) as i32 >> 11) as u32;
            let b = self.sreg(sbase);
            let hi = self.sreg(sbase + 1);
            let k = self.c(imm);
            self.window_at(hi, b, &[Ea::S(k), Ea::U(soff)], false);
            let a = self.add(b, k);
            let a = self.add(a, soff);
            let base_aligned = self.andc(a, !3);
            let prev_unif = self.cur_win_uniform;
            self.cur_win_uniform = smem_uniform;
            let raw = self.mem_ld_chunks(base_aligned, count);
            self.cur_win_uniform = prev_unif;
            // (constant data in the code)
            self.rodata_loads(base_aligned, raw)
        };
        let _ = d;
        Ok(Some(vals))
    }

    pub fn smem(&mut self, d: &Decoded, name: &str) -> LResult<()> {
        if name == "s_memtime" || name == "s_memrealtime" {
            let sdata = Self::field(d, "SDATA");
            let z = self.c(0);
            self.write64(&Dst::S(sdata), z, z);
            return Ok(());
        }
        let count = match name.trim_start_matches("s_buffer_load_").trim_start_matches("s_load_") {
            "dword" => 1,
            "dwordx2" => 2,
            "dwordx4" => 4,
            "dwordx8" => 8,
            "dwordx16" => 16,
            _ => return err(d, "SMEM"),
        };
        let sdata = Self::field(d, "SDATA");
        let sbase = Self::field(d, "SBASE");
        let imm = Self::fv(d, "OFFSET") as u32;
        let soff_code = rdna2::field_value(d.enc, &d.words, "SOFFSET").unwrap_or(125);
        let smem_read_mask = super::lower::sgpr_range_mask(
            sbase,
            if name.starts_with("s_buffer_load") { 4 } else { 2 },
        ) | if soff_code <= 127 && soff_code != 125 {
            1u128 << soff_code
        } else {
            0
        };
        let smem_uniform = self.sgprs_uniform_for(smem_read_mask);
        let soff = if soff_code == 125 { self.c(0) } else { self.code32(soff_code, None, false).ok_or_else(|| format!("{}: op", rdna2::format(d)))? };
        let mut vals = if let Some(g) = self.block_guard {
            // Coherent SMEM inside a lockstep-predicated sync block: guard ONLY the memory load
            // while keeping the cross-half `exchange_n` at top-level uniform control flow.
            let tmps: Vec<u32> = (0..count).map(|_| self.tmp_var()).collect();
            let z = self.c(0);
            for &tv in &tmps {
                self.wr(tv, z);
            }
            self.block_guard = None;
            let r = self.guarded(g, &mut |lw| {
                if let Some(loaded) = lw.smem_load_vals(d, name, count, sdata, sbase, imm, soff, smem_uniform)? {
                    for (&tv, v) in tmps.iter().zip(loaded) {
                        lw.wr(tv, v);
                    }
                }
                Ok(())
            });
            self.block_guard = Some(g);
            r?;
            tmps.into_iter().map(|tv| self.rd(tv)).collect()
        } else {
            let Some(v) = self.smem_load_vals(d, name, count, sdata, sbase, imm, soff, smem_uniform)? else {
                return Ok(());
            };
            v
        };
        let coherent = ["GLC", "DLC"].iter().any(|f| rdna2::field_value(d.enc, &d.words, f) == Some(1));
        if self.split && coherent {
            // both halves take the lower half's values
            let other = self.exchange_n(&vals);
            let up = self.upper;
            for (v, o) in vals.iter_mut().zip(other) {
                *v = self.sel(up, o, *v);
            }
        }
        if smem_uniform && !self.cur_in_div_branch() && self.block_guard.is_none() {
            self.uniform_smem_vals.extend(vals.iter().copied());
        }
        // (only an `s_load_dword*` without GLC / DLC has a slot)
        if let Some(r) = self.reload {
            for (i, &v) in vals.iter().enumerate() {
                self.wr(super::reload::VAR_RELOAD + 16 * r.slot + i as u32, v);
            }
        }
        for (i, v) in vals.into_iter().enumerate() {
            self.write32(&Dst::S(sdata + i as u64), v);
        }
        Ok(())
    }

    // ------------------------------------------------------------ MUBUF / MTBUF

    pub fn mubuf(&mut self, d: &Decoded, name: &str) -> LResult<()> {
        if name.starts_with("buffer_atomic_") {
            return self.buffer_atomic(d, name);
        }
        let small = match name {
            "buffer_load_ubyte" => Some((1u32, false, false)),
            "buffer_load_sbyte" => Some((1, true, false)),
            "buffer_load_ushort" => Some((2, false, false)),
            "buffer_load_sshort" => Some((2, true, false)),
            "buffer_store_byte" => Some((1, false, true)),
            "buffer_store_short" => Some((2, false, true)),
            _ => None,
        };
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let d16s = d16_small(name.trim_start_matches("buffer_"));
        let d16_format = buffer_format_d16(name);
        let (kind, count) = match (small, d16_format) {
            (Some(_), _) => (BufKind::Load, 1),
            (None, Some((kind, components, _))) => (kind, (components + 1) / 2),
            (None, None) if d16s.is_some() => (BufKind::Load, 1),
            (None, None) => buffer_op(name).ok_or_else(|| format!("{}: MUBUF", rdna2::format(d)))?,
        };
        if f("LDS") != 0 || f("TFE") != 0 {
            return err(d, "MUBUF lds/tfe");
        }
        let (vdata, vaddr, srsrc) = (f("VDATA"), f("VADDR"), Self::field(d, "SRSRC"));
        let soff_code = f("SOFFSET");
        let soff = self.code32(soff_code, None, false).ok_or_else(|| format!("{}: op", rdna2::format(d)))?;
        let srsrc_mask = super::lower::sgpr_range_mask(srsrc, 4)
            | match soff_code {
                0..=124 | 126 | 127 => 1u128 << soff_code,
                251 => 3u128 << 106,
                252 => 3u128 << 126,
                253 => 1u128 << 125,
                235..=239 | 249 | 250 | 254 => u128::MAX,
                _ => 0,
            };
        let (offen, idxen) = (f("OFFEN") != 0, f("IDXEN") != 0);
        let (d0, d1, d2, d3) = (self.sreg(srsrc), self.sreg(srsrc + 1), self.sreg(srsrc + 2), self.sreg(srsrc + 3));
        // ADD_TID_ENABLE (V# word 3 bit 23) without IDXEN: the lane is the index (matching HLSL backend).
        let index = if idxen {
            self.vreg(vaddr)
        } else {
            let t = self.lshrc(d3, 23);
            let t = self.andc(t, 1);
            let on = self.cmpc(Pred::Ne, t, 0);
            let z = self.c(0);
            let lane = self.add_tid_lane.unwrap_or(self.lane);
            self.sel(on, lane, z)
        };
        let voff = if offen { self.vreg(vaddr + idxen as u64) } else { self.c(0) };
        let stride = self.lshrc(d1, 16);
        let stride = self.andc(stride, 0x3FFF);
        let imm_off = f("OFFSET") as u32;
        let off = self.addc(voff, imm_off);
        // 32-bit unsigned add `voff + imm_off` wraps iff `off < voff`; catch wraparound so a
        // huge `voff` cannot wrap below `d2` while 64-bit `buffer_window()` carries into the next
        // 4 GiB UMA window (#1893).
        let off_no_wrap = if imm_off != 0 { Some(self.cmp(Pred::UGe, off, voff)) } else { None };
        let a = self.add(d0, soff);
        let a = self.add(a, off);
        let si = self.mul(stride, index);
        let a = self.add(a, si);
        self.buffer_window_bounded(
            d0,
            d1,
            d2,
            stride,
            soff,
            voff,
            imm_off,
            index,
            offen,
            srsrc_mask,
            name.contains("store"),
        );
        let act = self.act();
        let szero = self.cmpc(Pred::Eq, stride, 0);
        let idx_ok = self.cmp(Pred::ULt, index, d2);
        let in_range = |lw: &mut Lw, bytes: Value| -> Value {
            let e = lw.add(off, bytes);
            let e_no_wrap = lw.cmp(Pred::UGe, e, off);
            let in_bounds = lw.cmp(Pred::ULe, e, d2);
            let ok = lw.land(e_no_wrap, in_bounds);
            let ok = match off_no_wrap {
                Some(nw) => lw.land(nw, ok),
                None => ok,
            };
            lw.sel(szero, ok, idx_ok)
        };
        if let Some((n, signed, store, half)) = d16s {
            let nb = self.c(n);
            let ok = in_range(self, nb);
            let v = self.vreg(vdata);
            if store {
                let data = self.d16_data(v, half);
                let c = self.land(act, ok);
                let z = self.c(0);
                let nv = self.c(n);
                return self.guarded(c, &mut |lw| lw.st_bytes(a, [data, z, z, z], nv));
            }
            let c = self.land(act, ok);
            let r0 = self.ld_raw_u32_guarded(Some(c), a);
            let z = self.c(0);
            let raw = self.sel(ok, r0, z);
            let nv = self.d16_merge(v, raw, n, signed, half);
            self.write32(&Dst::V(vdata), nv);
            return Ok(());
        }
        if let Some((n, signed, store)) = small {
            let nb = self.c(n);
            let ok = in_range(self, nb);
            let v = self.vreg(vdata);
            if store {
                let c = self.land(act, ok);
                let z = self.c(0);
                let nv = self.c(n);
                return self.guarded(c, &mut |lw| lw.st_bytes(a, [v, z, z, z], nv));
            }
            let c = self.land(act, ok);
            let r0 = self.ld_raw_u32_guarded(Some(c), a);
            let bits = 8 * n;
            let val = if signed {
                let x = self.shlc(r0, 32 - bits);
                self.ashrc(x, 32 - bits)
            } else {
                self.andc(r0, ((1u64 << bits) - 1) as u32)
            };
            let z = self.c(0);
            let val = self.sel(ok, val, z);
            self.write32(&Dst::V(vdata), val);
            return Ok(());
        }
        match kind {
            BufKind::Load => {
                let oks: Vec<Value> = (0..count)
                    .map(|i| {
                        let b = self.c(4 * i as u32 + 4);
                        in_range(self, b)
                    })
                    .collect();
                let load_guard = self.land(act, oks[0]);
                let loaded = self.mem_ld_n(Some(load_guard), a, count as u32);
                let z = self.c(0);
                for i in 0..count {
                    let v = self.sel(oks[i as usize], loaded[i as usize], z);
                    self.write32(&Dst::V(vdata + i), v);
                }
                Ok(())
            }
            BufKind::Store => {
                let vals: Vec<Value> = (0..count).map(|i| self.vreg(vdata + i)).collect();
                let mut oks: Vec<Value> = (0..count)
                    .map(|i| {
                        let b = self.c(4 * i as u32 + 4);
                        in_range(self, b)
                    })
                    .collect();
                while oks.last().is_some_and(|&o| self.s.m.const_u64(o) == Some(0)) {
                    oks.pop();
                }
                let live = oks.len();
                if live == 0 {
                    return Ok(());
                }
                let live_vals = &vals[..live];
                if live == 1 || oks.iter().all(|&o| o == oks[0]) {
                    let c = self.land(act, oks[0]);
                    self.mem_st_n(Some(c), a, live_vals);
                } else if self.s.m.const_u64(oks[live - 1]) == Some(1) {
                    self.mem_st_n(Some(act), a, live_vals);
                } else {
                    // `oks[live - 1]` implies all earlier `oks[0..live - 1]` (monotonic `off + 4*(i+1)`),
                    // so resolve one memory handle for `act` and fast-path into a single coalesced store.
                    let a_al = self.andc(a, !3);
                    let last_ok = oks[live - 1];
                    let any_ok = self.land(act, oks[0]);
                    let any_ok = self.guard_part(Some(any_ok), a_al, 16);
                    self.with_mem_void(any_ok, &mut |lw, m| {
                        let from = lw.cur();
                        let fast = lw.block(None);
                        let slow = lw.block(None);
                        let join = lw.block(None);
                        lw.cond_br(last_ok, fast, slow);
                        lw.seal(fast);
                        lw.seal(slow);
                        lw.s.m.set_block(fast);
                        lw.s.raw_store(m, a_al, live_vals);
                        lw.s.m.br(join);
                        lw.s.m.set_block(slow);
                        for (i, &val) in live_vals[..live - 1].iter().enumerate() {
                            let at = lw.addc(a_al, 4 * i as u32);
                            let _ = lw.guarded(oks[i], &mut |lw| {
                                lw.s.raw_store(m, at, &[val]);
                                Ok(())
                            });
                        }
                        lw.s.m.br(join);
                        lw.ssa.seal_region_join(join, from, from, Vec::new());
                        lw.s.m.set_block(join);
                    });
                }
                Ok(())
            }
            BufKind::FormatLoad => {
                let mtbuf_fmt = (d.enc.name == "ENC_MTBUF").then_some(f("FORMAT") as u32);
                let single_comp = match d16_format {
                    Some((_, components, _)) => components == 1,
                    None => count == 1,
                };
                if single_comp {
                    let c1 = self.fmt_comp1(d3, mtbuf_fmt);
                    let rng = in_range(self, c1.desc.nb);
                    let ok = self.land(c1.desc.has, rng);
                    let ea = self.add(a, c1.off_bytes);
                    let eb = self.andc(ea, !3);
                    let ea3 = self.andc(ea, 3);
                    let ea3_8 = self.shlc(ea3, 3);
                    let s = self.or(ea3_8, c1.off_bits);
                    let c = self.land(act, ok);
                    let w = self.with_mem_raw_loads(Some(c), &[(eb, 0x3)]);
                    let lo = self.bin(BinOp::LShr, w[0], s);
                    let k32 = self.c(32);
                    let inv = self.sub(k32, s);
                    let inv = self.andc(inv, 31);
                    let hi = self.bin(BinOp::Shl, w[1], inv);
                    let x = self.or(lo, hi);
                    let sz = self.cmpc(Pred::Eq, s, 0);
                    let v_raw = self.sel(sz, w[0], x);
                    let vm = self.and(v_raw, c1.mu);
                    let v = self.sel(c1.big, v_raw, vm);
                    let dec = self.fmt_decode_val(
                        v,
                        &c1.desc,
                        c1.sh,
                        c1.norm_hi,
                        c1.norm_lo,
                        c1.w16,
                        c1.w32,
                        c1.half_shift,
                        c1.cge,
                        c1.dflt,
                    );
                    let s_val = self.sel(c1.s1, c1.one_val, dec);
                    let s_val = self.selc(c1.s0, 0, s_val);
                    let z = self.c(0);
                    if let Some((_, _, high)) = d16_format {
                        let cur0 = self.vreg(vdata);
                        let lo16 = self.andc(s_val, 0xFFFF);
                        let sel0 = self.andc(d3, 7);
                        let h16 = self.d16_fmt(s_val, sel0, c1.desc.info);
                        let h = self.sel(c1.desc.isint, lo16, h16);
                        if high {
                            let h = self.shlc(h, 16);
                            let h = self.sel(ok, h, z);
                            let l = self.andc(cur0, 0xFFFF);
                            let res = self.or(l, h);
                            self.write32(&Dst::V(vdata), res);
                        } else {
                            let res = self.sel(ok, h, z);
                            self.write32(&Dst::V(vdata), res);
                        }
                    } else {
                        let res = self.sel(ok, s_val, z);
                        self.write32(&Dst::V(vdata), res);
                    }
                    return Ok(());
                }
                let desc = self.fmt_desc(d3, mtbuf_fmt);
                let rng = in_range(self, desc.nb);
                let ok = self.land(desc.has, rng);
                let c = self.land(act, ok);
                let r = self.ld_raw_guarded(Some(c), a);
                let z = self.c(0);
                let num_comp = d16_format.map_or(count, |(_, components, _)| components);
                if num_comp < 4 {
                    let decode_sel = |lw: &mut Lw, comp: u64| -> Value {
                        let sel = lw.lshrc(d3, 3 * comp as u32);
                        let sel = lw.andc(sel, 7);
                        let k4 = lw.c(4);
                        let ci = lw.sub(sel, k4);
                        let ci = lw.andc(ci, 3);
                        let dec = lw.fmt_comp_dyn(&r, &desc, ci);
                        let one = lw.c(1);
                        let onef = lw.c(0x3F80_0000);
                        let o = lw.sel(desc.isint, one, onef);
                        let s1 = lw.cmpc(Pred::Eq, sel, 1);
                        let v = lw.sel(s1, o, dec);
                        let s0 = lw.cmpc(Pred::Eq, sel, 0);
                        lw.selc(s0, 0, v)
                    };
                    if let Some((_, components, _)) = d16_format {
                        let half = |lw: &mut Lw, comp: u64| -> Value {
                            let s = decode_sel(lw, comp);
                            let lo = lw.andc(s, 0xFFFF);
                            let sel = lw.lshrc(d3, 3 * comp as u32);
                            let sel = lw.andc(sel, 7);
                            let h = lw.d16_fmt(s, sel, desc.info);
                            lw.sel(desc.isint, lo, h)
                        };
                        for i in 0..count {
                            let lo = half(self, 2 * i);
                            let hi = if 2 * i + 1 < components { half(self, 2 * i + 1) } else { z };
                            let hi = self.shlc(hi, 16);
                            let v = self.or(lo, hi);
                            let v = self.sel(ok, v, z);
                            self.write32(&Dst::V(vdata + i), v);
                        }
                    } else {
                        for i in 0..count {
                            let s = decode_sel(self, i);
                            let v = self.sel(ok, s, z);
                            self.write32(&Dst::V(vdata + i), v);
                        }
                    }
                    return Ok(());
                }
                let c = [self.fmt_comp(&r, &desc, 0), self.fmt_comp(&r, &desc, 1), self.fmt_comp(&r, &desc, 2), self.fmt_comp(&r, &desc, 3)];
                if let Some((_, components, _)) = d16_format {
                    let half = |lw: &mut Lw, comp: u64| -> Value {
                        let sel = lw.lshrc(d3, 3 * comp as u32);
                        let sel = lw.andc(sel, 7);
                        let s = lw.dst_sel(&c, sel, desc.isint);
                        let lo = lw.andc(s, 0xFFFF);
                        let h = lw.d16_fmt(s, sel, desc.info);
                        lw.sel(desc.isint, lo, h)
                    };
                    for i in 0..count {
                        let lo = half(self, 2 * i);
                        let hi = if 2 * i + 1 < components { half(self, 2 * i + 1) } else { z };
                        let hi = self.shlc(hi, 16);
                        let v = self.or(lo, hi);
                        let v = self.sel(ok, v, z);
                        self.write32(&Dst::V(vdata + i), v);
                    }
                } else {
                    for i in 0..count {
                        let sel = self.lshrc(d3, 3 * i as u32);
                        let sel = self.andc(sel, 7);
                        let s = self.dst_sel(&c, sel, desc.isint);
                        let v = self.sel(ok, s, z);
                        self.write32(&Dst::V(vdata + i), v);
                    }
                }
                Ok(())
            }
            BufKind::FormatStore => {
                let mtbuf_fmt = (d.enc.name == "ENC_MTBUF").then_some(f("FORMAT") as u32);
                let desc = self.fmt_desc(d3, mtbuf_fmt);
                let info = desc.info;
                let nb = desc.nb;
                let rng = in_range(self, nb);
                let ok = self.land(desc.has, rng);
                let z = self.c(0);
                let vals: [Value; 4] = if let Some((_, components, high)) = d16_format {
                    let ty = self.lshrc(info, 3);
                    let ty = self.andc(ty, 7);
                    let mut out = [z; 4];
                    for (i, slot) in out.iter_mut().enumerate() {
                        if (i as u64) >= components {
                            continue;
                        }
                        let v = self.vreg(vdata + if high { 0 } else { i as u64 / 2 });
                        let hsh = if high || i & 1 != 0 { self.lshrc(v, 16) } else { v };
                        let h = self.andc(hsh, 0xFFFF);
                        let sx = self.sx16(h);
                        let fh = self.s.f16_to_f32(h);
                        let fb = self.bits(fh);
                        let t5 = self.cmpc(Pred::Eq, ty, 5);
                        let t4 = self.cmpc(Pred::Eq, ty, 4);
                        let x = self.sel(t5, sx, fb);
                        *slot = self.sel(t4, h, x);
                    }
                    out
                } else {
                    let mut out = [z; 4];
                    for (i, slot) in out.iter_mut().enumerate().take(count as usize) {
                        *slot = self.vreg(vdata + i as u64);
                    }
                    out
                };
                let c = self.land(act, ok);
                self.guarded(c, &mut |lw| {
                    let packed = lw.fmt_pack_fast(vals, &desc);
                    lw.st_bytes_format(a, packed, nb)
                })
            }
        }
    }

    // ------------------------------------------------------------ atomics

    /// A 32-bit atomic; returns the old value (valid in the guarded block it runs in).
    fn rmw32(&mut self, d: &Decoded, op: &str, at: At, v: Value, second_vgpr: u64) -> LResult<Value> {
        let direct = |lw: &mut Lw, o: AtomicOp, rm: RmwOp, val: Value| -> Value {
            match at {
                At::Mem(a) => {
                    lw.mraw_atomic(o, a, val)
                }
                At::Lds(i) => {
                    let g = lw.lds.expect("lds");
                    lw.s.gs_atomic(rm, g, i, val)
                }
            }
        };
        let z = self.c(0);
        Ok(match op {
            "add" | "add_u32" => direct(self, AtomicOp::Add, RmwOp::Add, v),
            // LDS: NVIDIA's Blackwell drivers refuse a pipeline (E_OUTOFMEMORY) with a group-shared
            // subtract or add of a negated value. The wave op is always 0; it hides the negation
            // from the driver
            "sub_u32" => {
                let n = self.sub(z, v);
                let o = self.s.wave_active_bit(z, WaveBit::Or);
                let n = self.or(n, o);
                direct(self, AtomicOp::Add, RmwOp::Add, n)
            }
            "sub" => {
                let n = self.sub(z, v);
                direct(self, AtomicOp::Add, RmwOp::Add, n)
            }
            "and" | "and_b32" => direct(self, AtomicOp::And, RmwOp::And, v),
            "or" | "or_b32" => direct(self, AtomicOp::Or, RmwOp::Or, v),
            "xor" | "xor_b32" => direct(self, AtomicOp::Xor, RmwOp::Xor, v),
            "swap" | "wrxchg_b32" => direct(self, AtomicOp::Exchange, RmwOp::Xchg, v),
            "umin" | "min_u32" => direct(self, AtomicOp::UMin, RmwOp::UMin, v),
            "umax" | "max_u32" => direct(self, AtomicOp::UMax, RmwOp::UMax, v),
            "smin" | "min_i32" => direct(self, AtomicOp::IMin, RmwOp::Min, v),
            "smax" | "max_i32" => direct(self, AtomicOp::IMax, RmwOp::Max, v),
            "cmpswap" | "cmpst_b32" => {
                let cmp = self.vreg(second_vgpr);
                self.cmpxchg(at, cmp, v)
            }
            "fcmpswap" | "cmpst_f32" => {
                let cmp = self.vreg(second_vgpr);
                self.fcas32(at, cmp, v)
            }
            "fmin" | "fmax" | "min_f32" | "max_f32" => {
                let min = op == "fmin" || op == "min_f32";
                match at {
                    At::Mem(a) => self.float_minmax_mem(min, a, v)?,
                    At::Lds(_) => self.cas(at, &mut |lw, c| {
                        let (x, y) = (lw.f(c), lw.f(v));
                        let r = if min { lw.fmin(x, y) } else { lw.fmax(x, y) };
                        lw.bits(r)
                    }),
                }
            }
            "rsub" | "rsub_u32" => self.cas(at, &mut |lw, c| lw.sub(v, c)),
            "inc" | "inc_u32" => self.cas(at, &mut |lw, c| {
                let ge = lw.cmp(Pred::UGe, c, v);
                let c1 = lw.addc(c, 1);
                lw.selc(ge, 0, c1)
            }),
            "dec" | "dec_u32" => self.cas(at, &mut |lw, c| {
                let z = lw.cmpc(Pred::Eq, c, 0);
                let gt = lw.cmp(Pred::UGt, c, v);
                let w = lw.lor(z, gt);
                let one = lw.c(1);
                let c1 = lw.sub(c, one);
                lw.sel(w, v, c1)
            }),
            "csub" => self.cas(at, &mut |lw, c| {
                let ge = lw.cmp(Pred::UGe, c, v);
                let s = lw.sub(c, v);
                let z = lw.c(0);
                lw.sel(ge, s, z)
            }),
            "add_f32" => self.cas(at, &mut |lw, c| {
                let (x, y) = (lw.f(c), lw.f(v));
                let r = lw.fadd(x, y);
                lw.bits(r)
            }),
            "mskor_b32" => {
                let bits = self.vreg(second_vgpr);
                self.cas(at, &mut |lw, c| {
                    let n = lw.not(v);
                    let x = lw.and(c, n);
                    lw.or(x, bits)
                })
            }
            _ => return err(d, "atomic"),
        })
    }

    fn cmpxchg(&mut self, at: At, cmp: Value, new: Value) -> Value {
        match at {
            At::Mem(a) => {
                self.mraw_cmpxchg(a, cmp, new)
            }
            At::Lds(i) => {
                let g = self.lds.expect("lds");
                self.s.gs_cmpxchg(g, i, cmp, new)
            }
        }
    }

    /// A compare-exchange loop (at most 4096 rounds) computing `new(old)`; returns the old value.
    fn cas(&mut self, at: At, new: &mut dyn FnMut(&mut Lw, Value) -> Value) -> Value {
        let init = match at {
            At::Mem(a) => self.mem_ld(a),
            At::Lds(i) => {
                let g = self.lds.expect("lds");
                self.s.gs_load(g, i)
            }
        };
        let pre = self.cur();
        let lp = self.block(Some(2));
        let ex = self.block(Some(1));
        self.br(lp);
        self.s.m.set_block(lp);
        let i32 = self.s.m.i32();
        let c = self.s.m.phi(i32);
        let i = self.s.m.phi(i32);
        self.s.m.add_incoming(c, init, pre);
        let z = self.c(0);
        self.s.m.add_incoming(i, z, pre);
        let n = new(self, c);
        let p = self.cmpxchg(at, c, n);
        let ok = self.cmp(Pred::Eq, p, c);
        let i1 = self.addc(i, 1);
        let out = self.cmpc(Pred::UGe, i1, 4096);
        let stop = self.lor(ok, out);
        let me = self.cur();
        self.s.m.add_incoming(c, p, me);
        self.s.m.add_incoming(i, i1, me);
        self.cond_br(stop, ex, lp);
        self.s.m.set_block(ex);
        p
    }

    /// Bitwise IEEE-754 f32 ordered equality: `-0.0 == +0.0`, `NaN != NaN` (denormals kept).
    pub(super) fn feq_bits32(&mut self, a: Value, b: Value) -> Value {
        let abs_a = self.andc(a, 0x7FFF_FFFF);
        let not_nan = self.cmpc(Pred::ULe, abs_a, 0x7F80_0000);
        let same = self.cmp(Pred::Eq, a, b);
        let both = self.or(a, b);
        let mag = self.andc(both, 0x7FFF_FFFF);
        let both_zero = self.cmpc(Pred::Eq, mag, 0);
        let eq = self.lor(same, both_zero);
        self.land(not_nan, eq)
    }

    /// Bitwise IEEE-754 f64 ordered equality in pure i64 ops (no DoubleExtensions needed).
    pub(super) fn feq_bits64(&mut self, a: Value, b: Value) -> Value {
        let mask = self.c64(0x7FFF_FFFF_FFFF_FFFF);
        let inf = self.c64(0x7FF0_0000_0000_0000);
        let z = self.c64(0);
        let abs_a = self.and(a, mask);
        let not_nan = self.cmp(Pred::ULe, abs_a, inf);
        let same = self.cmp(Pred::Eq, a, b);
        let both = self.or(a, b);
        let mag = self.and(both, mask);
        let both_zero = self.cmp(Pred::Eq, mag, z);
        let eq = self.lor(same, both_zero);
        self.land(not_nan, eq)
    }

    /// IEEE-754 32-bit float compare-exchange loop (at most 4096 rounds); returns the old value.
    fn fcas32(&mut self, at: At, cmp: Value, new: Value) -> Value {
        let z = self.c(0);
        let init = match at {
            At::Mem(a) => self.mraw_atomic(AtomicOp::Or, a, z),
            At::Lds(i) => {
                let g = self.lds.expect("lds");
                self.s.gs_atomic(RmwOp::Or, g, i, z)
            }
        };
        let pre = self.cur();
        let lp = self.block(Some(2));
        let try_cas = self.block(Some(1));
        let ex = self.block(Some(2));
        self.br(lp);
        self.s.m.set_block(lp);
        let i32 = self.s.m.i32();
        let c = self.s.m.phi(i32);
        let i = self.s.m.phi(i32);
        self.s.m.add_incoming(c, init, pre);
        self.s.m.add_incoming(i, z, pre);
        let eq = self.feq_bits32(c, cmp);
        let lp_end = self.cur();
        self.cond_br(eq, try_cas, ex);
        self.s.m.set_block(try_cas);
        let p = self.cmpxchg(at, c, new);
        let ok = self.cmp(Pred::Eq, p, c);
        let i1 = self.addc(i, 1);
        let out = self.cmpc(Pred::UGe, i1, 4096);
        let stop = self.lor(ok, out);
        let me = self.cur();
        self.s.m.add_incoming(c, p, me);
        self.s.m.add_incoming(i, i1, me);
        self.cond_br(stop, ex, lp);
        self.s.m.set_block(ex);
        let res = self.s.m.phi(i32);
        self.s.m.add_incoming(res, c, lp_end);
        self.s.m.add_incoming(res, p, me);
        res
    }

    /// IEEE-754 64-bit float compare-exchange loop (at most 4096 rounds); returns the old value.
    fn fcas64(&mut self, a: Value, cmp: Value, new: Value) -> Value {
        let z64 = self.c64(0);
        let init = self.mraw_atomic(AtomicOp::Or, a, z64);
        let pre = self.cur();
        let lp = self.block(Some(2));
        let try_cas = self.block(Some(1));
        let ex = self.block(Some(2));
        self.br(lp);
        self.s.m.set_block(lp);
        let i64t = self.i64();
        let i32 = self.s.m.i32();
        let c = self.s.m.phi(i64t);
        let i = self.s.m.phi(i32);
        self.s.m.add_incoming(c, init, pre);
        let z = self.c(0);
        self.s.m.add_incoming(i, z, pre);
        let eq = self.feq_bits64(c, cmp);
        let lp_end = self.cur();
        self.cond_br(eq, try_cas, ex);
        self.s.m.set_block(try_cas);
        let p = self.mraw_cmpxchg(a, c, new);
        let ok = self.cmp(Pred::Eq, p, c);
        let i1 = self.addc(i, 1);
        let out = self.cmpc(Pred::UGe, i1, 4096);
        let stop = self.lor(ok, out);
        let me = self.cur();
        self.s.m.add_incoming(c, p, me);
        self.s.m.add_incoming(i, i1, me);
        self.cond_br(stop, ex, lp);
        self.s.m.set_block(ex);
        let res = self.s.m.phi(i64t);
        self.s.m.add_incoming(res, c, lp_end);
        self.s.m.add_incoming(res, p, me);
        res
    }

    /// Float min / max on `mem` as one integer atomic (the recompiler's `float_minmax_mem`),
    /// using a single memory window / heap handle lookup across both sign paths.
    fn float_minmax_mem(&mut self, min: bool, a: Value, v: Value) -> LResult<Value> {
        let pos_max = self.c(0x7F80_0000);
        Ok(self.float_minmax_mem_ty(min, a, v, pos_max))
    }

    fn float_minmax_mem_ty(&mut self, min: bool, a: Value, v: Value, pos_max: Value) -> Value {
        let (pos, neg) = if min { (AtomicOp::IMin, AtomicOp::UMax) } else { (AtomicOp::IMax, AtomicOp::UMin) };
        let pp = self.cmp(Pred::ULe, v, pos_max);
        let ty = self.s.m.type_of(v);
        let prev = self.cur_mem_coherent;
        self.cur_mem_coherent = true;
        let out = self.with_atomic_mem(ty, a, &mut |lw, m| {
            let val = match lw.s.m.const_u64(pp) {
                Some(1) => lw.s.raw_atomic(m, pos, a, v),
                Some(0) => lw.s.raw_atomic(m, neg, a, v),
                _ => {
                    let from = lw.cur();
                    let pos_blk = lw.block(None);
                    let neg_blk = lw.block(None);
                    let join = lw.block(None);
                    lw.cond_br(pp, pos_blk, neg_blk);
                    lw.seal(pos_blk);
                    lw.seal(neg_blk);
                    lw.s.m.set_block(pos_blk);
                    let o_pos = lw.s.raw_atomic(m, pos, a, v);
                    let pos_end = lw.cur();
                    lw.s.m.br(join);
                    lw.s.m.set_block(neg_blk);
                    let o_neg = lw.s.raw_atomic(m, neg, a, v);
                    let neg_end = lw.cur();
                    lw.s.m.br(join);
                    lw.ssa.seal_region_join(join, from, from, Vec::new());
                    lw.s.m.set_block(join);
                    let phi = lw.s.m.phi(ty);
                    lw.s.m.add_incoming(phi, o_pos, pos_end);
                    lw.s.m.add_incoming(phi, o_neg, neg_end);
                    phi
                }
            };
            vec![val]
        });
        self.cur_mem_coherent = prev;
        out
    }

    pub fn tmp_var(&mut self) -> u32 {
        self.ntmp += 1;
        VAR_TMP + self.ntmp
    }

    /// 64-bit atomic at `a`; data at VGPRs `data`/+1, compare at `cmp`/+1; old → `dst` (GLC).
    #[allow(clippy::too_many_arguments)]
    fn atomic64(&mut self, d: &Decoded, op: &str, a: Value, data: u64, cmp: u64, glc: bool, dst: u64, active: Value) -> LResult<()> {
        let (lo, hi) = (self.vreg(data), self.vreg(data + 1));
        let (clo, chi) = (self.vreg(cmp), self.vreg(cmp + 1));
        let v = self.pack64(lo, hi);
        let cv = self.pack64(clo, chi);
        let ops = op.to_string();
        let mut failed = None;
        self.guarded(active, &mut |lw| {
            let z64 = lw.c64(0);
            let old = match ops.as_str() {
                "add" => lw.mraw_atomic(AtomicOp::Add, a, v),
                "sub" => {
                    let n = lw.sub(z64, v);
                    lw.mraw_atomic(AtomicOp::Add, a, n)
                }
                "and" => lw.mraw_atomic(AtomicOp::And, a, v),
                "or" => lw.mraw_atomic(AtomicOp::Or, a, v),
                "xor" => lw.mraw_atomic(AtomicOp::Xor, a, v),
                "swap" => lw.mraw_atomic(AtomicOp::Exchange, a, v),
                "umin" => lw.mraw_atomic(AtomicOp::UMin, a, v),
                "umax" => lw.mraw_atomic(AtomicOp::UMax, a, v),
                "smin" => lw.mraw_atomic(AtomicOp::IMin, a, v),
                "smax" => lw.mraw_atomic(AtomicOp::IMax, a, v),
                "cmpswap" => lw.mraw_cmpxchg(a, cv, v),
                "fcmpswap" => lw.fcas64(a, cv, v),
                "fmin" | "fmax" => {
                    let min = ops == "fmin";
                    let lim = lw.c64(0x7FF0_0000_0000_0000);
                    lw.float_minmax_mem_ty(min, a, v, lim)
                }
                "inc" | "dec" => {
                    let inc = ops == "inc";
                    let l0 = lw.mem_ld(a);
                    let a4 = lw.addc(a, 4);
                    let h0 = lw.mem_ld(a4);
                    let init = lw.pack64(l0, h0);
                    let pre = lw.cur();
                    let lp = lw.block(Some(2));
                    let ex = lw.block(Some(1));
                    lw.br(lp);
                    lw.s.m.set_block(lp);
                    let i64t = lw.i64();
                    let i32 = lw.s.m.i32();
                    let c = lw.s.m.phi(i64t);
                    let i = lw.s.m.phi(i32);
                    lw.s.m.add_incoming(c, init, pre);
                    let z = lw.c(0);
                    lw.s.m.add_incoming(i, z, pre);
                    let one = lw.c64(1);
                    let n = if inc {
                        let ge = lw.cmp(Pred::UGe, c, v);
                        let c1 = lw.add(c, one);
                        lw.sel(ge, z64, c1)
                    } else {
                        let cz = lw.cmp(Pred::Eq, c, z64);
                        let gt = lw.cmp(Pred::UGt, c, v);
                        let w = lw.lor(cz, gt);
                        let c1 = lw.sub(c, one);
                        lw.sel(w, v, c1)
                    };
                    let p = lw.mraw_cmpxchg(a, c, n);
                    let ok = lw.cmp(Pred::Eq, p, c);
                    let i1 = lw.addc(i, 1);
                    let out = lw.cmpc(Pred::UGe, i1, 4096);
                    let stop = lw.lor(ok, out);
                    let me = lw.cur();
                    lw.s.m.add_incoming(c, p, me);
                    lw.s.m.add_incoming(i, i1, me);
                    lw.cond_br(stop, ex, lp);
                    lw.s.m.set_block(ex);
                    p
                }
                _ => {
                    failed = Some("atomic 64");
                    return Ok(());
                }
            };
            if glc {
                let (l, h) = lw.unpack64(old);
                lw.vset(dst, l);
                lw.vset(dst + 1, h);
            }
            Ok(())
        })?;
        if let Some(why) = failed {
            return err(d, why);
        }
        Ok(())
    }

    fn buffer_atomic(&mut self, d: &Decoded, name: &str) -> LResult<()> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let op = name.trim_start_matches("buffer_atomic_");
        let (vdata, vaddr, srsrc) = (f("VDATA"), f("VADDR"), Self::field(d, "SRSRC"));
        let soff_code = f("SOFFSET");
        let soff = self.code32(soff_code, None, false).ok_or_else(|| format!("{}: op", rdna2::format(d)))?;
        let srsrc_mask = super::lower::sgpr_range_mask(srsrc, 4)
            | match soff_code {
                0..=124 | 126 | 127 => 1u128 << soff_code,
                251 => 3u128 << 106,
                252 => 3u128 << 126,
                253 => 1u128 << 125,
                235..=239 | 249 | 250 | 254 => u128::MAX,
                _ => 0,
            };
        let (offen, idxen) = (f("OFFEN") != 0, f("IDXEN") != 0);
        let (d0, d1, d2) = (self.sreg(srsrc), self.sreg(srsrc + 1), self.sreg(srsrc + 2));
        let d3 = self.sreg(srsrc + 3);
        // ADD_TID_ENABLE (V# word 3 bit 23) without IDXEN: the lane is the index (matching HLSL backend).
        let index = if idxen {
            self.vreg(vaddr)
        } else {
            let t = self.lshrc(d3, 23);
            let t = self.andc(t, 1);
            let on = self.cmpc(Pred::Ne, t, 0);
            let z = self.c(0);
            let lane = self.add_tid_lane.unwrap_or(self.lane);
            self.sel(on, lane, z)
        };
        let voff = if offen { self.vreg(vaddr + idxen as u64) } else { self.c(0) };
        let x2 = op.ends_with("_x2");
        let op = op.trim_end_matches("_x2");
        let bytes = if x2 { 8 } else { 4 };
        let stride = self.lshrc(d1, 16);
        let stride = self.andc(stride, 0x3FFF);
        let imm_off = f("OFFSET") as u32;
        let off = self.addc(voff, imm_off);
        let off_no_wrap = if imm_off != 0 { Some(self.cmp(Pred::UGe, off, voff)) } else { None };
        let a = self.add(d0, soff);
        let a = self.add(a, off);
        let si = self.mul(stride, index);
        let a = self.add(a, si);
        self.buffer_window_bounded(
            d0,
            d1,
            d2,
            stride,
            soff,
            voff,
            imm_off,
            index,
            offen,
            srsrc_mask,
            true,
        );
        let a = self.andc(a, !(bytes - 1));
        let szero = self.cmpc(Pred::Eq, stride, 0);
        let e = self.addc(off, bytes);
        let e_no_wrap = self.cmp(Pred::UGe, e, off);
        let in_bounds = self.cmp(Pred::ULe, e, d2);
        let r1 = self.land(e_no_wrap, in_bounds);
        let r1 = match off_no_wrap {
            Some(nw) => self.land(nw, r1),
            None => r1,
        };
        let r2 = self.cmp(Pred::ULt, index, d2);
        let ok = self.sel(szero, r1, r2);
        let act = self.act();
        let active = self.land(act, ok);
        if x2 {
            return self.atomic64(d, op, a, vdata, vdata + 2, f("GLC") == 1, vdata, active);
        }
        let v = self.vreg(vdata);
        let glc = f("GLC") == 1;
        let ops = op.to_string();
        let tmp = self.tmp_var();
        let z = self.c(0);
        self.wr(tmp, z);
        let mut e = None;
        self.guarded(active, &mut |lw| {
            match lw.rmw32(d, &ops, At::Mem(a), v, vdata + 1) {
                Ok(o) => lw.wr(tmp, o),
                Err(x) => e = Some(x),
            }
            Ok(())
        })?;
        if let Some(x) = e {
            return Err(x);
        }
        if glc {
            // select(act, select(ok, old, 0), v)
            let old = self.rd(tmp);
            let z = self.c(0);
            let r = self.sel(ok, old, z);
            let r = self.sel(act, r, v);
            self.vset(vdata, r);
        }
        Ok(())
    }

    // ------------------------------------------------------------ FLAT / global

    fn flat_base(&mut self, d: &Decoded, write: bool) -> (Value, bool) {
        let global = d.enc.name == "ENC_FLAT_GLBL";
        let addr = self.vreg(Self::fv(d, "ADDR"));
        let saddr = Self::fv(d, "SADDR");
        self.flat_window(d, write);
        let base = if global && saddr != 0x7D && saddr != 0x7F {
            let s = self.sreg(saddr);
            self.add(s, addr)
        } else {
            addr
        };
        let raw = Self::fv(d, "OFFSET") as u32;
        let off = if global { (((raw << 20) as i32) >> 20) as u32 } else { raw };
        (self.addc(base, off), global)
    }

    pub fn flat(&mut self, d: &Decoded, name: &str) -> LResult<()> {
        let op = name.trim_start_matches("global_").trim_start_matches("flat_").trim_start_matches("scratch_");
        if d.enc.name == "ENC_FLAT_SCRATCH" {
            return self.scratch(d, op);
        }
        if let Some(a) = op.strip_prefix("atomic_") {
            return self.flat_atomic(d, a);
        }
        let act = self.act();
        if let Some((n, signed, store, half)) = flat_small(op) {
            let (a, _) = self.flat_base(d, store);
            if store {
                let v = self.vreg(Self::fv(d, "DATA"));
                let data = self.d16_data(v, half);
                let z = self.c(0);
                let nv = self.c(n);
                return self.guarded(act, &mut |lw| lw.st_bytes(a, [data, z, z, z], nv));
            }
            let vd = Self::fv(d, "VDST");
            let v = self.vreg(vd);
            let r0 = self.ld_raw_u32_guarded(Some(act), a);
            let nv = self.d16_merge(v, r0, n, signed, half);
            self.write32(&Dst::V(vd), nv);
            return Ok(());
        }
        let (store, count) = match op {
            "load_dword" | "load_dword_addtid" => (false, 1),
            "load_dwordx2" => (false, 2),
            "load_dwordx3" => (false, 3),
            "load_dwordx4" => (false, 4),
            "store_dword" | "store_dword_addtid" => (true, 1),
            "store_dwordx2" => (true, 2),
            "store_dwordx3" => (true, 3),
            "store_dwordx4" => (true, 4),
            _ => return err(d, "FLAT"),
        };
        let a = if op.ends_with("_addtid") {
            self.addtid_window(d, store);
            let saddr = Self::fv(d, "SADDR");
            let lane = self.add_tid_lane.unwrap_or(self.lane);
            let l4 = self.shlc(lane, 2);
            let base = match saddr {
                0x7D | 0x7F => l4,
                _ => {
                    let s = self.sreg(saddr);
                    self.add(s, l4)
                }
            };
            let raw = Self::fv(d, "OFFSET") as u32;
            let off = if d.enc.name == "ENC_FLAT_GLBL" { (((raw << 20) as i32) >> 20) as u32 } else { raw };
            self.addc(base, off)
        } else {
            self.flat_base(d, store).0
        };
        if store {
            let vals: Vec<Value> = (0..count).map(|i| self.vreg(Self::fv(d, "DATA") + i)).collect();
            self.mem_st_n(Some(act), a, &vals);
            Ok(())
        } else {
            let vd = Self::fv(d, "VDST");
            let loaded = self.mem_ld_n(Some(act), a, count as u32);
            // (constant data in the code)
            let loaded = if self.rodata.is_empty() {
                loaded
            } else {
                let a = self.andc(a, !3);
                self.rodata_loads(a, loaded)
            };
            for i in 0..count {
                self.write32(&Dst::V(vd + i), loaded[i as usize]);
            }
            Ok(())
        }
    }

    fn flat_atomic(&mut self, d: &Decoded, op: &str) -> LResult<()> {
        let (a, _) = self.flat_base(d, true);
        let x2 = op.ends_with("_x2");
        let op = op.trim_end_matches("_x2");
        let a = self.andc(a, if x2 { !7 } else { !3 });
        let act = self.act();
        let glc = Self::fv(d, "GLC") == 1;
        let data = Self::fv(d, "DATA");
        if x2 {
            return self.atomic64(d, op, a, data, data + 2, glc, Self::fv(d, "VDST"), act);
        }
        let v = self.vreg(data);
        let vd = Self::fv(d, "VDST");
        let ops = op.to_string();
        let mut e = None;
        self.guarded(act, &mut |lw| {
            match lw.rmw32(d, &ops, At::Mem(a), v, data + 1) {
                Ok(o) => {
                    if glc {
                        lw.vset(vd, o);
                    }
                }
                Err(x) => e = Some(x),
            }
            Ok(())
        })?;
        match e {
            Some(x) => Err(x),
            None => Ok(()),
        }
    }

    // ------------------------------------------------------------ LDS / DS

    /// LDS dword index of byte address `at` (`(at >> 2) & 8191`, below the exchange words
    /// in the split form).
    fn lds_index(&mut self, at: Value) -> Value {
        let i = self.lshrc(at, 2);
        let i = self.andc(i, 8191);
        if self.lds_top < 8191 {
            let k = self.c(self.lds_top);
            self.umin(i, k)
        } else {
            i
        }
    }
    fn lds_ld(&mut self, at: Value) -> Value {
        let i = self.lds_index(at);
        let g = self.lds.expect("lds");
        self.s.gs_load(g, i)
    }
    fn lds_st(&mut self, at: Value, v: Value) {
        self.geom_note_store(at);
        let i = self.lds_index(at);
        let g = self.lds.expect("lds");
        self.s.gs_store(g, i, v);
    }

    pub fn ds(&mut self, d: &Decoded, name: &str) -> LResult<()> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let (o0, o1) = (f("OFFSET0"), f("OFFSET1"));
        let off16 = (o0 | o1 << 8) as u32;
        match name {
            "ds_swizzle_b32" => {
                let a = self.vreg(f("ADDR"));
                let l = self.swizzle_lane(off16 as u64);
                let (el, eh) = self.exec_mask();
                let v = if self.is_pixel() && (0x8000..0xc000).contains(&off16) {
                    self.read_quad_permutation(a, off16 & 0xff)
                } else {
                    self.read_lane_half(a, l)
                };
                let on = self.lanebit_at(el, eh, l);
                let z = self.c(0);
                let t = self.sel(on, v, z);
                self.write32(&Dst::V(f("VDST")), t);
                return Ok(());
            }
            "ds_bpermute_b32" => {
                let (a, v) = (self.vreg(f("ADDR")), self.vreg(f("DATA0")));
                let m = if self.wave64 { 63 } else { 31 };
                let (el, eh) = self.exec_mask();
                let x = self.addc(a, off16);
                let x = self.lshrc(x, 2);
                let l = self.andc(x, m);
                let r = self.read_lane_any(v, l);
                let on = self.lanebit_at(el, eh, l);
                let z = self.c(0);
                let t = self.sel(on, r, z);
                self.write32(&Dst::V(f("VDST")), t);
                return Ok(());
            }
            _ => {}
        }
        if self.gfx.is_some() || self.direct_mesh.is_some() {
            return err(d, "LDS outside compute");
        }
        if f("GDS") != 0 {
            return err(d, "GDS");
        }
        self.lds_in_order(name)?;
        let act = self.act();
        if matches!(name, "ds_write_addtid_b32" | "ds_read_addtid_b32") {
            let m0 = self.sreg(124);
            let base = self.andc(m0, 0xFFFF);
            let base = self.addc(base, off16);
            let lane = self.lane;
            let l4 = self.shlc(lane, 2);
            let at = self.add(base, l4);
            if name == "ds_write_addtid_b32" {
                let src = self.vreg(f("DATA0"));
                return self.guarded(act, &mut |lw| {
                    lw.lds_st(at, src);
                    Ok(())
                });
            }
            let vd = f("VDST");
            return self.guarded(act, &mut |lw| {
                let v = lw.lds_ld(at);
                lw.vset(vd, v);
                Ok(())
            });
        }
        let a = self.vreg(f("ADDR"));
        if let Some((bits, signed, write, half)) = ds_d16(name) {
            let at = self.addc(a, off16);
            let sh = self.andc(at, 3);
            let sh = self.shlc(sh, 3);
            let mask = ((1u64 << bits) - 1) as u32;
            if write {
                let v = self.vreg(f("DATA0"));
                let v = self.d16_data(v, half);
                return self.guarded(act, &mut |lw| lw.lds_bits_store(at, sh, mask, v));
            }
            let vd = f("VDST");
            let v = self.vreg(vd);
            return self.guarded(act, &mut |lw| {
                let w = lw.lds_ld(at);
                let raw = lw.bin(BinOp::LShr, w, sh);
                let nv = lw.d16_merge(v, raw, bits / 8, signed, half);
                lw.vset(vd, nv);
                Ok(())
            });
        }
        let small = match name {
            "ds_write_b8" => Some((8u32, false, true)),
            "ds_write_b16" => Some((16, false, true)),
            "ds_read_u8" => Some((8, false, false)),
            "ds_read_i8" => Some((8, true, false)),
            "ds_read_u16" => Some((16, false, false)),
            "ds_read_i16" => Some((16, true, false)),
            _ => None,
        };
        if let Some((bits, signed, write)) = small {
            let at = self.addc(a, off16);
            let sh = self.andc(at, 3);
            let sh = self.shlc(sh, 3);
            let mask = ((1u64 << bits) - 1) as u32;
            if write {
                let v = self.vreg(f("DATA0"));
                return self.guarded(act, &mut |lw| lw.lds_bits_store(at, sh, mask, v));
            }
            let vd = f("VDST");
            return self.guarded(act, &mut |lw| {
                let w = lw.lds_ld(at);
                let x = lw.bin(BinOp::LShr, w, sh);
                let x = lw.andc(x, mask);
                let val = if signed {
                    let y = lw.shlc(x, 32 - bits);
                    lw.ashrc(y, 32 - bits)
                } else {
                    x
                };
                lw.vset(vd, val);
                Ok(())
            });
        }
        let rw = match name {
            "ds_read_b32" => Some((false, 1, 1, false)),
            "ds_read_b64" => Some((false, 2, 1, false)),
            "ds_read_b96" => Some((false, 3, 1, false)),
            "ds_read_b128" => Some((false, 4, 1, false)),
            "ds_write_b32" => Some((true, 1, 1, false)),
            "ds_write_b64" => Some((true, 2, 1, false)),
            "ds_write_b96" => Some((true, 3, 1, false)),
            "ds_write_b128" => Some((true, 4, 1, false)),
            "ds_read2_b32" => Some((false, 1, 4, true)),
            "ds_read2_b64" => Some((false, 2, 8, true)),
            "ds_read2st64_b32" => Some((false, 1, 256, true)),
            "ds_read2st64_b64" => Some((false, 2, 512, true)),
            "ds_write2_b32" => Some((true, 1, 4, true)),
            "ds_write2_b64" => Some((true, 2, 8, true)),
            "ds_write2st64_b32" => Some((true, 1, 256, true)),
            "ds_write2st64_b64" => Some((true, 2, 512, true)),
            _ => None,
        };
        if let Some((write, n, stride, two)) = rw {
            let addrs: Vec<Value> = if two {
                vec![self.addc(a, (o0 * stride) as u32), self.addc(a, (o1 * stride) as u32)]
            } else {
                vec![self.addc(a, off16)]
            };
            let (vd, d0, d1) = (f("VDST"), f("DATA0"), f("DATA1"));
            let srcs: Vec<Vec<Value>> = if write {
                (0..addrs.len()).map(|e| (0..n).map(|k| self.vreg(if e == 0 { d0 } else { d1 } + k)).collect()).collect()
            } else {
                Vec::new()
            };
            return self.guarded(act, &mut |lw| {
                for (e, &at) in addrs.iter().enumerate() {
                    for k in 0..n {
                        let slot = lw.addc(at, 4 * k as u32);
                        if write {
                            lw.lds_st(slot, srcs[e][k as usize]);
                        } else {
                            let v = lw.lds_ld(slot);
                            lw.vset(vd + e as u64 * n + k, v);
                        }
                    }
                }
                Ok(())
            });
        }
        let (op, rtn) = match name.strip_prefix("ds_") {
            Some(r) if r.contains("_rtn_") => (r.replacen("_rtn", "", 1), true),
            Some(r) => (r.to_string(), false),
            None => return err(d, "DS"),
        };
        if op == "wrxchg2_b32" || op == "wrxchg2st64_b32" {
            let stride = if op == "wrxchg2_b32" { 4 } else { 256 };
            let (a0, a1) = (self.addc(a, (o0 * stride) as u32), self.addc(a, (o1 * stride) as u32));
            let (v0, v1) = (self.vreg(f("DATA0")), self.vreg(f("DATA1")));
            let vd = f("VDST");
            return self.guarded(act, &mut |lw| {
                let g = lw.lds.expect("lds");
                let i0 = lw.lds_index(a0);
                let r0 = lw.s.gs_atomic(RmwOp::Xchg, g, i0, v0);
                let i1 = lw.lds_index(a1);
                let r1 = lw.s.gs_atomic(RmwOp::Xchg, g, i1, v1);
                if rtn {
                    lw.vset(vd, r0);
                    lw.vset(vd + 1, r1);
                }
                Ok(())
            });
        }
        let (d0, d1) = (f("DATA0"), f("DATA1"));
        let (v, second_vgpr) = if op.starts_with("cmpst_") { (self.vreg(d1), d0) } else { (self.vreg(d0), d1) };
        let at = self.addc(a, off16);
        let vd = f("VDST");
        let mut e = None;
        self.guarded(act, &mut |lw| {
            let i = lw.lds_index(at);
            match lw.rmw32(d, &op, At::Lds(i), v, second_vgpr) {
                Ok(o) => {
                    if rtn {
                        lw.vset(vd, o);
                    }
                }
                Err(x) => e = Some(x),
            }
            Ok(())
        })?;
        match e {
            Some(x) => Err(x),
            None => Ok(()),
        }
    }

    /// `InterlockedAnd(slot, ~(mask << sh)); InterlockedOr(slot, (v & mask) << sh)`
    fn lds_bits_store(&mut self, at: Value, sh: Value, mask: u32, v: Value) -> LResult<()> {
        let g = self.lds.expect("lds");
        let i = self.lds_index(at);
        let k = self.c(mask);
        let m = self.bin(BinOp::Shl, k, sh);
        let nm = self.not(m);
        self.s.gs_atomic(RmwOp::And, g, i, nm);
        let vm = self.andc(v, mask);
        let vs = self.bin(BinOp::Shl, vm, sh);
        self.s.gs_atomic(RmwOp::Or, g, i, vs);
        Ok(())
    }

    /// `ds_swizzle_b32`'s source lane of this lane (`emit::swizzle_lane`; the upper
    /// 32 lanes of a wave64 swizzle among themselves).
    fn swizzle_lane(&mut self, offset: u64) -> Value {
        let l = self.lane;
        if offset >= 0xC000 {
            // a permutation table: select chain over the 32 lanes
            let mut v = self.c(0);
            let l31 = self.andc(l, 0x1F);
            for i in 0..32u32 {
                let src = crate::gpu::recomp::emit::swizzle_lane(offset, i);
                let is = self.cmpc(Pred::Eq, l31, i);
                let k = self.c(src);
                v = self.sel(is, k, v);
            }
            let up = self.andc(l, 0x20);
            return self.or(up, v);
        }
        if offset & 0x8000 != 0 {
            let a = self.andc(l, !3);
            let q = self.andc(l, 3);
            let sh = self.shlc(q, 1);
            let k = self.c(offset as u32);
            let s = self.bin(BinOp::LShr, k, sh);
            let s = self.andc(s, 3);
            return self.or(a, s);
        }
        let (and, or, xor) = ((offset & 0x1F) as u32, ((offset >> 5) & 0x1F) as u32, ((offset >> 10) & 0x1F) as u32);
        let up = self.andc(l, 0x20);
        let x = self.andc(l, 0x1F);
        let x = self.andc(x, and);
        let x = self.orc(x, or);
        let k = self.c(xor);
        let x = self.xor(x, k);
        self.or(up, x)
    }

    // ------------------------------------------------------------ scratch

    /// The lane's private memory (`ucl_scratch`, 1024 dwords), allocated in the entry block.
    fn scratch_ptr(&mut self, i: Value) -> Value {
        let arr = match self.scratch {
            Some(a) => a,
            None => {
                let cur = self.cur();
                self.s.m.set_block(self.init.entry);
                let i32 = self.s.m.i32();
                let t = self.s.m.array(1024, i32);
                let a = self.s.m.alloca(t, 4);
                self.s.m.set_block(cur);
                self.scratch = Some(a);
                a
            }
        };
        let z = self.c(0);
        self.s.m.gep(arr, &[z, i])
    }
    fn scr_slot(&mut self, a: Value) -> Value {
        let b = self.lshrc(a, 2);
        self.andc(b, 1023)
    }
    fn scr_ld(&mut self, a: Value) -> Value {
        let b = self.scr_slot(a);
        let s = self.andc(a, 3);
        let s = self.shlc(s, 3);
        let p = self.scratch_ptr(b);
        let lo = self.s.m.load(p, 4);
        let b1 = self.addc(b, 1);
        let b1 = self.andc(b1, 1023);
        let p1 = self.scratch_ptr(b1);
        let hi = self.s.m.load(p1, 4);
        let x = self.bin(BinOp::LShr, lo, s);
        let k32 = self.c(32);
        let inv = self.sub(k32, s);
        let inv = self.andc(inv, 31);
        let y = self.bin(BinOp::Shl, hi, inv);
        let xy = self.or(x, y);
        let sz = self.cmpc(Pred::Eq, s, 0);
        self.sel(sz, lo, xy)
    }
    fn scr_st(&mut self, a: Value, v: Value, n: u32) -> LResult<()> {
        let b = self.scr_slot(a);
        let s = self.andc(a, 3);
        let s = self.shlc(s, 3);
        let m = if n >= 4 { self.c(u32::MAX) } else { self.c((1u32 << (8 * n)) - 1) };
        let p = self.scratch_ptr(b);
        let old = self.s.m.load(p, 4);
        let ms = self.bin(BinOp::Shl, m, s);
        let nm = self.not(ms);
        let keep = self.and(old, nm);
        let vm = self.and(v, m);
        let vs = self.bin(BinOp::Shl, vm, s);
        let nv = self.or(keep, vs);
        self.s.m.store(p, nv, 4);
        let snz = self.cmpc(Pred::Ne, s, 0);
        let top = self.addc(s, 8 * n);
        let over = self.cmpc(Pred::UGt, top, 32);
        let spill = self.land(snz, over);
        self.guarded(spill, &mut |lw| {
            let b2 = lw.addc(b, 1);
            let b2 = lw.andc(b2, 1023);
            let p2 = lw.scratch_ptr(b2);
            let old = lw.s.m.load(p2, 4);
            let k32 = lw.c(32);
            let inv = lw.sub(k32, s);
            let inv = lw.andc(inv, 31);
            let m2 = lw.bin(BinOp::LShr, m, inv);
            let nm2 = lw.not(m2);
            let keep = lw.and(old, nm2);
            let vm = lw.and(v, m);
            let v2 = lw.bin(BinOp::LShr, vm, inv);
            let nv = lw.or(keep, v2);
            lw.s.m.store(p2, nv, 4);
            Ok(())
        })
    }

    fn scratch(&mut self, d: &Decoded, op: &str) -> LResult<()> {
        let saddr = Self::fv(d, "SADDR");
        let base = if saddr != 0x7D && saddr != 0x7F { self.sreg(saddr) } else { self.vreg(Self::fv(d, "ADDR")) };
        let raw = Self::fv(d, "OFFSET") as u32;
        let off = (((raw << 20) as i32) >> 20) as u32;
        let a = self.addc(base, off);
        let act = self.act();
        if let Some((n, signed, store, half)) = flat_small(op) {
            if store {
                let v = self.vreg(Self::fv(d, "DATA"));
                let data = self.d16_data(v, half);
                return self.guarded(act, &mut |lw| lw.scr_st(a, data, n));
            }
            let vd = Self::fv(d, "VDST");
            let v = self.vreg(vd);
            return self.guarded(act, &mut |lw| {
                let raw = lw.scr_ld(a);
                let nv = lw.d16_merge(v, raw, n, signed, half);
                lw.vset(vd, nv);
                Ok(())
            });
        }
        let (store, count) = match op {
            "load_dword" => (false, 1),
            "load_dwordx2" => (false, 2),
            "load_dwordx3" => (false, 3),
            "load_dwordx4" => (false, 4),
            "store_dword" => (true, 1),
            "store_dwordx2" => (true, 2),
            "store_dwordx3" => (true, 3),
            "store_dwordx4" => (true, 4),
            _ => return err(d, "SCRATCH"),
        };
        let vals: Vec<Value> = if store { (0..count).map(|i| self.vreg(Self::fv(d, "DATA") + i)).collect() } else { Vec::new() };
        let vd = Self::fv(d, "VDST");
        self.guarded(act, &mut |lw| {
            for i in 0..count {
                let at = lw.addc(a, 4 * i as u32);
                let slot = lw.scr_slot(at);
                let p = lw.scratch_ptr(slot);
                if store {
                    lw.s.m.store(p, vals[i as usize], 4);
                } else {
                    let v = lw.s.m.load(p, 4);
                    lw.vset(vd + i, v);
                }
            }
            Ok(())
        })
    }

    // ------------------------------------------------------------ exports

    /// Mesh mode `s_sendmsg`: GS_ALLOC_REQ (M0 = primitives << 12 | vertices) into the
    /// record header once per threadgroup by thread `slot == 0`.
    pub fn mesh_sendmsg(&mut self, d: &Decoded) -> LResult<()> {
        if Self::fv(d, "SIMM16") & 0xF != 9 {
            return Ok(());
        }
        let m0 = self.sreg(124);
        let (slot, rec) = {
            let m = self.mesh.as_ref().expect("mesh");
            (m.slot, m.rec)
        };
        let res = self.res.expect("res");
        let first = self.cmpc(Pred::Eq, slot, 0);
        let cond = match self.block_guard {
            Some(g) => self.land(g, first),
            None => first,
        };
        let prev_guard = self.block_guard.take();
        let r = self.guarded(cond, &mut |lw| {
            let v = lw.andc(m0, 0x3FF);
            let p = lw.lshrc(m0, 12);
            let p = lw.andc(p, 0x7FF);
            let a = lw.shlc(rec, 2);
            lw.s.raw_store(res, a, &[v, p]);
            Ok(())
        });
        self.block_guard = prev_guard;
        r
    }

    /// Mesh mode exports: position / params into this thread's vertex slot, `prim` into its
    /// primitive slot. Keeps 1-dword per-component `rawBufferStore`s (`MESH_HEADER = 2` leaves
    /// vertex/primitive offsets 8-byte aligned, where multi-dword `rawBufferStore(..., align=4)`
    /// coalescing caused corrupted geometry on some GPU drivers).
    fn mesh_export(&mut self, d: &Decoded, en: u64, tgt: u64, compr: bool, srcs: &[Value]) -> LResult<()> {
        let comp = |lw: &mut Lw, c: usize| -> Value {
            if compr {
                let r = srcs[c / 2];
                if c % 2 == 0 {
                    lw.andc(r, 0xFFFF)
                } else {
                    lw.lshrc(r, 16)
                }
            } else {
                srcs[c]
            }
        };
        let enabled = |c: usize| if compr { en >> (c / 2 * 2) & 3 != 0 } else { en >> c & 1 == 1 };
        let (vtx, prm, vok, pok) = {
            let m = self.mesh.as_ref().expect("mesh");
            (m.vtx, m.prm, m.vok, m.pok)
        };
        // (dword index in res, value)
        let mut st: Vec<(Value, Value)> = Vec::new();
        match tgt {
            12 => {
                for c in 0..4 {
                    if enabled(c) {
                        let at = self.addc(vtx, c as u32);
                        let v = comp(self, c);
                        st.push((at, v));
                    }
                }
            }
            13..=15 => {
                let (outputs, clip_base) = {
                    let m = self.mesh.as_ref().expect("mesh");
                    (m.outputs.clone(), m.pos_clip_base)
                };
                for (j, comp_idx, chan) in crate::gpu::recomp::pos_clip_exports(&outputs, clip_base, tgt) {
                    if enabled(chan) {
                        let a = self.addc(vtx, (4 * (j + 1) + comp_idx) as u32);
                        let v = comp(self, chan);
                        st.push((a, v));
                    }
                }
            }
            9 => {}
            32..=63 => {
                let k = (tgt - 32) as usize;
                let (outputs, param_table) = {
                    let m = self.mesh.as_ref().expect("mesh");
                    (m.outputs.clone(), m.params.clone())
                };
                let params = crate::gpu::recomp::ranked(&outputs, true);
                if let Some(param) = crate::gpu::recomp::output_param(&outputs, param_table.as_deref(), k) {
                    match param.packing {
                        crate::gpu::recomp::ParamPacking::PackedF16 => {
                            for (reg, dword_base) in
                                std::iter::once((param.register, 0usize)).chain(param.hi_register.map(|hi| (hi, 2usize)))
                            {
                                for j in crate::gpu::recomp::elements_at(&outputs, true, reg) {
                                    let e = params[j];
                                    let start = crate::gpu::recomp::output_comp_start(e);
                                    let n = crate::gpu::recomp::output_comp_count(e);
                                    for comp_idx in 0..n {
                                        let chan = start + comp_idx;
                                        if chan >= 4 {
                                            continue;
                                        }
                                        let dword = dword_base + chan / 2;
                                        if en >> dword & 1 == 0 {
                                            continue;
                                        }
                                        let r = srcs[dword];
                                        let raw16 = if chan % 2 == 0 {
                                            self.andc(r, 0xFFFF)
                                        } else {
                                            self.lshrc(r, 16)
                                        };
                                        let f = self.s.f16_to_f32(raw16);
                                        let v = self.bits(f);
                                        let a = self.addc(vtx, (4 * (j + 1) + comp_idx) as u32);
                                        st.push((a, v));
                                    }
                                }
                            }
                        }
                        crate::gpu::recomp::ParamPacking::UnpackedF16 => {
                            for j in crate::gpu::recomp::elements_at(&outputs, true, param.register) {
                                let e = params[j];
                                let start = crate::gpu::recomp::output_comp_start(e);
                                let n = crate::gpu::recomp::output_comp_count(e);
                                for comp_idx in 0..n {
                                    let chan = start + comp_idx;
                                    if chan < 4 && enabled(chan) {
                                        let raw = comp(self, chan);
                                        let raw16 = self.andc(raw, 0xFFFF);
                                        let f = self.s.f16_to_f32(raw16);
                                        let v = self.bits(f);
                                        let a = self.addc(vtx, (4 * (j + 1) + comp_idx) as u32);
                                        st.push((a, v));
                                    }
                                }
                            }
                        }
                        crate::gpu::recomp::ParamPacking::Raw32 => {
                            for j in crate::gpu::recomp::elements_at(&outputs, true, param.register) {
                                let e = params[j];
                                let start = crate::gpu::recomp::output_comp_start(e);
                                let n = crate::gpu::recomp::output_comp_count(e);
                                for comp_idx in 0..n {
                                    let chan = start + comp_idx;
                                    if chan < 4 && enabled(chan) {
                                        let raw = comp(self, chan);
                                        let v = match (e.component_type, compr) {
                                            (3 | 6, true) => {
                                                let f = self.s.f16_to_f32(raw);
                                                self.bits(f)
                                            }
                                            (2 | 5, true) => self.sx16(raw),
                                            _ => raw,
                                        };
                                        let a = self.addc(vtx, (4 * (j + 1) + comp_idx) as u32);
                                        st.push((a, v));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            20 => st.push((prm, srcs[0])),
            _ => return err(d, "export target"),
        }
        if st.is_empty() {
            return Ok(());
        }
        let res = self.res.expect("res");
        let act = self.act();
        // (only into this thread's own slot of the record: `MeshCtx::vok` / `pok`)
        let act = self.land(act, if tgt == 20 { pok } else { vok });
        self.guarded(act, &mut |lw| {
            for &(at, v) in &st {
                let off = lw.shlc(at, 2);
                lw.s.raw_store(res, off, &[v]);
            }
            Ok(())
        })
    }

    pub fn export(&mut self, d: &Decoded) -> LResult<()> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let (en, tgt, compr) = (f("EN"), f("TGT"), f("COMPR") != 0);
        let srcs: Vec<Value> = (0..4).map(|i| self.vreg(f(&format!("VSRC{i}")))).collect();
        if self.mesh.is_some() {
            return self.mesh_export(d, en, tgt, compr, &srcs);
        }
        if self.direct_mesh.is_some() {
            return self.direct_mesh_export(d, en, tgt, compr, &srcs);
        }
        if self.gfx.is_some() {
            return self.export_gfx(d, en, tgt, compr, &srcs);
        }
        if self.res.is_none() || self.geom.is_some() {
            return err(d, "export target");
        }
        let act = self.act();
        let mut st = Vec::new();
        for c in 0..4u64 {
            let val = if compr {
                let r = srcs[(c / 2) as usize];
                if c % 2 == 0 {
                    self.andc(r, 0xFFFF)
                } else {
                    self.lshrc(r, 16)
                }
            } else {
                srcs[c as usize]
            };
            let bit = if compr { 1 << (c / 2 * 2) | 2 << (c / 2 * 2) } else { 1 << c };
            if en & bit == 0 {
                continue;
            }
            st.push((c, val));
        }
        if st.is_empty() {
            return Ok(());
        }
        let res = self.res.expect("res");
        let lane = self.lane;
        self.guarded(act, &mut |lw| {
            for &(c, val) in &st {
                // (KERNEL_EXPORTS + ((tgt * 64 + lane) * 4 + c)) * 4
                let k = lw.c((tgt as usize * KERNEL_LANES) as u32);
                let x = lw.add(k, lane);
                let x = lw.shlc(x, 2);
                let x = lw.addc(x, (KERNEL_EXPORTS as u64 + c) as u32);
                let off = lw.shlc(x, 2);
                lw.s.raw_store(res, off, &[val]);
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod stage_guard_tests {
    #![cfg(feature = "t-dxil")]
    use super::super::kernel::{self, KernelOptions};
    use super::super::validate;
    use crate::gpu::dxbc::SigElement;
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::{CsInterface, GsInterface, PsInterface, VsInterface};

    fn prog(list: &[(&str, &str, &[(&str, u64)])]) -> Vec<u8> {
        let mut out = Vec::new();
        for (name, enc, fields) in list {
            out.extend(encode(name, enc, fields, None).unwrap_or_else(|e| panic!("{name}: {e}")));
        }
        out.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        out
    }

    fn sig(name: &str, sv: u32, reg: u32) -> SigElement {
        SigElement { name: name.into(), index: 0, system_value: sv, component_type: 3, register: reg, mask: 0xF, rw_mask: 0xF, stream: 0 }
    }

    fn opts(wave64: bool, split: bool) -> KernelOptions {
        KernelOptions { wave64, split, mem_windows: 1, sampler_base: 0 }
    }

    fn cs_iface() -> CsInterface {
        CsInterface { threads: [64, 1, 1], user_sgprs: 4, tgid: [true, false, false], tg_size: false, tid_components: 1, lds_bytes: None }
    }

    fn gs_iface(gs_start: Option<u64>) -> GsInterface {
        GsInterface {
            es_inputs: vec![],
            es_outputs: vec![sig("SV_Position", 1, 0)],
            outputs: vec![sig("SV_Position", 1, 0)],
            max_vertex_count: 5,
            gs_start,
        }
    }

    fn vs_iface() -> VsInterface {
        VsInterface { inputs: vec![sig("POSITION", 0, 0)], outputs: vec![sig("SV_Position", 1, 0)], attr_base: 4, params: None }
    }

    fn ps_iface() -> PsInterface {
        PsInterface { inputs: vec![sig("SV_Position", 1, 0)], outputs: vec![sig("SV_Target", 64, 0)], input_ena: 0x302, attrs: None }
    }

    #[test]
    fn compute_export_rejected() {
        let cs = cs_iface();
        for en in [0xFu64, 0] {
            let code = prog(&[("EXP", "ENC_EXP", &[("TGT", 0), ("EN", en), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1)])]);
            for wave64 in [false, true] {
                let err = kernel::translate_compute(&code, opts(wave64, false), &cs).err().unwrap_or_else(|| panic!("compute EXP en={en:#x} wave64={wave64} unexpectedly succeeded"));
                assert!(err.contains("export target"), "compute EXP en={en:#x} wave64={wave64}: {err:?}");
                assert!(!err.contains("panicked"), "compute EXP en={en:#x} wave64={wave64} panicked: {err:?}");
            }
        }
    }

    #[test]
    fn geometry_export_rejected() {
        let safe_barrier = crate::gpu::recomp::emit::safe_barrier_wanted();
        for en in [0xFu64, 0] {
            let code = prog(&[("EXP", "ENC_EXP", &[("TGT", 0), ("EN", en), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1)])]);
            for gs_start in [Some(0), None] {
                let gs = gs_iface(gs_start);
                for split in [false, true] {
                    let err = kernel::translate_geometry(&code, opts(true, split), &gs)
                        .err()
                        .unwrap_or_else(|| panic!("geometry EXP en={en:#x} gs_start={gs_start:?} split={split} unexpectedly succeeded"));
                    let want = if split && gs_start != Some(0) && safe_barrier {
                        "split wave64 geometry: the ES phase exchanges at group barriers"
                    } else {
                        "export target"
                    };
                    assert!(err.contains(want), "geometry EXP en={en:#x} gs_start={gs_start:?} split={split}: {err:?}");
                }
            }
        }
    }

    #[test]
    fn graphics_lds_rejected() {
        let vs = vs_iface();
        let ps = ps_iface();
        let cases: &[(&str, Vec<u8>)] = &[
            ("ds_read_b32", prog(&[("DS_READ_B32", "ENC_DS", &[("ADDR", 0), ("VDST", 1)])])),
            ("ds_write_b32", prog(&[("DS_WRITE_B32", "ENC_DS", &[("ADDR", 0), ("DATA0", 1)])])),
            ("ds_read_b32_gds", prog(&[("DS_READ_B32", "ENC_DS", &[("ADDR", 0), ("VDST", 1), ("GDS", 1)])])),
        ];
        for (label, code) in cases {
            let vs_err = kernel::translate_vertex(code, opts(true, false), &vs).err().unwrap_or_else(|| panic!("VS {label} unexpectedly succeeded"));
            assert!(vs_err.contains("LDS outside compute"), "VS {label}: {vs_err:?}");
            let ps_err = kernel::translate_pixel(code, opts(true, false), &ps).err().unwrap_or_else(|| panic!("PS {label} unexpectedly succeeded"));
            assert!(ps_err.contains("LDS outside compute"), "PS {label}: {ps_err:?}");
        }
    }

    #[test]
    fn valid_stage_ops_still_translate_and_validate() {
        let kernel_exp = prog(&[("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1)])]);
        let dxil = kernel::translate(&kernel_exp, opts(false, false)).expect("kernel EXP");
        validate::validate(&dxil).expect("kernel EXP validate");

        let compute_lds = prog(&[
            ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 0), ("DATA0", 1)]),
            ("DS_READ_B32", "ENC_DS", &[("ADDR", 0), ("VDST", 2)]),
        ]);
        let cs = kernel::translate_compute(&compute_lds, opts(false, false), &cs_iface()).expect("compute LDS");
        validate::validate(&cs.dxil).expect("compute LDS validate");

        let vs_wave_ds = prog(&[
            ("DS_SWIZZLE_B32", "ENC_DS", &[("VDST", 1), ("ADDR", 0), ("OFFSET0", 0x1F), ("OFFSET1", 0x04)]),
            ("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 2), ("ADDR", 0), ("DATA0", 1)]),
            ("DS_NOP", "ENC_DS", &[]),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1)]),
        ]);
        let vs = kernel::translate_vertex(&vs_wave_ds, opts(true, false), &vs_iface()).expect("VS wave DS");
        validate::validate(&vs.dxil).expect("VS wave DS validate");

        let ps_wave_ds = prog(&[
            ("DS_SWIZZLE_B32", "ENC_DS", &[("VDST", 1), ("ADDR", 0), ("OFFSET0", 0x1F), ("OFFSET1", 0x04)]),
            ("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 2), ("ADDR", 0), ("DATA0", 1)]),
            ("DS_NOP", "ENC_DS", &[]),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)]),
        ]);
        let ps = kernel::translate_pixel(&ps_wave_ds, opts(true, false), &ps_iface()).expect("PS wave DS");
        validate::validate(&ps.dxil).expect("PS wave DS validate");
    }
}

#[cfg(test)]
mod norm_decode_tests {
    #![cfg(feature = "t-dxil")]
    use super::NORM_SCALE_LO_BITS;
    use super::super::kernel::{self, KernelOptions};
    use super::super::validate;
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::runner;

    fn prog(list: &[(&str, &str, &[(&str, u64)])]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(name, enc, fields) in list {
            out.extend(encode(name, enc, fields, None).unwrap_or_else(|e| panic!("{name}: {e}")));
        }
        out.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        out
    }

    fn ko() -> KernelOptions {
        KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 }
    }

    #[test]
    fn norm_scale_two_term_is_bit_exact_for_all_widths() {
        assert_eq!(NORM_SCALE_LO_BITS[0], 0);
        for k in 1u32..=16 {
            let max_i = (1i32 << k) - 1;
            let max_f = max_i as f32;
            let s_hi = f32::from_bits((127 - k) << 23);
            let s_lo = f32::from_bits(NORM_SCALE_LO_BITS[k as usize]);
            for x in -(1i32 << k)..(1i32 << k) {
                let xf = x as f32;
                let want = (xf / max_f).max(-1.0);
                let unfused = (xf * s_hi + xf * s_lo).max(-1.0);
                let fma_lo = xf.mul_add(s_lo, xf * s_hi).max(-1.0);
                let fma_hi = xf.mul_add(s_hi, xf * s_lo).max(-1.0);
                assert_eq!(unfused.to_bits(), want.to_bits(), "unfused mismatch k={k} x={x}");
                assert_eq!(fma_lo.to_bits(), want.to_bits(), "fma_lo mismatch k={k} x={x}");
                assert_eq!(fma_hi.to_bits(), want.to_bits(), "fma_hi mismatch k={k} x={x}");
                if x == 0 {
                    assert_eq!(fma_lo.to_bits(), 0x0000_0000, "zero sign bit k={k}");
                } else if x == max_i {
                    assert_eq!(fma_lo.to_bits(), 0x3F80_0000, "+1.0 boundary k={k}");
                } else if x <= -max_i {
                    assert_eq!(fma_lo.to_bits(), 0xBF80_0000, "-1.0 boundary k={k}");
                }
            }
        }
    }

    #[test]
    fn format_load_norm_decode_has_no_fdiv_and_matches_gpu() {
        let dyn_cases: &[(&str, Vec<u8>)] = &[
            (
                "mubuf_x",
                prog(&[(
                    "BUFFER_LOAD_FORMAT_X",
                    "ENC_MUBUF",
                    &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 3), ("SOFFSET", 128), ("OFFEN", 1)],
                )]),
            ),
            (
                "mubuf_xy",
                prog(&[(
                    "BUFFER_LOAD_FORMAT_XY",
                    "ENC_MUBUF",
                    &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 3), ("SOFFSET", 128), ("OFFEN", 1)],
                )]),
            ),
            (
                "mubuf_xyzw",
                prog(&[(
                    "BUFFER_LOAD_FORMAT_XYZW",
                    "ENC_MUBUF",
                    &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 3), ("SOFFSET", 128), ("OFFEN", 1)],
                )]),
            ),
        ];
        let mut xyzw_dxil = None;
        let mut xy_dxil = None;
        let mut x_dxil = None;
        for (label, code) in dyn_cases {
            let dxil = kernel::translate(code, ko()).unwrap_or_else(|e| panic!("translate {label}: {e}"));
            validate::validate(&dxil).unwrap_or_else(|e| panic!("validate {label}: {e}"));
            let dis = validate::disassemble(&dxil).unwrap_or_else(|e| panic!("disasm {label}: {e}"));
            assert!(!dis.contains("fdiv float"), "{label} must not emit fdiv float:\n{dis}");
            assert!(dis.contains("@dx.op.tertiary.f32(i32 46,"), "{label} must emit FMad for norm decode:\n{dis}");
            assert!(dis.contains("ucl_norm_lo"), "{label} dynamic format must reference ucl_norm_lo:\n{dis}");
            match *label {
                "mubuf_xyzw" => xyzw_dxil = Some(dxil),
                "mubuf_xy" => xy_dxil = Some(dxil),
                "mubuf_x" => x_dxil = Some(dxil),
                _ => {}
            }
        }
        let xyzw_dxil = xyzw_dxil.expect("mubuf_xyzw dxil");
        let xy_dxil = xy_dxil.expect("mubuf_xy dxil");
        let x_dxil = x_dxil.expect("mubuf_x dxil");

        // Static MTBUF XYZW folds every channel's (norm_hi, norm_lo) to constants with no ucl_norm_lo table.
        let mut mtbuf_65_dxil = None;
        for fmt in [45u64, 65u64] {
            let code = prog(&[(
                "TBUFFER_LOAD_FORMAT_XYZW",
                "ENC_MTBUF",
                &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 3), ("SOFFSET", 128), ("FORMAT", fmt), ("OFFEN", 1)],
            )]);
            let dxil = kernel::translate(&code, ko()).unwrap_or_else(|e| panic!("translate mtbuf fmt={fmt}: {e}"));
            validate::validate(&dxil).unwrap_or_else(|e| panic!("validate mtbuf fmt={fmt}: {e}"));
            let dis = validate::disassemble(&dxil).unwrap_or_else(|e| panic!("disasm mtbuf fmt={fmt}: {e}"));
            assert!(!dis.contains("fdiv float"), "mtbuf fmt={fmt} must not emit fdiv float:\n{dis}");
            assert!(dis.contains("@dx.op.tertiary.f32(i32 46,"), "mtbuf fmt={fmt} must emit FMad:\n{dis}");
            assert!(!dis.contains("ucl_norm_lo"), "mtbuf fmt={fmt} must constant-fold without ucl_norm_lo:\n{dis}");
            if fmt == 65 {
                mtbuf_65_dxil = Some(dxil);
            }
        }
        let mtbuf_65_dxil = mtbuf_65_dxil.expect("mtbuf_65 dxil");

        if !matches!(runner::wave32_supported(), Ok(true)) {
            runner::skip_test("no wave32");
            return;
        }

        let decode_ref = |raw: u32, w: u32, signed: bool| -> u32 {
            let mask = (1u32 << w) - 1;
            let v = raw & mask;
            if signed {
                let sh = 32 - w;
                let s = ((v << sh) as i32) >> sh;
                let max = ((1u32 << (w - 1)) - 1) as f32;
                ((s as f32) / max).max(-1.0).to_bits()
            } else {
                let max = mask as f32;
                ((v as f32) / max).to_bits()
            }
        };

        let selectors = 4u32 | (5 << 3) | (6 << 6) | (7 << 9);

        // 4-byte packed normalized formats exercising w ∈ {2, 8, 10, 11} (k ∈ {1, 2, 7, 8, 9, 10, 11}).
        let packed4: [(u32, bool, &[u32]); 6] = [
            (56, false, &[8, 8, 8, 8]),     // 8_8_8_8_UNORM
            (57, true, &[8, 8, 8, 8]),      // 8_8_8_8_SNORM
            (50, false, &[10, 10, 10, 2]),  // 2_10_10_10_UNORM
            (51, true, &[10, 10, 10, 2]),   // 2_10_10_10_SNORM
            (30, false, &[11, 11, 10]),     // 10_11_11_UNORM
            (31, true, &[11, 11, 10]),      // 10_11_11_SNORM
        ];
        let words4: Vec<u32> = (0..32u32)
            .map(|i| match i {
                0 => 0x0000_0000,
                1 => 0xFFFF_FFFF,
                2 => 0x8080_8080,
                3 => 0x7F7F_7F7F,
                4 => 0x8000_0000,
                5 => 0x4000_0000,
                6 => 0xC000_0000,
                7 => 0x3FFF_FFFF,
                _ => i.wrapping_mul(0x9E37_79B9) ^ (i << 17) ^ 0x55AA_33CC,
            })
            .collect();
        let mut st4 = runner::KernelState::default();
        for lane in 0..32 {
            st4.vgpr[lane][0] = (lane as u32) * 4;
        }
        for &(fmt, signed, widths) in &packed4 {
            st4.sgpr[12..16].copy_from_slice(&[0, 0, 128, selectors | (fmt << 12)]);
            let r = runner::run(&xyzw_dxil, &st4, &words4).unwrap_or_else(|e| panic!("GPU fmt={fmt}: {e}"));
            let rxy = runner::run(&xy_dxil, &st4, &words4).unwrap_or_else(|e| panic!("GPU XY fmt={fmt}: {e}"));
            let rx = runner::run(&x_dxil, &st4, &words4).unwrap_or_else(|e| panic!("GPU X fmt={fmt}: {e}"));
            for (lane, &word) in words4.iter().enumerate() {
                let mut bit_off = 0u32;
                for (c, &w) in widths.iter().enumerate() {
                    let want = decode_ref(word >> bit_off, w, signed);
                    assert_eq!(r.vgpr[lane][4 + c], want, "xyzw fmt={fmt} lane={lane} ch={c} word={word:#010x}");
                    if c < 2 {
                        assert_eq!(rxy.vgpr[lane][4 + c], want, "xy fmt={fmt} lane={lane} ch={c} word={word:#010x}");
                    }
                    if c == 0 {
                        assert_eq!(rx.vgpr[lane][4], want, "x fmt={fmt} lane={lane} word={word:#010x}");
                    }
                    bit_off += w;
                }
            }
        }

        // 8-byte 16_16_16_16 UNORM / SNORM exercising w = 16 (k = 16, 15), including
        // values where single-multiply `x * (1.0 / max)` fails (e.g. 0x0003, 0x7FFF, 0x8000, 0xFFFF).
        let vals16: [u16; 128] = std::array::from_fn(|idx| match idx {
            0 => 0x0000,
            1 => 0x0001,
            2 => 0x0003,
            3 => 0x0007,
            4 => 0x7FFE,
            5 => 0x7FFF,
            6 => 0x8000,
            7 => 0x8001,
            8 => 0xFFFE,
            9 => 0xFFFF,
            _ => ((idx as u32).wrapping_mul(521) ^ ((idx as u32) << 9)) as u16,
        });
        let words8: Vec<u32> = vals16.chunks_exact(2).map(|p| p[0] as u32 | ((p[1] as u32) << 16)).collect();
        let mut st8 = runner::KernelState::default();
        for lane in 0..32 {
            st8.vgpr[lane][0] = (lane as u32) * 8;
        }
        for (fmt, signed) in [(65u32, false), (66u32, true)] {
            st8.sgpr[12..16].copy_from_slice(&[0, 0, 256, selectors | (fmt << 12)]);
            let r = runner::run(&xyzw_dxil, &st8, &words8).unwrap_or_else(|e| panic!("GPU fmt={fmt}: {e}"));
            let rx = runner::run(&x_dxil, &st8, &words8).unwrap_or_else(|e| panic!("GPU X fmt={fmt}: {e}"));
            let rt = if fmt == 65 {
                Some(runner::run(&mtbuf_65_dxil, &st8, &words8).unwrap_or_else(|e| panic!("GPU MTBUF fmt={fmt}: {e}")))
            } else {
                None
            };
            for lane in 0..32 {
                for c in 0..4 {
                    let raw = vals16[lane * 4 + c] as u32;
                    let want = decode_ref(raw, 16, signed);
                    assert_eq!(r.vgpr[lane][4 + c], want, "xyzw fmt={fmt} lane={lane} ch={c} raw={raw:#06x}");
                    if let Some(ref rt) = rt {
                        assert_eq!(rt.vgpr[lane][4 + c], want, "mtbuf fmt={fmt} lane={lane} ch={c} raw={raw:#06x}");
                    }
                    if c == 0 {
                        assert_eq!(rx.vgpr[lane][4], want, "x fmt={fmt} lane={lane} raw={raw:#06x}");
                    }
                }
            }
        }
    }

    #[test]
    fn format_load_norm_decode_exhaustive_gpu_sweep() {
        use crate::gpu::recomp::{CsInterface, KERNEL_SGPRS};

        let cs = CsInterface {
            threads: [32, 1, 1],
            user_sgprs: 8, // s[0..3] = source V#, s[4..7] = destination V#
            tgid: [true, false, false], // s8 = SV_GroupID.x
            tg_size: false,
            tid_components: 1, // v0 = SV_GroupThreadID.x (0..31)
            lds_bytes: None,
        };

        let entry_point_flags = |dis: &str| -> u64 {
            let props_id = dis
                .lines()
                .find_map(|line| {
                    if !line.contains("!\"main\"") {
                        return None;
                    }
                    let start = line.rfind('!')?;
                    let rest = &line[start..];
                    let end = rest.find(|c: char| !c.is_ascii_digit() && c != '!').unwrap_or(rest.len());
                    Some(&rest[..end])
                })
                .expect("entry point metadata node");
            let props_line = dis
                .lines()
                .find(|line| line.trim_start().starts_with(&format!("{props_id} =")))
                .expect("entry point properties node");
            let marker = "i32 0, i64 ";
            let Some(idx) = props_line.find(marker) else {
                return 0;
            };
            let rest = &props_line[idx + marker.len()..];
            let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
            rest[..end].parse::<u64>().expect("valid u64 flags")
        };

        let sweep_code = |mtbuf_fmt: Option<u64>| -> Vec<u8> {
            let (op, enc, fields) = match mtbuf_fmt {
                Some(fmt) => (
                    "TBUFFER_LOAD_FORMAT_XYZW",
                    "ENC_MTBUF",
                    vec![
                        ("VDATA", 4),
                        ("VADDR", 1),
                        ("SRSRC", 0),
                        ("SOFFSET", 128),
                        ("FORMAT", fmt),
                        ("IDXEN", 1),
                    ],
                ),
                None => (
                    "BUFFER_LOAD_FORMAT_XYZW",
                    "ENC_MUBUF",
                    vec![("VDATA", 4), ("VADDR", 1), ("SRSRC", 0), ("SOFFSET", 128), ("IDXEN", 1)],
                ),
            };
            prog(&[
                // s9 = group_id_x * 32; v1 = group_id_x * 32 + thread_id_x
                ("S_LSHL_B32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 8), ("SSRC1", 133)]),
                ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 9), ("VSRC1", 0)]),
                (op, enc, fields.as_slice()),
                // Store decoded f32x4 to destination V# (s[4..7], stride 16)
                (
                    "BUFFER_STORE_DWORDX4",
                    "ENC_MUBUF",
                    &[("VDATA", 4), ("VADDR", 1), ("SRSRC", 1), ("SOFFSET", 128), ("IDXEN", 1)],
                ),
            ])
        };

        // Translate & validate dynamic MUBUF + all 4 static MTBUF sweep shaders.
        // Assert FMad is live, no fdiv is emitted, and DisableMathRefactoring (bit 1) is absent
        // so the GPU sweep directly verifies driver math refactoring behavior bit-for-bit.
        let dyn_dxil = kernel::translate_compute(&sweep_code(None), ko(), &cs)
            .expect("translate dynamic MUBUF sweep")
            .dxil;
        validate::validate(&dyn_dxil).expect("validate dynamic MUBUF sweep");
        let dyn_dis = validate::disassemble(&dyn_dxil).expect("disasm dynamic MUBUF sweep");
        assert!(!dyn_dis.contains("fdiv float"), "dynamic MUBUF sweep must not emit fdiv float:\n{dyn_dis}");
        assert!(dyn_dis.contains("@dx.op.tertiary.f32(i32 46,"), "dynamic MUBUF sweep must emit FMad:\n{dyn_dis}");
        assert!(dyn_dis.contains("ucl_norm_lo"), "dynamic MUBUF sweep must reference ucl_norm_lo:\n{dyn_dis}");
        assert_eq!(entry_point_flags(&dyn_dis) & (1 << 1), 0, "dynamic MUBUF FMad shader must omit DisableMathRefactoring");

        // (fmt, bits, signed, label)
        let formats: [(u32, u32, bool, &str); 4] = [
            (65, 16, false, "16_16_16_16_UNORM (k=16)"),
            (66, 16, true, "16_16_16_16_SNORM (k=15)"),
            (56, 8, false, "8_8_8_8_UNORM (k=8)"),
            (57, 8, true, "8_8_8_8_SNORM (k=7)"),
        ];
        let mut static_dxils = Vec::with_capacity(formats.len());
        for &(fmt, _, _, label) in &formats {
            let dxil = kernel::translate_compute(&sweep_code(Some(fmt as u64)), ko(), &cs)
                .unwrap_or_else(|e| panic!("translate static MTBUF {label}: {e}"))
                .dxil;
            validate::validate(&dxil).unwrap_or_else(|e| panic!("validate static MTBUF {label}: {e}"));
            let dis = validate::disassemble(&dxil).unwrap_or_else(|e| panic!("disasm static MTBUF {label}: {e}"));
            assert!(!dis.contains("fdiv float"), "static MTBUF {label} must not emit fdiv float:\n{dis}");
            assert!(dis.contains("@dx.op.tertiary.f32(i32 46,"), "static MTBUF {label} must emit FMad:\n{dis}");
            assert!(!dis.contains("ucl_norm_lo"), "static MTBUF {label} must constant-fold without ucl_norm_lo:\n{dis}");
            assert_eq!(entry_point_flags(&dis) & (1 << 1), 0, "static MTBUF {label} FMad shader must omit DisableMathRefactoring");
            static_dxils.push(dxil);
        }

        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }

        let selectors = 4u32 | (5 << 3) | (6 << 6) | (7 << 9);

        // Pack all 65,536 16-bit codes into 16,384 x 4-channel (8-byte) elements with 4-dword
        // guard padding before the 65,536-dword output slice (prevents overlap with 16-byte raw loads).
        const OUT16_DWORDS: usize = 32_768 + 4;
        let mut mem16 = vec![0xDEAD_BEEFu32; OUT16_DWORDS + 65_536];
        for (elem, pair) in mem16[..32_768].chunks_exact_mut(2).enumerate() {
            let c0 = (elem * 4) as u32;
            pair[0] = c0 | ((c0 + 1) << 16);
            pair[1] = (c0 + 2) | ((c0 + 3) << 16);
        }

        // Pack all 256 8-bit codes into 64 x 4-channel (4-byte) elements + 4-dword guard padding.
        const OUT8_DWORDS: usize = 64 + 4;
        let mut mem8 = vec![0xDEAD_BEEFu32; OUT8_DWORDS + 256];
        for (elem, slot) in mem8[..64].iter_mut().enumerate() {
            let c0 = (elem * 4) as u32;
            *slot = c0 | ((c0 + 1) << 8) | ((c0 + 2) << 16) | ((c0 + 3) << 24);
        }

        let expected_bits = |code: u32, bits: u32, signed: bool| -> u32 {
            if signed {
                let sh = 32 - bits;
                let s = ((code << sh) as i32) >> sh;
                let max = ((1u32 << (bits - 1)) - 1) as f32;
                ((s as f32) / max).max(-1.0).to_bits()
            } else {
                let max = ((1u32 << bits) - 1) as f32;
                ((code as f32) / max).to_bits()
            }
        };

        for (&(fmt, bits, signed, label), static_dxil) in formats.iter().zip(static_dxils.iter()) {
            let (num_codes, num_elems, src_stride, out_base_dwords, groups, mem): (usize, u32, u32, usize, [u32; 3], &[u32]) =
                if bits == 16 {
                    (65_536, 16_384, 8, OUT16_DWORDS, [512, 1, 1], &mem16)
                } else {
                    (256, 64, 4, OUT8_DWORDS, [2, 1, 1], &mem8)
                };
            let out_base_bytes = (out_base_dwords * 4) as u32;

            for (form, dxil, d3_fmt) in [
                ("static MTBUF", static_dxil.as_slice(), 0u32),
                ("dynamic MUBUF", dyn_dxil.as_slice(), fmt),
            ] {
                let mut io = vec![0u32; KERNEL_SGPRS];
                // Source V# in s[0..3]
                io[0] = 0;
                io[1] = src_stride << 16;
                io[2] = num_elems;
                io[3] = selectors | (d3_fmt << 12);
                // Destination V# in s[4..7]
                io[4] = out_base_bytes;
                io[5] = 16 << 16;
                io[6] = num_elems;
                io[7] = 0;

                let out = runner::dispatch(dxil, groups, &io, mem)
                    .unwrap_or_else(|e| panic!("GPU dispatch {form} {label}: {e}"));

                let mut mismatches = 0usize;
                let mut first_bad: Option<(u32, u32, u32)> = None;
                for (idx, &got) in out[out_base_dwords..out_base_dwords + num_codes].iter().enumerate() {
                    let code = idx as u32;
                    let want = expected_bits(code, bits, signed);
                    if got != want {
                        mismatches += 1;
                        if first_bad.is_none() {
                            first_bad = Some((code, got, want));
                        }
                    }
                }
                if let Some((code, got, want)) = first_bad {
                    panic!(
                        "{form} {label}: {mismatches}/{num_codes} bit mismatches; first at code={code:#06x}: got={got:#010x} ({}) want={want:#010x} ({})",
                        f32::from_bits(got),
                        f32::from_bits(want)
                    );
                }
            }
        }
    }

    #[test]
    fn rdna2_op_uses_native_16bit_store_matches_only_16bit_and_formatted_stores() {
        use super::rdna2_op_uses_native_16bit_store;
        // Positive cases: 16-bit stores and runtime-sized formatted buffer stores.
        for (enc, op) in [
            ("ENC_MUBUF", "buffer_store_short"),
            ("ENC_MUBUF", "buffer_store_short_d16_hi"),
            ("ENC_MUBUF", "buffer_store_format_x"),
            ("ENC_MUBUF", "buffer_store_format_xyzw"),
            ("ENC_MUBUF", "buffer_store_format_d16_xy"),
            ("ENC_MTBUF", "tbuffer_store_format_xy"),
            ("ENC_MTBUF", "tbuffer_store_format_d16_x"),
            ("ENC_FLAT", "flat_store_short"),
            ("ENC_FLAT_GLBL", "global_store_short"),
            ("ENC_FLAT_GLBL", "global_store_short_d16_hi"),
        ] {
            assert!(
                rdna2_op_uses_native_16bit_store(enc, op),
                "expected {enc}/{op} to require native16 cache isolation"
            );
        }

        // Negative cases: dword stores, byte stores, loads, atomics, ALU, scratch, and image stores.
        for (enc, op) in [
            ("ENC_MUBUF", "buffer_store_dword"),
            ("ENC_MUBUF", "buffer_store_dwordx4"),
            ("ENC_MUBUF", "buffer_store_byte"),
            ("ENC_MUBUF", "buffer_store_byte_d16_hi"),
            ("ENC_MUBUF", "buffer_load_ushort"),
            ("ENC_MUBUF", "buffer_load_format_xyzw"),
            ("ENC_MUBUF", "buffer_atomic_add"),
            ("ENC_FLAT_GLBL", "global_store_dword"),
            ("ENC_FLAT_GLBL", "global_store_byte"),
            ("ENC_FLAT_GLBL", "global_load_ushort"),
            ("ENC_FLAT_SCRATCH", "scratch_store_short"),
            ("ENC_MIMG", "image_store"),
            ("ENC_VOP2", "v_add_f32"),
        ] {
            assert!(
                !rdna2_op_uses_native_16bit_store(enc, op),
                "expected {enc}/{op} NOT to invalidate warm base cache"
            );
        }
    }

    /// `PART_GUARD`: what `part_ready` says for windows, parts and both ends of a part, against a
    /// model; and that loads, stores and atomics in a part that is not ready read zero and leave
    /// memory as it is, while the same accesses in a ready part and in other windows go through.
    #[test]
    fn gpu_part_guard_follows_the_ready_mask() {
        use super::super::kernel::{Entry, KernelOptions};
        use super::super::lower::{Lw, VAR_WIN};
        use super::super::validate;
        use crate::gpu::dxil::ops::AtomicOp;
        use crate::gpu::recomp::{self, runner, CsInterface, HEAP_FLAT, HEAP_WINDOWS, PART_GUARD};

        // descriptor of a lane at 1024 + 16 * index: { a, window, value, _ }; results from 0
        let build = |flat: bool, guard: bool, access: bool| -> Vec<u8> {
            let cs = CsInterface { threads: [32, 1, 1], user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
            let mem_windows = 8 | HEAP_WINDOWS | if flat { HEAP_FLAT } else { 0 } | if guard { PART_GUARD } else { 0 };
            let opts = KernelOptions { wave64: false, split: false, mem_windows, sampler_base: 0 };
            let mut lw = Lw::new(&[], &Default::default(), opts, &Entry::Compute(cs.clone()));
            let (tid, _) = lw.setup_lanes_compute([32, 1, 1], false);
            let io = lw.init.io.expect("io");
            let zero = lw.c(0);
            let first = lw.s.raw_load(io, zero, 1)[0];
            let idx = lw.add(first, tid);
            let desc = lw.shlc(idx, 4);
            let desc = lw.addc(desc, 1024);
            lw.wr(VAR_WIN, zero);
            let d = lw.mem_ld_n(None, desc, 4);
            let (a, w, v) = (d[0], d[1], d[2]);
            let out = lw.shlc(tid, 4);
            let vals = if access {
                lw.wr(VAR_WIN, w);
                let raw = lw.ld_raw_guarded(None, a);
                let a_st = lw.addc(a, 4);
                lw.mem_st(a_st, v);
                let a_at = lw.addc(a, 8);
                let old = lw.mraw_atomic(AtomicOp::Add, a_at, v);
                vec![raw[0], raw[3], old, zero]
            } else {
                let one = lw.c(1);
                let ready = |lw: &mut Lw, bytes| match lw.part_ready(w, a, bytes) {
                    Some(r) => lw.sel(r, one, zero),
                    None => one,
                };
                vec![ready(&mut lw, 4), ready(&mut lw, 20), ready(&mut lw, 112), zero]
            };
            lw.wr(VAR_WIN, zero);
            lw.mem_st_n(None, out, &vals);
            lw.s.m.ret();
            let k = lw.finish([32, 1, 1], 32).expect("finish");
            validate::validate(&k.dxil).expect("validate");
            k.dxil
        };
        let shaders: Vec<_> = [(false, true), (true, true), (true, false)].map(|(flat, guard)| (flat, guard, build(flat, guard, false), build(flat, guard, true))).into();
        if runner::wave32_supported() != Ok(true) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        let Ok(dev) = runner::device() else {
            runner::skip_test("no D3D12 device");
            return;
        };
        use windows::Win32::Graphics::Direct3D12::*;
        let rs = recomp::pso::abi_root_signature(&dev, false).expect("abi rs");
        let make_pso = |dxil: &[u8]| -> ID3D12PipelineState {
            unsafe {
                let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() },
                    ..Default::default()
                };
                let pso = dev.CreateComputePipelineState(&desc).expect("CreateComputePipelineState");
                std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
                pso
            }
        };
        const PART: u32 = 1 << 26;
        // window 4: parts 0, 31, 63; window 5: part 32
        let mask = [1 | 1 << 31, 1 << 31, 0, 1];
        let addresses = [0, PART - 4, PART, 31 * PART, 32 * PART - 16, 32 * PART, 33 * PART - 4, 33 * PART, 62 * PART, 63 * PART, 0xFFFF_FF90, 0xFFFF_FF94, 0xFFFF_FFEC, 0xFFFF_FFF0, 0xFFFF_FFF8, 0xFFFF_FFFC];
        let model = |a: u32, w: u32, bytes: u32| {
            if !(4..6).contains(&w) {
                return 1;
            }
            let part = a >> 26;
            (mask[((w - 4) * 2 + part / 32) as usize] >> (part % 32) & 1 == 1 && a as u64 + bytes as u64 <= 1 << 32) as u32
        };
        for (flat, guard, ready_dxil, access_dxil) in &shaders {
            let _mask = runner::set_part_mask_for_test(mask);
            let (ready_pso, access_pso) = (make_pso(ready_dxil), make_pso(access_dxil));
            for windows in [[0u32, 4], [5, 6], [3, 5], [4, 7]] {
                let mut mem = vec![0u32; 1024];
                for lane in 0..32 {
                    let at = 256 + 4 * lane;
                    mem[at] = addresses[lane % 16];
                    mem[at + 1] = windows[lane / 16];
                }
                let got = runner::dispatch_on(&dev, &ready_pso, &rs, [1, 1, 1], &[0, 0], &mem).expect("ready");
                for lane in 0..32 {
                    let (a, w) = (addresses[lane % 16], windows[lane / 16]);
                    let want = if *guard { [4, 20, 112].map(|n| model(a, w, n)) } else { [1; 3] };
                    assert_eq!(got[4 * lane..4 * lane + 3], want, "flat {flat} guard {guard} a {a:#x} window {w}");
                }
            }
            // each lane its own 32 bytes from 2048, in part 0: ready in window 4, not in window 5
            let mut mem: Vec<u32> = (0..1024u32).map(|i| i.wrapping_mul(0x9E37_79B9)).collect();
            for lane in 0..32usize {
                mem[256 + 4 * lane..][..4].copy_from_slice(&[2048 + 32 * lane as u32, [0, 4, 5, 6][lane % 4], 0x100 + lane as u32, 0]);
            }
            let got = runner::dispatch_on(&dev, &access_pso, &rs, [1, 1, 1], &[0, 0], &mem).expect("access");
            for lane in 0..32usize {
                let (at, v) = (512 + 8 * lane, 0x100 + lane as u32);
                let dropped = *guard && lane % 4 == 2;
                let mut after = mem[at..at + 8].to_vec();
                let mut read = [mem[at], mem[at + 3], mem[at + 2]];
                if dropped {
                    read = [0; 3];
                } else {
                    after[1] = v;
                    after[2] = after[2].wrapping_add(v);
                }
                assert_eq!(got[4 * lane..4 * lane + 3], read, "flat {flat} guard {guard} lane {lane}: what it read");
                assert_eq!(got[at..at + 8], after[..], "flat {flat} guard {guard} lane {lane}: what it left");
            }
        }
    }

    /// Verifies `with_mem_void` `heap_flat` fast path and hoisted coalesced `st_bytes_rmw`:
    /// 1. Dynamic-format `BUFFER_STORE_FORMAT_XYZW` emits a single hoisted `createHandleFromHeap`
    ///    and coalesced 1/2/3/4-dword `rawBufferStore.i32` arms on `whole` (no 16-window switch).
    /// 2. Live GPU differential test across all 32 `(n, byte_offset)` pairs for
    ///    `n in [1, 2, 3, 4, 6, 8, 12, 16]` and `off in [0, 1, 2, 3]`, plus `n = 0`, OOB window
    ///    (`VAR_WIN >= mems.len()`), and near-4GiB offset `0xFFFF_FFF0`, under both
    ///    `heap_flat = true` and `heap_flat = false`.
    #[test]
    fn gpu_st_bytes_rmw_hoisted_coalesced_and_heap_flat_void() {
        use super::super::kernel::{self, Entry, KernelOptions};
        use super::super::lower::{Lw, VAR_WIN};
        use super::super::validate;
        use crate::gpu::rdna2;
        use crate::gpu::recomp::{self, runner, CsInterface, HEAP_FLAT, HEAP_WINDOWS};

        // 1. Structural IR check on dynamic-format BUFFER_STORE_FORMAT_XYZW with 16 heap windows.
        let mut fmt_code = Vec::new();
        for (name, enc, fields) in [
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 129)][..]),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 130)]),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 131)]),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 132)]),
            (
                "BUFFER_STORE_FORMAT_XYZW",
                "ENC_MUBUF",
                &[("VDATA", 1), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("OFFEN", 1)],
            ),
            ("S_ENDPGM", "ENC_SOPP", &[]),
        ] {
            fmt_code.extend(rdna2::encode(name, enc, fields, None).unwrap());
        }
        let cs_fmt = CsInterface { threads: [32, 1, 1], user_sgprs: 4, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
        for (label, flags) in [
            ("heap_flat", 16 | HEAP_WINDOWS | HEAP_FLAT),
            ("heap_guarded", 16 | HEAP_WINDOWS),
        ] {
            for n16 in [false, true] {
                let _n16 = recomp::emit::set_native_16bit_store_for_test(n16);
                let k = kernel::translate_compute(
                    &fmt_code,
                    KernelOptions { wave64: false, split: false, mem_windows: flags, sampler_base: 0 },
                    &cs_fmt,
                )
                .expect(label);
                validate::validate(&k.dxil).expect(label);
                if recomp::dxc::location().is_ok() {
                    let dis = validate::disassemble(&k.dxil).expect(label);
                    let unif = dis
                        .lines()
                        .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 false)"))
                        .count();
                    let nonunif = dis
                        .lines()
                        .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 true)"))
                        .count();
                    assert_eq!(
                        (unif, nonunif),
                        (1, 1),
                        "{label} (n16={n16}): st_bytes_rmw under SGPR-uniform V# must hoist 1 uniform fast-path + 1 fallback handle:\n{dis}"
                    );
                    assert!(
                        !dis.contains("@dx.op.waveActiveAllEqual."),
                        "{label} (n16={n16}): bounded fast path must not emit waveActiveAllEqual:\n{dis}"
                    );
                    if n16 {
                        assert!(
                            dis.contains("@dx.op.rawBufferStore.i16("),
                            "{label} (n16=true): dynamic st_bytes_rmw must emit 2B-aligned rawBufferStore.i16 fast path:\n{dis}"
                        );
                    }
                    for mask in [1u8, 3, 7, 15] {
                        let pat = format!("i8 {mask}, i32 4)");
                        assert!(
                            dis.contains(&pat),
                            "{label} (n16={n16}): whole/body path must emit coalesced rawBufferStore mask {mask}:\n{dis}"
                        );
                    }
                    let atomics = dis.matches("call i32 @dx.op.atomicBinOp.i32(").count();
                    assert!(
                        atomics <= 8,
                        "{label} (n16={n16}): head/body/tail across fast+slow paths must emit <= 8 static atomics (got {atomics}):\n{dis}"
                    );
                }
            }
        }

        // 2. Direct synthetic compute shader calling `Lw::st_bytes_rmw` with runtime-dynamic
        //    `(addr, n, win, payload[0..4])` loaded from memory (preventing constant folding of
        //    either `whole` or `n`) under `heap_flat` x `native_16bit_store`.
        //    Layout in `mem` (4096 bytes / 1024 dwords):
        //      - bytes [0..864):    36 x 24-byte target regions (lanes 0..31 test 8 sizes x 4 offs;
        //                           extra cases 32..35 test n=0, OOB win, near-4GiB 0xFFFF_FFF0)
        //      - bytes [1024..):    per-lane 8-dword descriptor `{ addr, n, win, pad, r0, r1, r2, r3 }`
        let build_st_bytes_dxil = |flat: bool, n16: bool| -> Vec<u8> {
            let _n16 = recomp::emit::set_native_16bit_store_for_test(n16);
            let cs = CsInterface { threads: [32, 1, 1], user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
            let mem_windows = 4 | HEAP_WINDOWS | if flat { HEAP_FLAT } else { 0 };
            let opts = KernelOptions { wave64: false, split: false, mem_windows, sampler_base: 0 };
            let mut lw = Lw::new(&[], &Default::default(), opts, &Entry::Compute(cs.clone()));
            let (tid, _) = lw.setup_lanes_compute([32, 1, 1], false);
            let io = lw.init.io.expect("io");
            let off_base = lw.c(0);
            let desc_base_idx = lw.s.raw_load(io, off_base, 1)[0]; // first descriptor index (0 or 32)
            let idx = lw.add(desc_base_idx, tid);
            // Descriptor byte offset = 1024 + idx * 32
            let desc_off = lw.shlc(idx, 5);
            let desc_off = lw.addc(desc_off, 1024);
            let z = lw.c(0);
            lw.wr(VAR_WIN, z);
            let hdr = lw.mem_ld_n(None, desc_off, 4);
            let r_off = lw.addc(desc_off, 16);
            let r_vec = lw.mem_ld_n(None, r_off, 4);
            let (addr, n, win) = (hdr[0], hdr[1], hdr[2]);
            let r = [r_vec[0], r_vec[1], r_vec[2], r_vec[3]];
            lw.wr(VAR_WIN, win);
            lw.st_bytes_rmw(addr, r, n).expect("st_bytes_rmw");
            lw.s.m.ret();
            let k = lw.finish([32, 1, 1], 32).expect("finish");
            validate::validate(&k.dxil).expect("validate synthetic st_bytes_rmw");
            k.dxil
        };

        let dxil_flat = build_st_bytes_dxil(true, false);
        let dxil_guarded = build_st_bytes_dxil(false, false);
        let dxil_flat_n16 = build_st_bytes_dxil(true, true);
        let dxil_guarded_n16 = build_st_bytes_dxil(false, true);

        if runner::wave32_supported() != Ok(true) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        let Ok(dev) = runner::device() else {
            runner::skip_test("no D3D12 device");
            return;
        };

        use windows::Win32::Graphics::Direct3D12::*;
        let rs = recomp::pso::abi_root_signature(&dev, false).expect("abi rs");
        let make_pso = |dxil: &[u8]| -> ID3D12PipelineState {
            unsafe {
                let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() },
                    ..Default::default()
                };
                let pso = dev.CreateComputePipelineState(&desc).expect("CreateComputePipelineState");
                std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
                pso
            }
        };
        let pso_flat = make_pso(&dxil_flat);
        let pso_guarded = make_pso(&dxil_guarded);
        let pso_flat_n16 = make_pso(&dxil_flat_n16);
        let pso_guarded_n16 = make_pso(&dxil_guarded_n16);

        // Initialize 1024-dword buffer (4096 bytes) with distinctive sentinel bytes in [0..1024).
        let mut init_bytes = vec![0u8; 4096];
        for (i, b) in init_bytes[..1024].iter_mut().enumerate() {
            *b = (0xA5u8).wrapping_add((i.wrapping_mul(13)) as u8);
        }

        let sizes: [u32; 8] = [1, 2, 3, 4, 6, 8, 12, 16];
        let mut expected_main = init_bytes[..1024].to_vec();
        let write_desc = |buf: &mut [u8], slot: usize, addr: u32, n: u32, win: u32, r: [u32; 4]| {
            let base = 1024 + slot * 32;
            for (k, w) in [addr, n, win, 0, r[0], r[1], r[2], r[3]].into_iter().enumerate() {
                buf[base + k * 4..base + k * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
        };
        for lane in 0..32usize {
            let n = sizes[lane / 4];
            let off = (lane % 4) as u32;
            let addr = (lane as u32) * 24 + off;
            let base_byte = (lane as u8).wrapping_mul(7).wrapping_add(1);
            let mut payload = [0u8; 16];
            for (j, pb) in payload.iter_mut().enumerate() {
                *pb = base_byte.wrapping_add(j as u8);
            }
            let r = [
                u32::from_le_bytes(payload[0..4].try_into().unwrap()),
                u32::from_le_bytes(payload[4..8].try_into().unwrap()),
                u32::from_le_bytes(payload[8..12].try_into().unwrap()),
                u32::from_le_bytes(payload[12..16].try_into().unwrap()),
            ];
            write_desc(&mut init_bytes, lane, addr, n, 0, r);
            expected_main[addr as usize..addr as usize + n as usize].copy_from_slice(&payload[..n as usize]);
        }

        // Batch 2 (descriptors 32..64):
        // - lane 0 (desc 32): n = 0 at aligned addr 0 (must NOT overwrite sentinel bytes)
        // - lane 1 (desc 33): OOB window win = 4 at addr 4, n = 16 (must NOT execute speculative store)
        // - lane 2 (desc 34): OOB window win = 5 at addr 9, n = 3 (must NOT execute speculative atomics)
        // - lane 3 (desc 35): near-4GiB boundary addr = 0xFFFF_FFF0, n = 16, win = 0 (must NOT wrap to addr 0)
        // - lanes 4..31: n = 0
        for lane in 0..32usize {
            let (addr, n, win, r) = match lane {
                0 => (0u32, 0u32, 0u32, [0xDEAD_DEAD; 4]),
                1 => (4u32, 16u32, 4u32, [0xBAD0_BAD0; 4]),
                2 => (9u32, 3u32, 5u32, [0xBAD1_BAD1; 4]),
                3 => (0xFFFF_FFF0u32, 16u32, 0u32, [0xBAD2_BAD2; 4]),
                _ => (0u32, 0u32, 0u32, [0u32; 4]),
            };
            write_desc(&mut init_bytes, 32 + lane, addr, n, win, r);
        }

        let init_mem: Vec<u32> = init_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let to_bytes = |words: &[u32]| -> Vec<u8> {
            words.iter().flat_map(|w| w.to_le_bytes()).collect()
        };

        // Run Batch 1 (all 32 (n, off) pairs) across heap_flat x native_16bit_store.
        let flat_main = runner::dispatch_on(&dev, &pso_flat, &rs, [1, 1, 1], &[0, 0], &init_mem).expect("GPU flat batch 1");
        let guarded_main = runner::dispatch_on(&dev, &pso_guarded, &rs, [1, 1, 1], &[0, 0], &init_mem).expect("GPU guarded batch 1");
        let flat_n16_main = runner::dispatch_on(&dev, &pso_flat_n16, &rs, [1, 1, 1], &[0, 0], &init_mem).expect("GPU flat n16 batch 1");
        let guarded_n16_main = runner::dispatch_on(&dev, &pso_guarded_n16, &rs, [1, 1, 1], &[0, 0], &init_mem).expect("GPU guarded n16 batch 1");
        assert_eq!(flat_main[..256], guarded_main[..256], "heap_flat and heap_guarded batch 1 must match bit-for-bit");
        assert_eq!(flat_n16_main[..256], flat_main[..256], "native_16bit_store flat batch 1 must match bit-for-bit");
        assert_eq!(guarded_n16_main[..256], flat_main[..256], "native_16bit_store guarded batch 1 must match bit-for-bit");
        let got_bytes = to_bytes(&flat_main[..256]);
        for lane in 0..32usize {
            let n = sizes[lane / 4];
            let off = lane % 4;
            let lo = lane * 24;
            let hi = lo + 24;
            assert_eq!(
                &got_bytes[lo..hi],
                &expected_main[lo..hi],
                "st_bytes_rmw mismatch for n={n}, off={off}"
            );
        }

        // Run Batch 2 (n=0, OOB windows, 0xFFFF_FFF0 boundary): all 1024 sentinel bytes must stay untouched!
        let flat_edge = runner::dispatch_on(&dev, &pso_flat, &rs, [1, 1, 1], &[32, 0], &init_mem).expect("GPU flat batch 2");
        let guarded_edge = runner::dispatch_on(&dev, &pso_guarded, &rs, [1, 1, 1], &[32, 0], &init_mem).expect("GPU guarded batch 2");
        let flat_n16_edge = runner::dispatch_on(&dev, &pso_flat_n16, &rs, [1, 1, 1], &[32, 0], &init_mem).expect("GPU flat n16 batch 2");
        let guarded_n16_edge = runner::dispatch_on(&dev, &pso_guarded_n16, &rs, [1, 1, 1], &[32, 0], &init_mem).expect("GPU guarded n16 batch 2");
        assert_eq!(flat_edge[..256], init_mem[..256], "heap_flat must drop n=0 / OOB window / 0xFFFF_FFF0 without corrupting mem");
        assert_eq!(guarded_edge[..256], init_mem[..256], "heap_guarded must drop n=0 / OOB window / 0xFFFF_FFF0 without corrupting mem");
        assert_eq!(flat_n16_edge[..256], init_mem[..256], "native_16bit_store flat must preserve sentinels on batch 2");
        assert_eq!(guarded_n16_edge[..256], init_mem[..256], "native_16bit_store guarded must preserve sentinels on batch 2");
    }

    #[test]
    fn st_bytes_constant_aligned_emits_zero_atomics_and_preserves_poison() {
        use super::super::kernel::{Entry, KernelOptions};
        use super::super::lower::{Lw, VAR_WIN};
        use super::super::validate;
        use crate::gpu::recomp::{self, runner, CsInterface, KERNEL_SGPRS};

        let sizes: [u32; 8] = [1, 2, 3, 4, 6, 8, 12, 16];
        let opts = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let cs = CsInterface { threads: [1, 1, 1], user_sgprs: 0, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };

        // Check static DXIL atomics count for every (n, off, n16) combination and run GPU verification
        // when D3D12 wave32 is available.
        let mut all_dxil: Vec<(u32, u32, bool, Vec<u8>)> = Vec::new();
        for n16 in [false, true] {
            let _n16 = recomp::emit::set_native_16bit_store_for_test(n16);
            for &n in &sizes {
                for off in 0..4u32 {
                    let mut lw = Lw::new(&[], &Default::default(), opts, &Entry::Compute(cs.clone()));
                    let _ = lw.setup_lanes_compute([1, 1, 1], false);
                    let z = lw.c(0);
                    lw.wr(VAR_WIN, z);
                    // Put payload in words 8..12 (byte offset 32) and store into byte offset `off` (0..3)
                    let (c32, c36, c40, c44) = (lw.c(32), lw.c(36), lw.c(40), lw.c(44));
                    let r = [
                        lw.mem_ld(c32),
                        lw.mem_ld(c36),
                        lw.mem_ld(c40),
                        lw.mem_ld(c44),
                    ];
                    let addr = lw.c(off);
                    let nv = lw.c(n);
                    lw.st_bytes(addr, r, nv).expect("st_bytes");
                    lw.s.m.ret();
                    let k = lw.finish([1, 1, 1], 32).expect("finish");
                    validate::validate(&k.dxil).expect("validate st_bytes");
                    if recomp::dxc::location().is_ok() {
                        let dis = validate::disassemble(&k.dxil).expect("disasm st_bytes");
                        let atomics = dis.matches("call i32 @dx.op.atomicBinOp.i32(").count();
                        let aligned_zero_atomics = (n % 4 == 0 && off == 0)
                            || (n16 && n % 2 == 0 && off % 2 == 0);
                        if aligned_zero_atomics {
                            assert_eq!(
                                atomics, 0,
                                "aligned store (n={n}, off={off}, n16={n16}) must emit ZERO atomics:\n{dis}"
                            );
                        }
                    }
                    all_dxil.push((n, off, n16, k.dxil));
                }
            }
        }

        if runner::wave32_supported() != Ok(true) || runner::device().is_err() {
            return;
        }
        let payload: [u32; 4] = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
        let payload_bytes: Vec<u8> = payload.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut init_mem = vec![0xDEAD_BEEFu32; 16];
        init_mem[8..12].copy_from_slice(&payload);
        let init_bytes: Vec<u8> = init_mem.iter().flat_map(|w| w.to_le_bytes()).collect();

        for (n, off, n16, dxil) in &all_dxil {
            let out = runner::dispatch(dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &init_mem)
                .expect("dispatch constant st_bytes");
            let out_bytes: Vec<u8> = out[..8].iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut expected = init_bytes[..32].to_vec();
            expected[*off as usize..(*off as usize + *n as usize)].copy_from_slice(&payload_bytes[..*n as usize]);
            assert_eq!(
                out_bytes, expected,
                "constant st_bytes byte mismatch for n={n}, off={off}, n16={n16}"
            );
        }
    }

    #[test]
    fn buffer_store_coalesces_structured_and_fast_paths_raw_bounds() {
        use super::super::kernel::{self, KernelOptions};
        use super::super::validate;
        use crate::gpu::rdna2;
        use crate::gpu::recomp::{self, runner, CsInterface, KERNEL_SGPRS};

        let cs = CsInterface { threads: [4, 1, 1], user_sgprs: 8, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
        let opts = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };

        // Raw buffer path: V# in s[4..7], base in s[4..5], `v5 = tid << 4` (16B/lane, non-overlapping).
        let mut raw_code = Vec::new();
        for (name, enc, fields, lit) in [
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 255)][..], Some(0xAAAA_0001u32)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 255)], Some(0xBBBB_0002u32)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 255)], Some(0xCCCC_0003u32)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 255)], Some(0xDDDD_0004u32)),
            ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 132), ("VSRC1", 0)], None),
            ("BUFFER_STORE_DWORDX4", "ENC_MUBUF", &[("VDATA", 1), ("VADDR", 5), ("SRSRC", 1), ("SOFFSET", 128), ("OFFEN", 1)], None),
            ("S_ENDPGM", "ENC_SOPP", &[], None),
        ] {
            raw_code.extend(rdna2::encode(name, enc, fields, lit).unwrap());
        }
        let k_raw = kernel::translate_compute(&raw_code, opts, &cs).expect("translate raw x4");
        validate::validate(&k_raw.dxil).expect("validate raw x4");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k_raw.dxil).expect("disasm raw x4");
            // Dynamic stride/bounds emits one coalesced mask-15 fast path + slow per-dword tail.
            assert!(
                dis.contains("rawBufferStore.i32") && dis.contains("i8 15, i32 4)"),
                "BUFFER_STORE_DWORDX4 must emit a coalesced mask-15 rawBufferStore:\n{dis}"
            );
            assert_eq!(
                dis.matches("call void @dx.op.rawBufferStore.i32(").count(),
                4,
                "expected 1 fast coalesced x4 + 3 slow tail stores (not 4 separate stores):\n{dis}"
            );
        }

        // Structured buffer path (`IDXEN=1`, constant non-zero stride via inline literal in `S_MOV_B32 s5`):
        // all 4 `oks` collapse to `idx_ok`, emitting a SINGLE `rawBufferStore.i32` (`i8 15`).
        let mut struct_code = Vec::new();
        for (name, enc, fields, lit) in [
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 5), ("SSRC0", 255)][..], Some(16u32 << 16)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 255)], Some(0x1111_0001u32)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 255)], Some(0x2222_0002u32)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 255)], Some(0x3333_0003u32)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 255)], Some(0x4444_0004u32)),
            ("BUFFER_STORE_DWORDX4", "ENC_MUBUF", &[("VDATA", 1), ("VADDR", 0), ("SRSRC", 1), ("SOFFSET", 128), ("IDXEN", 1)], None),
            ("S_ENDPGM", "ENC_SOPP", &[], None),
        ] {
            struct_code.extend(rdna2::encode(name, enc, fields, lit).unwrap());
        }
        let k_struct = kernel::translate_compute(&struct_code, opts, &cs).expect("translate struct x4");
        validate::validate(&k_struct.dxil).expect("validate struct x4");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k_struct.dxil).expect("disasm struct x4");
            assert_eq!(
                dis.matches("call void @dx.op.rawBufferStore.i32(").count(),
                1,
                "structured BUFFER_STORE_DWORDX4 with known non-zero stride must emit exactly 1 rawBufferStore:\n{dis}"
            );
            assert!(dis.contains("i8 15, i32 4)"), "must coalesce to mask 15:\n{dis}");
        }

        // Live GPU verification for both raw partial-OOB boundary (`d2 = 56`) and structured (`d2 = 3`).
        if runner::wave32_supported() == Ok(true) && runner::device().is_ok() {
            let mut sgprs = [0u32; KERNEL_SGPRS];
            sgprs[6] = 56; // 14 dwords: lanes 0..2 full, lane 3 partial OOB (only dwords 0, 1 write)
            let init_mem = vec![0xDEAD_BEEFu32; 32];
            let out = runner::dispatch(&k_raw.dxil, [1, 1, 1], &sgprs, &init_mem).expect("dispatch raw x4");
            let pattern = [0xAAAA_0001u32, 0xBBBB_0002, 0xCCCC_0003, 0xDDDD_0004];
            for w in 0..14usize {
                assert_eq!(out[w], pattern[w % 4], "raw x4 word {w} mismatch");
            }
            assert_eq!(out[14], 0xDEAD_BEEFu32, "raw x4 OOB dword 2 must preserve poison");
            assert_eq!(out[15], 0xDEAD_BEEFu32, "raw x4 OOB dword 3 must preserve poison");

            sgprs[6] = 3; // 3 records of 16 bytes -> lanes 0..2 write, lane 3 is OOB
            let out_s = runner::dispatch(&k_struct.dxil, [1, 1, 1], &sgprs, &init_mem).expect("dispatch struct x4");
            let pat_s = [0x1111_0001u32, 0x2222_0002, 0x3333_0003, 0x4444_0004];
            for w in 0..12usize {
                assert_eq!(out_s[w], pat_s[w % 4], "struct x4 word {w} mismatch");
            }
            for w in 12..16usize {
                assert_eq!(out_s[w], 0xDEAD_BEEFu32, "struct x4 OOB lane 3 word {w} must preserve poison");
            }
        }
    }

    #[test]
    fn sgpr_only_and_vgpr_indexed_heap_handles_use_uniform_or_wave_hoist() {
        use super::super::kernel::{self, KernelOptions};
        use super::super::validate;
        use crate::gpu::rdna2::encode;
        use crate::gpu::recomp::{self, CsInterface, HEAP_FLAT, HEAP_WINDOWS};

        let cs = CsInterface {
            threads: [64, 1, 1],
            user_sgprs: 8,
            tgid: [false; 3],
            tg_size: false,
            tid_components: 1,
            lds_bytes: None,
        };
        let opts_flat = KernelOptions {
            wave64: false,
            split: false,
            mem_windows: 4 | HEAP_WINDOWS | HEAP_FLAT,
            sampler_base: 0,
        };
        let opts_guarded = KernelOptions {
            wave64: false,
            split: false,
            mem_windows: 4 | HEAP_WINDOWS,
            sampler_base: 0,
        };
        let count_handles = |dis: &str| -> (usize, usize) {
            let unif = dis
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 false)"))
                .count();
            let nonunif = dis
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 true)"))
                .count();
            (unif, nonunif)
        };

        // (a) Purely SGPR-derived MUBUF (zero/uniform VGPR + const stride=0) and FLAT
        //     (`SADDR=s[4:5]` + `V_MOV_B32 v2, s6` where v2 is SGPR-derived at EXEC=1)
        //     must emit `nonuniform=false` directly without `waveActiveAllEqual`.
        let mut sgpr_only_code = Vec::new();
        for (name, enc, fields, lit) in [
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)][..], None),
            ("S_AND_B32", "ENC_SOP2", &[("SDST", 1), ("SSRC0", 1), ("SSRC1", 255)], Some(0xFFFF)),
            (
                "BUFFER_LOAD_DWORD",
                "ENC_MUBUF",
                &[("VDATA", 2), ("VADDR", 1), ("SRSRC", 0), ("SOFFSET", 128), ("IDXEN", 1)],
                None,
            ),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 6)], None),
            (
                "GLOBAL_STORE_DWORD",
                "ENC_FLAT_GLBL",
                &[("ADDR", 3), ("DATA", 2), ("SADDR", 4)],
                None,
            ),
            ("S_ENDPGM", "ENC_SOPP", &[], None),
        ] {
            sgpr_only_code.extend(encode(name, enc, fields, lit).unwrap());
        }
        {
            let _uh = recomp::emit::set_uniform_mem_handles_for_test(true);
            let _wh = recomp::emit::set_wave_uniform_handles_for_test(true);
            let k = kernel::translate_compute(&sgpr_only_code, opts_flat, &cs).expect("sgpr-only translate");
            validate::validate(&k.dxil).expect("sgpr-only validate");
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&k.dxil).expect("sgpr-only disasm");
                let (unif, nonunif) = count_handles(&dis);
                assert!(
                    unif >= 2 && nonunif == 0,
                    "SGPR-only MUBUF/FLAT must emit nonuniform=false directly (unif={unif}, nonunif={nonunif}):\n{dis}"
                );
                assert!(
                    !dis.contains("@dx.op.waveActiveAllEqual"),
                    "SGPR-only MUBUF/FLAT must not emit waveActiveAllEqual:\n{dis}"
                );
                assert!(!dis.contains("phi %dx.types.Handle"), "no Handle phi:\n{dis}");
            }
        }

        // (b) Unbounded VGPR-indexed MUBUF (`s2 = u32::MAX`) + FLAT (window depends on v0 = tid.x):
        //     `wave_uniform_handles` ON emits `waveActiveAllEqual` + `waveReadLaneFirst` +
        //     both uniform and non-uniform handle branches with zero `phi %dx.types.Handle`;
        //     `UCL_WAVE_UNIFORM_HANDLES=0` reverts cleanly to `nonuniform=true` only.
        let mut vgpr_code = Vec::new();
        for (name, enc, fields, lit) in [
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 193)][..], None),
            ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 0)][..], None),
            (
                "BUFFER_LOAD_DWORD",
                "ENC_MUBUF",
                &[("VDATA", 2), ("VADDR", 1), ("SRSRC", 0), ("SOFFSET", 128), ("OFFEN", 1)],
                None,
            ),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 257)], None),
            ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 0), ("VSRC1", 0)], None),
            (
                "GLOBAL_STORE_DWORD",
                "ENC_FLAT_GLBL",
                &[("ADDR", 4), ("DATA", 2), ("SADDR", 0x7D), ("OFFSET", 0)],
                None,
            ),
            ("S_ENDPGM", "ENC_SOPP", &[], None),
        ] {
            vgpr_code.extend(encode(name, enc, fields, lit).unwrap());
        }

        for (label, opts) in [("flat", opts_flat), ("guarded", opts_guarded)] {
            let _uh = recomp::emit::set_uniform_mem_handles_for_test(true);
            let k_on = {
                let _wh = recomp::emit::set_wave_uniform_handles_for_test(true);
                kernel::translate_compute(&vgpr_code, opts, &cs).expect(label)
            };
            validate::validate(&k_on.dxil).expect("vgpr wave-hoist validate");

            let k_off = {
                let _wh = recomp::emit::set_wave_uniform_handles_for_test(false);
                kernel::translate_compute(&vgpr_code, opts, &cs).expect(label)
            };
            validate::validate(&k_off.dxil).expect("vgpr wave-hoist opt-out validate");

            if recomp::dxc::location().is_ok() {
                let dis_on = validate::disassemble(&k_on.dxil).expect("dis_on");
                let (unif_on, nonunif_on) = count_handles(&dis_on);
                assert!(
                    dis_on.contains("@dx.op.waveActiveAllEqual."),
                    "{label}: expected waveActiveAllEqual in ON DXIL:\n{dis_on}"
                );
                assert!(
                    dis_on.contains("@dx.op.waveReadLaneFirst."),
                    "{label}: expected waveReadLaneFirst in ON DXIL:\n{dis_on}"
                );
                assert!(
                    unif_on >= 2 && nonunif_on >= 2,
                    "{label}: expected both fast (uniform) and slow (nonuniform) handle branches (unif={unif_on}, nonunif={nonunif_on}):\n{dis_on}"
                );
                assert!(
                    !dis_on.contains("phi %dx.types.Handle"),
                    "{label}: must NEVER emit phi on %dx.types.Handle:\n{dis_on}"
                );

                let dis_off = validate::disassemble(&k_off.dxil).expect("dis_off");
                let (unif_off, nonunif_off) = count_handles(&dis_off);
                assert!(
                    !dis_off.contains("@dx.op.waveActiveAllEqual."),
                    "{label}: UCL_WAVE_UNIFORM_HANDLES=0 must not emit waveActiveAllEqual:\n{dis_off}"
                );
                assert!(
                    !dis_off.contains("@dx.op.waveReadLaneFirst."),
                    "{label}: UCL_WAVE_UNIFORM_HANDLES=0 must not emit waveReadLaneFirst:\n{dis_off}"
                );
                assert_eq!(
                    unif_off, 1,
                    "{label}: SGPR-uniform unbounded MUBUF gets 1 WaveAllSame uniform fast-path handle while 64-bit VGPR store stays non-uniform:\n{dis_off}"
                );
                assert!(nonunif_off >= 2, "{label}: UCL_WAVE_UNIFORM_HANDLES=0 must keep nonuniform handles:\n{dis_off}");
            }
        }
    }

    #[test]
    fn guarded_sgpr_window_flat_load_does_not_mark_nonuniform_false() {
        use super::super::kernel::{self, KernelOptions};
        use super::super::validate;
        use crate::gpu::rdna2::encode;
        use crate::gpu::recomp::{self, CsInterface, HEAP_FLAT, HEAP_WINDOWS};

        let cs = CsInterface {
            threads: [64, 1, 1],
            user_sgprs: 8,
            tgid: [false; 3],
            tg_size: false,
            tid_components: 1,
            lds_bytes: None,
        };
        let opts_flat = KernelOptions {
            wave64: false,
            split: false,
            mem_windows: 4 | HEAP_WINDOWS | HEAP_FLAT,
            sampler_base: 0,
        };
        let count_handles = |dis: &str| -> (usize, usize) {
            let unif = dis
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 false)"))
                .count();
            let nonunif = dis
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 true)"))
                .count();
            (unif, nonunif)
        };

        // Guarded (`EXEC` partially masked via `S_AND_SAVEEXEC_B32`) `MUBUF` + `FLAT` loads
        // with SGPR-uniform `window_hi` (`s[0..3]` / `s[4..5]` from `io`):
        // `safe = sel(ok, w, 0)` is lane-divergent, so it must NOT emit bare `nonuniform=false`.
        // Sink both loaded values via a VGPR-addressed `GLOBAL_STORE_DWORD` (`v[6..7]` from `v0`)
        // so DCE keeps both loads without introducing an SGPR-uniform store handle.
        let mut guarded_code = Vec::new();
        for (name, enc, fields) in [
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)][..]),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 6)][..]),
            ("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 144), ("VSRC1", 0)][..]),
            ("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 106)][..]),
            ("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 1), ("SRSRC", 0), ("SOFFSET", 128), ("IDXEN", 1)][..]),
            ("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 4), ("ADDR", 3), ("SADDR", 4)][..]),
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 8)][..]),
            ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 256 + 4), ("VSRC1", 2)][..]),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 256)][..]),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 256)][..]),
            ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 2), ("SADDR", 0x7D)][..]),
            ("S_ENDPGM", "ENC_SOPP", &[][..]),
        ] {
            guarded_code.extend(encode(name, enc, fields, None).unwrap());
        }

        // Unguarded (`EXEC` = all-ones / const-1) `MUBUF` + `FLAT` loads with the same SGPR-uniform
        // `window_hi` must still emit `nonuniform=false` directly.
        let mut unguarded_code = Vec::new();
        for (name, enc, fields) in [
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)][..]),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 6)][..]),
            ("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 1), ("SRSRC", 0), ("SOFFSET", 128), ("IDXEN", 1)][..]),
            ("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 4), ("ADDR", 3), ("SADDR", 4)][..]),
            ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 256 + 4), ("VSRC1", 2)][..]),
            ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 3), ("DATA", 2), ("SADDR", 4)][..]),
            ("S_ENDPGM", "ENC_SOPP", &[][..]),
        ] {
            unguarded_code.extend(encode(name, enc, fields, None).unwrap());
        }

        let _uh = recomp::emit::set_uniform_mem_handles_for_test(true);
        {
            let _wh = recomp::emit::set_wave_uniform_handles_for_test(false);
            let k_guarded = kernel::translate_compute(&guarded_code, opts_flat, &cs).expect("guarded translate (wh=0)");
            validate::validate(&k_guarded.dxil).expect("guarded validate (wh=0)");
            let k_unguarded = kernel::translate_compute(&unguarded_code, opts_flat, &cs).expect("unguarded translate (wh=0)");
            validate::validate(&k_unguarded.dxil).expect("unguarded validate (wh=0)");
            if recomp::dxc::location().is_ok() {
                let dis_g = validate::disassemble(&k_guarded.dxil).expect("guarded disasm (wh=0)");
                let (unif_g, nonunif_g) = count_handles(&dis_g);
                // Guarded (`EXEC` masked) `MUBUF` + `FLAT` loads with wave-uniform `window_hi`
                // keep `safe = sel(inside, w, 0)` uniform (`nonuniform=false`) while clamping
                // byte offsets to `0` on `!ok` lanes (`select i1 ..., i32 ..., i32 0`).
                assert!(
                    unif_g >= 2,
                    "guarded MUBUF/FLAT loads with SGPR-uniform window_hi must keep uniform handles (unif={unif_g}, nonunif={nonunif_g}):\n{dis_g}"
                );
                assert!(
                    dis_g.contains("select i1") && dis_g.contains(", i32 0"),
                    "guarded MUBUF/FLAT loads must still clamp OOB/inactive offsets to 0:\n{dis_g}"
                );

                let dis_u = validate::disassemble(&k_unguarded.dxil).expect("unguarded disasm (wh=0)");
                let (unif_u, nonunif_u) = count_handles(&dis_u);
                assert!(
                    unif_u >= 2 && nonunif_u == 0,
                    "unguarded MUBUF/FLAT loads with SGPR-uniform window_hi must emit nonuniform=false:\n{dis_u}"
                );
            }
        }
        {
            let _wh = recomp::emit::set_wave_uniform_handles_for_test(true);
            let k_guarded = kernel::translate_compute(&guarded_code, opts_flat, &cs).expect("guarded translate (wh=1)");
            validate::validate(&k_guarded.dxil).expect("guarded validate (wh=1)");
            let k_unguarded = kernel::translate_compute(&unguarded_code, opts_flat, &cs).expect("unguarded translate (wh=1)");
            validate::validate(&k_unguarded.dxil).expect("unguarded validate (wh=1)");
            if recomp::dxc::location().is_ok() {
                let dis_g = validate::disassemble(&k_guarded.dxil).expect("guarded disasm (wh=1)");
                let (unif_g, _) = count_handles(&dis_g);
                assert!(
                    unif_g >= 2,
                    "guarded MUBUF/FLAT loads with wave_uniform_handles=1 must keep uniform handles:\n{dis_g}"
                );

                let dis_u = validate::disassemble(&k_unguarded.dxil).expect("unguarded disasm (wh=1)");
                let (unif_u, nonunif_u) = count_handles(&dis_u);
                assert!(
                    unif_u >= 2 && nonunif_u == 0 && !dis_u.contains("@dx.op.waveActiveAllEqual."),
                    "unguarded MUBUF/FLAT loads must emit nonuniform=false directly without waveActiveAllEqual:\n{dis_u}"
                );
            }
        }
    }

    #[test]
    fn gpu_w4_fmt_pack_replicated_scalar_dedup_and_bit_exact() {
        use super::super::kernel::{self, KernelOptions};
        use super::super::validate;
        use crate::gpu::rdna2::encode;
        use crate::gpu::recomp::{self, runner, CsInterface, KERNEL_SGPRS};

        let cs = CsInterface {
            threads: [32, 1, 1],
            user_sgprs: 8,
            tid_components: 1,
            ..Default::default()
        };
        let opts = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };

        // Replicated scalar: load 1 f32 per lane from `mem[tid]` into v1, copy `v2 = v3 = v4 = v1`
        // (same SSA value across all 4 channels!), and store via dynamic `BUFFER_STORE_FORMAT_XYZW`
        // to V# `s[0..3]` at index `v0`.
        let repl_code: Vec<u8> = [
            encode("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)], None).unwrap(),
            encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None).unwrap(),
            encode("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 1), ("ADDR", 6), ("SADDR", 125)], None).unwrap(),
            encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 256 + 1)], None).unwrap(),
            encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 256 + 1)], None).unwrap(),
            encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 256 + 1)], None).unwrap(),
            encode("BUFFER_STORE_FORMAT_XYZW", "ENC_MUBUF", &[("VDATA", 1), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("IDXEN", 1)], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        // Distinct 4-channel control: loads 4 separate dwords via `GLOBAL_LOAD_DWORDX4` from
        // `mem[128 + tid*4 .. +3]` (4 distinct SSA Values that cannot CSE or deduplicate in
        // `fmt_pack`); when populated with 4 copies of `floats[tid]`, must match `repl_code`!
        let distinct_code: Vec<u8> = [
            encode("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 132), ("VSRC1", 0)], None).unwrap(), // tid * 16
            encode("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 255), ("VSRC1", 6)], Some(128 * 4)).unwrap(),
            encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None).unwrap(),
            encode("GLOBAL_LOAD_DWORDX4", "ENC_FLAT_GLBL", &[("VDST", 1), ("ADDR", 6), ("SADDR", 125)], None).unwrap(),
            encode("BUFFER_STORE_FORMAT_XYZW", "ENC_MUBUF", &[("VDATA", 1), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("IDXEN", 1)], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        let k_repl = kernel::translate_compute(&repl_code, opts, &cs).expect("translate repl fmt_pack");
        let k_dist = kernel::translate_compute(&distinct_code, opts, &cs).expect("translate distinct fmt_pack");
        validate::validate(&k_repl.dxil).expect("validate repl fmt_pack");
        validate::validate(&k_dist.dxil).expect("validate distinct fmt_pack");

        if recomp::dxc::location().is_ok() {
            let dis_repl = validate::disassemble(&k_repl.dxil).expect("disasm repl");
            let dis_dist = validate::disassemble(&k_dist.dxil).expect("disasm dist");
            let f16_repl = dis_repl.matches("call i32 @dx.op.legacyF32ToF16(").count();
            let f16_dist = dis_dist.matches("call i32 @dx.op.legacyF32ToF16(").count();
            assert_eq!(
                f16_repl, 1,
                "replicated-scalar fmt_pack must emit legacyF32ToF16 once, not 4x (got {f16_repl}):\n{dis_repl}"
            );
            assert_eq!(
                f16_dist, 4,
                "distinct 4-channel fmt_pack baseline should emit 4 legacyF32ToF16 calls (got {f16_dist})"
            );
        }

        if runner::wave32_supported() != Ok(true) {
            return runner::skip_test("no wave32");
        }

        // Inputs covering 0, -0, +1, -1, 0.5, -0.5, >1, <-1, tiny, NaN, +Inf, -Inf, fractional values.
        let floats: [f32; 32] = std::array::from_fn(|i| match i {
            0 => 0.0,
            1 => -0.0,
            2 => 1.0,
            3 => -1.0,
            4 => 0.5,
            5 => -0.5,
            6 => 1.5,
            7 => -1.5,
            8 => 0.25,
            9 => 0.75,
            10 => 65504.0,
            11 => -65504.0,
            12 => 1.0e-5,
            13 => f32::NAN,
            14 => f32::INFINITY,
            15 => f32::NEG_INFINITY,
            _ => (i as f32 - 20.0) * 0.123_456,
        });
        let mut init_mem = vec![0xDEAD_BEEFu32; 256];
        for (i, &f) in floats.iter().enumerate() {
            let b = f.to_bits();
            init_mem[i] = b;
            for c in 0..4usize {
                init_mem[128 + i * 4 + c] = b;
            }
        }
        let selectors = 4u32 | (5 << 3) | (6 << 6) | (7 << 9);
        // Formats: 56=8_8_8_8_UNORM (4B), 57=8_8_8_8_SNORM (4B), 71=16_16_16_16_FLOAT (8B),
        //          36=10_11_11_FLOAT (4B), 50=2_10_10_10_UNORM (4B).
        for &(fmt, stride, label) in &[
            (56u32, 4u32, "8_8_8_8_UNORM"),
            (57, 4, "8_8_8_8_SNORM"),
            (71, 8, "16_16_16_16_FLOAT"),
            (36, 4, "10_11_11_FLOAT"),
            (50, 4, "2_10_10_10_UNORM"),
        ] {
            let mut io = [0u32; KERNEL_SGPRS];
            io[0] = 32 * 4; // output starts at dword 32
            io[1] = stride << 16;
            io[2] = 32;
            io[3] = selectors | (fmt << 12);
            let out_repl = runner::dispatch(&k_repl.dxil, [1, 1, 1], &io, &init_mem).unwrap();
            let out_dist = runner::dispatch(&k_dist.dxil, [1, 1, 1], &io, &init_mem).unwrap();
            let words = (32 * stride / 4) as usize;
            assert_eq!(
                &out_repl[32..32 + words],
                &out_dist[32..32 + words],
                "{label} (fmt={fmt}): replicated-scalar fmt_pack must match distinct 4-channel pack bit-for-bit"
            );
            // Sanity-check known values for 8_8_8_8_UNORM (0.0 -> 0x00000000, 1.0 -> 0xFFFFFFFF)
            // and 16_16_16_16_FLOAT (1.0 -> 0x3C00_3C00 x2).
            if fmt == 56 {
                assert_eq!(out_repl[32], 0x0000_0000);
                assert_eq!(out_repl[32 + 2], 0xFFFF_FFFF);
            } else if fmt == 71 {
                assert_eq!(out_repl[32 + 2 * 2], 0x3C00_3C00);
                assert_eq!(out_repl[32 + 2 * 2 + 1], 0x3C00_3C00);
            }
        }
    }

    #[test]
    fn gpu_w5_bounded_mubuf_uniform_window_and_single_handle_float_minmax() {
        use super::super::kernel::{self, KernelOptions};
        use super::super::validate;
        use crate::gpu::rdna2::encode;
        use crate::gpu::recomp::{self, runner, CsInterface, HEAP_FLAT, HEAP_WINDOWS, KERNEL_SGPRS};

        let cs = CsInterface {
            threads: [32, 1, 1],
            user_sgprs: 8,
            tid_components: 1,
            ..Default::default()
        };
        let opts_heap = KernelOptions {
            wave64: false,
            split: false,
            mem_windows: 4 | HEAP_WINDOWS | HEAP_FLAT,
            sampler_base: 0,
        };
        let count_handles = |dis: &str| -> (usize, usize) {
            let unif = dis
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 false)"))
                .count();
            let nonunif = dis
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 true)"))
                .count();
            (unif, nonunif)
        };

        // 1. Bounded vs wrapping MUBUF with VGPR `IDXEN=1` (`v0 = tid.x`):
        //    (a) Statically bounded non-wrapping (`d0=0, stride=4, d2=32`) -> uniform handle directly!
        let static_bounded: Vec<u8> = [
            encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 128)], None).unwrap(),
            encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 255)], Some(4u32 << 16)).unwrap(),
            encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 160)], None).unwrap(), // 32
            encode("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("IDXEN", 1)], None).unwrap(),
            encode("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("IDXEN", 1), ("OFFSET", 128)], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        //    (b) Statically unbounded (`d2 = u32::MAX`) and statically wrapping (`d0 = 0xFFFF_F000, d2 = 0x2000`):
        //        must fail closed to `nonuniform=true` (0 uniform handles when wave_uniform_handles=0).
        let static_unbounded: Vec<u8> = [
            encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 128)], None).unwrap(),
            encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 255)], Some(4u32 << 16)).unwrap(),
            encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 193)], None).unwrap(), // u32::MAX
            encode("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("IDXEN", 1)], None).unwrap(),
            encode("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("IDXEN", 1), ("OFFSET", 128)], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();
        let static_wrapping: Vec<u8> = [
            encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 255)], Some(0xFFFF_F000u32)).unwrap(),
            encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 128)], None).unwrap(), // stride = 0
            encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 255)], Some(0x2000u32)).unwrap(),
            encode("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("OFFEN", 1)], None).unwrap(),
            encode("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("OFFEN", 1), ("OFFSET", 128)], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        //    (c) Dynamic user-SGPR MUBUF (`s[0..3]`): emits fast uniform branch (`no_carry`) + slow fallback.
        let dynamic_bounded: Vec<u8> = [
            encode("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("IDXEN", 1)], None).unwrap(),
            encode("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 0), ("SRSRC", 1), ("SOFFSET", 128), ("IDXEN", 1)], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        let _uh = recomp::emit::set_uniform_mem_handles_for_test(true);
        let _wh = recomp::emit::set_wave_uniform_handles_for_test(false);
        let k_sb = kernel::translate_compute(&static_bounded, opts_heap, &cs).expect("static bounded");
        let k_su = kernel::translate_compute(&static_unbounded, opts_heap, &cs).expect("static unbounded");
        let k_sw = kernel::translate_compute(&static_wrapping, opts_heap, &cs).expect("static wrapping");
        let k_db = kernel::translate_compute(&dynamic_bounded, opts_heap, &cs).expect("dynamic bounded");
        for (lbl, k) in [("sb", &k_sb), ("su", &k_su), ("sw", &k_sw), ("db", &k_db)] {
            validate::validate(&k.dxil).expect(lbl);
        }
        if recomp::dxc::location().is_ok() {
            let dis_sb = validate::disassemble(&k_sb.dxil).unwrap();
            let (u_sb, nu_sb) = count_handles(&dis_sb);
            assert!(
                u_sb >= 1 && nu_sb == 0 && !dis_sb.contains("@dx.op.waveActiveAllEqual."),
                "statically bounded MUBUF must emit uniform handle directly (u={u_sb}, nu={nu_sb}):\n{dis_sb}"
            );
            for (lbl, k) in [("unbounded_u32_max", &k_su), ("wrapping_d0_lim", &k_sw)] {
                let dis = validate::disassemble(&k.dxil).unwrap();
                let (u, nu) = count_handles(&dis);
                assert!(
                    u >= 2 && nu >= 2,
                    "{lbl}: SGPR-uniform base_w emits WaveAllSame uniform fast path + slow fallback (u={u}, nu={nu}):\n{dis}"
                );
                assert!(
                    dis.contains("@dx.op.waveAllTrue(") && !dis.contains("@dx.op.waveActiveAllEqual."),
                    "{lbl}: must use waveAllTrue without waveActiveAllEqual:\n{dis}"
                );
            }
            // Truly non-uniform 64-bit VGPR GLOBAL access must still fail closed (`u == 0`).
            let truly_vgpr: Vec<u8> = [
                encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 256)], None).unwrap(),
                encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 256)], None).unwrap(),
                encode("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 2), ("ADDR", 4), ("SADDR", 0x7D)], None).unwrap(),
                encode("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 4), ("DATA", 2), ("SADDR", 0x7D)], None).unwrap(),
                encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
            ]
            .concat();
            let k_vg = kernel::translate_compute(&truly_vgpr, opts_heap, &cs).expect("truly vgpr");
            validate::validate(&k_vg.dxil).expect("validate truly vgpr");
            let dis_vg = validate::disassemble(&k_vg.dxil).unwrap();
            let (u_vg, nu_vg) = count_handles(&dis_vg);
            assert_eq!(u_vg, 0, "truly VGPR 64-bit address must fail closed (u={u_vg}, nu={nu_vg}):\n{dis_vg}");
            assert!(nu_vg >= 2, "truly VGPR 64-bit address must keep nonuniform handles:\n{dis_vg}");
            let dis_db = validate::disassemble(&k_db.dxil).unwrap();
            let (u_db, nu_db) = count_handles(&dis_db);
            assert!(
                u_db >= 2 && nu_db >= 2,
                "dynamic bounded MUBUF must emit fast uniform branch + slow fallback (u={u_db}, nu={nu_db}):\n{dis_db}"
            );
        }

        // 2. Single-handle `float_minmax_mem`: verify `GLOBAL_ATOMIC_FMIN` and `GLOBAL_ATOMIC_FMAX`
        //    under 16 heap windows emit exactly ONE `createHandleFromHeap` (not 2 duplicate lookups!).
        let build_fminmax_code = |op: &str| -> Vec<u8> {
            [
                // Input float from s0 (or per-lane mem[tid]), atomic into mem[0] (offset 0)
                encode("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 130), ("VSRC1", 0)], None).unwrap(),
                encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 128)], None).unwrap(),
                encode("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 3), ("ADDR", 4), ("SADDR", 125)], None).unwrap(),
                encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 255)], Some(32 * 4)).unwrap(),
                encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None).unwrap(),
                encode(op, "ENC_FLAT_GLBL", &[("VDST", 8), ("ADDR", 6), ("DATA", 3), ("SADDR", 125), ("GLC", 1)], None).unwrap(),
                encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
            ]
            .concat()
        };
        let atomic_only_code = |op: &str| -> Vec<u8> {
            [
                encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 128)], None).unwrap(),
                encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None).unwrap(),
                encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 0)], None).unwrap(),
                encode(op, "ENC_FLAT_GLBL", &[("VDST", 8), ("ADDR", 6), ("DATA", 3), ("SADDR", 125), ("GLC", 1)], None).unwrap(),
                encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
            ]
            .concat()
        };
        let opts_16heap = KernelOptions {
            wave64: false,
            split: false,
            mem_windows: 16 | HEAP_WINDOWS | HEAP_FLAT,
            sampler_base: 0,
        };
        let opts_1win = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        for op in ["GLOBAL_ATOMIC_FMIN", "GLOBAL_ATOMIC_FMAX"] {
            let k_h = kernel::translate_compute(&atomic_only_code(op), opts_16heap, &cs).expect(op);
            validate::validate(&k_h.dxil).expect(op);
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&k_h.dxil).unwrap();
                let handles = dis.matches("call %dx.types.Handle @dx.op.createHandleFromHeap(").count();
                assert_eq!(
                    handles, 1,
                    "{op}: consolidated float_minmax_mem must perform exactly 1 heap handle lookup (got {handles}):\n{dis}"
                );
            }
        }

        // 3. Live RTX 3060 GPU verification for bounded MUBUF + float_minmax_mem ordering.
        if runner::wave32_supported() != Ok(true) {
            return runner::skip_test("no wave32");
        }

        // 3a. Bounded MUBUF (1-window runner test exercising `no_carry` / OOB clamping)
        let k_db_1 = kernel::translate_compute(&dynamic_bounded, opts_1win, &cs).expect("db 1win");
        let mut init_m = vec![0xDEAD_BEEFu32; 64];
        for i in 0..32usize {
            init_m[i] = 0x1000 + i as u32;
        }
        let mut io = [0u32; KERNEL_SGPRS];
        io[0] = 0;
        io[1] = 4 << 16;
        io[2] = 20; // lanes 20..31 are OOB -> must read 0!
        io[4] = 32 * 4;
        io[5] = 4 << 16;
        io[6] = 32;
        let out_m = runner::dispatch(&k_db_1.dxil, [1, 1, 1], &io, &init_m).unwrap();
        for i in 0..32usize {
            let want = if i < 20 { 0x1000 + i as u32 } else { 0 };
            assert_eq!(out_m[32 + i], want, "bounded MUBUF lane {i}");
        }

        // 3b. `GLOBAL_ATOMIC_FMIN` & `GLOBAL_ATOMIC_FMAX`: positive, negative, -0.0, +0.0, ±Inf, NaN.
        let k_fmin = kernel::translate_compute(&build_fminmax_code("GLOBAL_ATOMIC_FMIN"), opts_1win, &cs).expect("fmin");
        let k_fmax = kernel::translate_compute(&build_fminmax_code("GLOBAL_ATOMIC_FMAX"), opts_1win, &cs).expect("fmax");
        validate::validate(&k_fmin.dxil).expect("validate fmin");
        validate::validate(&k_fmax.dxil).expect("validate fmax");

        let cases: &[(&str, f32, &[f32], u32, u32)] = &[
            // (label, init, lane values, expected fmin bits, expected fmax bits)
            ("mixed_neg_pos", 5.0, &[-2.5, -10.25, 0.0, 3.5, 42.0, -0.125], (-10.25f32).to_bits(), 42.0f32.to_bits()),
            ("all_negative", -1.0, &[-0.25, -3.5, -100.0, -0.5], (-100.0f32).to_bits(), (-0.25f32).to_bits()),
            ("signed_zeros", 0.0, &[-0.0, 0.0], (-0.0f32).to_bits(), 0.0f32.to_bits()),
            ("infinities", 1.0, &[f32::NEG_INFINITY, f32::INFINITY, -5.0, 5.0], f32::NEG_INFINITY.to_bits(), f32::INFINITY.to_bits()),
            // Positive inputs against initial +NaN (`0x7FC0_0000`): IMin(0x7FC00000, pos) = pos!
            ("init_nan_pos_min", f32::from_bits(0x7FC0_0000), &[2.0, 0.5, 10.0], 0.5f32.to_bits(), 0x7FC0_0000),
        ];
        for &(label, init_v, vals, want_min, want_max) in cases {
            let mut mem = vec![0u32; 40];
            for i in 0..32usize {
                mem[i] = vals[i % vals.len()].to_bits();
            }
            mem[32] = init_v.to_bits();
            let got_min = runner::dispatch(&k_fmin.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &mem).unwrap()[32];
            let got_max = runner::dispatch(&k_fmax.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &mem).unwrap()[32];
            assert_eq!(got_min, want_min, "GLOBAL_ATOMIC_FMIN {label}: got={got_min:#010x} want={want_min:#010x}");
            assert_eq!(got_max, want_max, "GLOBAL_ATOMIC_FMAX {label}: got={got_max:#010x} want={want_max:#010x}");
        }
    }

    #[test]
    fn p2_p3_aligned_st_bytes_fast_path_and_phi_carried_uniform_vsharp() {
        use super::super::kernel::{self, KernelOptions};
        use super::super::validate;
        use crate::gpu::rdna2::encode;
        use crate::gpu::recomp::{self, CsInterface, HEAP_FLAT, HEAP_WINDOWS};

        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        let cs = CsInterface {
            threads: [32, 1, 1],
            user_sgprs: 8,
            tgid: [false; 3],
            tg_size: false,
            tid_components: 1,
            lds_bytes: None,
        };
        let opts_heap = KernelOptions {
            wave64: false,
            split: false,
            mem_windows: 4 | HEAP_WINDOWS | HEAP_FLAT,
            sampler_base: 0,
        };
        let count_handles = |dis: &str| -> (usize, usize) {
            let unif = dis
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 false)"))
                .count();
            let nonunif = dis
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 true)"))
                .count();
            (unif, nonunif)
        };

        // 1. P2: Statically 2B-aligned `BUFFER_STORE_SHORT` (`n == 2`, `v1 = v0 << 1`, `d0 = 0`, `stride = 0`,
        //    `d2 = 128`) under `native_16bit_store = true` emits `rawBufferStore.i16` with ZERO atomics!
        let short_aligned: Vec<u8> = [
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 128)]),
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 128)]),
            encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 255)], Some(128)).unwrap(),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 129), ("VSRC1", 0)]), // v0 << 1 (2B aligned!)
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 133)]),
            ins("BUFFER_STORE_SHORT", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 1), ("SRSRC", 0), ("SOFFSET", 128), ("OFFEN", 1)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        {
            let _n16 = recomp::emit::set_native_16bit_store_for_test(true);
            let _uh = recomp::emit::set_uniform_mem_handles_for_test(true);
            let k = kernel::translate_compute(&short_aligned, opts_heap, &cs).expect("aligned short store");
            validate::validate(&k.dxil).expect("validate aligned short store");
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&k.dxil).expect("disasm aligned short store");
                assert!(
                    dis.contains("@dx.op.rawBufferStore.i16("),
                    "statically 2B-aligned BUFFER_STORE_SHORT must emit rawBufferStore.i16:\n{dis}"
                );
                assert!(
                    !dis.contains("@dx.op.atomicBinOp."),
                    "statically 2B-aligned BUFFER_STORE_SHORT must emit 0 atomics:\n{dis}"
                );
                let (u, nu) = count_handles(&dis);
                assert_eq!((u, nu), (1, 0), "bounded aligned short store must use 1 uniform handle:\n{dis}");
            }
        }

        // 2. P3: Loop-carried `Op::Phi` SGPR-uniform `V#` (`s0` incremented by 16 per uniform loop iter):
        //    `sreg` + `sgprs_uniform_for` recognizes the phi-carried `V#` as uniform -> fast uniform handle
        //    with ZERO `waveActiveAllEqual`!
        let phi_loop_body = [
            ins("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("IDXEN", 1)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 256 + 3), ("VSRC1", 2)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 144)]), // s0 += 16 (phi!)
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 4), ("SSRC0", 4), ("SSRC1", 129)]),
            ins("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 4), ("SSRC1", 132)]),          // s4 < 4
        ]
        .concat();
        let phi_back = (-((phi_loop_body.len() as i64 + 4) / 4)) as u16 as u64;
        let mut phi_vsharp = [
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 128)]),
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 128)]),
        ]
        .concat();
        phi_vsharp.extend_from_slice(&phi_loop_body);
        phi_vsharp.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", phi_back)], None).unwrap());
        phi_vsharp.extend_from_slice(&[
            ins("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 3), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("IDXEN", 1)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat());
        {
            let _uh = recomp::emit::set_uniform_mem_handles_for_test(true);
            let _wh = recomp::emit::set_wave_uniform_handles_for_test(false);
            let k = kernel::translate_compute(&phi_vsharp, opts_heap, &cs).expect("phi-carried V#");
            validate::validate(&k.dxil).expect("validate phi-carried V#");
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&k.dxil).expect("disasm phi-carried V#");
                let (u, _) = count_handles(&dis);
                assert!(
                    u >= 2,
                    "loop-carried Op::Phi SGPR-uniform V# must emit uniform fast-path handles (u={u}):\n{dis}"
                );
                assert!(
                    !dis.contains("@dx.op.waveActiveAllEqual."),
                    "phi-carried V# must not emit waveActiveAllEqual:\n{dis}"
                );
            }
        }

        // 3. P3 Tier-2 static offset range bound: unbounded raw `V#` (`d2 = u32::MAX`) with masked small
        //    VGPR offset `v1 = (v0 & 0xFF) << 2` (max 1020 B) emits pure SGPR-uniform `no_carry`
        //    (`BoundedFast::Uniform`) with ZERO `waveAllTrue` and ZERO `waveActiveAllEqual`!
        let tier2_code: Vec<u8> = [
            encode("S_AND_B32", "ENC_SOP2", &[("SDST", 1), ("SSRC0", 1), ("SSRC1", 255)], Some(0xFFFF)).unwrap(),
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 193)]), // d2 = u32::MAX
            encode("V_AND_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 255), ("VSRC1", 0)], Some(0xFF)).unwrap(),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 1)]), // <= 1020
            ins("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 1), ("SRSRC", 0), ("SOFFSET", 128), ("OFFEN", 1)]),
            ins("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 1), ("SRSRC", 0), ("SOFFSET", 128), ("OFFEN", 1), ("OFFSET", 16)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        {
            let _uh = recomp::emit::set_uniform_mem_handles_for_test(true);
            let _wh = recomp::emit::set_wave_uniform_handles_for_test(false);
            let k = kernel::translate_compute(&tier2_code, opts_heap, &cs).expect("tier2 static range");
            validate::validate(&k.dxil).expect("validate tier2 static range");
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&k.dxil).expect("disasm tier2 static range");
                let (u, _) = count_handles(&dis);
                assert!(
                    u >= 2,
                    "d2=u32::MAX with masked small offset must emit SGPR-uniform fast-path handles (u={u}):\n{dis}"
                );
                assert!(
                    !dis.contains("@dx.op.waveAllTrue(") && !dis.contains("@dx.op.waveActiveAllEqual."),
                    "Tier-2 static range bound must need ZERO wave intrinsics:\n{dis}"
                );
            }
        }
    }

    #[test]
    fn format_store_aligned_fast_path_and_misaligned_fallback_parity() {
        use super::super::kernel::{self, KernelOptions};
        use super::super::validate;
        use crate::gpu::rdna2::encode;
        use crate::gpu::recomp::{self, runner, CsInterface, HEAP_FLAT, HEAP_WINDOWS, KERNEL_SGPRS};

        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        let cs = CsInterface {
            threads: [32, 1, 1],
            user_sgprs: 8,
            tid_components: 1,
            ..Default::default()
        };
        let opts_heap = KernelOptions {
            wave64: false,
            split: false,
            mem_windows: 4 | HEAP_WINDOWS | HEAP_FLAT,
            sampler_base: 0,
        };
        let opts_1win = KernelOptions {
            wave64: false,
            split: false,
            mem_windows: 1,
            sampler_base: 0,
        };

        // 1. Statically 4B-aligned MTBUF `FormatStore` for 4/8/12/16B raw32 + `8_8_8_8_UNORM`:
        //    `d0 = 0`, `stride = 0`, `d2 = 512`, `v1 = v0 << 4` (16B aligned) -> direct
        //    `rawBufferStore.i32` with 0 atomics, 0 `legacyF32ToF16`, and 0 `switch`!
        for &(fmt, mask, label) in &[
            (22u64, 1u8, "32_FLOAT"),
            (64, 3, "32_32_FLOAT"),
            (74, 7, "32_32_32_FLOAT"),
            (77, 15, "32_32_32_32_FLOAT"),
            (56, 1, "8_8_8_8_UNORM"),
        ] {
            let aligned_mtbuf: Vec<u8> = [
                ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 128)]),
                ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 128)]),
                encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 255)], Some(512)).unwrap(),
                ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 3), ("SSRC0", 128)]),
                ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 132), ("VSRC1", 0)]), // tid * 16
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 242)]), // 1.0f
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 240)]), // 0.5f
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 128)]), // 0.0f
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 242)]), // 1.0f
                ins(
                    "TBUFFER_STORE_FORMAT_XYZW",
                    "ENC_MTBUF",
                    &[
                        ("VDATA", 2),
                        ("VADDR", 1),
                        ("SRSRC", 0),
                        ("SOFFSET", 128),
                        ("OFFEN", 1),
                        ("FORMAT", fmt),
                    ],
                ),
                ins("S_ENDPGM", "ENC_SOPP", &[]),
            ]
            .concat();
            let k = kernel::translate_compute(&aligned_mtbuf, opts_heap, &cs).expect(label);
            validate::validate(&k.dxil).expect(label);
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&k.dxil).expect(label);
                let pat = format!("i8 {mask}, i32 4)");
                assert!(
                    dis.contains(&pat),
                    "{label}: statically aligned FormatStore must emit direct rawBufferStore mask {mask}:\n{dis}"
                );
                assert!(
                    !dis.contains("@dx.op.atomicBinOp."),
                    "{label}: statically aligned FormatStore must emit 0 atomics:\n{dis}"
                );
                assert!(
                    !dis.contains("@dx.op.legacyF32ToF16("),
                    "{label}: raw32/rgba8_unorm fast path must emit 0 legacyF32ToF16:\n{dis}"
                );
                assert!(
                    !dis.contains("switch i32 "),
                    "{label}: statically aligned constant-width FormatStore must emit 0 switches:\n{dis}"
                );
            }
        }

        // 2. Runtime-unaligned vs aligned `TBUFFER_STORE_FORMAT_XYZW` (4B/8B/16B) and dynamic
        //    `BUFFER_STORE_FORMAT_XYZW` (`raw32` + `8_8_8_8_UNORM` + fallback `16_16_16_16_FLOAT`):
        //    byte offset `v1 = v0 * 24 + s4` (`s4 ∈ 0..4` tests aligned AND misaligned runtime paths!)
        //    with `s2 = 24 * 16` so lanes 16..31 are OOB and must preserve sentinel bytes.
        let build_dyn_fmt = |mtbuf_fmt: Option<u64>| -> Vec<u8> {
            let store = match mtbuf_fmt {
                Some(fmt) => ins(
                    "TBUFFER_STORE_FORMAT_XYZW",
                    "ENC_MTBUF",
                    &[
                        ("VDATA", 2),
                        ("VADDR", 1),
                        ("SRSRC", 0),
                        ("SOFFSET", 128),
                        ("OFFEN", 1),
                        ("FORMAT", fmt),
                    ],
                ),
                None => ins(
                    "BUFFER_STORE_FORMAT_XYZW",
                    "ENC_MUBUF",
                    &[("VDATA", 2), ("VADDR", 1), ("SRSRC", 0), ("SOFFSET", 128), ("OFFEN", 1)],
                ),
            };
            [
                // v1 = tid * 24 + s4
                encode("V_MUL_LO_U32", "ENC_VOP3", &[("VDST", 1), ("SRC0", 256), ("SRC1", 128 + 24)], None).unwrap(),
                ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 4), ("VSRC1", 1)]),
                // Load 4 distinct payload dwords per lane from mem[256 + tid*4 .. +3]
                ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 132), ("VSRC1", 0)]),
                encode("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 255), ("VSRC1", 6)], Some(256 * 4)).unwrap(),
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
                ins("GLOBAL_LOAD_DWORDX4", "ENC_FLAT_GLBL", &[("VDST", 2), ("ADDR", 6), ("SADDR", 125)]),
                store,
                ins("S_ENDPGM", "ENC_SOPP", &[]),
            ]
            .concat()
        };

        let k_mt_32x4 = kernel::translate_compute(&build_dyn_fmt(Some(77)), opts_1win, &cs).expect("mt 32x4");
        let k_mt_rgba8 = kernel::translate_compute(&build_dyn_fmt(Some(56)), opts_1win, &cs).expect("mt rgba8");
        let k_mubuf_dyn = kernel::translate_compute(&build_dyn_fmt(None), opts_1win, &cs).expect("mubuf dyn");
        validate::validate(&k_mt_32x4.dxil).expect("validate mt 32x4");
        validate::validate(&k_mt_rgba8.dxil).expect("validate mt rgba8");
        validate::validate(&k_mubuf_dyn.dxil).expect("validate mubuf dyn");

        if recomp::dxc::location().is_ok() {
            let dis_mt = validate::disassemble(&k_mt_32x4.dxil).expect("disasm mt 32x4");
            assert!(
                dis_mt.contains("i8 15, i32 4)") && dis_mt.contains("@dx.op.atomicBinOp."),
                "unaligned-possible MTBUF 32x4 must emit direct aligned store + atomic RMW fallback:\n{dis_mt}"
            );
            let dis_r8 = validate::disassemble(&k_mt_rgba8.dxil).expect("disasm mt rgba8");
            assert!(
                !dis_r8.contains("@dx.op.legacyF32ToF16(") && dis_r8.contains("i8 1, i32 4)"),
                "MTBUF 8_8_8_8_UNORM must bypass general fmt_pack and emit 4B fast store:\n{dis_r8}"
            );
        }

        if runner::wave32_supported() != Ok(true) {
            return runner::skip_test("no wave32");
        }

        let mut init_mem = vec![0xDEAD_BEEFu32; 512];
        for lane in 0..32usize {
            let v: [f32; 4] = [
                (lane as f32) / 31.0,
                1.0 - (lane as f32) / 31.0,
                0.5,
                if lane & 1 == 0 { 0.0 } else { 1.0 },
            ];
            for c in 0..4usize {
                init_mem[256 + lane * 4 + c] = v[c].to_bits();
            }
        }
        let init_bytes: Vec<u8> = init_mem[..256].iter().flat_map(|w| w.to_le_bytes()).collect();
        let pack_unorm8 = |f: f32| -> u8 { (f.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8 };

        // Verify both aligned (off=0) and misaligned (off=1, 2, 3) stores + OOB clamping (lanes >= 16).
        for off in 0..4u32 {
            let mut io = [0u32; KERNEL_SGPRS];
            io[0] = 0;
            io[1] = 0; // stride = 0 (raw byte bounds check: off + nb <= d2)
            io[2] = 24 * 16; // lanes 0..15 in-bounds, lanes 16..31 OOB
            io[4] = off;

            // 2a. MTBUF 32_32_32_32_FLOAT (16B) vs dynamic MUBUF fmt=77
            io[3] = 4 | (5 << 3) | (6 << 6) | (7 << 9) | (77 << 12);
            let out_mt = runner::dispatch(&k_mt_32x4.dxil, [1, 1, 1], &io, &init_mem).unwrap();
            let out_dyn = runner::dispatch(&k_mubuf_dyn.dxil, [1, 1, 1], &io, &init_mem).unwrap();
            let got_mt: Vec<u8> = out_mt[..256].iter().flat_map(|w| w.to_le_bytes()).collect();
            let got_dyn: Vec<u8> = out_dyn[..256].iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut want = init_bytes.clone();
            for lane in 0..16usize {
                let pos = lane * 24 + off as usize;
                for c in 0..4usize {
                    want[pos + c * 4..pos + c * 4 + 4]
                        .copy_from_slice(&init_mem[256 + lane * 4 + c].to_le_bytes());
                }
            }
            assert_eq!(got_mt, want, "MTBUF 32x4 mismatch at off={off}");
            assert_eq!(got_dyn, want, "dynamic MUBUF raw32 (fmt=77) mismatch at off={off}");

            // 2b. MTBUF 8_8_8_8_UNORM (4B) vs dynamic MUBUF fmt=56
            io[3] = 4 | (5 << 3) | (6 << 6) | (7 << 9) | (56 << 12);
            let out_r8_mt = runner::dispatch(&k_mt_rgba8.dxil, [1, 1, 1], &io, &init_mem).unwrap();
            let out_r8_dyn = runner::dispatch(&k_mubuf_dyn.dxil, [1, 1, 1], &io, &init_mem).unwrap();
            let got_r8_mt: Vec<u8> = out_r8_mt[..256].iter().flat_map(|w| w.to_le_bytes()).collect();
            let got_r8_dyn: Vec<u8> = out_r8_dyn[..256].iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut want_r8 = init_bytes.clone();
            for lane in 0..16usize {
                let pos = lane * 24 + off as usize;
                for c in 0..4usize {
                    let f = f32::from_bits(init_mem[256 + lane * 4 + c]);
                    want_r8[pos + c] = pack_unorm8(f);
                }
            }
            assert_eq!(got_r8_mt, want_r8, "MTBUF 8_8_8_8_UNORM mismatch at off={off}");
            assert_eq!(got_r8_dyn, want_r8, "dynamic MUBUF 8_8_8_8_UNORM mismatch at off={off}");
        }

        // 3. Bit-exact GPU parity of `fmt_pack_rgba8_unorm` (fmt=56 fast path) against forced
        //    generic `fmt_pack` + `st_bytes` (fmt=14 `8_8_UNORM`, 2x 8-bit UNORM channels, both
        //    MTBUF and dynamic MUBUF generic fallback) on edge-case IEEE floats: NaN (quiet/
        //    payload/negative), <0, -0.0, +0.0, subnormal, 0.5/255 RNE ties (0.5, 1.5, 2.5,
        //    3.5, 254.5), >1.0, +inf, and -inf.
        let k_mt_rg8_generic = kernel::translate_compute(&build_dyn_fmt(Some(14)), opts_1win, &cs).expect("mt rg8 generic");
        validate::validate(&k_mt_rg8_generic.dxil).expect("validate mt rg8 generic");
        if recomp::dxc::location().is_ok() {
            let dis_gen = validate::disassemble(&k_mubuf_dyn.dxil).expect("disasm mubuf dyn");
            assert!(
                dis_gen.contains("@dx.op.legacyF32ToF16("),
                "dynamic MUBUF must include the forced generic fmt_pack slow path for fmt=14:\n{dis_gen}"
            );
        }
        let edges: [u32; 16] = [
            f32::NAN.to_bits(),
            0x7FC1_2345, // quiet NaN with payload
            0xFFC0_0001, // negative quiet NaN
            (-1.0f32).to_bits(),
            (-0.0f32).to_bits(),
            0.0f32.to_bits(),
            1e-40f32.to_bits(),
            (0.5f32 / 255.0).to_bits(),
            (1.5f32 / 255.0).to_bits(),
            (2.5f32 / 255.0).to_bits(),
            (3.5f32 / 255.0).to_bits(),
            (254.5f32 / 255.0).to_bits(),
            1.0f32.to_bits(),
            1.5f32.to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
        ];
        // Pack all 16 edge values across lanes 0..7 (each lane tests 2 pairs: (x,y) and (z,w))
        let mut edge_mem = vec![0xA5A5_5A5Au32; 512];
        for lane in 0..8usize {
            let i0 = (lane * 2) % edges.len();
            let i1 = (lane * 2 + 1) % edges.len();
            edge_mem[256 + lane * 4] = edges[i0];
            edge_mem[256 + lane * 4 + 1] = edges[i1];
            edge_mem[256 + lane * 4 + 2] = edges[(i0 + 4) % edges.len()];
            edge_mem[256 + lane * 4 + 3] = edges[(i1 + 4) % edges.len()];
        }
        let mut io_edge = [0u32; KERNEL_SGPRS];
        io_edge[0] = 0;
        io_edge[1] = 0;
        io_edge[2] = 24 * 8;
        io_edge[3] = 4 | (5 << 3) | (6 << 6) | (7 << 9) | (56 << 12);
        io_edge[4] = 0; // aligned fast path
        let out_fast_mt = runner::dispatch(&k_mt_rgba8.dxil, [1, 1, 1], &io_edge, &edge_mem).unwrap();
        let out_fast_dyn = runner::dispatch(&k_mubuf_dyn.dxil, [1, 1, 1], &io_edge, &edge_mem).unwrap();
        io_edge[3] = 4 | (5 << 3) | (6 << 6) | (7 << 9) | (14 << 12);
        let out_slow_mt = runner::dispatch(&k_mt_rg8_generic.dxil, [1, 1, 1], &io_edge, &edge_mem).unwrap();
        let out_slow_dyn = runner::dispatch(&k_mubuf_dyn.dxil, [1, 1, 1], &io_edge, &edge_mem).unwrap();
        let b_fast_mt: Vec<u8> = out_fast_mt[..256].iter().flat_map(|w| w.to_le_bytes()).collect();
        let b_fast_dyn: Vec<u8> = out_fast_dyn[..256].iter().flat_map(|w| w.to_le_bytes()).collect();
        let b_slow_mt: Vec<u8> = out_slow_mt[..256].iter().flat_map(|w| w.to_le_bytes()).collect();
        let b_slow_dyn: Vec<u8> = out_slow_dyn[..256].iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(b_fast_mt, b_fast_dyn, "MTBUF vs dynamic MUBUF rgba8_unorm edge-case mismatch");
        assert_eq!(b_slow_mt, b_slow_dyn, "MTBUF vs dynamic MUBUF generic 8_8_UNORM mismatch");
        for lane in 0..8usize {
            let pos = lane * 24;
            // Channels 0 and 1 must match forced generic fmt_pack (fmt=14) bit-for-bit!
            assert_eq!(
                &b_fast_mt[pos..pos + 2],
                &b_slow_dyn[pos..pos + 2],
                "fast rgba8_unorm vs forced generic fmt_pack mismatch on lane {lane} (bits={:#x}, {:#x})",
                edge_mem[256 + lane * 4],
                edge_mem[256 + lane * 4 + 1]
            );
            // Also verify exact IEEE RNE expectations for all 4 channels (NaN -> 0, ties -> even).
            for c in 0..4usize {
                let f = f32::from_bits(edge_mem[256 + lane * 4 + c]);
                let want = if f.is_nan() { 0 } else { (f.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8 };
                assert_eq!(
                    b_fast_mt[pos + c],
                    want,
                    "rgba8_unorm IEEE RNE edge mismatch lane={lane} ch={c} bits={:#x}",
                    edge_mem[256 + lane * 4 + c]
                );
            }
        }
    }

    #[test]
    fn byte_store_check_cache_key_and_off_byte_identical() {
        use super::super::kernel::{self, KernelOptions};
        use super::super::validate;
        use crate::gpu::rdna2;
        use crate::gpu::recomp::{self, pso, CsInterface, HEAP_FLAT, HEAP_WINDOWS};

        let cs = CsInterface {
            threads: [32, 1, 1],
            user_sgprs: 4,
            tgid: [false; 3],
            tg_size: false,
            tid_components: 1,
            lds_bytes: None,
        };
        let encode_cs = |insts: &[(&str, &str, &[(&str, u64)])]| -> Vec<u8> {
            let mut code = Vec::new();
            for (name, enc, fields) in insts {
                code.extend(rdna2::encode(name, enc, fields, None).unwrap());
            }
            code.extend(rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
            code
        };

        let code_byte = encode_cs(&[(
            "GLOBAL_STORE_BYTE",
            "ENC_FLAT_GLBL",
            &[("ADDR", 0), ("DATA", 2), ("SADDR", 125)],
        )]);
        let code_buf_byte = encode_cs(&[(
            "BUFFER_STORE_BYTE",
            "ENC_MUBUF",
            &[("VDATA", 1), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("OFFEN", 1)],
        )]);
        let code_fmt = encode_cs(&[(
            "BUFFER_STORE_FORMAT_X",
            "ENC_MUBUF",
            &[("VDATA", 1), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("OFFEN", 1)],
        )]);
        let code_dword = encode_cs(&[(
            "GLOBAL_STORE_DWORD",
            "ENC_FLAT_GLBL",
            &[("ADDR", 0), ("DATA", 2), ("SADDR", 125)],
        )]);
        assert!(super::code_uses_subdword_store(&code_byte));
        assert!(super::code_uses_subdword_store(&code_buf_byte));
        assert!(super::code_uses_subdword_store(&code_fmt));
        assert!(!super::code_uses_subdword_store(&code_dword));

        // Default is off and produces byte-for-byte identical DXIL as explicit off.
        let opts = KernelOptions { wave64: false, split: false, mem_windows: 4 | HEAP_WINDOWS | HEAP_FLAT, sampler_base: 0 };
        let k_default = kernel::translate_compute(&code_byte, opts, &cs).expect("default");
        let k_off = {
            let _g = recomp::emit::set_byte_store_check_for_test(false);
            assert!(!recomp::emit::byte_store_check_wanted());
            kernel::translate_compute(&code_byte, opts, &cs).expect("off")
        };
        validate::validate(&k_default.dxil).expect("validate default");
        assert_eq!(k_default.dxil, k_off.dxil, "switch off must emit byte-identical DXIL");

        // Cache key salt only applies when wanted && direct && shader uses sub-dword stores.
        let base_id = 0x1234_5678_9ABC_DEF0u64;
        use pso::Stage;
        assert_eq!(
            pso::translated::salt_byte_store_check(base_id, Stage::Compute, true, false, true),
            base_id
        );
        assert_eq!(
            pso::translated::salt_byte_store_check(base_id, Stage::Compute, true, true, false),
            base_id
        );
        assert_eq!(
            pso::translated::salt_byte_store_check(base_id, Stage::Compute, false, true, true),
            base_id
        );
        assert_ne!(
            pso::translated::salt_byte_store_check(base_id, Stage::Compute, true, true, true),
            base_id
        );
    }

    #[test]
    fn byte_store_check_stale_load_guard_and_coherent_handle_dxil() {
        use super::super::kernel::{self, Entry, KernelOptions};
        use super::super::lower::Lw;
        use super::super::validate;
        use crate::gpu::rdna2;
        use crate::gpu::recomp::{self, CsInterface, HEAP_FLAT, HEAP_WINDOWS};

        let cs = CsInterface {
            threads: [32, 1, 1],
            user_sgprs: 4,
            tgid: [false; 3],
            tg_size: false,
            tid_components: 1,
            lds_bytes: None,
        };
        let opts = KernelOptions { wave64: false, split: false, mem_windows: 4 | HEAP_WINDOWS | HEAP_FLAT, sampler_base: 0 };

        // 1. Rank 1 form: non-coherent shader with GLOBAL_LOAD_DWORD + GLOBAL_STORE_BYTE + S_BARRIER.
        //    Under heap windows, the byte-store check handle MUST carry IsGloballyCoherent (20491)
        //    while the ordinary GLOBAL_LOAD_DWORD in the same shader stays non-coherent (4107).
        let mut rank1_code = Vec::new();
        rank1_code.extend(rdna2::encode("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 3), ("ADDR", 0), ("SADDR", 125)], None).unwrap());
        rank1_code.extend(rdna2::encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 130)], None).unwrap());
        rank1_code.extend(rdna2::encode("GLOBAL_STORE_BYTE", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 2), ("SADDR", 125)], None).unwrap());
        rank1_code.extend(rdna2::encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap());
        rank1_code.extend(rdna2::encode("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 3), ("SADDR", 125), ("OFFSET", 4)], None).unwrap());
        rank1_code.extend(rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

        // 2. Ranks 18/36/38 form: coherent GLOBAL_STORE_BYTE (GLC=1) + BUFFER_GL0_INV.
        let mut coh_code = Vec::new();
        coh_code.extend(rdna2::encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 130)], None).unwrap());
        coh_code.extend(rdna2::encode("GLOBAL_STORE_BYTE", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 2), ("SADDR", 125), ("GLC", 1)], None).unwrap());
        coh_code.extend(rdna2::encode("BUFFER_GL0_INV", "ENC_MUBUF", &[], None).unwrap());
        coh_code.extend(rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

        let _bsc = recomp::emit::set_byte_store_check_for_test(true);
        let k_rank1 = kernel::translate_compute(&rank1_code, opts, &cs).expect("rank1");
        let k_coh = kernel::translate_compute(&coh_code, opts, &cs).expect("coh");
        validate::validate(&k_rank1.dxil).expect("validate rank1");
        validate::validate(&k_coh.dxil).expect("validate coh");

        if recomp::dxc::location().is_ok() {
            let dis_r1 = validate::disassemble(&k_rank1.dxil).expect("dis rank1");
            let r1_atomic_h = dis_r1
                .lines()
                .find_map(|l| {
                    let rest = l.split("@dx.op.atomicBinOp.i32(i32 78, %dx.types.Handle ").nth(1)?;
                    Some(rest.split(',').next()?.trim().to_string())
                })
                .expect("rank1 form must keep guarded atomics");
            let r1_load_same = dis_r1.lines().any(|l| {
                l.contains(&format!("@dx.op.rawBufferLoad.i32(i32 139, %dx.types.Handle {r1_atomic_h},"))
            });
            assert!(r1_load_same, "rank1 form must load through same handle {r1_atomic_h} before byte store atomics:\n{dis_r1}");
            let r1_ann_line = dis_r1
                .lines()
                .find(|l| l.trim_start().starts_with(&format!("{r1_atomic_h} = call %dx.types.Handle @dx.op.annotateHandle(")))
                .expect("annotateHandle for rank1 check handle");
            assert!(
                r1_ann_line.contains("i32 20491"),
                "rank1 check handle must carry IsGloballyCoherent (20491): {r1_ann_line}\n{dis_r1}"
            );
            // Ordinary GLOBAL_LOAD_DWORD handle in the same shader must stay non-coherent (4107).
            let has_non_coh_load = dis_r1.lines().any(|l| {
                if !l.contains("@dx.op.annotateHandle(") || !l.contains("i32 4107") {
                    return false;
                }
                let Some(h) = l.trim_start().split(" = ").next() else { return false };
                h != r1_atomic_h
                    && dis_r1.lines().any(|ul| {
                        ul.contains(&format!("@dx.op.rawBufferLoad.i32(i32 139, %dx.types.Handle {h},"))
                    })
            });
            assert!(
                has_non_coh_load,
                "ordinary GLOBAL_LOAD_DWORD in rank1 shader must remain non-coherent (4107):\n{dis_r1}"
            );

            let dis_coh = validate::disassemble(&k_coh.dxil).expect("dis coh");
            let atomic_handles: Vec<String> = dis_coh
                .lines()
                .filter_map(|l| {
                    let rest = l.split("@dx.op.atomicBinOp.i32(i32 78, %dx.types.Handle ").nth(1)?;
                    Some(rest.split(',').next()?.trim().to_string())
                })
                .collect();
            assert_eq!(atomic_handles.len(), 2, "expected And+Or atomics in coherent shader:\n{dis_coh}");
            let load_handle = &atomic_handles[0];
            assert!(
                atomic_handles.iter().all(|h| h == load_handle),
                "atomic handles must match: {atomic_handles:?}:\n{dis_coh}"
            );
            let coh_load_same = dis_coh.lines().any(|l| {
                l.contains(&format!("@dx.op.rawBufferLoad.i32(i32 139, %dx.types.Handle {load_handle},"))
            });
            assert!(
                coh_load_same,
                "coherent GLC byte store must load through the same handle {load_handle}:\n{dis_coh}"
            );
            // Resource properties: RAW_BUFFER (11) | IsUAV (0x1000) | IsGloballyCoherent (0x4000) = 20491.
            let ann_line = dis_coh
                .lines()
                .find(|l| l.trim_start().starts_with(&format!("{load_handle} = call %dx.types.Handle @dx.op.annotateHandle(")))
                .expect("annotateHandle for coherent handle");
            assert!(
                ann_line.contains("i32 20491"),
                "coherent handle must carry IsGloballyCoherent (20491): {ann_line}\n{dis_coh}"
            );
        }

        // 3. Stale-load guard: non-coherent root windows (DXIL requires whole-resource coherence)
        //    must disable byte_store_check and keep unconditional And+Or atomics (no rawBufferLoad).
        let root_opts = KernelOptions { wave64: false, split: false, mem_windows: 4, sampler_base: 0 };
        {
            let mut lw = Lw::new(&[], &Default::default(), root_opts, &Entry::Compute(cs.clone()));
            let _ = lw.setup_lanes_compute([32, 1, 1], false);
            lw.byte_store_check = true;
            lw.heap_mem = None;
            lw.root_mem_coherent = false;
            assert!(!lw.use_byte_store_check(), "root non-coherent: stale-load guard must disable check");
            let b = lw.c(0);
            let m = lw.c(0xFF);
            let v = lw.c(2);
            lw.st_part(b, m, v);
            lw.s.m.ret();
            let k = lw.finish([32, 1, 1], 32).expect("root non-coherent finish");
            validate::validate(&k.dxil).expect("root non-coherent validate");
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&k.dxil).expect("root non-coherent dis");
                assert!(
                    !dis.contains("@dx.op.rawBufferLoad.i32("),
                    "root non-coherent: must not emit rawBufferLoad:\n{dis}"
                );
                assert_eq!(
                    dis.matches("call i32 @dx.op.atomicBinOp.i32(").count(),
                    2,
                    "root non-coherent: must keep unconditional And+Or atomics:\n{dis}"
                );
            }
        }
    }

    #[test]
    fn gpu_byte_store_check_correctness() {
        use super::super::kernel::{Entry, KernelOptions};
        use super::super::lower::{Lw, VAR_WIN};
        use super::super::module::Pred;
        use super::super::validate;
        use crate::gpu::recomp::{self, pso, runner, CsInterface, HEAP_FLAT, HEAP_WINDOWS};

        let build = |check_on: bool| -> Vec<u8> {
            let _bsc = recomp::emit::set_byte_store_check_for_test(check_on);
            let cs = CsInterface {
                threads: [32, 1, 1],
                user_sgprs: 2,
                tgid: [false; 3],
                tg_size: false,
                tid_components: 1,
                lds_bytes: None,
            };
            let opts = KernelOptions { wave64: false, split: false, mem_windows: 4 | HEAP_WINDOWS | HEAP_FLAT, sampler_base: 0 };
            let mut lw = Lw::new(&[], &Default::default(), opts, &Entry::Compute(cs.clone()));
            let (tid, _) = lw.setup_lanes_compute([32, 1, 1], false);
            let z = lw.c(0);
            lw.wr(VAR_WIN, z);

            // 1. Lanes 0..4 write bytes 0,1,2,3 of dword at offset 0 concurrently (0x11, 0x22, 0x33, 0x44).
            let lt4 = lw.cmpc(Pred::ULt, tid, 4);
            lw.guarded(lt4, &mut |lw| {
                let b0 = lw.c(0);
                let byte_val = lw.addc(tid, 1);
                let k17 = lw.c(0x11);
                let byte_val = lw.mul(byte_val, k17);
                let one = lw.c(1);
                lw.st_bytes(tid, [byte_val, b0, b0, b0], one)
            })
            .expect("concurrent bytes");

            // 2. Lane 0 writes byte 1, 2, 0, 3, 2 to byte offset 5 (dword at offset 4) and snapshots each step.
            // 3. Lane 0 writes odd 16-bit store 0xBEEF at byte offset 11 (spanning dwords at 8 and 12).
            let eq0 = lw.cmpc(Pred::Eq, tid, 0);
            lw.guarded(eq0, &mut |lw| {
                let addr5 = lw.c(5);
                let addr4 = lw.c(4);
                let one = lw.c(1);
                for (i, val) in [1u32, 2, 0, 3, 2].into_iter().enumerate() {
                    let vv = lw.c(val);
                    lw.st_bytes(addr5, [vv, z, z, z], one)?;
                    let snap = lw.mem_ld(addr4);
                    let slot = lw.c(64 + (i as u32) * 4);
                    lw.mem_st(slot, snap);
                }
                let addr11 = lw.c(11);
                let beef = lw.c(0xBEEF);
                let two = lw.c(2);
                lw.st_bytes(addr11, [beef, z, z, z], two)
            })
            .expect("seq + odd16");

            lw.s.m.ret();
            let k = lw.finish([32, 1, 1], 32).expect("finish");
            validate::validate(&k.dxil).expect("validate");
            k.dxil
        };

        let dxil_off = build(false);
        let dxil_on = build(true);
        if recomp::dxc::location().is_ok() {
            let dis_on = validate::disassemble(&dxil_on).expect("dis on");
            assert!(dis_on.contains("@dx.op.rawBufferLoad.i32("), "on variant must load before atomics");
        }
        if runner::wave32_supported() != Ok(true) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        let Ok(dev) = runner::device() else {
            runner::skip_test("no D3D12 device");
            return;
        };

        use windows::Win32::Graphics::Direct3D12::*;
        let rs = pso::abi_root_signature(&dev, false).expect("abi rs");
        let run_once = |dxil: &[u8]| -> Vec<u32> {
            let pso = unsafe {
                let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() },
                    ..Default::default()
                };
                let pso = dev.CreateComputePipelineState(&desc).expect("CreateComputePipelineState");
                std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
                pso
            };
            let mut init = vec![0u32; 64];
            init[0] = 0xDEAD_BEEF;
            init[1] = 0xAA55_CCEE;
            init[2] = 0x1122_3344;
            init[3] = 0x5566_7788;
            runner::dispatch_on(&dev, &pso, &rs, [1, 1, 1], &[0, 0], &init).expect("dispatch")
        };

        let out_off = run_once(&dxil_off);
        let out_on = run_once(&dxil_on);
        assert_eq!(out_on, out_off, "UCL_BYTE_STORE_CHECK=1 must match default bit-for-bit");
        assert_eq!(out_on[0], 0x4433_2211, "concurrent 4-lane byte stores");
        assert_eq!(&out_on[16..21], &[0xAA55_01EE, 0xAA55_02EE, 0xAA55_00EE, 0xAA55_03EE, 0xAA55_02EE], "sequential 1->2->0->3->2");
        assert_eq!(out_on[2], 0xEF22_3344, "odd 16-bit store low dword");
        assert_eq!(out_on[3], 0x5566_77BE, "odd 16-bit store high dword");
    }

    /// Regression test: many lanes concurrently store 1 or 2 into the same byte
    /// initialized to 3. Without "whoever clears also sets" (`need_or = vm != 0 && (need_and || set != 0)`),
    /// both lanes load 3, clear the other's bit to 0, and skip `Or`, leaving 0.
    #[test]
    fn gpu_byte_store_check_same_byte_race_never_zero() {
        use super::super::kernel::{Entry, KernelOptions};
        use super::super::lower::{Lw, VAR_WIN};
        use super::super::validate;
        use crate::gpu::recomp::{self, pso, runner, CsInterface, HEAP_FLAT, HEAP_WINDOWS};

        let _bsc = recomp::emit::set_byte_store_check_for_test(true);
        let cs = CsInterface {
            threads: [32, 1, 1],
            user_sgprs: 2,
            tgid: [false; 3],
            tg_size: false,
            tid_components: 1,
            lds_bytes: None,
        };
        let opts = KernelOptions { wave64: false, split: false, mem_windows: 4 | HEAP_WINDOWS | HEAP_FLAT, sampler_base: 0 };
        let mut lw = Lw::new(&[], &Default::default(), opts, &Entry::Compute(cs));
        let (tid, _) = lw.setup_lanes_compute([32, 1, 1], false);
        let z = lw.c(0);
        lw.wr(VAR_WIN, z);

        // Lanes 0..31 race on the same byte 0 of dword 0 (or dword selected by group index `sgprs[0]`).
        let io = lw.init.io.expect("io");
        let target_dw = lw.s.raw_load(io, z, 1)[0];
        let target_addr = lw.shlc(target_dw, 2);
        let odd = lw.andc(tid, 1);
        let val = lw.addc(odd, 1); // even lanes -> 1, odd lanes -> 2
        let one = lw.c(1);
        lw.st_bytes(target_addr, [val, z, z, z], one).expect("race st_bytes");
        lw.s.m.ret();
        let k = lw.finish([32, 1, 1], 32).expect("finish");
        validate::validate(&k.dxil).expect("validate race");

        if runner::wave32_supported() != Ok(true) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        let Ok(dev) = runner::device() else {
            runner::skip_test("no D3D12 device");
            return;
        };

        use windows::Win32::Graphics::Direct3D12::*;
        let rs = pso::abi_root_signature(&dev, false).expect("abi rs");
        let pso = unsafe {
            let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: k.dxil.as_ptr() as _, BytecodeLength: k.dxil.len() },
                ..Default::default()
            };
            let pso = dev.CreateComputePipelineState(&desc).expect("CreateComputePipelineState");
            std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
            pso
        };

        let init = vec![0xAABB_CC03u32; 4];
        for round in 0..64u32 {
            let out = runner::dispatch_on(&dev, &pso, &rs, [1, 1, 1], &[0, 0], &init).expect("race dispatch");
            let b = out[0] & 0xFF;
            assert!(
                matches!(b, 1 | 2 | 3),
                "round {round}: same-byte race produced invalid byte {b:#x} (full dword {:#x})",
                out[0]
            );
            assert_eq!(out[0] & 0xFFFF_FF00, 0xAABB_CC00, "round {round}: neighbor bytes corrupted");
        }
    }

    /// A program that fits in one piece without `UCL_BYTE_STORE_CHECK=1` but crosses
    /// `dispatch_piece_limit()` with the check enabled must discard the split result and come out
    /// byte-for-byte identical to the switch-off single-piece output.
    #[test]
    fn byte_store_check_falls_back_when_it_crosses_piece_limit() {
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::rdna2;
        use crate::gpu::recomp::{self, CsInterface, HEAP_FLAT, HEAP_WINDOWS};

        let cs = CsInterface {
            threads: [32, 1, 1],
            user_sgprs: 4,
            tgid: [false; 3],
            tg_size: false,
            tid_components: 1,
            lds_bytes: None,
        };
        let opts = KernelOptions { wave64: false, split: false, mem_windows: 4 | HEAP_WINDOWS | HEAP_FLAT, sampler_base: 0 };

        // Several byte stores so the checked form has noticeably more LLVM instructions than off.
        let mut code = Vec::new();
        code.extend(rdna2::encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 130)], None).unwrap());
        for off in 0..8u64 {
            code.extend(
                rdna2::encode(
                    "GLOBAL_STORE_BYTE",
                    "ENC_FLAT_GLBL",
                    &[("ADDR", 0), ("DATA", 2), ("SADDR", 125), ("OFFSET", off)],
                    None,
                )
                .unwrap(),
            );
        }
        code.extend(rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

        let (_, fb_before) = kernel::byte_store_check_stats();
        // Put the piece limit right between the unchecked and checked instruction counts.
        // First verify unchecked stays 1 piece with a generous limit and find a threshold where
        // only checked crosses it.
        let k_off = {
            let _bsc = recomp::emit::set_byte_store_check_for_test(false);
            let _lim = kernel::set_dispatch_piece_limit_for_test(100_000);
            kernel::translate_compute(&code, opts, &cs).expect("off base")
        };
        assert!(k_off.dispatch_chain.is_none(), "off base must stay single piece");

        // Binary-search the tightest limit that still keeps off single-piece (so checked crosses it).
        let (mut lo, mut hi) = (1usize, 10_000usize);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let k = {
                let _bsc = recomp::emit::set_byte_store_check_for_test(false);
                let _lim = kernel::set_dispatch_piece_limit_for_test(mid);
                kernel::translate_compute(&code, opts, &cs).expect("probe")
            };
            if k.dispatch_chain.is_none() {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let tight = lo + 4; // just under limit without check, well over limit with 8 checked sites

        let k_off_tight = {
            let _bsc = recomp::emit::set_byte_store_check_for_test(false);
            let _lim = kernel::set_dispatch_piece_limit_for_test(tight);
            kernel::translate_compute(&code, opts, &cs).expect("off tight")
        };
        assert!(k_off_tight.dispatch_chain.is_none(), "off at tight={tight} must stay single piece");

        let k_on_tight = {
            let _bsc = recomp::emit::set_byte_store_check_for_test(true);
            let _lim = kernel::set_dispatch_piece_limit_for_test(tight);
            kernel::translate_compute(&code, opts, &cs).expect("on tight")
        };
        let (_, fb_after) = kernel::byte_store_check_stats();
        assert!(k_on_tight.dispatch_chain.is_none(), "checked fallback at tight={tight} must stay single piece");
        assert_eq!(
            k_on_tight.dxil, k_off_tight.dxil,
            "program crossing piece limit with byte_store_check must equal switch-off byte for byte (tight={tight})"
        );
        assert!(fb_after > fb_before, "split_fallback counter must increment ({fb_before} -> {fb_after})");
    }

    /// Verify coherent `byte_store_check` load observes external mutations without an
    /// intervening UAV barrier (same command list: writer(2) -> coherent mutator(5) -> writer(2))
    /// and across CPU writes into a CUSTOM L0 write-back UAV buffer.
    /// Also prints diagnostic results for a non-coherent check handle on the same harness so we
    /// report honestly whether D3D12 / the driver reproduces stale-L1 loss on this GPU.
    #[test]
    fn gpu_byte_store_check_external_mutation_no_barrier() {
        use super::super::kernel::{Entry, KernelOptions};
        use super::super::lower::{Lw, VAR_WIN};
        use super::super::validate;
        use crate::gpu::recomp::{self, pso, runner, CsInterface, HEAP_FLAT, HEAP_WINDOWS};

        let cs = CsInterface {
            threads: [32, 1, 1],
            user_sgprs: 2,
            tgid: [false; 3],
            tg_size: false,
            tid_components: 1,
            lds_bytes: None,
        };
        let opts = KernelOptions { wave64: false, split: false, mem_windows: 4 | HEAP_WINDOWS | HEAP_FLAT, sampler_base: 0 };

        let build_writer = |val: u32, force_coh: bool| -> Vec<u8> {
            let _bsc = recomp::emit::set_byte_store_check_for_test(true);
            let mut lw = Lw::new(&[], &Default::default(), opts, &Entry::Compute(cs.clone()));
            let _ = lw.setup_lanes_compute([32, 1, 1], false);
            lw.byte_store_check = true;
            let z = lw.c(0);
            lw.wr(VAR_WIN, z);
            let v = lw.c(val);
            let one = lw.c(1);
            if force_coh {
                lw.st_bytes(z, [v, z, z, z], one).expect("coherent st_bytes");
            } else {
                // Diagnostic-only non-coherent handle that reads the old value.
                let m = lw.c(0xFF);
                let nm = lw.not(m);
                lw.force_mem_coherent = false;
                lw.with_mem_void(None, &mut |lw, h| {
                    lw.st_part_checked_with_handle(h, z, m, nm, v);
                });
            }
            lw.s.m.ret();
            let k = lw.finish([32, 1, 1], 32).expect("writer finish");
            validate::validate(&k.dxil).expect("writer validate");
            k.dxil
        };

        let build_mutator = |val: u32| -> Vec<u8> {
            let _bsc = recomp::emit::set_byte_store_check_for_test(false);
            let mut lw = Lw::new(&[], &Default::default(), opts, &Entry::Compute(cs.clone()));
            let _ = lw.setup_lanes_compute([32, 1, 1], false);
            let z = lw.c(0);
            lw.wr(VAR_WIN, z);
            let m = lw.c(0xFF);
            let nm = lw.not(m);
            let v = lw.c(val);
            lw.force_mem_coherent = true;
            lw.with_mem_void(None, &mut |lw, h| {
                lw.s.raw_atomic(h, super::super::ops::AtomicOp::And, z, nm);
                lw.s.raw_atomic(h, super::super::ops::AtomicOp::Or, z, v);
            });
            lw.s.m.ret();
            let k = lw.finish([32, 1, 1], 32).expect("mutator finish");
            validate::validate(&k.dxil).expect("mutator validate");
            k.dxil
        };

        let dxil_w2_coh = build_writer(2, true);
        let dxil_w2_noncoh = build_writer(2, false);
        let dxil_m5 = build_mutator(5);

        if runner::wave32_supported() != Ok(true) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        let Ok(dev) = runner::device() else {
            runner::skip_test("no D3D12 device");
            return;
        };

        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D12::*;
        let rs = pso::abi_root_signature(&dev, false).expect("abi rs");
        let make_pso = |dxil: &[u8]| unsafe {
            let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() },
                ..Default::default()
            };
            let p = dev.CreateComputePipelineState(&desc).expect("CreateComputePipelineState");
            std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
            p
        };
        let pso_w2_coh = make_pso(&dxil_w2_coh);
        let pso_w2_noncoh = make_pso(&dxil_w2_noncoh);
        let pso_m5 = make_pso(&dxil_m5);

        unsafe {
            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    ..Default::default()
                })
                .expect("queue");
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let mut fval = 0u64;

            let l0_props = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                CreationNodeMask: 1,
                VisibleNodeMask: 1,
            };
            let buf_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 4096,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut io: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&l0_props, D3D12_HEAP_FLAG_NONE, &buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut io)
                .expect("io buf");
            let io = io.unwrap();
            let mut mem: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&l0_props, D3D12_HEAP_FLAG_NONE, &buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut mem)
                .expect("mem buf");
            let mem = mem.unwrap();

            let mut io_p: *mut core::ffi::c_void = std::ptr::null_mut();
            io.Map(0, None, Some(&mut io_p)).expect("map io");
            std::ptr::write_bytes(io_p, 0, 4096);
            let mut mem_p: *mut core::ffi::c_void = std::ptr::null_mut();
            mem.Map(0, None, Some(&mut mem_p)).expect("map mem");

            let heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 8,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("heap");
            let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let base_h = heap.GetCPUDescriptorHandleForHeapStart();
            let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: 4096 / 4,
                        StructureByteStride: 0,
                        CounterOffsetInBytes: 0,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    },
                },
            };
            dev.CreateUnorderedAccessView(
                &mem,
                None,
                Some(&uav_desc),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h.ptr + inc * (crate::gpu::recomp::MEM_HEAP_BASE as usize) },
            );

            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).expect("alloc");
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &alloc, None).expect("list");
            list.Close().expect("initial close");
            let mem_va = mem.GetGPUVirtualAddress();
            let io_va = io.GetGPUVirtualAddress();

            let mut run_case = |label: &str, writer: &ID3D12PipelineState, expect_pass: bool| -> u32 {
                let mut fails_gpu = 0u32;
                let mut fails_cpu = 0u32;
                for _round in 0..64u32 {
                    // (a) Single command list, NO barrier between writer(2) -> mutator(5) -> writer(2).
                    std::ptr::write_volatile(mem_p.cast::<u32>(), 0xAABB_CC00);
                    alloc.Reset().expect("alloc reset");
                    list.Reset(&alloc, None).expect("list reset");
                    list.SetDescriptorHeaps(&[Some(heap.clone())]);
                    list.SetComputeRootSignature(&rs);
                    list.SetComputeRootUnorderedAccessView(0, io_va);
                    list.SetComputeRootUnorderedAccessView(1, mem_va);
                    for k in 2..6 {
                        list.SetComputeRootUnorderedAccessView(k, mem_va);
                    }
                    list.SetPipelineState(writer);
                    list.Dispatch(1, 1, 1);
                    list.SetPipelineState(&pso_m5);
                    list.Dispatch(1, 1, 1);
                    list.SetPipelineState(writer);
                    list.Dispatch(1, 1, 1);
                    list.Close().expect("close");
                    let cl: ID3D12CommandList = list.cast().unwrap();
                    queue.ExecuteCommandLists(&[Some(cl)]);
                    fval += 1;
                    queue.Signal(&fence, fval).expect("signal");
                    crate::gpu::fence::wait(&fence, fval, &dev, None, 5_000).expect("wait");
                    let got_gpu = std::ptr::read_volatile(mem_p.cast::<u32>()) & 0xFF;
                    if got_gpu != 2 {
                        fails_gpu += 1;
                    }

                    // (b) Writer(2) -> fence -> CPU writes 5 directly into mapped L0 -> Writer(2).
                    std::ptr::write_volatile(mem_p.cast::<u32>(), 0xAABB_CC05);
                    alloc.Reset().expect("alloc reset 2");
                    list.Reset(&alloc, None).expect("list reset 2");
                    list.SetDescriptorHeaps(&[Some(heap.clone())]);
                    list.SetComputeRootSignature(&rs);
                    list.SetComputeRootUnorderedAccessView(0, io_va);
                    list.SetComputeRootUnorderedAccessView(1, mem_va);
                    for k in 2..6 {
                        list.SetComputeRootUnorderedAccessView(k, mem_va);
                    }
                    list.SetPipelineState(writer);
                    list.Dispatch(1, 1, 1);
                    list.Close().expect("close 2");
                    let cl2: ID3D12CommandList = list.cast().unwrap();
                    queue.ExecuteCommandLists(&[Some(cl2)]);
                    fval += 1;
                    queue.Signal(&fence, fval).expect("signal 2");
                    crate::gpu::fence::wait(&fence, fval, &dev, None, 5_000).expect("wait 2");
                    let got_cpu = std::ptr::read_volatile(mem_p.cast::<u32>()) & 0xFF;
                    if got_cpu != 2 {
                        fails_cpu += 1;
                    }
                }
                eprintln!("[ext-mut {label}] fails_gpu_no_barrier={fails_gpu}/64 fails_cpu_l0={fails_cpu}/64");
                if expect_pass {
                    // Note: without a UAV barrier between dispatches, D3D12 allows `pso_m5` and
                    // `writer` to overlap/reorder on the compute queue, so `fails_gpu` is logged
                    // diagnostically rather than asserted. The fenced CPU L0 write before
                    // `writer` IS strictly ordered and must never be dropped.
                    assert_eq!(fails_cpu, 0, "{label}: coherent check missed CPU L0 mutation");
                }
                fails_gpu + fails_cpu
            };

            let _ = run_case("coherent", &pso_w2_coh, true);
            let _ = run_case("noncoherent_diag", &pso_w2_noncoh, false);
            mem.Unmap(0, None);
            io.Unmap(0, None);
        }
    }
}

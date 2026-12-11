//! Flat/SMEM/MUBUF/MTBUF/scratch/DS memory, atomics, D16 packing, and buffer format helpers.

use super::*;

/// The lane `lane` of a 32-lane half reads with `ds_swizzle_b32` (the RDNA ISA's DS_SWIZZLE_B32):
/// offset ≥ 0xE000 FFT, ≥ 0xC000 rotate, bit 15 quad permute, otherwise the and/or/xor bit
/// mode (xor = offset[14:10], so 0x401F swaps the 16-lane halves).
pub(crate) fn swizzle_lane(offset: u64, lane: u32) -> u32 {
    let i = lane & 0x1F;
    let mask = (offset & 0x1F) as u32;
    if offset >= 0xE000 {
        // FFT: the lane's five bits reversed, shifted right by the mask's population, masked bits kept
        ((i.reverse_bits() >> 27) >> mask.count_ones()) | (i & mask)
    } else if offset >= 0xC000 {
        // rotate by offset[9:5] lanes, left (offset[10] = 0) or right; masked bits stay
        let r = ((offset >> 5) & 0x1F) as u32;
        let r = if offset & 0x400 != 0 { r.wrapping_neg() } else { r };
        ((i & mask) | (i.wrapping_add(r) & !mask)) & 0x1F
    } else if offset & 0x8000 != 0 {
        (i & !3) | ((offset as u32 >> (2 * (i & 3))) & 3)
    } else {
        let (or, xor) = (((offset >> 5) & 0x1F) as u32, ((offset >> 10) & 0x1F) as u32);
        ((i & mask) | or) ^ xor
    }
}

/// `ds_swizzle_b32`'s source lane as an HLSL expression of `lane_id` (`swizzle_lane`; the
/// upper 32 lanes of a wave64 swizzle among themselves), and the declaration it needs first:
/// FFT and rotate (rare) read the permutation from a constant table named `table`.
fn swizzle_source(offset: u64, table: &str) -> (Option<String>, String) {
    if offset >= 0xC000 {
        let lanes: Vec<String> = (0..32).map(|i| format!("{}u", swizzle_lane(offset, i))).collect();
        let decl = format!("static const uint {table}[32] = {{ {} }};", lanes.join(", "));
        return (Some(decl), format!("(lane_id & 0x20u) | {table}[lane_id & 0x1Fu]"));
    }
    if offset & 0x8000 != 0 {
        return (None, format!("(lane_id & ~3u) | (({offset}u >> (2u * (lane_id & 3u))) & 3u)"));
    }
    let (and, or, xor) = (offset & 0x1F, (offset >> 5) & 0x1F, (offset >> 10) & 0x1F);
    (None, format!("(lane_id & 0x20u) | ((((lane_id & 0x1Fu) & {and}u) | {or}u) ^ {xor}u)"))
}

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

/// D16 typed-buffer operations pack two converted components into each VGPR.  The HI_X
/// forms update/read only the high half of VDATA.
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

/// GFX10 unified buffer formats (index = FORMAT value; LLVM `UfmtSymbolicGFX10`).
pub const BUF_FORMATS: [&str; 78] = [
    "INVALID", "8_UNORM", "8_SNORM", "8_USCALED", "8_SSCALED", "8_UINT", "8_SINT", "16_UNORM", "16_SNORM", "16_USCALED",
    "16_SSCALED", "16_UINT", "16_SINT", "16_FLOAT", "8_8_UNORM", "8_8_SNORM", "8_8_USCALED", "8_8_SSCALED", "8_8_UINT", "8_8_SINT",
    "32_UINT", "32_SINT", "32_FLOAT", "16_16_UNORM", "16_16_SNORM", "16_16_USCALED", "16_16_SSCALED", "16_16_UINT", "16_16_SINT",
    "16_16_FLOAT", "10_11_11_UNORM", "10_11_11_SNORM", "10_11_11_USCALED", "10_11_11_SSCALED", "10_11_11_UINT", "10_11_11_SINT",
    "10_11_11_FLOAT", "11_11_10_UNORM", "11_11_10_SNORM", "11_11_10_USCALED", "11_11_10_SSCALED", "11_11_10_UINT", "11_11_10_SINT",
    "11_11_10_FLOAT", "10_10_10_2_UNORM", "10_10_10_2_SNORM", "10_10_10_2_USCALED", "10_10_10_2_SSCALED", "10_10_10_2_UINT",
    "10_10_10_2_SINT", "2_10_10_10_UNORM", "2_10_10_10_SNORM", "2_10_10_10_USCALED", "2_10_10_10_SSCALED", "2_10_10_10_UINT",
    "2_10_10_10_SINT", "8_8_8_8_UNORM", "8_8_8_8_SNORM", "8_8_8_8_USCALED", "8_8_8_8_SSCALED", "8_8_8_8_UINT", "8_8_8_8_SINT",
    "32_32_UINT", "32_32_SINT", "32_32_FLOAT", "16_16_16_16_UNORM", "16_16_16_16_SNORM", "16_16_16_16_USCALED",
    "16_16_16_16_SSCALED", "16_16_16_16_UINT", "16_16_16_16_SINT", "16_16_16_16_FLOAT", "32_32_32_UINT", "32_32_32_SINT",
    "32_32_32_FLOAT", "32_32_32_32_UINT", "32_32_32_32_SINT", "32_32_32_32_FLOAT",
];

/// Packed format info for the HLSL table: component count [2:0], numeric type [5:3]
/// (0 unorm, 1 snorm, 2 uscaled, 3 sscaled, 4 uint, 5 sint, 6 float), component widths
/// (x first = least significant bits; names list the most significant component first)
/// at [8 + 6k +: 6].
pub fn buf_format_info(idx: usize) -> u32 {
    let name = BUF_FORMATS[idx];
    let Some((sizes, ty)) = name.rsplit_once('_') else { return 0 };
    let ty = match ty {
        "UNORM" => 0,
        "SNORM" => 1,
        "USCALED" => 2,
        "SSCALED" => 3,
        "UINT" => 4,
        "SINT" => 5,
        "FLOAT" => 6,
        _ => return 0,
    };
    let mut w: Vec<u32> = sizes.split('_').filter_map(|x| x.parse().ok()).collect();
    w.reverse();
    let mut info = w.len() as u32 | ty << 3;
    for (k, x) in w.iter().enumerate() {
        info |= x << (8 + 6 * k);
    }
    info
}

impl Em {
    // ---------------------------------------------------------------- memory (flat model)

    pub(super) fn smem(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        if name == "s_memtime" || name == "s_memrealtime" {
            // no clock in this model: a constant time (profiling deltas come out 0)
            let sdata = Self::field(d, "SDATA");
            let (lo, hi) = (self.sreg(sdata), self.sreg(sdata + 1));
            self.line(&format!("{lo} = 0u; {hi} = 0u;"));
            return Ok(());
        }
        let count: usize = match name.trim_start_matches("s_buffer_load_").trim_start_matches("s_load_") {
            "dword" => 1,
            "dwordx2" => 2,
            "dwordx4" => 4,
            "dwordx8" => 8,
            "dwordx16" => 16,
            _ => return Err("SMEM"),
        };
        let sdata = Self::field(d, "SDATA");
        let sbase = Self::field(d, "SBASE");
        let imm = rdna2::field_value(d.enc, &d.words, "OFFSET").unwrap_or(0) as u32;
        let soff = rdna2::field_value(d.enc, &d.words, "SOFFSET").unwrap_or(125);
        let soff = if soff == 125 { "0u".to_string() } else { self.code32(soff, None, false).ok_or("op")? };
        let t = self.t();
        let mut vals = Vec::new();
        if name.starts_with("s_buffer_load") {
            // V#: base = dw0 | dw1[15:0] << 32, stride = dw1[29:16], num_records = dw2
            let (d0, d1, d2) = (self.sreg(sbase), self.sreg(sbase + 1), self.sreg(sbase + 2));
            self.line(&format!("uint {t}_off = {} + {soff};", hex(imm)));
            self.line(&format!("uint {t}_st = ({d1} >> 16) & 0x3FFFu;"));
            self.line(&format!("uint {t}_lim = select({t}_st == 0u, {d2}, {d2} * {t}_st);"));
            if self.opt.mem_windows > 1 {
                self.line(&format!("uint64_t {t}_ea = ((((uint64_t)({d1} & 0xFFFFu)) << 32) | (uint64_t){d0}) + (uint64_t){t}_off;"));
                self.window_read(&format!("(uint)({t}_ea >> 32)"));
                self.line(&format!("uint {t}_a = (uint){t}_ea & ~3u;"));
            } else {
                self.line(&format!("uint {t}_a = ({d0} + {t}_off) & ~3u;"));
            }
            // Branch-free: a dword past num_records reads offset 0 (always in the window) and
            // comes out 0. HLSL 2021's `?:` is a branch, and with several memory windows every
            // access is a switch between them (`windowed`): one per dword made DXC several
            // times slower on big programs. Four dwords share one switch (`ucl_loadx4`).
            if count == 1 {
                self.line(&format!("bool {t}_in = {t}_off < {t}_lim;"));
                self.line(&format!("uint {t}_0 = select({t}_in, mem.Load(select({t}_in, {t}_a, 0u)), 0u);"));
                vals.push(format!("{t}_0"));
            } else {
                for g in 0..count.div_ceil(4) {
                    let n = (count - 4 * g).min(4);
                    let o = (0..4).map(|k| format!("{}u", 16 * g + 4 * k.min(n - 1))).collect::<Vec<_>>().join(", ");
                    self.line(&format!("bool4 {t}_in{g} = {t}_off + uint4({o}) < {t}_lim;"));
                    self.line(&format!("uint4 {t}_g{g} = select({t}_in{g}, ucl_loadx4(select({t}_in{g}, {t}_a + uint4({o}), 0u)), 0u);"));
                    vals.extend(["x", "y", "z", "w"][..n].iter().map(|c| format!("{t}_g{g}.{c}")));
                }
            }
        } else {
            // RDNA2 ISA 7.2.1: each address component ignores its low two bits,
            // before addition; otherwise discarded bits can carry into the address.
            let imm = (((imm << 11) as i32 >> 11) as u32) & !3; // 21-bit signed
            let b = self.sreg(sbase);
            let hi = self.sreg(sbase + 1);
            // the dwords are contiguous: Load2 / Load4 (one window switch per four dwords)
            if self.opt.mem_windows > 1 {
                self.line(&format!(
                    "uint64_t {t}_ea = ((((uint64_t){hi}) << 32) | (uint64_t)({b} & ~3u)) + (uint64_t)(int64_t)(int){} + (uint64_t)({soff} & ~3u);",
                    hex(imm)
                ));
                self.window_read(&format!("(uint)({t}_ea >> 32)"));
                self.line(&format!("uint {t}_a = (uint){t}_ea & ~3u;"));
            } else {
                self.line(&format!("uint {t}_a = ({b} & ~3u) + {} + ({soff} & ~3u);", hex(imm)));
            }
            // (with constant data in the code, which `s_load` reads too: `rodata_loader`)
            let load = if self.opt.rodata.is_empty() { "mem.Load" } else { "ucl_gload" };
            match count {
                1 => {
                    self.line(&format!("uint {t}_0 = {load}({t}_a);"));
                    vals.push(format!("{t}_0"));
                }
                2 => {
                    self.line(&format!("uint2 {t}_g0 = {load}2({t}_a);"));
                    vals.extend([format!("{t}_g0.x"), format!("{t}_g0.y")]);
                }
                _ => {
                    for g in 0..count / 4 {
                        self.line(&format!("uint4 {t}_g{g} = {load}4({t}_a + {}u);", 16 * g));
                        vals.extend(["x", "y", "z", "w"].iter().map(|c| format!("{t}_g{g}.{c}")));
                    }
                }
            }
        }
        // split wave64, a coherent load (GLC / DLC: memory other waves may be writing): both
        // halves take the lower half's values, so they cannot see two different ones
        let coherent = ["GLC", "DLC"].iter().any(|f| rdna2::field_value(d.enc, &d.words, f) == Some(1));
        if self.x64() && coherent {
            self.x64_words = self.x64_words.max(vals.len());
            for (i, v) in vals.iter().enumerate() {
                self.line(&format!("ucl_x_put({i}u, {v});"));
            }
            let get: Vec<String> = vals.iter().enumerate().map(|(i, v)| format!("{v} = ucl_x_get({i}u);")).collect();
            self.line(&format!("if (ucl_x_meet() && ucl_half != 0u) {{ {} }}", get.join(" ")));
        }
        for (i, v) in vals.iter().enumerate() {
            let s = self.sreg(sdata + i as u64);
            self.line(&format!("{s} = {v};"));
        }
        Ok(())
    }

    /// Several memory windows: select the window for a READ whose high dword (bits 32..63) is
    /// `hi`. 32-bit console descriptor table pointers pass `hi == 0` (window 0); any other `hi`
    /// outside `[ucl_uma_base, ucl_uma_base + mem_windows)` falls into the `default` arm of the
    /// memory accessors (reads 0, never aliases another window).
    pub(super) fn window_read(&mut self, hi: &str) {
        if self.opt.mem_windows > 1 {
            let t = self.t();
            self.line(&format!("uint {t}_hi = {hi}; ucl_w = select({t}_hi == 0u, 0u, {t}_hi - ucl_uma_base);"));
        }
    }

    /// Several memory windows: select the window for a WRITE / ATOMIC whose high dword is `hi`.
    /// Unlike reads, `hi == 0` is NOT mapped to window 0 (unless `ucl_uma_base == 0`), so null
    /// pointers and out-of-UMA addresses are dropped instead of clobbering window 0 descriptor
    /// heaps or coherent window 3 CPU memory.
    fn window_write(&mut self, hi: &str) {
        if self.opt.mem_windows > 1 {
            self.line(&format!("ucl_w = ({hi}) - ucl_uma_base;"));
        }
    }

    /// Compute the effective address of a FLAT / GLOBAL access into `uint {t}_a` (masked by
    /// `~align_mask` when non-zero) and, when `mem_windows > 1`, select `ucl_w` from the exact
    /// 64-bit address (carrying/borrowing across 4 GiB window boundaries).
    #[allow(clippy::too_many_arguments)]
    fn emit_flat_addr(&mut self, global: bool, addtid: bool, saddr: u64, addr: u64, off: u32, align_mask: u32, is_write: bool, t: &str) {
        let has_saddr = (addtid || global) && saddr != 0x7D && saddr != 0x7F;
        if self.opt.mem_windows > 1 {
            let off64 = if global { format!("(uint64_t)(int64_t)(int){}", hex(off)) } else { format!("(uint64_t){}", hex(off)) };
            let ea = if addtid {
                if has_saddr {
                    let (s_lo, s_hi) = (self.sreg(saddr), self.sreg(saddr + 1));
                    format!("((((uint64_t){s_hi}) << 32) | (uint64_t){s_lo}) + (uint64_t)(4u * lane_id) + {off64}")
                } else {
                    format!("(uint64_t)(4u * lane_id) + {off64}")
                }
            } else if has_saddr {
                let (s_lo, s_hi) = (self.sreg(saddr), self.sreg(saddr + 1));
                let v_lo = self.vreg(addr);
                format!("((((uint64_t){s_hi}) << 32) | (uint64_t){s_lo}) + (uint64_t){v_lo} + {off64}")
            } else {
                let (v_lo, v_hi) = (self.vreg(addr), self.vreg(addr + 1));
                format!("((((uint64_t){v_hi}) << 32) | (uint64_t){v_lo}) + {off64}")
            };
            self.line(&format!("uint64_t {t}_ea = {ea};"));
            if is_write {
                self.window_write(&format!("(uint)({t}_ea >> 32)"));
            } else {
                self.window_read(&format!("(uint)({t}_ea >> 32)"));
            }
            if align_mask == 0 {
                self.line(&format!("uint {t}_a = (uint){t}_ea;"));
            } else {
                self.line(&format!("uint {t}_a = (uint){t}_ea & ~{align_mask}u;"));
            }
        } else {
            let base = if addtid {
                if has_saddr {
                    format!("{} + 4u * lane_id", self.sreg(saddr))
                } else {
                    "4u * lane_id".to_string()
                }
            } else {
                let v_lo = self.vreg(addr);
                if has_saddr {
                    format!("{} + {v_lo}", self.sreg(saddr))
                } else {
                    v_lo
                }
            };
            if align_mask == 0 {
                self.line(&format!("uint {t}_a = {base} + {};", hex(off)));
            } else {
                self.line(&format!("uint {t}_a = ({base} + {}) & ~{align_mask}u;", hex(off)));
            }
        }
    }
}

impl Em {
    /// MUBUF / MTBUF: raw loads and stores, typed (format) loads.
    pub(super) fn mubuf(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        if name.starts_with("buffer_atomic_") {
            return self.buffer_atomic(d, name);
        }
        // sub-dword accesses: (bytes, signed load?, store?)
        let small = match name {
            "buffer_load_ubyte" => Some((1u32, false, false)),
            "buffer_load_sbyte" => Some((1, true, false)),
            "buffer_load_ushort" => Some((2, false, false)),
            "buffer_load_sshort" => Some((2, true, false)),
            "buffer_store_byte" => Some((1, false, true)),
            "buffer_store_short" => Some((2, false, true)),
            _ => None,
        };
        if let Some((n, signed, store, half)) = d16_small(name.trim_start_matches("buffer_")) {
            return self.mubuf_d16(d, n, signed, store, half);
        }
        let d16_format = buffer_format_d16(name);
        let (kind, count) = match (small, d16_format) {
            (Some(_), _) => (BufKind::Load, 1),
            (None, Some((kind, components, _))) => (kind, (components + 1) / 2),
            (None, None) => buffer_op(name).ok_or("MUBUF")?,
        };
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        if f("LDS") != 0 || f("TFE") != 0 {
            return Err("MUBUF lds/tfe");
        }
        let (vdata, vaddr, srsrc) = (f("VDATA"), f("VADDR"), Self::field(d, "SRSRC"));
        let soff = self.code32(f("SOFFSET"), None, false).ok_or("op")?;
        let (offen, idxen) = (f("OFFEN") != 0, f("IDXEN") != 0);
        let (d0, d1, d2, d3) = (self.sreg(srsrc), self.sreg(srsrc + 1), self.sreg(srsrc + 2), self.sreg(srsrc + 3));
        // ADD_TID_ENABLE (V# word 3 bit 23) without IDXEN: the lane is the index (RDNA2, AnyPS5#21970)
        let index = if idxen { self.vreg(vaddr) } else { format!("select((({d3} >> 23) & 1u) != 0u, lane_id, 0u)") };
        let voff = if offen { self.vreg(vaddr + idxen as u64) } else { "0u".into() };
        let t = self.t();
        let is_store = small.map_or(matches!(kind, BufKind::Store | BufKind::FormatStore), |(_, _, s)| s);
        self.line(&format!("uint {t}_stride = ({d1} >> 16) & 0x3FFFu;"));
        if self.opt.mem_windows > 1 {
            self.line(&format!("uint64_t {t}_off = (uint64_t){voff} + (uint64_t){}u;", f("OFFSET")));
            self.line(&format!(
                "uint64_t {t}_ea = ((((uint64_t)({d1} & 0xFFFFu)) << 32) | (uint64_t){d0}) + (uint64_t){soff} + {t}_off + (uint64_t){t}_stride * (uint64_t){index};"
            ));
            if is_store {
                self.window_write(&format!("(uint)({t}_ea >> 32)"));
            } else {
                self.window_read(&format!("(uint)({t}_ea >> 32)"));
            }
            self.line(&format!("uint {t}_a = (uint){t}_ea;"));
        } else {
            self.line(&format!("uint {t}_off = {voff} + {}u;", f("OFFSET")));
            self.line(&format!("uint {t}_a = {d0} + {soff} + {t}_off + {t}_stride * {index};"));
        }
        let act = self.act();
        let multi = self.opt.mem_windows > 1;
        let in_range = |bytes: String| {
            if multi {
                format!("select({t}_stride == 0u, {t}_off + (uint64_t)({bytes}) <= (uint64_t){d2}, {index} < {d2})")
            } else {
                format!("select({t}_stride == 0u, {t}_off + {bytes} <= {d2}, {index} < {d2})")
            }
        };
        if let Some((n, signed, store)) = small {
            let ok = in_range(format!("{n}u"));
            let v = self.vreg(vdata);
            if store {
                self.line(&format!("if (and({act}, {ok})) st_bytes({t}_a, uint4({v}, 0u, 0u, 0u), {n}u);"));
            } else {
                let bits = 8 * n;
                let val = if signed {
                    format!("(uint)(((int)(ld_raw({t}_a).x << {}u)) >> {}u)", 32 - bits, 32 - bits)
                } else {
                    format!("(ld_raw({t}_a).x & {}u)", (1u64 << bits) - 1)
                };
                self.line(&format!("if ({act}) {v} = {ok} ? {val} : 0u;"));
            }
            return Ok(());
        }
        match kind {
            BufKind::Load => {
                // branch-free (see `smem`): a lane that is inactive or out of range reads offset
                // 0 and keeps its register / gets 0; one window switch per four dwords
                self.line(&format!("bool {t}_act = {act};"));
                if count == 1 {
                    let ok = in_range("4u".into());
                    let v = self.vreg(vdata);
                    self.line(&format!("bool {t}_ok = {ok};"));
                    self.line(&format!("uint {t}_v = mem.Load(select(and({t}_act, {t}_ok), {t}_a & ~3u, 0u));"));
                    self.line(&format!("{v} = select({t}_act, select({t}_ok, {t}_v, 0u), {v});"));
                } else {
                    let oks: Vec<String> = (0..4).map(|i| in_range(format!("{}u", 4 * i.min(count - 1) + 4))).collect();
                    let o = (0..4).map(|i| format!("{}u", 4 * i.min(count - 1))).collect::<Vec<_>>().join(", ");
                    self.line(&format!("bool4 {t}_ok = bool4({});", oks.join(", ")));
                    self.line(&format!("uint4 {t}_v = ucl_loadx4(select(and({t}_act, {t}_ok), ({t}_a & ~3u) + uint4({o}), 0u));"));
                    for i in 0..count {
                        let v = self.vreg(vdata + i);
                        let c = ["x", "y", "z", "w"][i as usize];
                        self.line(&format!("{v} = select({t}_act, select({t}_ok.{c}, {t}_v.{c}, 0u), {v});"));
                    }
                }
            }
            BufKind::Store => {
                let mut st = Vec::new();
                for i in 0..count {
                    let ok = in_range(format!("{}u", 4 * i + 4));
                    let v = self.vreg(vdata + i);
                    st.push(format!("if ({ok}) mem.Store(({t}_a + {}u) & ~3u, {v});", 4 * i));
                }
                self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
            }
            BufKind::FormatLoad => {
                // format from the instruction (tbuffer) or from the V# (dword3 [18:12]); DST_SEL from the V#
                let fmt = if d.enc.name == "ENC_MTBUF" { format!("{}u", f("FORMAT")) } else { format!("(({d3} >> 12) & 0x7Fu)") };
                self.line(&format!("uint {t}_info = FMT_INFO[min({fmt}, 77u)];"));
                self.line(&format!("bool {t}_int = ((({t}_info >> 3) & 7u) == 4u) || ((({t}_info >> 3) & 7u) == 5u);"));
                self.line(&format!("bool {t}_ok = and(({t}_info & 7u) != 0u, {});", in_range(format!("fmt_bytes({t}_info)"))));
                self.line(&format!("uint4 {t}_r = ld_raw({t}_a);"));
                self.line(&format!(
                    "uint4 {t}_c = uint4(fmt_comp({t}_r, {t}_info, 0u), fmt_comp({t}_r, {t}_info, 1u), fmt_comp({t}_r, {t}_info, 2u), fmt_comp({t}_r, {t}_info, 3u));"
                ));
                if let Some((_, components, high)) = d16_format {
                    let half = |component: u64| {
                        let selected = format!("dst_sel({t}_c, ({d3} >> {}u) & 7u, {t}_int)", 3 * component);
                        let sel = format!("(({d3} >> {}u) & 7u)", 3 * component);
                        format!("select({t}_int, {selected} & 0xFFFFu, d16_fmt({selected}, {sel}, {t}_info))")
                    };
                    let mut assigns = Vec::new();
                    if high {
                        let v = self.vreg(vdata);
                        assigns.push(format!("{v} = ({v} & 0xFFFFu) | ({t}_ok ? ({} << 16) : 0u);", half(0)));
                    } else {
                        for i in 0..count {
                            let lo = half(2 * i);
                            let hi = if 2 * i + 1 < components { half(2 * i + 1) } else { "0u".into() };
                            let v = self.vreg(vdata + i);
                            assigns.push(format!("{v} = {t}_ok ? ({lo} | ({hi} << 16)) : 0u;"));
                        }
                    }
                    self.line(&format!("if ({act}) {{ {} }}", assigns.join(" ")));
                    return Ok(());
                }
                let mut assigns = Vec::new();
                for i in 0..count {
                    let v = self.vreg(vdata + i);
                    assigns.push(format!("{v} = select({t}_ok, dst_sel({t}_c, ({d3} >> {}u) & 7u, {t}_int), 0u);", 3 * i));
                }
                self.line(&format!("if ({act}) {{ {} }}", assigns.join(" ")));
            }
            BufKind::FormatStore => {
                let fmt = if d.enc.name == "ENC_MTBUF" { format!("{}u", f("FORMAT")) } else { format!("(({d3} >> 12) & 0x7Fu)") };
                self.line(&format!("uint {t}_info = FMT_INFO[min({fmt}, 77u)];"));
                self.line(&format!("bool {t}_ok = and(({t}_info & 7u) != 0u, {});", in_range(format!("fmt_bytes({t}_info)"))));
                if let Some((_, components, high)) = d16_format {
                    self.line(&format!("uint {t}_ty = ({t}_info >> 3) & 7u;"));
                    let mut source = |component: u64| {
                        let v = self.vreg(vdata + if high { 0 } else { component / 2 });
                        let shift = if high || component & 1 != 0 { " >> 16" } else { "" };
                        let h = format!("(({v}{shift}) & 0xFFFFu)");
                        format!("select({t}_ty == 4u, {h}, select({t}_ty == 5u, (uint)(((int)({h} << 16)) >> 16), asuint(f16tof32({h}))))")
                    };
                    let vals: Vec<String> = (0..4).map(|i| if i < components { source(i) } else { "0u".into() }).collect();
                    self.line(&format!("if (and({act}, {t}_ok)) st_bytes({t}_a, fmt_pack(uint4({}), {t}_info), fmt_bytes({t}_info));", vals.join(", ")));
                    return Ok(());
                }
                let vals: Vec<String> = (0..4).map(|i| if i < count { self.vreg(vdata + i) } else { "0u".into() }).collect();
                self.line(&format!("if (and({act}, {t}_ok)) st_bytes({t}_a, fmt_pack(uint4({}), {t}_info), fmt_bytes({t}_info));", vals.join(", ")));
            }
        }
        Ok(())
    }
}

impl Em {
    // ---------------------------------------------------------------- cross-lane (DS)

    /// buffer_atomic_*: interlocked operations on the flat memory (GLC returns the old value).
    fn buffer_atomic(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let op = name.trim_start_matches("buffer_atomic_");
        let (vdata, vaddr, srsrc) = (f("VDATA"), f("VADDR"), Self::field(d, "SRSRC"));
        let soff = self.code32(f("SOFFSET"), None, false).ok_or("op")?;
        let (offen, idxen) = (f("OFFEN") != 0, f("IDXEN") != 0);
        let (d0, d1, d2) = (self.sreg(srsrc), self.sreg(srsrc + 1), self.sreg(srsrc + 2));
        let d3 = self.sreg(srsrc + 3);
        // ADD_TID_ENABLE (V# word 3 bit 23) without IDXEN: the lane is the index (RDNA2, AnyPS5#21970)
        let index = if idxen { self.vreg(vaddr) } else { format!("select((({d3} >> 23) & 1u) != 0u, lane_id, 0u)") };
        let voff = if offen { self.vreg(vaddr + idxen as u64) } else { "0u".into() };
        let t = self.t();
        let x2 = op.ends_with("_x2");
        let op = op.trim_end_matches("_x2");
        let bytes = if x2 { 8 } else { 4 };
        self.line(&format!("uint {t}_stride = ({d1} >> 16) & 0x3FFFu;"));
        if self.opt.mem_windows > 1 {
            self.line(&format!("uint64_t {t}_off = (uint64_t){voff} + (uint64_t){}u;", f("OFFSET")));
            self.line(&format!(
                "uint64_t {t}_ea = ((((uint64_t)({d1} & 0xFFFFu)) << 32) | (uint64_t){d0}) + (uint64_t){soff} + {t}_off + (uint64_t){t}_stride * (uint64_t){index};"
            ));
            self.window_write(&format!("(uint)({t}_ea >> 32)"));
            self.line(&format!("uint {t}_a = (uint){t}_ea & ~{}u;", bytes - 1));
            self.line(&format!("bool {t}_ok = select({t}_stride == 0u, {t}_off + (uint64_t){bytes}u <= (uint64_t){d2}, {index} < {d2});"));
        } else {
            self.line(&format!("uint {t}_off = {voff} + {}u;", f("OFFSET")));
            self.line(&format!("uint {t}_a = ({d0} + {soff} + {t}_off + {t}_stride * {index}) & ~{}u;", bytes - 1));
            self.line(&format!("bool {t}_ok = select({t}_stride == 0u, {t}_off + {bytes}u <= {d2}, {index} < {d2});"));
        }
        let act = self.act();
        if x2 {
            return self.atomic64(op, &format!("{t}_a"), vdata, vdata + 2, f("GLC") == 1, vdata, &format!("and({act}, {t}_ok)"));
        }
        let (v, cmp) = (self.vreg(vdata), self.vreg(vdata + 1));
        let body = rmw32(op, &At::Mem(format!("{t}_a")), &v, &cmp, &format!("{t}_old"), &t).ok_or("buffer_atomic")?;
        self.line(&format!("uint {t}_old = 0u;"));
        self.line(&format!("if (and({act}, {t}_ok)) {{ {body} }}"));
        if f("GLC") == 1 {
            self.line(&format!("{v} = select({act}, select({t}_ok, {t}_old, 0u), {v});"));
        }
        Ok(())
    }

    /// A 64-bit atomic (`_x2`) at byte address `a` of the flat memory; data in VGPRs
    /// `data`, `data + 1` (compare value of cmpswap at `cmp`); the old value to `dst` (GLC).
    #[allow(clippy::too_many_arguments)]
    fn atomic64(&mut self, op: &str, a: &str, data: u64, cmp: u64, glc: bool, dst: u64, active: &str) -> Result<(), &'static str> {
        let t = self.t();
        let (lo, hi) = (self.vreg(data), self.vreg(data + 1));
        let (clo, chi) = (self.vreg(cmp), self.vreg(cmp + 1));
        self.line(&format!("uint64_t {t}_v = (uint64_t){lo} | ((uint64_t){hi} << 32); uint64_t {t}_cmp = (uint64_t){clo} | ((uint64_t){chi} << 32); uint64_t {t}_old = 0;"));
        let body = rmw64(op, a, &format!("{t}_v"), &format!("{t}_cmp"), &format!("{t}_old"), &t).ok_or("atomic 64")?;
        self.line(&format!("if ({active}) {{ {body} }}"));
        if glc {
            let (r0, r1) = (self.vreg(dst), self.vreg(dst + 1));
            self.line(&format!("if ({active}) {{ {r0} = (uint){t}_old; {r1} = (uint)({t}_old >> 32); }}"));
        }
        Ok(())
    }

    /// buffer_* d16 sub-dword loads / stores (half of the VGPR, the other half kept).
    fn mubuf_d16(&mut self, d: &Decoded, n: u32, signed: bool, store: bool, half: u32) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let (vdata, vaddr, srsrc) = (f("VDATA"), f("VADDR"), Self::field(d, "SRSRC"));
        let soff = self.code32(f("SOFFSET"), None, false).ok_or("op")?;
        let (offen, idxen) = (f("OFFEN") != 0, f("IDXEN") != 0);
        let (d0, d1, d2) = (self.sreg(srsrc), self.sreg(srsrc + 1), self.sreg(srsrc + 2));
        let d3 = self.sreg(srsrc + 3);
        // ADD_TID_ENABLE (V# word 3 bit 23) without IDXEN: the lane is the index (RDNA2, AnyPS5#21970)
        let index = if idxen { self.vreg(vaddr) } else { format!("select((({d3} >> 23) & 1u) != 0u, lane_id, 0u)") };
        let voff = if offen { self.vreg(vaddr + idxen as u64) } else { "0u".into() };
        let t = self.t();
        self.line(&format!("uint {t}_stride = ({d1} >> 16) & 0x3FFFu;"));
        if self.opt.mem_windows > 1 {
            self.line(&format!("uint64_t {t}_off = (uint64_t){voff} + (uint64_t){}u;", f("OFFSET")));
            self.line(&format!(
                "uint64_t {t}_ea = ((((uint64_t)({d1} & 0xFFFFu)) << 32) | (uint64_t){d0}) + (uint64_t){soff} + {t}_off + (uint64_t){t}_stride * (uint64_t){index};"
            ));
            if store {
                self.window_write(&format!("(uint)({t}_ea >> 32)"));
            } else {
                self.window_read(&format!("(uint)({t}_ea >> 32)"));
            }
            self.line(&format!("uint {t}_a = (uint){t}_ea;"));
        } else {
            self.line(&format!("uint {t}_off = {voff} + {}u;", f("OFFSET")));
            self.line(&format!("uint {t}_a = {d0} + {soff} + {t}_off + {t}_stride * {index};"));
        }
        let ok = if self.opt.mem_windows > 1 {
            format!("select({t}_stride == 0u, {t}_off + (uint64_t){n}u <= (uint64_t){d2}, {index} < {d2})")
        } else {
            format!("select({t}_stride == 0u, {t}_off + {n}u <= {d2}, {index} < {d2})")
        };
        let act = self.act();
        let v = self.vreg(vdata);
        if store {
            self.line(&format!("if (and({act}, {ok})) st_bytes({t}_a, uint4({}, 0u, 0u, 0u), {n}u);", d16_data(&v, half)));
        } else {
            let raw = format!("select({ok}, ld_raw({t}_a).x, 0u)");
            self.line(&format!("if ({act}) {v} = {};", d16_merge(&v, &raw, n, signed, half)));
        }
        Ok(())
    }

    /// FLAT / global: the flat memory model (address = low 32 bits).
    pub(super) fn flat(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let op = name.trim_start_matches("global_").trim_start_matches("flat_").trim_start_matches("scratch_");
        let scratch = d.enc.name == "ENC_FLAT_SCRATCH";
        if let Some(a) = op.strip_prefix("atomic_") {
            return self.flat_atomic(d, a);
        }
        if scratch {
            return self.scratch(d, op);
        }
        if let Some((n, signed, store, half)) = flat_small(op) {
            let global = d.enc.name == "ENC_FLAT_GLBL";
            let saddr = f("SADDR");
            let raw = f("OFFSET") as u32;
            let off = if global { (((raw << 20) as i32) >> 20) as u32 } else { raw };
            let t = self.t();
            self.emit_flat_addr(global, false, saddr, f("ADDR"), off, 0, store, &t);
            let act = self.act();
            if store {
                let v = self.vreg(f("DATA"));
                self.line(&format!("if ({act}) st_bytes({t}_a, uint4({}, 0u, 0u, 0u), {n}u);", d16_data(&v, half)));
            } else {
                let v = self.vreg(f("VDST"));
                self.line(&format!("if ({act}) {v} = {};", d16_merge(&v, &format!("ld_raw({t}_a).x"), n, signed, half)));
            }
            return Ok(());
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
            // the *_addtid forms have no ADDR operand in the spec: scalar base only
            "load_dword_addtid" => (false, 1),
            "store_dword_addtid" => (true, 1),
            _ => return Err("FLAT"),
        };
        let global = d.enc.name == "ENC_FLAT_GLBL";
        let saddr = f("SADDR");
        let raw = f("OFFSET") as u32;
        let off = if global { (((raw << 20) as i32) >> 20) as u32 } else { raw };
        let t = self.t();
        self.emit_flat_addr(global, op.ends_with("_addtid"), saddr, f("ADDR"), off, 0, store, &t);
        let act = self.act();
        let mut st = Vec::new();
        for i in 0..count {
            if store {
                let v = self.vreg(f("DATA") + i);
                st.push(format!("mem.Store(({t}_a + {}u) & ~3u, {v});", 4 * i));
            } else {
                let v = self.vreg(f("VDST") + i);
                // (with constant data in the code: `rodata_loader`)
                let load = if self.opt.rodata.is_empty() { "mem.Load" } else { "ucl_gload" };
                st.push(format!("{v} = {load}(({t}_a + {}u) & ~3u);", 4 * i));
            }
        }
        self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
        Ok(())
    }

    /// scratch_*: per-lane private memory (`ucl_scratch`); address = SADDR or VADDR + offset.
    fn scratch(&mut self, d: &Decoded, op: &str) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        self.uses_scratch = true;
        let saddr = f("SADDR");
        let base = if saddr != 0x7D && saddr != 0x7F { self.sreg(saddr) } else { self.vreg(f("ADDR")) };
        let raw = f("OFFSET") as u32;
        let off = (((raw << 20) as i32) >> 20) as u32;
        let t = self.t();
        self.line(&format!("uint {t}_a = {base} + {};", hex(off)));
        let act = self.act();
        if let Some((n, signed, store, half)) = flat_small(op) {
            if store {
                let v = self.vreg(f("DATA"));
                self.line(&format!("if ({act}) scr_st({t}_a, {}, {n}u);", d16_data(&v, half)));
            } else {
                let v = self.vreg(f("VDST"));
                self.line(&format!("if ({act}) {v} = {};", d16_merge(&v, &format!("scr_ld({t}_a)"), n, signed, half)));
            }
            return Ok(());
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
            _ => return Err("SCRATCH"),
        };
        let mut st = Vec::new();
        for i in 0..count {
            let slot = format!("ucl_scratch[(({t}_a + {}u) >> 2) & 1023u]", 4 * i);
            if store {
                st.push(format!("{slot} = {};", self.vreg(f("DATA") + i)));
            } else {
                st.push(format!("{} = {slot};", self.vreg(f("VDST") + i)));
            }
        }
        self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
        Ok(())
    }

    /// FLAT / global atomics on the flat memory (dword ops; float min / max by a CAS loop).
    fn flat_atomic(&mut self, d: &Decoded, op: &str) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let global = d.enc.name == "ENC_FLAT_GLBL";
        let saddr = f("SADDR");
        let raw = f("OFFSET") as u32;
        let off = if global { (((raw << 20) as i32) >> 20) as u32 } else { raw };
        let t = self.t();
        let x2 = op.ends_with("_x2");
        let op = op.trim_end_matches("_x2");
        self.emit_flat_addr(global, false, saddr, f("ADDR"), off, if x2 { 7 } else { 3 }, true, &t);
        let act = self.act();
        if x2 {
            let data = f("DATA");
            return self.atomic64(op, &format!("{t}_a"), data, data + 2, f("GLC") == 1, f("VDST"), &act);
        }
        let v = self.vreg(f("DATA"));
        self.line(&format!("uint {t}_old = 0u;"));
        let cmpv = self.vreg(f("DATA") + 1);
        let body = match op {
            "inc" | "dec" | "csub" | "fcmpswap" => rmw32(op, &At::Mem(format!("{t}_a")), &v, &cmpv, &format!("{t}_old"), &t).ok_or("FLAT atomic")?,
            "add" => format!("mem.InterlockedAdd({t}_a, {v}, {t}_old);"),
            "sub" => format!("mem.InterlockedAdd({t}_a, 0u - {v}, {t}_old);"),
            "and" => format!("mem.InterlockedAnd({t}_a, {v}, {t}_old);"),
            "or" => format!("mem.InterlockedOr({t}_a, {v}, {t}_old);"),
            "xor" => format!("mem.InterlockedXor({t}_a, {v}, {t}_old);"),
            "swap" => format!("mem.InterlockedExchange({t}_a, {v}, {t}_old);"),
            "umin" => format!("mem.InterlockedMin({t}_a, {v}, {t}_old);"),
            "umax" => format!("mem.InterlockedMax({t}_a, {v}, {t}_old);"),
            "smin" => format!("int {t}_s; mem.InterlockedMin({t}_a, (int){v}, {t}_s); {t}_old = (uint){t}_s;"),
            "smax" => format!("int {t}_s; mem.InterlockedMax({t}_a, (int){v}, {t}_s); {t}_old = (uint){t}_s;"),
            "cmpswap" => {
                let cmp = self.vreg(f("DATA") + 1);
                format!("mem.InterlockedCompareExchange({t}_a, {cmp}, {v}, {t}_old);")
            }
            "fmin" | "fmax" => float_minmax_mem(op == "fmin", false, &format!("{t}_a"), &v, &format!("{t}_old"), &t),
            _ => return Err("FLAT atomic"),
        };
        self.line(&format!("if ({act}) {{ {body} }}"));
        if f("GLC") == 1 {
            let dst = self.vreg(f("VDST"));
            self.line(&format!("if ({act}) {dst} = {t}_old;"));
        }
        Ok(())
    }

    /// LDS (`groupshared`, compute only) and the DS cross-lane permutes.
    pub(super) fn ds(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let act = self.act();
        let t = self.t();
        let (o0, o1) = (f("OFFSET0"), f("OFFSET1"));
        let off16 = o0 | o1 << 8;
        match name {
            "ds_swizzle_b32" => {
                let a = self.vreg(f("ADDR"));
                let (decl, src) = swizzle_source(off16, &format!("{t}_lanes"));
                if let Some(decl) = decl {
                    self.line(&decl);
                }
                let (el, eh) = (self.sreg(126), self.sreg(127));
                let eh = if self.opt.wave64 { eh } else { "0u".into() };
                self.line(&format!("uint {t}_l = {src};"));
                let rla = self.rla_half_fn();
                self.line(&format!("uint {t} = {rla}({a}, {t}_l);"));
                self.line(&format!("{t} = select(lanebit_at({el}, {eh}, {t}_l), {t}, 0u);"));
                let dst = Dst::V(f("VDST"));
                self.write32(&dst, &t);
                return Ok(());
            }
            "ds_bpermute_b32" => {
                let (a, v) = (self.vreg(f("ADDR")), self.vreg(f("DATA0")));
                let m = if self.opt.wave64 { 63 } else { 31 };
                let (el, eh) = (self.sreg(126), self.sreg(127));
                let eh = if self.opt.wave64 { eh } else { "0u".into() };
                self.line(&format!("uint {t}_l = (({a} + {off16}u) >> 2) & {m}u;"));
                let rla = if self.x64() {
                    self.x64_words = 32;
                    "ucl_x_rla_any"
                } else {
                    "rla"
                };
                self.line(&format!("uint {t} = {rla}({v}, {t}_l);"));
                // a 32-lane wave of a wave64 VS / PS: lanes 32..63 hold a constant (`upper_lanes`)
                if let Some(Read::Const(c)) = self.upper.as_ref().and_then(|u| u.reads.get(&d.pc)).copied() {
                    self.line(&format!("{t} = select(and(ucl_hw32, {t}_l >= 32u), {c:#010x}u, {t});"));
                }
                self.line(&format!("{t} = select(lanebit_at({el}, {eh}, {t}_l), {t}, 0u);"));
                let dst = Dst::V(f("VDST"));
                self.write32(&dst, &t);
                return Ok(());
            }
            // forward permute: each active lane sends DATA0 to lane ((ADDR + offset) >> 2) & 31
            // of its own 32-lane half, in wave64 too: on RDNA2 it never crosses the halves
            // (measured in native wave64 and wave32 on gfx1036, and in #925). Of several
            // senders to one lane the highest wins; an active lane nobody sends to gets 0; no
            // LDS memory is used. Each receiver looks at the 32 senders of its half in lane
            // order, so the split wave64 form needs no exchange (`rla_half_fn`, as ds_swizzle).
            // After #925 by @maximecmb.
            "ds_permute_b32" => {
                if self.opt.wave64 && self.opt.split_wave64 && matches!(self.opt.mode, Mode::Vertex(_) | Mode::Pixel(_)) {
                    // a 32-lane wave stands for a console wave whose lanes 32..63 do not exist,
                    // and `upper_lanes` does not model this instruction's writes to them
                    return Err("ds_permute_b32 in a wave64 VS / PS that may run in 32-lane waves");
                }
                let (a, v) = (self.vreg(f("ADDR")), self.vreg(f("DATA0")));
                let (el, eh) = (self.sreg(126), self.sreg(127));
                let eh = if self.opt.wave64 { eh } else { "0u".into() };
                let rla = self.rla_half_fn();
                self.line(&format!("uint {t}_a = {a} + {off16}u;"));
                self.line(&format!("uint {t} = 0u, {t}_h = lane_id & 0x20u;"));
                self.line(&format!("[loop] for (uint {t}_k = 0u; {t}_k < 32u; {t}_k++) {{"));
                self.line(&format!("    uint {t}_s = {t}_h | {t}_k, {t}_sa = {rla}({t}_a, {t}_s), {t}_sd = {rla}({v}, {t}_s);"));
                self.line(&format!("    if (lanebit_at({el}, {eh}, {t}_s) && (({t}_sa >> 2) & 31u) == (lane_id & 31u)) {t} = {t}_sd;"));
                self.line("}");
                let dst = Dst::V(f("VDST"));
                self.write32(&dst, &t);
                return Ok(());
            }
            _ => {}
        }
        if !matches!(self.opt.mode, Mode::Kernel | Mode::Mesh(_) | Mode::Geometry(_) | Mode::Compute(_)) {
            return Err("LDS outside compute");
        }
        // geometry mode: where each GS lane puts its output vertices (lowest LDS address written)
        let gs_phase = match &self.opt.mode {
            Mode::Geometry(g) => g.gs_start.is_some_and(|s| d.pc >= s),
            _ => false,
        };
        // GDS=1: the access goes to the global data share, a separate memory, not the group's LDS
        if f("GDS") != 0 {
            return Err("GDS");
        }
        // split wave64: the console runs a wave's LDS accesses in order for all 64 lanes, the
        // halves do not – a read first meets the other half when either may have written LDS
        // since they last met, a write when either may have read it (`ucl_x_lw`, the same in
        // both: they run the same instructions; every meet clears it)
        if self.x64() && self.writes_lds {
            let (wait, set) = x64_lds_order(name);
            if wait != 0 {
                self.line(&format!("if ((ucl_x_lw & {wait}u) != 0u) ucl_x_meet();"));
                // the access does not run after a rendezvous whose partner did not arrive
                if self.x64_spin() {
                    self.line(if self.safe_barrier { "if (ucl_x_dead) { ucl_s_barrier_exit(); return; }" } else { "if (ucl_x_dead) return;" });
                }
            }
            if set != 0 {
                self.line(&format!("ucl_x_lw |= {set}u;"));
            }
        }
        // ADDTID forms have no ADDR VGPR: byte address = M0[15:0] + offset16 + 4 * lane_id.
        if matches!(name, "ds_write_addtid_b32" | "ds_read_addtid_b32") {
            self.uses_lds = true;
            let m0 = self.sreg(124);
            let at = format!("(({m0} & 0xFFFFu) + {off16}u + 4u * lane_id)");
            let slot = if self.x64() {
                format!("ucl_lds[min((({at}) >> 2) & 8191u, UCL_X_LDS_TOP)]")
            } else if self.safe_barrier {
                format!("ucl_lds[min((({at}) >> 2) & 8191u, UCL_LDS_TOP)]")
            } else {
                format!("ucl_lds[(({at}) >> 2) & 8191u]")
            };
            if name == "ds_write_addtid_b32" {
                let src = self.vreg(f("DATA0"));
                self.line(&format!("if ({act}) {{ {slot} = {src}; }}"));
                if gs_phase {
                    self.line(&format!("if ({act}) ucl_gs_base = min(ucl_gs_base, {at});"));
                }
            } else {
                let dst = self.vreg(f("VDST"));
                self.line(&format!("if ({act}) {{ {dst} = {slot}; }}"));
            }
            return Ok(());
        }
        self.uses_lds = true;
        // the address is read before any result is written (ds_read2_b32 v[0:1], v0 …)
        let addr = self.vreg(f("ADDR"));
        let a = format!("{t}_ad");
        self.line(&format!("uint {a} = {addr};"));
        // split wave64 / safe_barrier: runtime state lives in the top of the LDS block
        let x64 = self.x64();
        let safe_bar = self.safe_barrier;
        let lds = |at: String| {
            if x64 {
                format!("ucl_lds[min((({at}) >> 2) & 8191u, UCL_X_LDS_TOP)]")
            } else if safe_bar {
                format!("ucl_lds[min((({at}) >> 2) & 8191u, UCL_LDS_TOP)]")
            } else {
                format!("ucl_lds[(({at}) >> 2) & 8191u]")
            }
        };
        let mut st = Vec::new();
        let rw = |n: &str| -> Option<(bool, u64, u64, bool)> {
            // (write?, dwords per element, stride of offsets (bytes), two elements?)
            Some(match n {
                "ds_read_b32" => (false, 1, 1, false),
                "ds_read_b64" => (false, 2, 1, false),
                "ds_read_b96" => (false, 3, 1, false),
                "ds_read_b128" => (false, 4, 1, false),
                "ds_write_b32" => (true, 1, 1, false),
                "ds_write_b64" => (true, 2, 1, false),
                "ds_write_b96" => (true, 3, 1, false),
                "ds_write_b128" => (true, 4, 1, false),
                "ds_read2_b32" => (false, 1, 4, true),
                "ds_read2_b64" => (false, 2, 8, true),
                "ds_read2st64_b32" => (false, 1, 256, true),
                "ds_read2st64_b64" => (false, 2, 512, true),
                "ds_write2_b32" => (true, 1, 4, true),
                "ds_write2_b64" => (true, 2, 8, true),
                "ds_write2st64_b32" => (true, 1, 256, true),
                "ds_write2st64_b64" => (true, 2, 512, true),
                _ => return None,
            })
        };
        // d16 8 / 16-bit LDS accesses (half of the VGPR)
        if let Some((bits, signed, write, half)) = ds_d16(name) {
            let at = format!("{a} + {off16}u");
            let slot = lds(at.clone());
            let sh = format!("((({at}) & 3u) * 8u)");
            let mask = (1u64 << bits) - 1;
            if write {
                let v = d16_data(&self.vreg(f("DATA0")), half);
                self.line(&format!("if ({act}) {{ InterlockedAnd({slot}, ~({mask}u << {sh})); InterlockedOr({slot}, ({v} & {mask}u) << {sh}); }}"));
            } else {
                let v = self.vreg(f("VDST"));
                let raw = format!("({slot} >> {sh})");
                self.line(&format!("if ({act}) {v} = {};", d16_merge(&v, &raw, bits / 8, signed, half)));
            }
            return Ok(());
        }
        // 8 / 16-bit LDS accesses: atomic and / or keep the rest of the dword intact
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
            let at = format!("{a} + {off16}u");
            let slot = lds(at.clone());
            let sh = format!("((({at}) & 3u) * 8u)");
            let mask = (1u64 << bits) - 1;
            if write {
                let v = self.vreg(f("DATA0"));
                self.line(&format!(
                    "if ({act}) {{ InterlockedAnd({slot}, ~({mask}u << {sh})); InterlockedOr({slot}, ({v} & {mask}u) << {sh}); }}"
                ));
            } else {
                let v = self.vreg(f("VDST"));
                let val = if signed {
                    format!("(uint)(((int)((({slot} >> {sh}) & {mask}u) << {}u)) >> {}u)", 32 - bits, 32 - bits)
                } else {
                    format!("(({slot} >> {sh}) & {mask}u)")
                };
                self.line(&format!("if ({act}) {v} = {val};"));
            }
            return Ok(());
        }
        if let Some((write, n, stride, two)) = rw(name) {
            let addrs: Vec<String> = if two {
                vec![format!("{a} + {}u", o0 * stride), format!("{a} + {}u", o1 * stride)]
            } else {
                vec![format!("{a} + {off16}u")]
            };
            let (vd, d0, d1) = (f("VDST"), f("DATA0"), f("DATA1"));
            for (e, at) in addrs.iter().enumerate() {
                for k in 0..n {
                    let slot = lds(format!("{at} + {}u", 4 * k));
                    if write {
                        let src = self.vreg(if e == 0 { d0 } else { d1 } + k);
                        st.push(format!("{slot} = {src};"));
                    } else {
                        let v = self.vreg(vd + e as u64 * n + k);
                        st.push(format!("{v} = {slot};"));
                    }
                }
            }
            self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
            if write && gs_phase {
                let lowest = addrs.iter().map(|x| format!("({x})")).reduce(|p, q| format!("min({p}, {q})")).unwrap_or_default();
                self.line(&format!("if ({act}) ucl_gs_base = min(ucl_gs_base, {lowest});"));
            }
            return Ok(());
        }
        let (op, rtn) = match name.strip_prefix("ds_") {
            Some(r) if r.contains("_rtn_") => (r.replacen("_rtn", "", 1), true),
            Some(r) => (r.to_string(), false),
            None => return Err("DS"),
        };
        // two exchanges (ds_wrxchg2(st64)_rtn_b32): old values to VDST, VDST + 1
        if op == "wrxchg2_b32" || op == "wrxchg2st64_b32" {
            let stride = if op == "wrxchg2_b32" { 4 } else { 256 };
            let (s0, s1) = (lds(format!("{a} + {}u", o0 * stride)), lds(format!("{a} + {}u", o1 * stride)));
            let (v0, v1) = (self.vreg(f("DATA0")), self.vreg(f("DATA1")));
            self.line(&format!("uint {t}_o0 = 0u, {t}_o1 = 0u; if ({act}) {{ InterlockedExchange({s0}, {v0}, {t}_o0); InterlockedExchange({s1}, {v1}, {t}_o1); }}"));
            if rtn {
                let (r0, r1) = (self.vreg(f("VDST")), self.vreg(f("VDST") + 1));
                self.line(&format!("if ({act}) {{ {r0} = {t}_o0; {r1} = {t}_o1; }}"));
            }
            return Ok(());
        }
        // operands: cmpst = (compare DATA0, new DATA1), mskor = (mask DATA0, or DATA1)
        let (d0, d1) = (self.vreg(f("DATA0")), self.vreg(f("DATA1")));
        let (v, v2) = if op.starts_with("cmpst_") { (d1, d0) } else { (d0, d1) };
        let slot = lds(format!("{a} + {off16}u"));
        let body = rmw32(&op, &At::Ref(slot), &v, &v2, &format!("{t}_o"), &t).ok_or("DS")?;
        self.line(&format!("uint {t}_o = 0u; if ({act}) {{ {body} }}"));
        if rtn {
            let r = self.vreg(f("VDST"));
            self.line(&format!("if ({act}) {r} = {t}_o;"));
        }
        Ok(())
    }
}

/// Where a 32-bit atomic works: a byte address in `mem`, or an lvalue (LDS slot, texel).
pub(super) enum At {
    Mem(String),
    Ref(String),
}

/// A 32-bit atomic read-modify-write: HLSL statements leaving the old value in `old` (a
/// declared uint). `v` = data, `v2` = second operand (cmpswap: the compare value; DS mskor:
/// the or value). Operations without an HLSL intrinsic run as a bounded compare-exchange
/// loop. Operation names as in buffer / flat / image (`umin`) and DS (`min_u32`).
pub(super) fn rmw32(op: &str, at: &At, v: &str, v2: &str, old: &str, t: &str) -> Option<String> {
    let direct = |f: &str, val: &str| match at {
        At::Mem(a) => format!("mem.{f}({a}, {val}, {old});"),
        At::Ref(r) => format!("{f}({r}, {val}, {old});"),
    };
    let cas = |new: String| {
        let (load, cx) = match at {
            At::Mem(a) => (format!("mem.Load({a})"), format!("mem.InterlockedCompareExchange({a}, {t}_c, {t}_n, {t}_p);")),
            At::Ref(r) => (r.clone(), format!("InterlockedCompareExchange({r}, {t}_c, {t}_n, {t}_p);")),
        };
        format!(
            "uint {t}_c = {load}; [allow_uav_condition] for (uint {t}_i = 0u; {t}_i < 4096u; {t}_i++) {{ uint {t}_n = {new}; uint {t}_p = 0u; {cx} if ({t}_p == {t}_c) break; {t}_c = {t}_p; }} {old} = {t}_c;"
        )
    };
    let c = format!("{t}_c");
    let signed = |f: &str, pick: &str| match at {
        At::Mem(a) => format!("int {t}_s = 0; mem.{f}({a}, (int){v}, {t}_s); {old} = (uint){t}_s;"),
        At::Ref(_) => cas(format!("(uint){pick}((int){c}, (int){v})")),
    };
    Some(match op {
        "add" | "add_u32" => direct("InterlockedAdd", v),
        "sub" => direct("InterlockedAdd", &format!("(0u - {v})")),
        // LDS: NVIDIA's Blackwell drivers refuse a pipeline (E_OUTOFMEMORY) with a group-shared
        // add of a negated value. The wave op is always 0; it hides the negation from the driver
        "sub_u32" => direct("InterlockedAdd", &format!("((0u - {v}) | WaveActiveBitOr(0u))")),
        "and" | "and_b32" => direct("InterlockedAnd", v),
        "or" | "or_b32" => direct("InterlockedOr", v),
        "xor" | "xor_b32" => direct("InterlockedXor", v),
        "swap" | "wrxchg_b32" => direct("InterlockedExchange", v),
        "umin" | "min_u32" => direct("InterlockedMin", v),
        "umax" | "max_u32" => direct("InterlockedMax", v),
        "cmpswap" | "cmpst_b32" => match at {
            At::Mem(a) => format!("mem.InterlockedCompareExchange({a}, {v2}, {v}, {old});"),
            At::Ref(r) => format!("InterlockedCompareExchange({r}, {v2}, {v}, {old});"),
        },
        // IEEE-754 float compare-swap: -0.0 == +0.0 swaps, NaN == NaN keeps (UCL-BT-042)
        "fcmpswap" | "cmpst_f32" => {
            let (load, cx) = match at {
                At::Mem(a) => (
                    format!("mem.InterlockedOr({a}, 0u, {t}_c);"),
                    format!("mem.InterlockedCompareExchange({a}, {t}_c, {v}, {t}_p);"),
                ),
                At::Ref(r) => (
                    format!("InterlockedOr({r}, 0u, {t}_c);"),
                    format!("InterlockedCompareExchange({r}, {t}_c, {v}, {t}_p);"),
                ),
            };
            format!(
                "uint {t}_c = 0u; {load} [allow_uav_condition] for (uint {t}_i = 0u; {t}_i < 4096u; {t}_i++) {{ if (({t}_c & 0x7FFFFFFFu) > 0x7F800000u || ({t}_c != {v2} && (({t}_c | {v2}) & 0x7FFFFFFFu) != 0u)) break; uint {t}_p = 0u; {cx} if ({t}_p == {t}_c) break; {t}_c = {t}_p; }} {old} = {t}_c;"
            )
        }
        "smin" | "min_i32" => signed("InterlockedMin", "min"),
        "smax" | "max_i32" => signed("InterlockedMax", "max"),
        "fmin" | "fmax" | "min_f32" | "max_f32" => {
            let min = op == "fmin" || op == "min_f32";
            match at {
                At::Mem(a) => float_minmax_mem(min, false, a, v, old, t),
                At::Ref(_) => cas(format!("asuint({}(asfloat({c}), asfloat({v})))", if min { "min" } else { "max" })),
            }
        }
        "rsub" | "rsub_u32" => cas(format!("{v} - {c}")),
        "inc" | "inc_u32" => cas(format!("select({c} >= {v}, 0u, {c} + 1u)")),
        "dec" | "dec_u32" => cas(format!("select(or({c} == 0u, {c} > {v}), {v}, {c} - 1u)")),
        "csub" => cas(format!("select({c} >= {v}, {c} - {v}, 0u)")),
        "add_f32" => cas(format!("asuint(asfloat({c}) + asfloat({v}))")),
        "mskor_b32" => cas(format!("({c} & ~{v}) | {v2}")),
        _ => return None,
    })
}

/// A 64-bit atomic at byte address `a` of the flat memory (SM 6.6 InterlockedXxx64);
/// `v`, `cmp`, `old` are uint64_t variables.
fn rmw64(op: &str, a: &str, v: &str, cmp: &str, old: &str, t: &str) -> Option<String> {
    if matches!(op, "inc" | "dec") {
        let c = format!("{t}_c");
        let new = if op == "inc" {
            format!("({c} >= {v}) ? (uint64_t)0 : {c} + (uint64_t)1")
        } else {
            format!("({c} == (uint64_t)0 || {c} > {v}) ? {v} : {c} - (uint64_t)1")
        };
        return Some(format!(
            "uint2 {t}_l = mem.Load2({a}); uint64_t {t}_c = (uint64_t){t}_l.x | ((uint64_t){t}_l.y << 32); [allow_uav_condition] for (uint {t}_i = 0u; {t}_i < 4096u; {t}_i++) {{ uint64_t {t}_n = {new}; uint64_t {t}_p = 0; mem.InterlockedCompareExchange64({a}, {t}_c, {t}_n, {t}_p); if ({t}_p == {t}_c) break; {t}_c = {t}_p; }} {old} = {t}_c;"
        ));
    }
    let f = match op {
        "add" | "sub" => "InterlockedAdd64",
        "and" => "InterlockedAnd64",
        "or" => "InterlockedOr64",
        "xor" => "InterlockedXor64",
        "swap" => "InterlockedExchange64",
        "umin" => "InterlockedMin64",
        "umax" => "InterlockedMax64",
        "smin" | "smax" => {
            let f = if op == "smin" { "InterlockedMin64" } else { "InterlockedMax64" };
            return Some(format!("int64_t {t}_s = 0; mem.{f}({a}, (int64_t){v}, {t}_s); {old} = (uint64_t){t}_s;"));
        }
        "cmpswap" => return Some(format!("mem.InterlockedCompareExchange64({a}, {cmp}, {v}, {old});")),
        // IEEE-754 f64 compare-swap via pure u64 bitwise checks (no DoubleExtensions needed)
        "fcmpswap" => {
            return Some(format!(
                "uint64_t {t}_c = 0; mem.InterlockedOr64({a}, (uint64_t)0, {t}_c); [allow_uav_condition] for (uint {t}_i = 0u; {t}_i < 4096u; {t}_i++) {{ if (({t}_c & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull || ({t}_c != {cmp} && (({t}_c | {cmp}) & 0x7FFFFFFFFFFFFFFFull) != 0ull)) break; uint64_t {t}_p = 0; mem.InterlockedCompareExchange64({a}, {t}_c, {v}, {t}_p); if ({t}_p == {t}_c) break; {t}_c = {t}_p; }} {old} = {t}_c;"
            ));
        }
        "fmin" | "fmax" => return Some(float_minmax_mem(op == "fmin", true, a, v, old, t)),
        _ => return None,
    };
    let val = if op == "sub" { format!("((uint64_t)0 - {v})") } else { v.to_string() };
    Some(format!("mem.{f}({a}, {val}, {old});"))
}

/// Float min / max at byte address `a` of the flat memory as one integer atomic (no CAS loop:
/// a program with 168 such loops was too much for the driver's compiler). Non-negative floats
/// order like signed ints, negative ones like unsigned ints in reverse. The operand takes the
/// signed path iff its bits are at most those of +inf: +0.0 … +inf. -0.0 (sign bit set)
/// compares equal to 0.0 as a float but orders below every non-negative value here, so it
/// takes the unsigned path, as do negative values and NaNs. `x2`: f64 (`v`, `old` are
/// uint64_t), else f32 (uint).
fn float_minmax_mem(min: bool, x2: bool, a: &str, v: &str, old: &str, t: &str) -> String {
    let (pos, neg) = if min { ("InterlockedMin", "InterlockedMax") } else { ("InterlockedMax", "InterlockedMin") };
    if x2 {
        format!(
            "if ({v} <= 0x7FF0000000000000ull) {{ int64_t {t}_s = 0; mem.{pos}64({a}, (int64_t){v}, {t}_s); {old} = (uint64_t){t}_s; }} else {{ mem.{neg}64({a}, {v}, {old}); }}"
        )
    } else {
        format!("if ({v} <= 0x7F800000u) {{ int {t}_s = 0; mem.{pos}({a}, asint({v}), {t}_s); {old} = asuint({t}_s); }} else {{ mem.{neg}({a}, {v}, {old}); }}")
    }
}

/// Sub-dword d16 forms: (bytes, sign-extend, store, half: 0 low / 1 high) by the name after
/// the `buffer_` / `flat_` / `global_` prefix.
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

/// FLAT / global sub-dword forms (plain and d16): (bytes, sign-extend, store, half: 0 low,
/// 1 high, 2 = the whole VGPR).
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

/// DS d16 forms: (bits, sign-extend, write, half).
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

/// The data a d16 store takes from VGPR `v` (half 1: the high 16 bits).
fn d16_data(v: &str, half: u32) -> String {
    if half == 1 {
        format!("({v} >> 16)")
    } else {
        v.to_string()
    }
}

/// VGPR `v` after loading `n` bytes (`raw`, low bits) as half 0 / 1 (the other half kept)
/// or as the whole register (half 2).
fn d16_merge(v: &str, raw: &str, n: u32, signed: bool, half: u32) -> String {
    let bits = 8 * n;
    let val = if signed { format!("(uint)(((int)(({raw}) << {}u)) >> {}u)", 32 - bits, 32 - bits) } else { format!("(({raw}) & {}u)", (1u64 << bits) - 1) };
    match half {
        0 => format!("({v} & 0xFFFF0000u) | ({val} & 0xFFFFu)"),
        1 => format!("({v} & 0xFFFFu) | ({val} << 16)"),
        _ => val,
    }
}

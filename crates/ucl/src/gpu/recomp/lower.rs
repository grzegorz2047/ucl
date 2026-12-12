//! Lowering of console programs to DXIL-shaped IR, for the direct backend (`UCL_RECOMP_DXIL`).
//!
//! The console CFG is kept: blocks become blocks, and every register dword is an SSA value
//! (`ssa`). EXEC is not a number here but each lane's own bit (`i1`): a mask branch
//! (`s_cbranch_execz`, `vccz`, SCC of a mask op) is a branch of each lane on its bit, and a
//! vector instruction keeps a guard (`select(bit, new, old)`) only where `lane_masks` could not
//! prove the bit set. An SGPR therefore has two views: its number (`Var::S`) and, when it holds
//! a mask, the lane's bit of it (`Var::M`). Writing one view leaves a marker in the other – `undef`
//! – so a number read where only a mask was written (or the reverse, across a join) is found once
//! every phi is complete, and the program is refused (it stays on the HLSL path). A bit read where
//! only a number was written is the lane's bit of that number. At the end of the program every
//! lane is back, so a mask stored as a number there is the wave's ballot of the bits.
//!
//! Kernel mode only for now (the ABI of `runner`): registers come from `io` and go back to `res`.
//! The IR is written through `Ir`, the part of the DXIL module builder this needs.

use std::collections::HashSet;

use super::lane_masks::{self, Edge, Summary};
use super::ssa::{Sink, Ssa, Var};
use super::{KERNEL_SCC_SLOT, KERNEL_SGPRS, KERNEL_VGPRS};
use crate::gpu::rdna2::{self, Decoded, Variant};

type R<T> = Result<T, String>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bin {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    LShr,
    AShr,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cmp {
    Eq,
    Ne,
    Ult,
    Ule,
    Ugt,
    Uge,
    Slt,
    Sle,
    Sgt,
    Sge,
}

/// What the lowering needs from the DXIL module builder. Blocks are numbered in the order
/// `new_block` creates them, the first being the entry; `And` / `Or` / `Xor` take `i1` or `i32`.
pub trait Ir: Sink {
    fn marker(&mut self, var: Var) -> Self::V {
        self.undef(var)
    }
    fn new_block(&mut self) -> usize;
    fn at(&mut self, block: usize);
    fn int(&mut self, v: u32) -> Self::V;
    fn boolean(&mut self, v: bool) -> Self::V;
    fn bin(&mut self, op: Bin, a: Self::V, b: Self::V) -> Self::V;
    fn icmp(&mut self, c: Cmp, a: Self::V, b: Self::V) -> Self::V;
    fn select(&mut self, c: Self::V, a: Self::V, b: Self::V) -> Self::V;
    /// `i1` → `i32` (0 / 1)
    fn zext(&mut self, b: Self::V) -> Self::V;
    /// the console lane of this thread
    fn lane(&mut self) -> Self::V;
    /// compute: the group's id, component k (x, y, z)
    fn group_id(&mut self, k: u32) -> Self::V;
    /// compute, a group of `threads`: this thread's console thread (its flat index in the group)
    /// and that thread's id (x, y, z). The console forms a wave from consecutive threads, lane l
    /// the l-th of them, so the flat index is the wave's first thread plus `lane()`; a PC driver
    /// need not, in 2-D / 3-D groups, so the threads are numbered as the waves arrive
    fn compute_ids(&mut self, threads: [u32; 3]) -> (Self::V, [Self::V; 3]);
    /// the wave's ballot of `c`: lanes 0–31, 32–63
    fn ballot(&mut self, c: Self::V) -> [Self::V; 2];
    /// `ballot` where only the word of this lane's 32-lane half is used (the other may be
    /// anything): a wave64 split into two 32-lane hardware waves needs no exchange for it
    fn ballot_half(&mut self, c: Self::V) -> [Self::V; 2];
    /// `v` as lane `lane` holds it (`WaveReadLaneAt`); `lane` may differ between lanes and is
    /// always one running this instruction too
    fn read_lane(&mut self, v: Self::V, lane: Self::V) -> Self::V;
    /// `read_lane` of a lane in this lane's 32-lane half (DPP, permlane, swizzle)
    fn read_lane_half(&mut self, v: Self::V, lane: Self::V) -> Self::V;
    /// Whether a whole-wave `ballot` / `read_lane` meets another hardware wave (the split form
    /// of a wave64 program): then it needs every lane of the console wave where it runs.
    fn whole_needs_exchange(&self) -> bool {
        false
    }
    /// Whether this IR can lower whole-wave branches (`ballot` across the full console wave,
    /// including a split wave64 whose partner half is present or spin-synced).
    fn can_wave_branch(&self) -> bool {
        !self.whole_needs_exchange()
    }
    /// compute, at the start: the lanes outside the dispatch's thread limits leave next (`last`:
    /// each axis's last thread that runs; `groups`: the console's group, unfolded, of a group of
    /// `threads`), every lane still here. A hardware wave that meets another one counting its
    /// lanes (the split form) learns how many of the other one's stay.
    fn before_lanes_leave(&mut self, threads: [u32; 3], groups: [Self::V; 3], last: [Self::V; 3]) {
        let _ = (threads, groups, last);
    }
    /// the number of bits set in `v` (`countbits`)
    fn count_bits(&mut self, v: Self::V) -> Self::V;
    /// `d` lowered with another lowering's instruction semantics (#1426's `Lw::inst_guarded`):
    /// `inputs` are the registers it reads, `guard` (i1) decides this lane's register writes and
    /// memory effects, and the values of `outputs` after it come back in order. Err when there
    /// is no such lowering or it refuses `d`.
    fn foreign(
        &mut self,
        _d: &Decoded,
        _guard: Self::V,
        _mask: Option<(Self::V, Self::V)>,
        _inputs: &[(Var, Self::V)],
        _outputs: &[Var],
    ) -> R<Vec<Self::V>> {
        Err("no foreign lowering".into())
    }
    fn io_load(&mut self, dword: Self::V) -> Self::V;
    fn res_store(&mut self, dword: Self::V, value: Self::V);
    /// the dword of the flat memory (`mem`, u2) at a byte address (a multiple of 4); out of
    /// range reads 0 and writes nothing, as D3D12 raw buffers do
    fn mem_load(&mut self, addr: Self::V) -> Self::V;
    fn mem_store(&mut self, addr: Self::V, value: Self::V);
    /// the 4 GiB memory windows the program addresses: with more than one, `mem_load` /
    /// `mem_store` (window 0 only) are not used, and memory instructions go to `foreign`
    fn mem_windows(&self) -> u32 {
        1
    }
    fn br(&mut self, target: usize);
    fn br_if(&mut self, c: Self::V, then: usize, otherwise: usize);
    fn ret(&mut self);
    /// VS / PS: the stage's start (in the DXIL adapter #1426's `setup_vertex` / `setup_pixel`),
    /// with `vregs` the VGPRs the program names. None: this IR has no graphics entry, and the
    /// program is refused.
    fn graphics_start(&mut self, vregs: &[u16]) -> Option<GraphicsStart<Self::V>> {
        let _ = vregs;
        None
    }
    /// … and its end (`finish_gfx`: the outputs, the PS discard), where every lane is back
    fn graphics_end(&mut self) {}
}

/// What a VS / PS starts with (`Ir::graphics_start`).
pub struct GraphicsStart<V> {
    /// the registers the stage sets beyond the user SGPRs from `io`: (SGPR, value), (VGPR,
    /// value); a VGPR it does not set starts as 0
    pub sgprs: Vec<(u8, V)>,
    pub vgprs: Vec<(u16, V)>,
    /// the lane's bit of the launch EXEC: false in a PS's helper lanes, which run the program too
    pub exec: V,
}

const EXEC: u8 = 126;
const VCC: u8 = 106;

/// The program's stage: where its registers come from and go.
#[derive(Clone, Copy)]
pub enum Stage<'a> {
    /// `runner`'s ABI: the whole register file from `io`, back to `res`
    Kernel,
    /// a compute program: user SGPRs from `io`, then the group ids and TG_SIZE it enables,
    /// thread ids in v0–v2; it ends without storing registers
    Compute(&'a super::CsInterface),
    /// a vertex / pixel shader: user SGPRs from `io`, the rest from `Ir::graphics_start`; it ends
    /// in `Ir::graphics_end`
    Vertex,
    Pixel,
}

struct Lower<'a, I: Ir> {
    ir: I,
    ssa: Ssa<I::V>,
    sum: &'a Summary,
    guarded: HashSet<u64>,
    wave_branches: bool,
    /// Whether SCC is live after instruction `i` (used to skip dead whole-wave SCC ballots).
    scc_live_after: Vec<bool>,
    cur_inst: usize,
    wave64: bool,
    /// the markers: a number where a mask was written, a bit where a number was
    num_marker: I::V,
    bit_marker: I::V,
    /// values read as numbers / as mask bits, checked once every phi is complete
    num_uses: Vec<I::V>,
    bit_uses: Vec<I::V>,
    lane: Option<I::V>,
    /// per IR block: not every lane that reached one of the program's lane branches gets here
    /// before they meet again (a loop that lanes leave one by one, an arm some lanes skip)
    partial: Vec<bool>,
    track_frexp_denorm: bool,
    /// stale-value ownership for blocks split by a coalesced run: backbone blocks of console
    /// block b (`blk(b)` and its continuations) share `blk(b)` for both defs and uses, while a
    /// run's inner block keeps its own `def_owner` (any def there is partial to outside reads)
    /// and `blk(b)` as its `use_owner` (reads of earlier defs in the same console block stay valid)
    def_owner: Vec<usize>,
    use_owner: Vec<usize>,
    /// inside a coalesced guarded run's own block: only lanes with EXEC set enter, so writes
    /// need no per-instruction guard
    unguarded: bool,
    /// the IR block each mask bit was written in, and the mask bits read (block, value)
    def_block: std::collections::HashMap<I::V, usize>,
    lane_uses: Vec<(usize, I::V)>,
    /// a DPP instruction's first source, read from its source lane, and its write enable
    dpp_src: Option<I::V>,
    dpp_en: Option<I::V>,
    /// survey mode (`survey_compute`): every refusal is noted here and the lowering goes on
    noted: Option<Vec<String>>,
    /// a VS / PS (`lower_graphics`): `s_wqm` only of the launch EXEC (its quads' helper lanes)
    graphics: bool,
    /// `UCL_COHERENT_IMAGES=1`/`all`/`sync` on a non-graphics cross-workgroup synchronizing shader:
    /// `S_WAITCNT_VSCNT null, 0` must bridge to `Lw::inst_guarded` (`barrier(UAV_FENCE_GLOBAL)`)
    /// instead of being swallowed as a no-op
    coherent_vscnt_sync: bool,
}

impl<'a, I: Ir> Lower<'a, I> {
    fn lane(&mut self) -> I::V {
        *self.lane.get_or_insert_with(|| self.ir.lane())
    }

    fn read(&mut self, b: usize, var: Var) -> I::V {
        self.ssa.read(&mut self.ir, b, var)
    }

    /// Native wave32 compute keeps every launched lane together for SALU.
    /// Its physical SGPR word is available on either side of a vector guard.
    fn scalar_words(&self) -> bool {
        self.wave_branches && !self.wave64
    }

    fn read_num(&mut self, b: usize, r: u8) -> R<I::V> {
        let v = self.read(b, Var::S(r));
        if self.ssa.resolve_value(v) == self.num_marker {
            return Err(format!("s{r}: a mask read as a number"));
        }
        self.num_uses.push(v);
        self.lane_uses.push((b, v));
        Ok(v)
    }

    /// The lane's bit of the mask in s<r> (wave64: the pair from s<r>).
    fn read_bit(&mut self, b: usize, r: u8) -> R<I::V> {
        let m = self.read(b, Var::M(r));
        if self.ssa.resolve_value(m) != self.bit_marker {
            self.bit_uses.push(m);
            if r != EXEC {
                self.lane_uses.push((b, m));
            }
            return Ok(m);
        }
        // only numbers written: the lane's bit of them
        let lane = self.lane();
        let word = if self.wave64 {
            let (lo, hi) = (self.read_num(b, r)?, self.read_num(b, r + 1)?);
            let c32 = self.ir.int(32);
            let upper = self.ir.icmp(Cmp::Uge, lane, c32);
            self.ir.select(upper, hi, lo)
        } else {
            self.read_num(b, r)?
        };
        let c31 = self.ir.int(31);
        let sh = self.ir.bin(Bin::And, lane, c31);
        let shifted = self.ir.bin(Bin::LShr, word, sh);
        let one = self.ir.int(1);
        let bit = self.ir.bin(Bin::And, shifted, one);
        let zero = self.ir.int(0);
        Ok(self.ir.icmp(Cmp::Ne, bit, zero))
    }

    /// SCC, written and read like an SGPR number: a lane that skipped the block writing it
    /// keeps its own older value (`stale`).
    /// `v` as written in block b: in a block some lanes skip, a value made elsewhere (an older
    /// mask copied, a shared constant) gets a copy of its own, so `stale` sees the write here.
    fn own(&mut self, b: usize, v: I::V, bit: bool) -> I::V {
        let v = match self.def_block.get(&v) {
            Some(&d) if d != b && self.partial[b] => {
                let z = if bit { self.ir.boolean(false) } else { self.ir.int(0) };
                self.ir.bin(Bin::Or, v, z)
            }
            _ => v,
        };
        self.def_block.entry(v).or_insert(b);
        v
    }

    fn write_scc(&mut self, b: usize, v: I::V) {
        let v = self.own(b, v, true);
        self.ssa.write(b, Var::Scc, v);
    }

    fn read_scc(&mut self, b: usize) -> I::V {
        let v = self.read(b, Var::Scc);
        self.lane_uses.push((b, v));
        v
    }

    fn write_num(&mut self, b: usize, r: u8, v: I::V) {
        let v = self.own(b, v, false);
        self.ssa.write(b, Var::S(r), v);
        if self.scalar_words() {
            let lane = self.lane();
            let shifted = self.ir.bin(Bin::LShr, v, lane);
            let one = self.ir.int(1);
            let bit = self.ir.bin(Bin::And, shifted, one);
            let zero = self.ir.int(0);
            let bit = self.ir.icmp(Cmp::Ne, bit, zero);
            self.ssa.write(b, Var::M(r), bit);
        } else {
            self.ssa.write(b, Var::M(r), self.bit_marker);
        }
        if self.wave64 && r > 0 {
            // a mask in the pair from s<r - 1> is no longer that mask
            self.ssa.write(b, Var::M(r - 1), self.bit_marker);
        }
    }

    fn write_bit(&mut self, b: usize, r: u8, bit: I::V) {
        let bit = if r != EXEC { self.own(b, bit, true) } else { bit };
        self.ssa.write(b, Var::M(r), bit);
        let word = if self.scalar_words() && !self.partial[b] {
            // A mask-producing VALU runs on the uniform backbone. Ballot at
            // its definition, before a later EXEC guard can separate lanes.
            self.ir.ballot(bit)[0]
        } else {
            self.num_marker
        };
        self.ssa.write(b, Var::S(r), word);
        if self.wave64 {
            self.ssa.write(b, Var::S(r + 1), self.num_marker);
            self.ssa.write(b, Var::M(r + 1), self.bit_marker);
            if r > 0 {
                self.ssa.write(b, Var::M(r - 1), self.bit_marker);
            }
        }
    }

    /// Whether the operand requires the lane-bit representation to read it.
    fn holds_mask(&mut self, b: usize, r: u8) -> bool {
        if self.scalar_words() { return false; }
        let m = self.read(b, Var::M(r));
        self.ssa.resolve_value(m) != self.bit_marker
    }

    /// A scalar or vector source operand as a number.
    fn src(&mut self, b: usize, d: &Decoded, code: u64) -> R<I::V> {
        if let (233 | 234 | 250, Some(v)) = (code, self.dpp_src) {
            return Ok(v);
        }
        Ok(match code {
            0..=105 | 106 | 107 | 124 | 126 | 127 => self.read_num(b, code as u8)?,
            125 => self.ir.int(0),
            128..=192 => self.ir.int((code - 128) as u32),
            193..=208 => self.ir.int((-((code - 192) as i32)) as u32),
            240..=247 => self.ir.int([0.5f32, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0][(code - 240) as usize].to_bits()),
            248 => self.ir.int(0x3E22_F983),
            253 => {
                let s = self.read_scc(b);
                self.ir.zext(s)
            }
            255 => self.ir.int(d.literal.ok_or("missing literal")?),
            256..=511 => self.read(b, Var::V((code - 256) as u16)),
            _ => return Err(format!("source code {code}")),
        })
    }

    /// A scalar source operand as a mask's lane bit: a register, NULL, inline integer, or literal.
    fn src_bit(&mut self, b: usize, d: &Decoded, code: u64) -> R<I::V> {
        let bit_of_const = |this: &mut Self, lo: u32, hi_all_ones: bool| {
            let lane = this.lane();
            let c31 = this.ir.int(31);
            let sh = this.ir.bin(Bin::And, lane, c31);
            let clo = this.ir.int(lo);
            let shifted = this.ir.bin(Bin::LShr, clo, sh);
            let one = this.ir.int(1);
            let masked = this.ir.bin(Bin::And, shifted, one);
            let z = this.ir.int(0);
            let lo_bit = this.ir.icmp(Cmp::Ne, masked, z);
            if this.wave64 {
                let c32 = this.ir.int(32);
                let upper = this.ir.icmp(Cmp::Uge, lane, c32);
                let hi_bit = this.ir.boolean(hi_all_ones);
                this.ir.select(upper, hi_bit, lo_bit)
            } else {
                lo_bit
            }
        };
        match code {
            0..=105 | 106 | 107 | 126 | 127 => self.read_bit(b, code as u8),
            125 | 128 => Ok(self.ir.boolean(false)),
            193 => Ok(self.ir.boolean(true)),
            129..=192 => Ok(bit_of_const(self, (code - 128) as u32, false)),
            194..=208 => Ok(bit_of_const(self, (-((code - 192) as i32)) as u32, true)),
            255 => Ok(bit_of_const(self, d.literal.ok_or("missing literal")?, false)),
            _ => Err(format!("mask source code {code}")),
        }
    }

    /// A 64-bit scalar source: a register pair or a constant.
    fn src64(&mut self, b: usize, d: &Decoded, code: u64) -> R<(I::V, I::V)> {
        Ok(match code {
            0..=105 | 106 | 126 => (self.read_num(b, code as u8)?, self.read_num(b, code as u8 + 1)?),
            125 => (self.ir.int(0), self.ir.int(0)),
            128..=192 => (self.ir.int((code - 128) as u32), self.ir.int(0)),
            193..=208 => (self.ir.int((-((code - 192) as i32)) as u32), self.ir.int(u32::MAX)),
            255 => (self.ir.int(d.literal.ok_or("missing literal")?), self.ir.int(0)),
            _ => return Err(format!("64-bit source code {code}")),
        })
    }

    fn write_v(&mut self, b: usize, d: &Decoded, r: u16, v: I::V) -> R<()> {
        let v = match self.dpp_en.take() {
            Some(en) => {
                let old = self.read(b, Var::V(r));
                self.ir.select(en, v, old)
            }
            None => v,
        };
        let v = if !self.unguarded && self.guarded.contains(&d.pc) {
            let old = self.read(b, Var::V(r));
            let e = self.read_bit(b, EXEC)?;
            self.ir.select(e, v, old)
        } else {
            v
        };
        self.ssa.write(b, Var::V(r), v);
        Ok(())
    }

    fn not(&mut self, a: I::V) -> I::V {
        let t = self.ir.boolean(true);
        self.ir.bin(Bin::Xor, a, t)
    }

    /// Bitwise SALU on physical words or individual predicate bits.
    fn mask_logic(&mut self, op: &str, mut a: I::V, mut b: I::V) -> R<I::V> {
        let all = if self.scalar_words() { self.ir.int(u32::MAX) } else { self.ir.boolean(true) };
        if matches!(op, "ANDN1" | "ORN1") { a = self.ir.bin(Bin::Xor, a, all); }
        if matches!(op, "ANDN2" | "ORN2") { b = self.ir.bin(Bin::Xor, b, all); }
        let kind = match op {
            "AND" | "ANDN1" | "ANDN2" | "NAND" => Bin::And,
            "OR" | "ORN1" | "ORN2" | "NOR" => Bin::Or,
            "XOR" | "XNOR" => Bin::Xor,
            _ => return Err(format!("mask op {op}")),
        };
        let v = self.ir.bin(kind, a, b);
        Ok(if matches!(op, "NAND" | "NOR" | "XNOR") { self.ir.bin(Bin::Xor, v, all) } else { v })
    }

    /// A mask-producing scalar operation sets SCC from its full result. In the native
    /// wave CFG every lane reaches scalar instructions, including lanes outside EXEC.
    fn mask_nonzero(&mut self, bit: I::V) -> I::V {
        if !self.wave_branches {
            return bit;
        }
        let [lo, hi] = self.ir.ballot(bit);
        let word = if self.wave64 { self.ir.bin(Bin::Or, lo, hi) } else { lo };
        let zero = self.ir.int(0);
        self.ir.icmp(Cmp::Ne, word, zero)
    }

    /// Whole-wave `mask_nonzero` for an SCC write: skips the ballot (and any split-wave64
    /// exchange barrier) when no subsequent instruction reads SCC before it is overwritten.
    pub(super) fn mask_nonzero_scc(&mut self, bit: I::V) -> I::V {
        if self.wave_branches && !self.scc_live_after[self.cur_inst] {
            return self.ir.boolean(false);
        }
        self.mask_nonzero(bit)
    }
}

mod analysis;
use analysis::*;

mod bridge;

mod driver;
pub use driver::{lower_compute, lower_graphics, lower_kernel, survey_compute};

mod mem;
mod salu;
mod valu;
mod wave;

#[cfg(test)]
pub(crate) mod tests;

//! Lane masks and cross-lane values.
//!
//! Every lane mask (EXEC, VCC, compare results, carries) is a wave-uniform
//! value built with `WaveActiveBallot`; a lane tests its own bit
//! ([`Lw::lanebit`], cached per block). In the split form (a wave64 console
//! program on a GPU with 32-lane waves only, `docs/wave64-on-wave32.md`) the
//! two hardware halves of a console wave exchange one word each: ballot words
//! and `v_readlane` values. Those of a compute or mesh group meet through
//! bounded groupshared counters (`Partner::Spin`), however many console waves
//! it has; only the ES phase of a geometry pass (direct only with
//! `UCL_SAFE_BARRIER=0`) and the tests' kernel form meet at a group barrier.
//! Lane reads the ISA keeps inside a 32-lane half (DPP, `ds_swizzle`,
//! permlane) need no exchange.

pub(super) mod execz_middle;

use super::cfg::{Cfg, Term};
use super::lower::{Lw, Partner, VAR_BAR_ALIVE, VAR_XLW};
use super::module::{BinOp, Pred, RmwOp, Value};
use super::ops::barrier;
use super::pure_lane::{
    block_succs, compute_can_reach_exit, compute_postdominators, field, inst_sgpr_scc_rw,
    is_coherent_mem, is_valu_mask_producer, reach_stopping_at, scc_reads_writes, valu_mask_dst,
};
use crate::gpu::rdna2::{self, Decoded};
use crate::gpu::recomp::CsInterface;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// D3D12 `cs_6_6` thread-group shared memory limit in 32-bit dwords (32 KiB).
const TGSM_DWORDS: u32 = 8192;

/// Capacity check for `Partner::Present` exchange storage against the 32 KiB (`8192` dwords)
/// D3D12 TGSM budget.
///
/// Returns:
/// - `Ok(true)`: double-buffered (`4 * xslot * waves` dwords, 1 `GROUP_SYNC` per exchange) is
///   proven to fit alongside guest LDS and all non-`xs` TGSM overhead (`xw`, `safe_bar`,
///   `dm_loop_any`) without clamping any guest LDS dword (`lds_top >= guest_dwords - 1`).
/// - `Ok(false)`: single-buffered (`2 * xslot * waves` dwords, 2 `GROUP_SYNC`s per exchange)
///   is selected — either because `stage == Stage::Mesh` (`DirectMesh` keeps its 28 KiB budget
///   formula in `lower_direct_mesh::split_and_barrier_tgsm_bytes`), because `lds == true` with
///   unknown/zero `guest_lds_bytes` (conservative fallback so an unknown-size LDS shader never
///   loses guest LDS headroom), or because `4 * xslot * waves` would clamp guest LDS while
///   `2 * xslot * waves` fits cleanly.
/// - `Err(...)`: neither double-buffered nor single-buffered scratch fits within 32 KiB alongside
///   guest LDS and overhead (fail closed — never silently clamp/alias guest LDS).
pub(super) fn plan_present_double_buf(
    stage: super::container::Stage,
    lds: bool,
    xslot: u32,
    waves: u32,
    safe_bar: bool,
    needs_dm_loop_any: bool,
    guest_lds_bytes: Option<u32>,
) -> Result<bool, String> {
    let limit = TGSM_DWORDS as u64;
    let bar_words = if safe_bar { 2u64 } else { 0u64 };
    let dm_words = if needs_dm_loop_any { 2u64 } else { 0u64 };
    let overhead = 1u64 + bar_words + dm_words; // 1 for xw + optional safe_bar + optional dm_loop_any
    let xw_base = (xslot.max(1) as u64).checked_mul(waves as u64);
    let double_slots = xw_base.and_then(|v| v.checked_mul(4));
    let single_slots = xw_base.and_then(|v| v.checked_mul(2));

    let fits = |guest_dwords: u64, slots: Option<u64>| -> bool {
        slots
            .and_then(|s| s.checked_add(overhead))
            .and_then(|t| t.checked_add(guest_dwords))
            .is_some_and(|total| total <= limit)
    };

    // DirectMesh (`Stage::Mesh`) keeps single-buffered `2 * xslot * waves` to match
    // `lower_direct_mesh::split_and_barrier_tgsm_bytes`'s 28 KiB TGSM eligibility budget.
    if stage == super::container::Stage::Mesh {
        if fits(0, single_slots) {
            return Ok(false);
        }
        return Err(format!(
            "split wave64 Partner::Present TGSM overflow on DirectMesh (xslot={xslot}, waves={waves})"
        ));
    }

    if !lds {
        // No `ucl_lds` allocated (guest LDS = 0 dwords).
        if fits(0, double_slots) {
            return Ok(true);
        }
        if fits(0, single_slots) {
            return Ok(false);
        }
        return Err(format!(
            "split wave64 Partner::Present TGSM overflow without LDS (xslot={xslot}, waves={waves}, overhead={overhead} dwords > {TGSM_DWORDS})"
        ));
    }

    // `lds == true`: `ucl_lds[8192]` holds guest LDS `[0..=lds_top]` below scratch + overhead.
    match guest_lds_bytes.filter(|&b| b > 0) {
        Some(bytes) => {
            let guest_dwords = bytes.div_ceil(4) as u64;
            if fits(guest_dwords, double_slots) {
                Ok(true)
            } else if fits(guest_dwords, single_slots) {
                Ok(false)
            } else {
                let single_need = single_slots
                    .and_then(|s| s.checked_add(overhead))
                    .unwrap_or(u64::MAX);
                Err(format!(
                    "split wave64 Partner::Present TGSM overflow: guest LDS ({bytes} B = {guest_dwords} dwords) + single-buffered scratch ({single_need} dwords, xslot={xslot}, waves={waves}) exceeds {TGSM_DWORDS} dwords (32 KiB)"
                ))
            }
        }
        None => {
            // Unknown (or 0-declared) guest LDS size while shader accesses LDS via `DS_*`:
            // stay conservatively single-buffered (`2 * xslot * waves`) so guest LDS headroom is
            // never reduced vs pre-double-buffering, and require at least 1 guest LDS dword
            // (`single_slots + overhead < 8192`).
            if fits(1, single_slots) {
                Ok(false)
            } else {
                Err(format!(
                    "split wave64 Partner::Present TGSM overflow with unknown guest LDS size (xslot={xslot}, waves={waves}, overhead={overhead} dwords >= {TGSM_DWORDS})"
                ))
            }
        }
    }
}

/// Pure helper implementing the pixel-shader empty-quad block fallback rule:
/// given `own_lane`, `target_lane` (whose quad is empty), and the target 32-lane word's
/// `live_word`, returns the first live lane in the partner's aligned power-of-two block
/// (or `None` when the entire block is empty, meaning the reader keeps its own value `v`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn ps_rla_block_fallback_lane(own_lane: u32, target_lane: u32, live_word: u32) -> Option<u32> {
    let d = (target_lane ^ own_lane) & !3;
    if d == 0 {
        return None;
    }
    let fbh = 31 - d.leading_zeros();
    let s = 1u32 << fbh;
    let base = target_lane & !(s - 1);
    let block_mask = if s >= 32 {
        u32::MAX
    } else {
        ((1u32 << (s & 31)) - 1) << (base & 31)
    };
    let m = live_word & block_mask;
    (m != 0).then(|| m.trailing_zeros())
}

/// Pure helper implementing the pixel-shader uniform absent-lane fallback rule:
/// returns the last live lane strictly below `target_lane` in `(lo, hi)`, or the first live
/// lane in `(lo, hi)` if no live lane is below `target_lane`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn ps_rla_uniform_fallback_lane(target_lane: u32, lo: u32, hi: u32) -> u32 {
    let l31 = target_lane & 31;
    let in_hi = target_lane >= 32;
    let sub_mask = (1u32 << l31) - 1;
    let lo_below = lo & if in_hi { u32::MAX } else { sub_mask };
    let hi_below = hi & if in_hi { sub_mask } else { 0 };
    if hi_below != 0 {
        32 + (31 - hi_below.leading_zeros())
    } else if lo_below != 0 {
        31 - lo_below.leading_zeros()
    } else if lo != 0 {
        lo.trailing_zeros()
    } else {
        32 + hi.trailing_zeros()
    }
}

impl Lw {
    /// Groupshared storage, created in the entry block before anything else:
    /// the program's LDS (`lds_words` > 0), multi-wave safe-barrier counters
    /// (`safe_bar`, 2 words), and, in the split form, the halves' exchange
    /// words — in the top of the LDS block when there is one (D3D12 allows
    /// 32 KB, the whole LDS), as the HLSL kernel lays it out.
    pub fn setup_storage(&mut self, lds: bool, slot: u32, safe_bar: bool) {
        if let Err(e) = self.setup_storage_with_dm_loop(lds, slot, safe_bar, false, None) {
            self.exchange_error = Some(e);
        }
    }

    /// Like [`Lw::setup_storage`], also provisioning the 2-word double-buffered lockstep flag for
    /// divergent `SyncLoop`s inside `ucl_lds[8192]` when `lds == true` (staying within the 32 KiB
    /// `cs_6_6` TGSM cap) or as a dedicated `ucl_dm_loop_any[2]` groupshared array when `!lds`.
    ///
    /// Decides `self.present_double_buf` against the proven 32 KiB (`8192` dwords) TGSM budget
    /// after final `partner`, `xslot`, `waves`, `safe_bar`, `needs_dm_loop_any`, and
    /// `guest_lds_bytes` are known, falling back to single-buffered 2-sync when `4 * xslot * waves`
    /// would clamp guest LDS and failing closed (`Err`) when even `2 * xslot * waves` cannot fit.
    pub(super) fn setup_storage_with_dm_loop(
        &mut self,
        lds: bool,
        slot: u32,
        safe_bar: bool,
        needs_dm_loop_any: bool,
        guest_lds_bytes: Option<u32>,
    ) -> Result<Option<(super::ops::GroupShared, u32)>, String> {
        let i32 = self.s.m.i32();
        self.xslot = slot.max(1);
        self.present_double_buf = if self.split && !self.pure_lane_split && self.partner == Partner::Present {
            plan_present_double_buf(
                self.s.stage,
                lds,
                self.xslot,
                self.waves,
                safe_bar,
                needs_dm_loop_any,
                guest_lds_bytes,
            )?
        } else {
            false
        };
        if lds {
            let g = self.s.groupshared("ucl_lds", i32, TGSM_DWORDS as u64);
            self.lds = Some(g);
            if safe_bar {
                // Words 8189 = UCL_BAR_ALIVE (zero-init / per-group timeout diag counter),
                // 8190 = UCL_BAR_STATE (packed `(gen<<16)|(alive<<8)|arrived`, 8191 = UCL_XW / UCL_WT),
                // matching `recomp::emit::PRELUDE_SAFE_BARRIER`.
                self.safe_bar = Some((g, 8189));
            }
            let bar_words = if safe_bar { 2 } else { 0 };
            let dm_words = if needs_dm_loop_any { 2 } else { 0 };
            let dm_loop_any = needs_dm_loop_any.then(|| (g, 8191 - bar_words - 2));
            if self.split {
                // HLSL: exchange base = 8192 - slots - counters - 1 (- 2 if safe_bar) (- 2 if dm_loop_any)
                // (`Partner::Spin`: 4 * slot per console wave + 2 counters each; `Partner::Present`:
                // double-buffered 4 * slot per console wave with zero counters for 1 `GROUP_SYNC` per
                // exchange when `self.present_double_buf` fits within 32 KiB without clamping guest
                // LDS, or single-buffered 2 * slot with 2 `GROUP_SYNC`s otherwise).
                if self.partner == Partner::Present {
                    let mult = if self.present_double_buf { 4 } else { 2 };
                    let slots = mult * self.xslot * self.waves;
                    let base = TGSM_DWORDS - slots - 1 - bar_words - dm_words;
                    self.lds_top = base - 1;
                    self.xs = Some((g, base));
                    self.xw = Some((g, 8191));
                } else {
                    let slots = 4 * self.xslot * self.waves;
                    let base = TGSM_DWORDS - slots - 2 * self.waves - 1 - bar_words - dm_words;
                    self.lds_top = base - 1;
                    self.xs = Some((g, base));
                    self.xc = Some((g, base + slots));
                    self.xw = Some((g, 8191));
                }
            } else {
                self.lds_top = if needs_dm_loop_any {
                    8188 - bar_words
                } else if safe_bar {
                    8188
                } else {
                    8191
                };
            }
            Ok(dm_loop_any)
        } else {
            if self.split && !self.pure_lane_split {
                let w = self.s.groupshared("ucl_xw", i32, 1);
                self.xw = Some((w, 0));
                if self.partner == Partner::Spin {
                    let x = self.s.groupshared("ucl_xs", i32, (4 * self.xslot * self.waves) as u64);
                    self.xs = Some((x, 0));
                    let c = self.s.groupshared("ucl_xc", i32, 2 * self.waves as u64);
                    self.xc = Some((c, 0));
                }
            }
            if safe_bar {
                let b = self.s.groupshared("ucl_bar", i32, 2);
                self.safe_bar = Some((b, 0));
            }
            Ok(needs_dm_loop_any.then(|| (self.s.groupshared("ucl_dm_loop_any", i32, 2), 0)))
        }
    }

    /// Pre-gate for `UCL_X64_COMPUTE_LINEARIZE=1` (`Partner::Present` with divergent
    /// `SyncLoop` requiring 8 bytes for `ucl_dm_loop_any[2]`): returns `true` iff
    /// `Partner::Present` storage + `dm_loop_any` (`2` dwords) fits within the 32 KiB
    /// (`8192` dwords) D3D12 `cs_6_6` TGSM ceiling alongside guest LDS without clamping
    /// any guest LDS dword.
    pub fn can_fit_dm_loop_any(
        &self,
        lds: bool,
        slot: u32,
        guest_lds_bytes: Option<u32>,
    ) -> bool {
        if !self.split || self.pure_lane_split {
            if !lds {
                return true;
            }
            return match guest_lds_bytes.filter(|&b| b > 0) {
                Some(bytes) => (bytes.div_ceil(4) as u64) <= (TGSM_DWORDS as u64 - 3),
                None => true,
            };
        }
        plan_present_double_buf(
            self.s.stage,
            lds,
            slot.max(1),
            self.waves,
            false,
            true,
            guest_lds_bytes,
        )
        .is_ok()
    }

    /// Lane setup at the start of the entry block (after [`Lw::setup_storage`]).
    pub fn setup_lanes(&mut self) {
        let lane = if self.split {
            // each hardware wave takes the next 32 console lanes as it arrives (the PC need
            // not form waves from consecutive thread indices): a groupshared counter
            let (xw, at) = self.xw.expect("split storage");
            let z = self.c(0);
            let ai = self.c(at);
            let p = self.s.gs_ptr(xw, ai);
            self.s.m.store(p, z, 4);
            self.s.barrier(barrier::GROUP_SYNC);
            let first = self.s.wave_is_first_lane();
            let k = self.selc(first, 32, z);
            let got = self.s.m.atomic_rmw(RmwOp::Add, p, k);
            let base = self.s.wave_read_lane_first(got);
            let hw = self.s.wave_lane_index();
            self.add(base, hw)
        } else if self.wave64 {
            self.s.flattened_thread_id_in_group()
        } else {
            self.s.wave_lane_index()
        };
        self.lane = lane;
        self.lane31 = self.andc(lane, 31);
        self.upper = self.cmpc(Pred::UGe, lane, 32);
        self.half = self.lshrc(lane, 5);
    }

    /// Compute-mode lane setup (the HLSL compute entry's): the console thread index in the
    /// group (`gi` as the program sees it) and the thread id components; also sets the
    /// console lane. Split wave64: hardware waves take the next 32 console threads as they
    /// arrive (`ucl_x_thread`); 2-D / 3-D groups in native waves: the next `lanes` threads
    /// of full waves (`UCL_WT`).
    pub fn setup_lanes_compute(&mut self, threads: [u32; 3], lds_top_word: bool) -> (Value, [Value; 3]) {
        if self.pure_lane_split {
            let tid = self.s.flattened_thread_id_in_group();
            // Console lane `0..63` for `ADD_TID` addressing (`MUBUF`/`MTBUF` `ADD_TID_ENABLE`,
            // `global_*_addtid`), while `lane31 = wave_lane_index()` indexes wave32 mask bits.
            self.lane = self.andc(tid, 63);
            self.lane31 = self.s.wave_lane_index();
            self.upper = self.b(false);
            self.half = self.c(0);
            let gtid = [
                self.s.thread_id_in_group(0),
                self.s.thread_id_in_group(1),
                self.s.thread_id_in_group(2),
            ];
            return (tid, gtid);
        }
        let [x, y, z] = threads;
        let total = x * y * z;
        let lanes: u32 = if self.wave64 { 64 } else { 32 };
        let zero = self.c(0);
        let tid = if self.split {
            let (xw, at) = self.xw.expect("split storage");
            let ai = self.c(at);
            let p = self.s.gs_ptr(xw, ai);
            self.s.m.store(p, zero, 4);
            if let Some((xc, cb)) = self.xc {
                // the arrival counters start at 0 (`if (gi < 2 * waves) UCL_XC(gi) = 0`)
                let gi = self.s.flattened_thread_id_in_group();
                let last = self.c(2 * self.waves - 1);
                let i = self.umin(gi, last);
                let i = self.addc(i, cb);
                let q = self.s.gs_ptr(xc, i);
                self.s.m.store(q, zero, 4);
            }
            self.s.barrier(barrier::GROUP_SYNC);
            let t = self.s.m.i1c(true);
            let n = self.s.wave_all_bit_count(t);
            let full = self.cmpc(Pred::Eq, n, 32);
            let first = self.s.wave_is_first_lane();
            let take = self.land(first, full);
            let k = self.selc(take, 32, zero);
            let got = self.s.m.atomic_rmw(RmwOp::Add, p, k);
            let dflt = self.c(total & !31);
            let base = self.sel(take, got, dflt);
            let base = self.s.wave_read_lane_first(base);
            let t = self.s.m.i1c(true);
            let rank = self.s.wave_prefix_bit_count(t);
            self.add(base, rank)
        } else if y * z > 1 && total <= lanes {
            // Single native hardware wave: `base` is identically 0, so `WaveGetLaneIndex()`
            // maps 1:1 to flat thread index `0..total-1` with zero `ucl_wt` TGSM, atomics,
            // or `GROUP_SYNC` barriers while `gtid` is decoded from `tid` so `v0..v2` and
            // lane operations (`v_readlane`/DPP/ballot) agree 100%.
            self.s.wave_lane_index()
        } else if y * z > 1 {
            let i32 = self.s.m.i32();
            let (g, at) = match (self.lds, lds_top_word) {
                (Some(l), true) => (l, 8191),
                _ => (self.s.groupshared("ucl_wt", i32, 1), 0),
            };
            let ai = self.c(at);
            let p = self.s.gs_ptr(g, ai);
            self.s.m.store(p, zero, 4);
            self.s.barrier(barrier::GROUP_SYNC);
            let hw = self.s.wave_lane_index();
            let t = self.s.m.i1c(true);
            let n = self.s.wave_all_bit_count(t);
            let full = self.cmpc(Pred::Eq, n, lanes);
            let first = self.s.wave_is_first_lane();
            let take = self.land(first, full);
            let k = self.selc(take, lanes, zero);
            let got = self.s.m.atomic_rmw(RmwOp::Add, p, k);
            let dflt = self.c(total & !(lanes - 1));
            let base = self.sel(take, got, dflt);
            let base = self.s.wave_read_lane_first(base);
            let tid = self.add(base, hw);
            self.s.barrier(barrier::GROUP_SYNC);
            tid
        } else {
            self.s.flattened_thread_id_in_group()
        };
        if self.split {
            self.cw = self.lshrc(tid, 6);
            // lanes of the partner half: threads > ((tid & ~31) ^ 32) ? min(32, threads - ..) : 0
            let other = self.andc(tid, !31);
            let k32 = self.c(32);
            let other = self.xor(other, k32);
            let t = self.c(total);
            let has = self.cmp(Pred::UGt, t, other);
            let left = self.sub(t, other);
            let n = self.umin(left, k32);
            let z = self.c(0);
            self.xn = self.sel(has, n, z);
        }
        let lane = if self.split {
            self.andc(tid, 63)
        } else {
            self.s.wave_lane_index()
        };
        self.lane = lane;
        self.lane31 = self.andc(lane, 31);
        self.upper = self.cmpc(Pred::UGe, lane, 32);
        self.half = self.lshrc(lane, 5);
        let gtid = if self.split || y * z > 1 {
            let kx = self.c(x);
            let kxy = self.c(x * y);
            let ky = self.c(y);
            let gx = self.bin(BinOp::URem, tid, kx);
            let q = self.bin(BinOp::UDiv, tid, kx);
            let gy = self.bin(BinOp::URem, q, ky);
            let gz = self.bin(BinOp::UDiv, tid, kxy);
            [gx, gy, gz]
        } else {
            [self.s.thread_id_in_group(0), self.s.thread_id_in_group(1), self.s.thread_id_in_group(2)]
        };
        (tid, gtid)
    }

    /// This lane's bit of the mask (lo, hi), cached per block.
    pub fn lanebit(&mut self, lo: Value, hi: Value) -> Value {
        // the launch EXEC once the lanes outside it have left: set in every lane still here
        if self.live_exec == Some((lo, hi)) {
            return self.b(true);
        }
        if self.wave64 {
            match (self.s.m.const_u64(lo), self.s.m.const_u64(hi)) {
                (Some(0xFFFF_FFFF), Some(0xFFFF_FFFF)) => return self.b(true),
                (Some(0), Some(0)) => return self.b(false),
                _ => {}
            }
        } else {
            match self.s.m.const_u64(lo) {
                Some(0xFFFF_FFFF) => return self.b(true),
                Some(0) => return self.b(false),
                _ => {}
            }
        }
        let key = (self.cur(), lo, hi);
        if let Some(&v) = self.exec_cache.get(&key) {
            return v;
        }
        if let Some(v) = self.own_bit(lo, hi, 4) {
            self.exec_cache.insert(key, v);
            return v;
        }
        let w = if self.wave64 {
            let u = self.upper;
            self.sel(u, hi, lo)
        } else {
            lo
        };
        if let Some(k) = self.s.m.const_u64(w) {
            if k == 0xFFFF_FFFF {
                return self.b(true);
            }
            if k == 0 {
                return self.b(false);
            }
        }
        let l = self.lane31;
        let sh = self.bin(BinOp::LShr, w, l);
        let b = self.andc(sh, 1);
        let v = self.nz(b);
        self.exec_cache.insert(key, v);
        v
    }

    /// Records that this lane's bit of the mask (lo, hi) is the predicate `p` (defined before
    /// the mask): masks made by a ballot of `p`.
    pub(super) fn note_own_bit(&mut self, lo: Value, hi: Value, p: Value) {
        if self.block_guard.is_some() {
            return;
        }
        let hi = if self.wave64 { hi } else { self.c(0) };
        self.own_bits.entry((lo, hi)).or_insert(p);
    }

    /// This lane's bit of (lo, hi) from what made the mask, when that is known without its
    /// word: a ballot ([`Lw::own_bits`]), a constant, or an `and` / `or` / `xor` / `select` of
    /// masks word by word (in wave64 the same in both words) whose bits are all known that way.
    /// A lane's bit of such a mask is the same operation on its bits of the operands.
    pub(super) fn own_bit(&mut self, lo: Value, hi: Value, depth: u32) -> Option<Value> {
        let z = self.c(0);
        let hi = if self.wave64 { hi } else { z };
        if let Some(&v) = self.own_bits.get(&(lo, hi)) {
            return Some(v);
        }
        if self.live_exec == Some((lo, hi)) {
            return Some(self.b(true));
        }
        if let Some(&v) = self.exec_cache.get(&(self.cur(), lo, hi)) {
            return Some(v);
        }
        let (kl, kh) = (self.s.m.const_u64(lo), if self.wave64 { self.s.m.const_u64(hi) } else { None });
        match (kl, kh, self.wave64) {
            (Some(0xFFFF_FFFF), _, false) | (Some(0xFFFF_FFFF), Some(0xFFFF_FFFF), true) => return Some(self.b(true)),
            (Some(0), _, false) | (Some(0), Some(0), true) => return Some(self.b(false)),
            _ => {}
        }
        if depth == 0 {
            return None;
        }
        if let Some((op, a, b)) = self.s.m.bin_of(lo).filter(|e| matches!(e.0, BinOp::And | BinOp::Or | BinOp::Xor)) {
            let (ah, bh) = if self.wave64 {
                match self.s.m.bin_of(hi) {
                    Some((o, ah, bh)) if o == op => (ah, bh),
                    _ => return None,
                }
            } else {
                (z, z)
            };
            let x = self.own_bit(a, ah, depth - 1)?;
            let y = self.own_bit(b, bh, depth - 1)?;
            return Some(self.bin(op, x, y));
        }
        if let Some((c, t, f)) = self.s.m.select_of(lo) {
            let (th, fh) = if self.wave64 {
                match self.s.m.select_of(hi) {
                    Some((c2, th, fh)) if c2 == c => (th, fh),
                    _ => return None,
                }
            } else {
                (z, z)
            };
            let x = self.own_bit(t, th, depth - 1)?;
            let y = self.own_bit(f, fh, depth - 1)?;
            return Some(self.sel(c, x, y));
        }
        None
    }

    /// The bit of lane `l` (uniform or per-lane i32) of the mask (lo, hi).
    pub fn lanebit_at(&mut self, lo: Value, hi: Value, l: Value) -> Value {
        let w = if self.wave64 {
            // (a bit test, not `l >= 32`: see `setup_lanes_gfx`)
            let up = self.andc(l, 32);
            let up = self.nz(up);
            self.sel(up, hi, lo)
        } else {
            lo
        };
        let l31 = self.andc(l, 31);
        let sh = self.bin(BinOp::LShr, w, l31);
        let b = self.andc(sh, 1);
        self.nz(b)
    }

    /// Group barrier for the split form's exchanges.
    fn meet(&mut self) {
        self.s.barrier(barrier::GROUP_SYNC);
        self.lds_met();
    }
}

/// Bit 2 of `VAR_XLW` (disjoint from `LDS_READ=1` / `LDS_WROTE=2`): a global/buffer/image store
/// or atomic still needs a UAV fence (`UCL_X64_GLOBAL_WAITCNT_ORDER=1`).
const GLOBAL_WROTE_BIT: u32 = 4;

/// Bit 31 of `xc[cbase + 2*cw + half]`: partner timed out or counter overflowed (fail-closed).
const SPIN_XC_FAIL: u32 = 0x8000_0000;
/// Bit 30 of `xc[cbase + 2*cw + half]`: partner reached `tail` and exited cleanly.
const SPIN_XC_EXIT: u32 = 0x4000_0000;
/// Upper status bits of `xc` (`FAIL | EXIT`).
const SPIN_XC_FLAGS: u32 = SPIN_XC_FAIL | SPIN_XC_EXIT;
/// Lower 30-bit arrival counter mask (`0x3FFF_FFFF`).
const SPIN_XC_COUNT_MASK: u32 = 0x3FFF_FFFF;
/// Straight-line unrolled LCG backoff steps per outer poll iteration (0 extra basic blocks,
/// 0 PHIs, 0 inner loops/self-loops). 8 steps cuts TGSM atomic polling rate in half vs 4-step
/// straight-line backoff without reintroducing inner self-loops in giant compute shaders.
const POLL_BACKOFF_STEPS: u32 = 8;
/// Calibrated poll budget for `spin_exchange` and `safe_barrier_sync` (`1 << 24` = 16,777,216
/// outer polls × 8 straight-line LCG steps = 134,217,728 LCG steps ≈ ~735 ms on Ampere;
/// safely below the 2 s Windows TDR ceiling while preserving full preemption headroom and
/// keeping zero inner loops/self-loops).
const POLL_TIMEOUT_BUDGET: u32 = 1 << 24;

/// Exact cumulative LCG steps executed across `n = 0..POLL_TIMEOUT_BUDGET` (excluding the
/// ~2^-32 `acc == 0xA5A5_5A5A` anchor increment).
#[cfg(test)]
const fn poll_timeout_total_lcg_steps() -> u64 {
    (POLL_TIMEOUT_BUDGET as u64) * (POLL_BACKOFF_STEPS as u64)
}
/// Packed `UCL_BAR_STATE` (`bar[base + 1]`) bit layout:
/// `gen[31:16] | alive[15:8] | arrived[7:0]`.
/// D3D12 Compute/Mesh workgroups have at most 1024 threads (`<= 32` Wave32 hardware waves,
/// enforced `<= 255` in [`Lw::safe_barrier_init`]), so `alive` and `arrived` fit cleanly in
/// 8 bits (`0..=255`) with a 16-bit wrapping generation.
const BAR_ARR_MASK: u32 = 0x0000_00FF;
const BAR_ALIVE_SHIFT: u32 = 8;
const BAR_ALIVE_MASK: u32 = 0x0000_FF00;
const BAR_GEN_SHIFT: u32 = 16;
const BAR_GEN_MASK: u32 = 0x0000_FFFF;
/// Maximum CAS retries for single-word packed `UCL_BAR_STATE` transitions. With `<= 32` hardware
/// waves in a D3D12 workgroup, every failed CAS strictly requires another wave to make progress,
/// so 256 retries guarantees success on every valid hardware execution. If a timeout CAS still
/// exhausts all 256 retries with `(orig >> 16) == my_gen`, the wave fails closed without
/// mutating `UCL_BAR_STATE` (`ok = 0`, clears `VAR_BAR_ALIVE = 0`, increments timeout diag, and
/// exits via `xdead_target()`) so it never hangs or causes a premature barrier release.
const BAR_CAS_MAX_RETRIES: u32 = 256;

pub(super) fn is_global_store_or_atomic(d: &crate::gpu::rdna2::Decoded) -> bool {
    matches!(
        d.enc.name,
        "ENC_MUBUF" | "ENC_MTBUF" | "ENC_FLAT" | "ENC_FLAT_GLBL" | "ENC_MIMG"
    ) && (d.inst.name.contains("_STORE") || d.inst.name.contains("_ATOMIC_"))
}

fn is_global_load_or_atomic(d: &crate::gpu::rdna2::Decoded) -> bool {
    if d.enc.name == "ENC_SMEM" {
        return d.inst.name.starts_with("S_LOAD_") || d.inst.name.starts_with("S_BUFFER_LOAD_");
    }
    matches!(
        d.enc.name,
        "ENC_MUBUF" | "ENC_MTBUF" | "ENC_FLAT" | "ENC_FLAT_GLBL" | "ENC_MIMG"
    ) && (d.inst.name.contains("_LOAD")
        || d.inst.name.contains("_SAMPLE")
        || d.inst.name.contains("_GATHER")
        || d.inst.name.contains("_ATOMIC_"))
}

pub(crate) fn has_global_store_and_load(insts: &[crate::gpu::rdna2::Decoded]) -> bool {
    insts.iter().any(is_global_store_or_atomic) && insts.iter().any(is_global_load_or_atomic)
}

/// True when `d` is a zero-count global/vector memory wait (`s_waitcnt vmcnt(0)`,
/// `s_waitcnt_vmcnt 0`, or `s_waitcnt_vscnt 0`) that orders prior global writes
/// across split-wave64 halves under `UCL_X64_GLOBAL_WAITCNT_ORDER=1`.
pub(super) fn is_zero_global_waitcnt(d: &crate::gpu::rdna2::Decoded) -> bool {
    let simm16 = crate::gpu::rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0);
    match d.inst.name {
        "S_WAITCNT_VSCNT" | "S_WAITCNT_VMCNT" => (simm16 & 0x3F) == 0,
        "S_WAITCNT" => ((simm16 & 0xF) | ((simm16 >> 10) & 0x30)) == 0,
        _ => false,
    }
}

impl Lw {
    /// An exchange orders LDS, but its TGSM fence cannot publish a UAV store.
    pub fn lds_met(&mut self) {
        if self.writes_lds {
            let remaining = if self.track_global_order {
                let w = self.rd(VAR_XLW);
                match self.s.m.const_u64(w) {
                    Some(n) => self.c(n as u32 & GLOBAL_WROTE_BIT),
                    None => self.andc(w, GLOBAL_WROTE_BIT),
                }
            } else {
                self.c(0)
            };
            self.wr(VAR_XLW, remaining);
        }
    }

    pub fn global_and_lds_met(&mut self) {
        let z = self.c(0);
        self.wr(VAR_XLW, z);
    }

    /// Split form (`UCL_X64_GLOBAL_WAITCNT_ORDER=1`): record that a global/buffer/image store or
    /// atomic ran since the last UAV fence.
    pub fn note_global_write(&mut self) {
        if !self.track_global_order || self.local_masks || matches!(self.partner, Partner::Missing) {
            return;
        }
        let w = self.rd(VAR_XLW);
        let v = match self.s.m.const_u64(w) {
            Some(v) => self.c(v as u32 | GLOBAL_WROTE_BIT),
            None => {
                let k = self.c(GLOBAL_WROTE_BIT);
                self.or(w, k)
            }
        };
        self.wr(VAR_XLW, v);
    }

    /// Split form (`UCL_X64_GLOBAL_WAITCNT_ORDER=1`): synchronize both halves with a global UAV
    /// fence on zero-count `s_waitcnt*` whenever a global store/atomic is pending, preserving
    /// intra-wave64 `store -> s_waitcnt -> load` visibility across split halves.
    pub fn global_waitcnt_order(&mut self, d: &crate::gpu::rdna2::Decoded, _name: &str) -> super::lower::LResult<()> {
        if !self.track_global_order || self.local_masks || matches!(self.partner, Partner::Missing) {
            return Ok(());
        }
        if !is_zero_global_waitcnt(d) {
            return Ok(());
        }
        let w = self.rd(VAR_XLW);
        match self.s.m.const_u64(w) {
            Some(v) if v as u32 & GLOBAL_WROTE_BIT == 0 => {}
            Some(_) => {
                self.s.barrier(barrier::UAV_FENCE_GLOBAL);
                self.meet_only();
                self.global_and_lds_met();
            }
            None if self.partner == Partner::Present => {
                // Under `Partner::Present`, `meet_only()` emits `GROUP_SYNC`, which must NEVER sit
                // inside a wave-divergent branch (`VAR_XLW` can differ across waves after a
                // divergent global store or linearized block). `global_and_lds_met()` predicates
                // its `VAR_XLW` write via `wr()` / `block_guard`.
                self.s.barrier(barrier::UAV_FENCE_GLOBAL);
                self.meet_only();
                self.global_and_lds_met();
            }
            None => {
                let b = self.andc(w, GLOBAL_WROTE_BIT);
                let c = self.nz(b);
                self.guarded(c, &mut |lw| {
                    lw.s.barrier(barrier::UAV_FENCE_GLOBAL);
                    lw.meet_only();
                    lw.global_and_lds_met();
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    /// Split form, before the LDS access `name` (lower case): the console runs a wave's LDS
    /// accesses in order for all 64 lanes, the halves do not. A read first meets the other half
    /// when either may have written LDS since they last met, a write when either may have read
    /// it (`VAR_XLW`'s bits: the same in both halves, which run the same instructions; every
    /// meet clears them; `recomp::emit::x64_lds_order`, the HLSL `ucl_x_lw`). Not in the
    /// per-lane form's bridge (`local_masks`), whose blocks one half may enter alone.
    pub fn lds_in_order(&mut self, name: &str) -> super::lower::LResult<()> {
        if !self.writes_lds || self.local_masks || matches!(self.partner, Partner::Missing) {
            return Ok(());
        }
        let (mut wait, set) = crate::gpu::recomp::emit::x64_lds_order(name);
        if self.x64_lds_mask_demand && name.starts_with("ds_write") && !name.contains("src2") {
            wait |= set;
        }
        if wait != 0 {
            let w = self.rd(VAR_XLW);
            // known while lowering in straight-line code: no test
            match self.s.m.const_u64(w) {
                Some(v) if v as u32 & wait == 0 => {}
                Some(_) => self.meet_only(),
                None if self.partner == Partner::Present => {
                    // Under `Partner::Present`, `meet_only()` emits `GROUP_SYNC`, which would
                    // deadlock if gated on a wave-divergent `VAR_XLW` value. `lds_met()` inside
                    // `meet()` still predicates its `VAR_XLW` write on `block_guard`.
                    self.meet_only();
                }
                None => {
                    let b = self.andc(w, wait);
                    let c = self.nz(b);
                    self.guarded(c, &mut |lw| {
                        lw.meet_only();
                        Ok(())
                    })?;
                }
            }
        }
        if set != 0 {
            let w = self.rd(VAR_XLW);
            let v = match self.s.m.const_u64(w) {
                Some(v) => self.c(v as u32 | set),
                None => {
                    let k = self.c(set);
                    self.or(w, k)
                }
            };
            self.wr(VAR_XLW, v);
        }
        Ok(())
    }

    /// An independent run of compares under the same EXEC. No intervening operand
    /// reads a pending destination. Both halves exchange the words in guest order.
    pub(super) fn batch_ballot(&mut self, dst: super::lower::Dst, cond: Value, last: bool) {
        let word = self.s.wave_ballot(cond)[0];
        self.pending_masks.push((dst, word));
        if last {
            let mut pending = std::mem::take(&mut self.pending_masks);
            let words: Vec<_> = pending.iter().map(|&(_, w)| w).collect();
            let other = self.exchange_n(&words);
            for ((dst, own), partner) in pending.drain(..).zip(other) {
                let lo = self.sel(self.upper, partner, own);
                let hi = self.sel(self.upper, own, partner);
                self.write64(&dst, lo, hi);
            }
            self.pending_masks = pending;
        }
    }

    /// The halves meet with nothing to exchange.
    fn meet_only(&mut self) {
        match self.partner {
            Partner::Present => self.meet(),
            Partner::Spin => {
                let _ = self.spin_exchange(&[], &[]);
            }
            _ => {}
        }
    }

    /// Computes `(mine_base, theirs_base, next_xk)` for a `Partner::Present` exchange on `xs`.
    /// When `self.present_double_buf` is set, indexes `((cw * 2 + half) * 2 + (xk & 1)) * slot + base`
    /// (matching `Partner::Spin`'s `4 * xslot * waves` layout) so a single `GROUP_SYNC` suffices:
    /// parity `p` cannot be overwritten until the subsequent exchange at parity `p ^ 1` completes
    /// its `GROUP_SYNC`, guaranteeing both halves finished reading parity `p`. When
    /// `!self.present_double_buf`, uses single-buffered `(cw * 2 + half) * slot + base` with no
    /// `VAR_XK` parity offset and pairs with a trailing `GROUP_SYNC` in [`Lw::finish_present_exchange`].
    fn present_slot_bases(&mut self, base: u32, slot: u32) -> (Value, Value, Option<Value>) {
        let h = self.half;
        let one = self.c(1);
        let o = self.xor(h, one);
        let (mut mine_idx, mut theirs_idx) = if self.waves > 1 {
            let cw2 = self.shlc(self.cw, 1);
            (self.add(cw2, h), self.add(cw2, o))
        } else {
            (h, o)
        };
        let next_xk = if self.present_double_buf {
            let k = self.rd(super::lower::VAR_XK);
            let par = self.andc(k, 1);
            let m2 = self.shlc(mine_idx, 1);
            mine_idx = self.add(m2, par);
            let t2 = self.shlc(theirs_idx, 1);
            theirs_idx = self.add(t2, par);
            Some(self.addc(k, 1))
        } else {
            None
        };
        let scale = |lw: &mut Lw, idx: Value| -> Value {
            let scaled = if slot == 1 {
                idx
            } else if slot.is_power_of_two() {
                lw.shlc(idx, slot.trailing_zeros())
            } else {
                let ks = lw.c(slot);
                lw.mul(idx, ks)
            };
            lw.addc(scaled, base)
        };
        let mine = scale(self, mine_idx);
        let theirs = scale(self, theirs_idx);
        (mine, theirs, next_xk)
    }

    /// Commits the `Partner::Present` parity counter unconditionally (bypassing `block_guard` in
    /// linearized sync blocks so every hardware wave keeps `VAR_XK` in lockstep) when
    /// `self.present_double_buf` is enabled, or emits the trailing `GROUP_SYNC` on single-buffered
    /// paths (`Stage::Mesh` / high-LDS single-buffer fallback).
    fn finish_present_exchange(&mut self, next_xk: Option<Value>) {
        debug_assert_eq!(next_xk.is_some(), self.present_double_buf);
        if self.present_double_buf {
            let k1 = next_xk.expect("double-buffered Partner::Present must provide next_xk");
            let prev_guard = self.block_guard.take();
            self.wr(super::lower::VAR_XK, k1);
            self.block_guard = prev_guard;
        } else {
            self.meet();
        }
    }

    /// Split form: this half gives `vals` (uniform in the half), gets the other half's.
    pub fn exchange_n(&mut self, vals: &[Value]) -> Vec<Value> {
        match self.partner.clone() {
            Partner::Present => {}
            Partner::Spin => return self.exchange_spin(vals),
            Partner::Missing => return vals.iter().map(|_| self.c(0)).collect(),
        }
        let (xs, base) = self.xs_storage();
        let slot = self.xslot;
        assert!(vals.len() as u32 <= slot, "exchange of {} words, slot {slot}", vals.len());
        let (mine, theirs, next_xk) = self.present_slot_bases(base, slot);
        for (i, &v) in vals.iter().enumerate() {
            let at = self.addc(mine, i as u32);
            let p = self.s.gs_ptr(xs, at);
            self.s.m.store(p, v, 4);
        }
        self.meet();
        let has_partner = (self.waves > 1).then(|| self.cmpc(Pred::Ne, self.xn, 0));
        let mut out = Vec::new();
        for i in 0..vals.len() {
            let at = self.addc(theirs, i as u32);
            let q = self.s.gs_ptr(xs, at);
            let v = self.s.m.load(q, 4);
            let v = match has_partner {
                Some(has) => {
                    let z = self.c(0);
                    self.sel(has, v, z)
                }
                None => v,
            };
            out.push(v);
        }
        self.finish_present_exchange(next_xk);
        out
    }

    /// The spin exchange (a compute or mesh group, of one console wave or several): the HLSL
    /// `ucl_x_meet` with `UCL_X_SPIN`. Each half stores its words in its slot (double-buffered by the parity
    /// of the exchange count), fences, adds its lane count to its arrival counter and waits
    /// (one lane, bounded) for the partner's counter. A timed-out half sets the high bit of
    /// the shared partner counter with compare-exchange; both halves observe that marker and
    /// stop consuming exchanged values, so failure is dispatch-wide rather than half-local.
    fn exchange_spin(&mut self, vals: &[Value]) -> Vec<Value> {
        let stores: Vec<(Value, Value)> = vals.iter().enumerate().map(|(i, &v)| (self.c(i as u32), v)).collect();
        let loads: Vec<Value> = (0..vals.len()).map(|i| self.c(i as u32)).collect();
        self.spin_exchange(&stores, &loads)
    }

    /// Loop-free straight-line pure-ALU poll backoff (`POLL_BACKOFF_STEPS` = 8 unrolled dependent
    /// LCG steps anchored via `acc == 0xA5A5_5A5A` into `n + 1 + extra`): emits 0 extra basic
    /// blocks, 0 PHIs, and 0 inner self-loops/back-edges. Because `s0 = poll_val ^ n` depends on
    /// the opaque `gs_atomic` result `poll_val`, the 8-step LCG chain survives `Module::optimize()`
    /// and GPU backend DCE, cutting TGSM atomic polling rate in half vs 4-step backoff while
    /// delivering 134,217,728 total LCG steps (~735 ms on Ampere) at `POLL_TIMEOUT_BUDGET = 1 << 24`.
    fn emit_poll_backoff(&mut self, n: Value, poll_val: Value) -> Value {
        let lcg_mul = self.c(1_664_525);
        let mut acc = self.xor(poll_val, n);
        for _ in 0..POLL_BACKOFF_STEPS {
            let acc_mul = self.mul(acc, lcg_mul);
            acc = self.addc(acc_mul, 1_013_904_223);
        }
        let hit = self.cmpc(Pred::Eq, acc, 0xA5A5_5A5A);
        let z = self.c(0);
        let extra = self.selc(hit, 1, z);
        let n_inc = self.addc(n, 1);
        self.add(n_inc, extra)
    }

    /// The spin exchange with explicit slot offsets: this half stores `(offset, value)`
    /// pairs (per lane allowed), then reads the partner's slot at `loads`.
    fn spin_exchange(&mut self, stores: &[(Value, Value)], loads: &[Value]) -> Vec<Value> {
        use super::lower::{VAR_XDEAD, VAR_XK};
        assert!(
            !self.uniform_barriers,
            "spin_exchange cannot run when uniform_barriers (GROUP_SYNC) is enabled"
        );
        let (xs, base) = self.xs.expect("spin slots");
        let (xc, cbase) = self.xc.expect("spin counters");
        let slot = self.xslot;
        let k = self.rd(VAR_XK);
        let k1 = self.addc(k, 1);
        self.wr(VAR_XK, k1);
        // (whether or not the partner is there: one that is not has nothing to wait for)
        self.lds_met();
        let (cw, h, xn) = (self.cw, self.half, self.xn);
        let par = self.andc(k, 1);
        let at = |lw: &mut Lw, half: Value| -> Value {
            let x = lw.shlc(cw, 1);
            let x = lw.add(x, half);
            let x = lw.shlc(x, 1);
            let x = lw.add(x, par);
            let ks = lw.c(slot);
            let x = lw.mul(x, ks);
            lw.addc(x, base)
        };
        let mine = at(self, h);
        for &(o, v) in stores {
            let a = self.add(mine, o);
            let p = self.s.gs_ptr(xs, a);
            self.s.m.store(p, v, 4);
        }
        let met = self.tmp_var();
        let z = self.c(0);
        self.wr(met, z);
        let dead = self.rd(VAR_XDEAD);
        let alive = self.cmpc(Pred::Eq, dead, 0);
        let has = self.cmpc(Pred::Ne, xn, 0);
        let go = self.land(alive, has);
        let _ = self.guarded(go, &mut |lw| {
            lw.s.barrier(barrier::TGSM_FENCE);
            let t = lw.s.m.i1c(true);
            let lanes = lw.s.wave_all_bit_count(t);
            let ok = lw.tmp_var();
            let one = lw.c(1);
            lw.wr(ok, one);
            let first = lw.s.wave_is_first_lane();
            let need = lw.mul(k1, xn);
            let own = lw.shlc(cw, 1);
            let own = lw.add(own, h);
            let own = lw.addc(own, cbase);
            let one_ = lw.c(1);
            let ho = lw.xor(h, one_);
            let other = lw.shlc(cw, 1);
            let other = lw.add(other, ho);
            let other = lw.addc(other, cbase);
            lw.guarded(first, &mut |lw| {
                let old = lw.s.gs_atomic(RmwOp::Add, xc, own, lanes);
                let after = lw.add(old, lanes);
                let bounds = lw.or(old, after);
                let bounds = lw.or(bounds, need);
                let bounds_high = lw.andc(bounds, SPIN_XC_FLAGS);
                let bounds_fail = lw.cmpc(Pred::Ne, bounds_high, 0);
                let i32 = lw.s.m.i32();
                let z0 = lw.c(0);
                let pre = lw.cur();
                let lp = lw.block(Some(3));
                let check_timeout = lw.block(Some(1));
                let timeout = lw.block(Some(1));
                let ex = lw.block(Some(3));
                lw.cond_br(bounds_fail, ex, lp);

                // Outer poll loop (`pre -> lp -> check_timeout [-> timeout] -> lp | ex`, flat depth-1).
                // Precedence preserved identically: FAIL > done > EXIT.
                lw.s.m.set_block(lp);
                let n = lw.s.m.phi(i32);
                lw.s.m.add_incoming(n, z0, pre);
                let c = lw.s.gs_atomic(RmwOp::Add, xc, other, z0);
                let partner_high = lw.andc(c, SPIN_XC_FAIL);
                let partner_failed = lw.cmpc(Pred::Ne, partner_high, 0);
                let cnt = lw.andc(c, SPIN_XC_COUNT_MASK);
                let done = lw.cmp(Pred::UGe, cnt, need);
                let not_failed = lw.lnot(partner_failed);
                let is_ok = lw.land(not_failed, done);
                let partner_exit_bit = lw.andc(c, SPIN_XC_EXIT);
                let partner_exited = lw.cmpc(Pred::Ne, partner_exit_bit, 0);
                let not_ok = lw.lnot(is_ok);
                let exit_fail = lw.land(not_ok, partner_exited);
                let is_fail = lw.lor(partner_failed, exit_fail);
                let leave = lw.lor(is_ok, is_fail);
                let lp_ok = lw.selc(is_ok, 1, z0);
                let lp_from = lw.cur();
                lw.cond_br(leave, ex, check_timeout);

                lw.s.m.set_block(check_timeout);
                let n1 = lw.emit_poll_backoff(n, c);
                let out = lw.cmpc(Pred::UGe, n1, POLL_TIMEOUT_BUDGET);
                let keep_polling = lw.cur();
                lw.cond_br(out, timeout, lp);
                lw.s.m.add_incoming(n, n1, keep_polling);

                lw.s.m.set_block(timeout);
                let marked = lw.orc(c, SPIN_XC_FAIL);
                let actual = lw.s.gs_cmpxchg(xc, other, c, marked);
                let marked_partner = lw.cmp(Pred::Eq, actual, c);
                let actual_high = lw.andc(actual, SPIN_XC_FAIL);
                let already_failed = lw.cmpc(Pred::Ne, actual_high, 0);
                let actual_failed = lw.lor(marked_partner, already_failed);
                let actual_cnt = lw.andc(actual, SPIN_XC_COUNT_MASK);
                let actual_done = lw.cmp(Pred::UGe, actual_cnt, need);
                let not_actual_failed = lw.lnot(actual_failed);
                let raced_ok = lw.land(not_actual_failed, actual_done);
                let actual_exit = lw.andc(actual, SPIN_XC_EXIT);
                let raced_exit = lw.cmpc(Pred::Ne, actual_exit, 0);
                let not_raced_ok = lw.lnot(raced_ok);
                let raced_exit_fail = lw.land(not_raced_ok, raced_exit);
                let raced_fail = lw.lor(actual_failed, raced_exit_fail);
                let t_leave = lw.lor(raced_ok, raced_fail);
                let t_ok = lw.selc(raced_ok, 1, z0);
                let timeout_from = lw.cur();
                lw.cond_br(t_leave, ex, lp);
                lw.s.m.add_incoming(n, n1, timeout_from);

                lw.s.m.set_block(ex);
                let ok_val = lw.s.m.phi(i32);
                lw.s.m.add_incoming(ok_val, z0, pre);
                lw.s.m.add_incoming(ok_val, lp_ok, lp_from);
                lw.s.m.add_incoming(ok_val, t_ok, timeout_from);
                lw.wr(ok, ok_val);
                Ok(())
            })?;
            let okv = lw.rd(ok);
            let okf = lw.s.wave_read_lane_first(okv);
            let fail = lw.cmpc(Pred::Eq, okf, 0);
            let d0 = lw.rd(VAR_XDEAD);
            let d1 = lw.selc(fail, 1, d0);
            lw.wr(VAR_XDEAD, d1);
            lw.s.barrier(barrier::TGSM_FENCE);
            if let Some(exit) = lw.xdead_target() {
                let cont = lw.block(Some(1));
                lw.cond_br(fail, exit, cont);
                lw.s.m.set_block(cont);
            }
            lw.wr(met, okf);
            Ok(())
        });
        let one = self.c(1);
        let ho = self.xor(h, one);
        let theirs = at(self, ho);
        let metv = self.rd(met);
        let ok = self.nz(metv);
        let mut out = Vec::new();
        for &o in loads {
            let a = self.add(theirs, o);
            let q = self.s.gs_ptr(xs, a);
            let v = self.s.m.load(q, 4);
            let z = self.c(0);
            out.push(self.sel(ok, v, z));
        }
        out
    }

    /// Early-exit-safe multi-wave barrier setup at threadgroup entry (`Block(0)`).
    /// Branchless so `Block(0)` stays unsplit for `Init::first` / `Init::slot`.
    ///
    /// Keeps the 2-word storage layout (`bar[base]` zero-initialized as per-group timeout
    /// diagnostic counter; `bar[base + 1]` packed as `(gen<<16) | (alive<<8) | arrived`).
    pub fn safe_barrier_init(&mut self) {
        let Some((bar, base)) = self.safe_bar else { return };
        assert!(
            self.waves <= 255,
            "safe_barrier packed 8-bit alive/arrived requires <= 255 waves, got {}",
            self.waves
        );
        if let Some(hw_waves) = self.barrier_waves {
            assert!(
                hw_waves <= 255,
                "safe_barrier packed 8-bit alive/arrived requires <= 255 hardware waves, got {hw_waves}"
            );
        }
        let zero = self.c(0);
        let diag_idx = self.c(base);
        let state_idx = self.c(base + 1);
        let p_diag = self.s.gs_ptr(bar, diag_idx);
        let p_state = self.s.gs_ptr(bar, state_idx);
        self.s.m.store(p_diag, zero, 4);
        self.s.m.store(p_state, zero, 4);
        self.s.barrier(barrier::GROUP_SYNC);
        let first = self.s.wave_is_first_lane();
        let k = self.selc(first, 1 << BAR_ALIVE_SHIFT, zero);
        self.s.m.atomic_rmw(RmwOp::Add, p_state, k);
        self.s.barrier(barrier::GROUP_SYNC);
    }

    /// Single-word packed atomic CAS loop decrementing `alive` in `bar[state_idx]` without
    /// withdrawing an arrival (`safe_barrier_exit`, or fail-closed recovery after arrival CAS
    /// retry exhaustion where this wave never added an arrival).
    ///
    /// Atomically advances `gen` (resetting `arrived = 0`) when `new_alive == 0 || arr >= new_alive`.
    fn emit_safe_barrier_dec_alive(&mut self, bar: super::ops::GroupShared, state_idx: Value) {
        let z = self.c(0);
        let init_cur = self.s.gs_atomic(RmwOp::Add, bar, state_idx, z);
        let pre = self.cur();
        let lp = self.block(Some(2));
        let ex = self.block(Some(1));
        self.br(lp);

        self.s.m.set_block(lp);
        let i32 = self.s.m.i32();
        let cur = self.s.m.phi(i32);
        let tries = self.s.m.phi(i32);
        self.s.m.add_incoming(cur, init_cur, pre);
        self.s.m.add_incoming(tries, z, pre);
        let gen = self.lshrc(cur, BAR_GEN_SHIFT);
        let alive_bits = self.andc(cur, BAR_ALIVE_MASK);
        let alive = self.lshrc(alive_bits, BAR_ALIVE_SHIFT);
        let arr = self.andc(cur, BAR_ARR_MASK);
        let has_alive = self.cmpc(Pred::Ne, alive, 0);
        let one = self.c(1);
        let alive_dec = self.sub(alive, one);
        let z_lp = self.c(0);
        let new_alive = self.sel(has_alive, alive_dec, z_lp);
        let no_alive = self.cmpc(Pred::Eq, new_alive, 0);
        let arr_ge = self.cmp(Pred::UGe, arr, new_alive);
        let advance = self.lor(no_alive, arr_ge);
        let g1 = self.addc(gen, 1);
        let next_gen = self.andc(g1, BAR_GEN_MASK);
        let next_gen_bits = self.shlc(next_gen, BAR_GEN_SHIFT);
        let gen_bits = self.shlc(gen, BAR_GEN_SHIFT);
        let new_alive_bits = self.shlc(new_alive, BAR_ALIVE_SHIFT);
        let adv_state = self.or(next_gen_bits, new_alive_bits);
        let stay_hi = self.or(gen_bits, new_alive_bits);
        let stay_state = self.or(stay_hi, arr);
        let desired = self.sel(advance, adv_state, stay_state);
        let orig = self.s.gs_cmpxchg(bar, state_idx, cur, desired);
        let won = self.cmp(Pred::Eq, orig, cur);
        let tries1 = self.addc(tries, 1);
        let exhausted = self.cmpc(Pred::UGe, tries1, BAR_CAS_MAX_RETRIES);
        let done = self.lor(won, exhausted);
        let back = self.cur();
        self.s.m.add_incoming(cur, orig, back);
        self.s.m.add_incoming(tries, tries1, back);
        self.cond_br(done, ex, lp);

        self.s.m.set_block(ex);
    }

    /// Atomically decrement packed `alive` in `UCL_BAR_STATE` once when a hardware wave leaves
    /// the program cleanly (`s_endpgm`, loop budget exhaustion, or normal return), matching
    /// `ucl_s_barrier_exit`. Advances `gen` in the same CAS if all surviving waves have arrived.
    pub fn safe_barrier_exit(&mut self) {
        let Some((bar, base)) = self.safe_bar else { return };
        let alive = self.rd(VAR_BAR_ALIVE);
        let is_alive = self.nz(alive);
        let _ = self.guarded(is_alive, &mut |lw| {
            let mem_fence = barrier::TGSM_FENCE | lw.group_uav_fence;
            lw.s.barrier(mem_fence);
            let z = lw.c(0);
            lw.wr(VAR_BAR_ALIVE, z);
            if lw.init.mem.is_some() {
                let p = lw.init.slot(&mut lw.s, VAR_BAR_ALIVE);
                lw.s.m.store(p, z, 4);
            }
            let t = lw.s.m.i1c(true);
            let act = lw.s.wave_all_bit_count(t);
            let has_act = lw.cmpc(Pred::Ne, act, 0);
            let first = lw.s.wave_is_first_lane();
            let go = lw.land(first, has_act);
            lw.guarded(go, &mut |lw| {
                let state_idx = lw.c(base + 1);
                lw.emit_safe_barrier_dec_alive(bar, state_idx);
                Ok(())
            })
        });
    }

    /// Publish `SPIN_XC_EXIT` (bit 30) on this half's arrival counter when leaving the shader
    /// (`tail`), allowing a partner half polling in [`Lw::spin_exchange`] to escape in a single
    /// poll instead of spinning to timeout while preserving any already-completed final exchange.
    pub fn spin_exchange_exit(&mut self) {
        if self.partner != Partner::Spin {
            return;
        }
        let Some((xc, cbase)) = self.xc else { return };
        let has_partner = self.cmpc(Pred::Ne, self.xn, 0);
        let _ = self.guarded(has_partner, &mut |lw| {
            lw.s.barrier(barrier::TGSM_FENCE);
            let first = lw.s.wave_is_first_lane();
            lw.guarded(first, &mut |lw| {
                let own = lw.shlc(lw.cw, 1);
                let own = lw.add(own, lw.half);
                let own = lw.addc(own, cbase);
                let exit_bit = lw.c(SPIN_XC_EXIT);
                let _ = lw.s.gs_atomic(RmwOp::Or, xc, own, exit_bit);
                Ok(())
            })
        });
    }

    /// Bounded, early-exit-safe workgroup barrier (`ucl_s_barrier`), matching
    /// `recomp::emit::PRELUDE_SAFE_BARRIER`.
    ///
    /// All state (`gen[31:16] | alive[15:8] | arrived[7:0]`) lives in a single 32-bit TGSM word
    /// (`bar[base + 1]`), updated exclusively via single-word CAS so arrival, exit, and timeout
    /// withdrawal (`alive - 1` and `arrived - 1` simultaneously) are immune to cross-wave
    /// interleaving races (`<= 255` waves enforced by [`Lw::safe_barrier_init`]).
    ///
    /// **CAS retry exhaustion (`>= 256` retries) fail-closed contract:**
    /// - **Arrival CAS exhaustion:** this wave never incremented `arrived`, so it withdraws only
    ///   `alive` (passing `ok = 2` with `VAR_BAR_ALIVE = 1` to `xdead_target()` so the shader's
    ///   single `safe_barrier_exit()` at `tail` runs `emit_safe_barrier_dec_alive()` once per
    ///   shader; unit-test harnesses without `xdead_target()` withdraw `alive` inline with
    ///   `ok = 0`).
    /// - **Timeout CAS exhaustion:** if the final 256th CAS observes `(orig >> 16) != a_gen`,
    ///   the barrier legitimately advanced -> succeed (`ok = 1`, keep `VAR_BAR_ALIVE = 1`).
    ///   Otherwise (`(orig >> 16) == a_gen`), this wave intentionally fails closed without
    ///   mutating `UCL_BAR_STATE` (`ok = 0`, increments `bar[base]` timeout diag, clears
    ///   `VAR_BAR_ALIVE = 0` so `safe_barrier_exit()` will not issue a standalone `alive - 1`
    ///   while our arrival may still be counted, and exits via `xdead_target()`). Surviving waves
    ///   fall back to their bounded `POLL_TIMEOUT_BUDGET` rather than observing a premature
    ///   barrier release or hanging indefinitely.
    pub fn safe_barrier_sync(&mut self) {
        let Some((bar, base)) = self.safe_bar else { return };
        // Publish before signalling and acquire after waiting. A hardware group
        // rendezvous would deadlock when a guest wave left the shader early.
        let mem_fence = barrier::TGSM_FENCE | self.group_uav_fence;
        self.s.barrier(mem_fence);
        let alive_v = self.rd(VAR_BAR_ALIVE);
        let is_alive = self.nz(alive_v);
        let _ = self.guarded(is_alive, &mut |lw| {
            let t = lw.s.m.i1c(true);
            let lanes = lw.s.wave_all_bit_count(t);
            let ok_var = lw.tmp_var();
            let one = lw.c(1);
            lw.wr(ok_var, one);
            let first = lw.s.wave_is_first_lane();
            let has_lanes = lw.cmpc(Pred::Ne, lanes, 0);
            let go = lw.land(first, has_lanes);
            let xdead = lw.xdead_target();
            lw.guarded(go, &mut |lw| {
                let diag_idx = lw.c(base);
                let state_idx = lw.c(base + 1);
                let i32 = lw.s.m.i32();
                let z0 = lw.c(0);
                let init_cur = lw.s.gs_atomic(RmwOp::Add, bar, state_idx, z0);

                let arr_pre = lw.cur();
                let arr_lp = lw.block(Some(2));
                let arr_done = lw.block(Some(1));
                let arr_won = lw.block(Some(1));
                let arr_fail_inline = xdead.is_none().then(|| lw.block(Some(1)));
                let poll_lp = lw.block(Some(2));
                let chk_timeout = lw.block(Some(1));
                let to_lp = lw.block(Some(2));
                let to_done = lw.block(Some(1));
                let fail_exit = lw.block(Some(2));
                let ex = lw.block(Some(4));
                lw.br(arr_lp);

                // Phase 1 (Loop 1, 1 BB, depth 1): Single-word atomic arrival CAS (`arrived + 1`,
                // advancing `gen` atomically when `alive == 0 || arrived + 1 >= alive`).
                lw.s.m.set_block(arr_lp);
                let a_cur = lw.s.m.phi(i32);
                let a_tries = lw.s.m.phi(i32);
                lw.s.m.add_incoming(a_cur, init_cur, arr_pre);
                lw.s.m.add_incoming(a_tries, z0, arr_pre);
                let a_gen = lw.lshrc(a_cur, BAR_GEN_SHIFT);
                let a_alive_bits = lw.andc(a_cur, BAR_ALIVE_MASK);
                let a_alive = lw.lshrc(a_alive_bits, BAR_ALIVE_SHIFT);
                let a_arr = lw.andc(a_cur, BAR_ARR_MASK);
                let a_new_arr = lw.addc(a_arr, 1);
                let a_no_alive = lw.cmpc(Pred::Eq, a_alive, 0);
                let a_all_here = lw.cmp(Pred::UGe, a_new_arr, a_alive);
                let a_adv = lw.lor(a_no_alive, a_all_here);
                let a_g1 = lw.addc(a_gen, 1);
                let a_next_gen = lw.andc(a_g1, BAR_GEN_MASK);
                let a_next_gen_bits = lw.shlc(a_next_gen, BAR_GEN_SHIFT);
                let a_gen_bits = lw.shlc(a_gen, BAR_GEN_SHIFT);
                let a_adv_state = lw.or(a_next_gen_bits, a_alive_bits);
                let a_stay_hi = lw.or(a_gen_bits, a_alive_bits);
                let a_stay_state = lw.or(a_stay_hi, a_new_arr);
                let a_desired = lw.sel(a_adv, a_adv_state, a_stay_state);
                let a_orig = lw.s.gs_cmpxchg(bar, state_idx, a_cur, a_desired);
                let a_won = lw.cmp(Pred::Eq, a_orig, a_cur);
                let a_tries1 = lw.addc(a_tries, 1);
                let a_exhausted = lw.cmpc(Pred::UGe, a_tries1, BAR_CAS_MAX_RETRIES);
                let a_done = lw.lor(a_won, a_exhausted);
                let a_back = lw.cur();
                lw.s.m.add_incoming(a_cur, a_orig, a_back);
                lw.s.m.add_incoming(a_tries, a_tries1, a_back);
                lw.cond_br(a_done, arr_done, arr_lp);

                lw.s.m.set_block(arr_done);
                if let Some(arr_fail) = arr_fail_inline {
                    lw.cond_br(a_won, arr_won, arr_fail);
                } else {
                    // Fail-closed on arrival CAS retry exhaustion: this wave NEVER incremented
                    // `arrived`, so pass `ok = 2` (keeping `VAR_BAR_ALIVE = 1`) and let the
                    // shader's single `safe_barrier_exit()` at `tail` decrement `alive` once.
                    lw.cond_br(a_won, arr_won, fail_exit);
                }

                lw.s.m.set_block(arr_won);
                // If `a_adv` held, this wave completed the barrier immediately (`ok = 1`).
                // Otherwise poll until `gen` changes from `a_gen`.
                lw.cond_br(a_adv, ex, poll_lp);

                if let Some(arr_fail) = arr_fail_inline {
                    // Unit-test harnesses without `xdead_target()`: withdraw only `alive` inline.
                    lw.s.m.set_block(arr_fail);
                    lw.emit_safe_barrier_dec_alive(bar, state_idx);
                    lw.br(fail_exit);
                }

                // Phase 2 (Loop 2, flat depth-1): Poll `bar[state_idx]` until `gen != a_gen` with
                // loop-free 8-step unrolled dependent LCG backoff. Every arrival and
                // `safe_barrier_exit()` already advances `gen` atomically in its own CAS, so
                // polling only observes `gen`.
                lw.s.m.set_block(poll_lp);
                let n = lw.s.m.phi(i32);
                lw.s.m.add_incoming(n, z0, arr_won);
                let s_val = lw.s.gs_atomic(RmwOp::Add, bar, state_idx, z0);
                let s_gen = lw.lshrc(s_val, BAR_GEN_SHIFT);
                let gen_done = lw.cmp(Pred::Ne, s_gen, a_gen);
                lw.cond_br(gen_done, ex, chk_timeout);

                lw.s.m.set_block(chk_timeout);
                let n1 = lw.emit_poll_backoff(n, s_val);
                let timed_out = lw.cmpc(Pred::UGe, n1, POLL_TIMEOUT_BUDGET);
                let poll_me = lw.cur();
                lw.s.m.add_incoming(n, n1, poll_me);
                lw.cond_br(timed_out, to_lp, poll_lp);

                // Phase 3 (Loop 3, 1 BB, depth 1): Single-word atomic timeout CAS.
                // Loop invariant: `(t_cur >> BAR_GEN_SHIFT) == a_gen` holds on entry from
                // `chk_timeout` (reached only when `gen_done == false`) and on every retry
                // backedge (taken only when `t_orig_gen_done == false`).
                // - Case A (`t_orig_gen_done`): CAS failed because `gen` legitimately advanced ->
                //   succeed (`ok = 1`) without mutating `alive` or `arrived` (even on try 256).
                // - Case B (`t_won`): atomically decremented BOTH `alive` and `arrived` ->
                //   fail-closed (`ok = 0`, clear `VAR_BAR_ALIVE = 0`, exit via `xdead_target()`).
                // - Retry exhaustion (`t_exhausted && !t_orig_gen_done`): 256 CAS tries failed
                //   while `gen == a_gen` -> fail-closed (`ok = 0`, clear `VAR_BAR_ALIVE = 0`).
                lw.s.m.set_block(to_lp);
                let t_cur = lw.s.m.phi(i32);
                let t_tries = lw.s.m.phi(i32);
                lw.s.m.add_incoming(t_cur, s_val, poll_me);
                lw.s.m.add_incoming(t_tries, z0, poll_me);
                let t_alive_bits = lw.andc(t_cur, BAR_ALIVE_MASK);
                let t_alive = lw.lshrc(t_alive_bits, BAR_ALIVE_SHIFT);
                let t_arr = lw.andc(t_cur, BAR_ARR_MASK);
                let t_has_alive = lw.cmpc(Pred::Ne, t_alive, 0);
                let t_has_arr = lw.cmpc(Pred::Ne, t_arr, 0);
                let t_alive_dec = lw.sub(t_alive, one);
                let t_arr_dec = lw.sub(t_arr, one);
                let t_new_alive = lw.sel(t_has_alive, t_alive_dec, z0);
                let t_rem_arr = lw.sel(t_has_arr, t_arr_dec, z0);
                let t_no_alive = lw.cmpc(Pred::Eq, t_new_alive, 0);
                let t_rem_ge = lw.cmp(Pred::UGe, t_rem_arr, t_new_alive);
                let t_adv = lw.lor(t_no_alive, t_rem_ge);
                let t_new_alive_bits = lw.shlc(t_new_alive, BAR_ALIVE_SHIFT);
                let t_adv_state = lw.or(a_next_gen_bits, t_new_alive_bits);
                let t_stay_hi = lw.or(a_gen_bits, t_new_alive_bits);
                let t_stay_state = lw.or(t_stay_hi, t_rem_arr);
                let t_desired = lw.sel(t_adv, t_adv_state, t_stay_state);
                let t_orig = lw.s.gs_cmpxchg(bar, state_idx, t_cur, t_desired);
                let t_won = lw.cmp(Pred::Eq, t_orig, t_cur);
                let t_orig_gen = lw.lshrc(t_orig, BAR_GEN_SHIFT);
                let t_orig_gen_done = lw.cmp(Pred::Ne, t_orig_gen, a_gen);
                let t_tries1 = lw.addc(t_tries, 1);
                let t_exhausted = lw.cmpc(Pred::UGe, t_tries1, BAR_CAS_MAX_RETRIES);
                let t_stop = lw.lor(t_won, t_orig_gen_done);
                let t_done = lw.lor(t_stop, t_exhausted);
                let t_back = lw.cur();
                lw.s.m.add_incoming(t_cur, t_orig, t_back);
                lw.s.m.add_incoming(t_tries, t_tries1, t_back);
                lw.cond_br(t_done, to_done, to_lp);

                lw.s.m.set_block(to_done);
                lw.cond_br(t_orig_gen_done, ex, fail_exit);

                lw.s.m.set_block(fail_exit);
                let fail_ok = if xdead.is_some() {
                    let p = lw.s.m.phi(i32);
                    let two = lw.c(2);
                    lw.s.m.add_incoming(p, two, arr_done);
                    lw.s.m.add_incoming(p, z0, to_done);
                    p
                } else {
                    z0
                };
                lw.s.gs_atomic(RmwOp::Add, bar, diag_idx, one);
                let fail_from = lw.cur();
                lw.br(ex);

                lw.s.m.set_block(ex);
                let ok_val = lw.s.m.phi(i32);
                lw.s.m.add_incoming(ok_val, one, arr_won);
                lw.s.m.add_incoming(ok_val, one, poll_lp);
                lw.s.m.add_incoming(ok_val, one, to_done);
                lw.s.m.add_incoming(ok_val, fail_ok, fail_from);
                lw.wr(ok_var, ok_val);
                Ok(())
            })?;
            let okv = lw.rd(ok_var);
            let okf = lw.s.wave_read_lane_first(okv);
            let clear_alive = lw.cmpc(Pred::Eq, okf, 0);
            let cur_alive = lw.rd(VAR_BAR_ALIVE);
            let new_alive = lw.selc(clear_alive, 0, cur_alive);
            lw.wr(VAR_BAR_ALIVE, new_alive);
            lw.s.barrier(mem_fence);
            if lw.init.mem.is_some() {
                let p = lw.init.slot(&mut lw.s, VAR_BAR_ALIVE);
                lw.s.m.store(p, new_alive, 4);
            }
            if let Some(target) = xdead {
                let leave = lw.cmpc(Pred::Ne, okf, 1);
                let cont = lw.block(Some(1));
                lw.cond_br(leave, target, cont);
                lw.s.m.set_block(cont);
            }
            Ok(())
        });
    }

    /// The exchange words (created on first use when the program has no LDS).
    fn xs_storage(&mut self) -> (super::ops::GroupShared, u32) {
        if let Some(x) = self.xs {
            return x;
        }
        let i32 = self.s.m.i32();
        let mult = if self.partner == Partner::Present && self.present_double_buf { 4 } else { 2 };
        let x = self.s.groupshared("ucl_xs", i32, (mult * self.xslot * self.waves) as u64);
        self.xs = Some((x, 0));
        (x, 0)
    }

    pub fn exchange(&mut self, v: Value) -> Value {
        self.exchange_n(&[v])[0]
    }

    /// Split form: `v` of any lane `l` of the console wave (`ds_bpermute`): every lane
    /// gives its value, 32 words per half.
    pub fn read_lane_any(&mut self, v: Value, l: Value) -> Value {
        if !self.split {
            return self.rla(v, l);
        }
        if self.partner == Partner::Spin {
            let l31 = self.lane31;
            let src31 = self.andc(l, 31);
            let other = self.spin_exchange(&[(l31, v)], &[src31])[0];
            let own = self.s.wave_read_lane_at(v, src31);
            let lh = self.lshrc(l, 5);
            let h = self.half;
            let same = self.cmp(Pred::Eq, lh, h);
            return self.sel(same, own, other);
        }
        if self.partner != Partner::Present {
            // no partner half: only this half's lanes (the others read 0)
            let _ = self.exchange_n(&[]);
            let src31 = self.andc(l, 31);
            let own = self.s.wave_read_lane_at(v, src31);
            let lh = self.lshrc(l, 5);
            let h = self.half;
            let same = self.cmp(Pred::Eq, lh, h);
            let z = self.c(0);
            return self.sel(same, own, z);
        }
        let (xs, base) = self.xs_storage();
        let slot = self.xslot;
        assert!(slot >= 32, "read_lane_any requires xslot >= 32, got {slot}");
        let h = self.half;
        let (mine, theirs, next_xk) = self.present_slot_bases(base, slot);
        let l31 = self.lane31;
        let at = self.add(mine, l31);
        let p = self.s.gs_ptr(xs, at);
        self.s.m.store(p, v, 4);
        self.meet();
        let src31 = self.andc(l, 31);
        let at = self.add(theirs, src31);
        let q = self.s.gs_ptr(xs, at);
        let other = self.s.m.load(q, 4);
        let other = if self.waves > 1 {
            let has = self.cmpc(Pred::Ne, self.xn, 0);
            let z = self.c(0);
            self.sel(has, other, z)
        } else {
            other
        };
        self.finish_present_exchange(next_xk);
        let own = self.s.wave_read_lane_at(v, src31);
        let lh = self.lshrc(l, 5);
        let same = self.cmp(Pred::Eq, lh, h);
        self.sel(same, own, other)
    }

    /// Whether this shader is a pixel shader (has helper lanes under `s_wqm`).
    pub fn is_pixel(&self) -> bool {
        self.gfx.as_ref().is_some_and(|g| g.ps.is_some())
    }

    /// Live lanes of the current wave (`WaveActiveBallot(true)`), matching HLSL `ballot(true)`.
    pub fn live_lanes(&mut self) -> (Value, Value) {
        let t = self.s.m.i1c(true);
        let w = self.s.wave_ballot(t);
        if !self.wave64 {
            let z = self.c(0);
            if let Some(h) = self.gfx_half {
                return (self.sel(h, w[1], w[0]), z);
            }
            return (w[0], z);
        }
        (w[0], w[1])
    }

    /// The program's ballot of `cond` → (lo, hi) mask words.
    pub fn ballot(&mut self, cond: Value) -> (Value, Value) {
        if self.is_pixel() {
            return self.ballot_ps(cond);
        }
        let w = self.s.wave_ballot(cond);
        if !self.wave64 {
            let z = self.c(0);
            // a wave32 program in 64-lane hardware: each half is its own wave
            let lo = if let Some(h) = self.gfx_half { self.sel(h, w[1], w[0]) } else { w[0] };
            self.note_own_bit(lo, z, cond);
            return (lo, z);
        }
        if !self.split {
            self.note_own_bit(w[0], w[1], cond);
            return (w[0], w[1]);
        }
        if self.pure_lane_split {
            let z = self.c(0);
            self.note_own_bit(w[0], z, cond);
            return (w[0], z);
        }
        let m = w[0];
        let o = self.exchange(m);
        let u = self.upper;
        let lo = self.sel(u, o, m);
        let hi = self.sel(u, m, o);
        (lo, hi)
    }

    /// Pixel-shader mask with only the live lanes' bits right besides this lane's own
    /// (`recomp::ps_masks`; parity with HLSL `ballot_px_local`): `WaveActiveBallot`, which
    /// leaves helper lanes out, OR this lane's bit; `own_only` leaves out the ballot too.
    pub fn ballot_ps_local(&mut self, cond: Value, own_only: bool) -> (Value, Value) {
        let z = self.c(0);
        let b = self.u(cond);
        let l31 = self.lane31;
        let b = self.bin(BinOp::Shl, b, l31);
        let (mut lo, mut hi) = if self.wave64 {
            let u = self.upper;
            (self.sel(u, z, b), self.sel(u, b, z))
        } else {
            (b, z)
        };
        if !own_only {
            let w = self.s.wave_ballot(cond);
            let (wl, wh) = match (self.wave64, self.gfx_half) {
                (true, _) => (w[0], w[1]),
                (false, Some(h)) => (self.sel(h, w[1], w[0]), z),
                (false, None) => (w[0], z),
            };
            lo = self.or(lo, wl);
            hi = self.or(hi, wh);
        }
        self.note_own_bit(lo, hi, cond);
        (lo, hi)
    }

    /// Pixel-shader ballot from a precomputed 4-bit quad mask `q` (bit `p` = member `p`'s
    /// predicate, identical across all 4 lanes of each quad; parity with HLSL `ballot_px_quad`
    /// in `recomp/emit.rs`): 4 `WaveActiveBallot` passes spread each quad's member `p` from
    /// its live lane(s) back to bit `4k + p`.
    ///
    /// Must use `WaveActiveBallot`, never `WaveActiveBitOr`: on NVIDIA GPUs (Ampere /
    /// Blackwell), `WaveActiveBitOr` returns a different value in pixel-shader helper lanes
    /// than in live lanes (`recomp/emit.rs:6962`), leaving helper lanes with stale `EXEC`
    /// bits so waterfall loops spin to `LOOP_BUDGET` (65,536 iterations) on triangle edges.
    pub fn ballot_ps_quad(&mut self, q: Value) -> (Value, Value) {
        let z = self.c(0);
        if self.s.m.const_u64(q) == Some(0) {
            return (z, z);
        }
        let need_hi = self.wave64 || self.gfx_half.is_some();
        let mut m0 = z;
        let mut m1 = z;
        for p in 0..4u32 {
            let qp = self.lshrc(q, p);
            let qp = self.andc(qp, 1);
            let bit = self.nz(qp);
            let w = self.s.wave_ballot(bit);
            let spread = |lw: &mut Lw, mut v: Value| -> Value {
                let s1 = lw.lshrc(v, 1);
                v = lw.or(v, s1);
                let s2 = lw.lshrc(v, 2);
                v = lw.or(v, s2);
                let v = lw.andc(v, 0x1111_1111);
                lw.shlc(v, p)
            };
            let b0 = spread(self, w[0]);
            m0 = self.or(m0, b0);
            if need_hi {
                let b1 = spread(self, w[1]);
                m1 = self.or(m1, b1);
            }
        }
        if !self.wave64 {
            if let Some(h) = self.gfx_half {
                return (self.sel(h, m1, m0), z);
            }
            return (m0, z);
        }
        (m0, m1)
    }

    /// Pixel-shader ballot including helper lanes (parity with HLSL `ballot_px` in
    /// `recomp/emit.rs`): each quad collects its 4 bits through `QuadReadAcross*`
    /// (which see helper lanes) and feeds them to [`Lw::ballot_ps_quad`]. Entry `EXEC` in
    /// `setup_pixel` runs before `self.gfx` is set, so it stays live-lanes-only.
    fn ballot_ps(&mut self, cond: Value) -> (Value, Value) {
        let z = self.c(0);
        if self.s.m.const_u64(cond) == Some(0) {
            return (z, z);
        }
        let qbit = self.andc(self.lane, 3);
        let own_b = self.u(cond);
        let own = self.bin(BinOp::Shl, own_b, qbit);
        let qx = self.s.quad_op(own, super::ops::QuadDir::ReadAcrossX);
        let qy = self.s.quad_op(own, super::ops::QuadDir::ReadAcrossY);
        let qd = self.s.quad_op(own, super::ops::QuadDir::ReadAcrossDiagonal);
        let q0 = self.or(own, qx);
        let q1 = self.or(qy, qd);
        let q = self.or(q0, q1);
        let (lo, hi) = self.ballot_ps_quad(q);
        self.note_own_bit(lo, hi, cond);
        (lo, hi)
    }

    /// The hardware lane of console lane `l` (`l + 32 · ucl_half` for a wave32 program in
    /// 64-lane hardware).
    fn hw_lane(&mut self, l: Value) -> Value {
        match self.gfx_half {
            Some(h) => {
                let k = self.c(32);
                let z = self.c(0);
                let o = self.sel(h, k, z);
                self.add(l, o)
            }
            None => l,
        }
    }

    /// `v` of lane `l` (the same index in every lane: v_readlane, v_readfirstlane).
    pub fn read_lane_uniform(&mut self, v: Value, l: Value) -> Value {
        if !self.split {
            return self.rla_uniform(v, l);
        }
        let l31 = self.andc(l, 31);
        let m = self.s.wave_read_lane_at(v, l31);
        if self.pure_lane_split {
            return m;
        }
        let o = self.exchange(m);
        let lh = self.lshrc(l, 5);
        let mine = self.cmp(Pred::Eq, lh, self.half);
        self.sel(mine, m, o)
    }

    /// `v` of lane `l` within the reader's 32-lane half (DPP, swizzle, permlane).
    pub fn read_lane_half(&mut self, v: Value, l: Value) -> Value {
        if self.split {
            let l31 = self.andc(l, 31);
            self.s.wave_read_lane_at(v, l31)
        } else {
            self.rla(v, l)
        }
    }

    /// The guest selects each quad member with two bits of the instruction.
    /// QuadReadLaneAt accepts a per-lane index and includes active helper lanes.
    pub fn read_quad_permutation(&mut self, v: Value, perm: u32) -> Value {
        let src = match perm {
            0xe4 => return v,
            0x00 | 0x55 | 0xaa | 0xff => self.c(perm & 3),
            _ => {
                let member = self.andc(self.lane, 3);
                let shift = self.shlc(member, 1);
                let table = self.c(perm);
                let bits = self.bin(BinOp::LShr, table, shift);
                self.andc(bits, 3)
            }
        };
        self.s.quad_read_lane_at(v, src)
    }

    /// The HLSL `rla(v, l)`: `WaveReadLaneAt(v, l + 32 · ucl_half)`; in a pixel shader, lanes
    /// of the reader's own quad through quad reads (they see helper lanes, wave reads do
    /// not), and a helper lane of another quad through a live lane of that quad.
    /// When `self.ps_absent_lane_own` is true (default), an empty partner quad falls back to the
    /// first live quad of the partner's aligned power-of-two block, or the reading
    /// lane's own value `v` if that entire block is empty.
    pub fn rla(&mut self, v: Value, l: Value) -> Value {
        let h = self.hw_lane(l);
        if !self.is_pixel() {
            return self.s.wave_read_lane_at(v, h);
        }
        let legacy_w = (!self.ps_absent_lane_own).then(|| self.s.wave_read_lane_at(v, h));
        let q: Vec<Value> = (0..4u32).map(|k| {
            let kk = self.c(k);
            self.s.quad_read_lane_at(v, kk)
        }).collect();
        let pick = |lw: &mut Lw, r: &[Value]| -> Value {
            let b1 = lw.andc(l, 1);
            let b1 = lw.nz(b1);
            let b2 = lw.andc(l, 2);
            let b2 = lw.nz(b2);
            let hi = lw.sel(b1, r[3], r[2]);
            let lo = lw.sel(b1, r[1], r[0]);
            lw.sel(b2, hi, lo)
        };
        let qv = pick(self, &q);
        let t = self.s.m.i1c(true);
        let lv = self.s.wave_ballot(t);
        let wi = self.lshrc(h, 5);
        let k3 = self.c(3);
        let wi = self.umin(wi, k3);
        let lvw = {
            let mut x = lv[3];
            for k in (0..3).rev() {
                let is = self.cmpc(Pred::Eq, wi, k);
                x = self.sel(is, lv[k as usize], x);
            }
            x
        };
        let sh = self.andc(h, 28);
        let nib = self.bin(BinOp::LShr, lvw, sh);
        let nib = self.andc(nib, 15);
        let qbase = self.andc(h, !3);
        let fl = self.firstbitlow(nib);
        let src = self.add(qbase, fl);
        let h3 = self.andc(h, 3);
        let own = self.bin(BinOp::LShr, nib, h3);
        let own = self.andc(own, 1);
        let helper = self.cmpc(Pred::Eq, own, 0);
        let nnz = self.nz(nib);
        let use_r = self.land(nnz, helper);
        let w = if self.ps_absent_lane_own {
            let d_raw = self.xor(l, self.lane);
            let d = self.andc(d_raw, !3);
            let d_nz = self.nz(d);
            let fbh_raw = self.firstbithigh(d);
            let k2 = self.c(2);
            let fbh = self.sel(d_nz, fbh_raw, k2);
            let k1 = self.c(1);
            let s = self.bin(BinOp::Shl, k1, fbh);
            let sm1 = self.sub(s, k1);
            let all1 = self.c(u32::MAX);
            let not_sm1 = self.xor(sm1, all1);
            let base = self.and(l, not_sm1);
            let s31 = self.andc(s, 31);
            let one_s = self.bin(BinOp::Shl, k1, s31);
            let raw_m = self.sub(one_s, k1);
            let b31 = self.andc(base, 31);
            let sh_m = self.bin(BinOp::Shl, raw_m, b31);
            let is_full = self.cmpc(Pred::UGe, s, 32);
            let block_mask = self.sel(is_full, all1, sh_m);
            let m = self.and(lvw, block_mask);
            let has_m = self.nz(m);
            let h_word = self.andc(h, !31);
            let fl_m = self.firstbitlow(m);
            let fb_src = self.add(h_word, fl_m);
            let me = self.hw_lane(self.lane);
            let fb_or_me = self.sel(has_m, fb_src, me);
            let src_safe = self.sel(nnz, src, fb_or_me);
            let live = self.nz(own);
            let h_safe = self.sel(live, h, src_safe);
            let w0 = self.s.wave_read_lane_at(v, h_safe);
            let r: Vec<Value> = q.iter().map(|&qq| self.s.wave_read_lane_at(qq, src_safe)).collect();
            let rv = pick(self, &r);
            let w_live = self.sel(live, w0, rv);
            let has_live = self.lor(nnz, has_m);
            self.sel(has_live, w_live, v)
        } else {
            let w0 = legacy_w.unwrap();
            let r: Vec<Value> = q.iter().map(|&qq| self.s.wave_read_lane_at(qq, src)).collect();
            let rv = pick(self, &r);
            self.sel(use_r, rv, w0)
        };
        let lq = self.lshrc(l, 2);
        let mq = self.lshrc(self.lane, 2);
        let same = self.cmp(Pred::Eq, lq, mq);
        self.sel(same, qv, w)
    }

    /// Pixel-shader uniform lane read (`v_readlane`, `v_readfirstlane`): when the requested
    /// lane's quad has no live lanes, read the last live lane strictly below `l` (or the first
    /// live lane in the wave if none is below) so every lane receives the exact same scalar
    /// value. Non-pixel stages return immediately; `UCL_PS_ABSENT_LANE_OWN=0`
    /// falls back to `rla`.
    pub fn rla_uniform(&mut self, v: Value, l: Value) -> Value {
        if !self.is_pixel() {
            let h = self.hw_lane(l);
            return self.s.wave_read_lane_at(v, h);
        }
        if !self.ps_absent_lane_own {
            return self.rla(v, l);
        }
        let h = self.hw_lane(l);
        let q: Vec<Value> = (0..4u32).map(|k| {
            let kk = self.c(k);
            self.s.quad_read_lane_at(v, kk)
        }).collect();
        let pick = |lw: &mut Lw, r: &[Value]| -> Value {
            let b1 = lw.andc(l, 1);
            let b1 = lw.nz(b1);
            let b2 = lw.andc(l, 2);
            let b2 = lw.nz(b2);
            let hi = lw.sel(b1, r[3], r[2]);
            let lo = lw.sel(b1, r[1], r[0]);
            lw.sel(b2, hi, lo)
        };
        let qv = pick(self, &q);
        let t = self.s.m.i1c(true);
        let lv = self.s.wave_ballot(t);
        let wi = self.lshrc(h, 5);
        let k3 = self.c(3);
        let wi = self.umin(wi, k3);
        let lvw = {
            let mut x = lv[3];
            for k in (0..3).rev() {
                let is = self.cmpc(Pred::Eq, wi, k);
                x = self.sel(is, lv[k as usize], x);
            }
            x
        };
        let sh = self.andc(h, 28);
        let nib = self.bin(BinOp::LShr, lvw, sh);
        let nib = self.andc(nib, 15);
        let qbase = self.andc(h, !3);
        let fl = self.firstbitlow(nib);
        let src = self.add(qbase, fl);
        let h3 = self.andc(h, 3);
        let own = self.bin(BinOp::LShr, nib, h3);
        let own = self.andc(own, 1);
        let helper = self.cmpc(Pred::Eq, own, 0);
        let live = self.nz(own);
        let nnz = self.nz(nib);
        let lo = match self.gfx_half {
            Some(half) => self.sel(half, lv[1], lv[0]),
            None => lv[0],
        };
        let z = self.c(0);
        let hi = if self.wave64 { lv[1] } else { z };
        let l31 = self.andc(l, 31);
        let in_hi = self.cmpc(Pred::UGe, l, 32);
        let k1 = self.c(1);
        let one_l = self.bin(BinOp::Shl, k1, l31);
        let sub_mask = self.sub(one_l, k1);
        let all1 = self.c(u32::MAX);
        let lo_mask = self.sel(in_hi, all1, sub_mask);
        let hi_mask = self.sel(in_hi, sub_mask, z);
        let lo_below = self.and(lo, lo_mask);
        let hi_below = self.and(hi, hi_mask);
        let fl_lo = self.firstbitlow(lo);
        let fl_hi = self.firstbitlow(hi);
        let fl_hi32 = self.addc(fl_hi, 32);
        let lo_nz = self.nz(lo);
        let first_any = self.sel(lo_nz, fl_lo, fl_hi32);
        let fh_lo = self.firstbithigh(lo_below);
        let fh_hi = self.firstbithigh(hi_below);
        let fh_hi32 = self.addc(fh_hi, 32);
        let lo_b_nz = self.nz(lo_below);
        let hi_b_nz = self.nz(hi_below);
        let lo_or_first = self.sel(lo_b_nz, fh_lo, first_any);
        let fb_console = self.sel(hi_b_nz, fh_hi32, lo_or_first);
        let fb_hw = self.hw_lane(fb_console);
        let src_safe = self.sel(nnz, src, fb_hw);
        let h_safe = self.sel(live, h, src_safe);
        let w0 = self.s.wave_read_lane_at(v, h_safe);
        let r: Vec<Value> = q.iter().map(|&qq| self.s.wave_read_lane_at(qq, src_safe)).collect();
        let rv = pick(self, &r);
        let use_r = self.land(nnz, helper);
        let w = self.sel(use_r, rv, w0);
        let lq = self.lshrc(l, 2);
        let mq = self.lshrc(self.lane, 2);
        let same = self.cmp(Pred::Eq, lq, mq);
        self.sel(same, qv, w)
    }

    /// First set lane of (lo, hi), 0 when none (the recompiler's `first_lane`, or
    /// `first_lane_live` in a pixel shader: prefer a live lane when one is set).
    pub fn first_lane(&mut self, mut lo: Value, mut hi: Value) -> Value {
        if self.is_pixel() {
            let (lv_lo, lv_hi) = self.live_lanes();
            let mlo = self.and(lo, lv_lo);
            if self.wave64 {
                let mhi = self.and(hi, lv_hi);
                let both = self.or(mlo, mhi);
                let has = self.nz(both);
                lo = self.sel(has, mlo, lo);
                hi = self.sel(has, mhi, hi);
            } else {
                let has = self.nz(mlo);
                lo = self.sel(has, mlo, lo);
            }
        }
        let fl = self.firstbitlow(lo);
        let fh = self.firstbitlow(hi);
        let fh = self.addc(fh, 32);
        let hnz = self.nz(hi);
        let z = self.c(0);
        let hv = self.sel(hnz, fh, z);
        let lnz = self.nz(lo);
        self.sel(lnz, fl, hv)
    }
}

/// Fast microcode scan for `S_BARRIER` (used to gate per-shader cache key salting).
pub(crate) fn code_has_s_barrier(code: &[u8]) -> bool {
    for seg in crate::gpu::xbox::split_segments(code) {
        if seg.counted_data {
            continue;
        }
        let bytes = &code[seg.offset..seg.offset + seg.len];
        let mut off = 0usize;
        while off + 4 <= bytes.len() {
            match rdna2::decode(&bytes[off..], off as u64) {
                Ok(d) => {
                    if d.inst.name == "S_BARRIER" {
                        return true;
                    }
                    off += d.len.max(4);
                }
                Err(_) => off += 4,
            }
        }
    }
    false
}

fn reads_per_wave_special_src(d: &Decoded) -> bool {
    d.ienc.operands.iter().any(|o| {
        if !o.input || o.implicit {
            return false;
        }
        let Some(f) = o.field else {
            return false;
        };
        if !["SREG", "SSRC", "OPR_SRC", "SMEM_OFFSET"]
            .iter()
            .any(|k| o.ty.contains(k))
        {
            return false;
        }
        field(d, f).is_some_and(|raw| {
            let v = raw * rdna2::register_scale(f);
            matches!(v, 235..=239 | 249 | 250 | 254)
        })
    })
}

fn all_scalar_writes(d: &Decoded, uncond_writes: u128) -> u128 {
    const SCC_BIT: u128 = 1 << 125;
    if d.inst.name.starts_with("S_MOVRELD") || d.inst.name.starts_with("S_MOVRELSD") {
        return !0u128;
    }
    let mut all = uncond_writes;
    for o in d.ienc.operands {
        if !o.output {
            continue;
        }
        match o.ty {
            "OPR_VCC" => all |= 3u128 << 106,
            "OPR_EXEC" | "OPR_SDST_EXEC" => all |= 3u128 << 126,
            "OPR_SDST_M0" => all |= 1u128 << 124,
            "OPR_SSRC_SPECIAL_SCC" => all |= SCC_BIT,
            _ => {
                if let Some(f) = o.field {
                    if ["SREG", "SDST", "SSRC"].iter().any(|k| o.ty.contains(k)) {
                        if let Some(raw) = field(d, f) {
                            let reg = raw * rdna2::register_scale(f);
                            if reg <= 127 && reg != 125 {
                                let n = (o.size as u64).div_ceil(32).max(1).min(128 - reg);
                                let m = if n >= 128 {
                                    !0u128
                                } else {
                                    ((1u128 << n) - 1) << reg
                                };
                                all |= m;
                            }
                        }
                    }
                }
            }
        }
    }
    if d.variant == rdna2::Variant::Sdwa && !d.inst.name.starts_with("V_CMPX_") {
        let sdwa_ext = if d.enc.name == "ENC_VOP2"
            && d.ienc.operands.iter().any(|o| o.output && o.ty == "OPR_VCC")
        {
            rdna2::encoding("VOP2_VOP_SDWA_SDST_ENC")
        } else {
            super::lower::ext_encoding(d)
        };
        if let Some(ext) = sdwa_ext {
            if ext.field("SD").is_some()
                && rdna2::field_value(ext, &d.words, "SD").unwrap_or(0) == 1
            {
                if let Some(sd) = rdna2::field_value(ext, &d.words, "SDST") {
                    if sd <= 127 && sd != 125 {
                        let n = 2u64.min(128 - sd);
                        all |= (((1u128 << n) - 1) << sd) & !SCC_BIT;
                    }
                }
            }
        }
    }
    if scc_reads_writes(d).1 {
        all |= SCC_BIT;
    }
    all
}

fn inst_always_taints_scalar(d: &Decoded, has_dcache_inv: bool) -> bool {
    let n = d.inst.name;
    let is_scalar = d.enc.name.starts_with("ENC_SOP") || d.enc.name.starts_with("SOP");
    let is_smem = d.enc.name == "ENC_SMEM";
    // Any non-scalar, non-SMEM encoding (`ENC_VOP*`, `VOP3_SDST_ENC`, `ENC_DS`, `ENC_FLAT*`,
    // `ENC_MUBUF`, `ENC_MTBUF`, `ENC_MIMG`, `ENC_VINTRP`, etc.) writes lane/wave-derived results.
    if !is_scalar && !is_smem {
        return true;
    }
    if is_smem {
        return n.contains("_STORE")
            || n.contains("_ATOMIC")
            || is_coherent_mem(d)
            || has_dcache_inv;
    }
    n.starts_with("S_GETREG")
        || n.starts_with("S_MEMTIME")
        || n.starts_with("S_MEMREALTIME")
        || n.starts_with("S_SENDMSG")
        || n.starts_with("S_MOVREL")
        || n.starts_with("S_WQM_")
        || n.starts_with("S_QUADMASK_")
        || n.starts_with("S_BITREPLICATE_")
        || n.starts_with("S_WREXEC")
        || n.contains("SAVEEXEC")
        || reads_per_wave_special_src(d)
}

/// Context describing whether `Partner::Spin` cross-half exchanges can occur on a split-wave64
/// compute shader (`uses_spin`, `track_global_order`, `whole_live`, `batch_end`).
pub(super) struct SpinExchangeCtx<'a> {
    pub uses_spin: bool,
    pub track_global_order: bool,
    pub whole_live: &'a BTreeMap<u64, u128>,
    pub batch_end: &'a BTreeMap<u64, bool>,
}

fn inst_may_exchange_common(d: &Decoded, spin: &SpinExchangeCtx<'_>) -> bool {
    if d.enc.name == "ENC_SMEM" && is_coherent_mem(d) {
        return true;
    }
    if matches!(d.inst.name, "V_READFIRSTLANE_B32" | "V_READLANE_B32") {
        return true;
    }
    if spin.batch_end.contains_key(&d.pc) {
        return true;
    }
    let is_scalar = d.enc.name.starts_with("ENC_SOP") || d.enc.name.starts_with("SOP");
    let is_mask_writer = is_valu_mask_producer(d)
        || d.inst.name.starts_with("V_CMPX")
        || (!is_scalar
            && d.enc.name != "ENC_SMEM"
            && d.ienc.operands.iter().any(|o| {
                o.output
                    && matches!(o.ty, "OPR_VCC" | "OPR_EXEC" | "OPR_SDST_EXEC")
            }));
    if is_mask_writer {
        if d.inst.name.starts_with("V_CMPX") {
            return true;
        }
        let Some(mask_bits) = valu_mask_dst(d) else {
            return true;
        };
        if mask_bits != 0
            && ((mask_bits & (3u128 << 126)) != 0
                || spin.whole_live.get(&d.pc).is_none_or(|&live| (live & mask_bits) != 0))
        {
            return true;
        }
    }
    false
}

/// Conservative superset predicate: `true` if `d` may invoke `spin_exchange` / `xdead_exit` when
/// `Partner::Spin` is active (`ENC_DS`, zero-count `s_waitcnt*` / global stores/atomics with
/// `track_global_order`, coherent `SMEM`, `V_READFIRSTLANE`/`V_READLANE`, `batch_ballot`, or
/// non-local `write_mask`/`ballot`).
fn inst_may_spin_exchange(d: &Decoded, spin: &SpinExchangeCtx<'_>) -> bool {
    if d.enc.name == "ENC_DS" && d.inst.name != "DS_NOP" {
        return true;
    }
    if spin.track_global_order && (is_zero_global_waitcnt(d) || is_global_store_or_atomic(d)) {
        return true;
    }
    inst_may_exchange_common(d, spin)
}

/// Strictly conservative, hang-proof CFG barrier-uniformity verifier for `wave64 split` compute
/// shaders (`UCL_X64_UNIFORM_BARRIER_SYNC`): returns `true` only when every hardware wave in a
/// threadgroup is provably guaranteed to execute the exact same sequence of `S_BARRIER`
/// instructions cleanly down to the unique exit (`barrier(GROUP_SYNC)` safe without
/// `safe_barrier_sync`), failing closed on any early `s_endpgm`, indirect branch, `s_cbranch_execz`,
/// divergent/VGPR/`VCC`/`TG_SIZE`/lane-read branch skipping barriers, any `Partner::Spin`
/// `spin_exchange` anywhere in reachable blocks (`xdead_exit`), or divergent loop capable of
/// reaching a barrier (preventing `#1727` hangs and `VAR_LOOP_PASSES` early-exit hangs).
pub(super) fn cfg_barriers_are_workgroup_uniform(
    cfg: &Cfg,
    cs: &CsInterface,
    waterfall_seeds: &super::waterfall::WaterfallSeeds,
    spin: &SpinExchangeCtx<'_>,
) -> bool {
    const VCC_MASK: u128 = 3 << 106;
    const TTMP_MASK: u128 = ((1u128 << 16) - 1) << 108;
    const SCC_BIT: u128 = 1 << 125;
    const EXEC_MASK: u128 = 3 << 126;

    if cfg.rpo.is_empty() || cfg.blocks.is_empty() || cfg.insts.is_empty() {
        return false;
    }
    let nb = cfg.blocks.len();
    let mut rpo_pos = vec![usize::MAX; nb];
    for (i, &b) in cfg.rpo.iter().enumerate() {
        rpo_pos[b] = i;
    }

    let mut has_barrier = vec![false; nb];
    let mut any_barrier = false;
    let mut has_dcache_inv = false;
    let mut exits = Vec::new();
    for &b in &cfg.rpo {
        let term_idx = match cfg.blocks[b].term {
            Term::Cond(bi, _, _) => Some(bi),
            Term::End => {
                exits.push(b);
                None
            }
            Term::Jump(_) => None,
        };
        for &idx in &cfg.blocks[b].insts {
            let d = &cfg.insts[idx];
            if d.inst.name == "S_BARRIER" {
                has_barrier[b] = true;
                any_barrier = true;
            }
            if matches!(d.inst.name, "S_DCACHE_INV" | "S_GL1_INV" | "BUFFER_GL1_INV") {
                has_dcache_inv = true;
            }
            if d.inst.name.starts_with("S_ENDPGM") {
                return false;
            }
        }
        for idx in cfg.blocks[b].insts.iter().copied().chain(term_idx) {
            let d = &cfg.insts[idx];
            // With `Partner::Spin`, any cross-half `spin_exchange` in reachable blocks (straight-line,
            // uniform branch, loop, or divergent branch) can time out / fail bounds and jump to
            // `xdead_exit`, deadlocking surviving waves waiting at `GROUP_SYNC`.
            if spin.uses_spin && inst_may_spin_exchange(d, spin) {
                return false;
            }
            let n = d.inst.name;
            if (d.inst.flags & rdna2::F_INDIRECT) != 0
                || n == "S_TRAP"
                || n.starts_with("S_RFE")
                || n.starts_with("S_SETPC")
                || n.starts_with("S_SWAPPC")
                || n.starts_with("S_CALL")
            {
                return false;
            }
        }
    }
    if !any_barrier || exits.len() != 1 {
        return false;
    }
    let unique_exit = exits[0];

    // Require every reachable block to be able to reach the unique exit, and compute strict ipdoms.
    let can_reach_exit = compute_can_reach_exit(cfg);
    if cfg.rpo.iter().any(|&b| !can_reach_exit[b]) {
        return false;
    }
    let ipdom = compute_postdominators(cfg);
    if cfg
        .rpo
        .iter()
        .any(|&b| b != unique_exit && ipdom[b].is_none())
    {
        return false;
    }

    // Backward BFS from `S_BARRIER` blocks along CFG predecessors: `can_reach_barrier[b]` is true
    // iff `b` itself contains an `S_BARRIER` or can reach one along a forward path.
    let mut can_reach_barrier = vec![false; nb];
    let mut q = VecDeque::new();
    for &b in &cfg.rpo {
        if has_barrier[b] {
            can_reach_barrier[b] = true;
            q.push_back(b);
        }
    }
    while let Some(u) = q.pop_front() {
        for &p in &cfg.blocks[u].preds {
            if rpo_pos[p] != usize::MAX && !can_reach_barrier[p] {
                can_reach_barrier[p] = true;
                q.push_back(p);
            }
        }
    }

    // Build natural loop bodies for all reachable headers that can reach a barrier.
    let barrier_loops: Vec<(usize, Vec<bool>)> = cfg
        .headers
        .iter()
        .copied()
        .filter(|&h| rpo_pos[h] != usize::MAX && can_reach_barrier[h])
        .map(|h| {
            let mut inside = vec![false; nb];
            inside[h] = true;
            let mut stack: Vec<usize> = cfg.blocks[h]
                .preds
                .iter()
                .copied()
                .filter(|&p| rpo_pos[p] != usize::MAX && rpo_pos[p] >= rpo_pos[h])
                .collect();
            while let Some(x) = stack.pop() {
                if !inside[x] && rpo_pos[x] != usize::MAX {
                    inside[x] = true;
                    stack.extend(cfg.blocks[x].preds.iter().copied());
                }
            }
            (h, inside)
        })
        .collect();
    let mut is_barrier_header = vec![false; nb];
    for &(h, _) in &barrier_loops {
        is_barrier_header[h] = true;
    }

    // Compute per-Cond reconvergence region lazily: all blocks reachable from either arm strictly
    // before `ipdom[b]`.
    let cond_region = |b: usize, t: usize, f: usize| -> Vec<bool> {
        let stop = ipdom[b];
        let rt = reach_stopping_at(cfg, t, stop, None);
        let rf = reach_stopping_at(cfg, f, stop, None);
        (0..nb).map(|x| rt[x] || rf[x]).collect()
    };

    // Initial taint at entry: VCC, TTMP, EXEC (thread-limit masked across waves), and `cs.tg_size`
    // (`(tid / 64) << 6` differs across console waves in the same threadgroup).
    let mut init_taint: u128 = VCC_MASK | TTMP_MASK | EXEC_MASK;
    if cs.tg_size {
        let tg_size_sgpr = cs.user_sgprs + cs.tgid.iter().filter(|&&b| b).count() as u32;
        if tg_size_sgpr < 106 {
            init_taint |= 1u128 << tg_size_sgpr;
        }
    }

    let entry = cfg.rpo[0];
    let mut in_taint = vec![0u128; nb];
    let mut in_wf_taint = vec![0u128; nb];
    let mut visited = vec![false; nb];
    let mut div_block = vec![false; nb];
    let mut cond_regions: Vec<Option<Vec<bool>>> = vec![None; nb];
    visited[entry] = true;
    in_taint[entry] = init_taint;

    let step_block = |b: usize,
                      mut taint: u128,
                      mut wf_taint: u128,
                      in_div: bool|
     -> (u128, u128) {
        for &idx in &cfg.blocks[b].insts {
            let d = &cfg.insts[idx];
            let (reads, uncond_writes) = inst_sgpr_scc_rw(d);
            let all_writes = all_scalar_writes(d, uncond_writes);
            let seed_w = waterfall_seeds.get(&d.pc).map_or(0u128, |seeds| {
                seeds.iter().fold(0u128, |m, &(sb, _)| {
                    if sb < 128 {
                        m | (1u128 << sb)
                    } else {
                        m
                    }
                })
            });
            if seed_w != 0 {
                wf_taint |= seed_w;
                taint |= seed_w;
            }
            if in_div || (reads & wf_taint) != 0 {
                wf_taint |= all_writes;
            } else {
                wf_taint &= !uncond_writes;
            }
            if in_div || (reads & taint) != 0 || inst_always_taints_scalar(d, has_dcache_inv) {
                taint |= all_writes;
            } else {
                taint &= !uncond_writes;
            }
            // Keep EXEC and VCC permanently tainted: active-lane masks and compare/carry words
            // can differ across waves or partial halves, so any instruction reading them taints
            // its scalar/SCC outputs.
            taint |= EXEC_MASK | VCC_MASK;
        }
        (taint, wf_taint)
    };

    let term_is_divergent = |bn: &str, taint: u128| -> bool {
        match bn {
            "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => (taint & SCC_BIT) != 0,
            // Treat EXECZ/EXECNZ/VCCZ/VCCNZ as always potentially divergent.
            _ => true,
        }
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &cfg.rpo {
            if !visited[b] {
                continue;
            }
            let (taint, wf_taint) = step_block(b, in_taint[b], in_wf_taint[b], div_block[b]);
            if let Term::Cond(bi, t, f) = cfg.blocks[b].term {
                let bn = cfg.insts[bi].inst.name;
                if term_is_divergent(bn, taint) {
                    let region = cond_regions[b].get_or_insert_with(|| cond_region(b, t, f));
                    for (x, &in_reg) in region.iter().enumerate() {
                        if in_reg && !div_block[x] {
                            div_block[x] = true;
                            changed = true;
                        }
                    }
                }
            }
            for succ in block_succs(&cfg.blocks[b].term) {
                if !visited[succ] {
                    visited[succ] = true;
                    in_taint[succ] = taint;
                    in_wf_taint[succ] = wf_taint;
                    changed = true;
                } else {
                    let nt = in_taint[succ] | taint;
                    let nwf = in_wf_taint[succ] | wf_taint;
                    if nt != in_taint[succ] || nwf != in_wf_taint[succ] {
                        in_taint[succ] = nt;
                        in_wf_taint[succ] = nwf;
                        changed = true;
                    }
                }
            }
        }
    }

    // Final validation of every reachable conditional branch at converged fixpoint.
    for &b in &cfg.rpo {
        if !visited[b] {
            continue;
        }
        let (taint, wf_taint) = step_block(b, in_taint[b], in_wf_taint[b], div_block[b]);
        let Term::Cond(bi, t, f) = cfg.blocks[b].term else {
            continue;
        };
        let bn = cfg.insts[bi].inst.name;
        if !matches!(
            bn,
            "S_CBRANCH_SCC0"
                | "S_CBRANCH_SCC1"
                | "S_CBRANCH_VCCZ"
                | "S_CBRANCH_VCCNZ"
                | "S_CBRANCH_EXECZ"
                | "S_CBRANCH_EXECNZ"
        ) {
            return false;
        }
        // Waterfall seeds can differ between the two wave32 halves of a console wave (`0a` vs `0b`):
        // reject if they reach any conditional branch upstream of a barrier so spin exchanges
        // cannot desynchronize and trigger `xdead_exit` before `GROUP_SYNC`.
        // Treat `S_CBRANCH_EXECZ`/`EXECNZ`/`VCCZ`/`VCCNZ` as always potentially divergent here too.
        let wf_at_term = !waterfall_seeds.is_empty()
            && match bn {
                "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => (wf_taint & SCC_BIT) != 0,
                _ => true,
            };
        if wf_at_term && can_reach_barrier[b] {
            return false;
        }
        if !term_is_divergent(bn, taint) {
            continue;
        }
        // Fail closed if this divergent branch directly exits or re-enters a barrier-reaching loop.
        for &(h, ref body) in &barrier_loops {
            if body[b] && (!body[t] || !body[f] || t == h || f == h) {
                return false;
            }
        }
        let region = cond_regions[b].get_or_insert_with(|| cond_region(b, t, f));
        if region
            .iter()
            .enumerate()
            .any(|(x, &in_reg)| in_reg && (has_barrier[x] || is_barrier_header[x]))
        {
            return false;
        }
    }
    true
}

/// True when `insts` contains any global/buffer/image/scalar/scratch store or atomic.
/// When false (and with no guest LDS/GDS), DirectMesh `S_BARRIER` instructions have no cross-wave
/// memory writes to synchronize (RDNA2's NGG `S_SENDMSG(9) -> S_BARRIER -> EXP` fences are no-ops
/// because `direct_mesh_export` writes per-thread SSA and `direct_mesh_epilogue` syncs at `tail`).
pub(super) fn has_any_mem_store_or_atomic(insts: &[Decoded]) -> bool {
    insts.iter().any(|d| {
        let n = d.inst.name;
        is_global_store_or_atomic(d)
            || (d.enc.name == "ENC_SMEM" && (n.contains("_STORE") || n.contains("_ATOMIC")))
            || (d.enc.name == "ENC_FLAT_SCRATCH" && n.contains("_STORE"))
    })
}

/// For every natural loop in `all_loops` that is wave-divergent (either entered inside
/// `div_block` or controlled by a divergent exit/backedge branch) and can reach a post-loop sync
/// point (`can_reach_sync[h]`), find a provably safe post-loop break block `brk` outside the loop
/// body so `VAR_LOOP_PASSES` / divergent loop budget exhaustion breaks out cleanly instead of
/// branching to `exit` and stranding sibling waves/halves at a subsequent `GROUP_SYNC`.
///
/// Returns `None` (fail closed) if any divergent loop contains a sync block, has an interior
/// `Term::End`, or lacks a clean sync-free post-loop reconvergence target.
#[allow(clippy::too_many_arguments)]
fn compute_divergent_loop_breaks(
    cfg: &Cfg,
    all_loops: &[(usize, Vec<bool>)],
    div_block: &[bool],
    block_end_taint: &[u128],
    has_sync: &[bool],
    is_sync_loop_header: &[bool],
    is_exit: &[bool],
    can_reach_sync: &[bool],
    ipdom: &[Option<usize>],
    term_is_divergent: &dyn Fn(&str, u128) -> bool,
) -> Option<BTreeMap<usize, usize>> {
    let nb = cfg.blocks.len();
    let mut break_targets = BTreeMap::new();
    for &(h, ref body) in all_loops {
        let is_div_loop = div_block[h]
            || (0..nb).any(|b| {
                if !body[b] {
                    return false;
                }
                let Term::Cond(bi, t, f) = cfg.blocks[b].term else {
                    return false;
                };
                if !term_is_divergent(cfg.insts[bi].inst.name, block_end_taint[b]) {
                    return false;
                }
                if !body[t] || !body[f] {
                    return true;
                }
                if t == h || f == h {
                    // A tail-continue `b -> h` whose alternate arm stays strictly inside `body`
                    // and reconverges at `ipdom[b] == Some(h)` without syncs, inner sync loops,
                    // or exits executes the exact same trip count on every wave and does not make
                    // loop `h` divergent.
                    let safe_tail = b != h && ipdom[b] == Some(h) && {
                        let rt = reach_stopping_at(cfg, t, Some(h), None);
                        let rf = reach_stopping_at(cfg, f, Some(h), None);
                        (0..nb).all(|x| {
                            !(rt[x] || rf[x])
                                || (body[x]
                                    && !has_sync[x]
                                    && !is_sync_loop_header[x]
                                    && !is_exit[x])
                        })
                    };
                    return !safe_tail;
                }
                false
            });
        if !is_div_loop {
            continue;
        }
        if (0..nb).any(|x| body[x] && has_sync[x]) {
            return None;
        }
        if !can_reach_sync[h] {
            continue;
        }
        let mut exit_targets = std::collections::BTreeSet::new();
        for u in 0..nb {
            if !body[u] {
                continue;
            }
            if matches!(cfg.blocks[u].term, Term::End) {
                return None;
            }
            for v in block_succs(&cfg.blocks[u].term) {
                if !body[v] {
                    exit_targets.insert(v);
                }
            }
        }
        if exit_targets.is_empty() {
            return None;
        }
        let brk = if exit_targets.len() == 1 {
            *exit_targets.iter().next().unwrap()
        } else {
            let p = ipdom[h]?;
            if body[p] {
                return None;
            }
            for &v in &exit_targets {
                let reg = reach_stopping_at(cfg, v, Some(p), None);
                if reg.iter().enumerate().any(|(x, &in_r)| {
                    in_r && (has_sync[x] || is_sync_loop_header[x] || is_exit[x])
                }) {
                    return None;
                }
            }
            p
        };
        break_targets.insert(h, brk);
    }
    Some(break_targets)
}

/// Result of verifying whether a split-wave64 compute shader is safe to leave `Partner::Spin`.
#[derive(Debug)]
pub(super) enum ComputePartnerPlan {
    /// Zero interior `S_BARRIER`s and zero cross-half exchanges: keep `Partner::Missing`
    /// (`leave = true`, `live_exec` active, zero `ucl_xs`/`ucl_xc`/`ucl_bar`).
    NoSync,
    /// Workgroup-uniform interior syncs: safe to use `Partner::Present` (`GROUP_SYNC`, zero
    /// `ucl_xc`/`ucl_bar`, `leave = false`), with `loop_break_targets` for any divergent
    /// sync-free loops upstream of a sync.
    Present(BTreeMap<usize, usize>),
}

/// Detailed Phase-2A analysis output pairing [`ComputePartnerPlan`] with any `S_CBRANCH_EXECZ`
/// sync-diamond headers elided under `UCL_X64_SYNC_DIAMOND_ELIDE=1`.
#[derive(Debug)]
pub(super) struct ComputePartnerAnalysis {
    pub plan: ComputePartnerPlan,
    pub elided_execz: BTreeSet<usize>,
}

#[cfg(test)]
thread_local! {
    static TEST_X64_SYNC_DIAMOND_ELIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestX64SyncDiamondElideGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestX64SyncDiamondElideGuard {
    fn drop(&mut self) {
        TEST_X64_SYNC_DIAMOND_ELIDE.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(super) fn set_x64_sync_diamond_elide_for_test(on: bool) -> TestX64SyncDiamondElideGuard {
    let prev = TEST_X64_SYNC_DIAMOND_ELIDE.with(|c| c.replace(Some(on)));
    TestX64SyncDiamondElideGuard { prev }
}

/// Opt-in flag (`UCL_X64_SYNC_DIAMOND_ELIDE=1`/`true`/`on`, default OFF) enabling Phase-2A
/// `S_CBRANCH_EXECZ` sync-diamond elision.
pub(super) fn x64_sync_diamond_elide_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_X64_SYNC_DIAMOND_ELIDE.with(|c| c.get()) {
        return v;
    }
    std::env::var("UCL_X64_SYNC_DIAMOND_ELIDE")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
}

fn dst64_mask_local(code: u64) -> Option<u128> {
    if code <= 126 && code != 125 {
        Some((3u128 << code) & !(1u128 << 125))
    } else {
        None
    }
}

/// Conservative union of all non-`EXEC` scalar registers (`s0..s105`, `VCC`, `TTMP`, `M0`, `SCC`)
/// potentially written by any instruction inside `region`, including SDWA `SD=1` `SDST` redirects,
/// `V_READFIRSTLANE_B32`, and `V_READLANE_B32`.
fn region_written_non_exec(cfg: &Cfg, region: &[bool]) -> u128 {
    const EXEC_MASK: u128 = 3 << 126;
    const NON_EXEC: u128 = !EXEC_MASK;
    let mut written = 0u128;
    for (b, &in_r) in region.iter().enumerate() {
        if !in_r {
            continue;
        }
        for &idx in &cfg.blocks[b].insts {
            let d = &cfg.insts[idx];
            let (_, uncond_w) = inst_sgpr_scc_rw(d);
            written |= all_scalar_writes(d, uncond_w) & NON_EXEC;
            if is_valu_mask_producer(d) {
                match valu_mask_dst(d) {
                    Some(dst) => written |= dst & NON_EXEC,
                    None => written |= NON_EXEC,
                }
            }
            if matches!(d.inst.name, "V_READFIRSTLANE_B32" | "V_READLANE_B32") {
                match field(d, "VDST") {
                    Some(vdst) if vdst <= 127 && vdst != 125 => written |= (1u128 << vdst) & NON_EXEC,
                    Some(125) => {}
                    _ => written |= NON_EXEC,
                }
            }
        }
    }
    written
}

/// Proves that if `EXEC == 0` on entry to `start`, then `EXEC` stays `0` at every instruction in
/// `region` (so entering `region` with `EXEC == 0` performs identical zero vector/memory effects).
fn region_exec_stays_zero(cfg: &Cfg, start: usize, region: &[bool]) -> bool {
    const EXEC_MASK: u128 = 3 << 126;
    if !region[start] {
        return true;
    }
    let nb = cfg.blocks.len();
    let mut visited = vec![false; nb];
    let mut in_zero = vec![0u128; nb];
    visited[start] = true;
    in_zero[start] = EXEC_MASK;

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
                    c == 128
                        || (c <= 126
                            && c != 125
                            && c % 2 == 0
                            && (z & (3u128 << c)) == (3u128 << c))
                });
                let s1_zero = field(d, "SSRC1").is_some_and(|c| {
                    c == 128
                        || (c <= 126
                            && c != 125
                            && c % 2 == 0
                            && (z & (3u128 << c)) == (3u128 << c))
                });
                match n {
                    "S_MOV_B64" => {
                        let Some(dm) = field(d, "SDST").and_then(dst64_mask_local) else {
                            return false;
                        };
                        if (dm & EXEC_MASK) != 0 && !s0_zero {
                            return false;
                        }
                        if s0_zero {
                            z |= dm;
                        } else {
                            z &= !dm;
                        }
                    }
                    "S_AND_B64" => {
                        let Some(dm) = field(d, "SDST").and_then(dst64_mask_local) else {
                            return false;
                        };
                        let out_zero = s0_zero || s1_zero;
                        if (dm & EXEC_MASK) != 0 && !out_zero {
                            return false;
                        }
                        if out_zero {
                            z |= dm;
                        } else {
                            z &= !dm;
                        }
                    }
                    "S_ANDN2_B64" => {
                        let Some(dm) = field(d, "SDST").and_then(dst64_mask_local) else {
                            return false;
                        };
                        if (dm & EXEC_MASK) != 0 && !s0_zero {
                            return false;
                        }
                        if s0_zero {
                            z |= dm;
                        } else {
                            z &= !dm;
                        }
                    }
                    "S_OR_B64" | "S_XOR_B64" => {
                        let Some(dm) = field(d, "SDST").and_then(dst64_mask_local) else {
                            return false;
                        };
                        let out_zero = s0_zero && s1_zero;
                        if (dm & EXEC_MASK) != 0 && !out_zero {
                            return false;
                        }
                        if out_zero {
                            z |= dm;
                        } else {
                            z &= !dm;
                        }
                    }
                    "S_AND_SAVEEXEC_B64" => {
                        let Some(dm) = field(d, "SDST").and_then(dst64_mask_local) else {
                            return false;
                        };
                        z |= dm | EXEC_MASK;
                    }
                    "S_ANDN2_SAVEEXEC_B64" | "S_OR_SAVEEXEC_B64" | "S_XOR_SAVEEXEC_B64" => {
                        let Some(dm) = field(d, "SDST").and_then(dst64_mask_local) else {
                            return false;
                        };
                        if !s0_zero {
                            return false;
                        }
                        z |= dm | EXEC_MASK;
                    }
                    _ if is_valu_mask_producer(d) => {
                        let Some(dm) = valu_mask_dst(d) else {
                            return false;
                        };
                        z |= dm;
                    }
                    _ => {
                        let (_, uncond_w) = inst_sgpr_scc_rw(d);
                        let all_w = all_scalar_writes(d, uncond_w);
                        if (all_w & EXEC_MASK) != 0 {
                            return false;
                        }
                        z &= !all_w;
                        if matches!(n, "V_READFIRSTLANE_B32" | "V_READLANE_B32") {
                            if let Some(vdst) = field(d, "VDST").filter(|&r| r <= 127 && r != 125) {
                                if vdst >= 126 {
                                    return false;
                                }
                                z &= !(1u128 << vdst);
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

/// Phase-2A soundness predicate for eliding an `S_CBRANCH_EXECZ` skip-diamond around a
/// cross-half sync region: returns `Some((body_entry, merge, region))` iff:
/// - `b` terminates with `S_CBRANCH_EXECZ` whose true (skip) arm jumps directly to `ipdom[b] == Some(merge)`
///   with `rpo_pos[merge] > rpo_pos[b]` and non-empty forward-acyclic body `region` starting at `body_entry`;
/// - `region` contains at least one interior sync (`has_sync`), zero exits, zero loop headers,
///   and zero `EXEC`-independent side-effect ops (`S_BARRIER`, `SMEM`, `S_SENDMSG*`, `S_TRAP`,
///   `S_SETREG*`, `S_MOVRELD*`/`S_MOVRELSD*`, indirect/call/endpgm, `DS_PERMUTE_B32`);
/// - `region_exec_stays_zero(cfg, body_entry, &region)` holds;
/// - every non-`EXEC` scalar written in `region` is dead at `merge` (`(written & live_in[merge]) == 0`).
#[allow(clippy::too_many_arguments)]
fn execz_diamond_elidable(
    cfg: &Cfg,
    b: usize,
    rpo_pos: &[usize],
    ipdom: &[Option<usize>],
    live_in: &[u128],
    has_sync: &[bool],
    is_exit: &[bool],
    is_loop_header: &[bool],
) -> Option<(usize, usize, Vec<bool>)> {
    let Term::Cond(bi, t, f) = cfg.blocks[b].term else {
        return None;
    };
    if cfg.insts[bi].inst.name != "S_CBRANCH_EXECZ" {
        return None;
    }
    let merge = ipdom[b]?;
    if t != merge || f == merge || rpo_pos[merge] == usize::MAX || rpo_pos[merge] <= rpo_pos[b] {
        return None;
    }
    let body_entry = f;
    let region = reach_stopping_at(cfg, body_entry, Some(merge), None);
    if !region[body_entry] || region[b] {
        return None;
    }
    let mut region_has_sync = false;
    for (x, &in_r) in region.iter().enumerate() {
        if !in_r {
            continue;
        }
        if rpo_pos[x] == usize::MAX || rpo_pos[x] <= rpo_pos[b] || is_exit[x] || is_loop_header[x] {
            return None;
        }
        if has_sync[x] {
            region_has_sync = true;
        }
        for succ in block_succs(&cfg.blocks[x].term) {
            if succ != merge && (!region[succ] || rpo_pos[succ] <= rpo_pos[x]) {
                return None;
            }
        }
        for &idx in &cfg.blocks[x].insts {
            let d = &cfg.insts[idx];
            let n = d.inst.name;
            if n == "S_BARRIER"
                || d.enc.name == "ENC_SMEM"
                || n.starts_with("S_SENDMSG")
                || n == "S_TRAP"
                || n.starts_with("S_SETREG")
                || n.starts_with("S_ENDPGM")
                || n.starts_with("S_RFE")
                || n.starts_with("S_SETPC")
                || n.starts_with("S_SWAPPC")
                || n.starts_with("S_CALL")
                || n.starts_with("S_MOVRELD")
                || n.starts_with("S_MOVRELSD")
                || n == "DS_PERMUTE_B32"
                || (d.inst.flags & rdna2::F_INDIRECT) != 0
            {
                return None;
            }
        }
    }
    if !region_has_sync {
        return None;
    }
    if !region_exec_stays_zero(cfg, body_entry, &region) {
        return None;
    }
    if (region_written_non_exec(cfg, &region) & live_in[merge]) != 0 {
        return None;
    }
    Some((body_entry, merge, region))
}

/// Backward liveness of all scalar registers (`s0..s105`, `VCC`, `TTMP`, `M0`, `SCC`, `EXEC`)
/// at basic-block entry for `cfg_compute_partner_present_safe`.
///
/// Any bit `r` with `live_in[b] & (1 << r) == 0` is provably never read along any path from `b`
/// before being unconditionally overwritten (or exiting), allowing dead scratch SGPR/SCC taint
/// from a local sync-free `div_block` to be pruned cleanly on edges into `b`.
fn compute_sgpr_scc_liveness(cfg: &Cfg) -> Vec<u128> {
    const VCC_MASK: u128 = 3 << 106;
    const SCC_BIT: u128 = 1 << 125;
    const EXEC_MASK: u128 = 3 << 126;

    let nb = cfg.blocks.len();
    let mut block_use = vec![0u128; nb];
    let mut block_def = vec![0u128; nb];
    for &b in &cfg.rpo {
        let mut u = 0u128;
        let mut def = 0u128;
        for &idx in &cfg.blocks[b].insts {
            let d = &cfg.insts[idx];
            let n = d.inst.name;
            let (mut r, mut w) = inst_sgpr_scc_rw(d);
            if n == "V_READFIRSTLANE_B32" || n.contains("SAVEEXEC") || n.starts_with("V_CMPX") {
                r |= EXEC_MASK;
            }
            if matches!(
                n,
                "V_CNDMASK_B32" | "V_ADD_CO_CI_U32" | "V_SUB_CO_CI_U32" | "V_SUBREV_CO_CI_U32"
            ) {
                // `SRC2` is a 64-bit mask pair `(code, code + 1)` even for odd `code <= 126`
                // (never polluting `SCC_BIT` for `M0` = 124; `NULL` = 125 reads no SGPR).
                let code = field(d, "SRC2").unwrap_or(106);
                if code <= 126 && code != 125 {
                    r |= (3u128 << code) & !SCC_BIT;
                } else if code == 127 {
                    r |= 1u128 << 127;
                }
            }
            if n.starts_with("S_MOVREL") {
                r |= !0u128;
                w = 0;
            }
            if matches!(n, "V_READFIRSTLANE_B32" | "V_READLANE_B32") {
                if let Some(reg) = field(d, "VDST").filter(|&reg| reg <= 127 && reg != 125) {
                    w |= 1u128 << reg;
                }
            }
            if is_valu_mask_producer(d) && !n.starts_with("V_CMPX") {
                if let Some(mb) = valu_mask_dst(d) {
                    w |= mb & !EXEC_MASK;
                }
            }
            u |= r & !def;
            def |= w;
        }
        if let Term::Cond(bi, _, _) = cfg.blocks[b].term {
            let term_r = match cfg.insts[bi].inst.name {
                "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => SCC_BIT,
                "S_CBRANCH_VCCZ" | "S_CBRANCH_VCCNZ" => VCC_MASK,
                "S_CBRANCH_EXECZ" | "S_CBRANCH_EXECNZ" => EXEC_MASK,
                _ => !0u128,
            };
            u |= term_r & !def;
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

struct PartnerPresentSyncScan {
    xlw_in: Vec<Option<u32>>,
    has_sync: Vec<bool>,
    any_sync: bool,
    has_dcache_inv: bool,
    is_exit: Vec<bool>,
    exits: Vec<usize>,
}

/// Forward RPO mirror of SSA `VAR_XLW` (`Lw::lds_in_order`) and per-block sync classification for
/// [`cfg_compute_partner_present_safe`]. Any block `b` with `invalid_xlw[b]` (e.g. post-loop break
/// targets receiving synthetic `extra_break_preds` edges from [`compute_divergent_loop_breaks`])
/// invalidates `cur_xlw` to `None` at entry so stale constant `VAR_XLW` cannot leak across
/// divergent loop-break edges.
#[allow(clippy::too_many_arguments)]
fn compute_partner_present_xlw_and_sync(
    cfg: &Cfg,
    rpo_pos: &[usize],
    writes_lds: bool,
    lds_waw: bool,
    track_xlw_ssa: bool,
    spin: &SpinExchangeCtx<'_>,
    invalid_xlw: &[bool],
) -> Option<PartnerPresentSyncScan> {
    let nb = cfg.blocks.len();
    let entry = cfg.rpo[0];
    let mut xlw_in: Vec<Option<u32>> = vec![None; nb];
    let mut xlw_out: Vec<Option<u32>> = vec![None; nb];
    let mut has_sync = vec![false; nb];
    let mut any_sync = false;
    let mut has_dcache_inv = false;
    let mut is_exit = vec![false; nb];
    let mut exits = Vec::new();
    for &b in &cfg.rpo {
        let term_idx = match cfg.blocks[b].term {
            Term::Cond(bi, _, _) => {
                let bn = cfg.insts[bi].inst.name;
                if !matches!(
                    bn,
                    "S_CBRANCH_SCC0"
                        | "S_CBRANCH_SCC1"
                        | "S_CBRANCH_VCCZ"
                        | "S_CBRANCH_VCCNZ"
                        | "S_CBRANCH_EXECZ"
                        | "S_CBRANCH_EXECNZ"
                ) {
                    return None;
                }
                Some(bi)
            }
            Term::End => {
                is_exit[b] = true;
                exits.push(b);
                None
            }
            Term::Jump(_) => None,
        };
        // Forward RPO mirror of SSA `VAR_XLW` (`Lw::lds_in_order`): when every predecessor precedes
        // `b` in RPO (`b` is sealed during lowering), no synthetic `extra_break_preds` target `b`
        // (`!invalid_xlw[b]`), and all predecessors agree on the same constant `Some(v)`,
        // `Ssa::read` returns `const v` directly with no PHI. Unsealed loop headers, break targets,
        // and mismatched joins stay `None` (fail-closed) so `lds_in_order` never unexpectedly
        // emits `GROUP_SYNC`.
        let mut cur_xlw: Option<u32> = if !track_xlw_ssa || invalid_xlw[b] {
            None
        } else if b == entry {
            if cfg.blocks[b].preds.is_empty() { Some(0) } else { None }
        } else if !cfg.blocks[b].preds.is_empty()
            && cfg.blocks[b].preds.iter().all(|&p| rpo_pos[p] < rpo_pos[b])
        {
            let first = xlw_out[cfg.blocks[b].preds[0]];
            if first.is_some()
                && cfg.blocks[b].preds[1..].iter().all(|&p| xlw_out[p] == first)
            {
                first
            } else {
                None
            }
        } else {
            None
        };
        xlw_in[b] = cur_xlw;
        for &idx in &cfg.blocks[b].insts {
            let d = &cfg.insts[idx];
            let n = d.inst.name;
            if n == "S_BARRIER" {
                has_sync[b] = true;
                any_sync = true;
                if track_xlw_ssa {
                    cur_xlw = Some(0);
                }
            } else if d.enc.name == "ENC_DS" {
                match n {
                    "DS_NOP" | "DS_SWIZZLE_B32" => {}
                    "DS_BPERMUTE_B32" | "DS_PERMUTE_B32" => {
                        has_sync[b] = true;
                        any_sync = true;
                        if track_xlw_ssa {
                            cur_xlw = Some(0);
                        }
                    }
                    _ if writes_lds => {
                        if track_xlw_ssa {
                            let lower = n.to_ascii_lowercase();
                            let (mut wait, set) = crate::gpu::recomp::emit::x64_lds_order(&lower);
                            if lds_waw && lower.starts_with("ds_write") && !lower.contains("src2") {
                                wait |= set;
                            }
                            if wait == 0 {
                                cur_xlw = cur_xlw.map(|v| v | set);
                            } else if let Some(v) = cur_xlw.filter(|&v| (v & wait) == 0) {
                                cur_xlw = Some(v | set);
                            } else {
                                has_sync[b] = true;
                                any_sync = true;
                                cur_xlw = Some(set);
                            }
                        } else {
                            has_sync[b] = true;
                            any_sync = true;
                        }
                    }
                    _ => {}
                }
            } else if (spin.track_global_order && is_zero_global_waitcnt(d))
                || inst_may_exchange_common(d, spin)
            {
                has_sync[b] = true;
                any_sync = true;
                if track_xlw_ssa && cur_xlw != Some(0) {
                    cur_xlw = None;
                }
            }
            if matches!(n, "S_DCACHE_INV" | "S_GL1_INV" | "BUFFER_GL1_INV") {
                has_dcache_inv = true;
            }
            if n.starts_with("S_ENDPGM") {
                return None;
            }
        }
        xlw_out[b] = cur_xlw;
        for idx in cfg.blocks[b].insts.iter().copied().chain(term_idx) {
            let d = &cfg.insts[idx];
            let n = d.inst.name;
            if (d.inst.flags & rdna2::F_INDIRECT) != 0
                || n == "S_TRAP"
                || n == "DS_PERMUTE_B32"
                || n.starts_with("S_RFE")
                || n.starts_with("S_SETPC")
                || n.starts_with("S_SWAPPC")
                || n.starts_with("S_CALL")
            {
                return None;
            }
        }
    }
    Some(PartnerPresentSyncScan {
        xlw_in,
        has_sync,
        any_sync,
        has_dcache_inv,
        is_exit,
        exits,
    })
}

/// Sound static verifier for enabling `Partner::Present` (`GROUP_SYNC` cross-half exchanges and
/// direct `GROUP_SYNC` `S_BARRIER`, zero spin counters, zero `safe_bar`, zero `xdead_exit`) on
/// split-wave64 compute shaders (`group_threads > 32`, non-compact).
///
/// - When `waves == 1` (`33..=64` threads), BOTH hardware wave32 halves belong to the same console
///   wave64: `EXEC`, `VCC`, `tg_size` (`wave_id = 0`), exchanged 64-bit masks, `V_READFIRSTLANE`/
///   `V_READLANE` (which always exchange under `Partner::Present`), and coherent `SMEM` are
///   identical across both halves; only unexchanged (half-local) masks, `TTMP`, `waterfall_seeds`,
///   and non-deterministic scalar ops taint half divergence.
/// - When `waves >= 2` (`> 64` threads), applies strict multi-wave taint (`VCC | TTMP | EXEC |
///   tg_size`), pruning dead scratch SGPR/SCC taint via backward liveness on block edges and
///   applying IPDOM-scoped reconvergence checks to divergent branches (including waterfall-seeded
///   branches, post-sync early exits where `!can_reach_sync[b]`, and sync-free tail-continue
///   `t == h || f == h` branches inside uniform sync loops where `ipdom[b] == Some(h)`).
///
/// Returns `Some(plan)` when provably deadlock-free, or `None` to fail closed to `Partner::Spin`.
pub(super) fn cfg_compute_partner_present_safe(
    cfg: &Cfg,
    cs: &CsInterface,
    waterfall_seeds: &super::waterfall::WaterfallSeeds,
    spin: &SpinExchangeCtx<'_>,
) -> Option<ComputePartnerPlan> {
    let analysis = analyze_compute_partner_present(
        cfg,
        cs,
        waterfall_seeds,
        spin,
        x64_sync_diamond_elide_wanted(),
    )?;
    // Fail closed if the plan requires `S_CBRANCH_EXECZ` branch elision that the caller's CFG
    // emitter does not apply (`ComputePartnerPlan::Present` carries loop-break targets only).
    if !analysis.elided_execz.is_empty() {
        return None;
    }
    Some(analysis.plan)
}

/// Phase-2A extended partner-present verifier returning both [`ComputePartnerPlan`] and the set
/// of `S_CBRANCH_EXECZ` skip-diamond headers eligible for branch elision when
/// `allow_execz_elide` (`UCL_X64_SYNC_DIAMOND_ELIDE=1`) is enabled.
pub(super) fn analyze_compute_partner_present(
    cfg: &Cfg,
    cs: &CsInterface,
    waterfall_seeds: &super::waterfall::WaterfallSeeds,
    spin: &SpinExchangeCtx<'_>,
    allow_execz_elide: bool,
) -> Option<ComputePartnerAnalysis> {
    const VCC_MASK: u128 = 3 << 106;
    const TTMP_MASK: u128 = ((1u128 << 16) - 1) << 108;
    const SCC_BIT: u128 = 1 << 125;
    const EXEC_MASK: u128 = 3 << 126;

    if cfg.rpo.is_empty() || cfg.blocks.is_empty() || cfg.insts.is_empty() {
        return None;
    }
    let total_threads: u32 = cs.threads.iter().product();
    if total_threads <= 32 {
        return None;
    }
    let single_console_wave = total_threads <= 64;

    let nb = cfg.blocks.len();
    let mut rpo_pos = vec![usize::MAX; nb];
    for (i, &b) in cfg.rpo.iter().enumerate() {
        rpo_pos[b] = i;
    }

    let writes_lds = crate::gpu::recomp::emit::lds_order_wanted()
        && crate::gpu::recomp::emit::writes_lds(&cfg.insts);
    let lds_waw = crate::gpu::recomp::emit::x64_lds_mask_demand_wanted();
    let track_xlw_ssa = writes_lds && !spin.track_global_order;
    let entry = cfg.rpo[0];
    let mut invalid_xlw = vec![false; nb];
    let mut scan = compute_partner_present_xlw_and_sync(
        cfg,
        &rpo_pos,
        writes_lds,
        lds_waw,
        track_xlw_ssa,
        spin,
        &invalid_xlw,
    )?;
    if scan.exits.is_empty() {
        return None;
    }
    let can_reach_exit = compute_can_reach_exit(cfg);
    if cfg.rpo.iter().any(|&b| !can_reach_exit[b]) {
        return None;
    }
    if !scan.any_sync {
        // Zero interior `GROUP_SYNC` barriers or exchanges: no partner storage or early-exit
        // suppression needed (`Partner::Missing` preserves `compute_gate` `leave = true` + `live_exec`).
        return Some(ComputePartnerAnalysis {
            plan: ComputePartnerPlan::NoSync,
            elided_execz: BTreeSet::new(),
        });
    }
    let has_dcache_inv = scan.has_dcache_inv;
    let ipdom = compute_postdominators(cfg);
    let live_in = compute_sgpr_scc_liveness(cfg);

    let all_loops: Vec<(usize, Vec<bool>)> = cfg
        .headers
        .iter()
        .copied()
        .filter(|&h| rpo_pos[h] != usize::MAX)
        .map(|h| {
            let mut inside = vec![false; nb];
            inside[h] = true;
            let mut stack: Vec<usize> = cfg.blocks[h]
                .preds
                .iter()
                .copied()
                .filter(|&p| rpo_pos[p] != usize::MAX && rpo_pos[p] >= rpo_pos[h])
                .collect();
            while let Some(x) = stack.pop() {
                if !inside[x] && rpo_pos[x] != usize::MAX {
                    inside[x] = true;
                    stack.extend(cfg.blocks[x].preds.iter().copied());
                }
            }
            (h, inside)
        })
        .collect();

    let cond_region = |b: usize, t: usize, f: usize| -> Vec<bool> {
        let stop = ipdom[b];
        let rt = reach_stopping_at(cfg, t, stop, None);
        let rf = reach_stopping_at(cfg, f, stop, None);
        (0..nb).map(|x| rt[x] || rf[x]).collect()
    };

    let init_taint: u128 = if single_console_wave {
        TTMP_MASK
    } else {
        let mut m = VCC_MASK | TTMP_MASK | EXEC_MASK;
        if cs.tg_size {
            let tg_size_sgpr = cs.user_sgprs + cs.tgid.iter().filter(|&&b| b).count() as u32;
            if tg_size_sgpr < 106 {
                m |= 1u128 << tg_size_sgpr;
            }
        }
        m
    };

    let mut in_taint = vec![0u128; nb];
    let mut visited = vec![false; nb];
    let mut div_block = vec![false; nb];
    let mut cond_regions: Vec<Option<Vec<bool>>> = vec![None; nb];
    let mut elided_execz: BTreeSet<usize> = BTreeSet::new();
    let mut is_loop_header = vec![false; nb];
    for &(h, _) in &all_loops {
        is_loop_header[h] = true;
    }

    let step_block = |b: usize, mut taint: u128, in_div: bool| -> u128 {
        for &idx in &cfg.blocks[b].insts {
            let d = &cfg.insts[idx];
            let (mut reads, uncond_writes) = inst_sgpr_scc_rw(d);
            if d.inst.name == "V_READFIRSTLANE_B32" {
                reads |= EXEC_MASK;
            }
            let all_writes = all_scalar_writes(d, uncond_writes);
            let seed_w = waterfall_seeds.get(&d.pc).map_or(0u128, |seeds| {
                seeds.iter().fold(0u128, |m, &(sb, _)| {
                    if sb < 128 { m | (1u128 << sb) } else { m }
                })
            });
            if seed_w != 0 {
                taint |= seed_w;
            }

            if single_console_wave {
                let n = d.inst.name;
                let is_scalar = d.enc.name.starts_with("ENC_SOP") || d.enc.name.starts_with("SOP");
                let is_mask_writer = is_valu_mask_producer(d)
                    || n.starts_with("V_CMPX")
                    || (!is_scalar
                        && d.enc.name != "ENC_SMEM"
                        && d.ienc.operands.iter().any(|o| {
                            o.output && matches!(o.ty, "OPR_VCC" | "OPR_EXEC" | "OPR_SDST_EXEC")
                        }));
                if n.contains("SAVEEXEC") {
                    let sdst_all = all_writes & !(EXEC_MASK | SCC_BIT);
                    let sdst_uncond = uncond_writes & !(EXEC_MASK | SCC_BIT);
                    let old_exec_tainted = (taint & EXEC_MASK) != 0;
                    let new_exec_tainted = in_div || ((reads | EXEC_MASK) & taint) != 0;
                    if in_div || old_exec_tainted {
                        taint |= sdst_all;
                    } else {
                        taint &= !sdst_uncond;
                    }
                    if new_exec_tainted {
                        taint |= EXEC_MASK | SCC_BIT;
                    } else {
                        taint &= !(EXEC_MASK | SCC_BIT);
                    }
                } else if n == "V_READFIRSTLANE_B32" {
                    // Always exchanges across both halves under `Partner::Present`: result is
                    // identical across both halves iff `EXEC` is untainted and `!in_div`.
                    let dst_bits = field(d, "VDST")
                        .filter(|&r| r <= 127 && r != 125)
                        .map_or(0u128, |r| 1u128 << r);
                    if in_div || (taint & EXEC_MASK) != 0 {
                        taint |= all_writes | dst_bits;
                    } else {
                        taint &= !(uncond_writes | dst_bits);
                    }
                } else if n == "V_READLANE_B32" {
                    // Always exchanges across both halves under `Partner::Present`: result is
                    // identical iff scalar lane index `SRC1` is untainted and `!in_div`.
                    let dst_bits = field(d, "VDST")
                        .filter(|&r| r <= 127 && r != 125)
                        .map_or(0u128, |r| 1u128 << r);
                    let src1_scalar = field(d, "SRC1").is_some_and(|s| s < 256);
                    if in_div || !src1_scalar || (reads & taint) != 0 {
                        taint |= all_writes | dst_bits;
                    } else {
                        taint &= !(uncond_writes | dst_bits);
                    }
                } else if is_mask_writer {
                    let mask_dst = valu_mask_dst(d).unwrap_or(0);
                    let exchanged = if spin.batch_end.contains_key(&d.pc) {
                        true
                    } else if let Some(mb) = valu_mask_dst(d) {
                        mb != 0 && spin.whole_live.get(&d.pc).is_none_or(|&live| (live & mb) != 0)
                    } else {
                        false
                    };
                    if !in_div && (exchanged || n == "V_DIV_SCALE_F32") && mask_dst != 0 {
                        taint &= !(uncond_writes | mask_dst);
                    } else {
                        taint |= all_writes | mask_dst;
                    }
                } else if d.enc.name == "ENC_SMEM" && is_coherent_mem(d) {
                    // Coherent `SMEM` load exchanges Half 0's values to Half 1 in `lower_mem.rs`.
                    if !in_div
                        && !n.contains("_STORE")
                        && !n.contains("_ATOMIC")
                        && (reads & taint) == 0
                    {
                        taint &= !uncond_writes;
                    } else {
                        taint |= all_writes;
                    }
                } else if in_div || (reads & taint) != 0 || inst_always_taints_scalar(d, has_dcache_inv) {
                    taint |= all_writes;
                } else {
                    taint &= !uncond_writes;
                }
            } else {
                if in_div || (reads & taint) != 0 || inst_always_taints_scalar(d, has_dcache_inv) {
                    taint |= all_writes;
                } else {
                    taint &= !uncond_writes;
                }
                taint |= EXEC_MASK | VCC_MASK;
            }
        }
        taint
    };

    let term_is_divergent = |bn: &str, taint: u128| -> bool {
        if single_console_wave {
            match bn {
                "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => (taint & SCC_BIT) != 0,
                "S_CBRANCH_VCCZ" | "S_CBRANCH_VCCNZ" => (taint & VCC_MASK) != 0,
                "S_CBRANCH_EXECZ" | "S_CBRANCH_EXECNZ" => (taint & EXEC_MASK) != 0,
                _ => true,
            }
        } else {
            match bn {
                "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => (taint & SCC_BIT) != 0,
                _ => true,
            }
        }
    };

    let run_fixpoint = |in_taint: &mut Vec<u128>,
                        visited: &mut Vec<bool>,
                        div_block: &mut Vec<bool>,
                        cond_regions: &mut Vec<Option<Vec<bool>>>,
                        elided: &BTreeSet<usize>| {
        in_taint.fill(0);
        visited.fill(false);
        div_block.fill(false);
        visited[entry] = true;
        in_taint[entry] = init_taint;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &cfg.rpo {
                if !visited[b] {
                    continue;
                }
                let taint = step_block(b, in_taint[b], div_block[b]);
                if let Term::Cond(bi, t, f) = cfg.blocks[b].term {
                    if elided.contains(&b) {
                        // Elided `S_CBRANCH_EXECZ` jumps unconditionally to `body_entry` (`f`)
                        // without marking its skip-diamond into `div_block`.
                        let edge_taint = (taint & live_in[f])
                            | if !single_console_wave { EXEC_MASK | VCC_MASK } else { 0 };
                        if !visited[f] {
                            visited[f] = true;
                            in_taint[f] = edge_taint;
                            changed = true;
                        } else {
                            let nt = in_taint[f] | edge_taint;
                            if nt != in_taint[f] {
                                in_taint[f] = nt;
                                changed = true;
                            }
                        }
                        continue;
                    }
                    let bn = cfg.insts[bi].inst.name;
                    if term_is_divergent(bn, taint) {
                        let region = cond_regions[b].get_or_insert_with(|| cond_region(b, t, f));
                        for (x, &in_reg) in region.iter().enumerate() {
                            if in_reg && !div_block[x] {
                                div_block[x] = true;
                                changed = true;
                            }
                        }
                    }
                }
                for succ in block_succs(&cfg.blocks[b].term) {
                    let edge_taint = (taint & live_in[succ])
                        | if !single_console_wave { EXEC_MASK | VCC_MASK } else { 0 };
                    if !visited[succ] {
                        visited[succ] = true;
                        in_taint[succ] = edge_taint;
                        changed = true;
                    } else {
                        let nt = in_taint[succ] | edge_taint;
                        if nt != in_taint[succ] {
                            in_taint[succ] = nt;
                            changed = true;
                        }
                    }
                }
            }
        }
    };

    run_fixpoint(&mut in_taint, &mut visited, &mut div_block, &mut cond_regions, &elided_execz);

    if allow_execz_elide {
        for &b in &cfg.rpo {
            if !visited[b] || div_block[b] {
                continue;
            }
            if let Some((_body_entry, merge, region)) = execz_diamond_elidable(
                cfg,
                b,
                &rpo_pos,
                &ipdom,
                &live_in,
                &scan.has_sync,
                &scan.is_exit,
                &is_loop_header,
            ) {
                // Never elide an `S_CBRANCH_EXECZ` whose skip target crosses out of a containing loop.
                let crosses_loop = all_loops.iter().any(|(_, loop_body)| {
                    loop_body[b]
                        && (!loop_body[merge]
                            || region.iter().enumerate().any(|(x, &in_r)| in_r && !loop_body[x]))
                });
                if !crosses_loop {
                    elided_execz.insert(b);
                }
            }
        }
        if !elided_execz.is_empty() {
            run_fixpoint(&mut in_taint, &mut visited, &mut div_block, &mut cond_regions, &elided_execz);
        }
    }

    let mut block_end_taint = vec![0u128; nb];
    for &b in &cfg.rpo {
        if !visited[b] {
            continue;
        }
        block_end_taint[b] = step_block(b, in_taint[b], div_block[b]);
    }

    loop {
        let mut can_reach_sync = vec![false; nb];
        let mut q = VecDeque::new();
        for &b in &cfg.rpo {
            if scan.has_sync[b] {
                can_reach_sync[b] = true;
                q.push_back(b);
            }
        }
        while let Some(u) = q.pop_front() {
            for &p in &cfg.blocks[u].preds {
                if rpo_pos[p] != usize::MAX && !can_reach_sync[p] {
                    can_reach_sync[p] = true;
                    q.push_back(p);
                }
            }
        }

        let mut is_sync_loop_header = vec![false; nb];
        let mut sync_loops: Vec<(usize, Vec<bool>)> = Vec::new();
        for &(h, ref body) in &all_loops {
            if (0..nb).any(|x| body[x] && scan.has_sync[x]) {
                is_sync_loop_header[h] = true;
                sync_loops.push((h, body.clone()));
            }
        }

        for &b in &cfg.rpo {
            if !visited[b] || elided_execz.contains(&b) {
                continue;
            }
            let taint = block_end_taint[b];
            let Term::Cond(bi, t, f) = cfg.blocks[b].term else {
                continue;
            };
            let bn = cfg.insts[bi].inst.name;
            if !term_is_divergent(bn, taint) {
                continue;
            }
            let region = cond_regions[b].get_or_insert_with(|| cond_region(b, t, f));
            for &(h, ref body) in &sync_loops {
                if !body[b] {
                    continue;
                }
                if !body[t] || !body[f] {
                    return None;
                }
                if t == h || f == h {
                    let safe_tail = b != h
                        && ipdom[b] == Some(h)
                        && region.iter().enumerate().all(|(x, &in_reg)| {
                            !in_reg
                                || (body[x]
                                    && !scan.has_sync[x]
                                    && !is_sync_loop_header[x]
                                    && !scan.is_exit[x])
                        });
                    if !safe_tail {
                        return None;
                    }
                }
            }
            let succ_can_reach_sync = can_reach_sync[t] || can_reach_sync[f];
            if region.iter().enumerate().any(|(x, &in_reg)| {
                in_reg
                    && (scan.has_sync[x]
                        || is_sync_loop_header[x]
                        || (succ_can_reach_sync && scan.is_exit[x]))
            }) {
                return None;
            }
        }

        let break_targets = compute_divergent_loop_breaks(
            cfg,
            &all_loops,
            &div_block,
            &block_end_taint,
            &scan.has_sync,
            &is_sync_loop_header,
            &scan.is_exit,
            &can_reach_sync,
            &ipdom,
            &term_is_divergent,
        )?;
        // Invalidate `cur_xlw` on every `extra_break_preds` target so synthetic loop-break edges
        // inserted by `kernel.rs` cannot leak stale constant `VAR_XLW` into `brk` or downstream
        // `ENC_DS` blocks.
        if track_xlw_ssa {
            let mut invalidated_any = false;
            for &brk in break_targets.values() {
                if !invalid_xlw[brk] {
                    invalid_xlw[brk] = true;
                    if scan.xlw_in[brk].is_some() {
                        invalidated_any = true;
                    }
                }
            }
            if invalidated_any {
                scan = compute_partner_present_xlw_and_sync(
                    cfg,
                    &rpo_pos,
                    writes_lds,
                    lds_waw,
                    track_xlw_ssa,
                    spin,
                    &invalid_xlw,
                )?;
                continue;
            }
        }
        return Some(ComputePartnerAnalysis {
            plan: ComputePartnerPlan::Present(break_targets),
            elided_execz,
        });
    }
}

/// Conservative superset predicate for cross-half `Partner::Present` (`GROUP_SYNC`) exchanges in
/// DirectMesh `ms_6_6`, two-pass Mesh, and linearized Compute:
/// - Exempts `DS_NOP` and intra-half `DS_SWIZZLE_B32` (uses wave32 `WaveReadLaneAt` with no barrier).
/// - Marks `DS_BPERMUTE_B32` / `DS_PERMUTE_B32` always; other `ENC_DS` (`DS_READ*`/`DS_WRITE*`/etc.)
///   only when `writes_lds` is true (`lds_in_order` returns immediately when `!self.writes_lds`).
/// - Under `track_global_order`, marks only `is_zero_global_waitcnt(d)` (`note_global_write` on
///   global stores/atomics only sets a bit in `VAR_XLW` and never emits a sync).
fn inst_may_direct_mesh_exchange(
    d: &Decoded,
    spin: &SpinExchangeCtx<'_>,
    writes_lds: bool,
) -> bool {
    if d.enc.name == "ENC_DS" {
        return match d.inst.name {
            "DS_NOP" | "DS_SWIZZLE_B32" => false,
            "DS_BPERMUTE_B32" | "DS_PERMUTE_B32" => true,
            _ => writes_lds,
        };
    }
    if spin.track_global_order && is_zero_global_waitcnt(d) {
        return true;
    }
    inst_may_exchange_common(d, spin)
}

/// One topological item of a DirectMesh Condensation-DAG lockstep linearization plan.
#[derive(Debug, Clone)]
pub(super) enum DirectMeshDagItem {
    /// A single acyclic basic block outside any loop.
    Block {
        b: usize,
        has_sync: bool,
        always_run: bool,
    },
    /// A reducible natural loop (including any nested loops) whose body contains ZERO interior
    /// `GROUP_SYNC` points (so inactive waves can skip the entire loop via `guarded(run)`).
    Loop {
        header: usize,
        blocks: Vec<usize>,
    },
    /// A single-entry reducible natural loop whose body contains at least one interior
    /// `GROUP_SYNC` block (no nested sync-bearing loops; interior sync-free inner loops are
    /// allowed as `Loop` items inside `body_items`).
    /// - `uniform_lockstep == true`: workgroup-uniform entry & loop exit/backedge predicates
    ///   (zero TGSM coordination overhead).
    /// - `uniform_lockstep == false`: wave-divergent entry or exit, stepped in lockstep across
    ///   all waves via a shared 8-byte double-buffered TGSM flag `ucl_dm_loop_any[2]`.
    SyncLoop {
        header: usize,
        body_items: Vec<DirectMeshDagItem>,
        uniform_lockstep: bool,
    },
}

/// True when a linearized DirectMesh DAG requires the 8-byte `ucl_dm_loop_any[2]` TGSM flag.
pub(super) fn dm_linear_needs_loop_any(items: &[DirectMeshDagItem]) -> bool {
    items
        .iter()
        .any(|it| matches!(it, DirectMeshDagItem::SyncLoop { uniform_lockstep: false, .. }))
}

/// Hang-proof CFG workgroup-uniformity verifier for DirectMesh `ms_6_6` (`Partner::Present`
/// cross-half exchanges and direct `GROUP_SYNC` `S_BARRIER`).
///
/// On wave32 mesh hardware (e.g. NVIDIA Ampere `ms_6_6`), warps of a mesh workgroup do not make
/// concurrent forward progress across TGSM spin-wait loops (`Partner::Spin` / `safe_bar`); they
/// synchronize via `GroupMemoryBarrierWithGroupSync` (`GROUP_SYNC`). This verifier returns `true`
/// only when every hardware wave in the mesh workgroup is provably guaranteed to execute the exact
/// same sequence of interior `GROUP_SYNC` points (every non-elided `S_BARRIER`, and every
/// cross-half exchange when `split_wave64`), failing closed on any divergent branch, divergent
/// loop, or early exit around a sync point (with `s3` tainted at entry for per-wave `s3[27:24]`).
pub(super) fn cfg_direct_mesh_sync_uniform(
    cfg: &Cfg,
    threads: u32,
    exec_wave64: bool,
    split_wave64: bool,
    elide_s_barrier: bool,
    waterfall_seeds: &super::waterfall::WaterfallSeeds,
    spin: &SpinExchangeCtx<'_>,
) -> bool {
    cfg_direct_mesh_sync_uniform_with_breaks(
        cfg,
        threads,
        exec_wave64,
        split_wave64,
        elide_s_barrier,
        waterfall_seeds,
        spin,
    )
    .is_some()
}

/// Like [`cfg_direct_mesh_sync_uniform`], also returning `loop_break_targets` for any divergent
/// sync-free loops upstream of a sync point so `VAR_LOOP_PASSES` / divergent loop budget exits
/// never strand sibling waves at a subsequent `GROUP_SYNC`.
pub(super) fn cfg_direct_mesh_sync_uniform_with_breaks(
    cfg: &Cfg,
    threads: u32,
    exec_wave64: bool,
    split_wave64: bool,
    elide_s_barrier: bool,
    waterfall_seeds: &super::waterfall::WaterfallSeeds,
    spin: &SpinExchangeCtx<'_>,
) -> Option<BTreeMap<usize, usize>> {
    const VCC_MASK: u128 = 3 << 106;
    const TTMP_MASK: u128 = ((1u128 << 16) - 1) << 108;
    const SCC_BIT: u128 = 1 << 125;
    const EXEC_MASK: u128 = 3 << 126;
    const S3_WAVE_BIT: u128 = 1 << 3;

    if cfg.rpo.is_empty() || cfg.blocks.is_empty() || cfg.insts.is_empty() {
        return None;
    }
    let hw_lanes = if exec_wave64 && !split_wave64 { 64 } else { 32 };
    if threads <= hw_lanes {
        // Single hardware wave (`Partner::Missing`): zero inter-wave barriers inside body.
        return Some(BTreeMap::new());
    }

    let nb = cfg.blocks.len();
    let mut rpo_pos = vec![usize::MAX; nb];
    for (i, &b) in cfg.rpo.iter().enumerate() {
        rpo_pos[b] = i;
    }

    let writes_lds = crate::gpu::recomp::emit::lds_order_wanted()
        && crate::gpu::recomp::emit::writes_lds(&cfg.insts);
    let mut has_sync = vec![false; nb];
    let mut any_sync = false;
    let mut has_dcache_inv = false;
    let mut is_exit = vec![false; nb];
    let mut exits = Vec::new();
    for &b in &cfg.rpo {
        let term_idx = match cfg.blocks[b].term {
            Term::Cond(bi, _, _) => Some(bi),
            Term::End => {
                is_exit[b] = true;
                exits.push(b);
                None
            }
            Term::Jump(_) => None,
        };
        for &idx in &cfg.blocks[b].insts {
            let d = &cfg.insts[idx];
            if (!elide_s_barrier && d.inst.name == "S_BARRIER")
                || (split_wave64 && inst_may_direct_mesh_exchange(d, spin, writes_lds))
            {
                has_sync[b] = true;
                any_sync = true;
            }
            if matches!(d.inst.name, "S_DCACHE_INV" | "S_GL1_INV" | "BUFFER_GL1_INV") {
                has_dcache_inv = true;
            }
            if d.inst.name.starts_with("S_ENDPGM") {
                return None;
            }
        }
        for idx in cfg.blocks[b].insts.iter().copied().chain(term_idx) {
            let d = &cfg.insts[idx];
            let n = d.inst.name;
            if (d.inst.flags & rdna2::F_INDIRECT) != 0
                || n == "S_TRAP"
                || n == "DS_PERMUTE_B32"
                || n.starts_with("S_RFE")
                || n.starts_with("S_SETPC")
                || n.starts_with("S_SWAPPC")
                || n.starts_with("S_CALL")
            {
                return None;
            }
        }
    }
    if !any_sync {
        // Zero interior GROUP_SYNC barriers: all waves reconverge at `exit -> tail` epilogue.
        return Some(BTreeMap::new());
    }
    if exits.len() != 1 {
        return None;
    }
    let unique_exit = exits[0];

    let can_reach_exit = compute_can_reach_exit(cfg);
    if cfg.rpo.iter().any(|&b| !can_reach_exit[b]) {
        return None;
    }
    let ipdom = compute_postdominators(cfg);
    if cfg
        .rpo
        .iter()
        .any(|&b| b != unique_exit && ipdom[b].is_none())
    {
        return None;
    }

    let mut can_reach_sync = vec![false; nb];
    let mut q = VecDeque::new();
    for &b in &cfg.rpo {
        if has_sync[b] {
            can_reach_sync[b] = true;
            q.push_back(b);
        }
    }
    while let Some(u) = q.pop_front() {
        for &p in &cfg.blocks[u].preds {
            if rpo_pos[p] != usize::MAX && !can_reach_sync[p] {
                can_reach_sync[p] = true;
                q.push_back(p);
            }
        }
    }

    let all_loops: Vec<(usize, Vec<bool>)> = cfg
        .headers
        .iter()
        .copied()
        .filter(|&h| rpo_pos[h] != usize::MAX)
        .map(|h| {
            let mut inside = vec![false; nb];
            inside[h] = true;
            let mut stack: Vec<usize> = cfg.blocks[h]
                .preds
                .iter()
                .copied()
                .filter(|&p| rpo_pos[p] != usize::MAX && rpo_pos[p] >= rpo_pos[h])
                .collect();
            while let Some(x) = stack.pop() {
                if !inside[x] && rpo_pos[x] != usize::MAX {
                    inside[x] = true;
                    stack.extend(cfg.blocks[x].preds.iter().copied());
                }
            }
            (h, inside)
        })
        .collect();
    let mut is_sync_header = vec![false; nb];
    let mut sync_loops: Vec<(usize, Vec<bool>)> = Vec::new();
    for &(h, ref body) in &all_loops {
        if (0..nb).any(|x| body[x] && has_sync[x]) {
            is_sync_header[h] = true;
            sync_loops.push((h, body.clone()));
        }
    }

    let cond_region = |b: usize, t: usize, f: usize| -> Vec<bool> {
        let stop = ipdom[b];
        let rt = reach_stopping_at(cfg, t, stop, None);
        let rf = reach_stopping_at(cfg, f, stop, None);
        (0..nb).map(|x| rt[x] || rf[x]).collect()
    };

    // Initial taint at entry: VCC, TTMP, EXEC, and `s3` (`s3[27:24]` = guest wave ID).
    let init_taint: u128 = VCC_MASK | TTMP_MASK | EXEC_MASK | S3_WAVE_BIT;
    let entry = cfg.rpo[0];
    let mut in_taint = vec![0u128; nb];
    let mut in_wf_taint = vec![0u128; nb];
    let mut visited = vec![false; nb];
    let mut div_block = vec![false; nb];
    let mut cond_regions: Vec<Option<Vec<bool>>> = vec![None; nb];
    visited[entry] = true;
    in_taint[entry] = init_taint;

    let step_block = |b: usize, mut taint: u128, mut wf_taint: u128, in_div: bool| -> (u128, u128) {
        for &idx in &cfg.blocks[b].insts {
            let d = &cfg.insts[idx];
            let (reads, uncond_writes) = inst_sgpr_scc_rw(d);
            let all_writes = all_scalar_writes(d, uncond_writes);
            let seed_w = waterfall_seeds.get(&d.pc).map_or(0u128, |seeds| {
                seeds.iter().fold(0u128, |m, &(sb, _)| {
                    if sb < 128 { m | (1u128 << sb) } else { m }
                })
            });
            if seed_w != 0 {
                wf_taint |= seed_w;
                taint |= seed_w;
            }
            if in_div || (reads & wf_taint) != 0 {
                wf_taint |= all_writes;
            } else {
                wf_taint &= !uncond_writes;
            }
            if in_div || (reads & taint) != 0 || inst_always_taints_scalar(d, has_dcache_inv) {
                taint |= all_writes;
            } else {
                taint &= !uncond_writes;
            }
            taint |= EXEC_MASK | VCC_MASK;
        }
        (taint, wf_taint)
    };

    let term_is_divergent = |bn: &str, taint: u128| -> bool {
        match bn {
            "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => (taint & SCC_BIT) != 0,
            _ => true,
        }
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &cfg.rpo {
            if !visited[b] {
                continue;
            }
            let (taint, wf_taint) = step_block(b, in_taint[b], in_wf_taint[b], div_block[b]);
            if let Term::Cond(bi, t, f) = cfg.blocks[b].term {
                let bn = cfg.insts[bi].inst.name;
                if term_is_divergent(bn, taint) {
                    let region = cond_regions[b].get_or_insert_with(|| cond_region(b, t, f));
                    for (x, &in_reg) in region.iter().enumerate() {
                        if in_reg && !div_block[x] {
                            div_block[x] = true;
                            changed = true;
                        }
                    }
                }
            }
            for succ in block_succs(&cfg.blocks[b].term) {
                if !visited[succ] {
                    visited[succ] = true;
                    in_taint[succ] = taint;
                    in_wf_taint[succ] = wf_taint;
                    changed = true;
                } else {
                    let nt = in_taint[succ] | taint;
                    let nwf = in_wf_taint[succ] | wf_taint;
                    if nt != in_taint[succ] || nwf != in_wf_taint[succ] {
                        in_taint[succ] = nt;
                        in_wf_taint[succ] = nwf;
                        changed = true;
                    }
                }
            }
        }
    }

    let mut block_end_taint = vec![0u128; nb];
    for &b in &cfg.rpo {
        if !visited[b] {
            continue;
        }
        let (taint, wf_taint) = step_block(b, in_taint[b], in_wf_taint[b], div_block[b]);
        block_end_taint[b] = taint;
        let Term::Cond(bi, t, f) = cfg.blocks[b].term else {
            continue;
        };
        let bn = cfg.insts[bi].inst.name;
        if !matches!(
            bn,
            "S_CBRANCH_SCC0"
                | "S_CBRANCH_SCC1"
                | "S_CBRANCH_VCCZ"
                | "S_CBRANCH_VCCNZ"
                | "S_CBRANCH_EXECZ"
                | "S_CBRANCH_EXECNZ"
        ) {
            return None;
        }
        let wf_at_term = !waterfall_seeds.is_empty()
            && match bn {
                "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => (wf_taint & SCC_BIT) != 0,
                _ => true,
            };
        if wf_at_term && can_reach_sync[b] {
            return None;
        }
        if !term_is_divergent(bn, taint) {
            continue;
        }
        for &(h, ref body) in &sync_loops {
            if body[b] && (!body[t] || !body[f] || t == h || f == h) {
                return None;
            }
        }
        let region = cond_regions[b].get_or_insert_with(|| cond_region(b, t, f));
        if region
            .iter()
            .enumerate()
            .any(|(x, &in_reg)| in_reg && (has_sync[x] || is_sync_header[x]))
        {
            return None;
        }
    }
    compute_divergent_loop_breaks(
        cfg,
        &all_loops,
        &div_block,
        &block_end_taint,
        &has_sync,
        &is_sync_header,
        &is_exit,
        &can_reach_sync,
        &ipdom,
        &term_is_divergent,
    )
}

/// How [`plan_linearize`] handles guest `S_BARRIER` instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LinearizeBarrierMode {
    /// Fail closed (`None`) on any `S_BARRIER` (DirectMesh / two-pass Mesh with memory writes).
    Reject,
    /// Elide store-free `S_BARRIER` (`direct_mesh_elide_barrier == true`).
    Elide,
    /// Keep `S_BARRIER` as a workgroup `GROUP_SYNC` sync point (`block_has_sync[b] = true`,
    /// Compute `UCL_X64_COMPUTE_LINEARIZE`).
    Linearize,
}

/// Build a deadlock-free Condensation-DAG lockstep linearization plan for a DirectMesh `ms_6_6`
/// (or two-pass `Entry::Mesh`) shader whose cross-half `Partner::Present` exchanges fall inside
/// wave-divergent branches or single-level natural loops.
///
/// Wrapper around [`plan_linearize`] preserving DirectMesh/Mesh `s3` wave-index taint (`1 << 3`)
/// and store-present `S_BARRIER` rejection.
pub(super) fn plan_direct_mesh_linearize(
    cfg: &Cfg,
    threads: u32,
    exec_wave64: bool,
    split_wave64: bool,
    elide_s_barrier: bool,
    waterfall_seeds: &super::waterfall::WaterfallSeeds,
    spin: &SpinExchangeCtx<'_>,
) -> Option<Vec<DirectMeshDagItem>> {
    let barrier_mode = if elide_s_barrier {
        LinearizeBarrierMode::Elide
    } else {
        LinearizeBarrierMode::Reject
    };
    plan_linearize(
        cfg,
        threads,
        exec_wave64,
        split_wave64,
        barrier_mode,
        1u128 << 3,
        waterfall_seeds,
        spin,
    )
}

/// Build a deadlock-free Condensation-DAG lockstep linearization plan for a DirectMesh `ms_6_6`,
/// two-pass `Entry::Mesh`, or opt-in split-wave64 `Entry::Compute` shader whose cross-half
/// `Partner::Present` exchanges or `S_BARRIER`s fall inside wave-divergent branches or
/// single-level natural loops.
///
/// Every sync block sits at top-level (or `SyncLoop`-body) unconditional control flow in
/// topological DAG order (with per-wave `block_guard` predicating writes and guarding memory ops
/// when `!always_run`), while non-sync blocks and sync-free reducible natural loops run inside
/// `guarded(cur_blk == id)`. Single-level sync-bearing natural loops run either in zero-TGSM
/// uniform lockstep (when entry & loop exit/backedge branches are workgroup-uniform) or in
/// double-buffered 8-byte TGSM lockstep. Fails closed (`None`) on nested sync-bearing loops,
/// rejected `S_BARRIER`, irreducible loops, or indirect/trap/call/mid-block `S_ENDPGM`.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_linearize(
    cfg: &Cfg,
    threads: u32,
    exec_wave64: bool,
    split_wave64: bool,
    barrier_mode: LinearizeBarrierMode,
    extra_init_taint: u128,
    waterfall_seeds: &super::waterfall::WaterfallSeeds,
    spin: &SpinExchangeCtx<'_>,
) -> Option<Vec<DirectMeshDagItem>> {
    if cfg.rpo.is_empty() || cfg.blocks.is_empty() || cfg.insts.is_empty() {
        return None;
    }
    let hw_lanes = if exec_wave64 && !split_wave64 { 64 } else { 32 };
    if threads <= hw_lanes {
        return None;
    }

    let nb = cfg.blocks.len();
    let mut rpo_pos = vec![usize::MAX; nb];
    for (i, &b) in cfg.rpo.iter().enumerate() {
        rpo_pos[b] = i;
    }

    let writes_lds = crate::gpu::recomp::emit::lds_order_wanted()
        && crate::gpu::recomp::emit::writes_lds(&cfg.insts);
    let mut block_has_sync = vec![false; nb];
    let mut has_dcache_inv = false;
    let mut exits = Vec::new();
    for &b in &cfg.rpo {
        let term_idx = match cfg.blocks[b].term {
            Term::Cond(bi, _, _) => {
                let bn = cfg.insts[bi].inst.name;
                if !matches!(
                    bn,
                    "S_CBRANCH_SCC0"
                        | "S_CBRANCH_SCC1"
                        | "S_CBRANCH_VCCZ"
                        | "S_CBRANCH_VCCNZ"
                        | "S_CBRANCH_EXECZ"
                        | "S_CBRANCH_EXECNZ"
                ) {
                    return None;
                }
                Some(bi)
            }
            Term::Jump(_) => None,
            Term::End => {
                exits.push(b);
                None
            }
        };
        for &idx in &cfg.blocks[b].insts {
            let d = &cfg.insts[idx];
            if d.inst.name == "S_BARRIER" {
                match barrier_mode {
                    LinearizeBarrierMode::Reject => return None,
                    LinearizeBarrierMode::Elide => {}
                    LinearizeBarrierMode::Linearize => block_has_sync[b] = true,
                }
            }
            if matches!(d.inst.name, "S_DCACHE_INV" | "S_GL1_INV" | "BUFFER_GL1_INV") {
                has_dcache_inv = true;
            }
            if d.inst.name.starts_with("S_ENDPGM") {
                return None;
            }
            if split_wave64 && inst_may_direct_mesh_exchange(d, spin, writes_lds) {
                block_has_sync[b] = true;
            }
        }
        for idx in cfg.blocks[b].insts.iter().copied().chain(term_idx) {
            let d = &cfg.insts[idx];
            let n = d.inst.name;
            if (d.inst.flags & rdna2::F_INDIRECT) != 0
                || n == "S_TRAP"
                || n.starts_with("S_RFE")
                || n.starts_with("S_SETPC")
                || n.starts_with("S_SWAPPC")
                || n.starts_with("S_CALL")
            {
                return None;
            }
        }
    }

    // Group reachable natural loops into outermost single-entry loops.
    // Sync-free nested loops are permitted inside either a sync-free or sync-bearing outer loop;
    // nested sync-bearing loops fail closed (`None`).
    let mut headers: Vec<usize> = cfg
        .headers
        .iter()
        .copied()
        .filter(|&h| rpo_pos[h] != usize::MAX)
        .collect();
    headers.sort_by_key(|&h| rpo_pos[h]);

    let mut loop_owner: Vec<Option<usize>> = vec![None; nb];
    let mut loop_has_sync: Vec<bool> = vec![false; nb];
    let mut inner_loop_owner: Vec<Option<usize>> = vec![None; nb];
    let mut loop_bodies: std::collections::BTreeMap<usize, Vec<bool>> = std::collections::BTreeMap::new();
    let mut any_sync_loop = false;

    for h in headers {
        let mut inside = vec![false; nb];
        inside[h] = true;
        let mut stack: Vec<usize> = cfg.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&p| rpo_pos[p] != usize::MAX && rpo_pos[p] >= rpo_pos[h])
            .collect();
        while let Some(x) = stack.pop() {
            if !inside[x] && rpo_pos[x] != usize::MAX {
                inside[x] = true;
                stack.extend(cfg.blocks[x].preds.iter().copied());
            }
        }
        let has_sync_here = (0..nb).any(|x| inside[x] && block_has_sync[x]);
        if let Some(outer) = loop_owner[h] {
            // Nested loop: every block of this inner loop must already lie inside `outer`,
            // and nested sync-bearing loops fail closed (`None`).
            if (0..nb).any(|x| inside[x] && loop_owner[x] != Some(outer)) {
                return None;
            }
            if has_sync_here {
                return None;
            }
            if loop_has_sync[outer] {
                if let Some(outer_inner) = inner_loop_owner[h] {
                    // Doubly nested sync-free loop inside a sync-bearing outer loop:
                    // must lie completely inside `outer_inner`.
                    if (0..nb).any(|x| inside[x] && inner_loop_owner[x] != Some(outer_inner)) {
                        return None;
                    }
                } else {
                    // Top-level sync-free sub-loop inside sync-bearing loop `outer`:
                    // must be disjoint from sibling sub-loops and single-entry at `h`.
                    for x in 0..nb {
                        if !inside[x] {
                            continue;
                        }
                        if inner_loop_owner[x].is_some() {
                            return None;
                        }
                        if x != h
                            && cfg.blocks[x]
                                .preds
                                .iter()
                                .any(|&p| rpo_pos[p] != usize::MAX && !inside[p])
                        {
                            return None;
                        }
                    }
                    for x in 0..nb {
                        if inside[x] {
                            inner_loop_owner[x] = Some(h);
                        }
                    }
                }
            }
        } else {
            // Top-level loop: must be disjoint from other loops and single-entry at `h`.
            for x in 0..nb {
                if !inside[x] {
                    continue;
                }
                if loop_owner[x].is_some() {
                    return None;
                }
                if x != h
                    && cfg.blocks[x]
                        .preds
                        .iter()
                        .any(|&p| rpo_pos[p] != usize::MAX && !inside[p])
                {
                    return None;
                }
            }
            for x in 0..nb {
                if inside[x] {
                    loop_owner[x] = Some(h);
                }
            }
            loop_has_sync[h] = has_sync_here;
            if has_sync_here {
                any_sync_loop = true;
                loop_bodies.insert(h, inside);
            }
        }
    }

    // Optional Step-1 uniformity classification for `SyncLoop`s (reusing `cfg_direct_mesh_sync_uniform`'s
    // taint fixpoint): a sync-bearing loop whose header is non-divergent and whose loop exit/backedge
    // branches are all workgroup-uniform needs ZERO `ucl_dm_loop_any` TGSM coordination.
    let mut uniform_sync_headers: Vec<bool> = vec![false; nb];
    if any_sync_loop && exits.len() == 1 {
        let unique_exit = exits[0];
        let can_reach_exit = compute_can_reach_exit(cfg);
        let ipdom = compute_postdominators(cfg);
        let ipdom_ok = cfg
            .rpo
            .iter()
            .all(|&b| can_reach_exit[b] && (b == unique_exit || ipdom[b].is_some()));
        if ipdom_ok {
            let cond_region = |b: usize, t: usize, f: usize| -> Vec<bool> {
                let stop = ipdom[b];
                let rt = reach_stopping_at(cfg, t, stop, None);
                let rf = reach_stopping_at(cfg, f, stop, None);
                (0..nb).map(|x| rt[x] || rf[x]).collect()
            };
            const VCC_MASK: u128 = 3 << 106;
            const TTMP_MASK: u128 = ((1u128 << 16) - 1) << 108;
            const SCC_BIT: u128 = 1 << 125;
            const EXEC_MASK: u128 = 3 << 126;
            let init_taint: u128 = VCC_MASK | TTMP_MASK | EXEC_MASK | extra_init_taint;
            let entry = cfg.rpo[0];
            let mut in_taint = vec![0u128; nb];
            let mut in_wf_taint = vec![0u128; nb];
            let mut visited = vec![false; nb];
            let mut div_block = vec![false; nb];
            let mut cond_regions: Vec<Option<Vec<bool>>> = vec![None; nb];
            visited[entry] = true;
            in_taint[entry] = init_taint;

            let step_block = |b: usize, mut taint: u128, mut wf_taint: u128, in_div: bool| -> (u128, u128) {
                for &idx in &cfg.blocks[b].insts {
                    let d = &cfg.insts[idx];
                    let (reads, uncond_writes) = inst_sgpr_scc_rw(d);
                    let all_writes = all_scalar_writes(d, uncond_writes);
                    let seed_w = waterfall_seeds.get(&d.pc).map_or(0u128, |seeds| {
                        seeds.iter().fold(0u128, |m, &(sb, _)| {
                            if sb < 128 { m | (1u128 << sb) } else { m }
                        })
                    });
                    if seed_w != 0 {
                        wf_taint |= seed_w;
                        taint |= seed_w;
                    }
                    if in_div || (reads & wf_taint) != 0 {
                        wf_taint |= all_writes;
                    } else {
                        wf_taint &= !uncond_writes;
                    }
                    if in_div || (reads & taint) != 0 || inst_always_taints_scalar(d, has_dcache_inv) {
                        taint |= all_writes;
                    } else {
                        taint &= !uncond_writes;
                    }
                    taint |= EXEC_MASK | VCC_MASK;
                }
                (taint, wf_taint)
            };
            let term_is_divergent = |bn: &str, taint: u128| -> bool {
                match bn {
                    "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => (taint & SCC_BIT) != 0,
                    _ => true,
                }
            };

            let mut changed = true;
            while changed {
                changed = false;
                for &b in &cfg.rpo {
                    if !visited[b] {
                        continue;
                    }
                    let (taint, wf_taint) = step_block(b, in_taint[b], in_wf_taint[b], div_block[b]);
                    if let Term::Cond(bi, t, f) = cfg.blocks[b].term {
                        let bn = cfg.insts[bi].inst.name;
                        if term_is_divergent(bn, taint) {
                            let region = cond_regions[b].get_or_insert_with(|| cond_region(b, t, f));
                            for (x, &in_reg) in region.iter().enumerate() {
                                if in_reg && !div_block[x] {
                                    div_block[x] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    for succ in block_succs(&cfg.blocks[b].term) {
                        if !visited[succ] {
                            visited[succ] = true;
                            in_taint[succ] = taint;
                            in_wf_taint[succ] = wf_taint;
                            changed = true;
                        } else {
                            let nt = in_taint[succ] | taint;
                            let nwf = in_wf_taint[succ] | wf_taint;
                            if nt != in_taint[succ] || nwf != in_wf_taint[succ] {
                                in_taint[succ] = nt;
                                in_wf_taint[succ] = nwf;
                                changed = true;
                            }
                        }
                    }
                }
            }

            let mut end_taint = vec![0u128; nb];
            let mut end_wf_taint = vec![0u128; nb];
            for &b in &cfg.rpo {
                if visited[b] {
                    let (t, w) = step_block(b, in_taint[b], in_wf_taint[b], div_block[b]);
                    end_taint[b] = t;
                    end_wf_taint[b] = w;
                }
            }

            for (&h, inside) in &loop_bodies {
                if div_block[h] {
                    continue;
                }
                let mut all_exit_uniform = true;
                for &b in &cfg.rpo {
                    if !inside[b] {
                        continue;
                    }
                    let Term::Cond(bi, t, f) = cfg.blocks[b].term else {
                        continue;
                    };
                    if !inside[t] || !inside[f] || t == h || f == h {
                        let bn = cfg.insts[bi].inst.name;
                        let wf_at_term = !waterfall_seeds.is_empty()
                            && match bn {
                                "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => (end_wf_taint[b] & SCC_BIT) != 0,
                                _ => true,
                            };
                        if div_block[b] || term_is_divergent(bn, end_taint[b]) || wf_at_term {
                            all_exit_uniform = false;
                            break;
                        }
                    }
                }
                uniform_sync_headers[h] = all_exit_uniform;
            }
        }
    }

    // Build topological Condensation-DAG items in RPO order.
    let mut items: Vec<DirectMeshDagItem> = Vec::new();
    let mut item_of = vec![usize::MAX; nb];
    // Track whether any earlier DAG item can exit asymmetrically to `SENTINEL_EXIT` on budget/pass
    // exhaustion: sync-free `Loop`s emit per-wave budget exits, and a Step-2 (`!uniform_lockstep`)
    // `SyncLoop` sets `SENTINEL_EXIT` only for waves still at its header while waves that already
    // finished retain their normal successor (`kernel.rs`). Likewise an inner sync-free `Loop`
    // inside a `SyncLoop` body can time out asymmetrically on one wave. Force Step-2
    // (`uniform_lockstep = false`, double-buffered `ucl_dm_loop_any[2]`) in all of those cases so
    // every wave stays in lockstep across downstream `GROUP_SYNC` barriers.
    let mut prior_possible_asymmetric_exit = false;
    for &b in &cfg.rpo {
        match loop_owner[b] {
            None => {
                let idx = items.len();
                item_of[b] = idx;
                items.push(DirectMeshDagItem::Block {
                    b,
                    has_sync: block_has_sync[b],
                    always_run: false,
                });
                if matches!(cfg.blocks[b].term, Term::End) {
                    prior_possible_asymmetric_exit = true;
                }
            }
            Some(h) if b == h && !loop_has_sync[h] => {
                let idx = items.len();
                let blocks: Vec<usize> = cfg
                    .rpo
                    .iter()
                    .copied()
                    .filter(|&x| loop_owner[x] == Some(h))
                    .collect();
                for &x in &blocks {
                    item_of[x] = idx;
                }
                items.push(DirectMeshDagItem::Loop { header: h, blocks });
                prior_possible_asymmetric_exit = true;
            }
            Some(h) if b == h && loop_has_sync[h] => {
                let idx = items.len();
                let loop_blocks: Vec<usize> = cfg
                    .rpo
                    .iter()
                    .copied()
                    .filter(|&x| loop_owner[x] == Some(h))
                    .collect();
                for &x in &loop_blocks {
                    item_of[x] = idx;
                }
                // Build interior Condensation-DAG of `h`'s body (blocks + sync-free inner loops).
                let mut body_items: Vec<DirectMeshDagItem> = Vec::new();
                let mut inner_item_of = vec![usize::MAX; nb];
                for &x in &loop_blocks {
                    match inner_loop_owner[x] {
                        None => {
                            let iidx = body_items.len();
                            inner_item_of[x] = iidx;
                            body_items.push(DirectMeshDagItem::Block {
                                b: x,
                                has_sync: block_has_sync[x],
                                always_run: false,
                            });
                        }
                        Some(ih) if x == ih => {
                            let iidx = body_items.len();
                            let iblocks: Vec<usize> = loop_blocks
                                .iter()
                                .copied()
                                .filter(|&y| inner_loop_owner[y] == Some(ih))
                                .collect();
                            for &y in &iblocks {
                                inner_item_of[y] = iidx;
                            }
                            body_items.push(DirectMeshDagItem::Loop {
                                header: ih,
                                blocks: iblocks,
                            });
                        }
                        Some(_) => {}
                    }
                }
                // Verify strict forward DAG invariant inside `body_items` (allowing backedges `v == h`
                // and loop exits `loop_owner[v] != Some(h)`).
                for (iidx, bitem) in body_items.iter().enumerate() {
                    let check_inner = |u: usize, allow_self: bool| -> bool {
                        for v in block_succs(&cfg.blocks[u].term) {
                            if loop_owner[v] != Some(h) {
                                // Loop exit: validated by outer DAG check below.
                                continue;
                            }
                            if v == h {
                                // Backedge to outer `SyncLoop` header `h`.
                                continue;
                            }
                            let dst = inner_item_of[v];
                            if dst == usize::MAX {
                                return false;
                            }
                            if dst == iidx {
                                if !allow_self {
                                    return false;
                                }
                            } else if dst < iidx {
                                return false;
                            } else if let DirectMeshDagItem::Loop { header: ih, .. } = body_items[dst] {
                                if v != ih {
                                    return false;
                                }
                            }
                        }
                        true
                    };
                    match bitem {
                        DirectMeshDagItem::Block { b: u, .. } => {
                            if !check_inner(*u, false) {
                                return None;
                            }
                        }
                        DirectMeshDagItem::Loop { blocks: iblocks, .. } => {
                            for &u in iblocks.iter() {
                                if !check_inner(u, true) {
                                    return None;
                                }
                            }
                        }
                        DirectMeshDagItem::SyncLoop { .. } => return None,
                    }
                }
                let has_inner_loop = body_items
                    .iter()
                    .any(|bi| matches!(bi, DirectMeshDagItem::Loop { .. }));
                let has_inner_end = loop_blocks
                    .iter()
                    .any(|&x| matches!(cfg.blocks[x].term, Term::End));
                let uniform_lockstep = uniform_sync_headers[h]
                    && !prior_possible_asymmetric_exit
                    && !has_inner_loop
                    && !has_inner_end;
                if !uniform_lockstep {
                    prior_possible_asymmetric_exit = true;
                }
                items.push(DirectMeshDagItem::SyncLoop {
                    header: h,
                    body_items,
                    uniform_lockstep,
                });
            }
            Some(_) => {}
        }
    }

    // Verify strict forward DAG invariant (every cross-item edge goes to a strictly later item,
    // and any edge entering a loop targets its unique header).
    for (idx, item) in items.iter().enumerate() {
        let check_block = |u: usize, allow_self: bool| -> bool {
            for v in block_succs(&cfg.blocks[u].term) {
                let dst = item_of[v];
                if dst == usize::MAX {
                    return false;
                }
                if dst == idx {
                    if !allow_self {
                        return false;
                    }
                } else if dst < idx {
                    return false;
                } else if let DirectMeshDagItem::Loop { header, .. }
                | DirectMeshDagItem::SyncLoop { header, .. } = items[dst]
                {
                    if v != header {
                        return false;
                    }
                }
            }
            true
        };
        match item {
            DirectMeshDagItem::Block { b, .. } => {
                if !check_block(*b, false) {
                    return None;
                }
            }
            DirectMeshDagItem::Loop { blocks, .. } => {
                for &u in blocks.iter() {
                    if !check_block(u, true) {
                        return None;
                    }
                }
            }
            DirectMeshDagItem::SyncLoop { body_items, .. } => {
                for bi in body_items {
                    match bi {
                        DirectMeshDagItem::Block { b: u, .. } => {
                            if !check_block(*u, true) {
                                return None;
                            }
                        }
                        DirectMeshDagItem::Loop { blocks, .. } => {
                            for &u in blocks.iter() {
                                if !check_block(u, true) {
                                    return None;
                                }
                            }
                        }
                        DirectMeshDagItem::SyncLoop { .. } => return None,
                    }
                }
            }
        }
    }

    // Mark post-dominating cut-vertex blocks (`always_run = true`) so uniform backbone blocks
    // pay zero `cur_blk == b` or `block_guard` select overhead.
    let mut max_fwd = 0usize;
    let mut can_exit_early = false;
    for (idx, item) in items.iter_mut().enumerate() {
        if let DirectMeshDagItem::Block { always_run, .. } = item {
            if idx == 0 || (!can_exit_early && max_fwd == idx) {
                *always_run = true;
            }
        }
        match item {
            DirectMeshDagItem::Block { b, .. } => {
                if matches!(cfg.blocks[*b].term, Term::End) {
                    can_exit_early = true;
                }
                for v in block_succs(&cfg.blocks[*b].term) {
                    let dst = item_of[v];
                    if dst != idx {
                        max_fwd = max_fwd.max(dst);
                    }
                }
            }
            DirectMeshDagItem::Loop { blocks, .. } => {
                // Loop budget / pass guard can early-exit a loop to `u32::MAX`.
                can_exit_early = true;
                for &u in blocks.iter() {
                    for v in block_succs(&cfg.blocks[u].term) {
                        let dst = item_of[v];
                        if dst != idx {
                            max_fwd = max_fwd.max(dst);
                        }
                    }
                }
            }
            DirectMeshDagItem::SyncLoop { body_items, .. } => {
                // SyncLoop iteration cap can early-exit to `u32::MAX`.
                can_exit_early = true;
                for bi in body_items.iter() {
                    match bi {
                        DirectMeshDagItem::Block { b: u, .. } => {
                            for v in block_succs(&cfg.blocks[*u].term) {
                                let dst = item_of[v];
                                if dst != idx {
                                    max_fwd = max_fwd.max(dst);
                                }
                            }
                        }
                        DirectMeshDagItem::Loop { blocks, .. } => {
                            for &u in blocks.iter() {
                                for v in block_succs(&cfg.blocks[u].term) {
                                    let dst = item_of[v];
                                    if dst != idx {
                                        max_fwd = max_fwd.max(dst);
                                    }
                                }
                            }
                        }
                        DirectMeshDagItem::SyncLoop { .. } => {}
                    }
                }
            }
        }
    }

    // Phase-2A opt-in (`UCL_X64_SYNC_DIAMOND_ELIDE=1`, default OFF): promote a top-level
    // single-block `S_CBRANCH_EXECZ` sync-diamond immediately following an `always_run` block to
    // `always_run = true` so `emit_dm_dag_items` skips `cur_blk == body` / `block_guard` selects.
    if x64_sync_diamond_elide_wanted() && exits.len() == 1 {
        let can_reach_exit = compute_can_reach_exit(cfg);
        if cfg.rpo.iter().all(|&b| can_reach_exit[b]) {
            let ipdom = compute_postdominators(cfg);
            let live_in = compute_sgpr_scc_liveness(cfg);
            let is_exit_blk: Vec<bool> = (0..nb)
                .map(|b| matches!(cfg.blocks[b].term, Term::End))
                .collect();
            let is_hdr_blk: Vec<bool> = (0..nb).map(|b| cfg.headers.contains(&b)).collect();
            for idx in 0..items.len().saturating_sub(1) {
                let (pred_b, body_b) = match (&items[idx], &items[idx + 1]) {
                    (
                        DirectMeshDagItem::Block { b, always_run: true, .. },
                        DirectMeshDagItem::Block { b: body, has_sync: true, always_run: false },
                    ) => (*b, *body),
                    _ => continue,
                };
                if cfg.blocks[body_b].preds.len() != 1 || cfg.blocks[body_b].preds[0] != pred_b {
                    continue;
                }
                let Term::Cond(_, merge, f) = cfg.blocks[pred_b].term else {
                    continue;
                };
                if f != body_b || !matches!(cfg.blocks[body_b].term, Term::Jump(m) if m == merge) {
                    continue;
                }
                if let Some((body_entry, m, _)) = execz_diamond_elidable(
                    cfg,
                    pred_b,
                    &rpo_pos,
                    &ipdom,
                    &live_in,
                    &block_has_sync,
                    &is_exit_blk,
                    &is_hdr_blk,
                ) {
                    if body_entry == body_b && m == merge {
                        if let DirectMeshDagItem::Block { always_run, .. } = &mut items[idx + 1] {
                            *always_run = true;
                        }
                    }
                }
            }
        }
    }

    // Phase-2B soundness guard: reject `S_SETREG*` and non-NOP `S_SENDMSG` inside any
    // non-`always_run` `has_sync` block (and any `has_sync` block inside a `SyncLoop`, where
    // `emit_dm_dag_items` sets `force_guarded = true`) because `block_guard` does not predicate
    // scalar hardware-register or message side effects.
    let has_unsafe_guarded_sync_op = |b: usize| -> bool {
        cfg.blocks[b].insts.iter().any(|&idx| {
            let d = &cfg.insts[idx];
            let n = d.inst.name;
            if n.starts_with("S_SETREG") {
                return true;
            }
            if n == "S_SENDMSG" {
                let msg = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) & 0xF;
                return match barrier_mode {
                    LinearizeBarrierMode::Linearize => msg != 0,
                    LinearizeBarrierMode::Reject | LinearizeBarrierMode::Elide => !matches!(msg, 0 | 9),
                };
            }
            n.starts_with("S_SENDMSG")
        })
    };
    for item in &items {
        match item {
            DirectMeshDagItem::Block { b, has_sync: true, always_run: false } => {
                if has_unsafe_guarded_sync_op(*b) {
                    return None;
                }
            }
            DirectMeshDagItem::SyncLoop { body_items, .. } => {
                for bi in body_items {
                    if let DirectMeshDagItem::Block { b, has_sync: true, .. } = bi {
                        if has_unsafe_guarded_sync_op(*b) {
                            return None;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    Some(items)
}

#[cfg(test)]
mod ps_ballot_tests {
    #![cfg(feature = "t-dxil")]
    use super::super::kernel::{self, KernelOptions};
    use super::super::validate;
    use crate::gpu::dxbc::SigElement;
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::{dxc, runner, PsInterface};

    const V: u64 = 256;

    fn el(name: &str, index: u32, sv: u32, ct: u32, reg: u32, mask: u8) -> SigElement {
        SigElement { name: name.into(), index, system_value: sv, component_type: ct, register: reg, mask, rw_mask: mask, stream: 0 }
    }

    fn ps_interface() -> PsInterface {
        PsInterface { inputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF)], outputs: vec![el("SV_Target", 0, 64, 3, 0, 0xF)], input_ena: 0x302, attrs: None }
    }

    /// Pixel shader exercising `s_wqm`, `v_cndmask` + DPP `ddx`, `s_and_saveexec` + DPP `ddy`,
    /// and a waterfall loop over `v_readfirstlane` of `pos.x` (parity with
    /// `recomp::tests::helper_lane_masks_ps`).
    fn helper_lane_masks_ps_code(wave64: bool, ds_swizzle: bool) -> Vec<u8> {
        let (mov, wqm, and_save, xor) = if wave64 {
            ("S_MOV_B64", "S_WQM_B64", "S_AND_SAVEEXEC_B64", "S_XOR_B64")
        } else {
            ("S_MOV_B32", "S_WQM_B32", "S_AND_SAVEEXEC_B32", "S_XOR_B32")
        };
        let sop1 = |n: &'static str, d: u64, s: u64| (n, "ENC_SOP1", vec![("SDST", d), ("SSRC0", s)], None);
        type Inst = (&'static str, &'static str, Vec<(&'static str, u64)>, Option<u32>);
        let shuffle = |dst, src, perm| {
            if ds_swizzle {
                ("DS_SWIZZLE_B32", "ENC_DS", vec![("VDST", dst), ("ADDR", src), ("OFFSET0", perm), ("OFFSET1", 0x80)], None)
            } else {
                ("V_MOV_B32", "VOP1_VOP_DPP16", vec![("VDST", dst), ("SRC0", 0xFA), ("VSRC0", src), ("DPP_CTRL", perm), ("ROW_MASK", 0xF), ("BANK_MASK", 0xF)], None)
            }
        };
        let head: Vec<Inst> = vec![
            sop1(mov, 20, 126),
            sop1(wqm, 126, 126),
            ("V_CMP_LT_F32", "ENC_VOPC", vec![("SRC0", 128), ("VSRC1", 2)], None),
            ("V_CNDMASK_B32", "ENC_VOP2", vec![("VDST", 4), ("SRC0", 128), ("VSRC1", 2)], None),
            shuffle(5, 4, 0xB1),
            ("V_SUB_F32", "ENC_VOP2", vec![("VDST", 6), ("SRC0", V + 5), ("VSRC1", 4)], None),
            ("V_CMP_LT_F32", "ENC_VOPC", vec![("SRC0", 128), ("VSRC1", 3)], None),
            sop1(and_save, 22, 106),
            ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 7), ("SRC0", V + 3)], None),
            sop1(mov, 126, 22),
            shuffle(8, 7, 0x4E),
            ("V_SUB_F32", "ENC_VOP2", vec![("VDST", 9), ("SRC0", V + 8), ("VSRC1", 7)], None),
            ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 8), ("SSRC0", 128)], None),
            sop1(mov, 24, 126),
        ];
        let body: Vec<Inst> = vec![
            ("V_READFIRSTLANE_B32", "ENC_VOP1", vec![("VDST", 4), ("SRC0", V + 2)], None),
            ("V_CMP_EQ_F32", "ENC_VOPC", vec![("SRC0", 4), ("VSRC1", 2)], None),
            sop1(and_save, 26, 106),
            ("S_ADD_U32", "ENC_SOP2", vec![("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None),
            (xor, "ENC_SOP2", vec![("SDST", 126), ("SSRC0", 26), ("SSRC1", 126)], None),
        ];
        let tail: Vec<Inst> = vec![
            sop1(mov, 126, 24),
            ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 10), ("SRC0", 8)], None),
            ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 11), ("SRC0", 242)], None),
            sop1(mov, 126, 20),
            ("EXP", "ENC_EXP", vec![("TGT", 0), ("EN", 0xF), ("VSRC0", 6), ("VSRC1", 9), ("VSRC2", 10), ("VSRC3", 11), ("DONE", 1), ("VM", 1)], None),
        ];
        let enc = |l: &[Inst]| -> Vec<u8> { l.iter().flat_map(|(n, e, f, x)| encode(n, e, f, *x).unwrap_or_else(|err| panic!("{n}: {err}"))).collect() };
        let body_code = enc(&body);
        let back = (-((body_code.len() as i64 + 4) / 4)) as u16 as u64;
        let mut ps_code = enc(&head);
        ps_code.extend(&body_code);
        ps_code.extend(encode("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", back)], None).unwrap());
        ps_code.extend(enc(&tail));
        ps_code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        ps_code
    }

    #[test]
    fn direct_ps_ballot_uses_quad_ops_and_keeps_entry_exec_live_only() {
        let psi = ps_interface();
        for wave64 in [false, true] {
            let opt = KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_pixel(&helper_lane_masks_ps_code(wave64, false), opt, &psi).expect("translate PS");
            validate::validate(&k.dxil).expect("validate PS");
            let dis = validate::disassemble(&k.dxil).expect("disassemble PS");
            // #134: VOPC masks quad-read the VGPR operands (`quadReadLaneAt`), never the
            // compare predicate (`quadOp`), avoiding AMD RDNA2/3/4 amdxc64 PSO crashes.
            assert!(dis.contains("dx.op.quadReadLaneAt.i32"), "wave64 {wave64}: PS VOPC must quad-read VGPR operands via quadReadLaneAt:\n{dis}");
            assert!(!dis.contains("dx.op.quadOp"), "wave64 {wave64}: PS VOPC must not emit quadOp on compare results (#134):\n{dis}");
            // NVIDIA helper lanes get a different WaveActiveBitOr result than live lanes
            // (`recomp/emit.rs:6962`), so `ballot_ps_quad` must use 4x WaveActiveBallot.
            assert!(!dis.contains("dx.op.waveActiveBit"), "wave64 {wave64}: PS ballot_ps_quad must not use WaveActiveBitOr:\n{dis}");
            assert!(dis.matches("dx.op.waveActiveBallot").count() >= 5, "wave64 {wave64}: PS ballot_ps_quad must emit 4 quad-member ballots:\n{dis}");
            assert!(dis.matches("286331153").count() >= 9, "wave64 {wave64}: PS ballot_ps_quad must spread nibble bits with 0x11111111:\n{dis}");
            assert!(
                dis.lines().filter(|l| l.contains("extractvalue %dx.types.fouri32") && l.trim_end().ends_with(", 1")).count() >= 4,
                "wave64 {wave64}: PS ballot_ps_quad must spread the high ballot word (wave64 / wave32-in-64 gfx_half):\n{dis}"
            );

            // Standalone VOPC with no DPP / readfirstlane (so `rla` is never called), whose
            // mask only `v_cndmask` reads: the lane's own bit (`recomp::ps_masks`), no quad ops.
            let mut vopc_only = Vec::new();
            vopc_only.extend(encode(if wave64 { "S_WQM_B64" } else { "S_WQM_B32" }, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None).unwrap());
            vopc_only.extend(encode("V_CMP_LT_F32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 2)], None).unwrap());
            vopc_only.extend(encode("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 128), ("VSRC1", 2)], None).unwrap());
            vopc_only.extend(encode("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None).unwrap());
            vopc_only.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
            let kv = kernel::translate_pixel(&vopc_only, opt, &psi).expect("translate VOPC-only PS");
            validate::validate(&kv.dxil).expect("validate VOPC-only PS");
            let vdis = validate::disassemble(&kv.dxil).expect("disassemble VOPC-only PS");
            assert_eq!(vdis.matches("call i32 @dx.op.quadReadLaneAt.i32(").count(), 0, "wave64 {wave64}: V_CMP_LT_F32(0, v2) read only by v_cndmask needs no quad reads:\n{vdis}");
            assert!(!vdis.contains("dx.op.quadOp"), "wave64 {wave64}: VOPC-only PS must not emit quadOp:\n{vdis}");

            // Entry EXEC alone (no post-entry ballot) must stay live-lanes-only (no quad reads).
            let mut trivial = Vec::new();
            trivial.extend(encode("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None).unwrap());
            trivial.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
            let kt = kernel::translate_pixel(&trivial, opt, &psi).expect("translate trivial PS");
            validate::validate(&kt.dxil).expect("validate trivial PS");
            let tdis = validate::disassemble(&kt.dxil).expect("disassemble trivial PS");
            assert!(
                !tdis.contains("dx.op.quadOp") && !tdis.contains("dx.op.quadReadLaneAt"),
                "wave64 {wave64}: entry EXEC ballot must stay live-lanes-only:\n{tdis}"
            );
        }
    }

    #[test]
    fn direct_ps_constant_false_ballot_skips_quad_ops() {
        let psi = ps_interface();
        let mut code = Vec::new();
        code.extend(encode("S_WQM_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None).unwrap());
        code.extend(encode("V_CMP_F_F32", "ENC_VOPC", &[("SRC0", V + 2), ("VSRC1", 3)], None).unwrap());
        code.extend(encode("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 128), ("VSRC1", 2)], None).unwrap());
        code.extend(encode("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None).unwrap());
        code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let k = kernel::translate_pixel(&code, KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("translate false-cmp PS");
        validate::validate(&k.dxil).expect("validate false-cmp PS");
        let dis = validate::disassemble(&k.dxil).expect("disassemble false-cmp PS");
        assert!(
            !dis.contains("dx.op.quadOp") && !dis.contains("dx.op.quadReadLaneAt"),
            "constant-false PS ballot should short-circuit to 0:\n{dis}"
        );
    }

    #[test]
    fn direct_ps_non_vopc_carry_ballot_uses_quad_op() {
        let psi = ps_interface();
        // When the whole-wave `vcc` carry mask is consumed (`v_mov_b32 v5, vcc_lo`), the
        // non-VOPC PS carry ballot must stay live and preserve helper lanes via `quadOp` + 4x
        // `WaveActiveBallot`.
        let mut live_code = Vec::new();
        live_code.extend(encode("S_WQM_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None).unwrap());
        live_code.extend(encode("V_ADD_CO_U32", "VOP3_SDST_ENC", &[("VDST", 4), ("SDST", 106), ("SRC0", V + 2), ("SRC1", V + 3)], None).unwrap());
        live_code.extend(encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 106)], None).unwrap());
        live_code.extend(encode("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 5), ("VSRC1", 4), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None).unwrap());
        live_code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let k = kernel::translate_pixel(&live_code, KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("translate carry PS");
        validate::validate(&k.dxil).expect("validate carry PS");
        let dis = validate::disassemble(&k.dxil).expect("disassemble carry PS");
        assert!(dis.contains("dx.op.quadOp.i32"), "non-VOPC PS carry ballot must preserve helper lanes via quadOp:\n{dis}");
        assert!(!dis.contains("dx.op.waveActiveBit"), "non-VOPC PS carry ballot must not use WaveActiveBitOr:\n{dis}");
        assert!(dis.matches("dx.op.waveActiveBallot").count() >= 5, "non-VOPC PS carry ballot must use 4 quad-member ballots:\n{dis}");

        // When `vcc` is only read by `v_cndmask_b32` (own lane bit via `Lw::own_bits`), the
        // unused whole-wave carry ballot and its `quadOp` operands are eliminated by DCE.
        let mut local_code = Vec::new();
        local_code.extend(encode("S_WQM_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None).unwrap());
        local_code.extend(encode("V_ADD_CO_U32", "VOP3_SDST_ENC", &[("VDST", 4), ("SDST", 106), ("SRC0", V + 2), ("SRC1", V + 3)], None).unwrap());
        local_code.extend(encode("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 128), ("VSRC1", 4)], None).unwrap());
        local_code.extend(encode("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 5), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None).unwrap());
        local_code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let kl = kernel::translate_pixel(&local_code, KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("translate local carry PS");
        validate::validate(&kl.dxil).expect("validate local carry PS");
        let ldis = validate::disassemble(&kl.dxil).expect("disassemble local carry PS");
        assert!(!ldis.contains("dx.op.quadOp.i32"), "unused PS carry ballot quadOp should be eliminated by DCE:\n{ldis}");
        assert_eq!(
            ldis.matches("call %dx.types.fouri32 @dx.op.waveActiveBallot(").count(),
            0,
            "entry EXEC ballot and carry ballot should both be eliminated when s_wqm and carry mask are local-only:\n{ldis}"
        );
        assert!(
            !ldis.contains("dx.op.discard"),
            "s_wqm on entry EXEC must not leave a phantom discard:\n{ldis}"
        );
    }

    /// A counted loop whose body never modifies `EXEC` must seed `EXEC` from its preheader
    /// rather than creating an incomplete loop-header phi, preserving `Lw::own_bits` through
    /// `s_wqm` + loop body + post-loop `s_and` and eliminating dead `waveActiveBallot` /
    /// `waveGetLaneIndex` calls.
    #[test]
    fn direct_ps_exec_invariant_loop_preserves_wqm_own_bits() {
        let psi = ps_interface();
        for wave64 in [false, true] {
            let (mov, wqm, and) = if wave64 {
                ("S_MOV_B64", "S_WQM_B64", "S_AND_B64")
            } else {
                ("S_MOV_B32", "S_WQM_B32", "S_AND_B32")
            };
            let mut head = Vec::new();
            head.extend(encode(mov, "ENC_SOP1", &[("SDST", 20), ("SSRC0", 126)], None).unwrap());
            head.extend(encode(wqm, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None).unwrap());
            head.extend(encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)], None).unwrap());
            head.extend(encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 128)], None).unwrap());
            let mut body = Vec::new();
            body.extend(encode("V_ADD_F32", "ENC_VOP2", &[("VDST", 4), ("SRC0", V + 4), ("VSRC1", 2)], None).unwrap());
            body.extend(encode("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None).unwrap());
            body.extend(encode("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 136)], None).unwrap());
            let back = (-((body.len() as i64 + 4) / 4)) as u16 as u64;
            let mut code = head;
            code.extend(&body);
            code.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back)], None).unwrap());
            code.extend(encode(and, "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 20)], None).unwrap());
            code.extend(encode("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 2), ("VSRC2", 3), ("VSRC3", 2), ("DONE", 1), ("VM", 1)], None).unwrap());
            code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

            let k = kernel::translate_pixel(&code, KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("translate exec-invariant loop PS");
            validate::validate(&k.dxil).expect("validate exec-invariant loop PS");
            let dis = validate::disassemble(&k.dxil).expect("disassemble exec-invariant loop PS");
            assert!(
                !dis.contains("dx.op.waveActiveBallot"),
                "wave64={wave64}: exec-invariant loop must eliminate dead waveActiveBallot:\n{dis}"
            );
            assert!(
                !dis.contains("dx.op.waveGetLaneIndex"),
                "wave64={wave64}: exec-invariant loop must eliminate dead waveGetLaneIndex:\n{dis}"
            );
            assert!(
                !dis.contains("65536"),
                "wave64={wave64}: constant-bounded 8-trip loop must elide 65536 watchdog:\n{dis}"
            );
            assert!(
                !dis.contains("dx.op.discard"),
                "wave64={wave64}: elided watchdog must remove phantom discard:\n{dis}"
            );
        }
    }

    /// This lane's bit of a mask made from its own predicate is that predicate (`Lw::own_bits`),
    /// also through `s_and_saveexec` (an `and` of such masks): the masked `v_mov` tests no mask
    /// word, so no shift of one by the lane index is left in the DXIL.
    #[test]
    fn direct_lane_bits_of_own_masks_skip_the_mask_word() {
        let psi = ps_interface();
        for wave64 in [false, true] {
            let (saveexec, or) = if wave64 { ("S_AND_SAVEEXEC_B64", "S_OR_B64") } else { ("S_AND_SAVEEXEC_B32", "S_OR_B32") };
            let mut code = Vec::new();
            code.extend(encode("V_CMP_LT_F32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 2)], None).unwrap());
            code.extend(encode(saveexec, "ENC_SOP1", &[("SDST", 0), ("SSRC0", 106)], None).unwrap());
            code.extend(encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 242)], None).unwrap());
            code.extend(encode(or, "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 0)], None).unwrap());
            code.extend(encode("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None).unwrap());
            code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
            let k = kernel::translate_pixel(&code, KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("translate own-mask PS");
            validate::validate(&k.dxil).expect("validate own-mask PS");
            let dis = validate::disassemble(&k.dxil).expect("disassemble own-mask PS");
            let sel = dis.lines()
                .find(|l| l.contains("select i1 ") && l.contains("1065353216"))
                .unwrap_or_else(|| panic!("wave64 {wave64}: the masked v_mov keeps its lane guard:\n{dis}"));
            let cond = sel.split("select i1 ").nth(1).unwrap().split(',').next().unwrap().trim();
            let def = dis.lines().find(|l| l.trim_start().starts_with(&format!("{cond} ="))).unwrap_or("");
            assert!(
                !def.contains("icmp ne"),
                "wave64 {wave64}: lane bits of own-predicate masks must not test the mask word (select cond {def}):\n{dis}"
            );
        }
    }

    #[test]
    fn gpu_direct_ps_masks_hold_helper_lanes_on_triangle_edges() {
        match (runner::adapter(), runner::wave64_programs_supported(), dxc::location()) {
            (Ok(_), Ok(true), Ok(_)) => {}
            (a, w, d) => {
                runner::skip_test(if a.is_err() || w.is_err() {
                    "no GPU"
                } else if d.is_err() {
                    "no DXC"
                } else {
                    "no wave64"
                });
                return;
            }
        }
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;
        let vs = dxc::compile("float4 main(float2 p : POSITION) : SV_Position { return float4(p, 0.5, 1.0); }\n", "main", "vs_6_6", &[]).unwrap();
        let psi = ps_interface();
        let quad = [-1.0f32, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
        let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
        let size = 32usize;
        for (wave64, ds_swizzle) in [(false, false), (false, true), (true, false), (true, true)] {
            let opt = KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 };
            let ps = kernel::translate_pixel(&helper_lane_masks_ps_code(wave64, ds_swizzle), opt, &psi).expect("translate PS");
            let px = runner::draw(&vs, &ps.dxil, &layout, &quad, 8, &[], &[], size as u32, [9.0; 4]).unwrap();
            let lanes = if wave64 { 64.0 } else { 32.0 };
            let bad: Vec<(usize, usize, [f32; 4])> = (0..size * size)
                .filter(|&i| {
                    let p = px[i];
                    p[0].abs() != 1.0 || p[1].abs() != 1.0 || !(1.0..=lanes).contains(&p[2]) || p[3] != 1.0
                })
                .map(|i| (i % size, i / size, px[i]))
                .collect();
            let count = |k: usize, ok: &dyn Fn(f32) -> bool| px.iter().filter(|p| !ok(p[k])).count();
            let (dx, dy, it) = (count(0, &|v| v.abs() == 1.0), count(1, &|v| v.abs() == 1.0), count(2, &|v| (1.0..=lanes).contains(&v)));
            assert!(
                bad.is_empty(),
                "wave64 {wave64}, ds_swizzle {ds_swizzle}: {} pixels wrong (ddx {dx}, ddy {dy}, loop {it}), first {:?}",
                bad.len(),
                &bad[..bad.len().min(6)]
            );
        }
    }

    /// On NVIDIA GPUs (Ampere / Blackwell), `WaveActiveBitOr` returns a different value in
    /// pixel-shader helper lanes than in live lanes (`recomp/emit.rs:6962`). A waterfall loop
    /// using `WaveActiveBitOr` inside `ballot_ps_quad` leaves helper lanes with stale `EXEC`
    /// bits so they spin to `LOOP_BUDGET` and jump to `ret void` without reaching the tail,
    /// while live lanes exit normally. Read the neighbor's post-waterfall iteration count via
    /// DPP quad permutations across both diagonals (covering all 4 quad members as helpers).
    #[test]
    fn gpu_direct_ps_waterfall_helper_lanes_exit_with_live_lanes() {
        match (runner::adapter(), runner::wave64_programs_supported(), dxc::location()) {
            (Ok(_), Ok(true), Ok(_)) => {}
            (a, w, d) => {
                runner::skip_test(if a.is_err() || w.is_err() {
                    "no GPU"
                } else if d.is_err() {
                    "no DXC"
                } else {
                    "no wave64"
                });
                return;
            }
        }
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;
        let vs = dxc::compile("float4 main(float2 p : POSITION) : SV_Position { return float4(p, 0.5, 1.0); }\n", "main", "vs_6_6", &[]).unwrap();
        let psi = ps_interface();
        let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
        let size = 32usize;
        let x1 = -1.0f32 + 2.0 / size as f32;
        // Two diagonals cover all 4 quad members as helper lanes; `vert` starts at x=1 so
        // the x=0..1 edge quads have ONLY column 1 (members 1 and 3) live, exercising `>> 1`.
        let quads: [(&str, [f32; 12], usize); 3] = [
            ("diag", [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0], 0),
            ("anti", [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0], 0),
            ("vert", [x1, -1.0, 1.0, -1.0, x1, 1.0, 1.0, -1.0, 1.0, 1.0, x1, 1.0], 1),
        ];
        for wave64 in [false, true] {
            let (mov, wqm, and_save, xor) = if wave64 {
                ("S_MOV_B64", "S_WQM_B64", "S_AND_SAVEEXEC_B64", "S_XOR_B64")
            } else {
                ("S_MOV_B32", "S_WQM_B32", "S_AND_SAVEEXEC_B32", "S_XOR_B32")
            };
            let sop1 = |n: &'static str, d: u64, s: u64| encode(n, "ENC_SOP1", &[("SDST", d), ("SSRC0", s)], None).unwrap();
            let head = [
                sop1(mov, 20, 126),
                sop1(wqm, 126, 126),
                encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)], None).unwrap(),
                encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 128)], None).unwrap(),
                encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 128)], None).unwrap(),
                sop1(mov, 24, 126),
            ].concat();
            let body = [
                encode("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 2)], None).unwrap(),
                encode("V_CMP_EQ_F32", "ENC_VOPC", &[("SRC0", 4), ("VSRC1", 2)], None).unwrap(),
                sop1(and_save, 26, 106),
                encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 4)], None).unwrap(),
                encode("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None).unwrap(),
                encode(xor, "ENC_SOP2", &[("SDST", 126), ("SSRC0", 26), ("SSRC1", 126)], None).unwrap(),
            ].concat();
            let back = (-((body.len() as i64 + 4) / 4)) as u16 as u64;
            let tail = [
                sop1(mov, 126, 24),
                encode("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 8)], None).unwrap(),
                encode("V_MOV_B32", "VOP1_VOP_DPP16", &[("VDST", 12), ("SRC0", 0xFA), ("VSRC0", 11), ("DPP_CTRL", 0xB1), ("ROW_MASK", 0xF), ("BANK_MASK", 0xF)], None).unwrap(),
                encode("V_MOV_B32", "VOP1_VOP_DPP16", &[("VDST", 13), ("SRC0", 0xFA), ("VSRC0", 11), ("DPP_CTRL", 0x4E), ("ROW_MASK", 0xF), ("BANK_MASK", 0xF)], None).unwrap(),
                encode("V_SUB_F32", "ENC_VOP2", &[("VDST", 14), ("SRC0", V + 10), ("VSRC1", 2)], None).unwrap(),
                sop1(mov, 126, 20),
                encode("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 11), ("VSRC1", 12), ("VSRC2", 13), ("VSRC3", 14), ("DONE", 1), ("VM", 1)], None).unwrap(),
                encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
            ].concat();
            let mut code = head;
            code.extend(&body);
            code.extend(encode("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", back)], None).unwrap());
            code.extend(&tail);
            let opt = KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 };
            let ps = kernel::translate_pixel(&code, opt, &psi).expect("translate waterfall PS");
            validate::validate(&ps.dxil).expect("validate waterfall PS");
            let lanes = if wave64 { 64.0 } else { 32.0 };
            for (tag, quad, min_x) in quads {
                let px = runner::draw(&vs, &ps.dxil, &layout, &quad, 8, &[], &[], size as u32, [9.0; 4]).unwrap();
                let bad: Vec<(usize, usize, [f32; 4])> = (0..size * size)
                    .filter(|&i| {
                        let (x, p) = (i % size, px[i]);
                        if x < min_x {
                            p != [9.0; 4]
                        } else {
                            !(1.0..=lanes).contains(&p[0]) || p[1] != p[0] || p[2] != p[0] || p[3] != 0.0
                        }
                    })
                    .map(|i| (i % size, i / size, px[i]))
                    .collect();
                assert!(
                    bad.is_empty(),
                    "wave64 {wave64} ({tag}): {} of {} pixels had helper-lane waterfall divergence, first {:?}",
                    bad.len(),
                    size * size,
                    &bad[..bad.len().min(6)]
                );
            }
        }
    }

    #[test]
    fn direct_ps_readfirstlane_filters_exec_by_live_lanes() {
        let (psi, ins) = (ps_interface(), |n, e, f: &[(&str, u64)]| encode(n, e, f, None).unwrap());
        for wave64 in [false, true] {
            let ps = [
                ins(if wave64 { "S_WQM_B64" } else { "S_WQM_B32" }, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)]),
                ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 2)]),
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 4)]),
                ins("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)]),
                ins("S_ENDPGM", "ENC_SOPP", &[]),
            ].concat();
            let k = kernel::translate_pixel(&ps, KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("translate PS");
            validate::validate(&k.dxil).expect("validate PS");
            let dis = validate::disassemble(&k.dxil).expect("disassemble PS");
            let sels: Vec<&str> = dis.lines().filter(|l| l.contains(" = select i1 ")).collect();
            let fbl_from_sel = dis.lines().any(|l| {
                l.contains("@dx.op.unaryBits.i32(i32 32, i32 ") && sels.iter().any(|s| s.split('=').next().is_some_and(|v| l.contains(&format!(", i32 {})", v.trim()))))
            });
            assert!(fbl_from_sel, "wave64 {wave64}: PS first_lane must select live-masked EXEC before firstbitlow:\n{dis}");
        }
        let cs = [ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V)]), ins("S_ENDPGM", "ENC_SOPP", &[])].concat();
        let kc = runner::direct_kernel_full(&cs, false).expect("translate CS");
        validate::validate(&kc.dxil).expect("validate CS");
        assert!(!validate::disassemble(&kc.dxil).unwrap().contains("dx.op.waveActiveBallot(i32 116, i1 true)"));
    }

    #[test]
    fn direct_ps_mask_and_scc_counts_live_lanes_only() {
        let (psi, ins) = (ps_interface(), |n, e, f: &[(&str, u64)]| encode(n, e, f, None).unwrap());
        let ballots = |dis: &str| dis.matches("dx.op.waveActiveBallot(i32 116, i1 true)").count();
        for (wave64, op, dst, s0, s1, want) in [
            (false, "S_ANDN2_B32", 10, 10, 106, 2), (false, "S_AND_B32", 10, 10, 126, 2),
            (false, "S_AND_B32", 125, 10, 126, 2), (true, "S_ANDN2_B64", 10, 10, 106, 2),
            (false, "S_AND_B32", 10, 10, 143, 1), // non-mask SGPR op: entry EXEC ballot only
        ] {
            let c = [
                ins(if wave64 { "S_MOV_B64" } else { "S_MOV_B32" }, "ENC_SOP1", &[("SDST", 10), ("SSRC0", 126)]),
                ins(if wave64 { "S_WQM_B64" } else { "S_WQM_B32" }, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)]),
                ins("V_CMP_LT_F32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 2)]),
                // Split basic block so block-local CSE keeps `op`'s live-lane ballot distinct from entry EXEC
                // (the skipped s14 is exported: a dead block would be merged away and the two
                // identical ballots folded once the optimizer runs again)
                ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 128)]),
                ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 1)]),
                ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 14), ("SSRC0", 14), ("SSRC1", 129)]),
                ins(op, "ENC_SOP2", &[("SDST", dst), ("SSRC0", s0), ("SSRC1", s1)]),
                ins("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 11), ("SSRC0", 129), ("SSRC1", 128)]),
                ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 11)]),
                ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 14)]),
                ins("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 5), ("DONE", 1), ("VM", 1)]),
                ins("S_ENDPGM", "ENC_SOPP", &[]),
            ].concat();
            let k = kernel::translate_pixel(&c, KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("translate PS");
            validate::validate(&k.dxil).expect("validate PS");
            let dis = validate::disassemble(&k.dxil).expect("disassemble PS");
            assert_eq!(ballots(&dis), want, "wave64 {wave64} {op} dst={dst} s1={s1}:\n{dis}");
        }
        let cs = [ins("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 106)]), ins("S_ENDPGM", "ENC_SOPP", &[])].concat();
        let kc = runner::direct_kernel_full(&cs, false).expect("translate CS");
        validate::validate(&kc.dxil).expect("validate CS");
        assert_eq!(ballots(&validate::disassemble(&kc.dxil).unwrap()), 0);
    }

    #[test]
    fn gpu_direct_ps_readfirstlane_and_mask_live_on_triangle_edges() {
        match (runner::adapter(), runner::wave32_supported(), dxc::location()) {
            (Ok(_), Ok(true), Ok(_)) => {}
            (a, w, d) => return runner::skip_test(if a.is_err() || w.is_err() { "no GPU" } else if d.is_err() { "no DXC" } else { "no wave32" }),
        }
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;
        let vs = dxc::compile("float4 main(float2 p : POSITION) : SV_Position { return float4(p, 0.5, 1.0); }\n", "main", "vs_6_6", &[]).unwrap();
        let (psi, ins) = (ps_interface(), |n, e, f: &[(&str, u64)], x| encode(n, e, f, x).unwrap());
        let (quad, layout) = ([-1.0f32, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0], [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }]);
        for &wave64 in if runner::wave64_programs_supported() == Ok(true) { &[false, true][..] } else { &[false][..] } {
            let (mov, wqm, and, andn2, or, xor) = if wave64 { ("S_MOV_B64", "S_WQM_B64", "S_AND_B64", "S_ANDN2_B64", "S_OR_B64", "S_XOR_B64") } else { ("S_MOV_B32", "S_WQM_B32", "S_AND_B32", "S_ANDN2_B32", "S_OR_B32", "S_XOR_B32") };
            let march = [
                ins("V_ADD_F32", "ENC_VOP2", &[("VDST", 9), ("SRC0", 242), ("VSRC1", 9)], None),
                ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None),
                ins("V_CMP_LE_F32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 9)], Some(0x40C0_0000)),
                ins(andn2, "ENC_SOP2", &[("SDST", 14), ("SSRC0", 14), ("SSRC1", 106)], None),
            ].concat();
            let back = (-((march.len() as i64 + 4) / 4)) as u16 as u64;
            let c = [
                ins(mov, "ENC_SOP1", &[("SDST", 20), ("SSRC0", 126)], None),
                ins(wqm, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None),
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 242)], None), // helpers = 1.0
                ins(mov, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 20)], None),
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 244)], None), // live = 2.0
                ins(wqm, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 20)], None),
                ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 4)], None),
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 4)], None),
                // s[10:11] = EXEC & ~live (helper bits only): SCC must be 0, while dst preserves helper bits.
                ins(andn2, "ENC_SOP2", &[("SDST", 10), ("SSRC0", 126), ("SSRC1", 20)], None),
                ins("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 16), ("SSRC0", 129), ("SSRC1", 128)], None),
                ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 16)], None),
                ins(or, "ENC_SOP2", &[("SDST", 12), ("SSRC0", 10), ("SSRC1", 20)], None),
                ins(xor, "ENC_SOP2", &[("SDST", 12), ("SSRC0", 12), ("SSRC1", 126)], None),
                ins("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 17), ("SSRC0", 128), ("SSRC1", 129)], None),
                ins(and, "ENC_SOP2", &[("SDST", 14), ("SSRC0", 20), ("SSRC1", 126)], None),
                ins("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 18), ("SSRC0", 17), ("SSRC1", 128)], None),
                ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 18)], None),
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)], None),
                ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)], None),
                ins(mov, "ENC_SOP1", &[("SDST", 14), ("SSRC0", 126)], None),
                march,
                ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back)], None),
                ins(mov, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 20)], None),
                ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 8)], None),
                ins("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 5), ("VSRC1", 6), ("VSRC2", 7), ("VSRC3", 8), ("DONE", 1), ("VM", 1)], None),
                ins("S_ENDPGM", "ENC_SOPP", &[], None),
            ].concat();
            let ps = kernel::translate_pixel(&c, KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("translate PS");
            let px = runner::draw(&vs, &ps.dxil, &layout, &quad, 8, &[], &[], 32, [9.0; 4]).unwrap();
            let bad: Vec<(usize, usize, [f32; 4])> = (0..1024).filter(|&i| px[i] != [2.0, 0.0, 1.0, 6.0]).map(|i| (i % 32, i / 32, px[i])).collect();
            assert!(bad.is_empty(), "wave64 {wave64}: {} of 1024 pixels wrong, first {:?}", bad.len(), &bad[..bad.len().min(6)]);
        }
    }

    #[test]
    fn split_mesh_spin_exchange_fails_closed_and_caps_loops_with_safe_barrier() {
        use crate::gpu::recomp::MsInterface;
        let ins = |n, e, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        // Wave64 split mesh shader with a loop, a cross-half ballot (spin_exchange), and s_barrier.
        let body = [
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)]),
            ins("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 5)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 132)]),
        ].concat();
        let back = (-((body.len() as i64 + 4) / 4)) as u16 as u64;
        let code = [
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)]),
            body,
            ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat();
        let ms = MsInterface { outputs: Vec::new(), threads: 64, max_vertices: 64, max_primitives: 64, params: None };
        let loop_budget_off = format!("i32 {}", crate::gpu::recomp::IO_LOOP_BUDGET * 4);
        // With `UCL_X64_PARTNER_PRESENT_VERIFIED` default ON (P1), this uniform two-pass mesh
        // shader qualifies for `Partner::Present` (`GROUP_SYNC`, zero `ucl_bar`/`ucl_xc`) while
        // still capping loops with `IO_LOOP_BUDGET`.
        let k_pp = kernel::translate_mesh(
            &code,
            KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
            &ms,
        ).expect("translate split wave64 mesh Partner::Present");
        validate::validate(&k_pp.dxil).expect("DXIL validation failed for split wave64 mesh Partner::Present");
        let dis_pp = validate::disassemble(&k_pp.dxil).expect("disassemble split mesh Partner::Present");
        assert!(
            !dis_pp.contains("ucl_bar") && !dis_pp.contains("ucl_xc"),
            "uniform split mesh must use Partner::Present (no ucl_bar/ucl_xc):\n{dis_pp}"
        );
        assert!(dis_pp.contains(&loop_budget_off), "expected IO_LOOP_BUDGET load ({loop_budget_off}) in split mesh:\n{dis_pp}");

        // Opt-out (`UCL_X64_PARTNER_PRESENT_VERIFIED=0`) reverts to `Partner::Spin` + `safe_barrier`.
        let k = {
            let _pp = crate::gpu::recomp::emit::set_x64_partner_present_verified_for_test(false);
            kernel::translate_mesh(
                &code,
                KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
                &ms,
            ).expect("translate split wave64 mesh")
        };
        validate::validate(&k.dxil).expect("DXIL validation failed for split wave64 mesh");
        let dis = validate::disassemble(&k.dxil).expect("disassemble split mesh");
        // Safe barrier groupshared array must be emitted (no raw GROUP_SYNC inside body),
        // and IO_LOOP_BUDGET must be loaded for per-loop capping.
        assert!(dis.contains("ucl_bar"), "expected safe_barrier groupshared storage in split mesh:\n{dis}");
        assert!(dis.contains(&loop_budget_off), "expected IO_LOOP_BUDGET load ({loop_budget_off}) in split mesh:\n{dis}");
    }

    /// Split-wave64 local masks (`Lw::write_mask` `local` path) record `note_own_bit(lo, hi, c)`:
    /// a `V_CMP_* -> V_CNDMASK_B32` consumer uses the lane predicate directly with no mask bit-shift
    /// and lets DXIL DCE eliminate the `WaveActiveBallot` for that compare.
    #[test]
    fn split_wave64_local_mask_uses_own_bit_without_ballot_or_shift() {
        use crate::gpu::recomp::CsInterface;
        let ins = |n, e, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        let code = [
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 150), ("VSRC1", 0)]), // v2 = v0 + 22
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 144), ("VSRC1", 0)]), // vcc = (16 < v0)
            ins("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 139), ("VSRC1", 2)]), // v1 = vcc ? v2 : 11
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 4), ("DATA", 1), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat();
        let cs = CsInterface { threads: [64, 1, 1], user_sgprs: 0, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
        let k = kernel::translate_compute(
            &code,
            KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
            &cs,
        ).expect("translate split wave64 local-mask compute");
        validate::validate(&k.dxil).expect("validate split wave64 local-mask compute");
        let dis = validate::disassemble(&k.dxil).expect("disassemble split wave64 local-mask compute");
        // The local V_CMP's WaveActiveBallot must be completely DCE'd (zero ballots in compute entry).
        assert!(
            !dis.contains("@dx.op.waveActiveBallot"),
            "split wave64 local-mask v_cmp -> v_cndmask must DCE WaveActiveBallot via own_bit:\n{dis}"
        );
        // The v_cndmask select must take the icmp ult directly, not an extracted mask bit (lshr/and).
        let sel = dis
            .lines()
            .find(|l| l.contains("select i1 ") && l.contains(", i32 11"))
            .unwrap_or_else(|| panic!("expected v_cndmask select with fallback 11:\n{dis}"));
        let cond = sel.split("select i1 ").nth(1).unwrap().split(',').next().unwrap().trim();
        let def = dis.lines().find(|l| l.trim_start().starts_with(&format!("{cond} ="))).unwrap_or("");
        assert!(
            def.contains("icmp ult"),
            "v_cndmask select condition must fold directly to icmp ult (got `{def}`):\n{dis}"
        );
    }
}

#[cfg(test)]
mod uniform_barrier_sync_tests {
    #![cfg(feature = "t-dxil")]
    use super::super::kernel::{self, KernelOptions};
    use super::super::validate;
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::{self, CsInterface};

    fn split_opts() -> KernelOptions {
        KernelOptions {
            wave64: true,
            split: true,
            mem_windows: 1,
            sampler_base: 0,
        }
    }

    fn cs(tg_size: bool) -> CsInterface {
        CsInterface {
            threads: [128, 1, 1],
            user_sgprs: 4,
            tgid: [true, false, false],
            tg_size,
            tid_components: 1,
            lds_bytes: None,
        }
    }

    #[test]
    fn straight_line_barrier_uses_group_sync_and_respects_opt_out() {
        let _pp = recomp::emit::set_x64_partner_present_verified_for_test(false);
        let code = [
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        let k_on = {
            let _g = recomp::emit::set_x64_uniform_barrier_sync_for_test(true);
            kernel::translate_compute(&code, split_opts(), &cs(false)).expect("uniform barrier")
        };
        validate::validate(&k_on.dxil).expect("validate uniform straight-line barrier");

        let k_off = {
            let _g = recomp::emit::set_x64_uniform_barrier_sync_for_test(false);
            kernel::translate_compute(&code, split_opts(), &cs(false)).expect("opt-out safe barrier")
        };
        validate::validate(&k_off.dxil).expect("validate opt-out straight-line barrier");

        if recomp::dxc::location().is_ok() {
            let dis_on = validate::disassemble(&k_on.dxil).expect("disassemble on");
            assert!(
                dis_on.contains("dx.op.barrier(i32 80, i32 9)"),
                "expected GROUP_SYNC dx.op.barrier(80, 9) in uniform barrier DXIL:\n{dis_on}"
            );
            assert!(
                !dis_on.contains("@ucl_bar") && !dis_on.contains("cmpxchg"),
                "uniform straight-line barrier must omit @ucl_bar spin loop:\n{dis_on}"
            );

            let dis_off = validate::disassemble(&k_off.dxil).expect("disassemble off");
            assert!(
                dis_off.contains("@ucl_bar") && dis_off.contains("cmpxchg"),
                "UCL_X64_UNIFORM_BARRIER_SYNC=0 must revert to safe_barrier_sync:\n{dis_off}"
            );
        }
    }

    #[test]
    fn uniform_sgpr_counted_loop_with_barrier_uses_group_sync() {
        let body = [
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
            encode("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None).unwrap(),
            encode("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 132)], None).unwrap(),
        ]
        .concat();
        let back = (-((body.len() as i64 + 4) / 4)) as u16 as u64;
        let code = [
            encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)], None).unwrap(),
            body,
            encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back)], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        let _g = recomp::emit::set_x64_uniform_barrier_sync_for_test(true);
        let k = kernel::translate_compute(&code, split_opts(), &cs(false)).expect("uniform loop barrier");
        validate::validate(&k.dxil).expect("validate uniform loop barrier");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k.dxil).expect("disassemble uniform loop");
            assert!(
                dis.contains("dx.op.barrier(i32 80, i32 9)"),
                "uniform SGPR loop with S_BARRIER must emit GROUP_SYNC:\n{dis}"
            );
            assert!(
                !dis.contains("@ucl_bar") && !dis.contains("cmpxchg"),
                "uniform SGPR loop with S_BARRIER must not emit safe_barrier spin loop:\n{dis}"
            );
        }
    }

    #[test]
    fn execz_skipping_barrier_fails_closed_to_safe_barrier() {
        let code = [
            encode("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 144), ("VSRC1", 0)], None).unwrap(),
            encode("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 106)], None).unwrap(),
            encode("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 1)], None).unwrap(),
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        let _g = recomp::emit::set_x64_uniform_barrier_sync_for_test(true);
        let k = kernel::translate_compute(&code, split_opts(), &cs(false)).expect("execz fail-closed");
        validate::validate(&k.dxil).expect("validate execz safe barrier");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k.dxil).expect("disassemble execz");
            assert!(
                dis.contains("@ucl_bar") && dis.contains("cmpxchg"),
                "s_cbranch_execz skipping S_BARRIER must fail closed to safe_barrier_sync:\n{dis}"
            );
        }
    }

    #[test]
    fn conditional_early_endpgm_fails_closed_to_safe_barrier() {
        let _pp = recomp::emit::set_x64_partner_present_verified_for_test(false);
        // Branch skips to early `S_ENDPGM` before reaching `S_BARRIER` + main `S_ENDPGM`.
        let code = [
            encode("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)], None).unwrap(),
            encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 2)], None).unwrap(),
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        let _g = recomp::emit::set_x64_uniform_barrier_sync_for_test(true);
        let k = kernel::translate_compute(&code, split_opts(), &cs(false)).expect("early endpgm fail-closed");
        validate::validate(&k.dxil).expect("validate early endpgm safe barrier");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k.dxil).expect("disassemble early endpgm");
            assert!(
                dis.contains("@ucl_bar") && dis.contains("cmpxchg"),
                "conditional early s_endpgm must fail closed to safe_barrier_sync:\n{dis}"
            );
        }
    }

    #[test]
    fn vgpr_vcc_or_tg_size_dependent_loop_exit_fails_closed_to_safe_barrier() {
        // (a) `V_CMP_LT_U32` -> `S_CBRANCH_VCCNZ` loop exit around `S_BARRIER`.
        let vcc_body = [
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
            encode("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 129), ("VSRC1", 1)], None).unwrap(),
            encode("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 256 + 1), ("VSRC1", 0)], None).unwrap(),
        ]
        .concat();
        let vcc_back = (-((vcc_body.len() as i64 + 4) / 4)) as u16 as u64;
        let vcc_code = [
            encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)], None).unwrap(),
            vcc_body,
            encode("S_CBRANCH_VCCNZ", "ENC_SOPP", &[("SIMM16", vcc_back)], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        // (b) `V_READFIRSTLANE_B32` -> `S_CMP` -> `S_CBRANCH_SCC1` loop around `S_BARRIER`.
        let rfl_body = [
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
            encode("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 129), ("VSRC1", 1)], None).unwrap(),
            encode("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256 + 1)], None).unwrap(),
            encode("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 132)], None).unwrap(),
        ]
        .concat();
        let rfl_back = (-((rfl_body.len() as i64 + 4) / 4)) as u16 as u64;
        let rfl_code = [
            encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)], None).unwrap(),
            rfl_body,
            encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", rfl_back)], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        // (c) `cs.tg_size` SGPR (user_sgprs=4 + tgid=1 -> s5, holds `(tid / 64) << 6`) loop around `S_BARRIER`.
        let tg_body = [
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
            encode("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None).unwrap(),
            encode("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 5)], None).unwrap(),
        ]
        .concat();
        let tg_back = (-((tg_body.len() as i64 + 4) / 4)) as u16 as u64;
        let tg_code = [
            encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)], None).unwrap(),
            tg_body,
            encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", tg_back)], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        let _g = recomp::emit::set_x64_uniform_barrier_sync_for_test(true);
        for (label, code, use_tg_size) in [
            ("vcc_loop", &vcc_code, false),
            ("readfirstlane_loop", &rfl_code, false),
            ("tg_size_loop", &tg_code, true),
        ] {
            let k = kernel::translate_compute(code, split_opts(), &cs(use_tg_size)).expect(label);
            validate::validate(&k.dxil).expect(label);
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&k.dxil).expect(label);
                assert!(
                    dis.contains("@ucl_bar") && dis.contains("cmpxchg"),
                    "{label}: divergent loop around S_BARRIER must fail closed to safe_barrier_sync:\n{dis}"
                );
            }
        }
    }

    #[test]
    fn execz_divergent_branch_with_spin_exchange_before_barrier_fails_closed() {
        // (a) Divergent `S_CBRANCH_EXECZ` guarding `DS_WRITE_B32` + `DS_READ_B32` (`lds_in_order` ->
        //     `spin_exchange` / `xdead_exit`) before a trailing `S_BARRIER`.
        let ds_write = encode("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 0)], None).unwrap();
        let ds_read = encode("DS_READ_B32", "ENC_DS", &[("VDST", 2), ("ADDR", 1)], None).unwrap();
        let skip_ds_words = ((ds_write.len() + ds_read.len()) / 4) as u64;
        let ds_code = [
            encode("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 0)], None).unwrap(),
            encode("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 144), ("VSRC1", 0)], None).unwrap(),
            encode("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)], None).unwrap(),
            encode("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", skip_ds_words)], None).unwrap(),
            ds_write,
            ds_read,
            encode("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)], None).unwrap(),
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        // (b) Divergent `S_CBRANCH_EXECZ` guarding `V_READFIRSTLANE_B32` (`read_lane_uniform` ->
        //     `spin_exchange` / `xdead_exit`) before `S_BARRIER`.
        let rfl = encode("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256)], None).unwrap();
        let skip_rfl_words = (rfl.len() / 4) as u64;
        let rfl_code = [
            encode("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 144), ("VSRC1", 0)], None).unwrap(),
            encode("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)], None).unwrap(),
            encode("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", skip_rfl_words)], None).unwrap(),
            rfl,
            encode("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)], None).unwrap(),
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        for (label, code, uses_lds) in [
            ("ds_in_execz", &ds_code, true),
            ("readfirstlane_in_execz", &rfl_code, false),
        ] {
            let k_on = {
                let _g = recomp::emit::set_x64_uniform_barrier_sync_for_test(true);
                kernel::translate_compute(code, split_opts(), &cs(false)).expect(label)
            };
            validate::validate(&k_on.dxil).expect(label);
            let k_off = {
                let _g = recomp::emit::set_x64_uniform_barrier_sync_for_test(false);
                kernel::translate_compute(code, split_opts(), &cs(false)).expect(label)
            };
            assert_eq!(
                k_on.dxil, k_off.dxil,
                "{label}: Partner::Spin exchange inside divergent region before S_BARRIER must fail closed to identical safe_barrier_sync DXIL"
            );
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&k_on.dxil).expect(label);
                assert!(
                    dis.contains("cmpxchg"),
                    "{label}: expected safe_barrier_sync cmpxchg in DXIL:\n{dis}"
                );
                if uses_lds {
                    assert!(
                        dis.contains("i32 8189"),
                        "{label}: expected @ucl_lds safe_barrier slot 8189 in DXIL:\n{dis}"
                    );
                } else {
                    assert!(
                        dis.contains("@ucl_bar"),
                        "{label}: expected @ucl_bar safe_barrier storage in DXIL:\n{dis}"
                    );
                }
            }
        }
    }

    #[test]
    fn vop3_sdst_carry_taints_scalar_branch_and_fails_closed() {
        // `V_ADD_CO_U32` decodes under `VOP3_SDST_ENC`: its carry pair `s[4:5]` must be tainted
        // so `S_AND_B32 s4` -> `S_CBRANCH_SCC0 skip` around `S_BARRIER` fails closed.
        let code = [
            encode(
                "V_ADD_CO_U32",
                "VOP3_SDST_ENC",
                &[("VDST", 2), ("SDST", 4), ("SRC0", 256), ("SRC1", 257)],
                None,
            )
            .unwrap(),
            encode("S_AND_B32", "ENC_SOP2", &[("SDST", 4), ("SSRC0", 4), ("SSRC1", 129)], None).unwrap(),
            encode("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 1)], None).unwrap(),
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();

        let _g = recomp::emit::set_x64_uniform_barrier_sync_for_test(true);
        let k = kernel::translate_compute(&code, split_opts(), &cs(false)).expect("vop3_sdst translate");
        validate::validate(&k.dxil).expect("vop3_sdst validate");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k.dxil).expect("vop3_sdst disasm");
            assert!(
                dis.contains("@ucl_bar") && dis.contains("cmpxchg"),
                "VOP3_SDST_ENC carry taints SCC branch around S_BARRIER -> must fail closed:\n{dis}"
            );
        }
    }

    #[test]
    fn default_opt_in_off_straight_line_spin_and_compact_fall_back_to_safe_barrier() {
        let _pp = recomp::emit::set_x64_partner_present_verified_for_test(false);
        // (a) With UCL_X64_UNIFORM_BARRIER_SYNC unset, `x64_uniform_barrier_sync_wanted()` defaults
        //     false and a straight-line uniform-barrier compute shader uses `safe_barrier_sync`.
        let plain_bar = [
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();
        if std::env::var_os("UCL_X64_UNIFORM_BARRIER_SYNC").is_none() {
            assert!(!recomp::emit::x64_uniform_barrier_sync_wanted());
            let k_def = kernel::translate_compute(&plain_bar, split_opts(), &cs(false)).expect("default safe barrier");
            validate::validate(&k_def.dxil).expect("validate default safe barrier");
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&k_def.dxil).expect("disasm default");
                assert!(
                    dis.contains("@ucl_bar") && dis.contains("cmpxchg"),
                    "default off UCL_X64_UNIFORM_BARRIER_SYNC must use safe_barrier_sync:\n{dis}"
                );
            }
        }

        // (b) Even with UCL_X64_UNIFORM_BARRIER_SYNC=1, a Partner::Spin shader (`spin.uses_spin`)
        //     with a straight-line (non-divergent) spin_exchange before S_BARRIER falls back to
        //     `safe_barrier_sync` so `xdead_exit` cannot hang waiting waves at `GROUP_SYNC`.
        let rfl_bar = [
            encode("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256)], None).unwrap(),
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();
        let ds_bar = [
            encode("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 0)], None).unwrap(),
            encode("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 0)], None).unwrap(),
            encode("DS_READ_B32", "ENC_DS", &[("VDST", 2), ("ADDR", 1)], None).unwrap(),
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();
        let vcmp_bar = [
            encode("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 0)], None).unwrap(),
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
            encode("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 1)], None).unwrap(),
            encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 129)], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();
        for (label, code) in [
            ("straight_line_readfirstlane", &rfl_bar),
            ("straight_line_ds", &ds_bar),
            ("straight_line_vcmp_ballot", &vcmp_bar),
        ] {
            let k_on = {
                let _g = recomp::emit::set_x64_uniform_barrier_sync_for_test(true);
                kernel::translate_compute(code, split_opts(), &cs(false)).expect(label)
            };
            validate::validate(&k_on.dxil).expect(label);
            let k_off = {
                let _g = recomp::emit::set_x64_uniform_barrier_sync_for_test(false);
                kernel::translate_compute(code, split_opts(), &cs(false)).expect(label)
            };
            assert_eq!(
                k_on.dxil, k_off.dxil,
                "{label}: Partner::Spin spin_exchange must fall back to identical safe_barrier_sync DXIL"
            );
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&k_on.dxil).expect(label);
                assert!(dis.contains("cmpxchg"), "{label}: expected safe_barrier_sync cmpxchg:\n{dis}");
            }
        }

        // (c) Even with UCL_X64_UNIFORM_BARRIER_SYNC=1, lowering a uniform-barrier shader in
        //     compact mode (`plan.is_some()`) falls back to `safe_barrier_sync` while plain mode
        //     (`compact=false`) uses `GROUP_SYNC`.
        let body_unit = [
            encode("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None).unwrap(),
            encode("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 132)], None).unwrap(),
            encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 1)], None).unwrap(),
            encode("S_NOP", "ENC_SOPP", &[("SIMM16", 0)], None).unwrap(),
        ]
        .concat();
        let mut uniform_cfg = [
            encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)], None).unwrap(),
            encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();
        for _ in 0..8 {
            uniform_cfg.extend_from_slice(&body_unit);
        }
        uniform_cfg.extend_from_slice(&encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

        let _g = recomp::emit::set_x64_uniform_barrier_sync_for_test(true);
        let k_plain = kernel::translate_compute_as(&uniform_cfg, split_opts(), &cs(false), false)
            .expect("plain uniform compact contrast");
        validate::validate(&k_plain.dxil).expect("validate plain uniform");
        let k_compact = kernel::translate_compute_as(&uniform_cfg, split_opts(), &cs(false), true)
            .expect("compact uniform fallback");
        validate::validate(&k_compact.dxil).expect("validate compact fallback");
        if recomp::dxc::location().is_ok() {
            let dis_plain = validate::disassemble(&k_plain.dxil).expect("disasm plain");
            assert!(
                dis_plain.contains("dx.op.barrier(i32 80, i32 9)") && !dis_plain.contains("@ucl_bar"),
                "plain uniform compute shader must emit GROUP_SYNC:\n{dis_plain}"
            );
            let dis_compact = validate::disassemble(&k_compact.dxil).expect("disasm compact");
            assert!(
                dis_compact.contains("@ucl_bar") && dis_compact.contains("cmpxchg"),
                "compact plan.is_some() must fall back to safe_barrier_sync:\n{dis_compact}"
            );
        }
    }

    #[test]
    fn gpu_single_wave32_2d_3d_fast_path_elides_tgsm_and_preserves_gtid_and_lane_ops() {
        use crate::gpu::recomp::{runner, KERNEL_SGPRS};

        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        let opts_w32 = KernelOptions {
            wave64: false,
            split: false,
            mem_windows: 1,
            sampler_base: 0,
        };

        for (label, threads, tid_comp) in [
            ("2D_8x4x1", [8u32, 4, 1], 2u32),
            ("3D_4x4x2", [4, 4, 2], 3),
            ("2D_4x4x1_partial", [4, 4, 1], 2),
        ] {
            let [dx, dy, dz] = threads;
            let total = (dx * dy * dz) as usize;
            // Compute `flat = v0 + v1 * dx + v2 * dx * dy`, pack `(v2<<16)|(v1<<8)|v0` into v3,
            // read lane `flat` via `V_READLANE_B32` (must agree with `gtid`!), and ballot `flat == 5`
            // (bit 5 must be set in `s8`!) to prove 1:1 agreement between `gtid` and `WaveGetLaneIndex()`.
            let mut code = Vec::new();
            // v4 = v1 * dx
            code.extend(encode("V_MUL_LO_U32", "ENC_VOP3", &[("VDST", 4), ("SRC0", 256 + 1), ("SRC1", 128 + dx as u64)], None).unwrap());
            // v4 = v4 + v0
            code.extend(ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 256 + 4), ("VSRC1", 0)]));
            if tid_comp == 3 {
                code.extend(encode("V_MUL_LO_U32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 256 + 2), ("SRC1", 128 + (dx * dy) as u64)], None).unwrap());
                code.extend(ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 256 + 4), ("VSRC1", 5)]));
            }
            // v3 = (v2 << 16) | (v1 << 8) | v0 (v2 is 0 when tid_comp == 2)
            code.extend(ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 136), ("VSRC1", 1)])); // v1 << 8
            code.extend(ins("V_OR_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 256 + 3), ("VSRC1", 0)]));
            if tid_comp == 3 {
                code.extend(ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 144), ("VSRC1", 2)])); // v2 << 16
                code.extend(ins("V_OR_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 256 + 3), ("VSRC1", 6)]));
            }
            // v_readlane_b32 s9, v3, 5 -> must read the packed coord of flat_tid == 5!
            code.extend(ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 9), ("SRC0", 256 + 3), ("SRC1", 133)]));
            // v_cmp_eq_u32 vcc_lo, 5, v4 -> ballot bit 5 must equal 1 << 5!
            code.extend(ins("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 133), ("VSRC1", 4)]));
            // Store mem[flat] = v3; lane 0 also stores mem[32] = s9 (readlane 5) and mem[33] = vcc_lo.
            code.extend(ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 8), ("SRC0", 130), ("VSRC1", 4)]));
            code.extend(ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)]));
            code.extend(ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 3), ("SADDR", 125)]));
            code.extend(ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 9)])); // s9
            code.extend(ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 106)])); // vcc_lo
            code.extend(encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 255)], Some(32 * 4)).unwrap());
            code.extend(ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 128)]));
            code.extend(ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 12), ("DATA", 10), ("SADDR", 125)]));
            code.extend(encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 255)], Some(33 * 4)).unwrap());
            code.extend(ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 12), ("DATA", 11), ("SADDR", 125)]));
            code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));

            let cs = CsInterface {
                threads,
                tid_components: tid_comp,
                ..Default::default()
            };
            let k = kernel::translate_compute(&code, opts_w32, &cs).expect(label);
            validate::validate(&k.dxil).expect(label);
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&k.dxil).expect(label);
                assert!(
                    !dis.contains("@ucl_wt"),
                    "{label}: single-wave32 2D/3D must elide @ucl_wt:\n{dis}"
                );
                assert!(
                    !dis.contains("atomicrmw"),
                    "{label}: single-wave32 2D/3D must elide atomicrmw:\n{dis}"
                );
                assert!(
                    !dis.contains("@dx.op.barrier"),
                    "{label}: single-wave32 2D/3D must elide GROUP_SYNC barriers:\n{dis}"
                );
            }
            if runner::wave32_supported() == Ok(true) {
                let out = runner::dispatch(&k.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &[0xFFFF_FFFFu32; 40]).unwrap();
                for flat in 0..total {
                    let x = (flat as u32) % dx;
                    let y = ((flat as u32) / dx) % dy;
                    let z = if tid_comp == 3 { (flat as u32) / (dx * dy) } else { 0 };
                    let want = (z << 16) | (y << 8) | x;
                    assert_eq!(out[flat], want, "{label}: gtid mismatch at flat={flat}");
                }
                assert_eq!(out[32], out[5], "{label}: V_READLANE_B32 lane 5 must match flat_tid 5");
                assert_eq!(out[33], 1u32 << 5, "{label}: ballot bit for flat_tid 5 must be 1<<5");
            }
        }

        // Control: multi-wave 2D `[8, 8, 1]` (64 threads > 32 lanes) still uses `@ucl_wt` + barriers.
        let cs_multi = CsInterface { threads: [8, 8, 1], tid_components: 2, ..Default::default() };
        let simple_2d = [
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 8), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 1), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let k_multi = kernel::translate_compute(&simple_2d, opts_w32, &cs_multi).expect("2D_8x8x1");
        validate::validate(&k_multi.dxil).expect("validate 2D_8x8x1");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k_multi.dxil).expect("disasm 2D_8x8x1");
            assert!(dis.contains("@ucl_wt"), "multi-wave 2D [8,8,1] must keep @ucl_wt:\n{dis}");
        }
    }

    #[test]
    fn gpu_partner_present_64t_uniform_loop_clamped_and_128t_barriers_match_spin() {
        use crate::gpu::recomp::{runner, IO_THREAD_LIMIT, KERNEL_SGPRS};

        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        let split_opts = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };

        // (a) `waves == 1` (`64t`) with LDS + uniform loop + cross-half mask exchanges + `V_READLANE_B32`
        //     + `S_BARRIER`: qualifies for `Partner::Present` (`GROUP_SYNC`, zero `@ucl_xc`, zero `@ucl_bar`),
        //     shrinks TGSM storage, blocks `split_compute` dispatch chaining, AND matches `Partner::Spin`
        //     bit-for-bit on the real GPU even when `IO_THREAD_LIMIT = 40` drops part of Half 1!
        let loop_body_64 = [
            ins("V_CMP_LT_U32", "ENC_VOP3", &[("VDST", 106), ("SRC0", 256), ("SRC1", 8)]), // vcc = (tid < s8)
            ins("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 106)]),           // whole-64 popcount
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 9), ("SSRC1", 10)]),
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 11), ("SRC0", 256), ("SRC1", 165)]), // lane 37
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 9), ("SSRC1", 11)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 144)]),    // s8 += 16
            ins("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 192)]),              // s8 < 64
        ]
        .concat();
        let back_64 = (-((loop_body_64.len() as i64 + 4) / 4)) as u16 as u64;
        let mut code_64 = [
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 0)]), // tid * 4
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 0)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("V_XOR_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 160), ("VSRC1", 0)]),     // tid ^ 32
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 130), ("VSRC1", 2)]),
            ins("DS_READ_B32", "ENC_DS", &[("VDST", 3), ("ADDR", 2)]),
            ins("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 144)]), // s8 = 16
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 9), ("SSRC0", 128)]), // s9 = 0
        ]
        .concat();
        code_64.extend_from_slice(&loop_body_64);
        code_64.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_64)], None).unwrap());
        code_64.extend_from_slice(&[
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 9), ("VSRC1", 3)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 256 + 1)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat());

        let cs64_lds = CsInterface { threads: [64, 1, 1], tid_components: 1, lds_bytes: Some(4096), ..Default::default() };
        let k64_present = kernel::translate_compute(&code_64, split_opts, &cs64_lds).expect("64t Partner::Present");
        validate::validate(&k64_present.dxil).expect("validate 64t Partner::Present");
        let k64_spin = {
            let _off = recomp::emit::set_x64_partner_present_verified_for_test(false);
            kernel::translate_compute(&code_64, split_opts, &cs64_lds).expect("64t Partner::Spin")
        };
        validate::validate(&k64_spin.dxil).expect("validate 64t Partner::Spin");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k64_present.dxil).expect("disasm 64t Present");
            assert!(
                dis.contains("dx.op.barrier(i32 80, i32 9)") && !dis.contains("@ucl_xc") && !dis.contains("@ucl_bar"),
                "64t uniform loop+exchanges must use Partner::Present (0 ucl_xc/ucl_bar):\n{dis}"
            );
            // Verify double-buffered `Partner::Present` (`4 * xslot * waves`, zero `ucl_xc`/`ucl_bar`).
            let dis_spin = validate::disassemble(&k64_spin.dxil).expect("disasm 64t Spin");
            assert!(dis_spin.contains("@ucl_bar") || dis_spin.contains("cmpxchg"), "Spin fallback must use spin/safe_bar:\n{dis_spin}");
        }

        // Also verify `split_compute` dispatch-chain guard keeps `Partner::Present` whole (`dispatch_chain.is_none()`).
        let code_64_nolds = [
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 11), ("SRC0", 256), ("SRC1", 165)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 11), ("VSRC1", 0)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let cs64_nolds = CsInterface { threads: [64, 1, 1], tid_components: 1, ..Default::default() };
        let k64_chain_check = kernel::translate_compute(&code_64_nolds, split_opts, &cs64_nolds).expect("64t no-lds Present");
        validate::validate(&k64_chain_check.dxil).expect("validate 64t no-lds");
        assert!(k64_chain_check.dispatch_chain.is_none(), "Partner::Present must never emit a split_compute dispatch chain");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k64_chain_check.dxil).expect("disasm 64t no-lds");
            assert!(dis.contains("@ucl_xs") && !dis.contains("@ucl_xc"), "no-LDS Partner::Present must omit @ucl_xc:\n{dis}");
        }

        // (b) `waves == 2` (`128t`) with uniform `S_BARRIER` + cross-half `V_READLANE_B32`
        //     + divergent sync-free loop UPSTREAM of `S_BARRIER` (exercises `loop_break_targets`!).
        let div_pre_body = [
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 12), ("SSRC0", 12), ("SSRC1", 129)]),
            ins("S_SUB_U32", "ENC_SOP2", &[("SDST", 13), ("SSRC0", 13), ("SSRC1", 129)]),
            ins("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 13), ("SSRC1", 128)]),
        ]
        .concat();
        let back_div_pre = (-((div_pre_body.len() as i64 + 4) / 4)) as u16 as u64;
        let mut code_128 = [
            // `tg_size` in s0 = (tid / 64) << 6 (0 for Wave 0, 64 for Wave 1 -> divergent loop count: 2 vs 5!)
            ins("S_LSHR_B32", "ENC_SOP2", &[("SDST", 13), ("SSRC0", 0), ("SSRC1", 134)]), // 0 vs 1
            ins("S_MUL_I32", "ENC_SOP2", &[("SDST", 13), ("SSRC0", 13), ("SSRC1", 131)]),  // 0 vs 3
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 13), ("SSRC0", 13), ("SSRC1", 130)]),  // 2 vs 5
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 128)]),
        ]
        .concat();
        code_128.extend_from_slice(&div_pre_body);
        code_128.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_div_pre)], None).unwrap());
        code_128.extend_from_slice(&[
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 0)]), // tid * 4
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 12), ("VSRC1", 0)]),   // tid + loop_iters
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 2)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            encode("V_XOR_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 255), ("VSRC1", 0)], Some(64)).unwrap(),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 130), ("VSRC1", 3)]),
            ins("DS_READ_B32", "ENC_DS", &[("VDST", 4), ("ADDR", 3)]),
            ins("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 14), ("SRC0", 256 + 4), ("SRC1", 165)]), // cross-half readlane!
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 14), ("VSRC1", 4)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 256 + 1)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 5), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat());

        let cs128 = CsInterface {
            threads: [128, 1, 1],
            user_sgprs: 0,
            tgid: [false; 3],
            tg_size: true,
            tid_components: 1,
            lds_bytes: Some(4096),
            ..Default::default()
        };
        let k128_present = kernel::translate_compute(&code_128, split_opts, &cs128).expect("128t Partner::Present");
        validate::validate(&k128_present.dxil).expect("validate 128t Partner::Present");
        let k128_spin = {
            let _off = recomp::emit::set_x64_partner_present_verified_for_test(false);
            kernel::translate_compute(&code_128, split_opts, &cs128).expect("128t Partner::Spin")
        };
        validate::validate(&k128_spin.dxil).expect("validate 128t Partner::Spin");
        if recomp::dxc::location().is_ok() {
            let dis128 = validate::disassemble(&k128_present.dxil).expect("disasm 128t Present");
            assert!(
                dis128.contains("dx.op.barrier(i32 80, i32 9)") && !dis128.contains("@ucl_xc") && !dis128.contains("@ucl_bar"),
                "128t uniform barrier + upstream divergent sync-free loop must use Partner::Present:\n{dis128}"
            );
        }

        // Live RTX 3060 GPU parity: 64t full, 64t clamped (`IO_THREAD_LIMIT = 40`), 64t no-LDS clamped (`limit = 40`), and 128t!
        if runner::wave32_supported() == Ok(true) {
            for limit in [64u32, 40] {
                let mut io = [0u32; KERNEL_SGPRS];
                io[IO_THREAD_LIMIT[0]] = limit;
                let init = [0xBEEF_CAFEu32; 64];
                let got = runner::dispatch(&k64_present.dxil, [1, 1, 1], &io, &init).unwrap();
                let want = runner::dispatch(&k64_spin.dxil, [1, 1, 1], &io, &init).unwrap();
                assert_eq!(&got[..64], &want[..64], "64t Partner::Present must match Partner::Spin (limit={limit})");
                if limit == 40 {
                    assert!(got[40..64].iter().all(|&v| v == 0xBEEF_CAFE), "clamped OOB lanes 40..63 must not write memory");
                }
            }
            // No-LDS 64t with `IO_THREAD_LIMIT = 40` (verifies `compute_gate` `leave = false` prevents Half 0 deadlock!)
            {
                let mut io = [0u32; KERNEL_SGPRS];
                io[IO_THREAD_LIMIT[0]] = 40;
                let init = [0xCAFE_BABEu32; 64];
                let got = runner::dispatch(&k64_chain_check.dxil, [1, 1, 1], &io, &init).unwrap();
                for lane in 0..40usize {
                    assert_eq!(got[lane], 37 + lane as u32, "64t no-LDS clamped lane {lane}");
                }
                assert!(got[40..64].iter().all(|&v| v == 0xCAFE_BABE), "64t no-LDS clamped OOB lanes must stay untouched");
            }
            // 128t uniform barrier + divergent pre-barrier loop + cross-half readlane
            {
                let init = [0u32; 128];
                let got = runner::dispatch(&k128_present.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &init).unwrap();
                let want = runner::dispatch(&k128_spin.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &init).unwrap();
                assert_eq!(&got[..128], &want[..128], "128t Partner::Present must match Partner::Spin bit-for-bit");
            }
        }
    }

    #[test]
    fn partner_present_verifier_fails_closed_on_all_event153_tdr_hazards() {
        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        let split_opts = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let cs64 = CsInterface { threads: [64, 1, 1], tid_components: 1, ..Default::default() };
        let cs128 = CsInterface { threads: [128, 1, 1], tid_components: 1, ..Default::default() };

        let assert_falls_back_to_spin = |label: &str, code: &[u8], cs: &CsInterface| {
            let k = kernel::translate_compute(code, split_opts, cs).expect(label);
            validate::validate(&k.dxil).expect(label);
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&k.dxil).expect(label);
                assert!(
                    dis.contains("@ucl_xc") || dis.contains("@ucl_bar"),
                    "{label}: Event-153 TDR hazard MUST fail closed to Partner::Spin / safe_bar:\n{dis}"
                );
            }
        };

        // (a) `waves == 1` (`64t`): half-divergent branch (via `ttmp0` in `TTMP_MASK` -> `SCC`
        //     tainted across hardware waves -> `S_CBRANCH_SCC0`) wrapping a cross-half `V_READLANE_B32` exchange!
        let sync_arm = ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 11), ("SRC0", 256), ("SRC1", 165)]);
        let mut half_div_sync = [
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 108)]), // ttmp0 (TTMP_MASK)
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 128)]),
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (sync_arm.len() / 4) as u64)]),
        ]
        .concat();
        half_div_sync.extend_from_slice(&sync_arm);
        half_div_sync.extend_from_slice(&[
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 11)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat());
        assert_falls_back_to_spin("a_64t_half_divergent_branch_wrapping_exchange", &half_div_sync, &cs64);

        // (b) `waves == 1` (`64t`): half-divergent early `S_ENDPGM` before a cross-half exchange!
        let early_end = ins("S_ENDPGM", "ENC_SOPP", &[]);
        let mut div_early_exit = [
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 108)]), // ttmp0 (TTMP_MASK)
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 128)]),
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (early_end.len() / 4) as u64)]),
        ]
        .concat();
        div_early_exit.extend_from_slice(&early_end);
        div_early_exit.extend_from_slice(&sync_arm);
        div_early_exit.extend_from_slice(&ins("S_ENDPGM", "ENC_SOPP", &[]));
        assert_falls_back_to_spin("b_64t_divergent_early_endpgm", &div_early_exit, &cs64);

        // (c) `waves == 2` (`128t`): `VCC`-divergent branch (`S_CBRANCH_VCCZ`) wrapping `S_BARRIER`!
        let bar_arm = ins("S_BARRIER", "ENC_SOPP", &[]);
        let mut w2_vcc_bar = [
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 160), ("VSRC1", 0)]), // 32 < tid -> differs across waves!
            ins("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", (bar_arm.len() / 4) as u64)]),
        ]
        .concat();
        w2_vcc_bar.extend_from_slice(&bar_arm);
        w2_vcc_bar.extend_from_slice(&ins("S_ENDPGM", "ENC_SOPP", &[]));
        assert_falls_back_to_spin("c_128t_vcc_divergent_branch_wrapping_barrier", &w2_vcc_bar, &cs128);

        // (d) `waterfall_seeds` controlling a sync:
        //     (d1) Direct verifier check on `64t`: a uniform `S_CMP_EQ_U32 s10, 0 -> S_CBRANCH_SCC0 -> S_BARRIER`
        //          qualifies when `waterfall_seeds` is empty, and FAILS CLOSED (`None`) the instant a
        //          collapsed waterfall seed taints `s10`!
        let wf_direct_code = [
            ins("S_NOP", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 128)]),
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let wf_cfg = super::super::cfg::Cfg::build(&wf_direct_code).expect("wf_cfg");
        let empty_wl = std::collections::BTreeMap::new();
        let empty_be = std::collections::BTreeMap::new();
        let spin_ctx = super::SpinExchangeCtx {
            uses_spin: true,
            track_global_order: false,
            whole_live: &empty_wl,
            batch_end: &empty_be,
        };
        let empty_seeds: super::super::waterfall::WaterfallSeeds = Default::default();
        assert!(
            super::cfg_compute_partner_present_safe(&wf_cfg, &cs64, &empty_seeds, &spin_ctx).is_some(),
            "without waterfall seed, scalar branch around S_BARRIER on 64t is uniform"
        );
        let mut seeded: super::super::waterfall::WaterfallSeeds = Default::default();
        seeded.insert(wf_cfg.insts[0].pc, vec![(10, 0)]);
        assert!(
            super::cfg_compute_partner_present_safe(&wf_cfg, &cs64, &seeded, &spin_ctx).is_none(),
            "waterfall_seeds tainting branch around S_BARRIER MUST fail closed to Partner::Spin"
        );

        //     (d2) End-to-end `128t` waterfall loop wrapping `S_BARRIER` fails closed to `safe_bar` (`@ucl_bar`).
        let wf_body = [
            ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 256)]),
            ins("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 10), ("VSRC1", 0)]),
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 106)]),
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 128)]),
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 12)]),
        ]
        .concat();
        let wf_back = (-((wf_body.len() as i64 + 4) / 4)) as u16 as u64;
        let mut wf_code = ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 126)]);
        wf_code.extend_from_slice(&wf_body);
        wf_code.extend(encode("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", wf_back)], None).unwrap());
        wf_code.extend_from_slice(&[
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 14)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat());
        assert_falls_back_to_spin("d2_128t_waterfall_loop_controlling_sync", &wf_code, &cs128);
    }

    /// `#2184` CPU-only IR/lowering verification:
    /// (a) `33/63/65/96t` compute shaders with thread clamps must keep `GROUP_SYNC` post-dominating
    ///     entry (zero OOB early `ret` bypassing `GROUP_SYNC`).
    /// (b) Two unequal-trip divergent sync-free loops before a uniform synchronized loop on `128t`
    ///     must map BOTH budget exits to post-loop reconvergence blocks so neither can skip the
    ///     downstream `GROUP_SYNC`.
    #[test]
    fn compute_partner_present_clamped_sizes_and_double_divergent_loops_preserve_group_sync() {
        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        let split_opts = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };

        // Parse `@main` from DXIL disassembly into `label -> (has_group_sync, has_ret, has_zero_cmp, succs)`
        // and verify strict label resolution + reachability of `ret` without hitting a downstream
        // `dx.op.barrier(80, 9)` from explicit start blocks.
        #[derive(Clone)]
        struct ParsedBlock {
            has_sync: bool,
            has_ret: bool,
            has_zero_cmp: bool,
            succs: Vec<String>,
        }
        #[derive(Clone)]
        struct ParsedCfg {
            order: Vec<String>,
            blocks: std::collections::HashMap<String, ParsedBlock>,
        }
        let parse_main_cfg = |dis: &str| -> ParsedCfg {
            let mut order: Vec<String> = Vec::new();
            let mut blocks: std::collections::HashMap<String, ParsedBlock> =
                std::collections::HashMap::new();
            let mut cur: Option<String> = None;
            let mut in_main = false;
            for line in dis.lines() {
                let t = line.trim();
                if t.starts_with("define void @main(") {
                    in_main = true;
                    cur = Some("entry".to_string());
                    order.push("entry".to_string());
                    blocks.insert(
                        "entry".to_string(),
                        ParsedBlock {
                            has_sync: false,
                            has_ret: false,
                            has_zero_cmp: false,
                            succs: Vec::new(),
                        },
                    );
                    continue;
                }
                if !in_main {
                    continue;
                }
                if t == "}" {
                    break;
                }
                let parsed_lbl = if let Some(rest) = t.strip_prefix("; <label>:") {
                    rest.split_whitespace().next().map(|s| s.trim().to_string())
                } else if !line.starts_with(' ')
                    && !line.starts_with('\t')
                    && !t.starts_with(';')
                    && t.contains(':')
                {
                    Some(t.split(':').next().unwrap().trim().to_string())
                } else {
                    None
                };
                if let Some(lbl) = parsed_lbl {
                    if !blocks.contains_key(&lbl) {
                        order.push(lbl.clone());
                        blocks.insert(
                            lbl.clone(),
                            ParsedBlock {
                                has_sync: false,
                                has_ret: false,
                                has_zero_cmp: false,
                                succs: Vec::new(),
                            },
                        );
                    }
                    cur = Some(lbl);
                    continue;
                }
                let Some(ref lbl) = cur else { continue };
                let entry = blocks.get_mut(lbl).unwrap();
                if t.contains("dx.op.barrier(i32 80, i32 9)") {
                    entry.has_sync = true;
                }
                if t.contains("icmp eq i32 ") && t.ends_with(", 0") {
                    entry.has_zero_cmp = true;
                }
                if t.starts_with("ret ") {
                    entry.has_ret = true;
                }
                if t.starts_with("br ") || t.starts_with("switch ") || t.starts_with("i32 ") {
                    let mut it = t.split_whitespace();
                    while let Some(w) = it.next() {
                        if w == "label" {
                            if let Some(next) = it.next() {
                                let tgt = next
                                    .trim_start_matches('%')
                                    .trim_end_matches(|c: char| c == ',' || c == ']');
                                entry.succs.push(tgt.to_string());
                            }
                        }
                    }
                }
            }
            // Fail immediately on any unresolved CFG label target.
            for (lbl, blk) in &blocks {
                for s in &blk.succs {
                    assert!(
                        blocks.contains_key(s),
                        "unresolved CFG label %{s} referenced from block %{lbl}:\n{dis}"
                    );
                }
            }
            ParsedCfg { order, blocks }
        };
        let can_reach_ret_without_sync = |cfg: &ParsedCfg, starts: &[String]| -> bool {
            let mut seen = std::collections::HashSet::new();
            let mut stack: Vec<String> = starts.to_vec();
            while let Some(b) = stack.pop() {
                if !seen.insert(b.clone()) {
                    continue;
                }
                let blk = cfg
                    .blocks
                    .get(&b)
                    .unwrap_or_else(|| panic!("unresolved start/target CFG label %{b}"));
                if blk.has_sync {
                    continue;
                }
                if blk.has_ret {
                    return true;
                }
                for s in &blk.succs {
                    stack.push(s.clone());
                }
            }
            false
        };

        // (a) Non-multiple-of-32 thread counts (`33, 63, 65, 96`) with `S_BARRIER` + cross-half exchange:
        //     `compute_gate` MUST keep `leave = false` so OOB lanes never early-exit before `GROUP_SYNC`.
        let clamped_code = [
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 256)]), // v2 = tid
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 10), ("SRC0", 256 + 2), ("SRC1", 160)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 10)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        for threads in [33u32, 63, 65, 96] {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let cfg = super::super::cfg::Cfg::build(&clamped_code).expect("cfg");
            let empty_wl = std::collections::BTreeMap::new();
            let empty_be = std::collections::BTreeMap::new();
            let spin_ctx = super::SpinExchangeCtx {
                uses_spin: true,
                track_global_order: false,
                whole_live: &empty_wl,
                batch_end: &empty_be,
            };
            let empty_seeds: super::super::waterfall::WaterfallSeeds = Default::default();
            assert!(
                matches!(
                    super::cfg_compute_partner_present_safe(&cfg, &cs, &empty_seeds, &spin_ctx),
                    Some(super::ComputePartnerPlan::Present(_))
                ),
                "{threads}t clamped shader must qualify for Partner::Present"
            );
            let k = kernel::translate_compute(&clamped_code, split_opts, &cs).expect("translate clamped");
            validate::validate(&k.dxil).expect("validate clamped");
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&k.dxil).expect("disasm clamped");
                assert!(
                    dis.contains("dx.op.barrier(i32 80, i32 9)") && !dis.contains("@ucl_xc") && !dis.contains("@ucl_bar"),
                    "{threads}t clamped shader must use Partner::Present GROUP_SYNC:\n{dis}"
                );
                let pcfg = parse_main_cfg(&dis);
                // Entry may have a workgroup-uniform 1D folded-dispatch guard (`groupId < group_x`)
                // branching `(active_group_body, exit_ret)`; once inside `active_group_body`,
                // EVERY lane (including OOB clamped lanes!) MUST reach `GROUP_SYNC` before `ret`.
                let body_start = pcfg.blocks["entry"]
                    .succs
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "entry".to_string());
                assert!(
                    !can_reach_ret_without_sync(&pcfg, &[body_start.clone()]),
                    "{threads}t clamped shader must NEVER have an OOB early-exit path from %{body_start} bypassing GROUP_SYNC:\n{dis}"
                );
            }
        }

        // (b) Two unequal-trip divergent sync-free loops BEFORE a uniform synchronized loop (`128t`):
        //     both sync-free loop headers MUST get post-loop break targets (never jumping to `exit`)
        //     so budget exhaustion on either loop still reconverges before the downstream `GROUP_SYNC`.
        let loop1_body = [
            ins("S_SUB_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)]),
            ins("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 128)]),
        ]
        .concat();
        let back1 = (-((loop1_body.len() as i64 + 4) / 4)) as u16 as u64;
        let loop2_body = [
            ins("S_SUB_U32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 9), ("SSRC1", 129)]),
            ins("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 9), ("SSRC1", 128)]),
        ]
        .concat();
        let back2 = (-((loop2_body.len() as i64 + 4) / 4)) as u16 as u64;
        let sync_loop_body = [
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 11), ("SRC0", 256), ("SRC1", 160)]),
            ins("S_SUB_U32", "ENC_SOP2", &[("SDST", 12), ("SSRC0", 12), ("SSRC1", 129)]),
            ins("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 12), ("SSRC1", 128)]),
        ]
        .concat();
        let back_sync = (-((sync_loop_body.len() as i64 + 4) / 4)) as u16 as u64;

        let mut dbl_code = [
            // Wave-divergent trip count 1 (`s8 = (tid >> 6) + 2`, differs across waves)
            ins("V_LSHRREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 134), ("VSRC1", 0)]),
            ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256 + 1)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 130)]),
        ]
        .concat();
        dbl_code.extend_from_slice(&loop1_body);
        dbl_code.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back1)], None).unwrap());
        dbl_code.extend_from_slice(&[
            // Wave-divergent trip count 2 (`s9 = (tid >> 6) + 4`, unequal trip count)
            ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 256 + 1)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 9), ("SSRC1", 132)]),
        ].concat());
        dbl_code.extend_from_slice(&loop2_body);
        dbl_code.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back2)], None).unwrap());
        dbl_code.extend_from_slice(&ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 131)]));
        dbl_code.extend_from_slice(&sync_loop_body);
        dbl_code.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_sync)], None).unwrap());
        dbl_code.extend_from_slice(&[
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 11)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat());

        let cs128 = CsInterface { threads: [128, 1, 1], tid_components: 1, ..Default::default() };
        let dbl_cfg = super::super::cfg::Cfg::build(&dbl_code).expect("dbl_cfg");
        let empty_wl = std::collections::BTreeMap::new();
        let empty_be = std::collections::BTreeMap::new();
        let spin_ctx = super::SpinExchangeCtx {
            uses_spin: true,
            track_global_order: false,
            whole_live: &empty_wl,
            batch_end: &empty_be,
        };
        let empty_seeds: super::super::waterfall::WaterfallSeeds = Default::default();
        let plan = super::cfg_compute_partner_present_safe(&dbl_cfg, &cs128, &empty_seeds, &spin_ctx);
        match plan {
            Some(super::ComputePartnerPlan::Present(ref breaks)) => {
                assert_eq!(
                    breaks.len(),
                    2,
                    "both unequal-trip divergent sync-free loops must have post-loop break targets (got {breaks:?})"
                );
                for (&hdr, &brk) in breaks {
                    assert_ne!(hdr, brk, "break target must be a post-loop reconvergence block");
                }
            }
            other => panic!("expected ComputePartnerPlan::Present with 2 break targets, got {other:?}"),
        }
        let k_dbl = kernel::translate_compute(&dbl_code, split_opts, &cs128).expect("translate double-loop");
        validate::validate(&k_dbl.dxil).expect("validate double-loop");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k_dbl.dxil).expect("disasm double-loop");
            assert!(
                dis.contains("dx.op.barrier(i32 80, i32 9)") && !dis.contains("@ucl_xc") && !dis.contains("@ucl_bar"),
                "double-loop shader must use Partner::Present GROUP_SYNC:\n{dis}"
            );
            let pcfg = parse_main_cfg(&dis);
            let ret_lbl = pcfg
                .order
                .iter()
                .find(|lbl| pcfg.blocks[*lbl].has_ret)
                .cloned()
                .expect("double-loop shader must have a ret block");
            // Locate the actual loop budget-guard branches (`icmp eq i32 ..., 0` with 2 successors).
            // `dbl_code` has 2 divergent sync-free loops followed by 1 uniform synchronized loop,
            // so the first two budget blocks correspond to the two divergent sync-free loops (strictly
            // AFTER split setup and the initial `V_READFIRSTLANE` barrier).
            let budget_blocks: Vec<String> = pcfg
                .order
                .iter()
                .filter(|lbl| {
                    let b = &pcfg.blocks[*lbl];
                    b.has_zero_cmp && b.succs.len() == 2 && !b.has_sync
                })
                .cloned()
                .collect();
            assert!(
                budget_blocks.len() >= 3,
                "expected >= 3 loop budget branches (2 divergent + 1 sync loop), found {:?}:\n{dis}",
                budget_blocks
            );
            for (idx, b_lbl) in budget_blocks.iter().take(2).enumerate() {
                let succs = &pcfg.blocks[b_lbl].succs;
                assert!(
                    !succs.iter().any(|s| s == &ret_lbl),
                    "divergent loop #{idx} budget branch %{b_lbl} must not jump directly to ret %{ret_lbl}:\n{dis}"
                );
                assert!(
                    !can_reach_ret_without_sync(&pcfg, succs),
                    "divergent loop #{idx} budget successors {succs:?} must hit downstream GROUP_SYNC before ret:\n{dis}"
                );
            }
            // Negative fixture (`#2188`/`#2189`): rerouting one divergent budget exit edge directly to
            // `ret` MUST be caught by `can_reach_ret_without_sync`.
            let mut neg_cfg = pcfg.clone();
            let first_budget = &budget_blocks[0];
            neg_cfg.blocks.get_mut(first_budget).unwrap().succs[0] = ret_lbl.clone();
            let neg_succs = neg_cfg.blocks[first_budget].succs.clone();
            assert!(
                can_reach_ret_without_sync(&neg_cfg, &neg_succs),
                "negative fixture with budget exit rerouted to %{ret_lbl} must be rejected by checker"
            );
        }
    }

    #[test]
    fn safe_barrier_sync_timeout_decrements_arrived_without_premature_gen_advance_and_exits_compute() {
        use crate::gpu::recomp::{runner, KERNEL_SGPRS};

        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        let split_opts = split_opts();

        // 256-thread (4 console waves = 8 hardware wave32s) LDS compute shader where:
        // - Wave 0 early-exits (`S_ENDPGM`) BEFORE `S_BARRIER`,
        // - Wave 1 executes a delay loop, writes `LDS[0] = 0xCAFE_1234`, then reaches `S_BARRIER`,
        // - Waves 2 & 3 wait at `S_BARRIER` and read `LDS[0]`.
        let early_exit_blk = ins("S_ENDPGM", "ENC_SOPP", &[]);
        let delay_body = [
            ins("S_SUB_U32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 9), ("SSRC1", 129)]),
            ins("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 9), ("SSRC1", 128)]),
        ]
        .concat();
        let delay_back = (-((delay_body.len() as i64 + 4) / 4)) as u16 as u64;
        let mut writer_blk = encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 9), ("SSRC0", 255)], Some(256)).unwrap();
        writer_blk.extend_from_slice(&delay_body);
        writer_blk.extend_from_slice(&encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", delay_back)], None).unwrap());
        writer_blk.extend_from_slice(&[
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)]),
            encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 255)], Some(0xCAFE_1234)).unwrap(),
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 2), ("DATA0", 3)]),
        ].concat());

        let mut code = [
            ins("S_LSHR_B32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 0), ("SSRC1", 134)]),
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 128)]),
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (early_exit_blk.len() / 4) as u64)]),
        ]
        .concat();
        code.extend_from_slice(&early_exit_blk);
        code.extend_from_slice(&[
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 129)]),
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (writer_blk.len() / 4) as u64)]),
        ].concat());
        code.extend_from_slice(&writer_blk);
        code.extend_from_slice(&[
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)]),
            ins("DS_READ_B32", "ENC_DS", &[("VDST", 4), ("ADDR", 2)]),
            ins("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat());

        let cs256 = CsInterface {
            threads: [256, 1, 1],
            user_sgprs: 0,
            tgid: [false; 3],
            tg_size: true,
            tid_components: 1,
            lds_bytes: Some(4096),
        };
        let k = {
            let _cl = recomp::emit::set_x64_compute_linearize_for_test(false);
            kernel::translate_compute(&code, split_opts, &cs256).expect("translate safe_barrier compute")
        };
        validate::validate(&k.dxil).expect("validate safe_barrier compute");

        // Minimal straight-line `S_BARRIER` + `GLOBAL_STORE_DWORD` forced onto `safe_barrier_sync`
        // to verify Compute timeout branches cleanly to `xdead_target()` before post-barrier stores.
        let min_code = [
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 0), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let k_min = {
            let _pp = recomp::emit::set_x64_partner_present_verified_for_test(false);
            let _ubs = recomp::emit::set_x64_uniform_barrier_sync_for_test(false);
            let _cl = recomp::emit::set_x64_compute_linearize_for_test(false);
            kernel::translate_compute(&min_code, split_opts, &cs(false)).expect("translate min safe_barrier")
        };
        validate::validate(&k_min.dxil).expect("validate min safe_barrier");

        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k_min.dxil).expect("disasm min safe_barrier");
            let main_body = dis
                .split("define void @main(")
                .nth(1)
                .and_then(|s| s.split("\n}\n").next())
                .unwrap_or(&dis);
            assert!(
                main_body.matches("cmpxchg ").count() >= 3,
                "safe_barrier_sync/exit must emit single-word packed CAS for arrival, timeout withdrawal, and exit:\n{dis}"
            );
            assert!(
                main_body.contains("16777216"),
                "safe_barrier_sync must use 1<<24 (16777216) poll timeout budget:\n{dis}"
            );
            assert!(
                main_body.contains("1664525") && main_body.contains("1013904223"),
                "safe_barrier_sync loop-free LCG backoff must survive Module::optimize():\n{dis}"
            );
            assert!(
                main_body.lines().any(|l| l.contains("icmp uge i32 ") && l.ends_with(", 256")),
                "safe_barrier_sync packed CAS loops must be bounded to 256 retries:\n{dis}"
            );
            assert!(
                main_body.contains("lshr i32 ") && main_body.contains(", 16")
                    && main_body.contains("and i32 ") && main_body.contains(", 65280"),
                "safe_barrier_sync must pack (gen<<16)|(alive<<8)|arrived into a single state word:\n{dis}"
            );
            let after_rlf = main_body
                .rsplit("dx.op.waveReadLaneFirst.i32")
                .next()
                .expect("okf waveReadLaneFirst in safe_barrier_sync");
            assert!(
                after_rlf.contains("dx.op.rawBufferStore"),
                "expected post-barrier rawBufferStore after okf waveReadLaneFirst:\n{dis}"
            );
            let before_store = after_rlf
                .split("dx.op.rawBufferStore")
                .next()
                .expect("rawBufferStore after safe_barrier_sync");
            assert!(
                before_store.contains("br i1 "),
                "Compute safe_barrier_sync timeout must branch to xdead_target() before post-barrier stores:\n{dis}"
            );
        }

        if runner::wave32_supported() == Ok(true) {
            let init = vec![0xDEAD_BEEFu32; 256];
            let out = runner::dispatch(&k.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &init).unwrap();
            assert!(
                out[0..64].iter().all(|&v| v == 0xDEAD_BEEF),
                "early-exiting wave 0 must leave output untouched"
            );
            assert!(
                out[64..256].iter().all(|&v| v == 0xCAFE_1234),
                "surviving waves must all observe post-barrier LDS write 0xCAFE_1234 (no premature gen advance)"
            );
        }
    }

    #[test]
    fn safe_barrier_packed_state_model_prevents_early_release_under_all_interleavings() {
        let pack = |gen: u32, alive: u32, arr: u32| -> u32 {
            ((gen & super::BAR_GEN_MASK) << super::BAR_GEN_SHIFT)
                | ((alive & super::BAR_ARR_MASK) << super::BAR_ALIVE_SHIFT)
                | (arr & super::BAR_ARR_MASK)
        };
        let unpack = |w: u32| -> (u32, u32, u32) {
            (
                w >> super::BAR_GEN_SHIFT,
                (w & super::BAR_ALIVE_MASK) >> super::BAR_ALIVE_SHIFT,
                w & super::BAR_ARR_MASK,
            )
        };
        let cas = |state: &mut u32, expected: u32, desired: u32| -> u32 {
            let orig = *state;
            if orig == expected {
                *state = desired;
            }
            orig
        };
        // Exact mirror of `Lw::emit_safe_barrier_dec_alive` (`safe_barrier_exit` & arrival-exhaust recovery).
        let desired_dec_alive = |cur: u32| -> u32 {
            let (gen, alive, arr) = unpack(cur);
            let new_alive = alive.saturating_sub(1);
            let advance = new_alive == 0 || arr >= new_alive;
            let next_gen = (gen + 1) & super::BAR_GEN_MASK;
            if advance {
                pack(next_gen, new_alive, 0)
            } else {
                pack(gen, new_alive, arr)
            }
        };
        // Exact mirror of `Lw::safe_barrier_sync` Phase 1 arrival CAS.
        let desired_arrive = |cur: u32| -> (u32, bool, u32) {
            let (gen, alive, arr) = unpack(cur);
            let new_arr = arr + 1;
            let advance = alive == 0 || new_arr >= alive;
            let next_gen = (gen + 1) & super::BAR_GEN_MASK;
            let desired = if advance {
                pack(next_gen, alive, 0)
            } else {
                pack(gen, alive, new_arr)
            };
            (desired, advance, gen)
        };
        // Exact mirror of `Lw::safe_barrier_sync` Phase 3 timeout CAS.
        // Returns `None` for Case A (`cur_gen != my_gen`, generation already legitimately advanced),
        // or `Some(desired)` for Case B (simultaneous atomic `alive - 1` and `arrived - 1`).
        let desired_timeout = |cur: u32, my_gen: u32| -> Option<u32> {
            let (cur_gen, alive, arr) = unpack(cur);
            if cur_gen != my_gen {
                return None;
            }
            let new_alive = alive.saturating_sub(1);
            let rem_arr = arr.saturating_sub(1);
            let advance = new_alive == 0 || rem_arr >= new_alive;
            let next_gen = (my_gen + 1) & super::BAR_GEN_MASK;
            Some(if advance {
                pack(next_gen, new_alive, 0)
            } else {
                pack(my_gen, new_alive, rem_arr)
            })
        };
        let arrive = |state: &mut u32| -> (bool, u32) {
            let mut cur = *state;
            for _ in 0..super::BAR_CAS_MAX_RETRIES {
                let (desired, advance, gen) = desired_arrive(cur);
                let orig = cas(state, cur, desired);
                if orig == cur {
                    return (advance, gen);
                }
                cur = orig;
            }
            panic!("uncontended arrival CAS must succeed");
        };
        let poll_released = |state: u32, my_gen: u32| -> bool {
            (state >> super::BAR_GEN_SHIFT) != my_gen
        };
        let exit_wave = |state: &mut u32, wave_alive: &mut bool, mut cur: u32| {
            if !*wave_alive {
                return;
            }
            *wave_alive = false;
            for _ in 0..super::BAR_CAS_MAX_RETRIES {
                let desired = desired_dec_alive(cur);
                let orig = cas(state, cur, desired);
                if orig == cur {
                    return;
                }
                cur = orig;
            }
            panic!("bounded exit CAS must succeed");
        };
        let timeout_wave = |state: &mut u32, wave_alive: &mut bool, my_gen: u32, mut cur: u32| -> bool {
            for _ in 0..super::BAR_CAS_MAX_RETRIES {
                let Some(desired) = desired_timeout(cur, my_gen) else {
                    // Case A: generation already legitimately advanced -> succeed, keep wave alive.
                    return true;
                };
                let orig = cas(state, cur, desired);
                if orig == cur {
                    // Case B: atomic withdrawal succeeded -> fail-closed.
                    *wave_alive = false;
                    return false;
                }
                cur = orig;
            }
            if (cur >> super::BAR_GEN_SHIFT) != my_gen {
                return true;
            }
            *wave_alive = false;
            false
        };

        // 1. 3 waves (A & B arrived, C late): A times out -> B MUST remain blocked on `gen`
        //    (no premature advance!), then C arrives -> `gen` advances atomically and releases B & C.
        {
            let mut state = pack(0, 3, 0);
            let (mut a_alive, b_alive, c_alive) = (true, true, true);
            let (a_adv, a_gen) = arrive(&mut state);
            let (b_adv, b_gen) = arrive(&mut state);
            assert!(!a_adv && !b_adv && a_gen == 0 && b_gen == 0);
            assert_eq!(unpack(state), (0, 3, 2));
            assert!(!poll_released(state, b_gen));

            let cur = state;
            let a_ok = timeout_wave(&mut state, &mut a_alive, a_gen, cur);
            assert!(!a_ok && !a_alive);
            assert_eq!(unpack(state), (0, 2, 1));
            assert!(
                !poll_released(state, b_gen),
                "polling wave B MUST remain blocked after wave A times out while C is late"
            );
            // A reaching `tail` after timeout must be a no-op because `VAR_BAR_ALIVE == 0`.
            let cur = state;
            exit_wave(&mut state, &mut a_alive, cur);
            assert_eq!(unpack(state), (0, 2, 1));
            assert!(!poll_released(state, b_gen));

            // Late wave C finishes LDS writes and arrives -> atomically releases B & C.
            assert!(b_alive && c_alive);
            let (c_adv, c_gen) = arrive(&mut state);
            assert!(c_adv && c_gen == 0);
            assert_eq!(unpack(state), (1, 2, 0));
            assert!(poll_released(state, b_gen));
        }

        // 2. Two simultaneous timeouts (A & B both time out while C is late):
        //    `alive: 3->2->1`, `arr: 2->1->0`, `gen` does NOT advance prematurely -> C arrives -> advances.
        {
            let mut state = pack(0, 3, 0);
            let (mut a_alive, mut b_alive) = (true, true);
            let (_, a_gen) = arrive(&mut state);
            let (_, b_gen) = arrive(&mut state);
            let stale = state;
            assert_eq!(unpack(stale), (0, 3, 2));

            // Both A and B observe `stale` simultaneously; A commits first, B retries from `orig`.
            let a_ok = timeout_wave(&mut state, &mut a_alive, a_gen, stale);
            assert!(!a_ok && !a_alive);
            assert_eq!(unpack(state), (0, 2, 1));

            let b_ok = timeout_wave(&mut state, &mut b_alive, b_gen, stale);
            assert!(!b_ok && !b_alive);
            assert_eq!(unpack(state), (0, 1, 0));
            assert_eq!(state >> super::BAR_GEN_SHIFT, 0, "gen must NOT advance while C is still late");

            let (c_adv, _) = arrive(&mut state);
            assert!(c_adv);
            assert_eq!(unpack(state), (1, 1, 0));
        }

        // 3. Concurrent `safe_barrier_exit` by wave D + timeout by wave A while C is late
        //    under BOTH CAS commit orders -> zero premature release of waiting wave B!
        for d_commits_first in [true, false] {
            let mut state = pack(0, 4, 0);
            let (mut a_alive, mut d_alive) = (true, true);
            let (_, a_gen) = arrive(&mut state);
            let (_, b_gen) = arrive(&mut state);
            let stale = state;
            assert_eq!(unpack(stale), (0, 4, 2));

            if d_commits_first {
                exit_wave(&mut state, &mut d_alive, stale);
                assert_eq!(unpack(state), (0, 3, 2));
                assert!(!poll_released(state, b_gen));
                let a_ok = timeout_wave(&mut state, &mut a_alive, a_gen, stale);
                assert!(!a_ok && !a_alive);
                assert_eq!(unpack(state), (0, 2, 1));
                assert!(!poll_released(state, b_gen));
            } else {
                let a_ok = timeout_wave(&mut state, &mut a_alive, a_gen, stale);
                assert!(!a_ok && !a_alive);
                assert_eq!(unpack(state), (0, 3, 1));
                assert!(!poll_released(state, b_gen));
                exit_wave(&mut state, &mut d_alive, stale);
                assert_eq!(unpack(state), (0, 2, 1));
                assert!(!poll_released(state, b_gen));
            }

            let (c_adv, _) = arrive(&mut state);
            assert!(c_adv);
            assert_eq!(unpack(state), (1, 2, 0));
            assert!(poll_released(state, b_gen));
        }

        // 3c. `safe_barrier_exit` by wave D releasing waiting waves A & B (no late wave C)
        //     racing with A's timeout -> A observes `cur_gen != my_gen` and stays alive.
        {
            let mut state = pack(0, 3, 0);
            let (mut a_alive, mut d_alive) = (true, true);
            let (_, a_gen) = arrive(&mut state);
            let (_, b_gen) = arrive(&mut state);
            let stale = state;
            exit_wave(&mut state, &mut d_alive, stale);
            assert_eq!(unpack(state), (1, 2, 0));
            assert!(poll_released(state, b_gen));
            let a_ok = timeout_wave(&mut state, &mut a_alive, a_gen, stale);
            assert!(a_ok && a_alive, "raced timeout must succeed without clearing alive");
            assert_eq!(unpack(state), (1, 2, 0));
        }

        // 4. Timeout racing with legitimate last-wave arrival (`cur_gen != my_gen`):
        //    wave A observes `cur_gen != my_gen` and succeeds without decrementing `alive`,
        //    even if wave B has already entered the next generation barrier.
        {
            let mut state = pack(0, 2, 0);
            let mut a_alive = true;
            let (_, a_gen) = arrive(&mut state);
            let stale = state;
            assert_eq!(unpack(stale), (0, 2, 1));

            // Wave B arrives legitimately -> advances `gen 0 -> 1`, then even arrives at `gen = 1`.
            let (b_adv0, _) = arrive(&mut state);
            assert!(b_adv0);
            assert_eq!(unpack(state), (1, 2, 0));
            let (b_adv1, b_gen1) = arrive(&mut state);
            assert!(!b_adv1 && b_gen1 == 1);
            assert_eq!(unpack(state), (1, 2, 1));

            // Wave A executes timeout CAS using stale `(0, 2, 1)` -> CAS fails with `(1, 2, 1)`,
            // sees `cur_gen = 1 != a_gen = 0`, succeeds WITHOUT decrementing `alive`!
            let a_ok = timeout_wave(&mut state, &mut a_alive, a_gen, stale);
            assert!(a_ok && a_alive);
            assert_eq!(unpack(state), (1, 2, 1));

            // Wave A then completes barrier `gen = 1` cleanly with wave B.
            let (a_adv1, _) = arrive(&mut state);
            assert!(a_adv1);
            assert_eq!(unpack(state), (2, 2, 0));
            assert!(poll_released(state, b_gen1));
        }

        // 5. 16-bit generation wraparound `0xFFFF -> 0x0000` (including timeout while late wave
        //    runs, wraparound release, and subsequent `0x0000 -> 0x0001` cycle).
        {
            let mut state = pack(0xFFFF, 3, 0);
            let mut a_alive = true;
            let (a_adv, a_gen) = arrive(&mut state);
            let (b_adv, b_gen) = arrive(&mut state);
            assert!(!a_adv && !b_adv && a_gen == 0xFFFF && b_gen == 0xFFFF);

            let cur = state;
            let a_ok = timeout_wave(&mut state, &mut a_alive, a_gen, cur);
            assert!(!a_ok && !a_alive);
            assert_eq!(unpack(state), (0xFFFF, 2, 1));
            assert!(!poll_released(state, b_gen));

            let (c_adv, c_gen) = arrive(&mut state);
            assert!(c_adv && c_gen == 0xFFFF);
            assert_eq!(unpack(state), (0x0000, 2, 0));
            assert!(poll_released(state, b_gen));

            let (b_adv2, b_gen2) = arrive(&mut state);
            assert!(!b_adv2 && b_gen2 == 0x0000);
            let (c_adv2, _) = arrive(&mut state);
            assert!(c_adv2);
            assert_eq!(unpack(state), (0x0001, 2, 0));
            assert!(poll_released(state, b_gen2));
        }

        // 6. Explicit fail-closed semantics on CAS retry exhaustion:
        //    (a) Arrival CAS exhaustion never increments `arrived`; recovery decrements only `alive`.
        //    (b) Timeout CAS exhaustion while `cur_gen == my_gen` fails closed (`ok = false`, `alive = false`),
        //        whereas a last-retry race where `cur_gen != my_gen` still succeeds cleanly.
        {
            let mut state = pack(0, 3, 0);
            let (_, b_gen) = arrive(&mut state);
            assert_eq!(unpack(state), (0, 3, 1));
            // Simulate wave A exhausting 256 arrival CAS retries (never incremented `arr`):
            let mut a_alive = true;
            let cur = state;
            exit_wave(&mut state, &mut a_alive, cur);
            assert!(!a_alive);
            assert_eq!(unpack(state), (0, 2, 1));
            assert!(!poll_released(state, b_gen));
            // Wave C arrives -> releases B cleanly with uncorrupted `arr`.
            let (c_adv, _) = arrive(&mut state);
            assert!(c_adv);
            assert_eq!(unpack(state), (1, 2, 0));
            assert!(poll_released(state, b_gen));

            // Timeout retry exhaustion: 256 failed CAS attempts with `cur_gen == my_gen` fails closed.
            let mut cur = pack(0, 3, 2);
            let mut t_alive = true;
            let mut ok = false;
            for _ in 0..super::BAR_CAS_MAX_RETRIES {
                if (cur >> super::BAR_GEN_SHIFT) != 0 {
                    ok = true;
                    break;
                }
                // Adversarial concurrent state churn keeping `cur_gen == 0`.
                cur = pack(0, 3, 2);
            }
            if !ok && (cur >> super::BAR_GEN_SHIFT) != 0 {
                ok = true;
            }
            if !ok {
                t_alive = false;
            }
            assert!(!ok && !t_alive, "timeout CAS exhaustion with unchanged gen must fail closed");

            // Last-retry race where the 256th CAS returns `orig` with `cur_gen != my_gen` succeeds.
            let mut cur_raced = pack(0, 2, 1);
            let mut r_alive = true;
            let mut r_ok = false;
            for attempt in 0..super::BAR_CAS_MAX_RETRIES {
                if (cur_raced >> super::BAR_GEN_SHIFT) != 0 {
                    r_ok = true;
                    break;
                }
                cur_raced = if attempt + 1 == super::BAR_CAS_MAX_RETRIES {
                    pack(1, 2, 0)
                } else {
                    pack(0, 2, 1)
                };
            }
            if !r_ok && (cur_raced >> super::BAR_GEN_SHIFT) != 0 {
                r_ok = true;
            }
            if !r_ok {
                r_alive = false;
            }
            assert!(r_ok && r_alive, "last-retry gen advance must still succeed without clearing alive");
        }
    }

    #[test]
    fn spin_exchange_exit_bit_escapes_partner_exit_in_one_poll_and_preserves_completed_exchange_race() {
        use crate::gpu::recomp::{runner, KERNEL_SGPRS};

        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        let split_opts = split_opts();

        // (a) RDNA2 split-wave64 `Partner::Spin` compute shader performing cross-half `V_READLANE_B32`
        //     exchanges across 256 threads (4 console waves = 8 hardware wave32s).
        let spin_code = [
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 10), ("SRC0", 256), ("SRC1", 165)]), // lane 37
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 11), ("SRC0", 256), ("SRC1", 133)]), // lane 5
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 12), ("SSRC0", 10), ("SSRC1", 11)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 12)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let cs256 = CsInterface {
            threads: [256, 1, 1],
            tid_components: 1,
            ..Default::default()
        };
        let k_spin = {
            let _pp = recomp::emit::set_x64_partner_present_verified_for_test(false);
            let _cl = recomp::emit::set_x64_compute_linearize_for_test(false);
            kernel::translate_compute(&spin_code, split_opts, &cs256).expect("translate spin compute")
        };
        validate::validate(&k_spin.dxil).expect("validate spin compute");

        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k_spin.dxil).expect("disasm spin compute");
            let main_body = dis
                .split("define void @main(")
                .nth(1)
                .and_then(|s| s.split("\n}\n").next())
                .unwrap_or(&dis);
            assert!(
                main_body.contains("atomicrmw or i32 addrspace(3)*") && main_body.contains(", i32 1073741824"),
                "spin_exchange_exit must publish SPIN_XC_EXIT (0x4000_0000 = 1073741824) via atomicrmw or:\n{dis}"
            );
            assert!(
                main_body.contains("dx.op.barrier(i32 80, i32 8)"),
                "spin_exchange_exit must emit TGSM_FENCE (barrier mode 8):\n{dis}"
            );
            let pos_mask = main_body
                .find(", 1073741823")
                .expect("COUNT_MASK (0x3FFF_FFFF = 1073741823) must mask poll count");
            let pos_exit = main_body
                .find(", 1073741824")
                .expect("EXIT (0x4000_0000 = 1073741824) must be checked in poll loop");
            assert!(
                pos_mask < pos_exit,
                "spin_exchange must check (c & COUNT_MASK) >= need BEFORE (c & EXIT) != 0:\n{dis}"
            );
            assert!(
                main_body.contains("phi i32")
                    && main_body.contains("mul i32 ")
                    && main_body.contains("1664525")
                    && main_body.contains("1013904223")
                    && main_body.contains("16777216"),
                "loop-free 8-step LCG backoff + 1<<24 budget must survive Module::optimize():\n{dis}"
            );
        }

        // (b) Direct `Lw` test where Half 1 (`upper`) exits immediately via `spin_exchange_exit()`
        //     without entering `exchange()`, while Half 0 (`!upper`) calls `exchange()`: Half 0 must
        //     escape on `SPIN_XC_EXIT` in 1 poll to `xdead_exit` with `VAR_XDEAD == 1`.
        let cs64 = CsInterface {
            threads: [64, 1, 1],
            tid_components: 1,
            ..Default::default()
        };
        let mut lw = super::super::lower::Lw::new(
            &[],
            &Default::default(),
            split_opts,
            &kernel::Entry::Compute(cs64),
        );
        assert_eq!(lw.partner, super::super::lower::Partner::Spin);
        let (tid, _) = lw.setup_lanes_compute([64, 1, 1], false);
        let mem = lw.mems[0];
        let exit = lw.block(None);
        let half0 = lw.block(Some(1));
        lw.xdead_exit = Some(exit);
        let up = lw.upper;
        lw.cond_br(up, exit, half0);

        lw.s.m.set_block(half0);
        let payload = lw.c(0xDEAD_1234);
        let got = lw.exchange(payload);
        let one = lw.c(1);
        let mark = lw.or(got, one);
        let off0 = lw.shlc(tid, 2);
        lw.s.raw_store(mem, off0, &[mark]);
        lw.br(exit);

        lw.xdead_exit = None;
        lw.s.m.set_block(exit);
        lw.seal(exit);
        lw.spin_exchange_exit();
        let dead = lw.rd(super::super::lower::VAR_XDEAD);
        let off = lw.shlc(tid, 2);
        let out_off = lw.addc(off, 64 * 4);
        lw.s.raw_store(mem, out_off, &[dead]);
        lw.s.m.ret();
        let escape_kernel = lw
            .finish([64, 1, 1], 32)
            .expect("build spin_exchange_exit escape shader");
        validate::validate(&escape_kernel.dxil).expect("validate spin_exchange_exit escape shader");

        if runner::wave32_supported() == Ok(true) {
            // Completed exchange race: all 4 console waves (256 threads) must see exact partner lanes
            // even when the faster half reaches `tail` and sets `SPIN_XC_EXIT` immediately after its exchange.
            let out_ok = runner::dispatch(&k_spin.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &[0u32; 256]).unwrap();
            for tid in 0..256usize {
                let base = (tid / 64) as u32 * 64;
                let want = (base + 37) + (base + 5);
                assert_eq!(out_ok[tid], want, "completed exchange race mismatch at tid={tid}");
            }

            // Partner early-exit escape: Half 0 must observe `SPIN_XC_EXIT` and exit to `xdead_exit`
            // without executing the post-exchange store.
            let mut init = vec![0xAAAA_BBBBu32; 128];
            init[64..128].fill(0xFFFF_FFFF);
            let out_esc = runner::dispatch(&escape_kernel.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &init).unwrap();
            assert!(
                out_esc[0..32].iter().all(|&v| v == 0xAAAA_BBBB),
                "Half 0 must jump to xdead_exit upon SPIN_XC_EXIT without storing post-exchange sentinel"
            );
            assert!(
                out_esc[64..96].iter().all(|&v| v == 1),
                "Half 0 must record VAR_XDEAD == 1 after SPIN_XC_EXIT escape"
            );
            assert!(
                out_esc[96..128].iter().all(|&v| v == 0),
                "Half 1 exited cleanly with VAR_XDEAD == 0"
            );
        }
    }

    #[test]
    fn compute_linearize_handles_s_barrier_lds_32k_tgsm_2d_tid_early_end_and_readonly_ds() {
        use crate::gpu::recomp::{runner, KERNEL_SGPRS};

        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        let split_opts = split_opts();

        // (a) Non-compact split-wave64 2D `[8, 16, 1]` compute shader with:
        //     - early `S_ENDPGM` on Wave 0 (`flat 0..63`),
        //     - divergent `SyncLoop` on Wave 1 (`flat 64..127`) containing `DS_WRITE_B32` + `S_BARRIER` + `DS_READ_B32`,
        //     - LDS storage (`ucl_lds[8192]` = 32,768 B cap -> `dm_loop_any` carved INSIDE `ucl_lds`).
        let w0_early = [
            encode("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 255), ("VSRC1", 2)], Some(1000)).unwrap(),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 256 + 3)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let loop_body = [
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 8), ("SRC0", 10), ("VSRC1", 2)]),
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 3), ("DATA0", 8)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("V_XOR_B32", "ENC_VOP2", &[("VDST", 9), ("SRC0", 160), ("VSRC1", 2)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 9), ("SRC0", 130), ("VSRC1", 9)]),
            ins("DS_READ_B32", "ENC_DS", &[("VDST", 10), ("ADDR", 9)]),
            ins("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 256 + 5), ("VSRC1", 10)]),
            ins("S_SUB_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 129)]),
            ins("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 128)]),
        ]
        .concat();
        let loop_back = (-((loop_body.len() as i64 + 4) / 4)) as u16 as u64;
        let mut code = [
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 131), ("VSRC1", 1)]), // v1 * 8
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 256 + 2), ("VSRC1", 0)]), // flat = v1 * 8 + v0
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 130), ("VSRC1", 2)]), // flat * 4
            ins("S_LSHR_B32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 0), ("SSRC1", 134)]), // wave = tg_size >> 6
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 128)]),
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (w0_early.len() / 4) as u64)]),
        ]
        .concat();
        code.extend_from_slice(&w0_early);
        code.extend_from_slice(&[
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 131)]), // 3 iterations
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 128)]),
        ].concat());
        code.extend_from_slice(&loop_body);
        code.extend_from_slice(&encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", loop_back)], None).unwrap());
        code.extend_from_slice(&[
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 256 + 3)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 5), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat());

        let cs_2d = CsInterface {
            threads: [8, 16, 1],
            user_sgprs: 0,
            tgid: [false; 3],
            tg_size: true,
            tid_components: 2,
            lds_bytes: Some(4096),
        };
        let cfg = super::super::cfg::Cfg::build(&code).expect("2d linearize cfg");
        let empty_wl = std::collections::BTreeMap::new();
        let empty_be = std::collections::BTreeMap::new();
        let spin_ctx = super::SpinExchangeCtx {
            uses_spin: true,
            track_global_order: false,
            whole_live: &empty_wl,
            batch_end: &empty_be,
        };
        let empty_seeds: super::super::waterfall::WaterfallSeeds = Default::default();
        assert!(
            super::plan_linearize(
                &cfg,
                128,
                true,
                true,
                super::LinearizeBarrierMode::Reject,
                1u128 << 0,
                &empty_seeds,
                &spin_ctx,
            )
            .is_none(),
            "LinearizeBarrierMode::Reject must keep rejecting S_BARRIER for DirectMesh"
        );
        let items = super::plan_linearize(
            &cfg,
            128,
            true,
            true,
            super::LinearizeBarrierMode::Linearize,
            1u128 << 0,
            &empty_seeds,
            &spin_ctx,
        )
        .expect("Compute linearization plan for 2D LDS + S_BARRIER + early S_ENDPGM");
        assert!(
            super::dm_linear_needs_loop_any(&items),
            "early Term::End + divergent SyncLoop must require double-buffered lockstep (uniform_lockstep == false)"
        );

        let k_lin = {
            let _cl = recomp::emit::set_x64_compute_linearize_for_test(true);
            kernel::translate_compute(&code, split_opts, &cs_2d).expect("translate linearized 2D compute")
        };
        validate::validate(&k_lin.dxil).expect("validate linearized 2D compute (TGSM <= 32 KiB)");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k_lin.dxil).expect("disasm linearized 2D compute");
            assert!(
                dis.contains("dx.op.barrier(i32 80, i32 9)")
                    && !dis.contains("@ucl_xc")
                    && !dis.contains("@ucl_bar"),
                "linearized Compute must use Partner::Present GROUP_SYNC with zero @ucl_xc/@ucl_bar:\n{dis}"
            );
            assert!(
                !dis.contains("@ucl_dm_loop_any"),
                "LDS Compute must carve dm_loop_any inside @ucl_lds[8192] to stay <= 32 KiB TGSM:\n{dis}"
            );
            assert!(
                !dis.contains("dx.op.threadIdInGroup"),
                "2D Compute linearization must use flat tid (never thread_id_in_group(0)):\n{dis}"
            );
        }

        if runner::wave32_supported() == Ok(true) {
            let out = runner::dispatch(&k_lin.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &[0u32; 128]).unwrap();
            for flat in 0..64usize {
                assert_eq!(out[flat], flat as u32 + 1000, "wave 0 early-exit mismatch at flat={flat}");
            }
            for flat in 64..128usize {
                let want = 3 * ((flat as u32) ^ 32) + 6;
                assert_eq!(out[flat], want, "wave 1 linearized SyncLoop LDS mismatch at flat={flat}");
            }
        }

        // (b) Read-only `DS_READ_B32` loop (`!writes_lds`): `inst_may_direct_mesh_exchange` keeps
        //     the read-only DS loop as a sync-free `Loop` (not `SyncLoop`) and validates cleanly.
        let ro_loop = [
            ins("DS_READ_B32", "ENC_DS", &[("VDST", 4), ("ADDR", 2)]),
            ins("S_SUB_U32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 9), ("SSRC1", 129)]),
            ins("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 9), ("SSRC1", 128)]),
        ]
        .concat();
        let ro_back = (-((ro_loop.len() as i64 + 4) / 4)) as u16 as u64;
        let bar_arm = ins("S_BARRIER", "ENC_SOPP", &[]);
        let mut ro_code = [
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 130), ("VSRC1", 0)]),
            ins("S_LSHR_B32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 0), ("SSRC1", 134)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 8), ("SSRC1", 129)]),
        ]
        .concat();
        ro_code.extend_from_slice(&ro_loop);
        ro_code.extend_from_slice(&encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", ro_back)], None).unwrap());
        ro_code.extend_from_slice(&[
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 129)]),
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (bar_arm.len() / 4) as u64)]),
        ].concat());
        ro_code.extend_from_slice(&bar_arm);
        ro_code.extend_from_slice(&[
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 256 + 2)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat());

        let cs128_tg = CsInterface {
            threads: [128, 1, 1],
            user_sgprs: 0,
            tgid: [false; 3],
            tg_size: true,
            tid_components: 1,
            lds_bytes: Some(4096),
        };
        let ro_cfg = super::super::cfg::Cfg::build(&ro_code).expect("ro_ds cfg");
        let ro_items = super::plan_linearize(
            &ro_cfg,
            128,
            true,
            true,
            super::LinearizeBarrierMode::Linearize,
            1u128 << 0,
            &empty_seeds,
            &spin_ctx,
        )
        .expect("read-only DS plan");
        assert!(
            ro_items.iter().any(|it| matches!(it, super::DirectMeshDagItem::Loop { .. })),
            "read-only DS_READ loop (!writes_lds) must stay a sync-free Loop: {ro_items:?}"
        );
        assert!(
            !ro_items.iter().any(|it| matches!(it, super::DirectMeshDagItem::SyncLoop { .. })),
            "read-only DS_READ loop (!writes_lds) must NOT be promoted to SyncLoop: {ro_items:?}"
        );
        let k_ro = {
            let _cl = recomp::emit::set_x64_compute_linearize_for_test(true);
            kernel::translate_compute(&ro_code, split_opts, &cs128_tg).expect("translate ro_ds compute")
        };
        validate::validate(&k_ro.dxil).expect("validate ro_ds compute");

        // (c) `track_global_order` shader (`GLOBAL_STORE_DWORD` inside divergent loop + divergent
        //     `S_WAITCNT(0)` + `GLOBAL_LOAD_DWORD`): `GLOBAL_STORE` stays non-sync (loop remains a
        //     sync-free `Loop`), while `S_WAITCNT(0)` marks its block `has_sync == true` and lowers
        //     cleanly with unconditional `GROUP_SYNC` under `Partner::Present`.
        let gw_loop = [
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 0), ("SADDR", 125)]),
            ins("S_SUB_U32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 9), ("SSRC1", 129)]),
            ins("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 9), ("SSRC1", 128)]),
        ]
        .concat();
        let gw_back = (-((gw_loop.len() as i64 + 4) / 4)) as u16 as u64;
        let wait_arm = [
            ins("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 4), ("ADDR", 6), ("SADDR", 125)]),
        ]
        .concat();
        let mut gw_code = [
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("S_LSHR_B32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 0), ("SSRC1", 134)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 8), ("SSRC1", 129)]),
        ]
        .concat();
        gw_code.extend_from_slice(&gw_loop);
        gw_code.extend_from_slice(&encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", gw_back)], None).unwrap());
        gw_code.extend_from_slice(&[
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 129)]),
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (wait_arm.len() / 4) as u64)]),
        ].concat());
        gw_code.extend_from_slice(&wait_arm);
        gw_code.extend_from_slice(&ins("S_ENDPGM", "ENC_SOPP", &[]));

        let cs128_gw = CsInterface {
            threads: [128, 1, 1],
            user_sgprs: 0,
            tgid: [false; 3],
            tg_size: true,
            tid_components: 1,
            lds_bytes: None,
        };
        let gw_cfg = super::super::cfg::Cfg::build(&gw_code).expect("gw cfg");
        let spin_gw = super::SpinExchangeCtx {
            uses_spin: true,
            track_global_order: true,
            whole_live: &empty_wl,
            batch_end: &empty_be,
        };
        let gw_items = super::plan_linearize(
            &gw_cfg,
            128,
            true,
            true,
            super::LinearizeBarrierMode::Linearize,
            1u128 << 0,
            &empty_seeds,
            &spin_gw,
        )
        .expect("track_global_order plan must not be blanket-rejected");
        assert!(
            gw_items.iter().any(|it| matches!(it, super::DirectMeshDagItem::Loop { .. })),
            "GLOBAL_STORE-only loop under track_global_order must stay a sync-free Loop: {gw_items:?}"
        );
        assert!(
            !gw_items.iter().any(|it| matches!(it, super::DirectMeshDagItem::SyncLoop { .. })),
            "GLOBAL_STORE-only loop must NOT become a SyncLoop: {gw_items:?}"
        );
        assert!(
            gw_items.iter().any(|it| matches!(it, super::DirectMeshDagItem::Block { has_sync: true, .. })),
            "S_WAITCNT(0) block must be marked has_sync == true under track_global_order: {gw_items:?}"
        );
        let k_gw = {
            let _gw = recomp::emit::set_x64_global_waitcnt_order_for_test(true);
            let _cl = recomp::emit::set_x64_compute_linearize_for_test(true);
            kernel::translate_compute(&gw_code, split_opts, &cs128_gw).expect("translate track_global_order compute")
        };
        validate::validate(&k_gw.dxil).expect("validate track_global_order compute");
        if recomp::dxc::location().is_ok() {
            let dis_gw = validate::disassemble(&k_gw.dxil).expect("disasm track_global_order compute");
            assert!(
                dis_gw.contains("dx.op.barrier(i32 80, i32 9)")
                    && !dis_gw.contains("@ucl_xc")
                    && !dis_gw.contains("@ucl_bar"),
                "linearized track_global_order compute must use Partner::Present GROUP_SYNC:\n{dis_gw}"
            );
        }
    }

    #[test]
    fn spin_exchange_and_safe_barrier_keep_depth1_flat_loops_and_enforce_wave_cap() {
        struct LoopStats {
            reachable_blocks: usize,
            self_loops: usize,
            unique_headers: usize,
            max_loop_depth: usize,
            cmpxchg_count: usize,
            lcg_muls: usize,
            lcg_adds: usize,
            has_budget_16m: bool,
        }
        let analyze_module = |m: &super::super::module::Module| -> LoopStats {
            use super::super::module::{BinOp, Block, InstInfo, Value};
            let n = m.block_count();
            let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
            for b in 0..n {
                let insts = m.block_insts(Block(b as u32));
                if let Some(&last) = insts.last() {
                    if let InstInfo::Term(_, ss) = m.inst_info(last) {
                        for s in ss {
                            let su = s.0 as usize;
                            if su < n && !succs[b].contains(&su) {
                                succs[b].push(su);
                            }
                        }
                    }
                }
            }
            let mut reach = vec![false; n];
            let mut order: Vec<usize> = Vec::new();
            let mut queue = std::collections::VecDeque::new();
            if n > 0 {
                reach[0] = true;
                queue.push_back(0);
            }
            while let Some(u) = queue.pop_front() {
                order.push(u);
                for &v in &succs[u] {
                    if !reach[v] {
                        reach[v] = true;
                        queue.push_back(v);
                    }
                }
            }
            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
            for &u in &order {
                for &v in &succs[u] {
                    preds[v].push(u);
                }
            }
            let mut dom: Vec<Vec<bool>> = vec![vec![true; n]; n];
            if n > 0 {
                dom[0] = vec![false; n];
                dom[0][0] = true;
            }
            let mut changed = true;
            while changed {
                changed = false;
                for &b in &order {
                    if b == 0 {
                        continue;
                    }
                    let mut next = vec![true; n];
                    for &p in &preds[b] {
                        for i in 0..n {
                            next[i] &= dom[p][i];
                        }
                    }
                    next[b] = true;
                    if next != dom[b] {
                        dom[b] = next;
                        changed = true;
                    }
                }
            }
            let mut self_loops = 0usize;
            let mut header_latches: std::collections::BTreeMap<usize, Vec<usize>> =
                std::collections::BTreeMap::new();
            for &u in &order {
                for &v in &succs[u] {
                    if dom[u][v] {
                        if u == v {
                            self_loops += 1;
                        }
                        header_latches.entry(v).or_default().push(u);
                    }
                }
            }
            let mut depth = vec![0usize; n];
            for (&h, latches) in &header_latches {
                let mut inside = vec![false; n];
                inside[h] = true;
                let mut stack = latches.clone();
                while let Some(x) = stack.pop() {
                    if !inside[x] {
                        inside[x] = true;
                        stack.extend(preds[x].iter().copied());
                    }
                }
                for &b in &order {
                    if inside[b] {
                        depth[b] += 1;
                    }
                }
            }
            let max_loop_depth = order.iter().map(|&b| depth[b]).max().unwrap_or(0);

            let mut cmpxchg_count = 0usize;
            let mut lcg_muls = 0usize;
            let mut lcg_adds = 0usize;
            let mut has_budget_16m = false;
            for &b in &order {
                for &inst in m.block_insts(Block(b as u32)) {
                    match m.inst_info(inst) {
                        InstInfo::Atomic(ops) if ops.len() == 3 => {
                            cmpxchg_count += 1;
                        }
                        InstInfo::Other(ops) => {
                            for v in ops {
                                if m.const_u64(v) == Some(1 << 24) {
                                    has_budget_16m = true;
                                }
                            }
                        }
                        _ => {}
                    }
                    if let Some((op, a, b_op)) = m.bin_of(Value::Inst(inst)) {
                        if op == BinOp::Mul
                            && (m.const_u64(a) == Some(1_664_525)
                                || m.const_u64(b_op) == Some(1_664_525))
                        {
                            lcg_muls += 1;
                        }
                        if op == BinOp::Add
                            && (m.const_u64(a) == Some(1_013_904_223)
                                || m.const_u64(b_op) == Some(1_013_904_223))
                        {
                            lcg_adds += 1;
                        }
                    }
                }
            }
            LoopStats {
                reachable_blocks: order.len(),
                self_loops,
                unique_headers: header_latches.len(),
                max_loop_depth,
                cmpxchg_count,
                lcg_muls,
                lcg_adds,
                has_budget_16m,
            }
        };

        // (a) `spin_exchange`: loop-free 8-step straight-line LCG backoff (`self_loops == 0`),
        //     flat depth-1 outer poll loop ONLY (`unique_headers == 1`, `max_loop_depth == 1`),
        //     9 BBs total (0 backoff BBs), 8 LCG steps, and `POLL_TIMEOUT_BUDGET == 1 << 24` (~735 ms).
        let cs64 = CsInterface {
            threads: [64, 1, 1],
            tid_components: 1,
            ..Default::default()
        };
        let mut lw_spin = super::super::lower::Lw::new(
            &[],
            &Default::default(),
            split_opts(),
            &kernel::Entry::Compute(cs64),
        );
        assert_eq!(lw_spin.partner, super::super::lower::Partner::Spin);
        let (tid, _) = lw_spin.setup_lanes_compute([64, 1, 1], false);
        let mem = lw_spin.mems[0];
        let exit = lw_spin.block(None);
        lw_spin.xdead_exit = Some(exit);
        let before_spin_bb = lw_spin.s.m.block_count();
        let half = lw_spin.half;
        let got = lw_spin.exchange(half);
        let after_spin_bb = lw_spin.s.m.block_count();
        assert_eq!(
            after_spin_bb - before_spin_bb,
            9,
            "spin_exchange must emit 5 guarded(first) BBs + 0 backoff BBs + guarded(go) + join_first + cont (9 total)"
        );
        let off = lw_spin.shlc(tid, 2);
        lw_spin.s.raw_store(mem, off, &[got]);
        lw_spin.br(exit);
        lw_spin.xdead_exit = None;
        lw_spin.s.m.set_block(exit);
        lw_spin.seal(exit);
        lw_spin.spin_exchange_exit();
        lw_spin.s.m.ret();
        lw_spin.s.m.optimize();
        let spin_stats = analyze_module(&lw_spin.s.m);
        assert_eq!(
            spin_stats.self_loops, 0,
            "spin_exchange must emit 0 self-loops (loop-free straight-line backoff, got {})",
            spin_stats.self_loops
        );
        assert_eq!(
            spin_stats.unique_headers, 1,
            "spin_exchange must emit only the flat outer poll loop header (got {})",
            spin_stats.unique_headers
        );
        assert_eq!(
            spin_stats.max_loop_depth, 1,
            "spin_exchange must keep max loop depth 1 (flat outer poll loop only, got {})",
            spin_stats.max_loop_depth
        );
        assert_eq!(
            spin_stats.lcg_muls,
            super::POLL_BACKOFF_STEPS as usize,
            "loop-free emit_poll_backoff must emit 8 LCG multiplies"
        );
        assert_eq!(
            spin_stats.lcg_adds,
            super::POLL_BACKOFF_STEPS as usize,
            "loop-free emit_poll_backoff must emit 8 LCG adds"
        );
        assert!(spin_stats.has_budget_16m, "spin_exchange must use POLL_TIMEOUT_BUDGET = 1<<24");
        assert!(
            spin_stats.reachable_blocks <= 16,
            "spin_exchange shader with loop-free backoff must stay compact (got {} BBs)",
            spin_stats.reachable_blocks
        );
        let k_spin = lw_spin.finish([64, 1, 1], 32).expect("finish spin_exchange test");
        validate::validate(&k_spin.dxil).expect("validate spin_exchange with loop-free backoff");

        // (b) `safe_barrier_sync` with `xdead_target()`: 10-BB `guarded(go)` core (0 backoff BBs),
        //     4 flat depth-1 loop headers (`arr_lp`, `poll_lp`, `to_lp`, `safe_barrier_exit`),
        //     3 total `cmpxchg`s (arrival CAS exhaustion delegates `dec_alive` to `tail` via `ok = 2`).
        let bar_bytes = encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap();
        let bar_dec = crate::gpu::rdna2::decode(&bar_bytes, 0).expect("decode S_BARRIER");
        let bar_leaders: std::collections::BTreeSet<u64> = std::iter::once(0u64).collect();
        let cs128 = CsInterface {
            threads: [128, 1, 1],
            tid_components: 1,
            ..Default::default()
        };
        let mut lw_bar = super::super::lower::Lw::new(
            std::slice::from_ref(&bar_dec),
            &bar_leaders,
            split_opts(),
            &kernel::Entry::Compute(cs128.clone()),
        );
        if lw_bar.safe_bar.is_none() {
            let i32 = lw_bar.s.m.i32();
            let g = lw_bar.s.groupshared("ucl_bar", i32, 2);
            lw_bar.safe_bar = Some((g, 0));
        }
        let (tid_b, _) = lw_bar.setup_lanes_compute([128, 1, 1], false);
        lw_bar.safe_barrier_init();
        let exit_b = lw_bar.block(None);
        lw_bar.xdead_exit = Some(exit_b);
        let before_bar_bb = lw_bar.s.m.block_count();
        lw_bar.safe_barrier_sync();
        let after_bar_bb = lw_bar.s.m.block_count();
        assert_eq!(
            after_bar_bb - before_bar_bb,
            12,
            "safe_barrier_sync with xdead_target must emit 10 guarded(go) BBs + join + cont (12 total, 0 backoff BBs)"
        );
        let mem_b = lw_bar.mems[0];
        let off_b = lw_bar.shlc(tid_b, 2);
        lw_bar.s.raw_store(mem_b, off_b, &[tid_b]);
        lw_bar.br(exit_b);
        lw_bar.xdead_exit = None;
        lw_bar.s.m.set_block(exit_b);
        lw_bar.seal(exit_b);
        lw_bar.safe_barrier_exit();
        lw_bar.s.m.ret();
        lw_bar.s.m.optimize();
        let bar_stats = analyze_module(&lw_bar.s.m);
        assert_eq!(
            bar_stats.max_loop_depth, 1,
            "safe_barrier_sync + safe_barrier_exit must keep flat max loop depth 1 (0 inner backoff loops, got {})",
            bar_stats.max_loop_depth
        );
        assert_eq!(
            bar_stats.unique_headers, 4,
            "safe_barrier_sync (arr_lp, poll_lp, to_lp) + safe_barrier_exit must have 4 headers (got {})",
            bar_stats.unique_headers
        );
        assert_eq!(
            bar_stats.cmpxchg_count, 3,
            "xdead_target path must omit inline arr_fail dec_alive CAS (expected 3 cmpxchg, got {})",
            bar_stats.cmpxchg_count
        );
        assert_eq!(
            bar_stats.lcg_muls,
            super::POLL_BACKOFF_STEPS as usize,
            "safe_barrier_sync loop-free backoff must emit 8 LCG multiplies"
        );
        assert_eq!(
            bar_stats.lcg_adds,
            super::POLL_BACKOFF_STEPS as usize,
            "safe_barrier_sync loop-free backoff must emit 8 LCG adds"
        );
        assert!(bar_stats.has_budget_16m, "safe_barrier_sync must use POLL_TIMEOUT_BUDGET = 1<<24");
        let k_bar = lw_bar.finish([128, 1, 1], 32).expect("finish safe_barrier_sync xdead test");
        validate::validate(&k_bar.dxil).expect("validate safe_barrier_sync with loop-free backoff");

        // (c) `safe_barrier_sync` without `xdead_target()`: retains inline `dec_alive` in `arr_fail`
        //     for standalone harnesses while keeping flat max loop depth 1.
        let mut lw_nox = super::super::lower::Lw::new(
            std::slice::from_ref(&bar_dec),
            &bar_leaders,
            split_opts(),
            &kernel::Entry::Compute(cs128.clone()),
        );
        if lw_nox.safe_bar.is_none() {
            let i32 = lw_nox.s.m.i32();
            let g = lw_nox.s.groupshared("ucl_bar", i32, 2);
            lw_nox.safe_bar = Some((g, 0));
        }
        let (tid_n, _) = lw_nox.setup_lanes_compute([128, 1, 1], false);
        lw_nox.safe_barrier_init();
        lw_nox.xdead_exit = None;
        lw_nox.safe_barrier_sync();
        let mem_n = lw_nox.mems[0];
        let off_n = lw_nox.shlc(tid_n, 2);
        lw_nox.s.raw_store(mem_n, off_n, &[tid_n]);
        lw_nox.s.m.ret();
        lw_nox.s.m.optimize();
        let nox_stats = analyze_module(&lw_nox.s.m);
        assert_eq!(
            nox_stats.max_loop_depth, 1,
            "safe_barrier_sync without xdead_target must keep flat max loop depth 1 (got {})",
            nox_stats.max_loop_depth
        );
        assert_eq!(
            nox_stats.cmpxchg_count, 3,
            "no-xdead harness must inline arr_fail dec_alive CAS alongside arr_lp and to_lp (got {})",
            nox_stats.cmpxchg_count
        );
        let k_nox = lw_nox.finish([128, 1, 1], 32).expect("finish safe_barrier_sync no-xdead test");
        validate::validate(&k_nox.dxil).expect("validate flattened safe_barrier_sync without xdead");

        // (d) `safe_barrier_init` enforces `waves <= 255` (and `barrier_waves <= 255`) for the
        //     8-bit packed `alive` / `arrived` fields, while accepting `255`.
        let make_bar_lw = |waves: u32, barrier_waves: Option<u32>| {
            let mut lw = super::super::lower::Lw::new(
                &[],
                &Default::default(),
                split_opts(),
                &kernel::Entry::Compute(cs128.clone()),
            );
            let i32 = lw.s.m.i32();
            let g = lw.s.groupshared("ucl_bar", i32, 2);
            lw.safe_bar = Some((g, 0));
            lw.waves = waves;
            lw.barrier_waves = barrier_waves;
            lw
        };
        let panic_waves = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut lw = make_bar_lw(256, Some(256));
            lw.safe_barrier_init();
        }));
        assert!(panic_waves.is_err(), "safe_barrier_init must reject waves > 255");

        let panic_hw = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut lw = make_bar_lw(128, Some(256));
            lw.safe_barrier_init();
        }));
        assert!(panic_hw.is_err(), "safe_barrier_init must reject barrier_waves > 255");

        let ok_255 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut lw = make_bar_lw(255, Some(255));
            lw.safe_barrier_init();
        }));
        assert!(ok_255.is_ok(), "safe_barrier_init must accept waves == 255");
    }

    #[test]
    fn double_buffered_partner_present_emits_one_barrier_per_exchange_and_interleaves_bpermute() {
        use crate::gpu::recomp::{runner, KERNEL_SGPRS};

        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        let split_opts = split_opts();
        let syncs = |dis: &str| dis.matches("@dx.op.barrier(i32 80, i32 9)").count();

        // (a) 3 consecutive `xslot = 1` `Partner::Present` exchanges (`V_READLANE_B32` x 3) on
        //     both 64t (waves=1) and 128t (waves=2): must emit 1 `GROUP_SYNC` per exchange
        //     (1 setup + 3 exchanges = 4 total, not 7) with double-buffered `@ucl_xs` (`4 * waves`).
        let code_3rl = [
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 10), ("SRC0", 256), ("SRC1", 163)]), // lane 35
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 11), ("SRC0", 256), ("SRC1", 133)]), // lane 5
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 12), ("SRC0", 256), ("SRC1", 175)]), // lane 47
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 11)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 12)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 10), ("VSRC1", 0)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();

        // (b) 5 interleaved exchanges mixing `exchange_n` (`V_CMP` whole-live ballot + `V_READLANE`)
        //     and `read_lane_any` (`DS_BPERMUTE_B32`): verifies both share `VAR_XK` parity slots
        //     without colliding and emit 1 `GROUP_SYNC` per exchange (1 setup + 5 = 6 total, not 11).
        let code_interleaved = [
            ins("V_CMP_LT_U32", "ENC_VOP3", &[("VDST", 106), ("SRC0", 256), ("SRC1", 168)]), // tid < 40
            ins("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 106)]),
            ins("V_XOR_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 161), ("VSRC1", 0)]),       // tid ^ 33
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 1)]),
            ins("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 2), ("ADDR", 1), ("DATA0", 0)]),
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 11), ("SRC0", 256 + 2), ("SRC1", 169)]), // lane 41
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 147), ("VSRC1", 0)]),   // tid + 19
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 130), ("VSRC1", 3)]),
            ins("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 4), ("ADDR", 3), ("DATA0", 2)]),
            ins("V_CMP_LT_U32", "ENC_VOP3", &[("VDST", 106), ("SRC0", 256 + 4), ("SRC1", 158)]), // v4 < 30
            ins("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 106)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 11)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 12)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 256 + 2), ("VSRC1", 4)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 10), ("VSRC1", 5)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 5), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();

        // (c) Uniform 4-iteration loop with 3 exchanges per iteration (`DS_BPERMUTE_B32` +
        //     `V_READLANE_B32` + `V_CMP_LT_U32`, odd count so `VAR_XK` flips parity across backedges):
        //     must emit 1 setup + 3 loop-body `GROUP_SYNC`s = 4 total (not 7).
        let loop_body = [
            ins("V_XOR_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 163), ("VSRC1", 0)]), // tid ^ 35
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 1)]),
            ins("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 3), ("ADDR", 1), ("DATA0", 2)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 256 + 2), ("VSRC1", 3)]),
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 10), ("SRC0", 256 + 2), ("SRC1", 165)]), // lane 37
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 9), ("SSRC1", 10)]),
            ins("V_CMP_LT_U32", "ENC_VOP3", &[("VDST", 106), ("SRC0", 256), ("SRC1", 173)]), // tid < 45
            ins("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 11), ("SSRC0", 106)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 9), ("SSRC1", 11)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)]),
            ins("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 132)]), // s8 < 4
        ]
        .concat();
        let loop_back = (-((loop_body.len() as i64 + 4) / 4)) as u16 as u64;
        let mut code_loop = [
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)]),
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 9), ("SSRC0", 128)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 256)]),
        ]
        .concat();
        code_loop.extend_from_slice(&loop_body);
        code_loop.extend_from_slice(&encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", loop_back)], None).unwrap());
        code_loop.extend_from_slice(&[
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 9), ("VSRC1", 2)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat());

        for threads in [64u32, 128] {
            let waves = threads / 64;
            let cs_t = CsInterface {
                threads: [threads, 1, 1],
                tid_components: 1,
                ..Default::default()
            };
            for (label, code, want_syncs, want_xslot) in [
                ("3_readlane", &code_3rl, 4usize, 1u32),
                ("5_interleaved", &code_interleaved, 6, 32),
                ("loop_3_exchanges", &code_loop, 4, 32),
            ] {
                let k_pp = kernel::translate_compute(code, split_opts, &cs_t)
                    .unwrap_or_else(|e| panic!("{label} {threads}t Present: {e}"));
                validate::validate(&k_pp.dxil)
                    .unwrap_or_else(|e| panic!("{label} {threads}t Present validate: {e}"));
                let k_spin = {
                    let _off = recomp::emit::set_x64_partner_present_verified_for_test(false);
                    kernel::translate_compute(code, split_opts, &cs_t)
                        .unwrap_or_else(|e| panic!("{label} {threads}t Spin: {e}"))
                };
                validate::validate(&k_spin.dxil)
                    .unwrap_or_else(|e| panic!("{label} {threads}t Spin validate: {e}"));
                if recomp::dxc::location().is_ok() {
                    let dis = validate::disassemble(&k_pp.dxil).expect("disasm");
                    assert_eq!(
                        syncs(&dis),
                        want_syncs,
                        "{label} {threads}t must emit 1 GROUP_SYNC per exchange (expected {want_syncs} total):\n{dis}"
                    );
                    let want_xs = format!("@ucl_xs = external addrspace(3) global [{} x i32]", 4 * want_xslot * waves);
                    assert!(
                        dis.contains(&want_xs) && !dis.contains("@ucl_xc") && !dis.contains("@ucl_bar"),
                        "{label} {threads}t must allocate double-buffered `{want_xs}` with zero @ucl_xc/@ucl_bar:\n{dis}"
                    );
                }
                if runner::wave32_supported() == Ok(true) {
                    let init = vec![0u32; threads as usize];
                    let got = runner::dispatch(&k_pp.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &init).unwrap();
                    let want = runner::dispatch(&k_spin.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &init).unwrap();
                    assert_eq!(
                        &got[..threads as usize],
                        &want[..threads as usize],
                        "{label} {threads}t double-buffered Partner::Present must match Partner::Spin bit-for-bit"
                    );
                    if label == "3_readlane" {
                        for tid in 0..threads as usize {
                            let base = (tid / 64) as u32 * 64;
                            let exp = (base + 35) + (base + 5) + (base + 47) + tid as u32;
                            assert_eq!(got[tid], exp, "3_readlane {threads}t exact mismatch at tid={tid}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn partner_present_verifier_ipdom_widening_positive_and_negative_cases() {
        use crate::gpu::recomp::{runner, KERNEL_SGPRS};

        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        let rel = |from_bytes: usize, to_bytes: usize| -> u64 {
            let diff = to_bytes as i64 - (from_bytes as i64 + 4);
            assert_eq!(diff % 4, 0, "misaligned branch offset {from_bytes} -> {to_bytes}");
            ((diff / 4) as i16) as u16 as u64
        };
        let split_opts = split_opts();
        let cs128 = CsInterface {
            threads: [128, 1, 1],
            user_sgprs: 4,
            tgid: [false; 3],
            tg_size: false,
            tid_components: 1,
            lds_bytes: None,
        };
        let cs128_lds = CsInterface {
            lds_bytes: Some(4096),
            ..cs128.clone()
        };
        let empty_wl = std::collections::BTreeMap::new();
        let empty_be = std::collections::BTreeMap::new();
        let spin_ctx = super::SpinExchangeCtx {
            uses_spin: true,
            track_global_order: false,
            whole_live: &empty_wl,
            batch_end: &empty_be,
        };
        let empty_seeds: super::super::waterfall::WaterfallSeeds = Default::default();

        // 1. Waterfall seed outside sync region:
        //    Positive: seeded branch guards sync-free SALU before reconverging at `S_BARRIER`.
        let wf_pos_code = [
            ins("S_NOP", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 128)]),
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 11), ("SSRC0", 11), ("SSRC1", 129)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let wf_pos_cfg = super::super::cfg::Cfg::build(&wf_pos_code).expect("wf_pos cfg");
        let mut wf_pos_seeds: super::super::waterfall::WaterfallSeeds = Default::default();
        wf_pos_seeds.insert(wf_pos_cfg.insts[0].pc, vec![(10, 0)]);
        assert!(
            matches!(
                super::cfg_compute_partner_present_safe(&wf_pos_cfg, &cs128, &wf_pos_seeds, &spin_ctx),
                Some(super::ComputePartnerPlan::Present(_))
            ),
            "waterfall-seeded branch strictly outside sync region must qualify for Partner::Present"
        );
        //    Negative: waterfall-seeded branch wrapping `S_BARRIER` on 128t must still fail closed.
        let wf_neg_code = [
            ins("S_NOP", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 128)]),
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let wf_neg_cfg = super::super::cfg::Cfg::build(&wf_neg_code).expect("wf_neg cfg");
        let mut wf_neg_seeds: super::super::waterfall::WaterfallSeeds = Default::default();
        wf_neg_seeds.insert(wf_neg_cfg.insts[0].pc, vec![(10, 0)]);
        assert!(
            super::cfg_compute_partner_present_safe(&wf_neg_cfg, &cs128, &wf_neg_seeds, &spin_ctx).is_none(),
            "waterfall-seeded branch wrapping S_BARRIER must still fail closed"
        );

        // 2. Dead scratch SGPR / SCC taint pruned via backward liveness at IPDOM:
        //    Positive: `s10` and `SCC` written inside sync-free `div_block`, dead at join `b2`,
        //    followed by uniform branch on `s0` around `S_BARRIER`.
        let liveness_pos_code = [
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 144), ("VSRC1", 0)]),
            ins("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 2)]), // skips 2 dwords -> pc 16
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 135)]),
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 135)]),
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)]), // pc 16 (join)
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let live_pos_cfg = super::super::cfg::Cfg::build(&liveness_pos_code).expect("live_pos cfg");
        let live_in_pos = super::compute_sgpr_scc_liveness(&live_pos_cfg);
        let join_b = live_pos_cfg
            .blocks
            .iter()
            .position(|blk| blk.pc == 16)
            .expect("join block at pc 16");
        assert_eq!(live_in_pos[join_b] & (1u128 << 10), 0, "dead scratch s10 must be pruned at join");
        assert_eq!(live_in_pos[join_b] & (1u128 << 125), 0, "dead scratch SCC must be pruned at join");
        assert_ne!(live_in_pos[join_b] & (1u128 << 0), 0, "live uniform s0 must stay live at join");
        assert!(
            matches!(
                super::cfg_compute_partner_present_safe(&live_pos_cfg, &cs128, &empty_seeds, &spin_ctx),
                Some(super::ComputePartnerPlan::Present(_))
            ),
            "dead scratch SGPR/SCC from local div_block must not poison downstream uniform sync branch"
        );
        //    Negative: live scratch `s10` written in `div_block` and read at join before `S_BARRIER`
        //    must keep taint and fail closed.
        let liveness_neg_code = [
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 144), ("VSRC1", 0)]),
            ins("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 2)]),
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 135)]),
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 135)]),
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 128)]), // reads live s10!
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let live_neg_cfg = super::super::cfg::Cfg::build(&liveness_neg_code).expect("live_neg cfg");
        let live_in_neg = super::compute_sgpr_scc_liveness(&live_neg_cfg);
        let join_neg_b = live_neg_cfg
            .blocks
            .iter()
            .position(|blk| blk.pc == 16)
            .expect("join block at pc 16");
        assert_ne!(live_in_neg[join_neg_b] & (1u128 << 10), 0, "live s10 must stay in live_in");
        assert!(
            super::cfg_compute_partner_present_safe(&live_neg_cfg, &cs128, &empty_seeds, &spin_ctx).is_none(),
            "live scratch SGPR leaking from div_block to sync branch must still fail closed"
        );

        // 3. Post-sync divergent early `S_ENDPGM` (`!can_reach_sync[t] && !can_reach_sync[f]`):
        //    Positive: all syncs finish before the divergent early exit.
        let post_work = [
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 133), ("VSRC1", 0)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let post_exit_code = [
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 192), ("VSRC1", 0)]), // 64 < tid (Wave 1)
            ins("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", (post_work.len() / 4) as u64)]),
            post_work,
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let post_exit_cfg = super::super::cfg::Cfg::build(&post_exit_code).expect("post_exit cfg");
        assert!(
            matches!(
                super::cfg_compute_partner_present_safe(&post_exit_cfg, &cs128, &empty_seeds, &spin_ctx),
                Some(super::ComputePartnerPlan::Present(_))
            ),
            "post-sync divergent early S_ENDPGM must qualify for Partner::Present"
        );
        let k_post_pp = kernel::translate_compute(&post_exit_code, split_opts, &cs128).expect("translate post_exit");
        validate::validate(&k_post_pp.dxil).expect("validate post_exit");
        let k_post_spin = {
            let _off = recomp::emit::set_x64_partner_present_verified_for_test(false);
            kernel::translate_compute(&post_exit_code, split_opts, &cs128).expect("translate post_exit spin")
        };
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k_post_pp.dxil).expect("disasm post_exit");
            assert!(
                dis.contains("dx.op.barrier(i32 80, i32 9)") && !dis.contains("@ucl_xc") && !dis.contains("@ucl_bar"),
                "post-sync divergent early exit must use Partner::Present GROUP_SYNC:\n{dis}"
            );
        }
        //    Negative: pre-sync divergent early `S_ENDPGM` (`can_reach_sync` on other arm) must fail closed.
        let pre_exit_code = [
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 192), ("VSRC1", 0)]),
            ins("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let pre_exit_cfg = super::super::cfg::Cfg::build(&pre_exit_code).expect("pre_exit cfg");
        assert!(
            super::cfg_compute_partner_present_safe(&pre_exit_cfg, &cs128, &empty_seeds, &spin_ctx).is_none(),
            "pre-sync divergent early S_ENDPGM must still fail closed"
        );

        // 4. Tail-continue (`t == h || f == h`) inside uniform sync-bearing loop (`ipdom[b] == Some(h)`):
        //    Positive: uniform loop `h` with `S_BARRIER`, divergent tail `if` whose skip arm jumps
        //    directly to `h` while the taken arm runs sync-free work and jumps to `h`.
        let build_tail_loop = |work_inst: Vec<u8>, div_branch_to_done: bool| -> Vec<u8> {
            assert_eq!(work_inst.len(), 4);
            // Layout:
            //   0: S_MOV s8, 0;  4: V_MOV v2, 0
            //   8 (h): S_BARRIER; 12: S_ADD s8, s8, 1; 16: S_CMP_LT s8, 5; 20: S_CBRANCH_SCC0 -> 40
            //  24 (b): V_CMP_LT vcc, 64, v0; 28: S_CBRANCH_VCCZ -> (40 if div_branch_to_done else 8)
            //  32 (work): <work_inst>; 36: S_BRANCH -> 8
            //  40 (done): V_LSHLREV v6, 2, v0; 44: V_MOV v7, 0; 48: GLOBAL_STORE; 56: S_ENDPGM
            let div_target = if div_branch_to_done { 40 } else { 8 };
            [
                ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)]),
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)]),
                ins("S_BARRIER", "ENC_SOPP", &[]),
                ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)]),
                ins("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 133)]), // s8 < 5 (4 body iters)
                ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", rel(20, 40))]),
                ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 192), ("VSRC1", 0)]),
                ins("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", rel(28, div_target))]),
                work_inst,
                ins("S_BRANCH", "ENC_SOPP", &[("SIMM16", rel(36, 8))]),
                ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
                ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 2), ("SADDR", 125)]),
                ins("S_ENDPGM", "ENC_SOPP", &[]),
            ]
            .concat()
        };
        let tail_pos_code = build_tail_loop(
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 129), ("VSRC1", 2)]),
            false,
        );
        let tail_pos_cfg = super::super::cfg::Cfg::build(&tail_pos_code).expect("tail_pos cfg");
        match super::cfg_compute_partner_present_safe(&tail_pos_cfg, &cs128, &empty_seeds, &spin_ctx) {
            Some(super::ComputePartnerPlan::Present(breaks)) => {
                assert!(breaks.is_empty(), "uniform sync loop with safe tail-continue must not be marked divergent: {breaks:?}");
            }
            other => panic!("safe tail-continue in uniform sync loop must qualify for Partner::Present, got {other:?}"),
        }
        let k_tail_pp = kernel::translate_compute(&tail_pos_code, split_opts, &cs128).expect("translate tail_pos");
        validate::validate(&k_tail_pp.dxil).expect("validate tail_pos");
        let k_tail_spin = {
            let _off = recomp::emit::set_x64_partner_present_verified_for_test(false);
            kernel::translate_compute(&tail_pos_code, split_opts, &cs128).expect("translate tail_pos spin")
        };
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k_tail_pp.dxil).expect("disasm tail_pos");
            assert!(
                dis.contains("dx.op.barrier(i32 80, i32 9)") && !dis.contains("@ucl_xc") && !dis.contains("@ucl_bar"),
                "safe tail-continue in uniform sync loop must use Partner::Present GROUP_SYNC:\n{dis}"
            );
        }
        //    Negative 4a: tail-continue skipping a second `S_BARRIER` in `work` must fail closed.
        let tail_sync_work = build_tail_loop(ins("S_BARRIER", "ENC_SOPP", &[]), false);
        let tail_sync_cfg = super::super::cfg::Cfg::build(&tail_sync_work).expect("tail_sync cfg");
        assert!(
            super::cfg_compute_partner_present_safe(&tail_sync_cfg, &cs128, &empty_seeds, &spin_ctx).is_none(),
            "tail-continue skipping an interior S_BARRIER must still fail closed"
        );
        //    Negative 4b: tail-continue mutating loop induction SGPR `s8` in `work` must fail closed.
        let tail_mut_iv = build_tail_loop(
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)]),
            false,
        );
        let tail_mut_cfg = super::super::cfg::Cfg::build(&tail_mut_iv).expect("tail_mut cfg");
        assert!(
            super::cfg_compute_partner_present_safe(&tail_mut_cfg, &cs128, &empty_seeds, &spin_ctx).is_none(),
            "tail-continue mutating loop induction SGPR must taint loop exit and fail closed"
        );
        //    Negative 4c: divergent branch inside uniform sync loop exiting loop body must fail closed.
        let tail_exit_loop = build_tail_loop(
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 129), ("VSRC1", 2)]),
            true,
        );
        let tail_exit_cfg = super::super::cfg::Cfg::build(&tail_exit_loop).expect("tail_exit cfg");
        assert!(
            super::cfg_compute_partner_present_safe(&tail_exit_cfg, &cs128, &empty_seeds, &spin_ctx).is_none(),
            "divergent exit out of a uniform sync loop must still fail closed"
        );

        // 5. Static forward RPO `VAR_XLW` dataflow for `lds_in_order`:
        //    Positive: single guarded `DS_WRITE_B32` immediately after `S_BARRIER` (`xlw == 0`)
        //    emits zero `GROUP_SYNC` inside the divergent block and qualifies for `Partner::Present`.
        let lds_pos_code = [
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 128)]),
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 3)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 192), ("VSRC1", 0)]),
            ins("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 2)]), // skips 8B DS_WRITE_B32
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 0)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("DS_READ_B32", "ENC_DS", &[("VDST", 2), ("ADDR", 1)]),
            ins("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 256 + 1)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 2), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let lds_pos_cfg = super::super::cfg::Cfg::build(&lds_pos_code).expect("lds_pos cfg");
        assert!(
            matches!(
                super::cfg_compute_partner_present_safe(&lds_pos_cfg, &cs128_lds, &empty_seeds, &spin_ctx),
                Some(super::ComputePartnerPlan::Present(_))
            ),
            "guarded DS_WRITE_B32 right after S_BARRIER (xlw == 0) must qualify for Partner::Present"
        );
        let k_lds_pp = kernel::translate_compute(&lds_pos_code, split_opts, &cs128_lds).expect("translate lds_pos");
        validate::validate(&k_lds_pp.dxil).expect("validate lds_pos");
        let k_lds_spin = {
            let _off = recomp::emit::set_x64_partner_present_verified_for_test(false);
            kernel::translate_compute(&lds_pos_code, split_opts, &cs128_lds).expect("translate lds_pos spin")
        };
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&k_lds_pp.dxil).expect("disasm lds_pos");
            assert!(
                dis.contains("dx.op.barrier(i32 80, i32 9)") && !dis.contains("@ucl_xc") && !dis.contains("@ucl_bar"),
                "guarded DS_WRITE_B32 right after S_BARRIER must use Partner::Present GROUP_SYNC:\n{dis}"
            );
        }
        //    Negative 5a: divergent `DS_WRITE_B32` + `DS_READ_B32` triggers `lds_in_order` meet -> fail closed.
        let lds_neg_raw_code = [
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 0)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 192), ("VSRC1", 0)]),
            ins("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 4)]), // skips 16B DS_WRITE + DS_READ
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 0)]),
            ins("DS_READ_B32", "ENC_DS", &[("VDST", 2), ("ADDR", 1)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let lds_neg_raw_cfg = super::super::cfg::Cfg::build(&lds_neg_raw_code).expect("lds_neg_raw cfg");
        assert!(
            super::cfg_compute_partner_present_safe(&lds_neg_raw_cfg, &cs128_lds, &empty_seeds, &spin_ctx).is_none(),
            "divergent DS_WRITE + DS_READ must trigger lds_in_order sync and fail closed"
        );
        //    Negative 5b: divergent `DS_WRITE_B32` inside a loop BEFORE any in-loop `S_BARRIER`
        //    reads an unsealed loop-header PHI for `VAR_XLW` (`cur_xlw == None`) -> must fail closed.
        let lds_neg_loop_code = [
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)]), // 0
            ins("S_BARRIER", "ENC_SOPP", &[]),                             // 4
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 192), ("VSRC1", 0)]), // 8 (loop header h)
            ins("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 2)]),           // 12 -> 24
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 0)]),   // 16 (8B)
            ins("S_BARRIER", "ENC_SOPP", &[]),                             // 24
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)]), // 28
            ins("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 132)]), // 32
            ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", rel(36, 8))]),  // 36 -> 8
            ins("S_ENDPGM", "ENC_SOPP", &[]),                              // 40
        ]
        .concat();
        let lds_neg_loop_cfg = super::super::cfg::Cfg::build(&lds_neg_loop_code).expect("lds_neg_loop cfg");
        assert!(
            super::cfg_compute_partner_present_safe(&lds_neg_loop_cfg, &cs128_lds, &empty_seeds, &spin_ctx).is_none(),
            "divergent DS_WRITE before in-loop S_BARRIER hits unsealed VAR_XLW PHI and must fail closed"
        );

        // Live GPU parity across all widened end-to-end shaders (post-sync exit, tail-continue, LDS xlw==0).
        if runner::wave32_supported() == Ok(true) {
            for (label, k_pp, k_sp) in [
                ("post_sync_exit", &k_post_pp, &k_post_spin),
                ("tail_continue", &k_tail_pp, &k_tail_spin),
                ("lds_xlw_zero", &k_lds_pp, &k_lds_spin),
            ] {
                let init = vec![0xBEEF_0000u32; 128];
                let got = runner::dispatch(&k_pp.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &init).unwrap();
                let want = runner::dispatch(&k_sp.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &init).unwrap();
                assert_eq!(
                    &got[..128],
                    &want[..128],
                    "{label}: widened Partner::Present must match Partner::Spin bit-for-bit"
                );
            }
        }
    }

    #[test]
    fn partner_present_high_guest_lds_falls_back_to_single_buffer_and_preserves_7678_7679_7807() {
        use super::super::container::Stage;
        use crate::gpu::recomp::{runner, KERNEL_SGPRS};

        // 1. Direct unit checks on `plan_present_double_buf` TGSM capacity math:
        //    256t (waves=4), DS_BPERMUTE_B32 (xslot=32), no safe_bar / dm_loop_any -> overhead = 1 (xw):
        //    - double_slots = 4 * 32 * 4 = 512 -> max guest LDS for double-buf = 8192 - 512 - 1 = 7679 dwords (30_716 B).
        //    - single_slots = 2 * 32 * 4 = 256 -> max guest LDS for single-buf = 8192 - 256 - 1 = 7935 dwords (31_740 B).
        assert_eq!(
            super::plan_present_double_buf(Stage::Compute, true, 32, 4, false, false, Some(7679 * 4)),
            Ok(true),
            "7679 dwords + 512 double-buf + 1 xw == 8192 must select double-buffer"
        );
        assert_eq!(
            super::plan_present_double_buf(Stage::Compute, true, 32, 4, false, false, Some(7679 * 4 + 1)),
            Ok(false),
            "7680 dwords + 512 double-buf + 1 xw == 8193 must fall back to single-buffer"
        );
        assert_eq!(
            super::plan_present_double_buf(Stage::Compute, true, 32, 4, false, false, Some(31_232)),
            Ok(false),
            "61*512 = 31_232 B (7808 dwords) with waves=4, xslot=32 must select single-buffer"
        );
        assert_eq!(
            super::plan_present_double_buf(Stage::Compute, true, 32, 4, false, false, Some(7935 * 4)),
            Ok(false),
            "7935 dwords + 256 single-buf + 1 xw == 8192 must fit single-buffer"
        );
        assert!(
            super::plan_present_double_buf(Stage::Compute, true, 32, 4, false, false, Some(7935 * 4 + 1)).is_err(),
            "7936 dwords + 256 single-buf + 1 xw == 8193 must fail closed"
        );
        assert!(
            super::plan_present_double_buf(Stage::Compute, true, 32, 4, false, false, Some(32_256)).is_err(),
            "32_256 B (8064 dwords) + 256 single-buf + 1 xw == 8321 must fail closed"
        );
        // Lockstep loop overhead (`dm_loop_any = 2`) accounted for in capacity check:
        assert_eq!(
            super::plan_present_double_buf(Stage::Compute, true, 32, 4, false, true, Some(7933 * 4)),
            Ok(false),
            "7933 dwords + 256 single-buf + 1 xw + 2 dm == 8192 must fit single-buffer"
        );
        assert!(
            super::plan_present_double_buf(Stage::Compute, true, 32, 4, false, true, Some(7934 * 4)).is_err(),
            "7934 dwords + 256 single-buf + 1 xw + 2 dm == 8193 must fail closed"
        );
        // Unknown or zero-declared guest LDS size with active LDS accesses stays single-buffered:
        assert_eq!(
            super::plan_present_double_buf(Stage::Compute, true, 32, 4, false, false, None),
            Ok(false),
            "unknown guest LDS size with real LDS accesses must stay conservatively single-buffered"
        );
        assert_eq!(
            super::plan_present_double_buf(Stage::Compute, true, 32, 4, false, false, Some(0)),
            Ok(false),
            "zero-declared guest LDS size with real LDS accesses must stay conservatively single-buffered"
        );
        // DirectMesh (`Stage::Mesh`) always remains single-buffered; no-LDS Compute double-buffers:
        assert_eq!(
            super::plan_present_double_buf(Stage::Mesh, false, 32, 4, false, false, None),
            Ok(false),
            "DirectMesh must stay single-buffered"
        );
        assert_eq!(
            super::plan_present_double_buf(Stage::Compute, false, 32, 4, false, false, None),
            Ok(true),
            "no-LDS Compute must double-buffer"
        );

        // 2. End-to-end uniform split-wave64 compute shader:
        //    - 256 threads (`waves = 4`), `lds_bytes: Some(31_232)` (`61 * 512`, `7808` dwords),
        //      no loops, no `S_BARRIER` / `safe_bar`.
        //    - Each thread `tid` (`0..255`) writes a distinct sentinel `0xA500_0000 | (7552 + tid)`
        //      to guest LDS dword `7552 + tid` (covering `7552..=7807`, including `7678` at `tid=126`,
        //      `7679` at `tid=127`, and `7807` at `tid=255`), executes two back-to-back cross-half
        //      `DS_BPERMUTE_B32` exchanges (`xslot = 32`), reads its LDS dword back, and stores the
        //      LDS readback to `mem[tid]` and the 2nd bpermute result to `mem[256 + tid]`.
        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        let ins_lit = |n: &str, e: &str, f: &[(&str, u64)], lit: u32| encode(n, e, f, Some(lit)).unwrap();
        let code = [
            ins_lit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 255), ("VSRC1", 0)], 7552),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 130), ("VSRC1", 1)]),
            ins_lit("V_OR_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 255), ("VSRC1", 1)], 0xA500_0000),
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 2), ("DATA0", 3)]),
            // 1st cross-half `DS_BPERMUTE_B32`: lane `l ^ 33` (inline const 161 = 33).
            ins("V_XOR_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 161), ("VSRC1", 0)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 130), ("VSRC1", 4)]),
            ins("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 5), ("ADDR", 4), ("DATA0", 3)]),
            // 2nd back-to-back cross-half `DS_BPERMUTE_B32`: lane `l ^ 37` (inline const 165 = 37).
            ins("V_XOR_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 165), ("VSRC1", 0)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 6)]),
            ins("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 7), ("ADDR", 6), ("DATA0", 5)]),
            // Read back guest LDS dword `7552 + tid` after both exchanges.
            ins("DS_READ_B32", "ENC_DS", &[("VDST", 8), ("ADDR", 2)]),
            ins("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)]),
            // Store LDS readback to `mem[tid]` and 2nd bpermute to `mem[256 + tid]`.
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 10), ("DATA", 8), ("SADDR", 125)]),
            ins_lit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 12), ("SRC0", 255), ("VSRC1", 10)], 256 * 4),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 12), ("DATA", 7), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();

        let opts = split_opts();
        let mk_cs = |lds_bytes: Option<u32>| CsInterface {
            threads: [256, 1, 1],
            tid_components: 1,
            lds_bytes,
            ..Default::default()
        };
        let syncs = |dis: &str| dis.matches("@dx.op.barrier(i32 80, i32 9)").count();

        // (a) High guest LDS (`31_232` B = `7808` dwords): falls back to single-buffer 2-sync
        //     (`lds_top = 7934 >= 7807`, 1 setup + 2 * 2 bpermute syncs = 5 GROUP_SYNCs).
        let k_high = kernel::translate_compute(&code, opts, &mk_cs(Some(31_232)))
            .expect("31_232 B guest LDS + waves=4, xslot=32 must succeed via single-buffer fallback");
        validate::validate(&k_high.dxil).expect("validate high-LDS single-buffer Partner::Present");

        // (b) Small guest LDS (`4096` B = `1024` dwords): still selects double-buffer 1-sync
        //     (`lds_top = 7678`, 1 setup + 2 * 1 bpermute syncs = 3 GROUP_SYNCs).
        let k_low = kernel::translate_compute(&code, opts, &mk_cs(Some(4096)))
            .expect("4096 B guest LDS must succeed via double-buffered Partner::Present");
        validate::validate(&k_low.dxil).expect("validate low-LDS double-buffered Partner::Present");

        // (c) Unknown guest LDS (`None`): conservatively selects single-buffer 2-sync (`lds_top = 7934`).
        let k_unknown = kernel::translate_compute(&code, opts, &mk_cs(None))
            .expect("unknown guest LDS size must succeed via conservative single-buffer fallback");
        validate::validate(&k_unknown.dxil).expect("validate unknown-LDS single-buffer Partner::Present");

        // (d) Overflowing guest LDS (`32_256` B = `8064` dwords): even `2 * 32 * 4 = 256` dwords
        //     cannot fit (`8064 + 256 + 1 = 8321 > 8192`) -> must fail closed rather than clamping.
        let err_overflow = kernel::translate_compute(&code, opts, &mk_cs(Some(32_256)))
            .err()
            .expect("32_256 B guest LDS with waves=4, xslot=32 must fail closed");
        assert!(
            err_overflow.contains("TGSM overflow"),
            "expected TGSM overflow error, got: {err_overflow}"
        );

        if recomp::dxc::location().is_ok() {
            let dis_high = validate::disassemble(&k_high.dxil).expect("disasm high-LDS");
            assert_eq!(
                syncs(&dis_high),
                5,
                "31_232 B single-buffer fallback must emit 1 setup + 2*2 bpermute GROUP_SYNCs (5 total):\n{dis_high}"
            );
            assert!(
                !dis_high.contains("@ucl_xc") && !dis_high.contains("@ucl_bar"),
                "single-buffer Partner::Present fallback must not allocate spin/safe_bar storage:\n{dis_high}"
            );
            assert!(
                dis_high
                    .lines()
                    .any(|l| l.contains("@dx.op.binary.i32(i32 40,") && l.contains(", i32 7934)")),
                "high-LDS single-buffer fallback must clamp at lds_top=7934 (>= 7807):\n{dis_high}"
            );
            assert!(
                !dis_high
                    .lines()
                    .any(|l| l.contains("@dx.op.binary.i32(i32 40,") && l.contains(", i32 7678)")),
                "high-LDS single-buffer fallback must NOT clamp at double-buffered lds_top=7678:\n{dis_high}"
            );

            let dis_low = validate::disassemble(&k_low.dxil).expect("disasm low-LDS");
            assert_eq!(
                syncs(&dis_low),
                3,
                "4096 B guest LDS must keep double-buffered 1-sync (1 setup + 2*1 = 3 total):\n{dis_low}"
            );

            let dis_unknown = validate::disassemble(&k_unknown.dxil).expect("disasm unknown-LDS");
            assert_eq!(
                syncs(&dis_unknown),
                5,
                "unknown guest LDS with real DS_* accesses must conservatively use single-buffer 2-sync (5 total):\n{dis_unknown}"
            );
            assert!(
                dis_unknown
                    .lines()
                    .any(|l| l.contains("@dx.op.binary.i32(i32 40,") && l.contains(", i32 7934)")),
                "unknown guest LDS must keep single-buffer lds_top=7934:\n{dis_unknown}"
            );
        }

        // (e) Live GPU verification: all 256 guest LDS dwords `7552..=7807` (including the three
        //     boundary sentinels `7678`, `7679`, and `7807`) remain distinct and intact after two
        //     back-to-back cross-half `DS_BPERMUTE_B32` exchanges, and both bpermutes return exact values.
        if runner::wave32_supported() == Ok(true) {
            let init = vec![0u32; 512];
            let got = runner::dispatch(&k_high.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &init).unwrap();
            let s7678 = got[7678 - 7552];
            let s7679 = got[7679 - 7552];
            let s7807 = got[7807 - 7552];
            assert_eq!(s7678, 0xA500_0000 | 7678, "guest LDS dword 7678 sentinel corrupted");
            assert_eq!(s7679, 0xA500_0000 | 7679, "guest LDS dword 7679 sentinel aliased/clamped");
            assert_eq!(s7807, 0xA500_0000 | 7807, "guest LDS dword 7807 sentinel aliased/clamped");
            assert!(
                s7678 != s7679 && s7679 != s7807 && s7678 != s7807,
                "sentinels at 7678/7679/7807 must remain distinct: {s7678:#x}, {s7679:#x}, {s7807:#x}"
            );
            for tid in 0..256usize {
                let dword = 7552 + tid as u32;
                assert_eq!(
                    got[tid],
                    0xA500_0000 | dword,
                    "guest LDS dword {dword} (tid={tid}) mismatch after single-buffer Partner::Present exchanges"
                );
                let wave_base = (tid as u32 / 64) * 64;
                let lane = tid as u32 & 63;
                // 1st bpermute reads `lane ^ 33`, 2nd reads `(lane ^ 37) ^ 33 = lane ^ 4`.
                let want_bp = 0xA500_0000 | (7552 + wave_base + (lane ^ 4));
                assert_eq!(
                    got[256 + tid],
                    want_bp,
                    "back-to-back single-buffer DS_BPERMUTE_B32 mismatch at tid={tid}"
                );
            }
        }
    }

    #[test]
    fn spin_timeout_budget_sdwa_scc_odd_src2_and_xlw_break_invalidation() {
        use std::collections::BTreeMap;

        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();

        // 1. Spin timeout budget & loop-free TGSM backoff calibration:
        //    `POLL_TIMEOUT_BUDGET = 1 << 24` with 8 straight-line unrolled LCG steps produces
        //    134,217,728 LCG steps (~735 ms on Ampere, >= 100M steps) with 0 inner self-loops
        //    and cuts TGSM atomic polling rate in half vs 4-step backoff.
        assert_eq!(super::POLL_TIMEOUT_BUDGET, 1 << 24);
        assert_eq!(super::POLL_BACKOFF_STEPS, 8);
        let total_steps = super::poll_timeout_total_lcg_steps();
        assert_eq!(
            total_steps, 134_217_728,
            "expected exact 134,217,728 cumulative LCG steps across 8-step unrolled backoff + 1<<24 budget"
        );
        assert!(
            total_steps >= 100_000_000,
            "loop-free backoff budget must preserve >= 100M total LCG steps (~735 ms timeout, got {total_steps})"
        );

        // 2. `compute_sgpr_scc_liveness` preserves `SCC` (bit 125) on SDWA `S0=1/VSRC0=253` and
        //    `S1=1/VSRC1=253` reads, while ignoring VGPR `v253` (`S0=0, S1=0`).
        const SCC_BIT: u128 = 1 << 125;
        for (label, sdwa_op, want_scc) in [
            (
                "vop1_s0_scc",
                ins("V_MOV_B32", "VOP1_VOP_SDWA", &[("VDST", 1), ("SRC0", 0xF9), ("VSRC0", 253), ("S0", 1), ("SRC0_SEL", 6), ("DST_SEL", 6)]),
                true,
            ),
            (
                "vop2_s1_scc",
                ins("V_ADD_NC_U32", "VOP2_VOP_SDWA", &[("VDST", 1), ("SRC0", 0xF9), ("VSRC0", 0), ("VSRC1", 253), ("S1", 1), ("SRC0_SEL", 6), ("SRC1_SEL", 6), ("DST_SEL", 6)]),
                true,
            ),
            (
                "vop2_vgpr253",
                ins("V_ADD_NC_U32", "VOP2_VOP_SDWA", &[("VDST", 1), ("SRC0", 0xF9), ("VSRC0", 253), ("VSRC1", 253), ("SRC0_SEL", 6), ("SRC1_SEL", 6), ("DST_SEL", 6)]),
                false,
            ),
        ] {
            // Two-block CFG: b0 jumps unconditionally to b1 (`sdwa_op; s_endpgm`).
            let code = [
                ins("S_BRANCH", "ENC_SOPP", &[("SIMM16", 0)]),
                sdwa_op,
                ins("S_ENDPGM", "ENC_SOPP", &[]),
            ]
            .concat();
            let cfg = super::super::cfg::Cfg::build(&code).expect(label);
            let live = super::compute_sgpr_scc_liveness(&cfg);
            let b1 = cfg.rpo[1];
            assert_eq!(
                (live[b1] & SCC_BIT) != 0,
                want_scc,
                "{label}: unexpected SCC liveness at block entry (live={:#034x})",
                live[b1]
            );
        }

        // 3. `compute_sgpr_scc_liveness` marks BOTH SGPRs (`3u128 << code`) live for odd `SRC2`
        //    mask reads (`V_CNDMASK_B32` / `V_ADD_CO_CI_U32` with `SRC2 = 3` -> `s3` & `s4`).
        let odd_src2_code = [
            ins("S_BRANCH", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 256), ("SRC1", 257), ("SRC2", 3)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let odd_cfg = super::super::cfg::Cfg::build(&odd_src2_code).expect("odd src2 cfg");
        let odd_live = super::compute_sgpr_scc_liveness(&odd_cfg);
        let b1 = odd_cfg.rpo[1];
        assert_eq!(
            odd_live[b1] & (3u128 << 3),
            3u128 << 3,
            "odd SRC2=3 on V_CNDMASK_B32 must keep BOTH s3 and s4 live (got {:#034x})",
            odd_live[b1]
        );

        // 4. Opt 6 `cur_xlw` invalidation on `extra_break_preds` targets:
        //    Block b1 (`DS_WRITE_B32`) immediately follows b0 (`S_BARRIER`, `xlw_out = Some(0)`).
        //    Without `invalid_xlw[b1]`, `xlw_in[b1] == Some(0)` and `has_sync[b1] == false`.
        //    When `invalid_xlw[b1] = true` (as on any `compute_divergent_loop_breaks` target),
        //    `xlw_in[b1]` must drop to `None` and `DS_WRITE_B32` must fail closed (`has_sync[b1] == true`).
        let xlw_code = [
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("S_BRANCH", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 0)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let xlw_cfg = super::super::cfg::Cfg::build(&xlw_code).expect("xlw cfg");
        let nb = xlw_cfg.blocks.len();
        let mut rpo_pos = vec![usize::MAX; nb];
        for (i, &b) in xlw_cfg.rpo.iter().enumerate() {
            rpo_pos[b] = i;
        }
        let empty_wl = BTreeMap::new();
        let empty_be = BTreeMap::new();
        let spin_ctx = super::SpinExchangeCtx {
            uses_spin: true,
            track_global_order: false,
            whole_live: &empty_wl,
            batch_end: &empty_be,
        };
        let target_b = xlw_cfg.rpo[1];
        let clean_scan = super::compute_partner_present_xlw_and_sync(
            &xlw_cfg,
            &rpo_pos,
            true,
            true,
            true,
            &spin_ctx,
            &vec![false; nb],
        )
        .expect("clean xlw scan");
        assert_eq!(clean_scan.xlw_in[target_b], Some(0), "sealed post-barrier block starts with xlw=Some(0)");
        assert!(!clean_scan.has_sync[target_b], "DS_WRITE_B32 with xlw=Some(0) needs no meet");

        let mut inv = vec![false; nb];
        inv[target_b] = true;
        let inv_scan = super::compute_partner_present_xlw_and_sync(
            &xlw_cfg,
            &rpo_pos,
            true,
            true,
            true,
            &spin_ctx,
            &inv,
        )
        .expect("invalidated xlw scan");
        assert_eq!(
            inv_scan.xlw_in[target_b], None,
            "extra_break_preds target must invalidate cur_xlw to None"
        );
        assert!(
            inv_scan.has_sync[target_b],
            "DS_WRITE_B32 at invalidated extra_break_preds target must fail closed with has_sync=true"
        );
    }

    #[test]
    fn sdwa_sd1_sdst_taints_scalar_write_in_all_uniformity_verifiers() {
        use std::collections::BTreeMap;

        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();

        // 1. Direct unit check on `all_scalar_writes`:
        //    - `V_CMP_EQ_U32` SDWA `SD=1, SDST=10` writes `s[10:11]` (`3u128 << 10`).
        //    - `SD=1, SDST=125` (NULL) must NOT taint `SCC` (bit 125).
        //    - `SD=0, SDST=10` writes `VCC` (`3u128 << 106`) and must NOT taint `s[10:11]`.
        let sd1_s10 = ins(
            "V_CMP_EQ_U32",
            "VOPC_VOP_SDWA_SDST_ENC",
            &[("SRC0", 0xF9), ("VSRC0", 0), ("VSRC1", 1), ("SRC0_SEL", 6), ("SRC1_SEL", 6), ("SD", 1), ("SDST", 10)],
        );
        let d_s10 = crate::gpu::rdna2::decode(&sd1_s10, 0).expect("decode sd1 s10");
        let (_, uw_s10) = super::inst_sgpr_scc_rw(&d_s10);
        let aw_s10 = super::all_scalar_writes(&d_s10, uw_s10);
        assert_eq!(
            aw_s10 & (3u128 << 10),
            3u128 << 10,
            "SDWA SD=1 SDST=10 must taint both s10 and s11 in all_scalar_writes (got {aw_s10:#034x})"
        );

        let sd1_null = ins(
            "V_CMP_EQ_U32",
            "VOPC_VOP_SDWA_SDST_ENC",
            &[("SRC0", 0xF9), ("VSRC0", 0), ("VSRC1", 1), ("SRC0_SEL", 6), ("SRC1_SEL", 6), ("SD", 1), ("SDST", 125)],
        );
        let d_null = crate::gpu::rdna2::decode(&sd1_null, 0).expect("decode sd1 null");
        let (_, uw_null) = super::inst_sgpr_scc_rw(&d_null);
        let aw_null = super::all_scalar_writes(&d_null, uw_null);
        assert_eq!(aw_null & (1u128 << 125), 0, "SDWA SD=1 SDST=125 (NULL) must not set SCC bit");

        let sd0_s10 = ins(
            "V_CMP_EQ_U32",
            "VOPC_VOP_SDWA_SDST_ENC",
            &[("SRC0", 0xF9), ("VSRC0", 0), ("VSRC1", 1), ("SRC0_SEL", 6), ("SRC1_SEL", 6), ("SD", 0), ("SDST", 10)],
        );
        let d_sd0 = crate::gpu::rdna2::decode(&sd0_s10, 0).expect("decode sd0 s10");
        let (_, uw_sd0) = super::inst_sgpr_scc_rw(&d_sd0);
        let aw_sd0 = super::all_scalar_writes(&d_sd0, uw_sd0);
        assert_eq!(aw_sd0 & (3u128 << 10), 0, "SDWA SD=0 must not taint SDST=10");
        assert_eq!(aw_sd0 & (3u128 << 106), 3u128 << 106, "SDWA SD=0 must write VCC");

        // 2. End-to-end uniformity verifier regression (128t multi-wave):
        //    `s10 = 0; v_cmp_eq_u32_sdwa SD=1, SDST=10, v0, v1; s_cmp_eq s10, 0; s_cbranch_scc0 +1; s_barrier; s_endpgm`
        //    Previously all multi-wave uniformity verifiers left `s10` untainted and falsely accepted!
        let code = [
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 128)]),
            sd1_s10,
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 128)]),
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();
        let cfg = super::super::cfg::Cfg::build(&code).expect("sdwa taint cfg");
        let cs128 = CsInterface {
            threads: [128, 1, 1],
            tid_components: 1,
            ..Default::default()
        };
        let empty_wl = BTreeMap::new();
        let empty_be = BTreeMap::new();
        let spin_ctx = super::SpinExchangeCtx {
            uses_spin: true,
            track_global_order: false,
            whole_live: &empty_wl,
            batch_end: &empty_be,
        };
        let empty_seeds: super::super::waterfall::WaterfallSeeds = Default::default();
        assert!(
            super::cfg_compute_partner_present_safe(&cfg, &cs128, &empty_seeds, &spin_ctx).is_none(),
            "SDWA SD=1 SDST=10 must taint s10 and fail closed in cfg_compute_partner_present_safe"
        );
        assert!(
            !super::cfg_barriers_are_workgroup_uniform(&cfg, &cs128, &empty_seeds, &spin_ctx),
            "SDWA SD=1 SDST=10 must taint s10 and fail closed in cfg_barriers_are_workgroup_uniform"
        );
        assert!(
            !super::cfg_direct_mesh_sync_uniform(&cfg, 128, true, true, false, &empty_seeds, &spin_ctx),
            "SDWA SD=1 SDST=10 must taint s10 and fail closed in cfg_direct_mesh_sync_uniform"
        );
    }

    #[test]
    fn x64_sync_diamond_elide_opt_in_elides_execz_sync_diamond_and_rejects_unsafe_cases() {
        use std::collections::BTreeMap;

        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();

        // Flag defaults to OFF when unset (or forced off).
        if std::env::var_os("UCL_X64_SYNC_DIAMOND_ELIDE").is_none() {
            assert!(!super::x64_sync_diamond_elide_wanted(), "UCL_X64_SYNC_DIAMOND_ELIDE must default OFF");
        }

        let cs128 = CsInterface {
            threads: [128, 1, 1],
            tid_components: 1,
            ..Default::default()
        };
        let empty_wl = BTreeMap::new();
        let empty_be = BTreeMap::new();
        let spin_ctx = super::SpinExchangeCtx {
            uses_spin: true,
            track_global_order: false,
            whole_live: &empty_wl,
            batch_end: &empty_be,
        };
        let empty_seeds: super::super::waterfall::WaterfallSeeds = Default::default();

        let build_execz_diamond = |body: Vec<u8>, merge: Vec<u8>| -> Vec<u8> {
            assert_eq!(body.len() % 4, 0);
            [
                ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 192), ("VSRC1", 0)]),
                ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 106)]),
                ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", (body.len() / 4) as u64)]),
                body,
                merge,
                ins("S_ENDPGM", "ENC_SOPP", &[]),
            ]
            .concat()
        };

        // Positive case: `S_CBRANCH_EXECZ` skips `V_READLANE_B32 s12, v0, 35; V_ADD_NC_U32 v2, s12, v0`
        // where `s12` is dead at `merge` (merge restores `EXEC` and stores `v2`).
        let safe_body = [
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 12), ("SRC0", 256), ("SRC1", 163)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 12), ("VSRC1", 0)]),
        ]
        .concat();
        let safe_merge = [
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 10)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 2), ("SADDR", 125)]),
        ]
        .concat();
        let safe_code = build_execz_diamond(safe_body, safe_merge.clone());
        let safe_cfg = super::super::cfg::Cfg::build(&safe_code).expect("safe execz cfg");
        let b0 = safe_cfg.rpo[0];
        assert!(
            super::analyze_compute_partner_present(&safe_cfg, &cs128, &empty_seeds, &spin_ctx, false).is_none(),
            "with elision OFF, S_CBRANCH_EXECZ around V_READLANE must fail closed"
        );
        let elided = super::analyze_compute_partner_present(&safe_cfg, &cs128, &empty_seeds, &spin_ctx, true)
            .expect("with elision ON, safe S_CBRANCH_EXECZ sync-diamond must qualify");
        assert!(
            elided.elided_execz.contains(&b0),
            "elided_execz must record the S_CBRANCH_EXECZ header block {b0}: {:?}",
            elided.elided_execz
        );

        // Linearizer integration: when `UCL_X64_SYNC_DIAMOND_ELIDE=1`, single-block `always_run`
        // `S_CBRANCH_EXECZ` sync-diamond promotes its sync body to `always_run == true` (zero
        // `block_guard` selects), and translates + validates cleanly.
        {
            let _off = super::set_x64_sync_diamond_elide_for_test(false);
            let items_off = super::plan_linearize(
                &safe_cfg,
                128,
                true,
                true,
                super::LinearizeBarrierMode::Linearize,
                0,
                &empty_seeds,
                &spin_ctx,
            )
            .expect("linearize safe execz off");
            assert!(
                items_off.iter().any(|it| matches!(it, super::DirectMeshDagItem::Block { has_sync: true, always_run: false, .. })),
                "with UCL_X64_SYNC_DIAMOND_ELIDE=0, sync body must stay guarded (always_run=false): {items_off:?}"
            );
        }
        {
            let _on = super::set_x64_sync_diamond_elide_for_test(true);
            let _lin = recomp::emit::set_x64_compute_linearize_for_test(true);
            let items_on = super::plan_linearize(
                &safe_cfg,
                128,
                true,
                true,
                super::LinearizeBarrierMode::Linearize,
                0,
                &empty_seeds,
                &spin_ctx,
            )
            .expect("linearize safe execz on");
            assert!(
                items_on.iter().any(|it| matches!(it, super::DirectMeshDagItem::Block { has_sync: true, always_run: true, .. })),
                "with UCL_X64_SYNC_DIAMOND_ELIDE=1, elidable sync body must promote to always_run=true: {items_on:?}"
            );
            let k = kernel::translate_compute(&safe_code, split_opts(), &cs128)
                .expect("translate elided execz sync-diamond");
            validate::validate(&k.dxil).expect("validate elided execz sync-diamond");
        }

        // Negative 1: `s12` written by `V_READLANE_B32` inside diamond IS live at `merge` -> reject.
        let live_merge = [
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 10)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 12), ("VSRC1", 0)]),
        ]
        .concat();
        let live_code = build_execz_diamond(
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 12), ("SRC0", 256), ("SRC1", 163)]),
            live_merge,
        );
        let live_cfg = super::super::cfg::Cfg::build(&live_code).expect("live s12 cfg");
        assert!(
            super::analyze_compute_partner_present(&live_cfg, &cs128, &empty_seeds, &spin_ctx, true).is_none(),
            "live non-EXEC SGPR written inside EXECZ diamond must fail closed"
        );

        // Negative 2: `S_BARRIER` inside diamond -> reject.
        let bar_code = build_execz_diamond(ins("S_BARRIER", "ENC_SOPP", &[]), safe_merge.clone());
        let bar_cfg = super::super::cfg::Cfg::build(&bar_code).expect("bar diamond cfg");
        assert!(
            super::analyze_compute_partner_present(&bar_cfg, &cs128, &empty_seeds, &spin_ctx, true).is_none(),
            "S_BARRIER inside EXECZ diamond must fail closed"
        );

        // Negative 3: unguarded `SMEM` (`S_LOAD_DWORD`) inside diamond -> reject.
        let smem_body = [
            ins("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 14), ("SBASE", 0), ("OFFSET", 16), ("SOFFSET", 125)]),
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 12), ("SRC0", 256), ("SRC1", 163)]),
        ]
        .concat();
        let smem_code = build_execz_diamond(smem_body, safe_merge.clone());
        let smem_cfg = super::super::cfg::Cfg::build(&smem_code).expect("smem diamond cfg");
        assert!(
            super::analyze_compute_partner_present(&smem_cfg, &cs128, &empty_seeds, &spin_ctx, true).is_none(),
            "unguarded SMEM inside EXECZ diamond must fail closed"
        );

        // Negative 4: `S_NOT_B64 exec, exec` inside diamond breaks `EXEC == 0` invariant -> reject.
        let exec_mut_body = [
            ins("S_NOT_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)]),
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 12), ("SRC0", 256), ("SRC1", 163)]),
        ]
        .concat();
        let exec_mut_code = build_execz_diamond(exec_mut_body, safe_merge);
        let exec_mut_cfg = super::super::cfg::Cfg::build(&exec_mut_code).expect("exec mut cfg");
        assert!(
            super::analyze_compute_partner_present(&exec_mut_cfg, &cs128, &empty_seeds, &spin_ctx, true).is_none(),
            "non-zero EXEC mutation inside EXECZ diamond must fail closed"
        );
    }

    #[test]
    fn can_fit_dm_loop_any_pregate_and_linearize_rejects_sendmsg_setreg_in_guarded_sync() {
        use std::collections::BTreeMap;

        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();

        // Keep `UCL_X64_COMPUTE_LINEARIZE` default OFF when env var is unset.
        if std::env::var_os("UCL_X64_COMPUTE_LINEARIZE").is_none() {
            assert!(!recomp::emit::x64_compute_linearize_wanted(), "UCL_X64_COMPUTE_LINEARIZE must default OFF");
        }

        // 1. `Lw::can_fit_dm_loop_any` exact 32 KiB TGSM boundary check on 256t (`waves = 4`, `slot = 32`):
        //    Single-buffered `Partner::Present`: 2 * 32 * 4 = 256 dwords + 1 xw + 2 dm_loop_any = 259 dwords.
        //    Max guest LDS = 8192 - 259 = 7933 dwords (31,732 B).
        let cs256 = CsInterface {
            threads: [256, 1, 1],
            tid_components: 1,
            lds_bytes: Some(7933 * 4),
            ..Default::default()
        };
        let lw256 = super::super::lower::Lw::new(
            &[],
            &Default::default(),
            split_opts(),
            &kernel::Entry::Compute(cs256),
        );
        assert!(lw256.can_fit_dm_loop_any(false, 32, None), "no-LDS must fit dm_loop_any");
        assert!(
            lw256.can_fit_dm_loop_any(true, 32, Some(7933 * 4)),
            "7933 dwords + 256 + 1 + 2 == 8192 must fit dm_loop_any"
        );
        assert!(
            !lw256.can_fit_dm_loop_any(true, 32, Some(7934 * 4)),
            "7934 dwords + 256 + 1 + 2 == 8193 must fail can_fit_dm_loop_any pre-gate"
        );
        assert!(
            !lw256.can_fit_dm_loop_any(true, 32, Some(32_256)),
            "32_256 B guest LDS must fail can_fit_dm_loop_any pre-gate"
        );

        // 2. `plan_linearize` rejects `S_SETREG*` and non-NOP `S_SENDMSG` inside non-`always_run`
        //    `has_sync` blocks, while allowing `S_SENDMSG(0)` (`MSG_NOP`).
        let empty_wl = BTreeMap::new();
        let empty_be = BTreeMap::new();
        let spin_ctx = super::SpinExchangeCtx {
            uses_spin: true,
            track_global_order: false,
            whole_live: &empty_wl,
            batch_end: &empty_be,
        };
        let empty_seeds: super::super::waterfall::WaterfallSeeds = Default::default();

        let mk_guarded_sync = |extra: Vec<u8>| -> Vec<u8> {
            let body = [ins("S_BARRIER", "ENC_SOPP", &[]), extra].concat();
            [
                ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 192), ("VSRC1", 0)]),
                ins("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", (body.len() / 4) as u64)]),
                body,
                ins("S_ENDPGM", "ENC_SOPP", &[]),
            ]
            .concat()
        };

        let setreg_cfg = super::super::cfg::Cfg::build(&mk_guarded_sync(ins(
            "S_SETREG_B32",
            "ENC_SOPK",
            &[("SDST", 0), ("SIMM16", 0x0801)],
        )))
        .expect("setreg cfg");
        assert!(
            super::plan_linearize(
                &setreg_cfg,
                128,
                true,
                true,
                super::LinearizeBarrierMode::Linearize,
                0,
                &empty_seeds,
                &spin_ctx,
            )
            .is_none(),
            "S_SETREG inside non-always_run has_sync block must be rejected by plan_linearize"
        );

        let sendmsg_cfg = super::super::cfg::Cfg::build(&mk_guarded_sync(ins(
            "S_SENDMSG",
            "ENC_SOPP",
            &[("SIMM16", 1)],
        )))
        .expect("sendmsg cfg");
        assert!(
            super::plan_linearize(
                &sendmsg_cfg,
                128,
                true,
                true,
                super::LinearizeBarrierMode::Linearize,
                0,
                &empty_seeds,
                &spin_ctx,
            )
            .is_none(),
            "non-NOP S_SENDMSG inside non-always_run has_sync block must be rejected by plan_linearize"
        );

        let sendmsg_nop_cfg = super::super::cfg::Cfg::build(&mk_guarded_sync(ins(
            "S_SENDMSG",
            "ENC_SOPP",
            &[("SIMM16", 0)],
        )))
        .expect("sendmsg nop cfg");
        assert!(
            super::plan_linearize(
                &sendmsg_nop_cfg,
                128,
                true,
                true,
                super::LinearizeBarrierMode::Linearize,
                0,
                &empty_seeds,
                &spin_ctx,
            )
            .is_some(),
            "S_SENDMSG(0) (MSG_NOP) inside non-always_run has_sync block remains allowed"
        );
    }
}

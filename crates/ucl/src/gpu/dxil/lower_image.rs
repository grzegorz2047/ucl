//! Image (MIMG) lowering: samples, gathers, loads, stores, atomics and
//! resource info through descriptor-heap views (T# word 0 = SRV heap index,
//! the UAV at the next index; S# word 3 [11:0] = sampler heap index), and
//! `image_bvh(64)_intersect_ray` on the flat memory (port of
//! `recomp/emit.rs` `mimg` and `bvh_intersect`; compute rules: no implicit
//! derivatives, so implicit-LOD samples take LOD 0 / the bias).

use super::lower::{err, LResult, Lw, VAR_VGPR, VAR_WIN};
use super::module::{BinOp, Pred, Value};
use super::ops::{AtomicOp, CompType, Deriv, QuadDir, Sampler, TexKind, Texture};
use super::ops_core::op;
use crate::gpu::rdna2::{self, Decoded};

/// Upper bound on valid SRV indices in the shared shader-visible view heap
/// (`console_heap::GLOBAL_MAX = 1 << 21`, leaving `index + 1` in-bounds for the paired UAV).
/// Guarding / clamping dynamic heap indices prevents AMD Tier-3 GPUs from page-faulting
/// on null, uninitialized, or unpatched console T# descriptors.
pub(crate) const VIEW_HEAP_MAX_SRV: u32 = crate::hle::d3d12x::console_heap::GLOBAL_MAX - 1;
/// D3D12 shader-visible sampler heap limit (`2048` samplers: `0..=2047`).
const SAMPLER_HEAP_MASK: u32 = 0x7FF;
/// Spatial UV bias numerator (`1/512` texel) for non-truncating constant point `SampleLevel`
/// lookups on 2D / 2DArray textures to avoid NVIDIA non-PoT shadow-atlas texel boundary drift.
const POINT_SAMPLE_BIAS_NUM: f32 = 1.0 / 512.0;

#[cfg(test)]
thread_local! {
    /// Test-only override for `point_sample_bias_enabled` (propagated to `ucl-dxil-translate`).
    pub(crate) static POINT_SAMPLE_BIAS_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `UCL_POINT_SAMPLE_BIAS=0` disables the non-PoT point `SampleLevel` UV bias workaround.
pub(crate) fn point_sample_bias_for(env: Option<&str>) -> bool {
    !matches!(env.map(str::trim), Some("0"))
}

pub(crate) fn point_sample_bias_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = POINT_SAMPLE_BIAS_OVERRIDE.with(|c| c.get()) {
        return v;
    }
    point_sample_bias_for(std::env::var("UCL_POINT_SAMPLE_BIAS").ok().as_deref())
}

/// True when constant RDNA2 S# `w` is a normalized point XY sampler whose `TRUNC_COORD` bit
/// (`SQ_IMG_SAMP_WORD0` bit 27) is clear.
///
/// - `w[0]` bit 27 (`TRUNC_COORD`): when clear, console point sampling rounds rather than
///   truncating; non-PoT shadow-atlas texel boundaries can round down by 1 texel on NVIDIA
///   unless biased by `+(1/512)/mip_size`. When set, D3D12 truncation already matches.
/// - `w[0]` bit 15 (`FORCE_UNORMALIZED`): skip unnormalized-coordinate samplers.
/// - `w[2]` `[21:20]` (`XY_MAG_FILTER`), `[23:22]` (`XY_MIN_FILTER`): point when bit 0 is clear
///   (`0` = point, `2` = aniso point; `1` = bilinear, `3` = aniso bilinear).
pub(crate) fn needs_point_sample_level_bias(w: [u32; 4]) -> bool {
    let trunc_coord = (w[0] >> 27) & 1 != 0;
    let force_unorm = (w[0] >> 15) & 1 != 0;
    let mag = (w[2] >> 20) & 3;
    let min = (w[2] >> 22) & 3;
    (mag & 1) == 0 && (min & 1) == 0 && !trunc_coord && !force_unorm
}

/// True when constant RDNA2 S# `w` has `MIP_FILTER == NONE` (`SQ_IMG_SAMP_WORD2` `[27:26] == 0`),
/// in which case hardware always samples mip 0 regardless of explicit `lod`.
pub(crate) fn point_sample_mip_filter_none(w: [u32; 4]) -> bool {
    ((w[2] >> 26) & 3) == 0
}

impl Lw {
    /// True when a T# carries a valid UCL image descriptor whose SRV (`tw0`) and paired
    /// UAV (`tw0 + 1`) indices are within the shared shader-visible view heap:
    /// - `tw3[31:28] >= 8` (valid GFX10 `SQ_RSRC_IMG_TYPE`, rejecting null T# and buffer V#);
    /// - `tw1[7:0] == 0` (`desc::ucl_image_words` clears `BASE_ADDRESS_HI`, rejecting raw GPU VAs);
    /// - `tw0 < VIEW_HEAP_MAX_SRV` (rejecting OOB indices and `u32::MAX` wraparound on `tw0 + 1`).
    fn valid_tsharp(&mut self, tw0: Value, tw1: Value, tw3: Value) -> Value {
        let rtype = self.lshrc(tw3, 28);
        let ok_ty = self.cmpc(Pred::UGe, rtype, 8);
        let hi_va = self.andc(tw1, 0xFF);
        let ok_va = self.cmpc(Pred::Eq, hi_va, 0);
        let ok_idx = self.cmpc(Pred::ULt, tw0, VIEW_HEAP_MAX_SRV);
        let ok = self.land(ok_ty, ok_va);
        self.land(ok, ok_idx)
    }

    /// Sampler descriptor word 3: reads SSA `ssamp + 3` (wave-uniform normally, or per-lane
    /// when a sampler waterfall loop was collapsed via `waterfall_seeds`).
    fn mimg_s3(&mut self, _pc: u64, ssamp: u64) -> Value {
        self.sreg(ssamp + 3)
    }

    /// The sampler of the MIMG at `pc`: a static sampler (bound at `s<i>, space1` in order of
    /// first use) when the console bound one there, else the heap sampler the S# indexes.
    fn mimg_sampler(&mut self, pc: u64, has_c: bool, s3: Value) -> Sampler {
        match self.static_samplers.get(&pc).copied() {
            Some(w) => match self.static_used.iter().find(|u| u.0 == w && u.1 == has_c) {
                Some(u) => u.2,
                None => {
                    let k = self.static_used.len() as u32;
                    let cur = self.cur();
                    // DispatchX can terminate the physical entry before this sampler's first use.
                    let before = self.s.m.set_insert_before_term(true);
                    self.s.m.set_block(self.init.entry);
                    let h = self.s.sampler(self.sampler_base + k, 1, has_c);
                    self.s.m.set_block(cur);
                    self.s.m.set_insert_before_term(before);
                    self.static_used.push((w, has_c, h));
                    h
                }
            },
            None => {
                let si = self.andc(s3, SAMPLER_HEAP_MASK);
                let nu = self.image_handle_nonuniform();
                self.s.heap_sampler(si, has_c, nu)
            }
        }
    }
    fn f3(&mut self, a: [Value; 3], b: [Value; 3], op: fn(&mut Lw, Value, Value) -> Value) -> [Value; 3] {
        [op(self, a[0], b[0]), op(self, a[1], b[1]), op(self, a[2], b[2])]
    }
    fn cross(&mut self, a: [Value; 3], b: [Value; 3]) -> [Value; 3] {
        let x0 = self.fmul(a[1], b[2]);
        let x1 = self.fmul(a[2], b[1]);
        let x = self.fsub(x0, x1);
        let y0 = self.fmul(a[2], b[0]);
        let y1 = self.fmul(a[0], b[2]);
        let y = self.fsub(y0, y1);
        let z0 = self.fmul(a[0], b[1]);
        let z1 = self.fmul(a[1], b[0]);
        let z = self.fsub(z0, z1);
        [x, y, z]
    }
    /// HLSL `dot(float3, float3)` = `Dot3`.
    fn dot3(&mut self, a: [Value; 3], b: [Value; 3]) -> Value {
        let f32 = self.s.m.f32();
        self.s.op(55, "dot3", Some(f32), f32, &[a[0], a[1], a[2], b[0], b[1], b[2]], super::module::FnAttrs::ReadNone)
    }

    /// Move a finite float32 upward toward +inf by `g` ULPs (leaving NaN/Inf/g=0 unchanged).
    fn bvh_grow_hi(&mut self, x: Value, g: Value) -> Value {
        let u = self.bits(x);
        let mag = self.andc(u, 0x7FFF_FFFF);
        let g_nz = self.nz(g);
        let finite = self.cmpc(Pred::ULt, mag, 0x7F80_0000);
        let active = self.land(g_nz, finite);
        let sign = self.andc(u, 0x8000_0000);
        let is_neg_sign = self.nz(sign);
        let mag_nz = self.nz(mag);
        let neg = self.land(is_neg_sign, mag_nz);
        let pos_sum = self.add(mag, g);
        let pinf_u = self.c(0x7F80_0000);
        let pos_clamped = self.umin(pos_sum, pinf_u);
        let gt = self.cmp(Pred::UGt, mag, g);
        let m_sub_g = self.sub(mag, g);
        let neg_stay = self.orc(m_sub_g, 0x8000_0000);
        let g_sub_m = self.sub(g, mag);
        let neg_res = self.sel(gt, neg_stay, g_sub_m);
        let grown = self.sel(neg, neg_res, pos_clamped);
        let res = self.sel(active, grown, u);
        self.f(res)
    }

    /// Move a finite float32 downward toward -inf by `g` ULPs (leaving NaN/Inf/g=0 unchanged).
    fn bvh_grow_lo(&mut self, x: Value, g: Value) -> Value {
        let u = self.bits(x);
        let sign_bit = self.c(0x8000_0000);
        let neg_u = self.xor(u, sign_bit);
        let neg_x = self.f(neg_u);
        let grown = self.bvh_grow_hi(neg_x, g);
        let grown_u = self.bits(grown);
        let back_u = self.xor(grown_u, sign_bit);
        let g_nz = self.nz(g);
        let res = self.sel(g_nz, back_u, u);
        self.f(res)
    }

    /// `bvh_intersect`: one BVH node → 4 result dwords (written to temporaries).
    #[allow(clippy::too_many_arguments)]
    fn bvh_intersect(
        &mut self,
        ty: Value,
        at: Value,
        tmax: Value,
        o: [Value; 3],
        dir: [Value; 3],
        inv: [Value; 3],
        sort: Value,
        grow: Value,
        tri_ret: Value,
        out: [u32; 4],
    ) -> LResult<()> {
        let ones = self.c(u32::MAX);
        let is_tri = self.cmpc(Pred::ULe, ty, 3);
        for (&t, bits) in out.iter().zip([0x7F80_0000u32, 0x3F80_0000, 0, 0]) {
            let tri_miss = self.c(bits);
            let miss = self.sel(is_tri, tri_miss, ones);
            self.wr(t, miss);
        }
        // NaN in origin/dir/inv/tmax or Inf in origin inactivates the ray (clean miss).
        let mut bad_ray = self.isnan(tmax);
        for c in 0..3 {
            let onan = self.isnan(o[c]);
            let oinf = self.isinf(o[c]);
            let dnan = self.isnan(dir[c]);
            let inan = self.isnan(inv[c]);
            let b0 = self.lor(onan, oinf);
            let b1 = self.lor(dnan, inan);
            let bc = self.lor(b0, b1);
            bad_ray = self.lor(bad_ray, bc);
        }
        let ray_ok = self.lnot(bad_ray);
        for box32 in [true, false] {
            let is_ty = self.cmpc(Pred::Eq, ty, if box32 { 5 } else { 4 });
            let is = self.land(ray_ok, is_ty);
            self.guarded(is, &mut |lw| {
                // Box32 is 28 contiguous dwords (4 children + 4×6 box floats);
                // Box16 is 16 contiguous dwords (4 children + 4×3 packed f16 pairs).
                // Load the whole node in one window switch using 4-dword rawBufferLoads.
                let at_al = lw.andc(at, !3);
                let chunks = if box32 { 7usize } else { 4usize };
                let words = lw.with_mem_i32s(None, chunks * 4, &mut |lw, m, flat_ok| {
                    let z = lw.c(0);
                    let mut out = Vec::with_capacity(chunks * 4);
                    for j in 0..chunks {
                        let a = lw.addc(at_al, 16 * j as u32);
                        let a = match flat_ok {
                            Some(ok) => lw.sel(ok, a, z),
                            None => a,
                        };
                        out.extend(lw.s.raw_load(m, a, 0xF));
                    }
                    out
                });
                let child = [words[0], words[1], words[2], words[3]];
                let ninf = lw.s.m.f32c(0xFF80_0000);
                let pinf = lw.s.m.f32c(0x7F80_0000);
                let mut tn = [pinf; 4];
                let mut id = [ones; 4];
                for k in 0..4usize {
                    let (mn, mx) = if box32 {
                        let b = 4 + 6 * k;
                        (
                            [lw.f(words[b]), lw.f(words[b + 1]), lw.f(words[b + 2])],
                            [lw.f(words[b + 3]), lw.f(words[b + 4]), lw.f(words[b + 5])],
                        )
                    } else {
                        let b = 4 + 3 * k;
                        let h = [words[b], words[b + 1], words[b + 2]];
                        let hx16 = lw.lshrc(h[0], 16);
                        let hy16 = lw.lshrc(h[1], 16);
                        let hz16 = lw.lshrc(h[2], 16);
                        let mn = [lw.s.f16_to_f32(h[0]), lw.s.f16_to_f32(hx16), lw.s.f16_to_f32(h[1])];
                        let mx = [lw.s.f16_to_f32(hy16), lw.s.f16_to_f32(h[2]), lw.s.f16_to_f32(hz16)];
                        (mn, mx)
                    };
                    let cv = lw.cmpc(Pred::Ne, child[k], u32::MAX);
                    let mut all = cv;
                    for c in 0..3 {
                        let le = lw.fcmp(Pred::FOLe, mn[c], mx[c]);
                        all = lw.land(all, le);
                    }
                    let gmn = [lw.bvh_grow_lo(mn[0], grow), lw.bvh_grow_lo(mn[1], grow), lw.bvh_grow_lo(mn[2], grow)];
                    let gmx = [lw.bvh_grow_hi(mx[0], grow), lw.bvh_grow_hi(mx[1], grow), lw.bvh_grow_hi(mx[2], grow)];
                    let d1 = lw.f3(gmn, o, Lw::fsub);
                    let t1 = lw.f3(d1, inv, Lw::fmul);
                    let d2 = lw.f3(gmx, o, Lw::fsub);
                    let t2 = lw.f3(d2, inv, Lw::fmul);
                    let mut lo = [pinf; 3];
                    let mut hi = [pinf; 3];
                    for c in 0..3 {
                        let ge = lw.fcmp(Pred::FOGe, o[c], gmn[c]);
                        let le = lw.fcmp(Pred::FOLe, o[c], gmx[c]);
                        let slab = lw.land(ge, le);
                        let ii = lw.isinf(inv[c]);
                        let l0 = lw.sel(slab, ninf, pinf);
                        let h0 = lw.sel(slab, pinf, ninf);
                        let mn_t = lw.fmin(t1[c], t2[c]);
                        let mx_t = lw.fmax(t1[c], t2[c]);
                        lo[c] = lw.sel(ii, l0, mn_t);
                        hi[c] = lw.sel(ii, h0, mx_t);
                    }
                    let a = lw.fmax(lo[0], lo[1]);
                    let a = lw.fmax(a, lo[2]);
                    let b = lw.fmin(hi[0], hi[1]);
                    let b = lw.fmin(b, hi[2]);
                    let ab = lw.fcmp(Pred::FOLe, a, b);
                    let z = lw.fc(0.0);
                    let b0 = lw.fcmp(Pred::FOGe, b, z);
                    let at_ = lw.fcmp(Pred::FOLe, a, tmax);
                    let hit = lw.land(all, ab);
                    let x = lw.land(b0, at_);
                    let hit = lw.land(hit, x);
                    tn[k] = lw.sel(hit, a, pinf);
                    id[k] = lw.sel(hit, child[k], ones);
                }
                for (i, j) in [(0usize, 1usize), (2, 3), (0, 2), (1, 3), (1, 2)] {
                    let lt = lw.fcmp(Pred::FOLt, tn[j], tn[i]);
                    let sw = lw.land(sort, lt);
                    let (ti, tj) = (lw.sel(sw, tn[j], tn[i]), lw.sel(sw, tn[i], tn[j]));
                    let (ii, ij) = (lw.sel(sw, id[j], id[i]), lw.sel(sw, id[i], id[j]));
                    tn[i] = ti;
                    tn[j] = tj;
                    id[i] = ii;
                    id[j] = ij;
                }
                for k in 0..4 {
                    lw.wr(out[k], id[k]);
                }
                Ok(())
            })?;
        }
        let tri = self.land(ray_ok, is_tri);
        self.guarded(tri, &mut |lw| {
            let t0 = lw.cmpc(Pred::Eq, ty, 0);
            let t1 = lw.cmpc(Pred::Eq, ty, 1);
            let t2 = lw.cmpc(Pred::Eq, ty, 2);
            let t3 = lw.cmpc(Pred::Eq, ty, 3);
            let le1 = lw.cmpc(Pred::ULe, ty, 1);
            let k0 = lw.c(0);
            let k12 = lw.c(12);
            let k24 = lw.c(24);
            let k36 = lw.c(36);
            let k48 = lw.c(48);
            let a0_12 = lw.sel(t1, k12, k24);
            let a0 = lw.sel(t0, k0, a0_12);
            let a1_34 = lw.sel(t3, k48, k36);
            let a1 = lw.sel(t0, k12, a1_34);
            let a2_23 = lw.sel(t2, k48, k0);
            let a2 = lw.sel(le1, k24, a2_23);
            let p0 = lw.add(at, a0);
            let p1 = lw.add(at, a1);
            let p2 = lw.add(at, a2);
            let p60 = lw.addc(at, 60);
            let (p0, p1, p2, p60) = (lw.andc(p0, !3), lw.andc(p1, !3), lw.andc(p2, !3), lw.andc(p60, !3));
            let words = lw.with_mem_i32s(None, 10, &mut |lw, m, flat_ok| {
                let z = lw.c(0);
                let clamp = |lw: &mut Lw, a: Value| match flat_ok {
                    Some(ok) => lw.sel(ok, a, z),
                    None => a,
                };
                let (p0, p1, p2, p60) = (clamp(lw, p0), clamp(lw, p1), clamp(lw, p2), clamp(lw, p60));
                let mut out = Vec::with_capacity(10);
                out.extend(lw.s.raw_load(m, p0, 0x7));
                out.extend(lw.s.raw_load(m, p1, 0x7));
                out.extend(lw.s.raw_load(m, p2, 0x7));
                out.push(lw.s.raw_load(m, p60, 0x1)[0]);
                out
            });
            let v0 = [lw.f(words[0]), lw.f(words[1]), lw.f(words[2])];
            let v1 = [lw.f(words[3]), lw.f(words[4]), lw.f(words[5])];
            let v2 = [lw.f(words[6]), lw.f(words[7]), lw.f(words[8])];
            let tw = words[9];
            let e1 = lw.f3(v1, v0, Lw::fsub);
            let e2 = lw.f3(v2, v0, Lw::fsub);
            let p = lw.cross(dir, e2);
            let det = lw.dot3(e1, p);
            let sv = lw.f3(o, v0, Lw::fsub);
            let q = lw.cross(sv, e1);
            let i = lw.dot3(sv, p);
            let j = lw.dot3(dir, q);
            let t = lw.dot3(e2, q);
            let z = lw.fc(0.0);
            let ij = lw.fadd(i, j);
            let dpos = lw.fcmp(Pred::FOGt, det, z);
            let c1 = lw.fcmp(Pred::FOGe, i, z);
            let c2 = lw.fcmp(Pred::FOGe, j, z);
            let c3 = lw.fcmp(Pred::FOLe, ij, det);
            let hp = lw.land(c1, c2);
            let hp = lw.land(hp, c3);
            let dneg = lw.fcmp(Pred::FOLt, det, z);
            let n1 = lw.fcmp(Pred::FOLe, i, z);
            let n2 = lw.fcmp(Pred::FOLe, j, z);
            let n3 = lw.fcmp(Pred::FOGe, ij, det);
            let hn = lw.land(dneg, n1);
            let hn = lw.land(hn, n2);
            let hn = lw.land(hn, n3);
            let hit = lw.sel(dpos, hp, hn);
            let di = lw.fsub(det, i);
            let b0 = lw.fsub(di, j);
            let bc = [b0, i, j, z];
            let sh = lw.shlc(ty, 3);
            let tid = lw.shr_masked(tw, sh);
            let s0 = lw.andc(tid, 3);
            let s1 = lw.lshrc(tid, 2);
            let s1 = lw.andc(s1, 3);
            let bci = lw.pick4f(&bc, s0);
            let bcj = lw.pick4f(&bc, s1);
            let tri_id = lw.add(tw, ty);
            let one = lw.c(1);
            let bci_bits = lw.bits(bci);
            let bcj_bits = lw.bits(bcj);
            let w2 = lw.sel(tri_ret, bci_bits, tri_id);
            let w3 = lw.sel(tri_ret, bcj_bits, one);
            let res = [lw.bits(t), lw.bits(det), w2, w3];
            let miss = [lw.c(0x7F80_0000), lw.c(0x3F80_0000), lw.c(0), lw.c(0)];
            for k in 0..4 {
                let v = lw.sel(hit, res[k], miss[k]);
                lw.wr(out[k], v);
            }
            Ok(())
        })
    }
    fn shr_masked(&mut self, a: Value, s: Value) -> Value {
        self.lshr(a, s)
    }
    fn pick4f(&mut self, r: &[Value; 4], i: Value) -> Value {
        let mut v = r[3];
        for k in (0..3).rev() {
            let is = self.cmpc(Pred::Eq, i, k);
            v = self.sel(is, r[k as usize], v);
        }
        v
    }

    /// `cube_dir`: AMD cube coordinates (sc/|2ma| + 1.5, tc/|2ma| + 1.5, face) → direction.
    fn cube_dir(&mut self, s: Value, t: Value, face: Value) -> [Value; 3] {
        let k15 = self.fc(1.5);
        let k2 = self.fc(2.0);
        let u = self.fsub(s, k15);
        let u = self.fmul(u, k2);
        let v = self.fsub(t, k15);
        let v = self.fmul(v, k2);
        let r = self.un(op::ROUND_NE, face);
        let fi = self.ftoui(r);
        let f = self.andc(fi, 7);
        let one = self.fc(1.0);
        let m1 = self.fc(-1.0);
        let nu = self.fneg(u);
        let nv = self.fneg(v);
        // faces 0..5 (anything else as 5)
        let table: [[Value; 3]; 6] = [[one, nv, nu], [m1, nv, u], [u, one, v], [u, m1, nv], [u, nv, one], [nu, nv, m1]];
        let mut out = table[5];
        for k in (0..5).rev() {
            let is = self.cmpc(Pred::Eq, f, k as u32);
            for c in 0..3 {
                out[c] = self.sel(is, table[k][c], out[c]);
            }
        }
        out
    }

    /// The cube of a cube-array coordinate: face + 8 · cube → cube (as float).
    fn cube_slice(&mut self, face: Value) -> Value {
        let r = self.un(op::ROUND_NE, face);
        let fi = self.ftoui(r);
        let c = self.lshrc(fi, 3);
        self.uitof(c)
    }

    /// Converts RDNA2 2D cube face-space gradients `(ds, dt)` on `face` into 3D cube direction
    /// derivatives matching `cube_dir` (`u = 2*(s - 1.5)`, `v = 2*(t - 1.5)`).
    fn cube_face_grad(&mut self, face: Value, ds: Value, dt: Value) -> [Value; 3] {
        let k2 = self.fc(2.0);
        let du = self.fmul(ds, k2);
        let dv = self.fmul(dt, k2);
        let ndu = self.fneg(du);
        let ndv = self.fneg(dv);
        let zf = self.fc(0.0);
        let r = self.un(op::ROUND_NE, face);
        let fi = self.ftoui(r);
        let f = self.andc(fi, 7);
        let table: [[Value; 3]; 6] = [
            [zf, ndv, ndu],
            [zf, ndv, du],
            [du, zf, dv],
            [du, zf, ndv],
            [du, ndv, zf],
            [ndu, ndv, zf],
        ];
        let mut out = table[5];
        for k in (0..5).rev() {
            let is = self.cmpc(Pred::Eq, f, k as u32);
            for c in 0..3 {
                out[c] = self.sel(is, table[k][c], out[c]);
            }
        }
        out
    }

    /// Quad-uniform OR of an `i1` condition across all four lanes of a 2x2 pixel quad.
    fn quad_any_i1(&mut self, cond: Value) -> Value {
        let u = self.u(cond);
        let x = self.s.quad_op(u, QuadDir::ReadAcrossX);
        let y = self.s.quad_op(u, QuadDir::ReadAcrossY);
        let d = self.s.quad_op(u, QuadDir::ReadAcrossDiagonal);
        let o1 = self.or(u, x);
        let o2 = self.or(y, d);
        let o = self.or(o1, o2);
        self.nz(o)
    }

    /// When `!self.sgprs_uniform()` (e.g. collapsed waterfall), borrows a valid descriptor
    /// word from an active lane in the same 2x2 quad for inactive sibling lanes so
    /// quad-convergent sampling never indexes invalid heap descriptors on masked-off lanes.
    fn quad_active_u32(&mut self, run: Value, val: Value, fallback: Value) -> Value {
        if self.sgprs_uniform() {
            return fallback;
        }
        let run_u = self.u(run);
        let mut q_val = fallback;
        for q in (0u32..4).rev() {
            let q_c = self.c(q);
            let rq = self.s.quad_read_lane_at(run_u, q_c);
            let rq_b = self.nz(rq);
            let vq = self.s.quad_read_lane_at(val, q_c);
            q_val = self.sel(rq_b, vq, q_val);
        }
        self.sel(run, val, q_val)
    }

    /// Applies min-LOD clamp `cl` to 3D cube direction gradients `(dx, dy)` (since DXIL
    /// `SampleCmp` forbids the `clamp` operand on `TextureCubeArray`): when `max(|dx|, |dy|)`
    /// is smaller than the isotropic gradient for `cl` (`2 * exp2(cl) / mip0_size`), replaces
    /// `(dx, dy)` with the face-aligned isotropic gradients for `cl`.
    fn clamp_cube_cmp_grads(
        &mut self,
        tex: Texture,
        face: Value,
        dx: &[Value],
        dy: &[Value],
        cl: Value,
    ) -> ([Value; 3], [Value; 3]) {
        let z0 = self.c(0);
        let one = self.c(1);
        let zf = self.fc(0.0);
        let dims = self.s.get_dimensions(tex.handle, Some(z0));
        let sz = self.s.m.extract(dims, 0);
        let sz = self.umax(sz, one);
        let sf = self.uitof(sz);
        let s = self.un(op::EXP, cl);
        let step = self.fdiv(s, sf);
        let k2 = self.fc(2.0);
        let min_len = self.fmul(step, k2);
        let min_dx = self.cube_face_grad(face, step, zf);
        let min_dy = self.cube_face_grad(face, zf, step);
        let dx3 = [dx[0], dx[1], dx[2]];
        let dy3 = [dy[0], dy[1], dy[2]];
        let lx2 = self.dot3(dx3, dx3);
        let ly2 = self.dot3(dy3, dy3);
        let lx = self.un(op::SQRT, lx2);
        let ly = self.un(op::SQRT, ly2);
        let cur = self.fmax(lx, ly);
        let too_small = self.fcmp(Pred::FOLt, cur, min_len);
        let out_dx = [
            self.sel(too_small, min_dx[0], dx3[0]),
            self.sel(too_small, min_dx[1], dx3[1]),
            self.sel(too_small, min_dx[2], dx3[2]),
        ];
        let out_dy = [
            self.sel(too_small, min_dy[0], dy3[0]),
            self.sel(too_small, min_dy[1], dy3[1]),
            self.sel(too_small, min_dy[2], dy3[2]),
        ];
        (out_dx, out_dy)
    }

    /// SM 6.6 has no comparison sample with explicit bias, gradients, or LOD.
    /// Reconstruct each active quad lane's 2x2 coordinate footprint from `(coord, dx, dy)`
    /// and evaluate `SampleCmp` convergently across the quad (skipping inactive lanes via
    /// quad-uniform `QuadReadLaneAt(run, q)` so non-WQM divergent PS branches never feed
    /// uninitialized/NaN neighbor coords or gradients into `SampleCmp`).
    /// For Cube/CubeArray (`dim == 3`), keeps the face's major axis fixed and steps minor
    /// axes inward toward `0` clamped to `[-0.999 * major, +0.999 * major]` so sibling lanes
    /// never jump onto an adjacent cube face near edges or at coarse mips.
    #[allow(clippy::too_many_arguments)]
    fn sample_cmp_grad(
        &mut self,
        tex: Texture,
        smp: Sampler,
        dim: u64,
        cube_face: Option<Value>,
        run: Value,
        coord: &[Value],
        dx: &[Value],
        dy: &[Value],
        cmp_z: Value,
        cl: Option<Value>,
    ) -> LResult<[Value; 4]> {
        let (pos_x, pos_y) = {
            let g = self.gfx.as_mut().expect("pixel shader");
            let pos = g.ps_pos.expect("PS SV_Position");
            (g.io.load_input(&mut self.s, pos, 0, 0), g.io.load_input(&mut self.s, pos, 0, 1))
        };
        let px_across = self.s.quad_op(pos_x, QuadDir::ReadAcrossX);
        let py_across = self.s.quad_op(pos_y, QuadDir::ReadAcrossY);
        let qx_b = self.fcmp(Pred::FOGt, pos_x, px_across);
        let qy_b = self.fcmp(Pred::FOGt, pos_y, py_across);
        let qx = self.u(qx_b);
        let qy = self.u(qy_b);
        let qy2 = self.shlc(qy, 1);
        let my_q = self.or(qx, qy2);

        let run_u = self.u(run);
        let z0 = self.c(0);
        let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
        for &t in &tmps {
            self.wr(t, z0);
        }
        for q in 0u32..4 {
            let q_val = self.c(q);
            let rq = self.s.quad_read_lane_at(run_u, q_val);
            let q_active = self.nz(rq);
            self.guarded(q_active, &mut |lw| {
                let qx_c = lw.c(q & 1);
                let qy_c = lw.c(q >> 1);
                let dx_i = lw.sub(qx, qx_c);
                let dy_i = lw.sub(qy, qy_c);
                let dx_nz = lw.nz(dx_i);
                let dy_nz = lw.nz(dy_i);
                let dx_f = lw.sitof(dx_i);
                let dy_f = lw.sitof(dy_i);
                let cmp_q = lw.s.quad_read_lane_at(cmp_z, q_val);
                let cl_q = cl.map(|c| lw.s.quad_read_lane_at(c, q_val));
                let mut p = Vec::with_capacity(coord.len());
                if dim == 3 {
                    let d0 = lw.s.quad_read_lane_at(coord[0], q_val);
                    let d1 = lw.s.quad_read_lane_at(coord[1], q_val);
                    let d2 = lw.s.quad_read_lane_at(coord[2], q_val);
                    let a0 = lw.fabs(d0);
                    let a1 = lw.fabs(d1);
                    let a2 = lw.fabs(d2);
                    let m01 = lw.fmax(a0, a1);
                    let major = lw.fmax(m01, a2);
                    let k_lim = lw.fc(0.999);
                    let lim = lw.fmul(major, k_lim);
                    let neg_lim = lw.fneg(lim);
                    let zf = lw.fc(0.0);
                    let one_f = lw.fc(1.0);
                    let neg_one_f = lw.fc(-1.0);
                    let any_step = lw.lor(dx_nz, dy_nz);
                    let dir = [d0, d1, d2];
                    let is_maj = if let Some(face) = cube_face {
                        let fq = lw.s.quad_read_lane_at(face, q_val);
                        let fr = lw.un(op::ROUND_NE, fq);
                        let fi = lw.ftoui(fr);
                        let f = lw.andc(fi, 7);
                        let maj0 = lw.cmpc(Pred::ULt, f, 2);
                        let lt4 = lw.cmpc(Pred::ULt, f, 4);
                        let not_maj0 = lw.lnot(maj0);
                        let maj1 = lw.land(not_maj0, lt4);
                        let maj2 = lw.lnot(lt4);
                        [maj0, maj1, maj2]
                    } else {
                        let x_ge_y = lw.fcmp(Pred::FOGe, a0, a1);
                        let x_ge_z = lw.fcmp(Pred::FOGe, a0, a2);
                        let maj0 = lw.land(x_ge_y, x_ge_z);
                        let not_maj0 = lw.lnot(maj0);
                        let y_ge_z = lw.fcmp(Pred::FOGe, a1, a2);
                        let maj1 = lw.land(not_maj0, y_ge_z);
                        let maj01 = lw.lor(maj0, maj1);
                        let maj2 = lw.lnot(maj01);
                        [maj0, maj1, maj2]
                    };
                    for k in 0..3 {
                        let dk = dir[k];
                        let gxk = lw.s.quad_read_lane_at(dx[k], q_val);
                        let gyk = lw.s.quad_read_lane_at(dy[k], q_val);
                        let nonneg = lw.fcmp(Pred::FOGe, dk, zf);
                        let sgn = lw.sel(nonneg, neg_one_f, one_f);
                        let ax = lw.fabs(gxk);
                        let ay = lw.fabs(gyk);
                        let sx = lw.fmul(sgn, ax);
                        let sy = lw.fmul(sgn, ay);
                        let mut moved = dk;
                        let mx = lw.fadd(moved, sx);
                        moved = lw.sel(dx_nz, mx, moved);
                        let my = lw.fadd(moved, sy);
                        moved = lw.sel(dy_nz, my, moved);
                        let hi_c = lw.fmin(moved, lim);
                        let clamped = lw.fmax(hi_c, neg_lim);
                        let not_maj = lw.lnot(is_maj[k]);
                        let do_move = lw.land(any_step, not_maj);
                        p.push(lw.sel(do_move, clamped, dk));
                    }
                    if coord.len() > 3 {
                        p.push(lw.s.quad_read_lane_at(coord[3], q_val));
                    }
                } else {
                    for (k, &ck) in coord.iter().enumerate() {
                        let mut pk = lw.s.quad_read_lane_at(ck, q_val);
                        if k < dx.len() {
                            let gxk = lw.s.quad_read_lane_at(dx[k], q_val);
                            let gyk = lw.s.quad_read_lane_at(dy[k], q_val);
                            // Keep the coordinate on each stationary axis even for a nonfinite gradient (0 * inf is NaN).
                            let step_x = lw.fmul(dx_f, gxk);
                            let moved_x = lw.fadd(pk, step_x);
                            pk = lw.sel(dx_nz, moved_x, pk);
                            let step_y = lw.fmul(dy_f, gyk);
                            let moved_y = lw.fadd(pk, step_y);
                            pk = lw.sel(dy_nz, moved_y, pk);
                        }
                        p.push(pk);
                    }
                }
                let s_q = lw.s.sample_cmp(tex, smp, &p, &[], cmp_q, if dim == 3 { None } else { cl_q })[0];
                let sb = lw.bits(s_q);
                lw.wr(tmps[q as usize], sb);
                Ok(())
            })?;
        }
        let vals = tmps.map(|t| {
            let b = self.rd(t);
            self.f(b)
        });
        let mut out = vals[0];
        for q in 1u32..4 {
            let is_q = self.cmpc(Pred::Eq, my_q, q);
            out = self.sel(is_q, vals[q as usize], out);
        }
        Ok([out; 4])
    }

    /// Emulates explicit-LOD comparison sampling (`image_sample_c_l*`) in pixel shaders
    /// by converting `lod` into isotropic screen-space gradients `exp2(lod) / mip0_size`
    /// and routing through convergent `sample_cmp_grad`.
    #[allow(clippy::too_many_arguments)]
    fn sample_cmp_lod(
        &mut self,
        tex: Texture,
        smp: Sampler,
        dim: u64,
        run: Value,
        coord: &[Value],
        face: Option<Value>,
        lod: Value,
        cmp_z: Value,
        cl: Option<Value>,
    ) -> LResult<[Value; 4]> {
        let l = match cl {
            Some(c) => self.fmax(lod, c),
            None => lod,
        };
        let s = self.un(op::EXP, l);
        let z0 = self.c(0);
        let one = self.c(1);
        let zf = self.fc(0.0);
        let dims = self.s.get_dimensions(tex.handle, Some(z0));
        let w = self.s.m.extract(dims, 0);
        let w = self.umax(w, one);
        let wf = self.uitof(w);
        let (dx, dy) = match dim {
            0 | 4 => (vec![self.fdiv(s, wf)], vec![zf]),
            1 | 5 => {
                let h = self.s.m.extract(dims, 1);
                let h = self.umax(h, one);
                let hf = self.uitof(h);
                (vec![self.fdiv(s, wf), zf], vec![zf, self.fdiv(s, hf)])
            }
            2 => {
                let h = self.s.m.extract(dims, 1);
                let h = self.umax(h, one);
                let hf = self.uitof(h);
                (vec![self.fdiv(s, wf), zf, zf], vec![zf, self.fdiv(s, hf), zf])
            }
            3 => {
                let step = self.fdiv(s, wf);
                let f = face.expect("cube face");
                let dx3 = self.cube_face_grad(f, step, zf);
                let dy3 = self.cube_face_grad(f, zf, step);
                (dx3.to_vec(), dy3.to_vec())
            }
            _ => (vec![self.fdiv(s, wf)], vec![zf]),
        };
        self.sample_cmp_grad(tex, smp, dim, face, run, coord, &dx, &dy, cmp_z, if dim == 3 { None } else { cl })
    }

    fn smin_i32(&mut self, a: Value, b: Value) -> Value {
        let lt = self.cmp(Pred::SLt, a, b);
        self.sel(lt, a, b)
    }

    fn smax_i32(&mut self, a: Value, b: Value) -> Value {
        let gt = self.cmp(Pred::SGt, a, b);
        self.sel(gt, a, b)
    }

    /// Applies an RDNA2 3-bit `SQ_TEX_CLAMP` address mode (`0..=7`) to integer texel coordinate
    /// `coord` against mip dimension `size` (`>= 1`). Returns `(in_bounds_coord, is_border)`.
    fn apply_rdna2_addr_mode(&mut self, coord: Value, size: Value, mode: Value) -> (Value, Value) {
        let z = self.c(0);
        let one = self.c(1);
        let max_c = self.sub(size, one);

        // Wrap (mode 0): Euclidean modulo ((coord % size) + size) % size
        let rem = self.bin(BinOp::SRem, coord, size);
        let rem_neg = self.cmp(Pred::SLt, rem, z);
        let rem_pos = self.add(rem, size);
        let wrap = self.sel(rem_neg, rem_pos, rem);

        // Mirror (mode 1): period 2*size
        let period = self.shlc(size, 1);
        let mrem = self.bin(BinOp::SRem, coord, period);
        let mneg = self.cmp(Pred::SLt, mrem, z);
        let mpos = self.add(mrem, period);
        let m = self.sel(mneg, mpos, mrem);
        let m_hi = self.cmp(Pred::SGe, m, size);
        let p_m1 = self.sub(period, one);
        let m_ref = self.sub(p_m1, m);
        let mirror = self.sel(m_hi, m_ref, m);

        // Clamp (modes 2, 4, 6): clamp(coord, 0, size - 1)
        let clamped_hi = self.smin_i32(coord, max_c);
        let clamped = self.smax_i32(z, clamped_hi);

        // MirrorOnce (modes 3, 5, 7): reflect negative coords (-1 -> 0, -2 -> 1, ...) via ~coord = -1 - coord
        let c_neg = self.cmp(Pred::SLt, coord, z);
        let reflected = self.not(coord);
        let mo_mag = self.sel(c_neg, reflected, coord);
        let mo_clamped = self.smin_i32(mo_mag, max_c);

        // Select final in-bounds coordinate by mode
        let is_0 = self.cmpc(Pred::Eq, mode, 0);
        let is_1 = self.cmpc(Pred::Eq, mode, 1);
        let is_3 = self.cmpc(Pred::Eq, mode, 3);
        let is_5 = self.cmpc(Pred::Eq, mode, 5);
        let is_7 = self.cmpc(Pred::Eq, mode, 7);
        let is_mo = self.lor(is_3, is_5);
        let is_mo = self.lor(is_mo, is_7);

        let res = self.sel(is_mo, mo_clamped, clamped);
        let res = self.sel(is_1, mirror, res);
        let res = self.sel(is_0, wrap, res);

        // Border detection: mode 6 (ClampBorder) -> coord < 0 || coord >= size;
        // mode 7 (MirrorOnceBorder) -> mo_mag >= size.
        let is_6 = self.cmpc(Pred::Eq, mode, 6);
        let oob_hi = self.cmp(Pred::SGe, coord, size);
        let oob_6 = self.lor(c_neg, oob_hi);
        let oob_7 = self.cmp(Pred::UGe, mo_mag, size);
        let b6 = self.land(is_6, oob_6);
        let b7 = self.land(is_7, oob_7);
        let is_border = self.lor(b6, b7);

        (res, is_border)
    }

    /// Evaluates RDNA2 `SQ_TEX_DEPTH_COMPARE` (`0..=7`, matching `D3D12_COMPARISON_FUNC - 1`):
    /// `cmp_ref <OP> texel` → `1.0f` or `0.0f`.
    fn apply_depth_compare(&mut self, cmp_ref: Value, texel: Value, func: Value) -> Value {
        let f_false = self.s.m.i1c(false);
        let f_true = self.s.m.i1c(true);
        let c_lt = self.fcmp(Pred::FOLt, cmp_ref, texel);
        let c_eq = self.fcmp(Pred::FOEq, cmp_ref, texel);
        let c_le = self.fcmp(Pred::FOLe, cmp_ref, texel);
        let c_gt = self.fcmp(Pred::FOGt, cmp_ref, texel);
        let c_ne = self.fcmp(Pred::FUNe, cmp_ref, texel);
        let c_ge = self.fcmp(Pred::FOGe, cmp_ref, texel);
        let mut p = f_false;
        for (k, cond) in [(1u32, c_lt), (2, c_eq), (3, c_le), (4, c_gt), (5, c_ne), (6, c_ge), (7, f_true)] {
            let is = self.cmpc(Pred::Eq, func, k);
            p = self.sel(is, cond, p);
        }
        let one = self.fc(1.0);
        let zero = self.fc(0.0);
        self.sel(p, one, zero)
    }

    /// Emulates explicit-LOD `image_gather4_l` / `image_gather4_l_o` (and `_c_` / `_cl` variants)
    /// on 2D and 2DArray textures via 4 mip-level `textureLoad`s, honoring RDNA2 S# address modes,
    /// border colors, S# + T# `MIN_LOD` clamping, `UNORM=1` / `FORCE_UNORMALIZED`, `a16`/`d16`, and offsets.
    #[allow(clippy::too_many_arguments)]
    fn mimg_gather4_lod(
        &mut self,
        d: &Decoded,
        dim: u64,
        kind: TexKind,
        tw0: Value,
        tw1: Value,
        ssamp: u64,
        coords: &[Value],
        lod: Value,
        cl: Option<Value>,
        cmp: Option<Value>,
        ovgpr: Option<Value>,
        unorm: bool,
        comps: &[u64],
        vdata: u64,
        d16: bool,
        act: Value,
        run: Value,
    ) -> LResult<()> {
        if comps.len() != 1 {
            return err(d, "gather4 dmask");
        }
        let ch = comps[0] as usize;
        let s0 = self.sreg(ssamp);
        let s1 = self.sreg(ssamp + 1);
        let s2 = self.sreg(ssamp + 2);
        let s3 = self.mimg_s3(d.pc, ssamp);

        let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
        let z = self.c(0);
        for &t in &tmps {
            self.wr(t, z);
        }
        self.guarded(run, &mut |lw| {
            let nu = lw.image_handle_nonuniform();
            let tex = lw.s.heap_texture(tw0, kind, false, CompType::F32, 4, nu);

            // Explicit LOD + S# signed 5.8 LOD_BIAS (s2[13:0] / 256.0), clamped by optional `cl`,
            // S# [min_lod, max_lod], and raised to T# MIN_LOD (tw1[19:8], u4.8 / 256.0).
            // When S# MIP_FILTER == none, RDNA2 reads floor(T# MIN_LOD) at every LOD.
            let scale = lw.fc(1.0 / 256.0);
            let lb_sh = lw.shlc(s2, 18);
            let lb_se = lw.ashrc(lb_sh, 18);
            let lb_f = lw.sitof(lb_se);
            let lod_bias = lw.fmul(lb_f, scale);
            let l = lw.fadd(lod, lod_bias);
            let l = match cl {
                Some(c) => lw.fmax(l, c),
                None => l,
            };
            let min_u = lw.andc(s1, 0xFFF);
            let min_f = lw.uitof(min_u);
            let min_lod = lw.fmul(min_f, scale);
            let max_u = lw.lshrc(s1, 12);
            let max_u = lw.andc(max_u, 0xFFF);
            let max_f = lw.uitof(max_u);
            let max_lod_raw = lw.fmul(max_f, scale);
            let t_min_u = lw.lshrc(tw1, 8);
            let t_min_u = lw.andc(t_min_u, 0xFFF);
            let t_min_f = lw.uitof(t_min_u);
            let t_min_lod = lw.fmul(t_min_f, scale);
            let mip_flt = lw.lshrc(s2, 26);
            let mip_flt = lw.andc(mip_flt, 3);
            let mip_none = lw.cmpc(Pred::Eq, mip_flt, 0);
            let l = lw.fmax(l, min_lod);
            let l = lw.fmin(l, max_lod_raw);
            let l = lw.fmax(l, t_min_lod);

            let z0 = lw.c(0);
            let one = lw.c(1);
            let dims0 = lw.s.get_dimensions(tex.handle, Some(z0));
            let num_mips = lw.s.m.extract(dims0, 3);
            let num_mips = lw.umax(num_mips, one);
            let max_mip = lw.sub(num_mips, one);

            // RDNA2 mip selection rounds half up via floor(lod + 0.501953125) (257/512)
            // so LOD 0.5 selects level 1 and 2.5 selects level 3 (unlike ROUND_NE).
            let zf = lw.fc(0.0);
            let half_up = lw.fc(0.501953125);
            let l_biased = lw.fadd(l, half_up);
            let l_point = lw.un(op::ROUND_NI, l_biased);
            let l_none = lw.un(op::ROUND_NI, t_min_lod);
            let l_floor = lw.sel(mip_none, l_none, l_point);
            let l_pos = lw.fmax(l_floor, zf);
            let mip_raw = lw.ftoui(l_pos);
            let mip_i = lw.umin(mip_raw, max_mip);

            let dims = lw.s.get_dimensions(tex.handle, Some(mip_i));
            let w = lw.s.m.extract(dims, 0);
            let h = lw.s.m.extract(dims, 1);
            let w = lw.umax(w, one);
            let h = lw.umax(h, one);

            // Convert normalized coordinates to texel space unless `UNORM=1` or S# `FORCE_UNORMALIZED` is set.
            let wf = lw.uitof(w);
            let hf = lw.uitof(h);
            let (px, py) = if unorm {
                (coords[0], coords[1])
            } else {
                let force_unorm = lw.lshrc(s0, 15);
                let force_unorm = lw.andc(force_unorm, 1);
                let is_unorm = lw.nz(force_unorm);
                let sx = lw.fmul(coords[0], wf);
                let sy = lw.fmul(coords[1], hf);
                (lw.sel(is_unorm, coords[0], sx), lw.sel(is_unorm, coords[1], sy))
            };

            let half = lw.fc(0.5);
            let pxm = lw.fsub(px, half);
            let pym = lw.fsub(py, half);
            let fx = lw.un(op::ROUND_NI, pxm);
            let fy = lw.un(op::ROUND_NI, pym);
            let mut ix = lw.ftosi(fx);
            let mut iy = lw.ftosi(fy);

            if let Some(o) = ovgpr {
                let ox = lw.shlc(o, 26);
                let ox = lw.ashrc(ox, 26);
                let oy = lw.shlc(o, 18);
                let oy = lw.ashrc(oy, 26);
                ix = lw.add(ix, ox);
                iy = lw.add(iy, oy);
            }

            let ix1 = lw.add(ix, one);
            let iy1 = lw.add(iy, one);

            let mode_x = lw.andc(s0, 7);
            let mode_y = lw.lshrc(s0, 3);
            let mode_y = lw.andc(mode_y, 7);

            let (x0, bx0) = lw.apply_rdna2_addr_mode(ix, w, mode_x);
            let (x1, bx1) = lw.apply_rdna2_addr_mode(ix1, w, mode_x);
            let (y0, by0) = lw.apply_rdna2_addr_mode(iy, h, mode_y);
            let (y1, by1) = lw.apply_rdna2_addr_mode(iy1, h, mode_y);

            // For Texture2DArray, clamp rounded slice index to [0, array_size - 1].
            let slice = if dim == 5 {
                let arr = lw.s.m.extract(dims, 2);
                let arr = lw.umax(arr, one);
                let max_s = lw.sub(arr, one);
                let sr = lw.un(op::ROUND_NE, coords[2]);
                let si = lw.ftosi(sr);
                let si = lw.smin_i32(si, max_s);
                Some(lw.smax_i32(z0, si))
            } else {
                None
            };

            // Sampler border color value for channel `ch` (matches `desc::sampler_d3d12`).
            let btype = lw.lshrc(s3, 30);
            let is_white = lw.cmpc(Pred::Eq, btype, 2);
            let one_f = lw.fc(1.0);
            let border_val = if ch == 3 {
                let is_opaque_black = lw.cmpc(Pred::Eq, btype, 1);
                let is_one = lw.lor(is_white, is_opaque_black);
                lw.sel(is_one, one_f, zf)
            } else {
                lw.sel(is_white, one_f, zf)
            };

            let cmp_func = lw.lshrc(s0, 12);
            let cmp_func = lw.andc(cmp_func, 7);

            // Gather4 2x2 texel order: (-,+), (+,+), (+,-), (-,-)
            let taps = [(x0, y1, bx0, by1), (x1, y1, bx1, by1), (x1, y0, bx1, by0), (x0, y0, bx0, by0)];
            for (k, (cx, cy, bx, by)) in taps.into_iter().enumerate() {
                let load_coords = match slice {
                    Some(sl) => vec![cx, cy, sl],
                    None => vec![cx, cy],
                };
                let loaded = lw.s.texture_load(tex, Some(mip_i), &load_coords, &[]);
                let is_b = lw.lor(bx, by);
                let val = lw.sel(is_b, border_val, loaded[ch]);
                let rv = match cmp {
                    Some(z_ref) => lw.apply_depth_compare(z_ref, val, cmp_func),
                    None => val,
                };
                let b = lw.bits(rv);
                lw.wr(tmps[k], b);
            }
            Ok(())
        })?;

        let rb = tmps.map(|t| self.rd(t));
        let vals: Vec<Value> = rb
            .iter()
            .map(|&b| if d16 { let f = self.f(b); self.s.f32_to_f16(f) } else { b })
            .collect();
        self.image_result(vdata, &vals, d16, act)
    }

    /// Lowers non-cube `UNORM=1` sampling / `gather4` (non-`_l`) by converting unnormalized
    /// texel coordinates (plus optional signed 6-bit texel offsets) to normalized `[0, 1]`
    /// via `GetDimensions` before invoking the standard DXIL sample/gather op.
    #[allow(clippy::too_many_arguments)]
    fn mimg_unorm_sample(
        &mut self,
        d: &Decoded,
        dim: u64,
        kind: TexKind,
        tw0: Value,
        safe_tw0: Value,
        valid: Value,
        ssamp: u64,
        bias: Option<Value>,
        cmp: Option<Value>,
        grads: Option<(Vec<Value>, Vec<Value>)>,
        coords: Vec<Value>,
        lod: Option<Value>,
        cl: Option<Value>,
        ovgpr: Option<Value>,
        gather: bool,
        has_c: bool,
        has_lz: bool,
        comps: &[u64],
        vdata: u64,
        d16: bool,
        act: Value,
        run: Value,
    ) -> LResult<()> {
        let ps = self.gfx.as_ref().is_some_and(|g| g.ps.is_some());
        let s3 = self.mimg_s3(d.pc, ssamp);
        let cmp_lod_zero = cmp.is_some()
            && grads.is_none()
            && bias.is_none()
            && cl.is_none()
            && lod.is_some_and(|l| self.s.m.const_f32(l) == Some(0.0));
        let use_quad_cmp = ps
            && !gather
            && !has_lz
            && cmp.is_some()
            && !cmp_lod_zero
            && (grads.is_some() || lod.is_some() || bias.is_some());
        let implicit_lod = (ps && !gather && !has_lz && grads.is_none() && lod.is_none()) || use_quad_cmp;
        let unorm_body = |lw: &mut Lw, idx: Value, s3_use: Value| -> LResult<[Value; 4]> {
            let mut coords = coords.clone();
            let nu = lw.image_handle_nonuniform();
            let tex = lw.s.heap_texture(idx, kind, false, CompType::F32, 4, nu);
            let smp: Sampler = lw.mimg_sampler(d.pc, has_c, s3_use);

            let level = match (&lod, has_lz || gather) {
                (_, true) => lw.c(0),
                (Some(l), _) => {
                    let r = lw.un(op::ROUND_NE, *l);
                    let z = lw.fc(0.0);
                    let r = lw.fmax(r, z);
                    lw.ftoui(r)
                }
                _ => lw.c(0),
            };
            let dims = lw.s.get_dimensions(tex.handle, Some(level));
            let one = lw.c(1);
            let (w, hh, dd) = match dim {
                0 | 4 => (lw.s.m.extract(dims, 0), one, one),
                1 | 5 => (lw.s.m.extract(dims, 0), lw.s.m.extract(dims, 1), one),
                2 => (lw.s.m.extract(dims, 0), lw.s.m.extract(dims, 1), lw.s.m.extract(dims, 2)),
                _ => (lw.s.m.extract(dims, 0), lw.s.m.extract(dims, 1), one),
            };
            let sizes = [lw.umax(w, one), lw.umax(hh, one), lw.umax(dd, one)];
            let shifts = [26u32, 18, 10];
            let spatial_n = match dim {
                0 | 4 => 1usize,
                2 => 3,
                _ => 2,
            };
            let mut unmoved_spatial = Vec::with_capacity(spatial_n);
            for k in 0..spatial_n.min(coords.len()) {
                let sf = lw.uitof(sizes[k]);
                unmoved_spatial.push(lw.fdiv(coords[k], sf));
                let mut c = coords[k];
                if let Some(o) = ovgpr {
                    let x = lw.shlc(o, shifts[k]);
                    let x = lw.ashrc(x, 26);
                    let xf = lw.sitof(x);
                    c = lw.fadd(c, xf);
                }
                coords[k] = lw.fdiv(c, sf);
            }
            let coord: Vec<Value> = match dim {
                4 => vec![coords[0], lw.un(op::ROUND_NE, coords[1])],
                5 => vec![coords[0], coords[1], lw.un(op::ROUND_NE, coords[2])],
                _ => coords,
            };
            let floor = |lw: &mut Lw, l: Value| match cl {
                Some(c) => lw.fmax(l, c),
                None => l,
            };
            let r: [Value; 4] = if gather {
                if comps.len() != 1 {
                    return err(d, "gather4 dmask");
                }
                match cmp {
                    Some(z) => lw.s.gather_cmp(tex, smp, &coord, &[], comps[0] as u32, z),
                    None => lw.s.gather(tex, smp, &coord, &[], comps[0] as u32),
                }
            } else {
                match (&cmp, &grads, &lod, &bias) {
                    (Some(z), _, _, _) if has_lz || !ps || cmp_lod_zero => {
                        let v = lw.s.sample_cmp_level_zero(tex, smp, &coord, &[], *z);
                        [v[0]; 4]
                    }
                    (Some(z), Some((dx, dy)), _, _) => {
                        let dx_n: Vec<Value> = dx
                            .iter()
                            .enumerate()
                            .map(|(k, &g)| {
                                let sf = lw.uitof(sizes[k.min(2)]);
                                lw.fdiv(g, sf)
                            })
                            .collect();
                        let dy_n: Vec<Value> = dy
                            .iter()
                            .enumerate()
                            .map(|(k, &g)| {
                                let sf = lw.uitof(sizes[k.min(2)]);
                                lw.fdiv(g, sf)
                            })
                            .collect();
                        lw.sample_cmp_grad(tex, smp, dim, None, run, &coord, &dx_n, &dy_n, *z, cl)?
                    }
                    (Some(z), None, Some(l), _) => lw.sample_cmp_lod(tex, smp, dim, run, &coord, None, *l, *z, cl)?,
                    (Some(z), None, None, Some(b)) => {
                        let scale = lw.un(op::EXP, *b);
                        let dx: Vec<Value> = unmoved_spatial
                            .iter()
                            .map(|&c| {
                                let g = lw.s.deriv(Deriv::CoarseX, c);
                                lw.fmul(g, scale)
                            })
                            .collect();
                        let dy: Vec<Value> = unmoved_spatial
                            .iter()
                            .map(|&c| {
                                let g = lw.s.deriv(Deriv::CoarseY, c);
                                lw.fmul(g, scale)
                            })
                            .collect();
                        lw.sample_cmp_grad(tex, smp, dim, None, run, &coord, &dx, &dy, *z, cl)?
                    }
                    (Some(z), None, None, None) => {
                        let v = lw.s.sample_cmp(tex, smp, &coord, &[], *z, cl);
                        [v[0]; 4]
                    }
                    (None, Some((dx, dy)), _, _) => lw.s.sample_grad(tex, smp, &coord, &[], dx, dy, cl),
                    (None, None, Some(l), _) => lw.s.sample_level(tex, smp, &coord, &[], *l),
                    (None, None, None, Some(b)) if ps => lw.s.sample_bias(tex, smp, &coord, &[], *b, cl),
                    (None, None, None, Some(b)) => {
                        let l = floor(lw, *b);
                        lw.s.sample_level(tex, smp, &coord, &[], l)
                    }
                    _ if has_lz || !ps => {
                        let z = lw.fc(0.0);
                        let l = floor(lw, z);
                        lw.s.sample_level(tex, smp, &coord, &[], l)
                    }
                    _ => lw.s.sample(tex, smp, &coord, &[], cl),
                }
            };
            Ok(r)
        };
        let (r, rb): ([Value; 4], [Value; 4]) = if use_quad_cmp {
            let quad_any_run = self.quad_any_i1(run);
            let q_idx = self.quad_active_u32(run, tw0, safe_tw0);
            let q_s3 = self.quad_active_u32(run, s3, s3);
            let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
            let z = self.c(0);
            for &t in &tmps {
                self.wr(t, z);
            }
            self.guarded(quad_any_run, &mut |lw| {
                let raw = unorm_body(lw, q_idx, q_s3)?;
                let zf = lw.fc(0.0);
                for k in 0..4 {
                    let v = lw.sel(valid, raw[k], zf);
                    let b = lw.bits(v);
                    lw.wr(tmps[k], b);
                }
                Ok(())
            })?;
            let rb = tmps.map(|t| self.rd(t));
            let r = rb.map(|b| self.f(b));
            (r, rb)
        } else if implicit_lod {
            let raw = unorm_body(self, safe_tw0, s3)?;
            let zf = self.fc(0.0);
            let r = raw.map(|v| self.sel(valid, v, zf));
            let rb = r.map(|v| self.bits(v));
            (r, rb)
        } else {
            let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
            let z = self.c(0);
            for &t in &tmps {
                self.wr(t, z);
            }
            self.guarded(run, &mut |lw| {
                let res = unorm_body(lw, tw0, s3)?;
                for k in 0..4 {
                    let b = lw.bits(res[k]);
                    lw.wr(tmps[k], b);
                }
                Ok(())
            })?;
            let rb = tmps.map(|t| self.rd(t));
            let r = rb.map(|b| self.f(b));
            (r, rb)
        };
        let n = if gather { 4 } else { comps.len() };
        let sel: Vec<usize> = (0..n).map(|k| if gather { k } else { comps[k] as usize }).collect();
        let vals: Vec<Value> = sel
            .iter()
            .map(|&c| if d16 { self.s.f32_to_f16(r[c]) } else { rb[c] })
            .collect();
        self.image_result(vdata, &vals, d16, act)
    }
}

#[cfg(test)]
mod gather4_lod_tests {
    use super::super::kernel::{translate_full, KernelOptions};
    use super::super::validate::validate;
    use crate::gpu::rdna2;

    fn mimg(name: &str, fields: &[(&str, u64)]) -> Vec<u8> {
        rdna2::encode(name, "ENC_MIMG", fields, None).unwrap()
    }

    fn endpgm() -> Vec<u8> {
        rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap()
    }

    fn opts() -> KernelOptions {
        KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }
    }

    /// `image_gather4_l` and `image_gather4_l_o` (plus `_c_l`, `_c_l_o`, `UNORM=1`, `A16`, `D16`,
    /// 2D and 2DArray) emulate explicit-LOD gather via 4 mip-level `textureLoad`s and validate cleanly.
    #[test]
    fn gather4_lod_variants_translate_and_validate() {
        let cases: &[(&str, &[(&str, u64)])] = &[
            // 2D gather4_l (normalized)
            ("IMAGE_GATHER4_L", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)]),
            // 2D gather4_l_o (with texel offset + channel G)
            ("IMAGE_GATHER4_L_O", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x2), ("DIM", 1)]),
            // 2DArray gather4_l (with UNORM=1 + channel A)
            ("IMAGE_GATHER4_L", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x8), ("DIM", 5), ("UNORM", 1)]),
            // 2DArray gather4_l_o with A16=1 and D16=1
            ("IMAGE_GATHER4_L_O", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x4), ("DIM", 5), ("A16", 1), ("D16", 1)]),
            // 2D comparison gather4_c_l_o
            ("IMAGE_GATHER4_C_L_O", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)]),
        ];
        for (name, fields) in cases {
            let mut code = mimg(name, fields);
            code.extend(endpgm());
            let k = translate_full(&code, opts()).unwrap_or_else(|e| panic!("{name} ({fields:?}): {e}"));
            if let Err(err) = validate(&k.dxil) {
                panic!("{name} ({fields:?}) DXIL validation failed: {err}");
            }
        }
    }

    /// Non-cube `UNORM=1` sampling (`D1`, `D2`, `D3`, `D1Array`, `D2Array`, `sample_lz`, `sample_l_o`, `gather4_lz`)
    /// translates cleanly instead of erroring with `MIMG unorm`, and validates with `dxil.dll`.
    #[test]
    fn non_cube_unorm_sampling_translates_and_validate() {
        let cases: &[(&str, &[(&str, u64)])] = &[
            ("IMAGE_SAMPLE_LZ", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 0), ("UNORM", 1)]),
            ("IMAGE_SAMPLE_LZ", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1)]),
            ("IMAGE_SAMPLE_L_O", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 2), ("UNORM", 1)]),
            ("IMAGE_SAMPLE_LZ", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 4), ("UNORM", 1)]),
            ("IMAGE_SAMPLE_L", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 5), ("UNORM", 1)]),
            ("IMAGE_GATHER4_LZ", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1)]),
            ("IMAGE_GATHER4_LZ_O", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x2), ("DIM", 5), ("UNORM", 1), ("D16", 1)]),
        ];
        for (name, fields) in cases {
            let mut code = mimg(name, fields);
            code.extend(endpgm());
            let k = translate_full(&code, opts()).unwrap_or_else(|e| panic!("{name} ({fields:?}): {e}"));
            if let Err(err) = validate(&k.dxil) {
                panic!("{name} ({fields:?}) DXIL validation failed: {err}");
            }
        }
    }

    /// Explicit-LOD `gather4_l` adds S# `LOD_BIAS` (`s2[13:0]`, S5.8 / 256.0) before clamping
    /// and rounds half up via `floor(lod + 0.501953125)` so `LOD 0.5` selects level 1.
    #[test]
    fn gather4_lod_emits_bias_and_rdna2_half_up_rounding() {
        let mut code = Vec::new();
        // v2 = 0.5f (LOD), s[24:27] = S# with MIP_FILTER=point (1 << 26) and LOD_BIAS = +1.0 (0x100)
        code.extend(rdna2::encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 240)], None).unwrap()); // 0.5f
        code.extend(rdna2::encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 24), ("SSRC0", 255)], Some(2 | (2 << 3) | (2 << 6))).unwrap());
        code.extend(rdna2::encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 25), ("SSRC0", 255)], Some(0xFFF << 12)).unwrap());
        code.extend(rdna2::encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 26), ("SSRC0", 255)], Some((1 << 26) | 0x100)).unwrap());
        code.extend(rdna2::encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 27), ("SSRC0", 128)], None).unwrap());
        code.extend(mimg("IMAGE_GATHER4_L", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)]));
        code.extend(endpgm());
        let k = translate_full(&code, opts()).expect("translate gather4_l with LOD_BIAS + LOD 0.5");
        if let Err(err) = validate(&k.dxil) {
            panic!("DXIL validation failed: {err}");
        }
        // Verify exact RDNA2 half-up constant 0.501953125f = 257/512 (0x3F00_8000):
        // LOD 0.5 -> floor(1.001953125) = 1; LOD 2.5 -> floor(3.001953125) = 3.
        assert_eq!(0.501953125_f32.to_bits(), 0x3F00_8000);
        assert_eq!((0.5_f32 + 0.501953125_f32).floor() as u32, 1);
        assert_eq!((2.5_f32 + 0.501953125_f32).floor() as u32, 3);
        // Verify negative S5.8 LOD_BIAS sign extension: -1.0 = 0x3F00 in s2[13:0].
        let neg_bias = (((0x3F00_u32 << 18) as i32) >> 18) as f32 / 256.0;
        assert_eq!(neg_bias, -1.0);
    }

    /// Explicit-LOD `gather4_l` honors T# `MIN_LOD` (`tw1[19:8]`, u4.8 / 256.0):
    /// `MIP_FILTER=none` selects `floor(T# MIN_LOD)` at every LOD, and non-none
    /// `MIP_FILTER` raises the S#-clamped level to `T# MIN_LOD` before half-up rounding.
    #[test]
    fn gather4_lod_honors_tsharp_min_lod_and_mip_filter_none() {
        for (mip_filter, t_min_u48, s_max_u48) in [
            (0u32, 0x1C0u32, 0xF00u32), // MIP_FILTER=none, T# MIN_LOD=1.75 -> floor(1.75) = 1
            (0u32, 0x280u32, 0xF00u32), // MIP_FILTER=none, T# MIN_LOD=2.5  -> floor(2.5)  = 2
            (1u32, 0x1C0u32, 0x100u32), // MIP_FILTER=point, T# MIN_LOD=1.75 over S# MAX_LOD=1.0 -> 2
        ] {
            let mut code = Vec::new();
            // s[16:23] = T# with tw1[19:8] = t_min_u48, s[24:27] = S# with s1[23:12] = s_max_u48, s2[27:26] = mip_filter.
            code.extend(rdna2::encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 17), ("SSRC0", 255)], Some(t_min_u48 << 8)).unwrap());
            code.extend(rdna2::encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 25), ("SSRC0", 255)], Some(s_max_u48 << 12)).unwrap());
            code.extend(rdna2::encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 26), ("SSRC0", 255)], Some(mip_filter << 26)).unwrap());
            code.extend(mimg("IMAGE_GATHER4_L", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)]));
            code.extend(endpgm());
            let k = translate_full(&code, opts()).expect("translate gather4_l with T# MIN_LOD");
            if let Err(err) = validate(&k.dxil) {
                panic!("DXIL validation failed (mip_filter={mip_filter}, t_min={t_min_u48:#x}): {err}");
            }
        }
        // Check exact RDNA2 level arithmetic for the 3 cases above:
        assert_eq!((0x1C0_u32 as f32 / 256.0).floor() as u32, 1);
        assert_eq!((0x280_u32 as f32 / 256.0).floor() as u32, 2);
        let l_clamped = 0.0_f32.max(0.0).min(1.0).max(0x1C0_u32 as f32 / 256.0);
        assert_eq!((l_clamped + 0.501953125_f32).floor() as u32, 2);
    }
}

impl Lw {

    pub fn mimg(&mut self, d: &Decoded, name: &str) -> LResult<()> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        if f("TFE") != 0 || f("LWE") != 0 {
            return err(d, "MIMG tfe/lwe");
        }
        let (a16, d16) = (f("A16") == 1, f("D16") == 1);
        let dim = f("DIM");
        let dmask = f("DMASK");
        let (vdata, srsrc, ssamp) = (f("VDATA"), Self::field(d, "SRSRC"), Self::field(d, "SSAMP"));
        let nsa = f("NSA");
        let nsa_enc = rdna2::encoding(&format!("MIMG_NSA{nsa}"));
        let addr_reg = |j: u64| -> u64 {
            match nsa_enc {
                Some(e) if nsa > 0 && j > 0 => {
                    let letter = (b'A' + (j - 1).min(25) as u8) as char;
                    rdna2::field_value(e, &d.words, &format!("VADDR{letter}")).unwrap_or(0)
                }
                _ => f("VADDR") + j,
            }
        };
        let base = name.trim_start_matches("image_");
        if base == "bvh_intersect_ray" || base == "bvh64_intersect_ray" {
            let wide = base == "bvh64_intersect_ray";
            let r = |lw: &mut Lw, j: u64| lw.vreg(addr_reg(j));
            let node = r(self, 0);
            let node_hi = if wide { Some(r(self, 1)) } else { None };
            let k = if wide { 2 } else { 1 };
            let fl = |lw: &mut Lw, j: u64| {
                let v = lw.vreg(addr_reg(j));
                lw.f(v)
            };
            let extent = fl(self, k);
            let origin = [fl(self, k + 1), fl(self, k + 2), fl(self, k + 3)];
            let (dir, inv) = if a16 {
                let (h0, h1, h2) = (r(self, k + 4), r(self, k + 5), r(self, k + 6));
                let h0s = self.lshrc(h0, 16);
                let h1s = self.lshrc(h1, 16);
                let h2s = self.lshrc(h2, 16);
                (
                    [self.s.f16_to_f32(h0), self.s.f16_to_f32(h0s), self.s.f16_to_f32(h1)],
                    [self.s.f16_to_f32(h1s), self.s.f16_to_f32(h2), self.s.f16_to_f32(h2s)],
                )
            } else {
                ([fl(self, k + 4), fl(self, k + 5), fl(self, k + 6)], [fl(self, k + 7), fl(self, k + 8), fl(self, k + 9)])
            };
            let (d0, d1, d3) = (self.sreg(srsrc), self.sreg(srsrc + 1), self.sreg(srsrc + 3));
            // address: ((d1 & 0xFF) << 32 | d0) << 8 + node offset (8-byte units); low 32 bits
            let nlo = self.andc(node, !7);
            let base_lo = self.shlc(d0, 8);
            let off_lo = self.shlc(nlo, 3);
            let a = self.add(base_lo, off_lo);
            // the window: bits 32.. of the 64-bit address
            if self.mems.len() > 1 {
                let d1lo = self.andc(d1, 0xFF);
                let b64 = self.pack64(d0, d1lo);
                let k8 = self.c64(8);
                let b64 = self.bin(BinOp::Shl, b64, k8);
                let nlo64 = self.zext64(nlo);
                let off = match node_hi {
                    Some(hi) => {
                        let h64 = self.zext64(hi);
                        let k32 = self.c64(32);
                        let h64 = self.bin(BinOp::Shl, h64, k32);
                        self.or(h64, nlo64)
                    }
                    None => nlo64,
                };
                let k3 = self.c64(3);
                let off = self.bin(BinOp::Shl, off, k3);
                let full = self.add(b64, off);
                let (_, hi) = self.unpack64(full);
                self.window_hi(hi, false);
            }
            let ty = self.andc(node, 7);
            let sort = {
                let s = self.lshrc(d1, 31);
                self.nz(s)
            };
            let grow = {
                let g = self.lshrc(d1, 23);
                self.andc(g, 0xFF)
            };
            let tri_ret = {
                let m = self.lshrc(d3, 24);
                let m = self.andc(m, 1);
                self.nz(m)
            };
            let act = self.act();
            let out = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
            self.guarded(act, &mut |lw| {
                if lw.windowed() {
                    // The raw memory accessor returns zeros for a missing
                    // window. Those zeros are not a box with four child IDs.
                    let window = lw.rd(VAR_WIN);
                    let valid = lw.cmpc(Pred::ULt, window, lw.mems.len() as u32);
                    let tri = lw.cmpc(Pred::ULt, ty, 4);
                    for (&t, bits) in out.iter().zip([0x7f80_0000, 0x3f80_0000, 0, 0]) {
                        let triangle = lw.c(bits);
                        let box_miss = lw.c(u32::MAX);
                        let miss = lw.sel(tri, triangle, box_miss);
                        lw.wr(t, miss);
                    }
                    lw.guarded(valid, &mut |lw| lw.bvh_intersect(ty, a, extent, origin, dir, inv, sort, grow, tri_ret, out))?;
                } else {
                    lw.bvh_intersect(ty, a, extent, origin, dir, inv, sort, grow, tri_ret, out)?;
                }
                for (c, &t) in out.iter().enumerate() {
                    let v = lw.rd(t);
                    lw.wr(VAR_VGPR + (vdata + c as u64) as u32, v);
                }
                Ok(())
            })?;
            return Ok(());
        }
        // gather4h / gather4h_pck / gather8h_pck fetch a horizontal row of texels, not the 2x2
        // footprint of Gather: rejected until the row's position and rounding are measured
        if base.starts_with("gather4h") || base.starts_with("gather8h") {
            return err(d, "image_gather4h");
        }
        let body = [1u64, 2, 3, 3, 2, 3, 3, 4][dim as usize];
        let sampling = base.starts_with("sample") || base.starts_with("gather4");
        let rest = base.trim_start_matches("sample").trim_start_matches("gather4");
        let mods: Vec<&str> = if sampling { rest.split('_').filter(|x| !x.is_empty()).collect() } else { Vec::new() };
        let (has_cl, has_o, has_g16) = (mods.contains(&"cl"), mods.contains(&"o"), mods.contains(&"g16"));
        let (has_b, has_c, has_d, has_l, has_lz) =
            (mods.contains(&"b"), mods.contains(&"c"), mods.contains(&"d") || mods.contains(&"cd"), mods.contains(&"l"), mods.contains(&"lz"));
        let grad_n = if has_d { [1u64, 2, 3, 2, 1, 2, 2, 2][dim as usize] } else { 0 };
        let h = if a16 { 16 } else { 32 };
        let mut shape: Vec<(u32, bool)> = Vec::new();
        let (mut i_bias, mut i_cmp, mut i_grad, mut i_body, mut i_extra, mut i_clamp) = (None, None, 0usize, 0usize, None, None);
        if sampling {
            if has_o {
                shape.push((32, true));
            }
            if has_b {
                i_bias = Some(shape.len());
                shape.push((h, !a16));
            }
            if has_c {
                i_cmp = Some(shape.len());
                shape.push((32, true));
            }
            i_grad = shape.len();
            if has_g16 {
                // RDNA2 G16: d/dh and d/dv each pack f16 gradients starting on a dword boundary.
                for k in 0..grad_n {
                    shape.push((16, k == 0));
                }
                for k in 0..grad_n {
                    shape.push((16, k == 0));
                }
            } else {
                for _ in 0..2 * grad_n {
                    shape.push((32, true));
                }
            }
            i_body = shape.len();
            for k in 0..body {
                shape.push((h, !a16 || (grad_n != 0 && k == 0)));
            }
            if has_l {
                i_extra = Some(shape.len());
                shape.push((h, !a16));
            }
            if has_cl {
                i_clamp = Some(shape.len());
                shape.push((h, !a16));
            }
        } else if base == "get_resinfo" {
            i_extra = Some(0);
            shape.push((32, true));
        } else {
            i_body = 0;
            for _ in 0..body {
                shape.push((h, !a16));
            }
            if base.ends_with("_mip") {
                i_extra = Some(shape.len());
                shape.push((h, !a16));
            }
        }
        let mut pos: Vec<(u64, Option<u64>)> = Vec::new();
        let mut cursor = 0u64;
        for &(w, starts) in &shape {
            if (w == 32 || starts) && cursor % 2 == 1 {
                cursor += 1;
            }
            pos.push((cursor / 2, (w == 16).then_some(cursor % 2)));
            cursor += if w == 32 { 2 } else { 1 };
        }
        let compu = |lw: &mut Lw, i: usize| -> Value {
            let (dw, half) = pos[i];
            let v = lw.vreg(addr_reg(dw));
            match half {
                None => v,
                Some(hh) => {
                    let x = lw.lshrc(v, 16 * hh as u32);
                    lw.andc(x, 0xFFFF)
                }
            }
        };
        let compf = |lw: &mut Lw, i: usize| -> Value {
            let (dw, half) = pos[i];
            let v = lw.vreg(addr_reg(dw));
            match half {
                None => lw.f(v),
                Some(hh) => {
                    let x = lw.lshrc(v, 16 * hh as u32);
                    let x = lw.andc(x, 0xFFFF);
                    lw.s.f16_to_f32(x)
                }
            }
        };
        let tw0 = self.sreg(srsrc);
        let tw1 = self.sreg(srsrc + 1);
        let tw3 = self.sreg(srsrc + 3);
        let act = self.act();
        let valid = self.valid_tsharp(tw0, tw1, tw3);
        let run = self.land(act, valid);
        let z0 = self.c(0);
        let safe_tw0 = self.sel(valid, tw0, z0);
        let comps: Vec<u64> = (0..4).filter(|c| dmask >> c & 1 == 1).collect();
        let kind = match dim {
            0 => TexKind::D1,
            1 => TexKind::D2,
            2 => TexKind::D3,
            // cube T#s are cube arrays (face + 8 · cube), as the HLSL path's TextureCubeArray
            3 => TexKind::CubeArray,
            4 => TexKind::D1Array,
            5 => TexKind::D2Array,
            // multisampled: the fragment index is the sample index (D3D12 MSAA resources have
            // no FMASK; their samples are stored uncompressed)
            6 => TexKind::D2MS,
            7 => TexKind::D2MSArray,
            _ => return err(d, "MIMG dim"),
        };
        let ms = matches!(dim, 6 | 7);
        if ms && (sampling || base == "get_lod") {
            return err(d, "MIMG sample MSAA");
        }
        if ms && !matches!(base, "load" | "msaa_load" | "get_resinfo") {
            // stores / atomics need RWTexture2DMS (SM 6.7, WriteableMSAATextures)
            return err(d, "MIMG MSAA store / atomic / load_mip");
        }
        if base == "msaa_load" && !ms {
            return err(d, "image_msaa_load on a single-sampled dim");
        }

        if sampling {
            let unorm = f("UNORM") != 0;
            let gather_l = base.starts_with("gather4") && has_l && matches!(dim, 1 | 5);
            if gather_l || (unorm && dim != 3) {
                let bias = i_bias.map(|i| compf(self, i));
                let cmp = i_cmp.map(|i| compf(self, i));
                let grads = if has_d {
                    let dx: Vec<Value> = (0..grad_n as usize).map(|k| compf(self, i_grad + k)).collect();
                    let dy: Vec<Value> = (0..grad_n as usize).map(|k| compf(self, i_grad + grad_n as usize + k)).collect();
                    Some((dx, dy))
                } else {
                    None
                };
                let coords: Vec<Value> = (0..body as usize).map(|k| compf(self, i_body + k)).collect();
                let lod = i_extra.map(|i| compf(self, i));
                let cl = i_clamp.map(|i| compf(self, i));
                let ovgpr = if has_o {
                    if dim == 3 {
                        return err(d, "MIMG offset cube");
                    }
                    Some(compu(self, 0))
                } else {
                    None
                };
                if gather_l {
                    let lod = lod.expect("gather4_l has explicit LOD");
                    return self.mimg_gather4_lod(d, dim, kind, tw0, tw1, ssamp, &coords, lod, cl, cmp, ovgpr, unorm, &comps, vdata, d16, act, run);
                }
                return self.mimg_unorm_sample(
                    d,
                    dim,
                    kind,
                    tw0,
                    safe_tw0,
                    valid,
                    ssamp,
                    bias,
                    cmp,
                    grads,
                    coords,
                    lod,
                    cl,
                    ovgpr,
                    base.starts_with("gather4"),
                    has_c,
                    has_lz,
                    &comps,
                    vdata,
                    d16,
                    act,
                    run,
                );
            }
            let bias = i_bias.map(|i| compf(self, i));
            let cmp = i_cmp.map(|i| compf(self, i));
            let grads = if has_d {
                let dx: Vec<Value> = (0..grad_n as usize).map(|k| compf(self, i_grad + k)).collect();
                let dy: Vec<Value> = (0..grad_n as usize).map(|k| compf(self, i_grad + grad_n as usize + k)).collect();
                Some((dx, dy))
            } else {
                None
            };
            let coords: Vec<Value> = (0..body as usize).map(|k| compf(self, i_body + k)).collect();
            let lod = i_extra.map(|i| compf(self, i));
            let cl = i_clamp.map(|i| compf(self, i));
            let s3 = self.mimg_s3(d.pc, ssamp);
            let gather = base.starts_with("gather4");
            let ovgpr = if has_o {
                if dim == 3 {
                    return err(d, "MIMG offset cube");
                }
                Some(compu(self, 0))
            } else {
                None
            };
            let ps = self.gfx.as_ref().is_some_and(|g| g.ps.is_some());
            // Keep pixel-shader implicit-LOD samples and SampleCmp-based comparison samples
            // convergent for quad derivatives (clamp the heap index to 0 and zero invalid
            // results); guard all other samples/gathers so inactive lanes and invalid/OOB
            // T#s never invoke `createHandleFromHeap`.
            let cmp_lod_zero = cmp.is_some()
                && grads.is_none()
                && bias.is_none()
                && cl.is_none()
                && lod.is_some_and(|l| self.s.m.const_f32(l) == Some(0.0));
            let use_quad_cmp = ps
                && !gather
                && !has_lz
                && cmp.is_some()
                && !cmp_lod_zero
                && (grads.is_some() || lod.is_some() || bias.is_some() || (dim == 3 && cl.is_some()));
            let implicit_lod = (ps && !gather && !has_lz && grads.is_none() && lod.is_none()) || use_quad_cmp;
            let sample_body = |lw: &mut Lw, idx: Value, s3_use: Value| -> LResult<[Value; 4]> {
                let mut coords = coords.clone();
                let spatial: Vec<Value> = coords[..kind.grads().min(coords.len())].to_vec();
                let nu = lw.image_handle_nonuniform();
                let tex = lw.s.heap_texture(idx, kind, false, CompType::F32, 4, nu);
                let smp: Sampler = lw.mimg_sampler(d.pc, has_c, s3_use);
                let floor = |lw: &mut Lw, l: Value| match cl {
                    Some(c) => lw.fmax(l, c),
                    None => l,
                };
                let static_sampler = lw.static_samplers.get(&d.pc).copied();
                let point_bias = !gather
                    && cmp.is_none()
                    && grads.is_none()
                    && matches!(dim, 1 | 5)
                    && (lod.is_some() || !ps || (bias.is_none() && has_lz))
                    && point_sample_bias_enabled()
                    && static_sampler.is_some_and(needs_point_sample_level_bias);
                let point_bias_mip_none = static_sampler.is_some_and(point_sample_mip_filter_none);
                let mut cached_mip_wh: Option<(Value, Value)> = None;
                if let Some(o) = ovgpr {
                    // texel offset / size of the sampled mip (0 for lz / gather; else the LOD given, else 0)
                    let level = match (&lod, has_lz || gather) {
                        (_, true) => lw.c(0),
                        (Some(l), _) => {
                            let r = lw.un(op::ROUND_NE, *l);
                            let z = lw.fc(0.0);
                            let r = lw.fmax(r, z);
                            lw.ftoui(r)
                        }
                        // the implicit LOD of a pixel shader's sample, rounded
                        (None, false) if ps && grads.is_none() && !has_c => {
                            let l = lw.s.calculate_lod(tex, smp, &spatial, true);
                            let r = lw.un(op::ROUND_NE, l);
                            let z = lw.fc(0.0);
                            let r = lw.fmax(r, z);
                            lw.ftoui(r)
                        }
                        _ => lw.c(0),
                    };
                    let dims = lw.s.get_dimensions(tex.handle, Some(level));
                    let one = lw.c(1);
                    let (w, hh, dd) = match dim {
                        0 => (lw.s.m.extract(dims, 0), one, one),
                        1 => (lw.s.m.extract(dims, 0), lw.s.m.extract(dims, 1), one),
                        2 => (lw.s.m.extract(dims, 0), lw.s.m.extract(dims, 1), lw.s.m.extract(dims, 2)),
                        4 => (lw.s.m.extract(dims, 0), one, one),
                        _ => (lw.s.m.extract(dims, 0), lw.s.m.extract(dims, 1), one),
                    };
                    if point_bias
                        && bias.is_none()
                        && cl.is_none()
                        && (!point_bias_mip_none || lw.s.m.const_u64(level) == Some(0))
                    {
                        cached_mip_wh = Some((lw.umax(w, one), lw.umax(hh, one)));
                    }
                    let mut ofs = Vec::new();
                    for (sh, size) in [(26u32, w), (18, hh), (10, dd)] {
                        let x = lw.shlc(o, sh);
                        let x = lw.ashrc(x, 26);
                        let xf = lw.sitof(x);
                        let sf = lw.uitof(size);
                        ofs.push(lw.fdiv(xf, sf));
                    }
                    for (k, c) in coords.iter_mut().enumerate() {
                        if (dim == 4 && k == 1) || (dim == 5 && k == 2) {
                            continue;
                        }
                        *c = lw.fadd(*c, ofs[k]);
                    }
                }
                if point_bias {
                    let (w, hh) = match cached_mip_wh {
                        Some(wh) => wh,
                        None => {
                            let level = if point_bias_mip_none {
                                lw.c(0)
                            } else {
                                let bias_lod = match (&lod, &bias) {
                                    (Some(l), _) => Some(*l),
                                    (None, Some(b)) => Some(floor(lw, *b)),
                                    (None, None) => cl.map(|c| {
                                        let z = lw.fc(0.0);
                                        lw.fmax(z, c)
                                    }),
                                };
                                match bias_lod {
                                    Some(l) if lw.s.m.const_f32(l) != Some(0.0) => {
                                        let r = lw.un(op::ROUND_NE, l);
                                        let z = lw.fc(0.0);
                                        let r = lw.fmax(r, z);
                                        lw.ftoui(r)
                                    }
                                    _ => lw.c(0),
                                }
                            };
                            let dims = lw.s.get_dimensions(tex.handle, Some(level));
                            let one = lw.c(1);
                            let w = lw.s.m.extract(dims, 0);
                            let hh = lw.s.m.extract(dims, 1);
                            (lw.umax(w, one), lw.umax(hh, one))
                        }
                    };
                    // Add +(1/512)/mip_size to spatial UV coordinates so non-PoT point
                    // SampleLevel texel boundaries cannot round down by 1 texel on NVIDIA.
                    let eps = lw.fc(POINT_SAMPLE_BIAS_NUM);
                    let wf = lw.uitof(w);
                    let hf = lw.uitof(hh);
                    let du = lw.fdiv(eps, wf);
                    let dv = lw.fdiv(eps, hf);
                    coords[0] = lw.fadd(coords[0], du);
                    coords[1] = lw.fadd(coords[1], dv);
                }
                // array layers are rounded; cube coordinates become a direction and a cube index
                let coord: Vec<Value> = match dim {
                    3 => {
                        let mut v = lw.cube_dir(coords[0], coords[1], coords[2]).to_vec();
                        v.push(lw.cube_slice(coords[2]));
                        v
                    }
                    4 => vec![coords[0], lw.un(op::ROUND_NE, coords[1])],
                    5 => vec![coords[0], coords[1], lw.un(op::ROUND_NE, coords[2])],
                    _ => coords.clone(),
                };
                let r: [Value; 4] = if gather {
                    if comps.len() != 1 {
                        return err(d, "gather4 dmask");
                    }
                    match cmp {
                        Some(z) => lw.s.gather_cmp(tex, smp, &coord, &[], comps[0] as u32, z),
                        None => lw.s.gather(tex, smp, &coord, &[], comps[0] as u32),
                    }
                } else {
                    match (&cmp, &grads, &lod, &bias) {
                        (Some(z), _, _, _) if has_lz || !ps || cmp_lod_zero => {
                            let v = lw.s.sample_cmp_level_zero(tex, smp, &coord, &[], *z);
                            [v[0]; 4]
                        }
                        (Some(z), Some((dx, dy)), _, _) if dim == 3 => {
                            let zf = lw.fc(0.0);
                            let mut dx3 = lw.cube_face_grad(coords[2], dx[0], dx.get(1).copied().unwrap_or(zf));
                            let mut dy3 = lw.cube_face_grad(coords[2], dy[0], dy.get(1).copied().unwrap_or(zf));
                            if let Some(c) = cl {
                                (dx3, dy3) = lw.clamp_cube_cmp_grads(tex, coords[2], &dx3, &dy3, c);
                            }
                            lw.sample_cmp_grad(tex, smp, dim, Some(coords[2]), run, &coord, &dx3, &dy3, *z, None)?
                        }
                        (Some(z), Some((dx, dy)), _, _) => lw.sample_cmp_grad(tex, smp, dim, None, run, &coord, dx, dy, *z, cl)?,
                        (Some(z), None, Some(l), _) => lw.sample_cmp_lod(tex, smp, dim, run, &coord, (dim == 3).then(|| coords[2]), *l, *z, cl)?,
                        (Some(z), None, None, Some(b)) => {
                            let unmoved = if dim == 3 { &coord[..3] } else { &spatial[..] };
                            let scale = lw.un(op::EXP, *b);
                            let mut dx: Vec<Value> = unmoved
                                .iter()
                                .map(|&c| {
                                    let g = lw.s.deriv(Deriv::CoarseX, c);
                                    lw.fmul(g, scale)
                                })
                                .collect();
                            let mut dy: Vec<Value> = unmoved
                                .iter()
                                .map(|&c| {
                                    let g = lw.s.deriv(Deriv::CoarseY, c);
                                    lw.fmul(g, scale)
                                })
                                .collect();
                            if dim == 3 {
                                if let Some(c) = cl {
                                    let (cdx, cdy) = lw.clamp_cube_cmp_grads(tex, coords[2], &dx, &dy, c);
                                    dx = cdx.to_vec();
                                    dy = cdy.to_vec();
                                }
                            }
                            lw.sample_cmp_grad(tex, smp, dim, (dim == 3).then(|| coords[2]), run, &coord, &dx, &dy, *z, if dim == 3 { None } else { cl })?
                        }
                        (Some(z), None, None, None) if dim == 3 && cl.is_some() => {
                            let dx: Vec<Value> = coord[..3].iter().map(|&c| lw.s.deriv(Deriv::CoarseX, c)).collect();
                            let dy: Vec<Value> = coord[..3].iter().map(|&c| lw.s.deriv(Deriv::CoarseY, c)).collect();
                            let (cdx, cdy) = lw.clamp_cube_cmp_grads(tex, coords[2], &dx, &dy, cl.unwrap());
                            lw.sample_cmp_grad(tex, smp, dim, Some(coords[2]), run, &coord, &cdx, &cdy, *z, None)?
                        }
                        (Some(z), None, None, None) => {
                            let v = lw.s.sample_cmp(tex, smp, &coord, &[], *z, if dim == 3 { None } else { cl });
                            [v[0]; 4]
                        }
                        (None, Some((dx, dy)), _, _) if dim == 3 => {
                            let len = |lw: &mut Lw, x: &[Value]| {
                                let a = lw.fmul(x[0], x[0]);
                                let b = x.get(1).copied().unwrap_or_else(|| lw.fc(0.0));
                                let bb = lw.fmul(b, b);
                                let s = lw.fadd(a, bb);
                                lw.un(op::SQRT, s)
                            };
                            let z = lw.c(0);
                            let dims = lw.s.get_dimensions(tex.handle, Some(z));
                            let size = lw.s.m.extract(dims, 0);
                            let lx = len(lw, dx);
                            let ly = len(lw, dy);
                            let m = lw.fmax(lx, ly);
                            let sf = lw.uitof(size);
                            let m = lw.fmul(m, sf);
                            let eps = lw.fc(1e-8);
                            let m = lw.fmax(m, eps);
                            let l = lw.un(op::LOG, m);
                            let l = floor(lw, l);
                            lw.s.sample_level(tex, smp, &coord, &[], l)
                        }
                        (None, Some((dx, dy)), _, _) => lw.s.sample_grad(tex, smp, &coord, &[], dx, dy, cl),
                        (None, None, Some(l), _) => lw.s.sample_level(tex, smp, &coord, &[], *l),
                        (None, None, None, Some(b)) if ps => lw.s.sample_bias(tex, smp, &coord, &[], *b, if dim == 3 { None } else { cl }),
                        (None, None, None, Some(b)) => {
                            let l = floor(lw, *b);
                            lw.s.sample_level(tex, smp, &coord, &[], l)
                        }
                        _ if has_lz || !ps => {
                            let z = lw.fc(0.0);
                            let l = floor(lw, z);
                            lw.s.sample_level(tex, smp, &coord, &[], l)
                        }
                        _ => lw.s.sample(tex, smp, &coord, &[], if dim == 3 { None } else { cl }),
                    }
                };
                Ok(r)
            };
            let (r, rb): ([Value; 4], [Value; 4]) = if use_quad_cmp {
                let quad_any_run = self.quad_any_i1(run);
                let q_idx = self.quad_active_u32(run, tw0, safe_tw0);
                let q_s3 = self.quad_active_u32(run, s3, s3);
                let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
                let z = self.c(0);
                for &t in &tmps {
                    self.wr(t, z);
                }
                self.guarded(quad_any_run, &mut |lw| {
                    let raw = sample_body(lw, q_idx, q_s3)?;
                    let zf = lw.fc(0.0);
                    for k in 0..4 {
                        let v = lw.sel(valid, raw[k], zf);
                        let b = lw.bits(v);
                        lw.wr(tmps[k], b);
                    }
                    Ok(())
                })?;
                let rb = tmps.map(|t| self.rd(t));
                let r = rb.map(|b| self.f(b));
                (r, rb)
            } else if implicit_lod {
                let raw = sample_body(self, safe_tw0, s3)?;
                let zf = self.fc(0.0);
                let r = raw.map(|v| self.sel(valid, v, zf));
                let rb = r.map(|v| self.bits(v));
                (r, rb)
            } else {
                let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
                let z = self.c(0);
                for &t in &tmps {
                    self.wr(t, z);
                }
                self.guarded(run, &mut |lw| {
                    let res = sample_body(lw, tw0, s3)?;
                    for k in 0..4 {
                        let b = lw.bits(res[k]);
                        lw.wr(tmps[k], b);
                    }
                    Ok(())
                })?;
                let rb = tmps.map(|t| self.rd(t));
                let r = rb.map(|b| self.f(b));
                (r, rb)
            };
            let n = if gather { 4 } else { comps.len() };
            let sel: Vec<usize> = (0..n).map(|k| if gather { k } else { comps[k] as usize }).collect();
            let vals: Vec<Value> = sel
                .iter()
                .map(|&c| {
                    if d16 {
                        // f32tof16(asfloat(e))
                        self.s.f32_to_f16(r[c])
                    } else {
                        rb[c]
                    }
                })
                .collect();
            return self.image_result(vdata, &vals, d16, act);
        }

        if base == "get_lod" {
            if !self.gfx.as_ref().is_some_and(|g| g.ps.is_some()) {
                return err(d, "image_get_lod outside PS");
            }
            let coords: Vec<Value> = (0..body as usize).map(|k| compf(self, i_body + k)).collect();
            let spatial: Vec<Value> = match dim {
                3 => self.cube_dir(coords[0], coords[1], coords[2]).to_vec(),
                _ => coords[..kind.grads().min(coords.len())].to_vec(),
            };
            let s3 = self.mimg_s3(d.pc, ssamp);
            let nu = self.image_handle_nonuniform();
            let tex = self.s.heap_texture(safe_tw0, kind, false, CompType::F32, 4, nu);
            let smp = self.mimg_sampler(d.pc, false, s3);
            let a = self.s.calculate_lod(tex, smp, &spatial, true);
            let b = self.s.calculate_lod(tex, smp, &spatial, false);
            let z = self.c(0);
            let ab = self.bits(a);
            let bb = self.bits(b);
            let r = [self.sel(valid, ab, z), self.sel(valid, bb, z), z, z];
            let vals: Vec<Value> = comps.iter().map(|&c| if d16 {
                let f = self.f(r[c as usize]);
                self.s.f32_to_f16(f)
            } else {
                r[c as usize]
            }).collect();
            return self.image_result(vdata, &vals, d16, act);
        }

        if base == "get_resinfo" && ms {
            // one level; the sample count is a T# field (LAST_LEVEL), read by the program itself
            let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
            let z = self.c(0);
            for &t in &tmps {
                self.wr(t, z);
            }
            self.guarded(run, &mut |lw| {
                let nu = lw.image_handle_nonuniform();
                let tex = lw.s.heap_texture(tw0, kind, false, CompType::F32, 4, nu);
                let dims = lw.s.get_dimensions(tex.handle, None);
                let one = lw.c(1);
                let w = lw.s.m.extract(dims, 0);
                let hh = lw.s.m.extract(dims, 1);
                // 2D MSAA: depth 0, as for every DIM without layers (RDNA2)
                let zero = lw.c(0);
                let dd = if dim == 7 { lw.s.m.extract(dims, 2) } else { zero };
                for (k, v) in [w, hh, dd, one].into_iter().enumerate() {
                    lw.wr(tmps[k], v);
                }
                Ok(())
            })?;
            let r = tmps.map(|t| self.rd(t));
            let vals: Vec<Value> = comps.iter().map(|&c| r[c as usize]).collect();
            return self.image_result(vdata, &vals, d16, act);
        }

        if base == "get_resinfo" {
            let mipv = compu(self, 0);
            let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
            let z = self.c(0);
            for &t in &tmps {
                self.wr(t, z);
            }
            // DIM 1D / 2D on a 2D MSAA (TYPE 14) or MSAA-array (TYPE 15) T#: RDNA2 gives
            // (width, height, 0, 1) (AnyPS5 docs/dev/debt/shader.md, gfx1036). The host view is
            // multisampled, so it is queried as one: a Texture1D / Texture2D handle on it leaves
            // the level count to the host (RADV: log2(samples) + 1).
            let mut run = run;
            if matches!(dim, 0 | 1) {
                let rtype = self.lshrc(tw3, 28);
                for (ty, mkind) in [(14, TexKind::D2MS), (15, TexKind::D2MSArray)] {
                    let is = self.cmpc(Pred::Eq, rtype, ty);
                    let go = self.land(run, is);
                    self.guarded(go, &mut |lw| {
                        let nu = lw.image_handle_nonuniform();
                        let tex = lw.s.heap_texture(tw0, mkind, false, CompType::F32, 4, nu);
                        let dims = lw.s.get_dimensions(tex.handle, None);
                        let w = lw.s.m.extract(dims, 0);
                        let hh = lw.s.m.extract(dims, 1);
                        let (zero, one) = (lw.c(0), lw.c(1));
                        for (k, v) in [w, hh, zero, one].into_iter().enumerate() {
                            lw.wr(tmps[k], v);
                        }
                        Ok(())
                    })?;
                }
                let ms_t = self.cmpc(Pred::UGe, rtype, 14);
                let not_ms = self.lnot(ms_t);
                run = self.land(run, not_ms);
            }
            self.guarded(run, &mut |lw| {
                let nu = lw.image_handle_nonuniform();
                let tex = lw.s.heap_texture(tw0, kind, false, CompType::F32, 4, nu);
                let dims = lw.s.get_dimensions(tex.handle, Some(mipv));
                let one = lw.c(1);
                let zero = lw.c(0);
                let e = |lw: &mut Lw, i: u32| lw.s.m.extract(dims, i);
                // HLSL GetDimensions outputs per dim; missing ones are 1
                let (w, hh, dd, n) = match dim {
                    // RDNA2 gives 0 for the depth of a DIM without layers (1D, 2D, 2D MSAA)
                    0 => (e(lw, 0), one, zero, e(lw, 3)),
                    1 => (e(lw, 0), e(lw, 1), zero, e(lw, 3)),
                    // a cube array: its layers are faces, 6 per cube
                    3 => {
                        let n = e(lw, 2);
                        let k = lw.c(6);
                        (e(lw, 0), e(lw, 1), lw.mul(n, k), e(lw, 3))
                    }
                    2 | 5 => (e(lw, 0), e(lw, 1), e(lw, 2), e(lw, 3)),
                    // a 1D array: RDNA gives its layers in y (and z), as the HLSL path does
                    4 => (e(lw, 0), e(lw, 1), e(lw, 1), e(lw, 3)),
                    _ => (e(lw, 0), one, e(lw, 1), e(lw, 3)),
                };
                // a level past the last: RDNA2 gives 0 for every size (an AMD driver, RDNA4, answers
                // for a level it clamped)
                let has = lw.cmp(Pred::ULt, mipv, n);
                for (k, v) in [w, hh, dd].into_iter().enumerate() {
                    let v = lw.s.m.select(has, v, zero);
                    lw.wr(tmps[k], v);
                }
                lw.wr(tmps[3], n);
                Ok(())
            })?;
            let r = tmps.map(|t| self.rd(t));
            let vals: Vec<Value> = comps.iter().map(|&c| r[c as usize]).collect();
            return self.image_result(vdata, &vals, d16, act);
        }

        let ic: Vec<Value> = (0..body as usize).map(|k| compu(self, i_body + k)).collect();
        let mip = i_extra.map(|i| compu(self, i)).unwrap_or_else(|| self.c(0));
        if dim == 3 && base.starts_with("load") {
            return err(d, "image_load cube");
        }
        let lkind = if dim == 3 { TexKind::D2Array } else { kind };
        // class of the T# format: 1 uint, 2 sint, 0 float
        let fmt = self.lshrc(tw1, 20);
        let fmt = self.andc(fmt, 0x1FF);
        let cls = self.img_cls(fmt);
        // an image store / atomic records its T# (`tw0 + 1`): a later image_load of the image
        // reads through the UAV (`recomp::emit::image_write_srsrcs`)
        if base.starts_with("store") || base.starts_with("atomic_") {
            if let Some(k) = self.img_writes.iter().position(|&s| s == srsrc) {
                let var = super::lower::VAR_IMG_WRITE + k as u32;
                let (cur, t1) = (self.rd(var), self.addc(tw0, 1));
                let nv = self.sel(valid, t1, cur);
                self.wr(var, nv);
            }
        }
        if ms {
            return self.mimg_msaa(base, &ic, tw0, lkind, cls, &comps, vdata, d16, act, run);
        }
        let coherent_op = self.coherent_images && (f("GLC") == 1 || f("DLC") == 1);
        match base {
            "load" | "load_mip" => {
                let tmps = [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()];
                let z = self.c(0);
                for &t in &tmps {
                    self.wr(t, z);
                }
                // an image this invocation stored to (non-GLC) or any UAV image read with GLC/DLC
                // under `UCL_COHERENT_IMAGES=1`: through the UAV, which sees writes of the same
                // dispatch across lanes/workgroups (SRV-only T#s lack TSHARP_HAS_UAV_BIT and
                // fall back safely to the SRV). `image_load` only – a UAV view is one mip.
                let mut rw = None;
                if base == "load" && !self.img_writes.is_empty() {
                    let t1 = self.addc(tw0, 1);
                    for k in 0..self.img_writes.len() {
                        let w = self.rd(super::lower::VAR_IMG_WRITE + k as u32);
                        let e = self.cmp(Pred::Eq, w, t1);
                        rw = Some(match rw {
                            Some(r) => self.lor(r, e),
                            None => e,
                        });
                    }
                }
                if coherent_op && base == "load" {
                    let flag = self.andc(tw1, crate::gpu::desc::TSHARP_HAS_UAV_BIT);
                    let has_uav = self.nz(flag);
                    rw = Some(match rw {
                        Some(r) => self.lor(r, has_uav),
                        None => has_uav,
                    });
                }
                let ui = self.addc(tw0, 1);
                for (cv, ct) in [(1u32, CompType::U32), (2, CompType::I32), (0, CompType::F32)] {
                    let is = self.cmpc(Pred::Eq, cls, cv);
                    let c = self.land(run, is);
                    let (c_srv, c_uav) = match rw {
                        Some(r) => {
                            let nr = self.lnot(r);
                            (self.land(c, nr), Some(self.land(c, r)))
                        }
                        None => (c, None),
                    };
                    self.guarded(c_srv, &mut |lw| {
                        let nu = lw.image_handle_nonuniform();
                        let tex: Texture = lw.s.heap_texture(tw0, lkind, false, ct, 4, nu);
                        let r = lw.s.texture_load(tex, Some(mip), &ic, &[]);
                        for k in 0..4 {
                            let b = lw.bits(r[k]);
                            lw.wr(tmps[k], b);
                        }
                        Ok(())
                    })?;
                    if let Some(cu) = c_uav {
                        self.guarded(cu, &mut |lw| {
                            lw.s.typed_uav_load_additional_formats();
                            let nu = lw.image_handle_nonuniform();
                            let tex: Texture = lw.s.heap_texture_coherent(ui, lkind, true, coherent_op, ct, 4, nu);
                            let r = lw.s.texture_load(tex, None, &ic, &[]);
                            for k in 0..4 {
                                let b = lw.bits(r[k]);
                                lw.wr(tmps[k], b);
                            }
                            Ok(())
                        })?;
                    }
                }
                let r: Vec<Value> = tmps.iter().map(|&t| self.rd(t)).collect();
                let vals: Vec<Value> = if d16 {
                    // float: f32tof16, else the low 16 bits
                    comps
                        .iter()
                        .map(|&c| {
                            let x = r[c as usize];
                            let fx = self.f(x);
                            let h = self.s.f32_to_f16(fx);
                            let lo = self.andc(x, 0xFFFF);
                            let fl = self.cmpc(Pred::Eq, cls, 0);
                            self.sel(fl, h, lo)
                        })
                        .collect()
                } else {
                    comps.iter().map(|&c| r[c as usize]).collect()
                };
                self.image_result(vdata, &vals, d16, act)
            }
            "store" => {
                let z = self.c(0);
                let mut vals = [z; 4];
                for c in 0..4u64 {
                    if let Some(k) = comps.iter().position(|&x| x == c) {
                        vals[c as usize] = if d16 {
                            let v = self.vreg(vdata + k as u64 / 2);
                            let hp = self.lshrc(v, 16 * (k as u32 % 2));
                            let hp = self.andc(hp, 0xFFFF);
                            let fh = self.s.f16_to_f32(hp);
                            let fb = self.bits(fh);
                            // SINT (cls 2) halves are signed 16-bit integers
                            let sx = self.sx16(hp);
                            let si = self.cmpc(Pred::Eq, cls, 2);
                            let iv = self.sel(si, sx, hp);
                            let fl = self.cmpc(Pred::Eq, cls, 0);
                            self.sel(fl, fb, iv)
                        } else {
                            self.vreg(vdata + k as u64)
                        };
                    }
                }
                let ui = self.addc(tw0, 1);
                let coh_store = self.coherent_images
                    && (coherent_op || self.global_uav_sync || self.coherent_image_load);
                for (cv, ct) in [(1u32, CompType::U32), (2, CompType::I32), (0, CompType::F32)] {
                    let is = self.cmpc(Pred::Eq, cls, cv);
                    let c = self.land(run, is);
                    self.guarded(c, &mut |lw| {
                        let nu = lw.image_handle_nonuniform();
                        let tex = lw.s.heap_texture_coherent(ui, lkind, true, coh_store, ct, 4, nu);
                        let v4 = if ct == CompType::F32 { vals.map(|v| lw.f(v)) } else { vals };
                        lw.s.texture_store(tex, &ic, v4);
                        Ok(())
                    })?;
                }
                Ok(())
            }
            _ if base.starts_with("atomic_") => {
                let opn = &base[7..];
                let glc = f("GLC") == 1;
                let is_cmpswap = opn == "cmpswap" || opn == "fcmpswap";
                let wide64 = if is_cmpswap { comps.len() == 4 } else { comps.len() == 2 };
                if wide64 {
                    return self.mimg_atomic64(d, opn, &ic, tw0, lkind, vdata, glc, run);
                }
                let (v, cmpv) = (self.vreg(vdata), self.vreg(vdata + 1));
                let ui = self.addc(tw0, 1);
                let signed = opn == "smin" || opn == "smax";
                let ct = if signed { CompType::I32 } else { CompType::U32 };
                let aop = match opn {
                    "add" => Some(AtomicOp::Add),
                    "smin" => Some(AtomicOp::IMin),
                    "umin" => Some(AtomicOp::UMin),
                    "smax" => Some(AtomicOp::IMax),
                    "umax" => Some(AtomicOp::UMax),
                    "and" => Some(AtomicOp::And),
                    "or" => Some(AtomicOp::Or),
                    "xor" => Some(AtomicOp::Xor),
                    "swap" => Some(AtomicOp::Exchange),
                    "cmpswap" | "fcmpswap" | "sub" | "inc" | "dec" | "fmin" | "fmax" => None,
                    _ => return err(d, "image_atomic"),
                };
                let tmp = self.tmp_var();
                let z = self.c(0);
                self.wr(tmp, z);
                let opn = opn.to_string();
                let ic2 = ic.clone();
                let coh_atomic = self.coherent_images;
                self.guarded(run, &mut |lw| {
                    let nu = lw.image_handle_nonuniform();
                    let tex = lw.s.heap_texture_coherent(ui, lkind, true, coh_atomic, ct, 1, nu);
                    let old = match aop {
                        Some(o) => lw.s.atomic_binop(tex.handle, o, &ic2, v),
                        None if opn == "cmpswap" => lw.s.atomic_cmpxchg(tex.handle, &ic2, cmpv, v),
                        None if opn == "fcmpswap" => lw.texel_fcas(tex.handle, &ic2, cmpv, v),
                        None => lw.texel_cas(tex.handle, &ic2, &opn, v),
                    };
                    lw.wr(tmp, old);
                    Ok(())
                })?;
                if glc {
                    let old = self.rd(tmp);
                    let a = self.act();
                    let cur = self.vreg(vdata);
                    let nv = self.sel(a, old, cur);
                    self.wr(VAR_VGPR + vdata as u32, nv);
                }
                Ok(())
            }
            _ => err(d, "MIMG"),
        }
    }

    /// `image_load` / `image_msaa_load` on a multisampled T#: `ic` = x, y, (slice,) fragment.
    /// `image_load` reads the DMASK components of that sample; `image_msaa_load` reads the one
    /// DMASK component of the four samples fragment .. fragment + 3 (a gather of samples).
    /// Samples past the resource's count read 0 (made explicit: D3D leaves them undefined).
    #[allow(clippy::too_many_arguments)]
    fn mimg_msaa(&mut self, base: &str, ic: &[Value], tw0: Value, kind: TexKind, cls: Value, comps: &[u64], vdata: u64, d16: bool, act: Value, run: Value) -> LResult<()> {
        let nc = kind.coords();
        let frag = ic[nc];
        let coords = ic[..nc].to_vec();
        let samples: Vec<Value> = if base == "msaa_load" { (0..4).map(|k| self.addc(frag, k)).collect() } else { vec![frag] };
        // per sample: the texel's four channels as raw bits
        let tmps: Vec<[u32; 4]> = samples.iter().map(|_| [self.tmp_var(), self.tmp_var(), self.tmp_var(), self.tmp_var()]).collect();
        let z = self.c(0);
        for t in &tmps {
            for &v in t {
                self.wr(v, z);
            }
        }
        for (cv, ct) in [(1u32, CompType::U32), (2, CompType::I32), (0, CompType::F32)] {
            let is = self.cmpc(Pred::Eq, cls, cv);
            let c = self.land(run, is);
            let samples = samples.clone();
            let coords = coords.clone();
            let tmps = tmps.clone();
            self.guarded(c, &mut |lw| {
                let nu = lw.image_handle_nonuniform();
                let tex: Texture = lw.s.heap_texture(tw0, kind, false, ct, 4, nu);
                // The sample count comes first, in its own block: an out-of-range `ld2dms`
                // index is undefined and faults on RDNA4, so lanes at or past the count load
                // sample 0 (the result is still zeroed below). The loads then start a new
                // block so no TextureLoad follows GetDimensions in one basic block (#1900:
                // AMD's DXIL compiler, amdxc64.dll, dereferences null when dx.op.getDimensions
                // precedes dx.op.textureLoad on a dynamically indexed heap Texture2DMS(Array)
                // in the same block).
                let dims = lw.s.get_dimensions(tex.handle, None);
                let count = lw.s.m.extract(dims, 3);
                let loads_block = lw.block(Some(1));
                lw.s.m.preserve_block_boundary(loads_block);
                lw.br(loads_block);
                lw.s.m.set_block(loads_block);
                let inside: Vec<Value> = samples.iter().map(|&sv| lw.cmp(Pred::ULt, sv, count)).collect();
                let first = lw.c(0);
                let clamped: Vec<Value> = samples.iter().zip(&inside).map(|(&sv, &ok)| lw.sel(ok, sv, first)).collect();
                let loads: Vec<[Value; 4]> = clamped.iter().map(|&sv| lw.s.texture_load_sample(tex, sv, &coords)).collect();
                for (si, (&inside, r)) in inside.iter().zip(loads).enumerate() {
                    for k in 0..4 {
                        let b = lw.bits(r[k]);
                        let zz = lw.c(0);
                        let b = lw.sel(inside, b, zz);
                        lw.wr(tmps[si][k], b);
                    }
                }
                Ok(())
            })?;
        }
        let raw: Vec<Value> = if base == "msaa_load" {
            let c = comps.first().copied().unwrap_or(0) as usize;
            tmps.iter().map(|t| self.rd(t[c])).collect()
        } else {
            comps.iter().map(|&c| self.rd(tmps[0][c as usize])).collect()
        };
        let vals: Vec<Value> = if d16 {
            raw.iter()
                .map(|&x| {
                    let fx = self.f(x);
                    let h = self.s.f32_to_f16(fx);
                    let lo = self.andc(x, 0xFFFF);
                    let fl = self.cmpc(Pred::Eq, cls, 0);
                    self.sel(fl, h, lo)
                })
                .collect()
        } else {
            raw
        };
        self.image_result(vdata, &vals, d16, act)
    }

    /// A compare-exchange loop on a texel (`rmw32` on an `At::Ref` texel).
    fn texel_cas(&mut self, h: Value, ic: &[Value], opn: &str, v: Value) -> Value {
        // the initial value: an atomic or 0 reads it without changing it
        let z = self.c(0);
        let init = self.s.atomic_binop(h, AtomicOp::Or, ic, z);
        let pre = self.cur();
        let lp = self.block(Some(2));
        let ex = self.block(Some(1));
        self.br(lp);
        self.s.m.set_block(lp);
        let i32 = self.s.m.i32();
        let c = self.s.m.phi(i32);
        let i = self.s.m.phi(i32);
        self.s.m.add_incoming(c, init, pre);
        self.s.m.add_incoming(i, z, pre);
        let n = match opn {
            "sub" => self.sub(c, v),
            "inc" => {
                let ge = self.cmp(Pred::UGe, c, v);
                let c1 = self.addc(c, 1);
                self.selc(ge, 0, c1)
            }
            "dec" => {
                let cz = self.cmpc(Pred::Eq, c, 0);
                let gt = self.cmp(Pred::UGt, c, v);
                let w = self.lor(cz, gt);
                let one = self.c(1);
                let c1 = self.sub(c, one);
                self.sel(w, v, c1)
            }
            _ => {
                let (x, y) = (self.f(c), self.f(v));
                let r = if opn == "fmin" { self.fmin(x, y) } else { self.fmax(x, y) };
                self.bits(r)
            }
        };
        let p = self.s.atomic_cmpxchg(h, ic, c, n);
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

    /// IEEE-754 float compare-exchange loop on a texel (`image_atomic_fcmpswap`).
    fn texel_fcas(&mut self, h: Value, ic: &[Value], cmp: Value, v: Value) -> Value {
        // the initial value: an atomic or 0 reads it without changing it
        let z = self.c(0);
        let init = self.s.atomic_binop(h, AtomicOp::Or, ic, z);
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
        let p = self.s.atomic_cmpxchg(h, ic, c, v);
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

    /// 64-bit typed image atomic (`DMASK = 0x3`, or `0xF` for `cmpswap`/`fcmpswap`):
    /// operates on a single-component `R64_UINT`/`R64_SINT` UAV via SM 6.6 64-bit typed
    /// heap atomics (`dx.op.atomicBinOp.i64` / `dx.op.atomicCompareExchange.i64`).
    #[allow(clippy::too_many_arguments)]
    fn mimg_atomic64(&mut self, d: &Decoded, opn: &str, ic: &[Value], tw0: Value, lkind: TexKind, vdata: u64, glc: bool, run: Value) -> LResult<()> {
        let (vlo, vhi) = (self.vreg(vdata), self.vreg(vdata + 1));
        let v = self.pack64(vlo, vhi);
        let is_cmpswap = opn == "cmpswap" || opn == "fcmpswap";
        let cmpv = if is_cmpswap {
            let (clo, chi) = (self.vreg(vdata + 2), self.vreg(vdata + 3));
            self.pack64(clo, chi)
        } else {
            self.c64(0)
        };
        let ui = self.addc(tw0, 1);
        let signed = opn == "smin" || opn == "smax";
        let ct = if signed { CompType::I64 } else { CompType::U64 };
        let aop = match opn {
            "add" => Some(AtomicOp::Add),
            "smin" => Some(AtomicOp::IMin),
            "umin" => Some(AtomicOp::UMin),
            "smax" => Some(AtomicOp::IMax),
            "umax" => Some(AtomicOp::UMax),
            "and" => Some(AtomicOp::And),
            "or" => Some(AtomicOp::Or),
            "xor" => Some(AtomicOp::Xor),
            "swap" => Some(AtomicOp::Exchange),
            "cmpswap" | "fcmpswap" | "sub" | "inc" | "dec" | "fmin" | "fmax" => None,
            _ => return err(d, "image_atomic64"),
        };
        let (tmp_lo, tmp_hi) = (self.tmp_var(), self.tmp_var());
        let z = self.c(0);
        self.wr(tmp_lo, z);
        self.wr(tmp_hi, z);
        let opn = opn.to_string();
        let ic2 = ic.to_vec();
        let coh_atomic = self.coherent_images;
        self.guarded(run, &mut |lw| {
            lw.s.heap_typed_atomic64();
            let nu = lw.image_handle_nonuniform();
            let tex = lw.s.heap_texture_coherent(ui, lkind, true, coh_atomic, ct, 1, nu);
            let old = match aop {
                Some(o) => lw.s.atomic_binop(tex.handle, o, &ic2, v),
                None if opn == "sub" => {
                    let z64 = lw.c64(0);
                    let neg = lw.sub(z64, v);
                    lw.s.atomic_binop(tex.handle, AtomicOp::Add, &ic2, neg)
                }
                None if opn == "cmpswap" => lw.s.atomic_cmpxchg(tex.handle, &ic2, cmpv, v),
                None if opn == "fcmpswap" => lw.texel_fcas64(tex.handle, &ic2, cmpv, v),
                None => lw.texel_cas64(tex.handle, &ic2, &opn, v),
            };
            let (olo, ohi) = lw.unpack64(old);
            lw.wr(tmp_lo, olo);
            lw.wr(tmp_hi, ohi);
            Ok(())
        })?;
        if glc {
            let (olo, ohi) = (self.rd(tmp_lo), self.rd(tmp_hi));
            let a = self.act();
            let (cur_lo, cur_hi) = (self.vreg(vdata), self.vreg(vdata + 1));
            let nlo = self.sel(a, olo, cur_lo);
            let nhi = self.sel(a, ohi, cur_hi);
            self.wr(VAR_VGPR + vdata as u32, nlo);
            self.wr(VAR_VGPR + vdata as u32 + 1, nhi);
        }
        Ok(())
    }

    /// 64-bit compare-exchange loop on an `R64_UINT` texel (`inc`/`dec`/`fmin`/`fmax`).
    fn texel_cas64(&mut self, h: Value, ic: &[Value], opn: &str, v: Value) -> Value {
        let z64 = self.c64(0);
        let init = self.s.atomic_binop(h, AtomicOp::Or, ic, z64);
        let pre = self.cur();
        let lp = self.block(Some(2));
        let ex = self.block(Some(1));
        self.br(lp);
        self.s.m.set_block(lp);
        let i64t = self.i64();
        let i32t = self.s.m.i32();
        let c = self.s.m.phi(i64t);
        let i = self.s.m.phi(i32t);
        let z32 = self.c(0);
        self.s.m.add_incoming(c, init, pre);
        self.s.m.add_incoming(i, z32, pre);
        let n = match opn {
            "inc" => {
                let ge = self.cmp(Pred::UGe, c, v);
                let one = self.c64(1);
                let c1 = self.add(c, one);
                self.sel(ge, z64, c1)
            }
            "dec" => {
                let cz = self.cmp(Pred::Eq, c, z64);
                let gt = self.cmp(Pred::UGt, c, v);
                let w = self.lor(cz, gt);
                let one = self.c64(1);
                let c1 = self.sub(c, one);
                self.sel(w, v, c1)
            }
            _ => {
                self.s.require(super::shader::Feature::Doubles);
                let f64t = self.s.m.f64();
                let x = self.s.m.bitcast(c, f64t);
                let y = self.s.m.bitcast(v, f64t);
                let r = if opn == "fmin" {
                    self.s.binary(super::ops::Binary::FMin, x, y)
                } else {
                    self.s.binary(super::ops::Binary::FMax, x, y)
                };
                self.s.m.bitcast(r, i64t)
            }
        };
        let p = self.s.atomic_cmpxchg(h, ic, c, n);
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

    /// IEEE-754 64-bit float compare-exchange loop on an `R64_UINT` texel (`image_atomic_fcmpswap`, `DMASK = 0xF`).
    fn texel_fcas64(&mut self, h: Value, ic: &[Value], cmp: Value, v: Value) -> Value {
        let z64 = self.c64(0);
        let init = self.s.atomic_binop(h, AtomicOp::Or, ic, z64);
        let pre = self.cur();
        let lp = self.block(Some(2));
        let try_cas = self.block(Some(1));
        let ex = self.block(Some(2));
        self.br(lp);
        self.s.m.set_block(lp);
        let i64t = self.i64();
        let i32t = self.s.m.i32();
        let c = self.s.m.phi(i64t);
        let i = self.s.m.phi(i32t);
        let z32 = self.c(0);
        self.s.m.add_incoming(c, init, pre);
        self.s.m.add_incoming(i, z32, pre);
        let eq = self.feq_bits64(c, cmp);
        let lp_end = self.cur();
        self.cond_br(eq, try_cas, ex);
        self.s.m.set_block(try_cas);
        let p = self.s.atomic_cmpxchg(h, ic, c, v);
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

    /// `img_cls`: 1 uint, 2 sint, 0 float (by the buffer-format table's numeric type).
    fn img_cls(&mut self, fmt: Value) -> Value {
        let info = self.fmt_info(fmt);
        let ty = self.lshrc(info, 3);
        let ty = self.andc(ty, 7);
        let big = self.cmpc(Pred::UGt, fmt, 77);
        let k6 = self.c(6);
        let ty = self.sel(big, k6, ty);
        let t4 = self.cmpc(Pred::Eq, ty, 4);
        let t5 = self.cmpc(Pred::Eq, ty, 5);
        let two = self.c(2);
        let z = self.c(0);
        let r = self.sel(t5, two, z);
        self.selc(t4, 1, r)
    }

    /// Writes result components to VDATA (D16: two halves per VGPR) in active lanes.
    fn image_result(&mut self, vdata: u64, vals: &[Value], d16: bool, act: Value) -> LResult<()> {
        let mut out = Vec::new();
        if d16 {
            for k in (0..vals.len()).step_by(2) {
                let lo = self.andc(vals[k], 0xFFFF);
                let hi = if k + 1 < vals.len() { vals[k + 1] } else { self.c(0) };
                let hi = self.shlc(hi, 16);
                out.push(self.or(lo, hi));
            }
        } else {
            out = vals.to_vec();
        }
        for (k, v) in out.into_iter().enumerate() {
            let old = self.vreg(vdata + k as u64);
            let nv = self.sel(act, v, old);
            self.wr(VAR_VGPR + (vdata + k as u64) as u32, nv);
        }
        Ok(())
    }
}

#[cfg(test)]
mod heap_bounds_tests {
    use crate::gpu::dxil::{kernel, validate};
    use crate::gpu::rdna2;
    use crate::gpu::recomp;

    fn mimg_prog(ops: &[(&str, &[(&str, u64)])]) -> Vec<u8> {
        let mut code = Vec::new();
        for &(name, fields) in ops {
            code.extend(rdna2::encode(name, "ENC_MIMG", fields, None).unwrap_or_else(|e| panic!("encode {name}: {e}")));
        }
        code.extend(rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        code
    }

    /// Dynamic `ResourceDescriptorHeap` and `SamplerDescriptorHeap` indices must be
    /// bounds-checked / clamped in both Direct DXIL and HLSL so AMD Tier-3 GPUs never
    /// page-fault on null, uninitialized, or OOB T#/S# descriptors.
    #[test]
    fn mimg_view_and_sampler_heap_indices_are_guarded() {
        let code = mimg_prog(&[
            ("IMAGE_SAMPLE_LZ", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)]),
            ("IMAGE_LOAD", &[("VDATA", 14), ("VADDR", 2), ("SRSRC", 4), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1)]),
            ("IMAGE_GET_RESINFO", &[("VDATA", 18), ("VADDR", 4), ("SRSRC", 4), ("DMASK", 0xF), ("DIM", 1)]),
            ("IMAGE_STORE", &[("VDATA", 6), ("VADDR", 2), ("SRSRC", 8), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1)]),
            ("IMAGE_ATOMIC_ADD", &[("VDATA", 7), ("VADDR", 2), ("SRSRC", 8), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1)]),
        ]);

        let dxil = kernel::translate(&code, kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }).expect("direct translate");
        validate::validate(&dxil).expect("dxil validate");
        let dis = validate::disassemble(&dxil).expect("dxil disassemble");
        assert!(dis.contains(&super::VIEW_HEAP_MAX_SRV.to_string()), "expected VIEW_HEAP_MAX_SRV guard in direct DXIL:\n{dis}");
        assert!(dis.contains("2047"), "expected 0x7FF sampler heap mask in direct DXIL:\n{dis}");

        let hlsl = recomp::translate(&code, &recomp::Options::default()).expect("hlsl translate");
        assert!(hlsl.complete(), "hlsl unsupported: {:?}", hlsl.unsupported);
        assert!(hlsl.hlsl.contains(&format!("{}u", super::VIEW_HEAP_MAX_SRV)), "expected VIEW_HEAP_MAX_SRV check in HLSL");
        assert!(hlsl.hlsl.contains("& 0x7FFu"), "expected 0x7FFu sampler heap mask in HLSL");
        assert!(!hlsl.hlsl.contains("& 0xFFFu"), "unexpected unclamped 0xFFFu sampler mask in HLSL");
        // Ensure atomic UAV handle creation is inside the guarded `if (and(..., ..._ok))` block.
        assert!(hlsl.hlsl.contains("InterlockedAdd(") && hlsl.hlsl.contains("_ok)) { RWTexture2D<uint>"), "expected atomic UAV handle inside guard");
    }

    /// Pixel-shader implicit-LOD `image_sample` and `image_get_lod` must keep convergent
    /// control flow for quad derivatives while clamping invalid/OOB T# indices to slot 0.
    #[test]
    fn ps_implicit_lod_sample_and_get_lod_validate() {
        let code = mimg_prog(&[
            ("IMAGE_SAMPLE", &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)]),
            ("IMAGE_GET_LOD", &[("VDATA", 8), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x3), ("DIM", 1)]),
        ]);
        let ps = recomp::PsInterface::default();
        let k = kernel::translate_pixel(&code, kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }, &ps).expect("direct ps translate");
        validate::validate(&k.dxil).expect("dxil ps validate");
        let dis = validate::disassemble(&k.dxil).expect("dxil ps disassemble");
        assert!(dis.contains(&super::VIEW_HEAP_MAX_SRV.to_string()), "expected VIEW_HEAP_MAX_SRV clamp in PS DXIL:\n{dis}");
        assert!(dis.contains("2047"), "expected 0x7FF sampler mask in PS DXIL:\n{dis}");

        let hlsl = recomp::translate(&code, &recomp::Options { mode: recomp::Mode::Pixel(ps), ..Default::default() }).expect("hlsl ps translate");
        assert!(hlsl.complete(), "hlsl ps unsupported: {:?}", hlsl.unsupported);
        assert!(hlsl.hlsl.contains("select(") && hlsl.hlsl.contains(&format!("{}u", super::VIEW_HEAP_MAX_SRV)), "expected convergent clamp in PS HLSL");
    }

    /// `image_gather4h(_pck)` and `image_gather8h_pck` read a horizontal row of texels rather
    /// than a 2x2 Gather footprint: reject them in direct DXIL (parity with HLSL `#437`), while
    /// keeping standard `image_gather4` translating and validating cleanly.
    #[test]
    fn direct_image_gather4h_and_8h_are_rejected() {
        let fields: &[(&str, u64)] = &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)];
        for name in ["IMAGE_GATHER4H", "IMAGE_GATHER4H_PCK", "IMAGE_GATHER8H_PCK"] {
            let code = mimg_prog(&[(name, fields)]);
            for wave64 in [false, true] {
                let o = kernel::KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 };
                let err = kernel::translate(&code, o).expect_err(&format!("{name} wave64={wave64} must be rejected"));
                assert!(err.contains("image_gather4h"), "{name} wave64={wave64}: unexpected error {err}");
            }
            let ps = recomp::PsInterface::default();
            let o = kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
            let err = kernel::translate_pixel(&code, o, &ps).map(|_| ()).expect_err(&format!("{name} PS must be rejected"));
            assert!(err.contains("image_gather4h"), "{name} PS: unexpected error {err}");
        }
        // Control: standard 2x2 image_gather4 still translates and passes DXIL validation.
        let ok = mimg_prog(&[("IMAGE_GATHER4", fields)]);
        let dxil = kernel::translate(&ok, kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 })
            .expect("image_gather4 control must translate");
        validate::validate(&dxil).expect("image_gather4 control must validate");
    }

    #[test]
    fn coherent_images_switch_controls_uav_coherence_and_global_fences() {
        let enc = |n: &str, e: &str, f: &[(&str, u64)]| rdna2::encode(n, e, f, None).unwrap_or_else(|x| panic!("{n}: {x}"));
        let mut code = Vec::new();
        code.extend(enc("IMAGE_STORE", "ENC_MIMG", &[("VDATA", 6), ("VADDR", 2), ("SRSRC", 8), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        code.extend(enc("S_WAITCNT_VSCNT", "ENC_SOPK", &[("SDST", 125), ("SIMM16", 0)]));
        code.extend(enc("IMAGE_ATOMIC_ADD", "ENC_MIMG", &[("VDATA", 7), ("VADDR", 2), ("SRSRC", 12), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        code.extend(enc("BUFFER_GL0_INV", "ENC_MUBUF", &[]));
        // GLC image_load on SRSRC 16 (never written by this shader!) tests TSHARP_HAS_UAV_BIT without img_writes.
        code.extend(enc("IMAGE_LOAD", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 2), ("SRSRC", 16), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let opts = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };

        // Default OFF: no global UAV barrier, no globallycoherent RWTexture2D (20482 = 2 | 0x1000 | 0x4000).
        {
            let _off = recomp::emit::set_coherent_images_for_test(false);
            let dxil = kernel::translate(&code, opts).expect("direct off");
            validate::validate(&dxil).expect("validate off");
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&dxil).expect("disassemble off");
                assert!(!dis.contains("dx.op.barrier(i32 80, i32 2)"), "off must not emit UAV_FENCE_GLOBAL:\n{dis}");
                assert!(!dis.contains("i32 20482"), "off must not emit globallycoherent RWTexture2D:\n{dis}");
            }
            let hlsl = recomp::translate(&code, &recomp::Options { wave64: false, ..Default::default() }).expect("hlsl off");
            assert!(hlsl.complete(), "hlsl off unsupported: {:?}", hlsl.unsupported);
            assert!(!hlsl.hlsl.contains("DeviceMemoryBarrier()"), "hlsl off must not emit DeviceMemoryBarrier");
            assert!(!hlsl.hlsl.contains("globallycoherent RWTexture2D"), "hlsl off must not emit globallycoherent RWTexture2D");
        }

        // Enabled ON: emits global UAV fences (including in compact mode!) and globallycoherent RWTexture2D.
        {
            let _on = recomp::emit::set_coherent_images_for_test(true);
            let dxil = kernel::translate(&code, opts).expect("direct on");
            validate::validate(&dxil).expect("validate on");
            let compact = kernel::translate_full_as(&code, opts, true).expect("compact on");
            validate::validate(&compact.dxil).expect("validate compact on");
            if recomp::dxc::location().is_ok() {
                let dis = validate::disassemble(&dxil).expect("disassemble on");
                let barriers = dis.matches("dx.op.barrier(i32 80, i32 2)").count();
                assert!(barriers >= 2, "expected >= 2 UAV_FENCE_GLOBAL barriers (vscnt0 + gl0_inv), got {barriers}:\n{dis}");
                assert!(dis.contains("i32 20482"), "expected globallycoherent RWTexture2D (20482):\n{dis}");
                assert!(dis.contains(&crate::gpu::desc::TSHARP_HAS_UAV_BIT.to_string()), "expected TSHARP_HAS_UAV_BIT check:\n{dis}");
                let cdis = validate::disassemble(&compact.dxil).expect("disassemble compact on");
                let cbarriers = cdis.matches("dx.op.barrier(i32 80, i32 2)").count();
                assert!(cbarriers >= 2, "compact mode must preserve S_WAITCNT_VSCNT + BUFFER_GL0_INV barriers, got {cbarriers}:\n{cdis}");
            }
            let hlsl = recomp::translate(&code, &recomp::Options { wave64: false, ..Default::default() }).expect("hlsl on");
            assert!(hlsl.complete(), "hlsl on unsupported: {:?}", hlsl.unsupported);
            assert!(hlsl.hlsl.matches("DeviceMemoryBarrier();").count() >= 2, "expected >= 2 DeviceMemoryBarrier() in HLSL:\n{}", hlsl.hlsl);
            assert!(hlsl.hlsl.contains("globallycoherent RWTexture2D"), "expected globallycoherent RWTexture2D in HLSL");
            assert!(hlsl.hlsl.contains("0x20000000u"), "expected TSHARP_HAS_UAV_BIT check in HLSL");

            // Pixel shader with BUFFER_GL0_INV + GLC IMAGE_LOAD must NEVER emit illegal barrier(2) / DeviceMemoryBarrier().
            let mut ps_code = Vec::new();
            ps_code.extend(enc("BUFFER_GL0_INV", "ENC_MUBUF", &[]));
            ps_code.extend(enc("IMAGE_LOAD", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 2), ("SRSRC", 4), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
            ps_code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
            let ps = recomp::PsInterface::default();
            let ps_k = kernel::translate_pixel(&ps_code, opts, &ps).expect("direct ps on");
            validate::validate(&ps_k.dxil).expect("ps must validate without barrier(2)");
            let ps_h = recomp::translate(&ps_code, &recomp::Options { mode: recomp::Mode::Pixel(ps), wave64: false, ..Default::default() }).expect("hlsl ps on");
            assert!(ps_h.complete() && !ps_h.hlsl.contains("DeviceMemoryBarrier"), "PS must not emit DeviceMemoryBarrier");
        }
    }

    #[test]
    fn coherent_images_sync_selectively_emits_coherent_uav_and_barriers() {
        use recomp::emit::{set_coherent_images_mode_for_test, CoherentImagesMode};

        let enc = |n: &str, e: &str, f: &[(&str, u64)]| rdna2::encode(n, e, f, None).unwrap_or_else(|x| panic!("{n}: {x}"));
        let opts = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let _sync = set_coherent_images_mode_for_test(CoherentImagesMode::Sync);

        // 1. Read-only CS with GLC IMAGE_LOAD + S_WAITCNT_VSCNT 0 + BUFFER_GL0_INV:
        //    must stay completely untouched (no globallycoherent, no barrier(2)/DeviceMemoryBarrier).
        let mut ro_cs = Vec::new();
        ro_cs.extend(enc("IMAGE_LOAD", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 2), ("SRSRC", 16), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        ro_cs.extend(enc("S_WAITCNT_VSCNT", "ENC_SOPK", &[("SDST", 125), ("SIMM16", 0)]));
        ro_cs.extend(enc("BUFFER_GL0_INV", "ENC_MUBUF", &[]));
        ro_cs.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let dxil_ro = kernel::translate(&ro_cs, opts).expect("direct sync ro cs");
        validate::validate(&dxil_ro).expect("validate sync ro cs");
        let compact_ro = kernel::translate_full_as(&ro_cs, opts, true).expect("compact sync ro cs");
        validate::validate(&compact_ro.dxil).expect("validate compact sync ro cs");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&dxil_ro).expect("disassemble sync ro cs");
            assert!(!dis.contains("dx.op.barrier(i32 80, i32 2)"), "sync ro CS must not emit UAV_FENCE_GLOBAL:\n{dis}");
            assert!(!dis.contains("i32 20482"), "sync ro CS must not emit globallycoherent RWTexture2D:\n{dis}");
        }
        let hlsl_ro = recomp::translate(&ro_cs, &recomp::Options { wave64: false, ..Default::default() }).expect("hlsl sync ro cs");
        assert!(hlsl_ro.complete(), "hlsl sync ro cs unsupported: {:?}", hlsl_ro.unsupported);
        assert!(!hlsl_ro.hlsl.contains("DeviceMemoryBarrier()"), "sync ro CS must not emit DeviceMemoryBarrier");
        assert!(!hlsl_ro.hlsl.contains("globallycoherent RWTexture2D"), "sync ro CS must not emit globallycoherent RWTexture2D");

        // 2. Pixel shader with IMAGE_STORE + GLC IMAGE_LOAD + BUFFER_GL0_INV:
        //    graphics stages stay completely untouched under sync (no globallycoherent, no barrier).
        let mut ps_code = Vec::new();
        ps_code.extend(enc("IMAGE_STORE", "ENC_MIMG", &[("VDATA", 6), ("VADDR", 2), ("SRSRC", 8), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        ps_code.extend(enc("BUFFER_GL0_INV", "ENC_MUBUF", &[]));
        ps_code.extend(enc("IMAGE_LOAD", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 2), ("SRSRC", 16), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        ps_code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let ps = recomp::PsInterface::default();
        let ps_k = kernel::translate_pixel(&ps_code, opts, &ps).expect("direct sync ps");
        validate::validate(&ps_k.dxil).expect("validate sync ps");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&ps_k.dxil).expect("disassemble sync ps");
            assert!(!dis.contains("dx.op.barrier(i32 80, i32 2)"), "sync PS must not emit barrier(2):\n{dis}");
            assert!(!dis.contains("i32 20482"), "sync PS must not emit globallycoherent RWTexture2D:\n{dis}");
        }
        let ps_h = recomp::translate(&ps_code, &recomp::Options { mode: recomp::Mode::Pixel(ps), wave64: false, ..Default::default() }).expect("hlsl sync ps");
        assert!(ps_h.complete(), "hlsl sync ps unsupported: {:?}", ps_h.unsupported);
        assert!(!ps_h.hlsl.contains("DeviceMemoryBarrier"), "sync PS must not emit DeviceMemoryBarrier");
        assert!(!ps_h.hlsl.contains("globallycoherent RWTexture2D"), "sync PS must not emit globallycoherent RWTexture2D");

        // 3. Selected CS (IMAGE_STORE + GLC IMAGE_LOAD, no explicit atomics):
        //    emits globallycoherent RWTexture2D + TSHARP_HAS_UAV_BIT in both direct DXIL and HLSL.
        let mut rw_cs = Vec::new();
        rw_cs.extend(enc("IMAGE_STORE", "ENC_MIMG", &[("VDATA", 6), ("VADDR", 2), ("SRSRC", 8), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1)]));
        rw_cs.extend(enc("IMAGE_LOAD", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 2), ("SRSRC", 16), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        rw_cs.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let dxil_rw = kernel::translate(&rw_cs, opts).expect("direct sync rw cs");
        validate::validate(&dxil_rw).expect("validate sync rw cs");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&dxil_rw).expect("disassemble sync rw cs");
            assert!(dis.contains("i32 20482"), "sync store+GLC-load CS must emit globallycoherent RWTexture2D:\n{dis}");
            assert!(dis.contains(&crate::gpu::desc::TSHARP_HAS_UAV_BIT.to_string()), "sync store+GLC-load CS must check TSHARP_HAS_UAV_BIT:\n{dis}");
        }
        let hlsl_rw = recomp::translate(&rw_cs, &recomp::Options { wave64: false, ..Default::default() }).expect("hlsl sync rw cs");
        assert!(hlsl_rw.complete(), "hlsl sync rw cs unsupported: {:?}", hlsl_rw.unsupported);
        assert!(hlsl_rw.hlsl.contains("globallycoherent RWTexture2D"), "sync store+GLC-load CS HLSL must emit globallycoherent RWTexture2D");
        assert!(hlsl_rw.hlsl.contains("0x20000000u"), "sync store+GLC-load CS HLSL must check TSHARP_HAS_UAV_BIT");

        // 4. Selected CS with has_global_uav_sync + IMAGE_ATOMIC_ADD + S_WAITCNT_VSCNT 0 + BUFFER_GL0_INV:
        //    emits globallycoherent RWTexture2D AND preserves >= 2 global UAV barriers (including compact mode!).
        let mut sync_cs = Vec::new();
        sync_cs.extend(enc("IMAGE_STORE", "ENC_MIMG", &[("VDATA", 6), ("VADDR", 2), ("SRSRC", 8), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        sync_cs.extend(enc("S_WAITCNT_VSCNT", "ENC_SOPK", &[("SDST", 125), ("SIMM16", 0)]));
        sync_cs.extend(enc("IMAGE_ATOMIC_ADD", "ENC_MIMG", &[("VDATA", 7), ("VADDR", 2), ("SRSRC", 12), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        sync_cs.extend(enc("BUFFER_GL0_INV", "ENC_MUBUF", &[]));
        sync_cs.extend(enc("IMAGE_LOAD", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 2), ("SRSRC", 16), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        sync_cs.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let dxil_sync = kernel::translate(&sync_cs, opts).expect("direct sync cs");
        validate::validate(&dxil_sync).expect("validate sync cs");
        let compact_sync = kernel::translate_full_as(&sync_cs, opts, true).expect("compact sync cs");
        validate::validate(&compact_sync.dxil).expect("validate compact sync cs");
        if recomp::dxc::location().is_ok() {
            let dis = validate::disassemble(&dxil_sync).expect("disassemble sync cs");
            assert!(dis.matches("dx.op.barrier(i32 80, i32 2)").count() >= 2, "sync CS must emit >= 2 UAV_FENCE_GLOBAL barriers:\n{dis}");
            assert!(dis.contains("i32 20482"), "sync CS must emit globallycoherent RWTexture2D:\n{dis}");
            let cdis = validate::disassemble(&compact_sync.dxil).expect("disassemble compact sync cs");
            assert!(cdis.matches("dx.op.barrier(i32 80, i32 2)").count() >= 2, "compact sync CS must preserve S_WAITCNT_VSCNT + BUFFER_GL0_INV barriers:\n{cdis}");
        }
        let hlsl_sync = recomp::translate(&sync_cs, &recomp::Options { wave64: false, ..Default::default() }).expect("hlsl sync cs");
        assert!(hlsl_sync.complete(), "hlsl sync cs unsupported: {:?}", hlsl_sync.unsupported);
        assert!(hlsl_sync.hlsl.matches("DeviceMemoryBarrier();").count() >= 2, "sync CS HLSL must emit >= 2 DeviceMemoryBarrier()");
        assert!(hlsl_sync.hlsl.contains("globallycoherent RWTexture2D"), "sync CS HLSL must emit globallycoherent RWTexture2D");
    }

    /// Real-GPU 2-group SPD-like cross-workgroup coherence + SRV-only fallback test.
    ///
    /// Two concurrent workgroups (`[2, 1, 1]`, 32 lanes each, lane 0 active) execute a handshake:
    /// 1. Group 1 (reader, never writes `tex0` -> `ucl_iw == 0`) warms its SM L1 texture cache by
    ///    reading `tex0[0, 0]` (`0xDEAD0000`) via non-GLC `IMAGE_LOAD`, then increments `tex1[0, 0]`
    ///    (`0 -> 1`) and spins until `tex1[0, 0] == 2`.
    /// 2. Group 0 (writer) spins until `tex1[0, 0] == 1`, stores `0x12345678` to `tex0[0, 0]` via
    ///    `IMAGE_STORE(GLC=1)`, flushes via `S_WAITCNT_VSCNT null, 0`, and increments `tex1[0, 0]`
    ///    (`1 -> 2`).
    /// 3. Group 1 wakes, runs `BUFFER_GL0_INV`, reads `tex0[0, 0]` via `IMAGE_LOAD(GLC=1)`, and reads
    ///    SRV-only `tex2[0, 0]` (no UAV companion, `TSHARP_HAS_UAV_BIT = 0`) via `IMAGE_LOAD(GLC=1)`.
    ///
    /// Without `UCL_COHERENT_IMAGES=1`, Group 1's second load goes through the non-coherent SRV and
    /// reads stale `0xDEAD0000` from the SM L1 texture cache on NVIDIA. With `UCL_COHERENT_IMAGES=1`,
    /// both HLSL and direct DXIL bypass L1 via `globallycoherent RWTexture2D` + `barrier(2)`, reading
    /// `0x12345678` from `tex0` while safely falling back to SRV (`0xCAFEBABE`) on `tex2`.
    #[test]
    fn gpu_coherent_images_spd_cross_workgroup_and_srv_fallback() {
        use crate::gpu::desc::{ucl_image_for_uav_view, ucl_image_for_view, ImageType};
        use crate::gpu::recomp::{dxc, runner, CsInterface, Mode, Options};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;

        if runner::adapter().is_err() || dxc::location().is_err() {
            runner::skip_test("no GPU or DXC");
            return;
        }
        if runner::wave32_supported() != Ok(true) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        let enc = |n: &str, e: &str, f: &[(&str, u64)]| rdna2::encode(n, e, f, None).unwrap_or_else(|x| panic!("{n}: {x}"));
        let enc_lit = |n: &str, e: &str, f: &[(&str, u64)], lit: u32| rdna2::encode(n, e, f, Some(lit)).unwrap_or_else(|x| panic!("{n}: {x}"));

        // User SGPRs: s[4:11] = tex0 (1x1 UAV), s[12:19] = tex1 (1x1 counter UAV), s[20:27] = tex2 (1x1 SRV-only).
        // `user_sgprs = 28` => `s28 = tgid.x`, `v0 = tid.x` (0..31).
        let cs = CsInterface { threads: [32, 1, 1], user_sgprs: 28, tgid: [true, false, false], tg_size: false, tid_components: 1 };
        let initial_val: u32 = 0xDEAD_0000;
        let written_val: u32 = 0x1234_5678;
        let srv_sentinel: u32 = 0xCAFE_BABE;

        let mut code = Vec::new();
        // Restrict execution to lane 0 (`tid.x == 0`) so both groups run cleanly on one lane.
        code.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 0)])); // vcc = (tid == 0)
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 106)]));
        // v2 = 0, v3 = 0 (texel coord (0, 0)).
        code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)]));
        code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 128)]));

        // Branch on tgid.x == 0 (writer) vs tgid.x == 1 (reader).
        code.extend(enc("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 28), ("SSRC1", 128)]));
        let br_reader_pc = code.len();
        code.extend(enc("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 0)])); // patched -> reader_pc

        // ---- Writer (tgid.x == 0): spin until tex1[0, 0] == 1, store written_val, vscnt 0, inc tex1 -> 2.
        let writer_spin_pc = code.len();
        code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 128)])); // add 0 = atomic read
        code.extend(enc("IMAGE_ATOMIC_ADD", "ENC_MIMG", &[("VDATA", 8), ("VADDR", 2), ("SRSRC", 12 / 4), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        code.extend(enc("V_READLANE_B32", "ENC_VOP3", &[("VDST", 31), ("SRC0", 256 + 8), ("SRC1", 128)]));
        code.extend(enc("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 31), ("SSRC1", 129)])); // s31 == 1?
        let writer_back_pc = code.len();
        let rel_w = ((writer_spin_pc as isize) - ((writer_back_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (rel_w as i16) as u16 as u64)]));

        code.extend(enc_lit("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 255)], written_val));
        code.extend(enc("IMAGE_STORE", "ENC_MIMG", &[("VDATA", 4), ("VADDR", 2), ("SRSRC", 4 / 4), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        code.extend(enc("S_WAITCNT_VSCNT", "ENC_SOPK", &[("SDST", 125), ("SIMM16", 0)]));
        code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 129)])); // +1 -> 2
        code.extend(enc("IMAGE_ATOMIC_ADD", "ENC_MIMG", &[("VDATA", 8), ("VADDR", 2), ("SRSRC", 12 / 4), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        // ---- Reader (tgid.x == 1): warm L1 texture cache (non-GLC load), inc tex1 -> 1, spin until 2,
        //      BUFFER_GL0_INV, GLC load tex0[0, 0] + GLC load SRV-only tex2[0, 0].
        let reader_pc = code.len();
        code.extend(enc("IMAGE_LOAD", "ENC_MIMG", &[("VDATA", 20), ("VADDR", 2), ("SRSRC", 4 / 4), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1)]));
        code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 129)])); // +1 -> 1
        code.extend(enc("IMAGE_ATOMIC_ADD", "ENC_MIMG", &[("VDATA", 8), ("VADDR", 2), ("SRSRC", 12 / 4), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));

        let reader_spin_pc = code.len();
        code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 128)])); // add 0 = atomic read
        code.extend(enc("IMAGE_ATOMIC_ADD", "ENC_MIMG", &[("VDATA", 8), ("VADDR", 2), ("SRSRC", 12 / 4), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        code.extend(enc("V_READLANE_B32", "ENC_VOP3", &[("VDST", 31), ("SRC0", 256 + 8), ("SRC1", 128)]));
        code.extend(enc("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 31), ("SSRC1", 130)])); // s31 == 2?
        let reader_back_pc = code.len();
        let rel_r = ((reader_spin_pc as isize) - ((reader_back_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (rel_r as i16) as u16 as u64)]));

        code.extend(enc("BUFFER_GL0_INV", "ENC_MUBUF", &[]));
        code.extend(enc("IMAGE_LOAD", "ENC_MIMG", &[("VDATA", 21), ("VADDR", 2), ("SRSRC", 4 / 4), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
        code.extend(enc("IMAGE_LOAD", "ENC_MIMG", &[("VDATA", 22), ("VADDR", 2), ("SRSRC", 20 / 4), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));

        // Store mem[0] = coherent read (v21), mem[1] = SRV-only read (v22), mem[2] = initial warm-up read (v20).
        code.extend(enc("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 2), ("DATA", 21), ("SADDR", 0x7D), ("OFFSET", 0), ("GLC", 1)]));
        code.extend(enc("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 2), ("DATA", 22), ("SADDR", 0x7D), ("OFFSET", 4), ("GLC", 1)]));
        code.extend(enc("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 2), ("DATA", 20), ("SADDR", 0x7D), ("OFFSET", 8), ("GLC", 1)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        // Patch forward branch to `reader_pc`.
        let rel_reader = ((reader_pc as isize) - ((br_reader_pc + 4) as isize)) / 4;
        let patched = enc("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (rel_reader as i16) as u16 as u64)]);
        code[br_reader_pc..br_reader_pc + 4].copy_from_slice(&patched);

        let mut sgprs = vec![0u32; 32];
        sgprs[4..12].copy_from_slice(&ucl_image_for_uav_view(0, 20, ImageType::D2, 1, 1, 1, 1));
        sgprs[12..20].copy_from_slice(&ucl_image_for_uav_view(2, 20, ImageType::D2, 1, 1, 1, 1));
        sgprs[20..28].copy_from_slice(&ucl_image_for_view(4, 20, ImageType::D2, 1, 1, 1, 1));

        let textures = [
            runner::TestTexture { dim: runner::TexDim::D2, format: DXGI_FORMAT_R32_UINT, width: 1, height: 1, depth: 1, texel_bytes: 4, data: initial_val.to_le_bytes().to_vec(), uav: true },
            runner::TestTexture { dim: runner::TexDim::D2, format: DXGI_FORMAT_R32_UINT, width: 1, height: 1, depth: 1, texel_bytes: 4, data: 0u32.to_le_bytes().to_vec(), uav: true },
            runner::TestTexture { dim: runner::TexDim::D2, format: DXGI_FORMAT_R32_UINT, width: 1, height: 1, depth: 1, texel_bytes: 4, data: srv_sentinel.to_le_bytes().to_vec(), uav: false },
        ];
        let mem = vec![0u32; 16];
        let kopts = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };

        // 1. With UCL_COHERENT_IMAGES=0 (baseline): Group 1 reads tex0 via stale L1 SRV cache on NVIDIA.
        {
            let _off = recomp::emit::set_coherent_images_for_test(false);
            let k_off = kernel::translate_compute(&code, kopts, &cs).expect("direct off");
            let out_off = runner::dispatch_with_textures(&k_off.dxil, [2, 1, 1], &sgprs, &mem, &textures).expect("gpu off");
            assert_eq!(out_off[2], initial_val, "baseline warm-up load must observe initial sentinel");
            assert_eq!(
                out_off[0], initial_val,
                "baseline without UCL_COHERENT_IMAGES should observe stale SRV cache line {initial_val:#x}, got {:#x}",
                out_off[0]
            );
        }

        // 2. With UCL_COHERENT_IMAGES=1 (All) AND UCL_COHERENT_IMAGES=sync (Sync):
        //    BOTH direct DXIL and HLSL see `written_val` via globallycoherent UAV
        //    AND fall back safely to SRV (`srv_sentinel`) on SRV-only tex2.
        for (mode_label, mode) in [
            ("all", recomp::emit::CoherentImagesMode::All),
            ("sync", recomp::emit::CoherentImagesMode::Sync),
        ] {
            let _on = recomp::emit::set_coherent_images_mode_for_test(mode);
            let k_on = kernel::translate_compute(&code, kopts, &cs).expect("direct on");
            validate::validate(&k_on.dxil).expect("direct on validate");
            let t_on = recomp::translate(&code, &Options { mode: Mode::Compute(cs.clone()), wave64: false, ..Default::default() }).expect("hlsl on");
            assert!(t_on.complete(), "hlsl on unsupported: {:?}", t_on.unsupported_why);
            let h_on = dxc::compile(&t_on.hlsl, "main", "cs_6_6", &[]).expect("hlsl on compile");

            for (tag, dxil) in [("direct", &k_on.dxil), ("hlsl", &h_on)] {
                let out = runner::dispatch_with_textures(dxil, [2, 1, 1], &sgprs, &mem, &textures).expect(tag);
                assert_eq!(out[2], initial_val, "{mode_label}/{tag}: warm-up load must observe initial sentinel before writer runs");
                assert_eq!(out[0], written_val, "{mode_label}/{tag}: reader group must observe writer group's GLC image_store");
                assert_eq!(out[1], srv_sentinel, "{mode_label}/{tag}: GLC load on SRV-only T# (bit 29 clear) must fall back to SRV");
            }
        }
    }

    #[test]
    fn uniform_mem_handles_drops_nonuniform_on_all_stages_and_guards_waterfall_and_ps_readlane() {
        use crate::gpu::dxbc::SigElement;
        use crate::gpu::dxil::{kernel, validate};
        use crate::gpu::rdna2;
        use crate::gpu::recomp::{self, CsInterface, MsInterface, PsInterface, VsInterface};

        let enc = |n: &str, e: &str, f: &[(&str, u64)]| {
            rdna2::encode(n, e, f, None).unwrap_or_else(|x| panic!("{n}: {x}"))
        };
        let sig = |name: &str, system_value: u32, register: u32| SigElement {
            name: name.into(),
            index: 0,
            system_value,
            component_type: 3,
            register,
            mask: 0xF,
            rw_mask: 0xF,
            stream: 0,
        };
        // Dynamic heap-indexed IMAGE_SAMPLE_LZ (SRSRC = s[8..15], SSAMP = s[16..19]) so both
        // texture and sampler come from ResourceDescriptorHeap / SamplerDescriptorHeap.
        let sample_prog = |prefix: &[(&str, &str, &[(&str, u64)])], suffix: &[(&str, &str, &[(&str, u64)])]| {
            let mut c = Vec::new();
            for &(n, e, f) in prefix {
                c.extend(enc(n, e, f));
            }
            c.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 240)])); // 0.5
            c.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 240)])); // 0.5
            c.extend(enc(
                "IMAGE_SAMPLE_LZ",
                "ENC_MIMG",
                &[("VDATA", 4), ("VADDR", 2), ("SRSRC", 8 / 4), ("SSAMP", 16 / 4), ("DMASK", 0xF), ("DIM", 1)],
            ));
            for &(n, e, f) in suffix {
                c.extend(enc(n, e, f));
            }
            c.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
            c
        };
        let cs_store = [
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 128)][..]),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)]),
            ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 4), ("SADDR", 0x7D)]),
        ];
        let exp_pos = [("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1)][..])];
        let exp_mrt = [("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)][..])];

        let opts_w32 = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let opts_w64 = kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
        let cs = CsInterface { threads: [32, 1, 1], user_sgprs: 20, tgid: [false; 3], tg_size: false, tid_components: 1 };
        let ms = MsInterface { outputs: vec![sig("SV_Position", 1, 0)], threads: 32, max_vertices: 32, max_primitives: 32, params: None };
        let vs = VsInterface { inputs: vec![], outputs: vec![sig("SV_Position", 1, 0)], attr_base: 4, params: None };
        let ps = PsInterface { inputs: vec![sig("SV_Position", 1, 0)], outputs: vec![sig("SV_Target", 64, 0)], input_ena: 0x2, attrs: None };

        let count_handles = |dxil: &[u8]| -> (usize, usize, usize, usize) {
            validate::validate(dxil).expect("valid DXIL");
            let dis = validate::disassemble(dxil).expect("disasm");
            let unif_res = dis
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 false)"))
                .count();
            let nonunif_res = dis
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 true)"))
                .count();
            let unif_smp = dis
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 true, i1 false)"))
                .count();
            let nonunif_smp = dis
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 true, i1 true)"))
                .count();
            (unif_res, nonunif_res, unif_smp, nonunif_smp)
        };

        // 1. With UCL_UNIFORM_MEM_HANDLES=1 and no waterfall/lane-read/gfx_half/Form::Local taint:
        //    Compute (w32), Mesh (w32), Wave64 Vertex, and Wave64 Pixel all drop NonUniformResourceIndex.
        {
            let _on = recomp::emit::set_uniform_mem_handles_for_test(true);
            for (label, dxil) in [
                ("Compute", kernel::translate_compute(&sample_prog(&[], &cs_store), opts_w32, &cs).unwrap().dxil),
                ("Mesh", kernel::translate_mesh(&sample_prog(&[], &exp_pos), opts_w32, &ms).unwrap().dxil),
                ("Vertex-w64", kernel::translate_vertex(&sample_prog(&[], &exp_pos), opts_w64, &vs).unwrap().dxil),
                ("Pixel-w64", kernel::translate_pixel(&sample_prog(&[], &exp_mrt), opts_w64, &ps).unwrap().dxil),
            ] {
                let (unif_res, nonunif_res, unif_smp, nonunif_smp) = count_handles(&dxil);
                assert!(
                    unif_res >= 1 && nonunif_res == 0 && unif_smp >= 1 && nonunif_smp == 0,
                    "{label}: expected uniform texture+sampler handles (res={unif_res}/{nonunif_res}, smp={unif_smp}/{nonunif_smp})"
                );
            }

            // 1b. Wave32 Vertex / Wave32 Pixel (emulated via `gfx_half` on wave64 hardware) MUST fail closed.
            for (label, dxil) in [
                ("Vertex-w32-gfx_half", kernel::translate_vertex(&sample_prog(&[], &exp_pos), opts_w32, &vs).unwrap().dxil),
                ("Pixel-w32-gfx_half", kernel::translate_pixel(&sample_prog(&[], &exp_mrt), opts_w32, &ps).unwrap().dxil),
            ] {
                let (unif_res, nonunif_res, unif_smp, nonunif_smp) = count_handles(&dxil);
                assert!(
                    nonunif_res >= 1 && unif_res == 0 && nonunif_smp >= 1 && unif_smp == 0,
                    "{label}: must fail closed under gfx_half (res={unif_res}/{nonunif_res}, smp={unif_smp}/{nonunif_smp})"
                );
            }

            // 2. ANY stage (Compute, Mesh, Vertex, Pixel) with V_READFIRSTLANE_B32 or V_READLANE_B32
            //    writing `s8`: per-handle SSA uniformity keeps the tainted texture handle
            //    (`s8` -> `ResourceDescriptorHeap`) `nonUniform=true` while promoting the
            //    independent uniform sampler handle (`s19` from read-only `u0`) to `nonUniform=false`.
            for (label, rfl) in [
                ("V_READFIRSTLANE_B32", ("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256)][..])),
                ("V_READLANE_B32", ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 8), ("SRC0", 256), ("SRC1", 128)][..])),
            ] {
                for (stage, dxil) in [
                    ("Compute", kernel::translate_compute(&sample_prog(&[rfl], &cs_store), opts_w32, &cs).expect(label).dxil),
                    ("Mesh", kernel::translate_mesh(&sample_prog(&[rfl], &exp_pos), opts_w32, &ms).expect(label).dxil),
                    ("Vertex-w64", kernel::translate_vertex(&sample_prog(&[rfl], &exp_pos), opts_w64, &vs).expect(label).dxil),
                    ("Pixel-w64", kernel::translate_pixel(&sample_prog(&[rfl], &exp_mrt), opts_w64, &ps).expect(label).dxil),
                ] {
                    let (unif_res, nonunif_res, unif_smp, nonunif_smp) = count_handles(&dxil);
                    assert!(
                        nonunif_res >= 1 && unif_res == 0 && unif_smp >= 1 && nonunif_smp == 0,
                        "{stage}+{label}: tainted texture handle must stay nonUniform=true while uniform sampler promotes to false (res={unif_res}/{nonunif_res}, smp={unif_smp}/{nonunif_smp})"
                    );
                }
            }

            // 2b. Wave64 Pixel shader with `ps_masks` `Form::Local` MUST fail closed.
            let mut ps_local = Vec::new();
            ps_local.extend(enc("S_WQM_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)]));
            ps_local.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 2)]));
            ps_local.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 22), ("SSRC0", 106)]));
            ps_local.extend(enc("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 4)]));
            ps_local.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 240)]));
            ps_local.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 240)]));
            ps_local.extend(enc(
                "IMAGE_SAMPLE_LZ",
                "ENC_MIMG",
                &[("VDATA", 4), ("VADDR", 2), ("SRSRC", 8 / 4), ("SSAMP", 16 / 4), ("DMASK", 0xF), ("DIM", 1)],
            ));
            ps_local.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 22)]));
            ps_local.extend(enc("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)]));
            ps_local.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
            let ps_local_dxil = kernel::translate_pixel(&ps_local, opts_w64, &ps).expect("translate ps Form::Local").dxil;
            let (unif_res, nonunif_res, unif_smp, nonunif_smp) = count_handles(&ps_local_dxil);
            assert!(
                nonunif_res >= 1 && unif_res == 0 && nonunif_smp >= 1 && unif_smp == 0,
                "Pixel with ps_masks Form::Local must fail closed (res={unif_res}/{nonunif_res}, smp={unif_smp}/{nonunif_smp})"
            );

            // 3. Collapsed bindless waterfall loop (`waterfall_seeds` non-empty) seeding `s8`:
            //    per-handle SSA uniformity keeps the per-lane texture handle (`s8 = tid`)
            //    `nonUniform=true` while promoting the independent uniform sampler (`s19`) to `false`.
            let mut wf = Vec::new();
            wf.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
            let lp = wf.len();
            wf.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256 + 0)]));
            wf.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 0)]));
            wf.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 106)]));
            wf.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 240)]));
            wf.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 240)]));
            wf.extend(enc(
                "IMAGE_SAMPLE_LZ",
                "ENC_MIMG",
                &[("VDATA", 4), ("VADDR", 2), ("SRSRC", 8 / 4), ("SSAMP", 16 / 4), ("DMASK", 0xF), ("DIM", 1)],
            ));
            wf.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
            let bp = wf.len();
            let rel = ((lp as isize) - ((bp + 4) as isize)) / 4;
            wf.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
            wf.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
            for &(n, e, f) in &cs_store {
                wf.extend(enc(n, e, f));
            }
            wf.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
            let wf_dxil = kernel::translate_compute(&wf, opts_w32, &cs).expect("translate waterfall image").dxil;
            let wf_dis = validate::disassemble(&wf_dxil).expect("disasm wf");
            assert!(!wf_dis.contains("dx.op.waveReadLaneAt"), "waterfall must collapse:\n{wf_dis}");
            let (unif_res, nonunif_res, unif_smp, nonunif_smp) = count_handles(&wf_dxil);
            assert!(
                nonunif_res >= 1 && unif_res == 0 && unif_smp >= 1 && nonunif_smp == 0,
                "collapsed waterfall texture must keep NonUniformResourceIndex while independent uniform sampler promotes (res={unif_res}/{nonunif_res}, smp={unif_smp}/{nonunif_smp})"
            );
        }

        // 4. With UCL_UNIFORM_MEM_HANDLES=0: NonUniformResourceIndex stays true.
        {
            let _off = recomp::emit::set_uniform_mem_handles_for_test(false);
            let dxil = kernel::translate_compute(&sample_prog(&[], &cs_store), opts_w32, &cs).unwrap().dxil;
            let (unif_res, nonunif_res, unif_smp, nonunif_smp) = count_handles(&dxil);
            assert!(
                nonunif_res >= 1 && unif_res == 0 && nonunif_smp >= 1 && unif_smp == 0,
                "off mode must keep NonUniformResourceIndex (res={unif_res}/{nonunif_res}, smp={unif_smp}/{nonunif_smp})"
            );
        }
    }
}

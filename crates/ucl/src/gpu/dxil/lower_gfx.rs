//! Vertex and pixel shader entries for the direct translator (the recompiler's
//! `Mode::Vertex` / `Mode::Pixel`, `recomp/emit.rs` `finish` / `export_graphics`
//! / `interp`): signatures declared exactly as the HLSL entry structs declare
//! them (so they pack and link alike, also against an HLSL-path partner stage),
//! initial VGPRs from the inputs, exports into output temporaries stored once
//! at the end (unwritten components are 0, as `(UclOut)0`), `v_interp_*` as
//! the PC rasteriser's interpolated inputs, and the PS `discard` of lanes
//! without a DONE export.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use super::graphics::{CompType as GCt, GraphicsIo, Interp, SemKind, Sig, SigElement as GSig};
use super::lower::{err, LResult, Lw};
use super::lower_direct_mesh::{extract_compact_link, DmCompactLink, DmPsChannelSrc};
use super::module::{CastOp, Pred, Value};
use crate::gpu::dxbc::SigElement;
use crate::gpu::rdna2::{self, Decoded};
use crate::gpu::recomp::{
    elements_at, output_comp_count, output_comp_start, output_param, pos_clip_exports, ps_attribute_slot,
    ps_input_vgpr, ps_interp_f16_target, ps_mov_is_fp16, ps_slot_attribute, ranked, ParamPacking, PsInterface,
    VsInterface,
};

/// An output element: its signature handle, components and the temporaries holding them.
pub struct GfxOut {
    pub sig: Sig,
    pub comps: u8,
    pub float: bool,
    pub vars: Vec<u32>,
}

pub struct GfxCtx {
    pub io: GraphicsIo,
    pub vs: Option<VsInterface>,
    pub ps: Option<PsInterface>,
    /// VS: SV_Position, then the params `p<k>` (`ranked(outputs, true)`), then optional layer / viewport (`exp pos1`)
    pub pos: Option<GfxOut>,
    pub params: Vec<GfxOut>,
    pub layer: Option<GfxOut>,
    pub viewport: Option<GfxOut>,
    /// VS: starting `exp posN` target (`13`/`14`) for clip/cull vectors (`pos_clip_base`)
    pub pos_clip_base: Option<u64>,
    /// PS: SV_Position input signature (used by quad sample mask discard in `finish_gfx`),
    /// the inputs `a<k>` (`ranked(inputs, false)`), SV_Target<i> by index, depth, coverage
    pub ps_pos: Option<Sig>,
    pub ps_in: Vec<(Sig, u32)>,
    /// Optional fallback `DmCompactLink` (`UCL_DIRECT_MESH_COMPACT_LINK=1`) remapping PS
    /// `v_interp_*` reads from dense packed `TEXCOORD` rows in `compact_sigs`.
    pub compact_link: Option<Arc<DmCompactLink>>,
    pub compact_sigs: Vec<Sig>,
    pub targets: BTreeMap<u32, (GfxOut, u32)>,
    /// PS: mapping from RDNA2 `exp mrt<k>` target index to declared OSG1 `SV_Target<j>` index
    pub ps_mrt_map: [Option<u32>; 8],
    pub depth: Option<GfxOut>,
    pub coverage: Option<GfxOut>,
    /// PS: DONE=1 / VM=1 export tracking (`live_vm_var` wins whenever any VM=1 export exists)
    pub ps_done: bool,
    pub ps_vm: bool,
    pub live_var: u32,
    pub live_vm_var: u32,
    /// PS: emit console `#142 SetQuadSampleMaskX` check (`io[122..=123]` + `SV_Position.xy` +
    /// `@dx.op.discard` / `SV_Coverage` AND). Default `false` preserves 100% hardware Early-Z on
    /// full-mask (`u64::MAX`) opaque draws.
    pub quad_sample_mask: bool,
}

fn gct(component_type: u32) -> GCt {
    match component_type {
        1 | 4 => GCt::U32,
        2 | 5 => GCt::I32,
        _ => GCt::F32,
    }
}

/// Components of an output element: clip / cull distances by their mask, the rest 4.
fn out_comps(e: &SigElement) -> u8 {
    output_comp_count(e) as u8
}

impl Lw {
    fn gfx(&mut self) -> &mut GfxCtx {
        self.gfx.as_mut().expect("graphics entry")
    }

    fn out_vars(&mut self, n: u8) -> Vec<u32> {
        let z = self.c(0);
        (0..n)
            .map(|_| {
                let t = self.tmp_var();
                self.wr(t, z);
                t
            })
            .collect()
    }

    /// Lane setup of the graphics stages (the HLSL VS / PS entry's): a wave64 program
    /// uses the hardware lane; a wave32 program in 64-lane hardware runs each half as
    /// its own wave (`ucl_w32`, `ucl_half`).
    pub fn setup_lanes_gfx(&mut self) {
        let hw = self.s.wave_lane_index();
        if self.wave64 {
            self.lane = hw;
        } else {
            let n = self.s.wave_lane_count();
            let w32 = self.cmpc(Pred::UGt, n, 32);
            let h = self.lshrc(hw, 5);
            let z = self.c(0);
            let half = self.sel(w32, h, z);
            let hnz = self.nz(half);
            self.gfx_half = Some(hnz);
            self.lane = self.andc(hw, 31);
        }
        let lane = self.lane;
        self.lane31 = self.andc(lane, 31);
        // a bit test, not `lane >= 32`: NVIDIA's compiler loses the compare in a pixel shader that
        // uses it again after a region with control flow, and takes the (empty) upper mask word
        let hi = self.andc(lane, 32);
        self.upper = self.nz(hi);
        self.half = self.lshrc(lane, 5);
    }

    /// VS entry: signatures, initial registers (`pos_clip_base`: starting `exp posN` target for
    /// clip/cull vectors computed by `recomp::pos_clip_base`).
    pub fn setup_vertex(&mut self, vs: &VsInterface, used_vgprs: &std::collections::BTreeSet<u64>, pos_clip_base: Option<u64>) {
        let mut io = GraphicsIo::new(super::container::Stage::Vertex);
        let inputs: Vec<SigElement> = vs.inputs.iter().filter(|e| e.system_value == 0 && !e.name.starts_with("SV_")).cloned().collect();
        let mut attr: HashMap<u32, Sig> = HashMap::new();
        for e in &inputs {
            let s = io.input(GSig::user(&e.name, e.index, gct(e.component_type), 4));
            attr.insert(e.register, s);
        }
        let vid = io.input(GSig::new("SV_VertexID", 0, SemKind::VertexId, GCt::U32, 1));
        let iid = io.input(GSig::new("SV_InstanceID", 0, SemKind::InstanceId, GCt::U32, 1));
        let pos_sig = io.output(GSig::new("SV_Position", 0, SemKind::Position, GCt::F32, 4));
        let mut outs = Vec::new();
        for e in ranked(&vs.outputs, true) {
            let n = out_comps(e);
            let kind = match e.system_value {
                2 => SemKind::ClipDistance,
                3 => SemKind::CullDistance,
                _ => SemKind::Arbitrary,
            };
            let s = io.output(GSig::new(&e.name, e.index, kind, gct(e.component_type), n));
            outs.push((s, n, !matches!(e.component_type, 1 | 2 | 4 | 5)));
        }
        // layer / viewport come after params (`emit::gfx::out_struct`) so param packing matches
        let layer_sig = vs
            .outputs
            .iter()
            .any(|e| e.system_value == 4)
            .then(|| io.output(GSig::new("SV_RenderTargetArrayIndex", 0, SemKind::RenderTargetArrayIndex, GCt::U32, 1)));
        let viewport_sig = vs
            .outputs
            .iter()
            .any(|e| e.system_value == 5)
            .then(|| io.output(GSig::new("SV_ViewportArrayIndex", 0, SemKind::ViewportArrayIndex, GCt::U32, 1)));
        // initial VGPRs: v0 = vertex id, v3 = instance id, the fetch shader's attribute VGPRs
        let mut vgpr = HashMap::new();
        let vidv = io.load_input(&mut self.s, vid, 0, 0);
        let iidv = io.load_input(&mut self.s, iid, 0, 0);
        for &v in used_vgprs {
            let sv_at = vs.inputs.iter().find(|e| matches!(e.system_value, 6 | 8) && vs.input_vgpr(e.register) == Some(v));
            let val = if v == 0 {
                Some(vidv)
            } else if v == 3 {
                Some(iidv)
            } else if let Some(e) = sv_at {
                Some(if e.system_value == 6 { vidv } else { iidv })
            } else {
                inputs.iter().find_map(|e| {
                    vs.input_vgpr(e.register).filter(|&b| v >= b && v < b + 4).map(|b| (attr[&e.register], (v - b) as u8))
                }).map(|(s, c)| {
                    let x = io.load_input(&mut self.s, s, 0, c);
                    let i32 = self.s.m.i32();
                    self.s.m.bitcast(x, i32)
                })
            };
            if let Some(x) = val {
                vgpr.insert(v as u32, x);
            }
        }
        self.gfx_common_init(vgpr);
        let pos = GfxOut { sig: pos_sig, comps: 4, float: true, vars: self.out_vars(4) };
        let params = outs.into_iter().map(|(sig, n, float)| GfxOut { sig, comps: n, float, vars: self.out_vars(n) }).collect();
        let layer = layer_sig.map(|sig| GfxOut { sig, comps: 1, float: false, vars: self.out_vars(1) });
        let viewport = viewport_sig.map(|sig| GfxOut { sig, comps: 1, float: false, vars: self.out_vars(1) });
        self.gfx = Some(GfxCtx {
            io,
            vs: Some(vs.clone()),
            ps: None,
            pos: Some(pos),
            params,
            layer,
            viewport,
            pos_clip_base,
            ps_pos: None,
            ps_in: Vec::new(),
            compact_link: None,
            compact_sigs: Vec::new(),
            targets: BTreeMap::new(),
            ps_mrt_map: [None; 8],
            depth: None,
            coverage: None,
            ps_done: false,
            ps_vm: false,
            live_var: 0,
            live_vm_var: 0,
            quad_sample_mask: false,
        });
    }

    /// PS entry: signatures, initial registers (`modes`: the interpolation of each
    /// attribute from the I/J pair its `v_interp` uses, `emit::ps_attr_modes`;
    /// `ps_mrt_map`: compact `exp mrt<k>` to declared `SV_Target<j>` map;
    /// `writes_coverage`: an `exp mrtz` enables channel 2 so `SV_Coverage` is written;
    /// `quad_sample_mask`: emit `#142 SetQuadSampleMaskX` check in `finish_gfx`).
    pub fn setup_pixel(
        &mut self,
        ps: &PsInterface,
        modes: &BTreeMap<u32, String>,
        ps_mrt_map: [Option<u32>; 8],
        writes_coverage: bool,
        quad_sample_mask: bool,
    ) {
        let (clean_inputs, compact_link) = extract_compact_link(&ps.inputs);
        let clean_ps = PsInterface { inputs: clean_inputs.to_vec(), ..ps.clone() };
        let ps = &clean_ps;
        let mut io = GraphicsIo::new(super::container::Stage::Pixel);
        let conservative = ps.outputs.iter().any(|e| matches!(e.system_value, 67 | 68));
        let mut pos_e = GSig::new("SV_Position", 0, SemKind::Position, GCt::F32, 4);
        if conservative {
            pos_e = pos_e.interp(Interp::LinearNoperspectiveCentroid);
        }
        let pos = io.input(pos_e);
        let mut ps_in = Vec::new();
        let mut compact_sigs = Vec::new();
        if let Some(link) = compact_link.as_deref() {
            if link.rows.iter().any(|r| r.ct == GCt::F16) {
                self.s.require(super::shader::Feature::NativeLowPrecision);
            }
            for row in &link.rows {
                let s = io.input(GSig::user("TEXCOORD", row.index, row.ct, row.cols).interp(row.interp));
                compact_sigs.push(s);
            }
        } else {
            for (k, e) in ranked(&ps.inputs, false).iter().enumerate() {
                let attr = ps_slot_attribute(ps, k);
                let attr_info = attr.and_then(|a| ps.attrs.as_deref()?.get(a).copied());
                let m = attr.and_then(|a| modes.get(&(a as u32))).cloned().unwrap_or_default();
                if !matches!(e.component_type, 1..=6) {
                    crate::xlog_info!(
                        "dxil: PS input {k} ({}) has unexpected component_type={}",
                        e.semantic(),
                        e.component_type
                    );
                }
                let float = matches!(e.component_type, 3 | 6);
                let interp = if !float || attr_info.is_some_and(|a| a.flat) {
                    Interp::Constant
                } else {
                    match m.as_str() {
                        "sample" => Interp::LinearSample,
                        "centroid" => Interp::LinearCentroid,
                        "noperspective" => Interp::LinearNoperspective,
                        "noperspective centroid" => Interp::LinearNoperspectiveCentroid,
                        "noperspective sample" => Interp::LinearNoperspectiveSample,
                        "nointerpolation" => Interp::Constant,
                        _ => Interp::Linear,
                    }
                };
                let s = io.input(GSig::user(&e.name, e.index, gct(e.component_type), 4).interp(interp));
                ps_in.push((s, e.component_type));
            }
        }
        // DXIL wants SV_IsFrontFace as uint (`bool` in HLSL becomes uint 0 / 0xFFFFFFFF)
        let ff = (ps.input_ena >> 12 & 1 == 1).then(|| io.input(GSig::new("SV_IsFrontFace", 0, SemKind::IsFrontFace, GCt::U32, 1).interp(Interp::Constant)));
        // ancillary VGPR bits [11:8] carry SV_SampleIndex (only declare when the console signature has it,
        // because SV_SampleIndex forces per-sample PS execution)
        let si = (ps.input_ena >> 13 & 1 == 1 && ps.inputs.iter().any(|e| e.system_value == 10))
            .then(|| io.input(GSig::new("SV_SampleIndex", 0, SemKind::SampleIndex, GCt::U32, 1)));
        let mut targets = BTreeMap::new();
        let mut depth = None;
        let mut coverage = None;
        let mut any = false;
        for e in &ps.outputs {
            match e.system_value {
                64 => {
                    let s = io.output(GSig::new("SV_Target", e.index, SemKind::Target, gct(e.component_type), 4));
                    targets.insert(e.index, (GfxOut { sig: s, comps: 4, float: !matches!(e.component_type, 1 | 2 | 4 | 5), vars: Vec::new() }, e.component_type));
                    any = true;
                }
                65 | 67 | 68 => {
                    let kind = match e.system_value {
                        65 => SemKind::Depth,
                        67 => SemKind::DepthGreaterEqual,
                        _ => SemKind::DepthLessEqual,
                    };
                    let s = io.output(GSig::new(match kind {
                        SemKind::Depth => "SV_Depth",
                        SemKind::DepthGreaterEqual => "SV_DepthGreaterEqual",
                        _ => "SV_DepthLessEqual",
                    }, 0, kind, GCt::F32, 1));
                    depth = Some(GfxOut { sig: s, comps: 1, float: true, vars: Vec::new() });
                    any = true;
                }
                66 if writes_coverage => {
                    let s = io.output(GSig::new("SV_Coverage", 0, SemKind::Coverage, GCt::U32, 1));
                    coverage = Some(GfxOut { sig: s, comps: 1, float: false, vars: Vec::new() });
                    any = true;
                }
                _ => {}
            }
        }
        if !any {
            let s = io.output(GSig::new("SV_Target", 7, SemKind::Target, GCt::F32, 4));
            targets.insert(7, (GfxOut { sig: s, comps: 4, float: true, vars: Vec::new() }, 3));
        }
        // initial VGPRs: the system values SPI_PS_INPUT_ENA enables
        let mut vgpr = HashMap::new();
        let sys = |bit: u32| ps_input_vgpr(ps.input_ena, bit);
        for (bit, c) in [(8u32, 0u8), (9, 1), (10, 2), (11, 3)] {
            if let Some(v) = sys(bit) {
                let x = io.load_input(&mut self.s, pos, 0, c);
                let i32 = self.s.m.i32();
                vgpr.insert(v as u32, self.s.m.bitcast(x, i32));
            }
        }
        if let (Some(v), Some(ff)) = (sys(12), ff) {
            let x = io.load_input(&mut self.s, ff, 0, 0);
            let b = self.nz(x);
            let one = self.c(1);
            let z = self.c(0);
            vgpr.insert(v as u32, self.sel(b, one, z));
        }
        if let (Some(v), Some(si)) = (sys(13), si) {
            let x = io.load_input(&mut self.s, si, 0, 0);
            let m = self.andc(x, 0xF);
            let shifted = self.shlc(m, 8);
            vgpr.insert(v as u32, shifted);
        }
        if let Some(v) = sys(14) {
            vgpr.insert(v as u32, io.coverage(&mut self.s));
        }
        if let Some(v) = sys(15) {
            // POS_FIXED_PT: integer pixel x in [15:0], y in [31:16]
            let px = io.load_input(&mut self.s, pos, 0, 0);
            let py = io.load_input(&mut self.s, pos, 0, 1);
            let ux = self.ftoui(px);
            let uy = self.ftoui(py);
            let lo = self.andc(ux, 0xFFFF);
            let hi = self.shlc(uy, 16);
            vgpr.insert(v as u32, self.or(lo, hi));
        }
        self.gfx_common_init(vgpr);
        for (o, _) in targets.values_mut() {
            o.vars = self.out_vars(4);
        }
        if let Some(d) = depth.as_mut() {
            d.vars = self.out_vars(1);
        }
        if let Some(cov) = coverage.as_mut() {
            let t = self.tmp_var();
            let full = self.c(0xFFFF_FFFF);
            self.wr(t, full);
            cov.vars = vec![t];
        }
        let live_var = self.tmp_var();
        let live_vm_var = self.tmp_var();
        let f = self.c(0);
        self.wr(live_var, f);
        self.wr(live_vm_var, f);
        self.gfx = Some(GfxCtx {
            io,
            vs: None,
            ps: Some(ps.clone()),
            pos: None,
            params: Vec::new(),
            layer: None,
            viewport: None,
            pos_clip_base: None,
            ps_pos: Some(pos),
            ps_in,
            compact_link,
            compact_sigs,
            targets,
            ps_mrt_map,
            depth,
            coverage,
            ps_done: false,
            ps_vm: false,
            live_var,
            live_vm_var,
            quad_sample_mask,
        });
    }

    /// SGPRs from `io`, SCC 0, EXEC = `ballot(true)`.
    fn gfx_common_init(&mut self, vgpr: HashMap<u32, Value>) {
        let zero = self.c(0);
        let mut sgpr = HashMap::new();
        sgpr.insert(super::lower::VAR_SCC, zero);
        let t = self.s.m.i1c(true);
        let (lo, hi) = self.ballot(t);
        sgpr.insert(126, lo);
        sgpr.insert(127, hi);
        self.init.compute = Some(super::lower::ComputeInit { sgpr, vgpr, zero });
    }

    /// The end of a graphics stage: the PS discard (including console `#142` quad sample mask),
    /// then every output component.
    pub fn finish_gfx(&mut self) {
        let mut g = self.gfx.take().expect("graphics entry");
        let mut dead: Option<Value> = if g.ps_vm || g.ps_done {
            let live = self.rd(if g.ps_vm { g.live_vm_var } else { g.live_var });
            Some(self.cmpc(Pred::Eq, live, 0))
        } else {
            None
        };
        if g.quad_sample_mask {
            if let (Some(_), Some(pos_sig)) = (&g.ps, g.ps_pos) {
                if let Some(io) = self.init.io {
                    let cur = self.cur();
                    let entry = self.init.entry;
                    let byte_off = (crate::gpu::recomp::IO_QUAD_SAMPLE_MASK_LO as u32) * 4;
                    let inv = if cur == entry {
                        let off = self.init.io_offset_in_entry(&mut self.s, byte_off);
                        self.s.raw_load(io, off, 0x3)
                    } else {
                        let prev = self.s.m.set_insert_before_term(true);
                        self.s.m.set_block(entry);
                        let off = self.init.io_offset_in_entry(&mut self.s, byte_off);
                        let inv = self.s.raw_load(io, off, 0x3);
                        self.s.m.set_block(cur);
                        self.s.m.set_insert_before_term(prev);
                        inv
                    };
                    let (inv_lo, inv_hi) = (inv[0], inv[1]);
                    let px_f = g.io.load_input(&mut self.s, pos_sig, 0, 0);
                    let py_f = g.io.load_input(&mut self.s, pos_sig, 0, 1);
                    let px = self.ftosi(px_f);
                    let py = self.ftosi(py_f);
                    let py_odd = self.andc(py, 1);
                    let py_is_odd = self.nz(py_odd);
                    let inv_w = self.sel(py_is_odd, inv_hi, inv_lo);
                    let px_odd = self.andc(px, 1);
                    let shift = self.shlc(px_odd, 4);
                    let mask_w = self.not(inv_w);
                    let shifted = self.lshr(mask_w, shift);
                    let mask16 = self.andc(shifted, 0xFFFF);
                    let quad_dead = self.cmpc(Pred::Eq, mask16, 0);
                    dead = Some(match dead {
                        Some(d) => self.lor(d, quad_dead),
                        None => quad_dead,
                    });
                    if let Some(cov) = g.coverage.as_ref() {
                        let cov_var = cov.vars[0];
                        let old_cov = self.rd(cov_var);
                        let masked_cov = self.and(old_cov, mask16);
                        self.wr(cov_var, masked_cov);
                    }
                }
            }
        }
        // Skip emitting a dead `dx.op.discard(82, i1 false)` so opaque full-mask pixel shaders
        // preserve 100% hardware Early-Z / Early Depth Write.
        if let Some(d) = dead {
            if self.s.m.const_u64(d) != Some(0) {
                g.io.discard(&mut self.s, d);
            }
        }
        let mut all: Vec<&GfxOut> = Vec::new();
        all.extend(g.pos.iter());
        all.extend(g.params.iter());
        all.extend(g.layer.iter());
        all.extend(g.viewport.iter());
        all.extend(g.targets.values().map(|(o, _)| o));
        all.extend(g.depth.iter());
        all.extend(g.coverage.iter());
        let stores: Vec<(Sig, u8, bool, u32)> = all.iter().flat_map(|o| o.vars.iter().enumerate().map(move |(c, &v)| (o.sig, c as u8, o.float, v))).collect();
        for (sig, c, float, var) in stores {
            let v = self.rd(var);
            let v = if float { self.f(v) } else { v };
            g.io.store_output(&mut self.s, sig, 0, c, v);
        }
        self.gfx = Some(g);
    }

    /// `out[c] = v` in active lanes.
    fn set_out(&mut self, var: u32, v: Value) {
        let a = self.act();
        let old = self.rd(var);
        let n = self.sel(a, v, old);
        self.wr(var, n);
    }

    /// Graphics exports (`export_graphics`).
    pub fn export_gfx(&mut self, d: &Decoded, en: u64, tgt: u64, compr: bool, srcs: &[Value]) -> LResult<()> {
        let done = Self::fv(d, "DONE") == 1;
        let vm = Self::fv(d, "VM") == 1;
        let enabled = |c: usize| if compr { en >> (c / 2 * 2) & 3 != 0 } else { en >> c & 1 == 1 };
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
        let pixel = self.gfx().ps.is_some();
        if !pixel {
            match tgt {
                12 => {
                    let vars = self.gfx().pos.as_ref().expect("pos").vars.clone();
                    for (c, &var) in vars.iter().enumerate() {
                        if enabled(c) {
                            let v = comp(self, c);
                            self.set_out(var, v);
                        }
                    }
                }
                13..=15 => {
                    // `exp pos1` carries the misc vector (layer in z[10:0], viewport in z[19:16])
                    // when layer/viewport is declared; otherwise clip/cull vectors occupy `pos1..pos2`
                    // (or `pos2..pos3` after the misc vector).
                    let layer_var = self.gfx().layer.as_ref().map(|o| o.vars[0]);
                    let vp_var = self.gfx().viewport.as_ref().map(|o| o.vars[0]);
                    if tgt == 13 && (layer_var.is_some() || vp_var.is_some()) {
                        if enabled(2) {
                            let z = comp(self, 2);
                            if let Some(var) = layer_var {
                                let v = self.andc(z, 0x7FF);
                                self.set_out(var, v);
                            }
                            if let Some(var) = vp_var {
                                let s = self.lshrc(z, 16);
                                let v = self.andc(s, 0xF);
                                self.set_out(var, v);
                            }
                        }
                    } else {
                        let (outputs, clip_base) = {
                            let g = self.gfx();
                            (g.vs.as_ref().expect("vs").outputs.clone(), g.pos_clip_base)
                        };
                        for (j, comp_idx, chan) in pos_clip_exports(&outputs, clip_base, tgt) {
                            if enabled(chan) {
                                let var = self.gfx().params[j].vars[comp_idx];
                                let v = comp(self, chan);
                                self.set_out(var, v);
                            }
                        }
                    }
                }
                32..=63 => {
                    let vs = self.gfx().vs.clone().expect("vs");
                    let k = (tgt - 32) as usize;
                    let params = ranked(&vs.outputs, true);
                    let Some(param) = output_param(&vs.outputs, vs.params.as_deref(), k) else {
                        return Ok(());
                    };
                    match param.packing {
                        ParamPacking::PackedF16 => {
                            for (reg, dword_base) in
                                std::iter::once((param.register, 0usize)).chain(param.hi_register.map(|hi| (hi, 2usize)))
                            {
                                for j in elements_at(&vs.outputs, true, reg) {
                                    let start = output_comp_start(params[j]);
                                    let (vars, n) = {
                                        let o = &self.gfx().params[j];
                                        (o.vars.clone(), o.comps as usize)
                                    };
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
                                        self.set_out(vars[comp_idx], v);
                                    }
                                }
                            }
                        }
                        ParamPacking::UnpackedF16 => {
                            for j in elements_at(&vs.outputs, true, param.register) {
                                let start = output_comp_start(params[j]);
                                let (vars, n) = {
                                    let o = &self.gfx().params[j];
                                    (o.vars.clone(), o.comps as usize)
                                };
                                for comp_idx in 0..n {
                                    let chan = start + comp_idx;
                                    if chan < 4 && enabled(chan) {
                                        let raw = comp(self, chan);
                                        let raw16 = self.andc(raw, 0xFFFF);
                                        let f = self.s.f16_to_f32(raw16);
                                        let v = self.bits(f);
                                        self.set_out(vars[comp_idx], v);
                                    }
                                }
                            }
                        }
                        ParamPacking::Raw32 => {
                            for j in elements_at(&vs.outputs, true, param.register) {
                                let ct = params[j].component_type;
                                let start = output_comp_start(params[j]);
                                let (vars, n) = {
                                    let o = &self.gfx().params[j];
                                    (o.vars.clone(), o.comps as usize)
                                };
                                for comp_idx in 0..n {
                                    let chan = start + comp_idx;
                                    if chan < 4 && enabled(chan) {
                                        let raw = comp(self, chan);
                                        let v = match (ct, compr) {
                                            (3 | 6, true) => {
                                                let f = self.s.f16_to_f32(raw);
                                                self.bits(f)
                                            }
                                            (2 | 5, true) => self.sx16(raw),
                                            _ => raw,
                                        };
                                        self.set_out(vars[comp_idx], v);
                                    }
                                }
                            }
                        }
                    }
                }
                _ => return err(d, "export target"),
            }
            return Ok(());
        }
        match tgt {
            0..=7 => {
                let sv_target = self.gfx().ps_mrt_map[tgt as usize];
                let t = sv_target.and_then(|idx| self.gfx().targets.get(&idx)).map(|(o, ct)| (o.vars.clone(), *ct));
                if let Some((vars, ct)) = t {
                    for (c, &var) in vars.iter().enumerate() {
                        if !enabled(c) {
                            continue;
                        }
                        let raw = comp(self, c);
                        let v = match (ct, compr) {
                            (3 | 6, true) => {
                                let f = self.s.f16_to_f32(raw);
                                self.bits(f)
                            }
                            (2 | 5, true) => self.sx16(raw),
                            _ => raw,
                        };
                        self.set_out(var, v);
                    }
                }
            }
            8 => {
                let dv = self.gfx().depth.as_ref().map(|o| o.vars[0]);
                if let (true, Some(var)) = (en & 1 == 1, dv) {
                    self.set_out(var, srcs[0]);
                }
                // sample mask: z of uncompressed mrtz, VSRC1[15:0] of compressed mrtz
                let cv = self.gfx().coverage.as_ref().map(|o| o.vars[0]);
                if let (true, Some(var)) = (enabled(2), cv) {
                    let v = comp(self, 2);
                    self.set_out(var, v);
                }
            }
            9 => {}
            _ => return err(d, "export target"),
        }
        if vm {
            self.gfx().ps_vm = true;
            let lv = self.gfx().live_vm_var;
            let a = self.act();
            let (one, z) = (self.c(1), self.c(0));
            let v = self.sel(a, one, z);
            self.wr(lv, v);
        }
        if done {
            self.gfx().ps_done = true;
            let lv = self.gfx().live_var;
            let one = self.c(1);
            self.set_out(lv, one);
        }
        Ok(())
    }

    /// `v_interp_*`: the attribute comes interpolated from the PC rasteriser.
    pub fn interp_gfx(&mut self, d: &Decoded, name: &str) -> LResult<()> {
        let Some(ps) = self.gfx.as_ref().and_then(|g| g.ps.clone()) else { return err(d, "interpolation outside PS") };
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let (vdst, ij, attr, chan, high) = if d.enc.name == "ENC_VINTRP" {
            (f("VDST"), f("VSRC"), f("ATTR"), f("ATTRCHAN"), 0)
        } else {
            let s0 = f("SRC0");
            let s1 = f("SRC1");
            (f("VDST"), if s1 >= 256 { s1 - 256 } else { s1 }, s0 & 0x3F, (s0 >> 6) & 3, (s0 >> 8) & 1)
        };
        let dst = super::lower::Dst::V(vdst);
        if matches!(name, "v_interp_p1ll_f16" | "v_interp_p1lv_f16") {
            // Hardware writes a 32-bit f32 intermediate into `vdst`, overwriting its upper 16
            // bits before `v_interp_p2_f16` performs a 16-bit partial write. Clear `vdst` before
            // input lookup (p1ll/p1lv never load an input) so stale upper bits cannot survive.
            let z = self.c(0);
            self.write32(&dst, z);
            return Ok(());
        }
        let (slot, comp) = if name == "v_interp_p2_f16" {
            if let Some(target) = ps_interp_f16_target(&ps, attr as usize, chan as usize, high as usize) {
                target
            } else if let Some(slot) = ps_attribute_slot(&ps, attr as usize, chan as usize) {
                use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
                static FALLBACKS: AtomicUsize = AtomicUsize::new(0);
                let n = FALLBACKS.fetch_add(1, Relaxed) + 1;
                if n <= 16 {
                    crate::xlog_warn!(
                        "dxil: {name} fell back to (slot={slot}, chan={chan}) for attr={attr} high={high} (fallback #{n})"
                    );
                }
                (slot, chan as usize)
            } else {
                return err(d, "attribute outside ISG1");
            }
        } else {
            let Some(slot) = ps_attribute_slot(&ps, attr as usize, chan as usize) else {
                return err(d, "attribute outside ISG1");
            };
            (slot, chan as usize)
        };
        if let Some(link) = self.gfx.as_ref().and_then(|g| g.compact_link.clone()) {
            if name == "v_interp_p1_f32" {
                return Ok(());
            }
            if name == "v_interp_mov_f32" && ij != 2 {
                return err(d, "v_interp_mov p10/p20");
            }
            if !matches!(name, "v_interp_p2_f32" | "v_interp_mov_f32" | "v_interp_p2_f16") {
                return err(d, "interpolation");
            }
            let merge_f16 = |lw: &mut Lw, h: Value| {
                let cur = lw.vreg(vdst);
                let hi = rdna2::field_value(d.enc, &d.words, "OP_SEL").unwrap_or(0) >> 3 & 1 == 1;
                let v = if hi {
                    let l = lw.andc(cur, 0xFFFF);
                    let hs = lw.shlc(h, 16);
                    lw.or(l, hs)
                } else {
                    let hh = lw.andc(cur, 0xFFFF_0000);
                    lw.or(hh, h)
                };
                lw.write32(&dst, v);
            };
            let src = link.ps_map.get(&(slot, comp)).copied().unwrap_or(DmPsChannelSrc::ConstZero);
            match src {
                DmPsChannelSrc::ConstZero => match name {
                    "v_interp_p2_f32" | "v_interp_mov_f32" => {
                        let z = self.c(0);
                        self.write32(&dst, z);
                    }
                    "v_interp_p2_f16" => {
                        let z = self.c(0);
                        merge_f16(self, z);
                    }
                    _ => unreachable!(),
                },
                DmPsChannelSrc::PackedF16 { row_idx, col, hi_half } => {
                    let w = {
                        let g = self.gfx.as_mut().expect("gfx");
                        let sig = g.compact_sigs[row_idx];
                        g.io.load_input(&mut self.s, sig, 0, col)
                    };
                    let h = if hi_half { self.lshrc(w, 16) } else { self.andc(w, 0xFFFF) };
                    match name {
                        "v_interp_mov_f32" => self.write32(&dst, h),
                        "v_interp_p2_f16" => merge_f16(self, h),
                        "v_interp_p2_f32" => {
                            let f = self.s.f16_to_f32(h);
                            let v = self.bits(f);
                            self.write32(&dst, v);
                        }
                        _ => unreachable!(),
                    }
                }
                DmPsChannelSrc::Direct { row_idx, col, orig_ct, row_ct } => {
                    let x = {
                        let g = self.gfx.as_mut().expect("gfx");
                        let sig = g.compact_sigs[row_idx];
                        g.io.load_input(&mut self.s, sig, 0, col)
                    };
                    let as_f32_direct = |lw: &mut Lw, v: Value| -> Value {
                        match row_ct {
                            GCt::F32 => v,
                            GCt::F16 => {
                                let f32_ty = lw.s.m.f32();
                                lw.s.m.cast(CastOp::FPExt, v, f32_ty)
                            }
                            _ => {
                                let f32_ty = lw.s.m.f32();
                                match orig_ct {
                                    1 | 4 => lw.s.m.cast(CastOp::UIToFP, v, f32_ty),
                                    2 | 5 => lw.s.m.cast(CastOp::SIToFP, v, f32_ty),
                                    _ => lw.f(v),
                                }
                            }
                        }
                    };
                    match name {
                        "v_interp_p2_f32" => {
                            let xf = as_f32_direct(self, x);
                            let v = self.bits(xf);
                            self.write32(&dst, v);
                        }
                        "v_interp_mov_f32" => {
                            let v = if ps_mov_is_fp16(&ps, attr as usize, slot) {
                                if row_ct == GCt::F16 {
                                    let i16_ty = self.s.m.int(16);
                                    let b16 = self.s.m.bitcast(x, i16_ty);
                                    let i32_ty = self.s.m.i32();
                                    self.s.m.cast(CastOp::ZExt, b16, i32_ty)
                                } else {
                                    let xf = as_f32_direct(self, x);
                                    self.f32_to_f16_rne(xf)
                                }
                            } else if row_ct == GCt::F16 {
                                let xf = as_f32_direct(self, x);
                                self.bits(xf)
                            } else {
                                self.bits(x)
                            };
                            self.write32(&dst, v);
                        }
                        "v_interp_p2_f16" => {
                            let h = if row_ct == GCt::F16 {
                                let i16_ty = self.s.m.int(16);
                                let b16 = self.s.m.bitcast(x, i16_ty);
                                let i32_ty = self.s.m.i32();
                                self.s.m.cast(CastOp::ZExt, b16, i32_ty)
                            } else {
                                let xf = as_f32_direct(self, x);
                                self.to_f16(xf)
                            };
                            merge_f16(self, h);
                        }
                        _ => unreachable!(),
                    }
                }
            }
            return Ok(());
        }
        let load = |lw: &mut Lw| -> (Value, u32) {
            let g = lw.gfx.as_mut().expect("gfx");
            let (sig, ct) = g.ps_in[slot];
            (g.io.load_input(&mut lw.s, sig, 0, comp as u8), ct)
        };
        let as_f32 = |lw: &mut Lw, x: Value, ct: u32| -> Value {
            let f32 = lw.s.m.f32();
            match ct {
                1 | 4 => lw.s.m.cast(CastOp::UIToFP, x, f32),
                2 | 5 => lw.s.m.cast(CastOp::SIToFP, x, f32),
                _ => x,
            }
        };
        match name {
            "v_interp_p1_f32" => {}
            "v_interp_p2_f32" => {
                let (x, ct) = load(self);
                let xf = as_f32(self, x, ct);
                let v = self.bits(xf);
                self.write32(&dst, v);
            }
            "v_interp_mov_f32" => {
                if ij != 2 {
                    return err(d, "v_interp_mov p10/p20");
                }
                let (x, ct) = load(self);
                let v = if ps_mov_is_fp16(&ps, attr as usize, slot) {
                    let xf = as_f32(self, x, ct);
                    self.f32_to_f16_rne(xf)
                } else {
                    self.bits(x)
                };
                self.write32(&dst, v);
            }
            "v_interp_p2_f16" => {
                let (x, ct) = load(self);
                let xf = as_f32(self, x, ct);
                let h = self.to_f16(xf);
                let cur = self.vreg(vdst);
                let hi = rdna2::field_value(d.enc, &d.words, "OP_SEL").unwrap_or(0) >> 3 & 1 == 1;
                let v = if hi {
                    let l = self.andc(cur, 0xFFFF);
                    let hs = self.shlc(h, 16);
                    self.or(l, hs)
                } else {
                    let hh = self.andc(cur, 0xFFFF_0000);
                    self.or(hh, h)
                };
                self.write32(&dst, v);
            }
            _ => return err(d, "interpolation"),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-dxil")]
    use super::super::kernel::{translate_mesh, translate_pixel, translate_vertex, KernelOptions};
    use super::super::validate;
    use crate::gpu::dxbc::SigElement;
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::{
        dxc, emit, ps_input_table, runner, translate, vs_output_table, Mode, MsInterface, Options, OutputParam,
        PsInterface, VsInterface,
    };
    use windows::Win32::Graphics::Direct3D12::D3D12_CULL_MODE_NONE;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;

    fn prog(list: &[(&str, &str, &[(&str, u64)], Option<u32>)]) -> Vec<u8> {
        let mut out = Vec::new();
        for (name, enc, fields, lit) in list {
            out.extend(encode(name, enc, fields, *lit).unwrap_or_else(|e| panic!("{name}: {e}")));
        }
        out.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        out
    }

    fn sig(name: &str, index: u32, sv: u32, ct: u32, reg: u32, mask: u8) -> SigElement {
        SigElement { name: name.into(), index, system_value: sv, component_type: ct, register: reg, mask, rw_mask: mask, stream: 0 }
    }

    fn ko() -> KernelOptions {
        KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }
    }

    fn interp_ps_iface(ct: u32) -> PsInterface {
        PsInterface {
            inputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF), sig("TEXCOORD", 0, 0, ct, 1, 0xF)],
            outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
            input_ena: 0x302,
            attrs: None,
        }
    }

    #[test]
    fn ps_interp_p2_converts_int_inputs_and_mov_keeps_raw_bits() {
        const V: u64 = 256;
        let p2_f32 = prog(&[
            ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 0)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 4), ("VSRC2", 4), ("VSRC3", 4), ("DONE", 1), ("VM", 1)], None),
        ]);
        let p2_f16_lo = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 128)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", 0)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("COMPR", 1), ("VSRC0", 4), ("VSRC1", 4), ("DONE", 1), ("VM", 1)], None),
        ]);
        let p2_f16_hi = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 128)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", 8)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("COMPR", 1), ("VSRC0", 4), ("VSRC1", 4), ("DONE", 1), ("VM", 1)], None),
        ]);
        let mov_f32 = prog(&[
            ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 2), ("ATTR", 0), ("ATTRCHAN", 0)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 4), ("VSRC2", 4), ("VSRC3", 4), ("DONE", 1), ("VM", 1)], None),
        ]);
        let cases: &[(&str, &[u8], u32, Option<&str>)] = &[
            ("p2_f32 uint", &p2_f32, 1, Some("uitofp i32")),
            ("p2_f32 sint", &p2_f32, 2, Some("sitofp i32")),
            ("p2_f32 f32", &p2_f32, 3, None),
            ("p2_f16 lo uint", &p2_f16_lo, 1, Some("uitofp i32")),
            ("p2_f16 lo sint", &p2_f16_lo, 2, Some("sitofp i32")),
            ("p2_f16 hi uint", &p2_f16_hi, 1, Some("uitofp i32")),
            ("p2_f16 hi sint", &p2_f16_hi, 2, Some("sitofp i32")),
            ("p2_f16 f32", &p2_f16_lo, 3, None),
            ("mov_f32 uint", &mov_f32, 1, None),
            ("mov_f32 sint", &mov_f32, 2, None),
            ("mov_f32 f32", &mov_f32, 3, None),
        ];
        for &(label, code, ct, want_cast) in cases {
            let k = translate_pixel(code, ko(), &interp_ps_iface(ct)).unwrap_or_else(|e| panic!("{label}: {e}"));
            validate::validate(&k.dxil).unwrap_or_else(|e| panic!("{label} validate: {e}"));
            if dxc::create_instance().is_some() {
                let ir = validate::disassemble(&k.dxil).unwrap_or_else(|e| panic!("{label} disasm: {e}"));
                match want_cast {
                    Some(op) => assert!(ir.contains(op), "{label}: expected {op:?} in DXIL IR:\n{ir}"),
                    None => assert!(!ir.contains("uitofp") && !ir.contains("sitofp"), "{label}: unexpected int-to-float cast in DXIL IR:\n{ir}"),
                }
            }
        }
    }

    #[test]
    fn gpu_ps_interp_int_component_types_match_hlsl() {
        if !super::super::graphics::tests::draw_ready() {
            return;
        }
        if dxc::location().is_err() {
            return runner::skip_test("no DXC");
        }
        const V: u64 = 256;
        let vs_code = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 4)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 5)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1)], None),
            // attr0 (UINT): (5u, 7u, 1.0f bits, 0u)
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 255)], Some(5)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 255)], Some(7)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 255)], Some(1.0f32.to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 128)], None),
            ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 8), ("VSRC1", 9), ("VSRC2", 10), ("VSRC3", 11)], None),
            // attr1 (SINT): (-3i, -4i, -2.5f bits, 0i)
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 255)], Some((-3i32) as u32)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 255)], Some((-4i32) as u32)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 14), ("SRC0", 255)], Some((-2.5f32).to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 15), ("SRC0", 128)], None),
            ("EXP", "ENC_EXP", &[("TGT", 33), ("EN", 0xF), ("VSRC0", 12), ("VSRC1", 13), ("VSRC2", 14), ("VSRC3", 15)], None),
        ]);
        let vsi = VsInterface {
            inputs: vec![sig("POSITION", 0, 0, 3, 0, 0x3)],
            outputs: vec![
                sig("SV_Position", 0, 1, 3, 0, 0xF),
                sig("TEXCOORD", 0, 0, 1, 1, 0xF),
                sig("TEXCOORD", 1, 0, 2, 2, 0xF),
            ],
            attr_base: 4,
            params: None,
        };
        let psi = PsInterface {
            inputs: vec![
                sig("SV_Position", 0, 1, 3, 0, 0xF),
                sig("TEXCOORD", 0, 0, 1, 1, 0xF),
                sig("TEXCOORD", 1, 0, 2, 2, 0xF),
            ],
            outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
            input_ena: 0x302,
            attrs: None,
        };
        let ps_f32 = prog(&[
            ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 0)], None),
            ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 5), ("VSRC", 1), ("ATTR", 1), ("ATTRCHAN", 0)], None),
            ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 2), ("ATTR", 0), ("ATTRCHAN", 2)], None),
            ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 7), ("VSRC", 2), ("ATTR", 1), ("ATTRCHAN", 2)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
        ]);
        let ps_f16 = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 128)], None),
            // attr0.y (UINT 7u) -> lo16, attr1.y (SINT -4i) -> hi16
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0 | (1 << 6)), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 1 | (1 << 6)), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", 8)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("COMPR", 1), ("VSRC0", 4), ("VSRC1", 4), ("DONE", 1), ("VM", 1)], None),
        ]);
        let vo = Options { mode: Mode::Vertex(vsi.clone()), wave64: true, ..Default::default() };
        let po = Options { mode: Mode::Pixel(psi.clone()), wave64: true, ..Default::default() };
        let hvs = dxc::compile(&translate(&vs_code, &vo).unwrap().hlsl, "main", "vs_6_6", &[]).unwrap();
        let dvs = translate_vertex(&vs_code, ko(), &vsi).unwrap().dxil;
        let verts = [-1.0f32, -1.0, -1.0, 3.0, 3.0, -1.0];
        let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
        for (label, ps_code, expect) in [
            ("p2_f32 + mov_f32", &ps_f32, [5.0f32, -3.0, 1.0, -2.5]),
            ("p2_f16 lo + hi", &ps_f16, [7.0f32, -4.0, 7.0, -4.0]),
        ] {
            let hps = dxc::compile(&translate(ps_code, &po).unwrap().hlsl, "main", "ps_6_6", &[]).unwrap();
            let dps = translate_pixel(ps_code, ko(), &psi).unwrap().dxil;
            let hlsl_px = runner::draw(&hvs, &hps, &layout, &verts, 8, &[], &[], 4, [0.0; 4]).unwrap();
            let dxil_px = runner::draw(&dvs, &dps, &layout, &verts, 8, &[], &[], 4, [0.0; 4]).unwrap();
            assert_eq!(hlsl_px[0], expect, "{label} HLSL baseline");
            assert_eq!(dxil_px, hlsl_px, "{label} direct DXIL vs HLSL");
        }
    }

    #[test]
    fn vs_pos1_exports_rt_array_index_and_viewport_index() {
        let code = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)], None),
            // z = (viewport << 16) | layer = (3 << 16) | 7
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 255)], Some((3 << 16) | 7)),
            ("EXP", "ENC_EXP", &[("TGT", 13), ("EN", 0x4), ("VSRC2", 4), ("DONE", 1)], None),
        ]);
        let pos = sig("SV_Position", 0, 1, 3, 0, 0xF);
        let layer = sig("SV_RenderTargetArrayIndex", 0, 4, 1, 1, 1);
        let vp = sig("SV_ViewportArrayIndex", 0, 5, 1, 2, 1);
        let tc = sig("TEXCOORD", 0, 0, 3, 3, 0xF);

        for (label, outputs, want_layer, want_vp) in [
            ("layer only", vec![pos.clone(), layer.clone(), tc.clone()], true, false),
            ("viewport only", vec![pos.clone(), vp.clone()], false, true),
            ("both", vec![pos.clone(), layer.clone(), vp.clone()], true, true),
        ] {
            let vsi = VsInterface { inputs: vec![], outputs, attr_base: 4, params: None };
            let k = translate_vertex(&code, ko(), &vsi).unwrap_or_else(|e| panic!("{label}: {e}"));
            validate::validate(&k.dxil).unwrap_or_else(|e| panic!("{label} validate: {e}"));
            let osg = crate::gpu::dxbc::signature(&k.dxil, "OSG1").expect("OSG1");
            assert_eq!(osg.iter().any(|e| e.system_value == 4), want_layer, "{label} layer OSG1: {osg:?}");
            assert_eq!(osg.iter().any(|e| e.system_value == 5), want_vp, "{label} viewport OSG1: {osg:?}");
            if dxc::create_instance().is_some() {
                let ir = validate::disassemble(&k.dxil).unwrap_or_else(|e| panic!("{label} disasm: {e}"));
                if want_layer {
                    assert!(ir.contains("i32 7"), "{label}: expected layer value 7 in IR:\n{ir}");
                }
                if want_vp {
                    assert!(ir.contains("i32 3"), "{label}: expected viewport value 3 in IR:\n{ir}");
                }
            }
        }
    }

    #[test]
    fn ps_mrtz_coverage_output_declared_only_when_written() {
        let target0 = sig("SV_Target", 0, 64, 3, 0, 0xF);
        let depth = sig("SV_Depth", 0, 65, 3, 0xFFFF_FFFF, 1);
        let cov = sig("SV_Coverage", 0, 66, 1, 0xFFFF_FFFF, 1);

        let uncompressed = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 255)], Some(0x5)),
            ("EXP", "ENC_EXP", &[("TGT", 8), ("EN", 0x4), ("VSRC2", 4), ("DONE", 1), ("VM", 1)], None),
        ]);
        let compressed = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 255)], Some(0xA)),
            ("EXP", "ENC_EXP", &[("TGT", 8), ("EN", 0xC), ("COMPR", 1), ("VSRC0", 5), ("VSRC1", 4), ("DONE", 1), ("VM", 1)], None),
        ]);
        let depth_only = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 8), ("EN", 0x1), ("VSRC0", 4), ("DONE", 1), ("VM", 1)], None),
        ]);

        for (label, code, outputs, want_cov, want_target) in [
            ("uncompressed cov", &uncompressed, vec![target0.clone(), cov.clone()], true, true),
            ("compressed cov", &compressed, vec![target0.clone(), cov.clone()], true, true),
            ("coverage-only no dummy target", &uncompressed, vec![cov.clone()], true, false),
            ("depth-only omits SV_Coverage", &depth_only, vec![target0.clone(), depth, cov], false, true),
        ] {
            let psi = PsInterface { inputs: vec![], outputs, input_ena: 0x2, attrs: None };
            let k = translate_pixel(code, ko(), &psi).unwrap_or_else(|e| panic!("{label}: {e}"));
            validate::validate(&k.dxil).unwrap_or_else(|e| panic!("{label} validate: {e}"));
            let osg = crate::gpu::dxbc::signature(&k.dxil, "OSG1").expect("OSG1");
            assert_eq!(osg.iter().any(|e| e.system_value == 66), want_cov, "{label} OSG1 cov: {osg:?}");
            assert_eq!(osg.iter().any(|e| e.system_value == 64), want_target, "{label} OSG1 target: {osg:?}");
        }
    }

    #[test]
    fn ps_sample_index_input_loaded_into_ancillary_vgpr() {
        // input_ena = 0x2002 -> bit 1 (persp center = 2 VGPRs: v0, v1) + bit 13 (ancillary = v2)
        let code = prog(&[
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 2), ("VSRC2", 2), ("VSRC3", 2), ("DONE", 1), ("VM", 1)], None),
        ]);
        let with_si = PsInterface {
            inputs: vec![sig("SV_SampleIndex", 0, 10, 1, 0, 1)],
            outputs: vec![sig("SV_Target", 0, 64, 1, 0, 0xF)],
            input_ena: 0x2002,
            attrs: None,
        };
        let without_si = PsInterface {
            inputs: vec![],
            outputs: vec![sig("SV_Target", 0, 64, 1, 0, 0xF)],
            input_ena: 0x2002,
            attrs: None,
        };
        let k_yes = translate_pixel(&code, ko(), &with_si).expect("with SV_SampleIndex");
        validate::validate(&k_yes.dxil).expect("validate with SV_SampleIndex");
        let isg_yes = crate::gpu::dxbc::signature(&k_yes.dxil, "ISG1").expect("ISG1 yes");
        assert!(isg_yes.iter().any(|e| e.system_value == 10), "expected SV_SampleIndex in ISG1: {isg_yes:?}");

        let k_no = translate_pixel(&code, ko(), &without_si).expect("without SV_SampleIndex");
        validate::validate(&k_no.dxil).expect("validate without SV_SampleIndex");
        let isg_no = crate::gpu::dxbc::signature(&k_no.dxil, "ISG1").expect("ISG1 no");
        assert!(!isg_no.iter().any(|e| e.system_value == 10), "unexpected SV_SampleIndex in ISG1: {isg_no:?}");

        if dxc::create_instance().is_some() {
            let ir_yes = validate::disassemble(&k_yes.dxil).expect("disasm yes");
            assert!(ir_yes.contains("dx.op.sampleIndex"), "expected sampleIndex intrinsic in IR:\n{ir_yes}");
            let ir_no = validate::disassemble(&k_no.dxil).expect("disasm no");
            assert!(!ir_no.contains("dx.op.sampleIndex"), "unexpected sampleIndex intrinsic in IR:\n{ir_no}");
        }
    }

    #[test]
    fn ps_mrt_target_map_remaps_compact_sparse_exports_and_preserves_direct_exports() {
        use crate::gpu::rdna2;
        use crate::gpu::recomp::ps_mrt_target_map;

        let decode_all = |bytes: &[u8]| -> Vec<rdna2::Decoded> {
            let mut insts = Vec::new();
            let mut off = 0;
            while off + 4 <= bytes.len() {
                let d = rdna2::decode(&bytes[off..], off as u64).unwrap();
                off += d.len;
                insts.push(d);
            }
            insts
        };

        // Compact exp mrt0,1,2 with sparse OSG1 SV_Target0,2,4 -> 0->0, 1->2, 2->4
        let ps_sparse = PsInterface {
            inputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF)],
            outputs: vec![
                sig("SV_Target", 0, 64, 3, 0, 0xF),
                sig("SV_Target", 2, 64, 3, 2, 0xF),
                sig("SV_Target", 4, 64, 3, 4, 0xF),
            ],
            input_ena: 0x300,
            attrs: None,
        };
        let compact_code = prog(&[
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)], None),
            ("EXP", "ENC_EXP", &[("TGT", 1), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)], None),
            ("EXP", "ENC_EXP", &[("TGT", 2), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None),
        ]);
        let map = ps_mrt_target_map(&ps_sparse, &decode_all(&compact_code));
        assert_eq!(map, [Some(0), Some(2), Some(4), None, None, None, None, None]);

        // Direct sparse exp mrt0,2,4 with OSG1 SV_Target0,2,4 stays identity
        let direct_sparse_code = prog(&[
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)], None),
            ("EXP", "ENC_EXP", &[("TGT", 2), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)], None),
            ("EXP", "ENC_EXP", &[("TGT", 4), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None),
        ]);
        let map_direct = ps_mrt_target_map(&ps_sparse, &decode_all(&direct_sparse_code));
        assert_eq!(map_direct, [Some(0), None, Some(2), None, Some(4), None, None, None]);

        // Leading-gap OSG1 SV_Target1,2 with compact exp mrt0,1 -> 0->1, 1->2
        let ps_lead_gap = PsInterface {
            inputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF)],
            outputs: vec![
                sig("SV_Target", 1, 64, 3, 1, 0xF),
                sig("SV_Target", 2, 64, 3, 2, 0xF),
            ],
            input_ena: 0x300,
            attrs: None,
        };
        let compact2 = prog(&[
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)], None),
            ("EXP", "ENC_EXP", &[("TGT", 1), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None),
        ]);
        assert_eq!(ps_mrt_target_map(&ps_lead_gap, &decode_all(&compact2)), [Some(1), Some(2), None, None, None, None, None, None]);
    }

    #[test]
    fn compact_sparse_mrt_translates_to_declared_targets_and_patches_32bit_exports() {
        use super::super::kernel::translate_pixel_rt32;
        const V: u64 = 256;
        let ps = PsInterface {
            inputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF)],
            outputs: vec![
                sig("SV_Target", 0, 64, 3, 0, 0xF),
                sig("SV_Target", 2, 64, 3, 2, 0xF),
                sig("SV_Target", 4, 64, 3, 4, 0xF),
            ],
            input_ena: 0x300,
            attrs: None,
        };
        // exp mrt0 -> SV_Target0, exp mrt1 -> SV_Target2, exp mrt2 (compressed pkrtz) -> SV_Target4 (rt32 bit 4)
        let code = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 255)], Some(1.0f32.to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 255)], Some(2.0f32.to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 255)], Some(3.0f32.to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 255)], Some(4.0f32.to_bits())),
            ("V_CVT_PKRTZ_F16_F32", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 4), ("SRC1", V + 5)], None),
            ("V_CVT_PKRTZ_F16_F32", "ENC_VOP3", &[("VDST", 9), ("SRC0", V + 6), ("SRC1", V + 7)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7)], None),
            ("EXP", "ENC_EXP", &[("TGT", 1), ("EN", 0xF), ("VSRC0", 5), ("VSRC1", 6), ("VSRC2", 7), ("VSRC3", 4)], None),
            ("EXP", "ENC_EXP", &[("TGT", 2), ("EN", 0xF), ("COMPR", 1), ("VSRC0", 8), ("VSRC1", 9), ("DONE", 1), ("VM", 1)], None),
        ]);
        // HLSL path with rt32 bit 4 set (SV_Target4 is 32-bit, so exp mrt2 must be unpacked to 32-bit!)
        let t = translate(&code, &Options { mode: Mode::Pixel(ps.clone()), wave64: false, ps_rt32_mask: 1 << 4, ..Default::default() }).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        assert!(t.hlsl.contains("xo.t0[0] ="), "missing SV_Target0 write:\n{}", t.hlsl);
        assert!(t.hlsl.contains("xo.t2[0] ="), "missing remapped SV_Target2 write:\n{}", t.hlsl);
        assert!(t.hlsl.contains("xo.t4[0] = asfloat(v4)"), "missing 32-bit patched remapped SV_Target4 write:\n{}", t.hlsl);
        assert!(!t.hlsl.contains("xo.t1["), "must not write undeclared SV_Target1:\n{}", t.hlsl);
        assert!(!t.hlsl.contains("undeclared SV_Target"), "must not drop remapped exp mrt:\n{}", t.hlsl);

        // Direct DXIL path validates cleanly and emits stores for all 3 targets (0, 2, 4)
        let k = translate_pixel_rt32(&code, KernelOptions { wave64: false, ..ko() }, &ps, 1 << 4).unwrap();
        validate::validate(&k.dxil).expect("DXIL validation failed for compact sparse MRT PS");
    }

    #[test]
    fn vs_pos1_to_pos3_exports_clip_and_cull_distances_direct_and_hlsl() {
        // Test 1: no misc vector -> exp pos1 writes SV_ClipDistance0 (.xy) and SV_CullDistance0 (.zw)
        // sharing one register, matching the console's RDNA2 PA_CL_VS_OUT_CNTL layout.
        let code_pos1 = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 255)], Some(1.25f32.to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 255)], Some(2.5f32.to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 255)], Some(3.75f32.to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 255)], Some(4.5f32.to_bits())),
            ("EXP", "ENC_EXP", &[("TGT", 13), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1)], None),
        ]);
        let pos = sig("SV_Position", 0, 1, 3, 0, 0xF);
        let tc = sig("TEXCOORD", 0, 0, 3, 1, 0xF);
        let clip0_xy = sig("SV_ClipDistance", 0, 2, 3, 2, 0x3);
        let cull0_zw = sig("SV_CullDistance", 0, 3, 3, 2, 0xC);
        let vsi1 = VsInterface {
            inputs: vec![],
            outputs: vec![pos.clone(), tc.clone(), clip0_xy, cull0_zw],
            attr_base: 4,
            params: None,
        };
        let hlsl1 = translate(&code_pos1, &Options { mode: Mode::Vertex(vsi1.clone()), wave64: true, ..Default::default() }).unwrap();
        assert!(hlsl1.complete(), "{:?}", hlsl1.unsupported_why);
        assert!(hlsl1.hlsl.contains("xo.p1[0] = asfloat(v4);"), "missing clip0.x in HLSL:\n{}", hlsl1.hlsl);
        assert!(hlsl1.hlsl.contains("xo.p1[1] = asfloat(v5);"), "missing clip0.y in HLSL:\n{}", hlsl1.hlsl);
        assert!(hlsl1.hlsl.contains("xo.p2[0] = asfloat(v6);"), "missing cull0.x in HLSL:\n{}", hlsl1.hlsl);
        assert!(hlsl1.hlsl.contains("xo.p2[1] = asfloat(v7);"), "missing cull0.y in HLSL:\n{}", hlsl1.hlsl);

        let k1 = translate_vertex(&code_pos1, ko(), &vsi1).expect("direct DXIL pos1 clip+cull");
        validate::validate(&k1.dxil).expect("validate direct DXIL pos1 clip+cull");
        if dxc::create_instance().is_some() {
            let ir = validate::disassemble(&k1.dxil).expect("disasm pos1 clip+cull");
            for (val, sig_id, col) in [
                (1.25f32, 2u32, 0u8),
                (2.5f32, 2, 1),
                (3.75f32, 3, 0),
                (4.5f32, 3, 1),
            ] {
                let bits = format!("bitcast i32 {} to float", val.to_bits() as i32);
                assert!(ir.contains(&bits), "missing clip/cull bitcast {bits} in DXIL IR:\n{ir}");
                let store = format!("call void @dx.op.storeOutput.f32(i32 5, i32 {sig_id}, i32 0, i8 {col}, float");
                assert!(ir.contains(&store), "missing storeOutput {store} in DXIL IR:\n{ir}");
            }
        }

        // Test 2: with misc vector (layer) -> exp pos1 is misc, exp pos2 is clip0 (4), exp pos3 is clip1 (1).
        let code_misc_clip = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 255)], Some(5)),
            ("EXP", "ENC_EXP", &[("TGT", 13), ("EN", 0x4), ("VSRC2", 4)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 255)], Some(6.25f32.to_bits())),
            ("EXP", "ENC_EXP", &[("TGT", 14), ("EN", 0xF), ("VSRC0", 5), ("VSRC1", 5), ("VSRC2", 5), ("VSRC3", 5)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 255)], Some(7.5f32.to_bits())),
            ("EXP", "ENC_EXP", &[("TGT", 15), ("EN", 0xF), ("VSRC0", 6), ("VSRC1", 6), ("VSRC2", 6), ("VSRC3", 6), ("DONE", 1)], None),
        ]);
        let layer = sig("SV_RenderTargetArrayIndex", 0, 4, 1, 1, 1);
        let clip0 = sig("SV_ClipDistance", 0, 2, 3, 2, 0xF);
        let clip1 = sig("SV_ClipDistance", 1, 2, 3, 3, 0x1);
        let vsi2 = VsInterface {
            inputs: vec![],
            outputs: vec![pos, layer, clip0, clip1],
            attr_base: 4,
            params: None,
        };
        let hlsl2 = translate(&code_misc_clip, &Options { mode: Mode::Vertex(vsi2.clone()), wave64: true, ..Default::default() }).unwrap();
        assert!(hlsl2.complete(), "{:?}", hlsl2.unsupported_why);
        assert!(hlsl2.hlsl.contains("xo.ucl_layer = v4 & 0x7FFu;"), "missing layer in HLSL:\n{}", hlsl2.hlsl);
        assert!(hlsl2.hlsl.contains("xo.p0[0] = asfloat(v5);"), "missing pos2 clip0 in HLSL:\n{}", hlsl2.hlsl);
        assert!(hlsl2.hlsl.contains("xo.p1 = asfloat(v6);"), "missing pos3 clip1 in HLSL:\n{}", hlsl2.hlsl);

        let k2 = translate_vertex(&code_misc_clip, ko(), &vsi2).expect("direct DXIL misc+pos2+pos3 clip");
        validate::validate(&k2.dxil).expect("validate direct DXIL misc+pos2+pos3 clip");
        if dxc::create_instance().is_some() {
            let ir = validate::disassemble(&k2.dxil).expect("disasm misc+pos2+pos3");
            assert!(ir.contains("i32 5"), "missing layer 5 in DXIL IR:\n{ir}");
            let b625 = format!("bitcast i32 {} to float", 6.25f32.to_bits() as i32);
            let b75 = format!("bitcast i32 {} to float", 7.5f32.to_bits() as i32);
            assert!(ir.contains(&b625), "missing pos2 clip0 bitcast {b625} in DXIL IR:\n{ir}");
            assert!(ir.contains(&b75), "missing pos3 clip1 bitcast {b75} in DXIL IR:\n{ir}");
            assert!(
                ir.contains("call void @dx.op.storeOutput.f32(i32 5, i32 1, i32 0, i8 3, float"),
                "missing pos2 clip0.w storeOutput in DXIL IR:\n{ir}"
            );
            assert!(
                ir.contains("call void @dx.op.storeOutput.f32(i32 5, i32 2, i32 0, i8 0, float"),
                "missing pos3 clip1.x storeOutput in DXIL IR:\n{ir}"
            );
        }

        // Test 3: undeclared misc vector (e.g. VRS shading rate or point size in pos1, no sv 4|5
        // in OSG1) + 1 declared clip vector in pos2 -> export-count cross-check places clip at
        // pos2 so pos1 bits are never mistaken for clip distances.
        let code_vrs_clip = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)], None),
            // pos1 carries undeclared misc (e.g. VRS rate bits = -1.0f / 0xBF80_0000)
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 255)], Some((-1.0f32).to_bits())),
            ("EXP", "ENC_EXP", &[("TGT", 13), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 4), ("VSRC2", 4), ("VSRC3", 4)], None),
            // pos2 carries actual SV_ClipDistance0 (+8.5f)
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 255)], Some(8.5f32.to_bits())),
            ("EXP", "ENC_EXP", &[("TGT", 14), ("EN", 0xF), ("VSRC0", 5), ("VSRC1", 5), ("VSRC2", 5), ("VSRC3", 5), ("DONE", 1)], None),
        ]);
        let vsi3 = VsInterface {
            inputs: vec![],
            outputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF), sig("SV_ClipDistance", 0, 2, 3, 1, 0xF)],
            attr_base: 4,
            params: None,
        };
        let hlsl3 = translate(&code_vrs_clip, &Options { mode: Mode::Vertex(vsi3.clone()), wave64: true, ..Default::default() }).unwrap();
        assert!(hlsl3.complete(), "{:?}", hlsl3.unsupported_why);
        assert!(hlsl3.hlsl.contains("xo.p0[0] = asfloat(v5);"), "VRS misc must route pos2 (v5) to clip0 in HLSL:\n{}", hlsl3.hlsl);
        assert!(!hlsl3.hlsl.contains("xo.p0[0] = asfloat(v4);"), "VRS misc must NOT route pos1 (v4) to clip0 in HLSL:\n{}", hlsl3.hlsl);
        let k3 = translate_vertex(&code_vrs_clip, ko(), &vsi3).expect("direct DXIL undeclared misc + pos2 clip");
        validate::validate(&k3.dxil).expect("validate direct DXIL undeclared misc + pos2 clip");
        if dxc::create_instance().is_some() {
            let ir = validate::disassemble(&k3.dxil).expect("disasm undeclared misc + pos2 clip");
            let b85 = format!("bitcast i32 {} to float", 8.5f32.to_bits() as i32);
            let bm1 = format!("bitcast i32 {} to float", (-1.0f32).to_bits() as i32);
            assert!(ir.contains(&b85), "missing pos2 clip0 (+8.5) in DXIL IR:\n{ir}");
            assert!(!ir.contains(&bm1), "pos1 undeclared misc (-1.0) must not leak into clip0 in DXIL IR:\n{ir}");
        }

        // Test 4: fewer pos1..pos3 exports than declared clip vectors (n_pos=1 < n_clip=2) -> skips safely.
        let vsi4 = VsInterface {
            inputs: vec![],
            outputs: vec![
                sig("SV_Position", 0, 1, 3, 0, 0xF),
                sig("SV_ClipDistance", 0, 2, 3, 1, 0xF),
                sig("SV_ClipDistance", 1, 2, 3, 2, 0x1),
            ],
            attr_base: 4,
            params: None,
        };
        let hlsl4 = translate(&code_pos1, &Options { mode: Mode::Vertex(vsi4.clone()), wave64: true, ..Default::default() }).unwrap();
        assert!(hlsl4.complete(), "{:?}", hlsl4.unsupported_why);
        assert!(!hlsl4.hlsl.contains("xo.p0[0] = asfloat(v4);"), "n_pos < n_clip must skip pos clip writes:\n{}", hlsl4.hlsl);

        // Test 5: FSSM params table [1, 3] skips SV_ClipDistance (reg 2) -> exp param0/param1 write
        // TEXCOORD0/1 while exp pos1 still supplies SV_ClipDistance0.
        let code_fssm = prog(&[
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)], None),
            ("EXP", "ENC_EXP", &[("TGT", 13), ("EN", 0x1), ("VSRC0", 4), ("VSRC1", 4), ("VSRC2", 4), ("VSRC3", 4)], None),
            ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 8), ("VSRC1", 9), ("VSRC2", 10), ("VSRC3", 11)], None),
            ("EXP", "ENC_EXP", &[("TGT", 33), ("EN", 0xF), ("VSRC0", 12), ("VSRC1", 13), ("VSRC2", 14), ("VSRC3", 15), ("DONE", 1)], None),
        ]);
        let vsi5 = VsInterface {
            inputs: vec![],
            outputs: vec![
                sig("SV_Position", 0, 1, 3, 0, 0xF),
                sig("TEXCOORD", 0, 0, 3, 1, 0xF),
                sig("SV_ClipDistance", 0, 2, 3, 2, 0x1),
                sig("TEXCOORD", 1, 0, 3, 3, 0xF),
            ],
            attr_base: 4,
            params: Some(vec![OutputParam::raw32(1), OutputParam::raw32(3)]),
        };
        let hlsl5 = translate(&code_fssm, &Options { mode: Mode::Vertex(vsi5), wave64: true, ..Default::default() }).unwrap();
        assert!(hlsl5.complete(), "{:?}", hlsl5.unsupported_why);
        assert!(hlsl5.hlsl.contains("xo.p2 = asfloat(v4);"), "FSSM params skipping clip reg must still route pos1 to clip0:\n{}", hlsl5.hlsl);
    }

    fn fssm_vs_table(records: &[[u8; 6]]) -> Vec<u8> {
        let mut f = vec![0u8; 0x400];
        f[0x10..0x14].copy_from_slice(&5u32.to_le_bytes());
        for (k, rec) in records.iter().enumerate() {
            f[0x1D4 + 6 * k..0x1D4 + 6 * k + 6].copy_from_slice(rec);
        }
        f[0x1D4 + 0xC0..0x1D4 + 0xC4].copy_from_slice(&(records.len() as u32).to_le_bytes());
        f
    }

    fn fssm_ps_table(ena: u32, records: &[[u8; 8]]) -> Vec<u8> {
        let mut f = vec![0u8; 0x400];
        f[0x10..0x14].copy_from_slice(&5u32.to_le_bytes());
        for (k, rec) in records.iter().enumerate() {
            f[0x130 + 8 * k..0x130 + 8 * k + 8].copy_from_slice(rec);
        }
        f[0x130 + 0x100..0x130 + 0x104].copy_from_slice(&(records.len() as u32).to_le_bytes());
        f[0x130 + 0x110..0x130 + 0x114].copy_from_slice(&ena.to_le_bytes());
        f
    }

    /// Packed 2-in-1 `float16` VS (`r[5] == 3`) + PS (`r[7] == 26`) with non-contiguous registers
    /// (`reg 2` mask `0x7` + `reg 4` mask `0xF` across `f32 reg 3`), all 4 distinct values per
    /// register, `.lo`/`.hi` `OP_SEL[3]`, and a trailing `f32` (`reg 5`) whose SPI slot `r[6]`
    /// dropped to `4` after the pair. Verifies HLSL + Direct-DXIL validation and GPU parity.
    #[test]
    fn gpu_f16_packed_noncontiguous_varying_and_spi_slot_drop_match_hlsl() {
        const V: u64 = 256;
        // f16 bits: 0.5=0x3800, 1.5=0x3E00, 2.5=0x4100, 3.5=0x4300, 4.5=0x4480, 5.5=0x4580, 6.5=0x4680
        let pack = |lo: u32, hi: u32| (lo & 0xFFFF) | ((hi & 0xFFFF) << 16);
        let vs_outputs = vec![
            sig("SV_Position", 0, 1, 3, 0, 0xF),
            sig("TEXCOORD", 0, 0, 3, 1, 0xF), // leading f32 (reg 1)
            sig("TEXCOORD", 1, 0, 6, 2, 0x7), // packed f16 lo (reg 2, partial mask 0x7)
            sig("TEXCOORD", 2, 0, 3, 3, 0xF), // interleaved f32 (reg 3)
            sig("TEXCOORD", 3, 0, 6, 4, 0xF), // packed f16 hi (reg 4, non-contiguous!)
            sig("TEXCOORD", 4, 0, 3, 5, 0xF), // trailing f32 (reg 5, spi_slot 4!)
        ];
        let vf = fssm_vs_table(&[
            [6, 1, 0, 0, 0, 0], // param0: reg 1 Raw32
            [6, 2, 1, 2, 0, 3], // param1: reg 2 PackedF16 -> pairs with unlisted reg 4
            [6, 3, 2, 0, 0, 0], // param2: reg 3 Raw32
            [6, 5, 3, 0, 0, 0], // param3: reg 5 Raw32
        ]);
        let vs_params = vs_output_table(&vf, &vs_outputs).expect("vs_output_table");
        assert_eq!(vs_params[1].hi_register, Some(4));

        let pf = fssm_ps_table(0x302, &[
            [6, 1, 0xF, 0, 0, 0, 1, 2],  // attr0: reg 1, spi 1, linear f32
            [6, 2, 0xF, 1, 0, 4, 2, 26], // attr1: reg 2 + hi reg 4, spi 2, packed linear f16
            [6, 3, 0xF, 2, 0, 0, 3, 2],  // attr2: reg 3, spi 3, linear f32
            [6, 5, 0xF, 3, 0, 0, 4, 2],  // attr3: reg 5, spi 4 (dropped!), linear f32
        ]);
        let (ena, ps_attrs) = ps_input_table(&pf).expect("ps_input_table");

        let vs_code = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 4)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 5)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)], None),
            // param0 (reg 1): 10.0f
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 255)], Some(10.0f32.to_bits())),
            ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 8), ("VSRC1", 8), ("VSRC2", 8), ("VSRC3", 8)], None),
            // param1 (reg 2 + reg 4 packed f16): reg2=(0.5, 1.5, 2.5), reg4=(3.5, 4.5, 5.5, 6.5)
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 255)], Some(pack(0x3800, 0x3E00))),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 255)], Some(pack(0x4100, 0x0000))),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 255)], Some(pack(0x4300, 0x4480))),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 255)], Some(pack(0x4580, 0x4680))),
            ("EXP", "ENC_EXP", &[("TGT", 33), ("EN", 0xF), ("VSRC0", 9), ("VSRC1", 10), ("VSRC2", 11), ("VSRC3", 12)], None),
            // param2 (reg 3): 11.0f
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 255)], Some(11.0f32.to_bits())),
            ("EXP", "ENC_EXP", &[("TGT", 34), ("EN", 0xF), ("VSRC0", 13), ("VSRC1", 13), ("VSRC2", 13), ("VSRC3", 13)], None),
            // param3 (reg 5, post-pair): 21.0f
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 14), ("SRC0", 255)], Some(21.0f32.to_bits())),
            ("EXP", "ENC_EXP", &[("TGT", 35), ("EN", 0xF), ("VSRC0", 14), ("VSRC1", 14), ("VSRC2", 14), ("VSRC3", 14), ("DONE", 1)], None),
        ]);
        let vsi = VsInterface {
            inputs: vec![sig("POSITION", 0, 0, 3, 0, 0x3)],
            outputs: vs_outputs.clone(),
            attr_base: 4,
            params: Some(vs_params),
        };
        let psi = PsInterface {
            inputs: vs_outputs,
            outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
            input_ena: ena,
            attrs: Some(ps_attrs),
        };
        // PS A: reads attr1 lo_reg (x, y, z) via v_interp_p2_f16 (chan 0/1, high 0/1) + attr3.x (reg 5 after r[6] drop)
        let ps_lo = prog(&[
            ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 1 | (0 << 6) | (0 << 8)), ("SRC1", V + 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 1 | (0 << 6) | (0 << 8)), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", 0)], None),
            ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", 1 | (0 << 6) | (1 << 8)), ("SRC1", V + 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", 1 | (0 << 6) | (1 << 8)), ("SRC1", V + 1), ("SRC2", V + 5), ("OP_SEL", 0)], None),
            ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 6), ("SRC0", 1 | (1 << 6) | (0 << 8)), ("SRC1", V + 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 6), ("SRC0", 1 | (1 << 6) | (0 << 8)), ("SRC1", V + 1), ("SRC2", V + 6), ("OP_SEL", 0)], None),
            ("V_CVT_F32_F16", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 4)], None),
            ("V_CVT_F32_F16", "ENC_VOP1", &[("VDST", 5), ("SRC0", V + 5)], None),
            ("V_CVT_F32_F16", "ENC_VOP1", &[("VDST", 6), ("SRC0", V + 6)], None),
            ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 7), ("VSRC", 1), ("ATTR", 3), ("ATTRCHAN", 0)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
        ]);
        // PS B: reads attr1 hi_reg (x, y, z, w) via chan 2/3 + high 0/1, packing into lo16/hi16 via OP_SEL[3]
        let ps_hi = prog(&[
            ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 1 | (2 << 6) | (0 << 8)), ("SRC1", V + 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 1 | (2 << 6) | (0 << 8)), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", 0)], None),
            ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 6), ("SRC0", 1 | (2 << 6) | (1 << 8)), ("SRC1", V + 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 1 | (2 << 6) | (1 << 8)), ("SRC1", V + 1), ("SRC2", V + 6), ("OP_SEL", 8)], None),
            ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", 1 | (3 << 6) | (0 << 8)), ("SRC1", V + 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", 1 | (3 << 6) | (0 << 8)), ("SRC1", V + 1), ("SRC2", V + 5), ("OP_SEL", 0)], None),
            ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 7), ("SRC0", 1 | (3 << 6) | (1 << 8)), ("SRC1", V + 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", 1 | (3 << 6) | (1 << 8)), ("SRC1", V + 1), ("SRC2", V + 7), ("OP_SEL", 8)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("COMPR", 1), ("VSRC0", 4), ("VSRC1", 5), ("DONE", 1), ("VM", 1)], None),
        ]);

        let vo = Options { mode: Mode::Vertex(vsi.clone()), wave64: false, ..Default::default() };
        let po = Options { mode: Mode::Pixel(psi.clone()), wave64: false, ..Default::default() };
        let w32 = KernelOptions { wave64: false, ..ko() };
        let vs_t = translate(&vs_code, &vo).unwrap();
        assert!(vs_t.complete(), "{:?}", vs_t.unsupported_why);
        let dvs = translate_vertex(&vs_code, w32, &vsi).unwrap().dxil;
        validate::validate(&dvs).expect("validate packed f16 VS");

        let mut built_ps = Vec::new();
        for (label, ps_code, expect) in [
            ("packed lo + shifted f32", &ps_lo, [0.5f32, 1.5, 2.5, 21.0]),
            ("packed hi (non-contiguous reg 4)", &ps_hi, [3.5f32, 4.5, 5.5, 6.5]),
        ] {
            let pt = translate(ps_code, &po).unwrap();
            assert!(pt.complete(), "{label}: {:?}", pt.unsupported_why);
            // Linear float16 inputs (reg 2 = a1, reg 4 = a3) must NOT be forced to nointerpolation.
            assert!(!pt.hlsl.contains("nointerpolation float4 a1"), "{label}: linear ct=6 lo_reg became flat:\n{}", pt.hlsl);
            assert!(!pt.hlsl.contains("nointerpolation float4 a3"), "{label}: linear ct=6 hi_reg became flat:\n{}", pt.hlsl);
            let dps = translate_pixel(ps_code, w32, &psi).unwrap().dxil;
            validate::validate(&dps).unwrap_or_else(|e| panic!("{label} validate PS: {e}"));
            built_ps.push((label, pt.hlsl, dps, expect));
        }

        if !super::super::graphics::tests::draw_ready() || dxc::location().is_err() {
            return;
        }
        let hvs = dxc::compile(&vs_t.hlsl, "main", "vs_6_6", &[]).unwrap();
        let verts = [-1.0f32, -1.0, -1.0, 3.0, 3.0, -1.0];
        let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
        for (label, ps_hlsl, dps, expect) in built_ps {
            let hps = dxc::compile(&ps_hlsl, "main", "ps_6_6", &[]).unwrap();
            let hlsl_px = runner::draw(&hvs, &hps, &layout, &verts, 8, &[], &[], 4, [0.0; 4]).unwrap();
            let dxil_px = runner::draw(&dvs, &dps, &layout, &verts, 8, &[], &[], 4, [0.0; 4]).unwrap();
            assert_eq!(hlsl_px[0], expect, "{label} HLSL");
            assert_eq!(dxil_px, hlsl_px, "{label} Direct-DXIL vs HLSL");
        }
    }

    /// Unpacked `float16` (`r[5] == 1`) flat VS + PS `r[7] == 9` (`v_interp_mov_f32`) AND mesh
    /// shader (`Mode::Mesh`) `r[5] == 1` scalar + `r[5] == 3` paired + PS `r[7] == 10` / `26`.
    /// Verifies HLSL + Direct-DXIL validation and GPU parity on both pipelines.
    #[test]
    fn gpu_f16_unpacked_flat_r9_and_scalar_linear_ms_r10_match_hlsl() {
        const V: u64 = 256;
        let w32 = KernelOptions { wave64: false, ..ko() };

        // Part A: VS r[5]==1 unpacked flat f16 + PS r[7]==9 (v_interp_mov_f32 -> v_cvt_f32_f16)
        let flat_sig = vec![
            sig("SV_Position", 0, 1, 3, 0, 0xF),
            sig("TEXCOORD", 0, 0, 6, 1, 0xF),
        ];
        let vf_flat = fssm_vs_table(&[[6, 1, 0, 0, 0, 1]]);
        let vs_flat_params = vs_output_table(&vf_flat, &flat_sig).expect("flat vs_output_table");
        let pf_flat = fssm_ps_table(0x302, &[[6, 1, 0xF, 0, 0, 0, 1, 9]]);
        let (ena_flat, ps_flat_attrs) = ps_input_table(&pf_flat).expect("flat ps_input_table");

        // Include garbage upper 16 bits in VS sources to confirm producer masks & 0xFFFF.
        let vs_flat_code = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 4)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 5)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 255)], Some(0xABCD_3800)),  // 0.5
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 255)], Some(0x1234_BE00)),  // -1.5
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 255)], Some(0xBEEF_4100)), // 2.5
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 255)], Some(0xDEAD_C100)), // -2.5
            ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 8), ("VSRC1", 9), ("VSRC2", 10), ("VSRC3", 11), ("DONE", 1)], None),
        ]);
        let ps_flat_code = prog(&[
            ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 2), ("ATTR", 0), ("ATTRCHAN", 0)], None),
            ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 5), ("VSRC", 2), ("ATTR", 0), ("ATTRCHAN", 1)], None),
            ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 2), ("ATTR", 0), ("ATTRCHAN", 2)], None),
            ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 7), ("VSRC", 2), ("ATTR", 0), ("ATTRCHAN", 3)], None),
            ("V_CVT_F32_F16", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 4)], None),
            ("V_CVT_F32_F16", "ENC_VOP1", &[("VDST", 5), ("SRC0", V + 5)], None),
            ("V_CVT_F32_F16", "ENC_VOP1", &[("VDST", 6), ("SRC0", V + 6)], None),
            ("V_CVT_F32_F16", "ENC_VOP1", &[("VDST", 7), ("SRC0", V + 7)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
        ]);
        let vsi_flat = VsInterface {
            inputs: vec![sig("POSITION", 0, 0, 3, 0, 0x3)],
            outputs: flat_sig.clone(),
            attr_base: 4,
            params: Some(vs_flat_params),
        };
        let psi_flat = PsInterface {
            inputs: flat_sig,
            outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
            input_ena: ena_flat,
            attrs: Some(ps_flat_attrs),
        };
        let vs_flat_t = translate(&vs_flat_code, &Options { mode: Mode::Vertex(vsi_flat.clone()), wave64: false, ..Default::default() }).unwrap();
        let ps_flat_t = translate(&ps_flat_code, &Options { mode: Mode::Pixel(psi_flat.clone()), wave64: false, ..Default::default() }).unwrap();
        assert!(vs_flat_t.complete() && ps_flat_t.complete());
        assert!(ps_flat_t.hlsl.contains("nointerpolation float4 a0"), "r[7]=9 must stay nointerpolation:\n{}", ps_flat_t.hlsl);
        let dvs_flat = translate_vertex(&vs_flat_code, w32, &vsi_flat).unwrap().dxil;
        let dps_flat = translate_pixel(&ps_flat_code, w32, &psi_flat).unwrap().dxil;
        validate::validate(&dvs_flat).expect("validate flat f16 VS");
        validate::validate(&dps_flat).expect("validate flat f16 PS");

        // Part B: MS r[5]==1 scalar + r[5]==3 paired + PS r[7]==10 scalar linear + r[7]==26 paired
        let pack = |lo: u32, hi: u32| (lo & 0xFFFF) | ((hi & 0xFFFF) << 16);
        let ms_sig = vec![
            sig("SV_Position", 0, 1, 3, 0, 0xF),
            sig("TEXCOORD", 0, 0, 6, 1, 0x1), // scalar unpacked f16 (r[5]=1, r[7]=10)
            sig("TEXCOORD", 1, 0, 6, 2, 0xF), // packed f16 lo (r[5]=3, r[7]=26)
            sig("TEXCOORD", 2, 0, 6, 3, 0xF), // packed f16 hi (unlisted in MS, r[5]=3 in PS)
        ];
        let mf = fssm_vs_table(&[
            [6, 1, 0, 0, 0, 1], // param0: reg 1 UnpackedF16
            [6, 2, 1, 2, 0, 3], // param1: reg 2 PackedF16 -> pairs with reg 3
        ]);
        let ms_params = vs_output_table(&mf, &ms_sig).expect("ms_output_table");
        assert_eq!(ms_params[1].hi_register, Some(3));
        let pf_ms = fssm_ps_table(0x302, &[
            [6, 1, 0x1, 0, 0, 0, 1, 10], // attr0: reg 1, linear unpacked scalar f16
            [6, 2, 0xF, 1, 0, 3, 2, 26], // attr1: reg 2 + hi reg 3, packed linear f16
        ]);
        let (ena_ms, ps_ms_attrs) = ps_input_table(&pf_ms).expect("ms ps_input_table");

        let ms_code = prog(&[
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some((1 << 12) | 3)),
            ("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            ("S_BARRIER", "ENC_SOPP", &[], None),
            // Fullscreen triangle positions from v5 (0->(-1,-1), 1->(-1,3), 2->(3,-1))
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 14), ("SRC0", 255)], Some(3.0f32.to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 15), ("SRC0", 255)], Some((-1.0f32).to_bits())),
            ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 130), ("VSRC1", 5)], None),
            ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 10), ("SRC0", V + 15), ("VSRC1", 14)], None),
            ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 129), ("VSRC1", 5)], None),
            ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 11), ("SRC0", V + 15), ("VSRC1", 14)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 11), ("VSRC2", 12), ("VSRC3", 13)], None),
            // param0 (reg 1, UnpackedF16): 3.5f (0x4300) with upper garbage
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 16), ("SRC0", 255)], Some(0xBEEF_4300)),
            ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0x1), ("VSRC0", 16)], None),
            // param1 (reg 2 + reg 3, PackedF16): reg2=(0.5, 1.5, 2.5, 4.0), reg3=(5.0, 6.0, 7.0, 8.0)
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 17), ("SRC0", 255)], Some(pack(0x3800, 0x3E00))),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 18), ("SRC0", 255)], Some(pack(0x4100, 0x4400))),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 19), ("SRC0", 255)], Some(pack(0x4500, 0x4600))),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 20), ("SRC0", 255)], Some(pack(0x4700, 0x4800))),
            ("EXP", "ENC_EXP", &[("TGT", 33), ("EN", 0xF), ("VSRC0", 17), ("VSRC1", 18), ("VSRC2", 19), ("VSRC3", 20)], None),
            // Thread 0 exports triangle (0, 1, 2)
            ("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 5)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 21), ("SRC0", 255)], Some((1 << 10) | (2 << 20))),
            ("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 21), ("DONE", 1)], None),
        ]);
        let ps_ms_code = prog(&[
            // attr0.x (r[7]=10 scalar linear f16 -> 3.5), attr1 lo.y (1.5), hi.x (5.0), hi.w (8.0)
            ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0 | (0 << 6) | (0 << 8)), ("SRC1", V + 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0 | (0 << 6) | (0 << 8)), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", 0)], None),
            ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 6), ("SRC0", 1 | (0 << 6) | (1 << 8)), ("SRC1", V + 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 1 | (0 << 6) | (1 << 8)), ("SRC1", V + 1), ("SRC2", V + 6), ("OP_SEL", 8)], None),
            ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", 1 | (2 << 6) | (0 << 8)), ("SRC1", V + 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", 1 | (2 << 6) | (0 << 8)), ("SRC1", V + 1), ("SRC2", V + 5), ("OP_SEL", 0)], None),
            ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 7), ("SRC0", 1 | (3 << 6) | (1 << 8)), ("SRC1", V + 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", 1 | (3 << 6) | (1 << 8)), ("SRC1", V + 1), ("SRC2", V + 7), ("OP_SEL", 8)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("COMPR", 1), ("VSRC0", 4), ("VSRC1", 5), ("DONE", 1), ("VM", 1)], None),
        ]);
        let ms = MsInterface {
            outputs: ms_sig.clone(),
            threads: 32,
            max_vertices: 4,
            max_primitives: 4,
            params: Some(ms_params),
        };
        let psi_ms = PsInterface {
            inputs: ms_sig,
            outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
            input_ena: ena_ms,
            attrs: Some(ps_ms_attrs),
        };
        let ms_t = translate(&ms_code, &Options { mode: Mode::Mesh(ms.clone()), wave64: false, ..Default::default() }).unwrap();
        let ps_ms_t = translate(&ps_ms_code, &Options { mode: Mode::Pixel(psi_ms.clone()), wave64: false, ..Default::default() }).unwrap();
        assert!(ms_t.complete() && ps_ms_t.complete());
        assert!(!ps_ms_t.hlsl.contains("nointerpolation float4 a0"), "r[7]=10 scalar f16 must be linear:\n{}", ps_ms_t.hlsl);
        let dms = translate_mesh(&ms_code, w32, &ms).unwrap().dxil;
        let dps_ms = translate_pixel(&ps_ms_code, w32, &psi_ms).unwrap().dxil;
        validate::validate(&dms).expect("validate packed+scalar f16 MS");
        validate::validate(&dps_ms).expect("validate scalar+packed f16 PS");

        if !super::super::graphics::tests::draw_ready() || dxc::location().is_err() {
            return;
        }
        let verts = [-1.0f32, -1.0, -1.0, 3.0, 3.0, -1.0];
        let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
        let hvs_flat = dxc::compile(&vs_flat_t.hlsl, "main", "vs_6_6", &[]).unwrap();
        let hps_flat = dxc::compile(&ps_flat_t.hlsl, "main", "ps_6_6", &[]).unwrap();
        let flat_hlsl = runner::draw(&hvs_flat, &hps_flat, &layout, &verts, 8, &[], &[], 4, [0.0; 4]).unwrap();
        let flat_dxil = runner::draw(&dvs_flat, &dps_flat, &layout, &verts, 8, &[], &[], 4, [0.0; 4]).unwrap();
        assert_eq!(flat_hlsl[0], [0.5, -1.5, 2.5, -2.5], "flat r[7]=9 HLSL");
        assert_eq!(flat_dxil, flat_hlsl, "flat r[7]=9 Direct-DXIL vs HLSL");

        let hms = dxc::compile(&ms_t.hlsl, "main", "cs_6_6", &[]).unwrap();
        let hps_ms = dxc::compile(&ps_ms_t.hlsl, "main", "ps_6_6", &[]).unwrap();
        let pass_vs = dxc::compile(&emit::vertex_passthrough_for(&ms, Some(&psi_ms.inputs)), "main", "vs_6_6", &[]).unwrap();
        let pass = runner::RecordsPass::Vertices { vertices: emit::passthrough_draw_vertices(&ms) };
        let (ms_hlsl_px, ms_hlsl_rec) = runner::records_draw(&hms, &pass_vs, &hps_ms, pass, D3D12_CULL_MODE_NONE, 1, ms.record_dwords(), &[], &[], 4, [0.0; 4]).unwrap();
        let (ms_dxil_px, ms_dxil_rec) = runner::records_draw(&dms, &pass_vs, &dps_ms, pass, D3D12_CULL_MODE_NONE, 1, ms.record_dwords(), &[], &[], 4, [0.0; 4]).unwrap();
        assert_eq!(ms_hlsl_px[0], [3.5, 1.5, 5.0, 8.0], "MS r[5]=1+3 / PS r[7]=10+26 HLSL");
        assert_eq!(ms_dxil_px, ms_hlsl_px, "MS r[5]=1+3 / PS r[7]=10+26 Direct-DXIL vs HLSL");
        assert_eq!(ms_dxil_rec, ms_hlsl_rec, "MS record dwords Direct-DXIL vs HLSL");
    }

    /// `v_interp_p1ll_f16` writes a 32-bit intermediate on hardware, so it must clear stale upper
    /// 16 bits of `vdst` before `v_interp_p2_f16` (`OP_SEL[3] = 0`) performs a low-16 partial write
    /// (independent of `SV_IsFrontFace`).
    #[test]
    fn gpu_v_interp_p1ll_f16_clears_stale_upper_bits_before_p2_f16() {
        const V: u64 = 256;
        let w32 = KernelOptions { wave64: false, ..ko() };
        let vs_code = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 4)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 5)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 255)], Some(1.5f32.to_bits())),
            ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 8), ("VSRC1", 8), ("VSRC2", 8), ("VSRC3", 8), ("DONE", 1)], None),
        ]);
        let ps_code = prog(&[
            // Pre-populate v4 with stale non-zero upper 16 bits (0xDEAD), then run p1ll_f16 + p2_f16 (lo16).
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 255)], Some(0xDEAD_BEEF)),
            ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0), ("SRC1", V + 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", 0)], None),
            ("V_LSHRREV_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 144), ("VSRC1", 4)], None),
            ("V_AND_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 255), ("VSRC1", 4)], Some(0xFFFF)),
            ("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 5), ("SRC0", V + 5)], None),
            ("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 6), ("SRC0", V + 6)], None),
            ("V_CVT_F32_F16", "ENC_VOP1", &[("VDST", 7), ("SRC0", V + 4)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 5), ("VSRC1", 6), ("VSRC2", 7), ("VSRC3", 5), ("DONE", 1), ("VM", 1)], None),
        ]);
        let vsi = VsInterface {
            inputs: vec![sig("POSITION", 0, 0, 3, 0, 0x3)],
            outputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF), sig("TEXCOORD", 0, 0, 3, 1, 0xF)],
            attr_base: 4,
            params: None,
        };
        let psi = interp_ps_iface(3);
        let vs_t = translate(&vs_code, &Options { mode: Mode::Vertex(vsi.clone()), wave64: false, ..Default::default() }).unwrap();
        let ps_t = translate(&ps_code, &Options { mode: Mode::Pixel(psi.clone()), wave64: false, ..Default::default() }).unwrap();
        assert!(vs_t.complete() && ps_t.complete());
        assert!(ps_t.hlsl.contains("v4 = select(") && ps_t.hlsl.contains(", 0u, v4);"), "expected p1ll_f16 clear in HLSL:\n{}", ps_t.hlsl);
        let dvs = translate_vertex(&vs_code, w32, &vsi).unwrap().dxil;
        let dps = translate_pixel(&ps_code, w32, &psi).unwrap().dxil;
        validate::validate(&dvs).expect("validate VS");
        validate::validate(&dps).expect("validate p1ll_f16 clear PS");

        if !super::super::graphics::tests::draw_ready() || dxc::location().is_err() {
            return;
        }
        let hvs = dxc::compile(&vs_t.hlsl, "main", "vs_6_6", &[]).unwrap();
        let hps = dxc::compile(&ps_t.hlsl, "main", "ps_6_6", &[]).unwrap();
        let verts = [-1.0f32, -1.0, -1.0, 3.0, 3.0, -1.0];
        let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
        let hlsl_px = runner::draw(&hvs, &hps, &layout, &verts, 8, &[], &[], 4, [0.0; 4]).unwrap();
        let dxil_px = runner::draw(&dvs, &dps, &layout, &verts, 8, &[], &[], 4, [0.0; 4]).unwrap();
        // hi16 == 0 (0xDEAD cleared!), lo16 == 0x3E00 (1.5f16), f32 == 1.5
        assert_eq!(hlsl_px[0], [0.0, 0x3E00 as f32, 1.5, 0.0], "p1ll_f16 stale-hi16 clear HLSL");
        assert_eq!(dxil_px, hlsl_px, "p1ll_f16 stale-hi16 clear Direct-DXIL vs HLSL");
    }

    /// Direct-DXIL `POS_FIXED_PT` (`SPI_PS_INPUT_ENA` bit 15) packs `(uint)pos.x & 0xFFFF |
    /// ((uint)pos.y << 16)` and `SV_IsFrontFace` (bit 12) yields `1u` / `0u` (not `0x3F80_0000`),
    /// matching HLSL in IR and on GPU.
    #[test]
    fn direct_ps_pos_fixed_pt_and_front_face_match_hlsl() {
        const V: u64 = 256;
        let w32 = KernelOptions { wave64: false, ..ko() };
        // input_ena = 0x9002: bit 1 (v0..v1), bit 12 front face (v2), bit 15 POS_FIXED_PT (v3)
        let ps_code = prog(&[
            ("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 2)], None),
            ("V_AND_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 255), ("VSRC1", 3)], Some(0xFFFF)),
            ("V_LSHRREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 144), ("VSRC1", 3)], None),
            ("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 5), ("SRC0", V + 5)], None),
            ("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 6), ("SRC0", V + 6)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
        ]);
        let psi = PsInterface {
            inputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF)],
            outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
            input_ena: 0x9002,
            attrs: None,
        };
        let ps_t = translate(&ps_code, &Options { mode: Mode::Pixel(psi.clone()), wave64: false, ..Default::default() }).unwrap();
        assert!(ps_t.complete(), "{:?}", ps_t.unsupported_why);
        assert!(ps_t.hlsl.contains("uint v2 = xi.ucl_ff ? 1u : 0u;"), "HLSL front-face must be 1u:\n{}", ps_t.hlsl);
        let dps = translate_pixel(&ps_code, w32, &psi).unwrap().dxil;
        validate::validate(&dps).expect("validate POS_FIXED_PT + front-face PS");
        if dxc::create_instance().is_some() {
            let ir = validate::disassemble(&dps).expect("disasm POS_FIXED_PT + front-face PS");
            assert!(ir.contains("fptoui float"), "expected POS_FIXED_PT fptoui in DXIL IR:\n{ir}");
            assert!(!ir.contains("1065353216"), "SV_IsFrontFace must not load 0x3F80_0000:\n{ir}");
        }

        if !super::super::graphics::tests::draw_ready() || dxc::location().is_err() {
            return;
        }
        let vs_code = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 4)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 5)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1)], None),
        ]);
        let vsi = VsInterface {
            inputs: vec![sig("POSITION", 0, 0, 3, 0, 0x3)],
            outputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF)],
            attr_base: 4,
            params: None,
        };
        let vs_t = translate(&vs_code, &Options { mode: Mode::Vertex(vsi.clone()), wave64: false, ..Default::default() }).unwrap();
        let hvs = dxc::compile(&vs_t.hlsl, "main", "vs_6_6", &[]).unwrap();
        let hps = dxc::compile(&ps_t.hlsl, "main", "ps_6_6", &[]).unwrap();
        let dvs = translate_vertex(&vs_code, w32, &vsi).unwrap().dxil;
        let verts = [-1.0f32, -1.0, -1.0, 3.0, 3.0, -1.0];
        let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
        let hlsl_px = runner::draw(&hvs, &hps, &layout, &verts, 8, &[], &[], 4, [0.0; 4]).unwrap();
        let dxil_px = runner::draw(&dvs, &dps, &layout, &verts, 8, &[], &[], 4, [0.0; 4]).unwrap();
        assert_eq!(dxil_px, hlsl_px, "POS_FIXED_PT + front-face Direct-DXIL vs HLSL");
        for y in 0..4usize {
            for x in 0..4usize {
                assert_eq!(dxil_px[y * 4 + x], [1.0, x as f32, y as f32, 0.0], "pixel ({x}, {y})");
            }
        }
    }

    /// Both real-world `r[5] == r[1]` packed-f16 PS failure shapes (`lo=1, r5=1` with split
    /// `reg 1` `0x3+0xc` + unlisted `reg 2`; and `lo=0, r5=0` with split `reg 0` `0x3+0xc` +
    /// unlisted `reg 1`) must resolve `v_interp_p2_f16` (`SRC0 = 0x80/0x180/0xc0/0x1c0`) to the
    /// exact unlisted semantic (`a2` / `TEXCOORD1`) and component (`0..3`) in both HLSL and
    /// Direct-DXIL.
    #[test]
    fn ps_f16_pool_paired_split_and_zero_lo_emit_exact_semantic_in_both_backends() {
        use crate::gpu::recomp::resolve_ps_packed_f16_pairs;
        let w32 = KernelOptions { wave64: false, ..ko() };
        let cases: &[(&str, u32, u8)] = &[
            ("lo1_r5_1", 1, 1),
            ("lo0_r5_0", 0, 0),
        ];
        for &(label, lo, spi) in cases {
            let inputs = vec![
                sig("SV_Position", 0, 1, 3, 9, 0xF),
                sig("TEXCOORD", 0, 0, 6, lo, 0x3),      // a0: lo .xy
                sig("TEXCOORD", 7, 0, 6, lo, 0xC),      // a1: lo .zw
                sig("TEXCOORD", 1, 0, 6, lo + 1, 0xF),  // a2: unlisted hi .xyzw
            ];
            let pf = fssm_ps_table(0xB02, &[[6, lo as u8, 0x3, 0, 0, lo as u8, spi, 26]]);
            let (ena, mut attrs) = ps_input_table(&pf).unwrap_or_else(|| panic!("{label}: ps_input_table"));
            resolve_ps_packed_f16_pairs(&mut attrs, &inputs);
            assert_eq!(attrs[0].hi_register, Some((lo + 1) as u8), "{label}: hi_register");
            let psi = PsInterface {
                inputs,
                outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
                input_ena: ena,
                attrs: Some(attrs),
            };
            // attr=0, chan=2 high=0 (0x80 -> a2[0]), chan=2 high=1 (0x180 -> a2[1]),
            // chan=3 high=0 (0xc0 -> a2[2]), chan=3 high=1 (0x1c0 -> a2[3])
            let ps_code = prog(&[
                ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0x80), ("SRC1", 256)], None),
                ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0x80), ("SRC1", 257)], None),
                ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", 0x180), ("SRC1", 256)], None),
                ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", 0x180), ("SRC1", 257)], None),
                ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 6), ("SRC0", 0xC0), ("SRC1", 256)], None),
                ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 6), ("SRC0", 0xC0), ("SRC1", 257)], None),
                ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 7), ("SRC0", 0x1C0), ("SRC1", 256)], None),
                ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 7), ("SRC0", 0x1C0), ("SRC1", 257)], None),
                ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
            ]);
            let pt = translate(&ps_code, &Options { mode: Mode::Pixel(psi.clone()), wave64: false, ..Default::default() }).unwrap();
            assert!(pt.complete(), "{label}: {:?}", pt.unsupported_why);
            assert!(pt.hlsl.contains("float4 a2 : TEXCOORD1;"), "{label} missing a2 semantic:\n{}", pt.hlsl);
            for c in 0..4 {
                assert!(pt.hlsl.contains(&format!("xi.a2[{c}]")), "{label} missing xi.a2[{c}]:\n{}", pt.hlsl);
            }
            let dps = translate_pixel(&ps_code, w32, &psi).unwrap().dxil;
            validate::validate(&dps).unwrap_or_else(|e| panic!("{label} validate: {e}"));
            if dxc::create_instance().is_some() {
                let ir = validate::disassemble(&dps).unwrap_or_else(|e| panic!("{label} disasm: {e}"));
                // Input signature IDs: 0=SV_Position, 1=a0(TEXCOORD0), 2=a1(TEXCOORD7), 3=a2(TEXCOORD1)
                for c in 0..4 {
                    assert!(
                        ir.contains(&format!("call float @dx.op.loadInput.f32(i32 4, i32 3, i32 0, i8 {c},")),
                        "{label} missing Direct-DXIL loadInput for a2(sig 3) comp {c}:\n{ir}"
                    );
                }
            }
        }
    }

    /// `#2176` P1 Early-Z gate:
    /// - Default (`quad_sample_mask = false`): opaque pixel shaders emit ZERO `io[122..=123]`
    ///   loads and ZERO `@dx.op.discard` calls, preserving 100% hardware Early-Z.
    /// - Specialized (`quad_sample_mask = true`): pixel shaders read `io[122..=123]` (`byte 488`),
    ///   index the 2x2 quad cell via `SV_Position.xy`, emit `@dx.op.discard`, and mask `SV_Coverage`
    ///   when declared, while validating cleanly with `dxil.dll`.
    #[test]
    fn ps_dxil_wires_quad_sample_mask_to_discard_and_coverage() {
        let plain_ps = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 242)], None), // 1.0f
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 4), ("VSRC2", 4), ("VSRC3", 4), ("DONE", 1), ("VM", 1)], None),
        ]);
        let cov_ps = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 242)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 131)], None), // sample mask 3
            ("EXP", "ENC_EXP", &[("TGT", 8), ("EN", 0x5), ("VSRC0", 4), ("VSRC2", 5)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 4), ("VSRC2", 4), ("VSRC3", 4), ("DONE", 1), ("VM", 1)], None),
        ]);
        let plain_iface = PsInterface {
            inputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF)],
            outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
            input_ena: 0,
            attrs: None,
        };
        let cov_iface = PsInterface {
            inputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF)],
            outputs: vec![
                sig("SV_Target", 0, 64, 3, 0, 0xF),
                sig("SV_Depth", 0, 65, 3, 0, 0x1),
                sig("SV_Coverage", 0, 66, 1, 0, 0x1),
            ],
            input_ena: 0,
            attrs: None,
        };
        let quad_off = (crate::gpu::recomp::IO_QUAD_SAMPLE_MASK_LO * 4).to_string();

        // 1. Default (`quad_sample_mask = false`): plain opaque PS MUST emit NO `@dx.op.discard`
        //    and NO `io[122..=123]` load -> 100% hardware Early-Z preserved!
        let k_default = translate_pixel(&plain_ps, ko(), &plain_iface).expect("default plain_ps");
        validate::validate(&k_default.dxil).expect("validate default plain_ps");
        if dxc::create_instance().is_some() {
            let ir = validate::disassemble(&k_default.dxil).expect("disasm default plain_ps");
            assert!(
                !ir.contains("dx.op.discard"),
                "default full-mask opaque PS MUST NOT emit dx.op.discard (preserves Early-Z):\n{ir}"
            );
            assert!(
                !ir.contains(&format!("i32 {quad_off}, i32 undef, i8 3, i32 4")),
                "default full-mask opaque PS MUST NOT load io[122..=123]:\n{ir}"
            );
        }

        // 2. Specialized (`quad_sample_mask = true`): wires `io[122..=123]` + `SV_Position.xy`
        //    to `@dx.op.discard` and `SV_Coverage` AND!
        for (label, code, iface, expect_cov) in [
            ("plain_ps", &plain_ps, &plain_iface, false),
            ("cov_ps", &cov_ps, &cov_iface, true),
        ] {
            let k = super::super::kernel::translate_pixel_with(code, ko(), iface, 0, true).unwrap_or_else(|e| panic!("{label}: {e}"));
            validate::validate(&k.dxil).unwrap_or_else(|e| panic!("{label} validate: {e}"));
            if dxc::create_instance().is_some() {
                let ir = validate::disassemble(&k.dxil).unwrap_or_else(|e| panic!("{label} disasm: {e}"));
                assert!(
                    ir.contains(&format!("i32 {quad_off}, i32 undef, i8 3, i32 4")),
                    "{label}: expected rawBufferLoad of io[122..=123] at byte offset {quad_off}:\n{ir}"
                );
                assert!(
                    ir.contains("call float @dx.op.loadInput.f32(i32 4, i32 0, i32 0, i8 0,")
                        && ir.contains("call float @dx.op.loadInput.f32(i32 4, i32 0, i32 0, i8 1,"),
                    "{label}: expected SV_Position.xy loadInput:\n{ir}"
                );
                assert!(ir.contains("call void @dx.op.discard(i32 82,"), "{label}: expected dx.op.discard:\n{ir}");
                if expect_cov {
                    assert!(ir.contains("and i32") && ir.contains("65535"), "{label}: expected mask16 coverage AND:\n{ir}");
                }
            }
        }
    }

    #[test]
    fn ps_compact_link_unpacks_flat_f16_const_zero_and_linear_inputs() {
        use std::collections::BTreeMap;
        use std::sync::Arc;
        use super::super::graphics::{CompType as GCt, Interp};
        use super::super::lower_direct_mesh::{
            translate_pixel_with_compact_link, DmCompactLink, DmCompactOutComp, DmCompactRow, DmConvKind,
            DmPsChannelSrc,
        };
        use crate::gpu::recomp::PsAttr;

        const V: u64 = 256;
        let ps = PsInterface {
            inputs: vec![
                sig("SV_Position", 0, 1, 3, 0, 0xF),
                sig("TEXCOORD", 0, 0, 6, 1, 0xF), // slot 0: flat packed f16 (x/y packed 2:1, z ConstZero)
                sig("TEXCOORD", 1, 0, 1, 2, 0xF), // slot 1: flat uint (x Direct U32)
                sig("TEXCOORD", 2, 0, 3, 3, 0xF), // slot 2: linear f32 (x Direct F32, y ConstZero)
                sig("TEXCOORD", 3, 0, 3, 4, 0xF), // slot 3: completely dead
            ],
            outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
            input_ena: 0x302,
            attrs: Some(vec![
                PsAttr { kind: 6, register: 1, hi_register: None, mask: 0xF, spi_slot: 0, flags: 25, flat: true },
                PsAttr { kind: 6, register: 2, hi_register: None, mask: 0xF, spi_slot: 1, flags: 1, flat: true },
                PsAttr { kind: 6, register: 3, hi_register: None, mask: 0xF, spi_slot: 2, flags: 2, flat: false },
                PsAttr { kind: 6, register: 4, hi_register: None, mask: 0xF, spi_slot: 3, flags: 2, flat: false },
            ]),
        };

        let mut ps_map = BTreeMap::new();
        ps_map.insert((0, 0), DmPsChannelSrc::PackedF16 { row_idx: 0, col: 0, hi_half: false });
        ps_map.insert((0, 1), DmPsChannelSrc::PackedF16 { row_idx: 0, col: 0, hi_half: true });
        ps_map.insert((0, 2), DmPsChannelSrc::ConstZero);
        ps_map.insert((1, 0), DmPsChannelSrc::Direct { row_idx: 0, col: 1, orig_ct: 1, row_ct: GCt::U32 });
        ps_map.insert((2, 0), DmPsChannelSrc::Direct { row_idx: 1, col: 0, orig_ct: 3, row_ct: GCt::F32 });
        ps_map.insert((2, 1), DmPsChannelSrc::ConstZero);

        let link = Arc::new(DmCompactLink {
            rows: vec![
                DmCompactRow {
                    index: 0,
                    ct: GCt::U32,
                    interp: Interp::Constant,
                    cols: 2,
                    comps: vec![
                        DmCompactOutComp::PackedF16Pair {
                            lo: (1, 0, DmConvKind::ToF16Bits),
                            hi: Some((1, 1, DmConvKind::ToF16Bits)),
                        },
                        DmCompactOutComp::Single { reg: 2, chan: 0, conv: DmConvKind::Raw },
                    ],
                },
                DmCompactRow {
                    index: 1,
                    ct: GCt::F32,
                    interp: Interp::Linear,
                    cols: 1,
                    comps: vec![DmCompactOutComp::Single { reg: 3, chan: 0, conv: DmConvKind::Raw }],
                },
            ],
            ps_map,
            orig_rows: 5,
            compact_rows: 3,
            ps_live_channels: 6,
            ms_live_channels: 4,
            f16_row_bytes: 16,
            digest: 0x1234_5678,
        });

        let ps_code = prog(&[
            // attr 0 (flat packed f16):
            // - chan 0 high 0 -> (0,0) lo16 into v4[15:0]; chan 1 high 0 -> (0,2) ConstZero into v4[31:16]
            // - chan 0 high 1 -> (0,1) hi16 (>> 16) into v5[15:0] (cannot fold back with lo16)
            ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0), ("SRC1", V)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0x40), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", 8)], None),
            ("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", 0x100), ("SRC1", V)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", 0x100), ("SRC1", V + 1), ("SRC2", V + 5), ("OP_SEL", 0)], None),
            // attr 1 (flat uint): mov -> (1,0) Direct U32
            ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 2), ("ATTR", 1), ("ATTRCHAN", 0)], None),
            // attr 2 (linear f32): p2 -> (2,0) Direct F32 into v7, (2,1) ConstZero into v8
            ("V_INTERP_P1_F32", "ENC_VINTRP", &[("VDST", 7), ("VSRC", 0), ("ATTR", 2), ("ATTRCHAN", 0)], None),
            ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 7), ("VSRC", 1), ("ATTR", 2), ("ATTRCHAN", 0)], None),
            ("V_INTERP_P1_F32", "ENC_VINTRP", &[("VDST", 8), ("VSRC", 0), ("ATTR", 2), ("ATTRCHAN", 1)], None),
            ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 8), ("VSRC", 1), ("ATTR", 2), ("ATTRCHAN", 1)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
        ]);

        let w32 = KernelOptions { wave64: false, ..ko() };
        let k = translate_pixel_with_compact_link(&ps_code, w32, &ps, &[], 0, false, link)
            .expect("translate compact PS");
        validate::validate(&k.dxil).expect("validate compact PS");

        let (isg, _) = crate::gpu::dxbc::signatures(&k.dxil);
        let tex: Vec<(u32, u32, u8)> = isg
            .iter()
            .filter(|e| e.name == "TEXCOORD")
            .map(|e| (e.index, e.component_type, e.mask))
            .collect();
        assert_eq!(
            tex,
            vec![(0, 1, 0x3), (1, 3, 0x1)],
            "compact PS ISG1 must declare only the 2 dense TEXCOORD rows (uint2 flat + float1 linear)"
        );

        if dxc::create_instance().is_some() {
            let ir = validate::disassemble(&k.dxil).expect("disasm compact PS");
            // Sig IDs: 0 = SV_Position, 1 = TEXCOORD0 (uint2), 2 = TEXCOORD1 (float1).
            assert!(
                ir.contains("call i32 @dx.op.loadInput.i32(i32 4, i32 1, i32 0, i8 0,"),
                "expected PackedF16 load from compact TEXCOORD0.x:\n{ir}"
            );
            assert!(
                ir.contains("lshr i32") && ir.contains(", 16"),
                "expected hi-half >> 16 unpack for PackedF16:\n{ir}"
            );
            assert!(
                ir.contains("call i32 @dx.op.loadInput.i32(i32 4, i32 1, i32 0, i8 1,"),
                "expected Direct U32 load from compact TEXCOORD0.y:\n{ir}"
            );
            assert!(
                ir.contains("call float @dx.op.loadInput.f32(i32 4, i32 2, i32 0, i8 0,"),
                "expected Direct F32 load from compact TEXCOORD1.x:\n{ir}"
            );
            assert!(
                !ir.contains("i32 4, i32 3,") && !ir.contains("i32 4, i32 4,"),
                "dead inputs and ConstZero channels must not emit loadInput:\n{ir}"
            );
        }
    }
}

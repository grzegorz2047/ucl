//! Graphics exports, pixel attribute interpolation, rect-list GS, and mesh/vertex passthrough shaders.

use super::*;

impl Em {
    pub(super) fn export(&mut self, d: &Decoded) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let (en, tgt, compr) = (f("EN"), f("TGT"), f("COMPR") != 0);
        let srcs: Vec<String> = (0..4).map(|i| self.vreg(f(&format!("VSRC{i}")))).collect();
        if !matches!(self.opt.mode, Mode::Kernel) {
            return self.export_graphics(d, en, tgt, compr, &srcs);
        }
        let act = self.act();
        let mut st = Vec::new();
        for c in 0..4u64 {
            let val = if compr {
                let r = &srcs[(c / 2) as usize];
                if c % 2 == 0 {
                    format!("({r} & 0xFFFFu)")
                } else {
                    format!("({r} >> 16)")
                }
            } else {
                srcs[c as usize].clone()
            };
            let bit = if compr { 1 << (c / 2 * 2) | 2 << (c / 2 * 2) } else { 1 << c };
            if en & bit == 0 {
                continue;
            }
            st.push(format!("res.Store(({}u + (({tgt}u * {}u + ucl_hw_lane) * 4u + {c}u)) * 4u, {val});", KERNEL_EXPORTS, KERNEL_LANES));
        }
        if !st.is_empty() {
            self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
        }
        Ok(())
    }

    /// Raw component `c` of an export (compressed: 16-bit halves of two registers).
    fn exp_comp(srcs: &[String], compr: bool, c: usize) -> String {
        if compr {
            let r = &srcs[c / 2];
            if c % 2 == 0 {
                format!("({r} & 0xFFFFu)")
            } else {
                format!("({r} >> 16)")
            }
        } else {
            srcs[c].clone()
        }
    }

    fn export_graphics(&mut self, d: &Decoded, en: u64, tgt: u64, compr: bool, srcs: &[String]) -> Result<(), &'static str> {
        let act = self.act();
        let done = rdna2::field_value(d.enc, &d.words, "DONE") == Some(1);
        let vm = rdna2::field_value(d.enc, &d.words, "VM") == Some(1);
        let enabled = |c: usize| if compr { en >> (c / 2 * 2) & 3 != 0 } else { en >> c & 1 == 1 };
        let mut st = Vec::new();
        match (&self.opt.mode, tgt) {
            (Mode::Vertex(_), 12) => {
                for c in 0..4 {
                    if enabled(c) {
                        st.push(format!("xo.pos[{c}] = asfloat({});", Self::exp_comp(srcs, compr, c)));
                    }
                }
            }
            (Mode::Vertex(vs), 13) if vs.outputs.iter().any(|e| matches!(e.system_value, 4 | 5)) => {
                // the misc vector, exported right after the position when the VS has a layer or
                // viewport index: layer in z[10:0], viewport index in z[19:16] (`out_struct`)
                if enabled(2) {
                    let z = Self::exp_comp(srcs, compr, 2);
                    if vs.outputs.iter().any(|e| e.system_value == 4) {
                        st.push(format!("xo.ucl_layer = {z} & 0x7FFu;"));
                    }
                    if vs.outputs.iter().any(|e| e.system_value == 5) {
                        st.push(format!("xo.ucl_viewport = ({z} >> 16) & 0xFu;"));
                    }
                }
            }
            (Mode::Vertex(vs), 13..=15) => {
                // `exp pos1` carries the misc vector when layer/viewport/VRS/pointsize is exported;
                // clip/cull vectors occupy the last `n_clip` exported pos slots (`pos_clip_base`).
                for (j, comp_idx, chan) in pos_clip_exports(&vs.outputs, self.pos_clip_base, tgt) {
                    if enabled(chan) {
                        let e = ranked(&vs.outputs, true)[j];
                        let n = out_comps(e);
                        let v = Self::exp_comp(srcs, compr, chan);
                        let v = if e.component_type == 3 { format!("asfloat({v})") } else { format!("{v}") };
                        let comp = if n == 1 { String::new() } else { format!("[{comp_idx}]") };
                        st.push(format!("xo.p{j}{comp} = {v};"));
                    }
                }
            }
            (Mode::Vertex(vs), 32..=63) => {
                // param N is a register (or packed f16 register pair): channel c goes to component
                // c of every element there
                let k = (tgt - 32) as usize;
                let params = ranked(&vs.outputs, true);
                let Some(param) = output_param(&vs.outputs, vs.params.as_deref(), k) else {
                    self.line("/* param without an OSG1 element (dummy) */");
                    return Ok(());
                };
                let mut emit_packed = |reg: u32, dword_base: usize| {
                    for j in elements_at(&vs.outputs, true, reg) {
                        let e = params[j];
                        let start = output_comp_start(e);
                        let n = out_comps(e);
                        for comp_idx in 0..n {
                            let chan = start + comp_idx;
                            if chan >= 4 {
                                continue;
                            }
                            let dword = dword_base + chan / 2;
                            if en >> dword & 1 == 0 {
                                continue;
                            }
                            let r = &srcs[dword];
                            let raw16 = if chan % 2 == 0 { format!("({r} & 0xFFFFu)") } else { format!("({r} >> 16)") };
                            let comp = if n == 1 { String::new() } else { format!("[{comp_idx}]") };
                            st.push(format!("xo.p{j}{comp} = f16tof32({raw16});"));
                        }
                    }
                };
                match param.packing {
                    ParamPacking::PackedF16 => {
                        emit_packed(param.register, 0);
                        if let Some(hi) = param.hi_register {
                            emit_packed(hi, 2);
                        }
                    }
                    ParamPacking::UnpackedF16 => {
                        for j in elements_at(&vs.outputs, true, param.register) {
                            let e = params[j];
                            let start = output_comp_start(e);
                            let n = out_comps(e);
                            for comp_idx in 0..n {
                                let chan = start + comp_idx;
                                if chan < 4 && enabled(chan) {
                                    let raw = Self::exp_comp(srcs, compr, chan);
                                    let comp = if n == 1 { String::new() } else { format!("[{comp_idx}]") };
                                    st.push(format!("xo.p{j}{comp} = f16tof32({raw} & 0xFFFFu);"));
                                }
                            }
                        }
                    }
                    ParamPacking::Raw32 => {
                        for j in elements_at(&vs.outputs, true, param.register) {
                            let e = params[j];
                            let start = output_comp_start(e);
                            let n = out_comps(e);
                            for comp_idx in 0..n {
                                let chan = start + comp_idx;
                                if chan < 4 && enabled(chan) {
                                    let raw = Self::exp_comp(srcs, compr, chan);
                                    let v = match (e.component_type, compr) {
                                        (3 | 6, true) => format!("f16tof32({raw})"),
                                        (3 | 6, false) => format!("asfloat({raw})"),
                                        (2 | 5, true) => format!("(((int)({raw} << 16)) >> 16)"),
                                        (2 | 5, false) => format!("(int){raw}"),
                                        (_, _) => raw,
                                    };
                                    let comp = if n == 1 { String::new() } else { format!("[{comp_idx}]") };
                                    st.push(format!("xo.p{j}{comp} = {v};"));
                                }
                            }
                        }
                    }
                }
                if st.is_empty() {
                    self.line("/* param without an OSG1 element (dummy) */");
                    return Ok(());
                }
            }
            (Mode::Pixel(ps), 0..=7) => {
                if let Some(sv_target) = self.ps_mrt_map[tgt as usize] {
                    if let Some(e) = ps.outputs.iter().find(|e| e.system_value == 64 && e.index == sv_target) {
                        for c in 0..4 {
                            if !enabled(c) {
                                continue;
                            }
                            let raw = Self::exp_comp(srcs, compr, c);
                            let v = match (e.component_type, compr) {
                                (3 | 6, true) => format!("f16tof32({raw})"),
                                (3 | 6, false) => format!("asfloat({raw})"),
                                (2 | 5, true) => format!("(((int)({raw} << 16)) >> 16)"),
                                (2 | 5, false) => format!("(int){raw}"),
                                (_, _) => raw,
                            };
                            st.push(format!("xo.t{sv_target}[{c}] = {v};"));
                        }
                    } else {
                        self.line("/* export to an undeclared SV_Target */");
                    }
                } else {
                    self.line("/* export to an undeclared SV_Target */");
                }
            }
            (Mode::Pixel(ps), 8) => {
                if en & 1 == 1 && ps.outputs.iter().any(|e| matches!(e.system_value, 65 | 67 | 68)) {
                    st.push(format!("xo.ucl_depth = asfloat({});", srcs[0]));
                }
                // the sample mask: z of the 32-bit formats, VSRC1 [15:0] of the compressed one
                // (Mesa, ac_nir_lower_ps_late.c, emit_ps_mrtz_export)
                if enabled(2) && ps.outputs.iter().any(|e| e.system_value == 66) {
                    self.ps_writes_mask = true;
                    st.push(format!("xo.ucl_mask = {};", Self::exp_comp(srcs, compr, 2)));
                }
            }
            (Mode::Pixel(_), 9) => {}
            (Mode::Mesh(_), 12) => {
                for c in 0..4 {
                    if enabled(c) {
                        st.push(format!("if (ucl_vok) res.Store((ucl_vtx + {c}u) * 4u, {});", Self::exp_comp(srcs, compr, c)));
                    }
                }
            }
            (Mode::Mesh(ms), 13..=15) => {
                for (j, comp_idx, chan) in pos_clip_exports(&ms.outputs, self.pos_clip_base, tgt) {
                    if enabled(chan) {
                        st.push(format!(
                            "if (ucl_vok) res.Store((ucl_vtx + {}u) * 4u, {});",
                            4 * (j + 1) + comp_idx,
                            Self::exp_comp(srcs, compr, chan)
                        ));
                    }
                }
            }
            (Mode::Mesh(ms), 32..=63) => {
                // param N is a register (or packed f16 register pair): its record slot is that of
                // every element there (packed clip/cull elements store their mask span starting at
                // component 0 to match the passthrough and `Mode::Vertex`)
                let k = (tgt - 32) as usize;
                let params = ranked(&ms.outputs, true);
                let Some(param) = output_param(&ms.outputs, ms.params.as_deref(), k) else {
                    self.line("/* param without an OSG1 element (dummy) */");
                    return Ok(());
                };
                let mut emit_packed = |reg: u32, dword_base: usize| {
                    for j in elements_at(&ms.outputs, true, reg) {
                        let e = params[j];
                        let start = output_comp_start(e);
                        let n = out_comps(e);
                        for comp_idx in 0..n {
                            let chan = start + comp_idx;
                            if chan >= 4 {
                                continue;
                            }
                            let dword = dword_base + chan / 2;
                            if en >> dword & 1 == 0 {
                                continue;
                            }
                            let r = &srcs[dword];
                            let raw16 = if chan % 2 == 0 { format!("({r} & 0xFFFFu)") } else { format!("({r} >> 16)") };
                            st.push(format!(
                                "if (ucl_vok) res.Store((ucl_vtx + {}u) * 4u, asuint(f16tof32({raw16})));",
                                4 * (j + 1) + comp_idx,
                            ));
                        }
                    }
                };
                match param.packing {
                    ParamPacking::PackedF16 => {
                        emit_packed(param.register, 0);
                        if let Some(hi) = param.hi_register {
                            emit_packed(hi, 2);
                        }
                    }
                    ParamPacking::UnpackedF16 => {
                        for j in elements_at(&ms.outputs, true, param.register) {
                            let e = params[j];
                            let start = output_comp_start(e);
                            let n = out_comps(e);
                            for comp_idx in 0..n {
                                let chan = start + comp_idx;
                                if chan < 4 && enabled(chan) {
                                    let raw = Self::exp_comp(srcs, compr, chan);
                                    st.push(format!(
                                        "if (ucl_vok) res.Store((ucl_vtx + {}u) * 4u, asuint(f16tof32({raw} & 0xFFFFu)));",
                                        4 * (j + 1) + comp_idx,
                                    ));
                                }
                            }
                        }
                    }
                    ParamPacking::Raw32 => {
                        for j in elements_at(&ms.outputs, true, param.register) {
                            let e = params[j];
                            let start = output_comp_start(e);
                            let n = out_comps(e);
                            for comp_idx in 0..n {
                                let chan = start + comp_idx;
                                if chan < 4 && enabled(chan) {
                                    let raw = Self::exp_comp(srcs, compr, chan);
                                    let v = match (e.component_type, compr) {
                                        (3 | 6, true) => format!("asuint(f16tof32({raw}))"),
                                        (2 | 5, true) => format!("(uint)(((int)({raw} << 16)) >> 16)"),
                                        _ => raw,
                                    };
                                    st.push(format!(
                                        "if (ucl_vok) res.Store((ucl_vtx + {}u) * 4u, {v});",
                                        4 * (j + 1) + comp_idx,
                                    ));
                                }
                            }
                        }
                    }
                }
                if st.is_empty() {
                    self.line("/* param without an OSG1 element (dummy) */");
                    return Ok(());
                }
            }
            (Mode::Mesh(_), 20) => st.push(format!("if (ucl_pok) res.Store(ucl_prm * 4u, {});", srcs[0])),
            (Mode::Mesh(_), 9) => {}
            _ => return Err("export target"),
        }
        if !st.is_empty() {
            self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
        }
        if matches!(self.opt.mode, Mode::Pixel(_)) {
            if self.has_ps_vm {
                if vm {
                    self.ps_done = true;
                    self.line(&format!("ucl_live = ({act});"));
                }
            } else if done {
                self.ps_done = true;
                self.line(&format!("if ({act}) ucl_live = true;"));
            }
        }
        Ok(())
    }

    /// (vdst, I/J VGPR or interp_mov parameter, attribute, channel, f16 high-half bit)
    fn interp_fields(d: &Decoded) -> (u64, u64, u64, u64, u64) {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        if d.enc.name == "ENC_VINTRP" {
            (f("VDST"), f("VSRC"), f("ATTR"), f("ATTRCHAN"), 0)
        } else {
            let s0 = f("SRC0");
            let s1 = f("SRC1");
            (f("VDST"), if s1 >= 256 { s1 - 256 } else { s1 }, s0 & 0x3F, (s0 >> 6) & 3, (s0 >> 8) & 1)
        }
    }

    /// v_interp_*: attributes come interpolated from the PC rasteriser (PS mode).
    pub(super) fn interp(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let Mode::Pixel(ps) = &self.opt.mode else { return Err("interpolation outside PS") };
        let (vdst, ij, attr, chan, high) = Self::interp_fields(d);
        if matches!(name, "v_interp_p1ll_f16" | "v_interp_p1lv_f16") {
            // Hardware writes a 32-bit f32 intermediate into `vdst`, overwriting its upper 16
            // bits before `v_interp_p2_f16` performs a 16-bit partial write. Clear `vdst` before
            // input lookup (p1ll/p1lv never load an input) so stale upper bits cannot survive.
            let act = self.act();
            let v = self.vreg(vdst);
            self.line(&format!("{v} = select({act}, 0u, {v});"));
            return Ok(());
        }
        let (slot, comp) = if name == "v_interp_p2_f16" {
            if let Some(target) = ps_interp_f16_target(ps, attr as usize, chan as usize, high as usize) {
                target
            } else if let Some(slot) = ps_attribute_slot(ps, attr as usize, chan as usize) {
                use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
                static FALLBACKS: AtomicUsize = AtomicUsize::new(0);
                let n = FALLBACKS.fetch_add(1, Relaxed) + 1;
                if n <= 16 {
                    crate::xlog_warn!(
                        "recomp: {name} fell back to (slot={slot}, chan={chan}) for attr={attr} high={high} (fallback #{n})"
                    );
                }
                (slot, chan as usize)
            } else {
                return Err("attribute outside ISG1");
            }
        } else {
            let Some(slot) = ps_attribute_slot(ps, attr as usize, chan as usize) else {
                return Err("attribute outside ISG1");
            };
            (slot, chan as usize)
        };
        let mov_fp16 = name == "v_interp_mov_f32" && ps_mov_is_fp16(ps, attr as usize, slot);
        let src = format!("xi.a{slot}[{comp}]");
        let act = self.act();
        match name {
            "v_interp_p1_f32" => {
                self.line("/* first half of the interpolation – p2 produces the value */");
            }
            "v_interp_p2_f32" => {
                let v = self.vreg(vdst);
                // P2 supplies a floating-point interpolation result.
                self.line(&format!("{v} = select({act}, asuint((float){src}), {v});"));
            }
            "v_interp_mov_f32" => {
                if ij != 2 {
                    return Err("v_interp_mov p10/p20");
                }
                let v = self.vreg(vdst);
                if mov_fp16 {
                    // Flat unpacked `float16` (`r[7] == 9`): producer unpacked via `f16tof32`, so
                    // round-trip back to the exact low-16-bit half (`hi16 = 0`).
                    let h = to_f16_rounded_expr(false, &format!("(float){src}"));
                    self.line(&format!("{v} = select({act}, {h}, {v});"));
                } else {
                    // P0 loads the parameter word, including integer selector bits (#249).
                    self.line(&format!("{v} = select({act}, asuint({src}), {v});"));
                }
            }
            "v_interp_p2_f16" => {
                let v = self.vreg(vdst);
                let hi = rdna2::field_value(d.enc, &d.words, "OP_SEL").unwrap_or(0) >> 3 & 1 == 1;
                let h = to_f16_expr(self.dynamic_f16_rm, &format!("(float){src}"));
                let e = if hi { format!("({v} & 0xFFFFu) | ({h} << 16)") } else { format!("({v} & 0xFFFF0000u) | {h}") };
                self.line(&format!("{v} = select({act}, {e}, {v});"));
            }
            _ => return Err("interpolation"),
        }
        Ok(())
    }
}

/// Vertex output struct shared by the VS mode and the mesh pass-through: SV_Position, then
/// the params in `exp param` order (non-system OSG1 elements, then clip/cull distances), then
/// the layer / viewport index when the VS has them (from the misc vector, `exp pos1`; last, so
/// the params keep their places in the signature).
pub(super) fn out_struct(h: &mut String, name: &str, outputs: &[SigElement]) {
    let _ = writeln!(h, "struct {name} {{\n    float4 pos : SV_Position;");
    for (k, e) in ranked(outputs, true).iter().enumerate() {
        let n = out_comps(e);
        let ty = if n == 1 { hlsl_type(e).to_string() } else { format!("{}{n}", hlsl_type(e)) };
        let _ = writeln!(h, "    {ty} p{k} : {};", e.semantic());
    }
    if outputs.iter().any(|e| e.system_value == 4) {
        h.push_str("    uint ucl_layer : SV_RenderTargetArrayIndex;\n");
    }
    if outputs.iter().any(|e| e.system_value == 5) {
        h.push_str("    uint ucl_viewport : SV_ViewportArrayIndex;\n");
    }
    h.push_str("};\n");
}

/// Geometry shader for the console's rect lists (IASetPrimitiveTopology 17, AMD's
/// DI_PT_RECTLIST; PSO topology type 19) behind a translated VS with these outputs: the PC has
/// no such topology, the draw arrives as a triangle list and each rect's three vertices come
/// here. They are three corners of a screen-aligned rectangle (AMD PAL, `palCmdBuffer.h`:
/// "Each rect is three 2D axis-aligned rectangle vertices"), and the corner between the other
/// two is not always the same vertex: Mesa's radeonsi blits send (x1,y1), (x1,y2), (x2,y1) – v0
/// – and xf86-video-ati's r600 EXA (x1,y1), (x1,y2), (x2,y2) – v1. The corner is the vertex
/// sharing x with one of the others and y with the other; the fourth vertex is the opposite
/// corner, `a + b - corner`, with every float output taken the same way (both drivers' texture
/// coordinates rely on the implied corner continuing them linearly).
///
/// For rotated or perspective-projected 3D quads (where clip `w` differs across vertices or edges
/// are not screen-axis-aligned), `a.pos + b.pos - k.pos` in 4D homogeneous clip space is still the
/// exact projected fourth corner of any planar 3D parallelogram (`M * (Pa + Pb - Pk) = M*Pa + M*Pb
/// - M*Pk`), and linear float vertex attributes extrapolate identically before perspective divide.
/// When the exact screen-aligned fast path does not match, we pick the corner vertex `c` with the
/// largest interior angle in NDC (`min dot(normalize(a - p), normalize(b - p))`) and complete the
/// quad whenever all four vertices have `w > 0` and non-zero area.
///
/// Flat values are the rect's first vertex's: both triangles start with v[0], which is where
/// the PC takes a flat input from (an integer input, or what the translation declares
/// `nointerpolation` for `v_interp_mov_f32`), and the fourth vertex's integer outputs are
/// v[0]'s. On the console the first vertex is the provoking one of every primitive under
/// D3D's setting – AMD's register references (R6xx, SI, CIK), PA_SU_SC_MODE_CNTL
/// .PROVOKING_VTX_LAST: "Defines which vertex of a primitive is used for attribute components
/// when flat shading is enabled", "0 = First Vtx (D3D)"; the Evergreen / Cayman programming
/// guide, 5.2: a flat attribute is the provoking vertex's value with gradients of 0. Neither
/// says so of a rect in particular, and it is not measured on one.
/// Whether `rect_list_gs` enables the general rotated/3D clip-space quad fallback behind
/// `UCL_RECT_LIST_GENERAL` (default on; `0`/`false`/`off` keeps only the exact screen-aligned
/// fast path).
pub fn rect_list_general_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("UCL_RECT_LIST_GENERAL")
            .ok()
            .map(|v| {
                let s = v.trim();
                !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off"))
            })
            .unwrap_or(true)
    })
}

pub fn rect_list_gs(outputs: &[SigElement]) -> String {
    rect_list_gs_with_general(outputs, rect_list_general_enabled())
}

pub fn rect_list_gs_with_general(outputs: &[SigElement], general: bool) -> String {
    let mut h = String::new();
    h.push_str("// generated by UCL: a console rect list's rectangles (three corners, the fourth implied)\n");
    out_struct(&mut h, "UclOut", outputs);
    h.push_str("[maxvertexcount(6)]\nvoid main(triangle UclOut v[3], inout TriangleStream<UclOut> s)\n{\n");
    // Fast path: exact screen-aligned rectangle with uniform positive w (handles v0/v1/v2 corner
    // conventions identically to classic 2D blits).
    h.push_str("    uint c = 3u;\n");
    h.push_str("    if (v[0].pos.w > 0.0 && v[1].pos.w == v[0].pos.w && v[2].pos.w == v[0].pos.w) {\n");
    h.push_str("        float2 q[3] = { v[0].pos.xy, v[1].pos.xy, v[2].pos.xy };\n");
    h.push_str("        [unroll] for (uint i = 0u; i < 3u; i++) {\n");
    h.push_str("            float2 p = q[i], a = q[(i + 1u) % 3u], b = q[(i + 2u) % 3u];\n");
    h.push_str("            bool corner = (p.x == a.x && p.y == b.y) || (p.x == b.x && p.y == a.y);\n");
    h.push_str("            bool degenerate = all(p == a) || all(p == b) || all(a == b);\n");
    h.push_str("            if (c == 3u && corner && !degenerate)\n                c = i;\n        }\n    }\n");
    // General path: rotated or 3D perspective-projected RECTLIST quads. Pick the vertex with the
    // largest interior angle in NDC (smallest cosine between its two adjacent edges) so any 90-deg
    // or perspective-skewed quad corner is found regardless of v0/v1/v2 convention, then complete
    // the 4th corner in homogeneous 4D clip space (`a.pos + b.pos - k.pos`).
    if general {
        h.push_str("    if (c == 3u && v[0].pos.w > 0.0 && v[1].pos.w > 0.0 && v[2].pos.w > 0.0) {\n");
        h.push_str("        float2 ndc[3] = { v[0].pos.xy / v[0].pos.w, v[1].pos.xy / v[1].pos.w, v[2].pos.xy / v[2].pos.w };\n");
        h.push_str("        float2 e01 = ndc[1] - ndc[0], e02 = ndc[2] - ndc[0];\n");
        h.push_str("        float area2 = abs(e01.x * e02.y - e01.y * e02.x);\n");
        h.push_str("        if (area2 > 1e-12) {\n");
        h.push_str("            float best_cos = 2.0;\n");
        h.push_str("            [unroll] for (uint i = 0u; i < 3u; i++) {\n");
        h.push_str("                float2 ea = ndc[(i + 1u) % 3u] - ndc[i];\n");
        h.push_str("                float2 eb = ndc[(i + 2u) % 3u] - ndc[i];\n");
        h.push_str("                float la = length(ea), lb = length(eb);\n");
        h.push_str("                if (la > 0.0 && lb > 0.0) {\n");
        h.push_str("                    float cs = dot(ea, eb) / (la * lb);\n");
        h.push_str("                    float dw = v[(i + 1u) % 3u].pos.w + v[(i + 2u) % 3u].pos.w - v[i].pos.w;\n");
        h.push_str("                    if (dw > 0.0 && cs < best_cos) {\n");
        h.push_str("                        best_cos = cs;\n");
        h.push_str("                        c = i;\n");
        h.push_str("                    }\n");
        h.push_str("                }\n");
        h.push_str("            }\n");
        h.push_str("        }\n");
        h.push_str("    }\n");
    }
    h.push_str("    if (c == 3u) {\n        s.Append(v[0]);\n        s.Append(v[1]);\n        s.Append(v[2]);\n        return;\n    }\n");
    h.push_str("    UclOut k = v[c], a = v[(c + 1u) % 3u], b = v[(c + 2u) % 3u];\n    UclOut d = v[0];\n");
    h.push_str("    d.pos = a.pos + b.pos - k.pos;\n");
    for (k, e) in ranked(outputs, true).iter().enumerate() {
        if hlsl_type(e) == "float" {
            let _ = writeln!(h, "    d.p{k} = a.p{k} + b.p{k} - k.p{k};");
        }
    }
    // (corner, a, b) is v0 v1 v2 in its order or rotated; (corner, a, d), (corner, d, b) and
    // (a, d, b) wind as it does. Of those, the two halves that both hold v0, v0 first:
    // v0 v1 d, v0 d v2 (corner v0) – v0 v1 v2, v0 v2 d (v1) – v0 v1 v2, v0 d v1 (v2)
    h.push_str("    s.Append(v[0]);\n    s.Append(v[1]);\n");
    h.push_str("    if (c == 0u)\n        s.Append(d);\n    else\n        s.Append(v[2]);\n");
    h.push_str("    s.RestartStrip();\n    s.Append(v[0]);\n");
    h.push_str("    if (c == 1u) {\n        s.Append(v[2]);\n        s.Append(d);\n    } else {\n        s.Append(d);\n");
    h.push_str("        if (c == 0u)\n            s.Append(v[2]);\n        else\n            s.Append(v[1]);\n    }\n}\n");
    h
}

/// Second pass of the mesh mode: a mesh shader that turns the records written by the
/// translated program (one per group, see `MsInterface::record_dwords`) into vertices and
/// triangles. Null primitives (bit 31) and out-of-range indices are culled.
pub fn mesh_passthrough(ms: &MsInterface) -> String {
    mesh_passthrough_for(ms, None)
}

/// `mesh_passthrough` whose vertices carry exactly what a pixel shader with `ps_inputs`
/// (its input signature) reads, declared as the translated PS declares them – same
/// elements, order and types, so both signatures pack alike and link. Each comes from the
/// record slot of the program's output with that semantic; outputs the PS does not read are
/// dropped (the 32 KB mesh output limit) and inputs the program does not write read 0 (on
/// the console the driver links attributes by index and tolerates both). Clip / cull
/// distances stay.
pub fn mesh_passthrough_for(ms: &MsInterface, ps_inputs: Option<&[SigElement]>) -> String {
    let h = mesh_passthrough_body(ms, ps_inputs);
    let h = match position_mode() {
        0 | 3 => h,
        mode => with_positions(&h, mode),
    };
    if empty_mesh_output() { without_mesh_output(&h) } else { h }
}

/// `UCL_TWO_PASS_FINITE_POS` (diagnostic), to see whether the positions the compute pass writes
/// are what hangs the GPU when the pass-through's triangles are rasterised: `1` puts a vertex
/// whose position is not finite, has |w| < 1e-6 or a coordinate past 1e6 at (0, 0, 0.5, 1); `2`
/// puts every vertex there. "drop" suppresses triangles with invalid clip positions.
fn position_mode() -> u32 {
    static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = position_mode_from(std::env::var("UCL_TWO_PASS_FINITE_POS").ok().as_deref());
        if mode == 3 {
            crate::xlog_warn!("Recompiler: reject nonfinite or all-zero triangles (UCL_TWO_PASS_FINITE_POS=drop)");
        } else if mode != 0 {
            crate::xlog_warn!("Recompiler: the mesh pass-through moves {} vertices to (0, 0, 0.5, 1) (UCL_TWO_PASS_FINITE_POS={mode})", if mode == 1 { "out-of-range" } else { "all" });
        }
        mode
    })
}

pub(crate) fn position_mode_from(env: Option<&str>) -> u32 {
    match env.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        Some("drop") => 3,
        _ => 0,
    }
}

/// The pass-through `h` with its vertex positions replaced as `mode` says (`position_mode`).
pub(crate) fn with_positions(h: &str, mode: u32) -> String {
    let test = if mode == 2 {
        "true".to_string()
    } else {
        "any(!isfinite(o.pos)) || abs(o.pos.w) < 1e-6f || any(abs(o.pos.xyz) > 1e6f)".to_string()
    };
    h.replace(
        "o.pos = asfloat(res.Load4(b));\n",
        &format!("o.pos = asfloat(res.Load4(b));\n        if ({test}) {{ o.pos = float4(0.0f, 0.0f, 0.5f, 1.0f); }}\n"),
    )
}

/// `UCL_TWO_PASS_EMPTY_MESH=1` (diagnostic): the pass-through runs but outputs nothing, to tell a
/// GPU hang in the mesh dispatch itself from one in what it outputs (rasterisation, the PS).
fn empty_mesh_output() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("UCL_TWO_PASS_EMPTY_MESH").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::xlog_warn!("Recompiler: the two-pass pass-through outputs nothing (UCL_TWO_PASS_EMPTY_MESH=1)");
        }
        on
    })
}

/// The pass-through `h` (mesh or vertex shader) with its output counts set to none (its
/// triangles all bad).
pub(crate) fn without_mesh_output(h: &str) -> String {
    // (the writes stay and run no times: the validator wants SV_Position written, so the counts
    // are zeroed behind a test DXC cannot fold – a group ID is always far below 2^31)
    h.replace("SetMeshOutputCounts(nv, np);", "if (gid.x < 0x7FFFFFFFu) { nv = 0u; np = 0u; }\n    SetMeshOutputCounts(nv, np);")
        .replace("SetMeshOutputCounts(3u * n, n);", "if (gid.x < 0x7FFFFFFFu) { n = 0u; }\n    SetMeshOutputCounts(3u * n, n);")
        .replace("bool bad = j >= np;", "bool bad = or(j >= np, iid < 0x7FFFFFFFu);")
}

/// What both forms of the second pass make of one record vertex.
struct PassVertex {
    /// `struct UclVert`
    decl: String,
    /// statements that declare `UclVert o` and fill it from record byte address `b`
    fill: String,
    /// output elements besides SV_Position
    elements: usize,
}

fn passthrough_vertex(ms: &MsInterface, ps_inputs: Option<&[SigElement]>) -> PassVertex {
    let slots = ranked(&ms.outputs, true);
    // (declaration, record slot or None = 0)
    let elems: Vec<(String, &SigElement, Option<usize>)> = match ps_inputs {
        None => slots.iter().enumerate().map(|(k, e)| (e.semantic(), *e, Some(k))).collect(),
        Some(ins) => {
            let mut v: Vec<(String, &SigElement, Option<usize>)> = ranked(ins, false)
                .into_iter()
                .map(|e| {
                    let k = slots.iter().position(|o| o.system_value == 0 && o.name.eq_ignore_ascii_case(&e.name) && o.index == e.index);
                    (e.semantic(), e, k)
                })
                .collect();
            v.extend(slots.iter().enumerate().filter(|(_, o)| matches!(o.system_value, 2 | 3)).map(|(k, o)| (o.semantic(), *o, Some(k))));
            v
        }
    };
    let mut decl = String::new();
    let _ = writeln!(decl, "struct UclVert {{\n    float4 pos : SV_Position;");
    for (k, (sem, e, _)) in elems.iter().enumerate() {
        let n = if ps_inputs.is_some() && !matches!(e.system_value, 2 | 3) { 4 } else { out_comps(e) };
        let ty = if n == 1 { hlsl_type(e).to_string() } else { format!("{}{n}", hlsl_type(e)) };
        let _ = writeln!(decl, "    {ty} p{k} : {sem};");
    }
    decl.push_str("};\n");
    // one vertex from record byte address `b` into `o`
    let mut fill = String::from("        UclVert o;\n        o.pos = asfloat(res.Load4(b));\n");
    if position_mode() == 3 {
        // The shared-vertex mesh path also exports unreferenced vertices.
        fill.push_str("        uint4 bits = asuint(o.pos);\n        if (any((bits & 0x7f800000u) == 0x7f800000u) || all((bits & 0x7fffffffu) == 0u)) o.pos = float4(0, 0, 0, -1);\n");
    }
    for (k, (_, e, slot)) in elems.iter().enumerate() {
        let n = if ps_inputs.is_some() && !matches!(e.system_value, 2 | 3) { 4 } else { out_comps(e) };
        let sw = ["x", "y", "z", "w"][..n].concat();
        let raw = match slot {
            Some(s) => format!("res.Load4(b + {}u).{sw}", 16 * (s + 1)),
            None => format!("uint4(0u, 0u, 0u, 0u).{sw}"),
        };
        let v = match e.component_type {
            1 | 4 => raw,
            2 | 5 => format!("asint({raw})"),
            _ => format!("asfloat({raw})"),
        };
        let _ = writeln!(fill, "        o.p{k} = {v};");
    }
    PassVertex { decl, fill, elements: elems.len() }
}

// Optional diagnostic. Reject the primitive as a unit so a bad corner
// cannot stretch it to the centre of the screen. Work on raw bits even
// with finite-math optimizations. Keep finite off-screen positions and
// valid near-plane crossings (including a nonzero vector with w = 0).
fn guard_triangle_positions(h: &mut String, vd: usize) {
    if position_mode() != 3 { return; }
    let _ = writeln!(h, "        if (!bad) {{
            [unroll] for (uint corner = 0u; corner < 3u; corner++) {{
                uint4 rawPos = res.Load4((rec + {MESH_HEADER}u + min(x[corner], nv - 1u) * {vd}u) * 4u);
                bad = or(bad, any((rawPos & 0x7f800000u) == 0x7f800000u));
                bad = or(bad, all((rawPos & 0x7fffffffu) == 0u));
            }}
        }}");
}

fn mesh_passthrough_body(ms: &MsInterface, ps_inputs: Option<&[SigElement]>) -> String {
    let mut h = String::new();
    h.push_str("// generated by UCL: mesh pass-through for a translated NGG program\n");
    h.push_str("RWByteAddressBuffer io : register(u0);\nRWByteAddressBuffer res : register(u1);\n");
    let vertex = passthrough_vertex(ms, ps_inputs);
    h.push_str(&vertex.decl);
    let (mv, mp, vd, rec) = (ms.max_vertices, ms.max_primitives, ms.vert_dwords(), ms.record_dwords());
    let t = ms.threads.clamp(1, 128);
    let tri_base = MESH_HEADER + mv as usize * vd;
    // The declaration is chosen by the vertex budget, the dispatch group count separately:
    // a record over the budget in whole vertices can still fit one compact group (its few
    // triangles' own copies fit) – declaring verts[mv] there is refused by DXC (80 vertices
    // with 22 float4 rows are accounted as 96: 33792 B > 32768).
    let cap = passthrough_max_vertices(16 * (1 + vertex.elements as u32));
    let split = passthrough_split(ms, vertex.elements);
    if mv <= cap {
        let _ = writeln!(
            h,
            "[outputtopology(\"triangle\")]\n[numthreads({t}, 1, 1)]\nvoid main(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID, out vertices UclVert verts[{mv}], out indices uint3 tris[{mp}])\n{{"
        );
        let _ = writeln!(h, "    uint rec = gid.x * {rec}u;");
        let _ = writeln!(h, "    uint nv = min(res.Load(rec * 4u), {mv}u);\n    uint np = min(res.Load(rec * 4u + 4u), {mp}u);");
        // (triangles with no vertices would index vertex 0 of none: out of range, which the
        // mesh shader spec leaves undefined and RADV's NGG can hang on; zero vertices when
        // zero primitives avoids exporting orphan vertices on culled meshlets)
        h.push_str("    np = select(nv == 0u, 0u, np);\n    nv = select(np == 0u, 0u, nv);\n");
        h.push_str("    SetMeshOutputCounts(nv, np);\n");
        let _ = writeln!(h, "    for (uint i = gi; i < nv; i += {t}u) {{");
        let _ = writeln!(h, "        uint b = (rec + {MESH_HEADER}u + i * {vd}u) * 4u;");
        h.push_str(&vertex.fill);
        h.push_str("        verts[i] = o;\n    }\n");
        let _ = writeln!(h, "    for (uint j = gi; j < np; j += {t}u) {{");
        let _ = writeln!(h, "        uint p = res.Load((rec + {tri_base}u + j) * 4u);");
        // RDNA2 EXP PRIM packs 9-bit vertex indices at [8:0], [18:10], [28:20] with
        // per-edge flags at [9], [19], [29] and null_prim at [31].
        h.push_str("        uint3 x = uint3(p & 0x1FFu, (p >> 10) & 0x1FFu, (p >> 20) & 0x1FFu);\n");
        h.push_str("        bool bad = or((p >> 31) != 0u, any(x >= nv));\n");
        guard_triangle_positions(&mut h, vd);
        h.push_str("        tris[j] = select(bad, uint3(0u, 0u, 0u), x);\n    }\n}\n");
        return h;
    }
    // over the mesh output limit: `split` mesh groups per record, each a run of its
    // triangles with their own copies of the three vertices
    let ppg = mp.div_ceil(split);
    let _ = writeln!(
        h,
        "[outputtopology(\"triangle\")]\n[numthreads({t}, 1, 1)]\nvoid main(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID, out vertices UclVert verts[{}], out indices uint3 tris[{ppg}])\n{{",
        3 * ppg
    );
    let _ = writeln!(h, "    uint rec = (gid.x / {split}u) * {rec}u;\n    uint first = (gid.x % {split}u) * {ppg}u;");
    let _ = writeln!(h, "    uint nv = min(res.Load(rec * 4u), {mv}u);\n    uint np = min(res.Load(rec * 4u + 4u), {mp}u);");
    h.push_str("    np = select(nv == 0u, 0u, np);\n");
    let _ = writeln!(h, "    uint n = select(np > first, min(np - first, {ppg}u), 0u);");
    h.push_str("    SetMeshOutputCounts(3u * n, n);\n");
    let _ = writeln!(h, "    for (uint j = gi; j < n; j += {t}u) {{");
    let _ = writeln!(h, "        uint p = res.Load((rec + {tri_base}u + first + j) * 4u);");
    h.push_str("        uint3 x = uint3(p & 0x1FFu, (p >> 10) & 0x1FFu, (p >> 20) & 0x1FFu);\n");
    h.push_str("        bool bad = or((p >> 31) != 0u, any(x >= nv));\n");
    guard_triangle_positions(&mut h, vd);
    h.push_str("        [unroll] for (uint c = 0u; c < 3u; c++) {\n");
    let _ = writeln!(h, "        uint b = (rec + {MESH_HEADER}u + select(bad, 0u, x[c]) * {vd}u) * 4u;");
    h.push_str(&vertex.fill);
    h.push_str("        verts[3u * j + c] = o;\n        }\n");
    h.push_str("        tris[j] = select(bad, uint3(0u, 0u, 0u), uint3(3u * j, 3u * j + 1u, 3u * j + 2u));\n    }\n}\n");
    h
}

/// The second pass without a mesh shader (`UCL_TWO_PASS_DRAW=vertices`): a vertex shader that
/// draws the same records as triangle lists, for a driver whose mesh shaders cannot be used.
/// The draw is `passthrough_draw_vertices` vertices and one instance per record: instance =
/// record, vertex / 3 = triangle, vertex % 3 = corner, so triangles come in the mesh form's
/// order and winding. It needs no index or vertex buffer. The vertices are `mesh_passthrough_for`'s.
/// A null or out-of-range triangle and the ones past the record's count read no vertex: their
/// corners are all behind the eye (w < 0), which is clipped also without depth clipping.
pub fn vertex_passthrough_for(ms: &MsInterface, ps_inputs: Option<&[SigElement]>) -> String {
    let h = vertex_passthrough_body(ms, ps_inputs);
    let h = match position_mode() {
        0 | 3 => h,
        mode => with_positions(&h, mode),
    };
    if empty_mesh_output() { without_mesh_output(&h) } else { h }
}

/// Vertices per instance of the draw `vertex_passthrough_for` is for.
pub fn passthrough_draw_vertices(ms: &MsInterface) -> u32 {
    3 * ms.max_primitives
}

fn vertex_passthrough_body(ms: &MsInterface, ps_inputs: Option<&[SigElement]>) -> String {
    let mut h = String::new();
    h.push_str("// generated by UCL: vertex pass-through for a translated NGG program\n");
    h.push_str("RWByteAddressBuffer io : register(u0);\nRWByteAddressBuffer res : register(u1);\n");
    let vertex = passthrough_vertex(ms, ps_inputs);
    h.push_str(&vertex.decl);
    let (mv, mp, vd, rec) = (ms.max_vertices, ms.max_primitives, ms.vert_dwords(), ms.record_dwords());
    let tri_base = MESH_HEADER + mv as usize * vd;
    h.push_str("UclVert main(uint vid : SV_VertexID, uint iid : SV_InstanceID)\n{\n");
    let _ = writeln!(h, "    uint rec = iid * {rec}u;\n    uint j = vid / 3u;\n    uint c = vid - 3u * j;");
    let _ = writeln!(h, "    uint nv = min(res.Load(rec * 4u), {mv}u);\n    uint np = min(res.Load(rec * 4u + 4u), {mp}u);");
    h.push_str("    np = select(nv == 0u, 0u, np);\n");
    h.push_str("    bool bad = j >= np;\n    uint3 x = uint3(0u, 0u, 0u);\n    if (!bad) {\n");
    let _ = writeln!(h, "        uint p = res.Load((rec + {tri_base}u + j) * 4u);");
    h.push_str("        x = uint3(p & 0x1FFu, (p >> 10) & 0x1FFu, (p >> 20) & 0x1FFu);\n");
    h.push_str("        bad = or((p >> 31) != 0u, any(x >= nv));\n");
    guard_triangle_positions(&mut h, vd);
    h.push_str("    }\n");
    h.push_str("    if (bad) {\n        UclVert none = (UclVert)0;\n        none.pos = float4(0.0f, 0.0f, 0.0f, -1.0f);\n        return none;\n    }\n");
    let _ = writeln!(h, "    uint b = (rec + {MESH_HEADER}u + x[c] * {vd}u) * 4u;");
    h.push_str(&vertex.fill);
    h.push_str("        return o;\n}\n");
    h
}

/// D3D12's limit on what one mesh shader group outputs (vertex + primitive attributes).
const MESH_OUTPUT_BYTES: u32 = 32768;

/// Vertices the pass-through puts in one mesh group: the vertex output budget divided by the
/// stride, and DXC accounts whole chunks of 32 vertices even when fewer are declared (78
/// vertices with 22 rows are accounted as 96). Measured with dxc 1.8.2502 (ms_6_6): the
/// formula gives DXC's exact boundary for 1 to 32 float4 rows, up to 256 primitives
/// (NathanTheophile's 96-case bisect in this PR); narrower clip/cull rows count as full rows
/// here, which can only overestimate.
fn passthrough_max_vertices(vbytes: u32) -> u32 {
    (MESH_OUTPUT_BYTES / vbytes).min(256) / 32 * 32
}

/// Mesh groups the pass-through spends on one record: the record's vertices fit the mesh
/// output limit as they are, or the triangles go out in runs whose own vertex copies (3 per
/// triangle) fit. The layout choice in `mesh_passthrough_for` is by the vertex budget alone;
/// this count is the dispatch's, and one compact group can carry a record whose whole
/// declaration would be refused. `elements`: output elements besides SV_Position.
pub fn passthrough_split(ms: &MsInterface, elements: usize) -> u32 {
    let vbytes = 16 * (1 + elements as u32);
    let cap = passthrough_max_vertices(vbytes);
    if ms.max_vertices <= cap {
        return 1;
    }
    let ppg = (cap / 3).max(1);
    ms.max_primitives.max(1).div_ceil(ppg)
}

/// Output elements (besides SV_Position) of `mesh_passthrough_for` for these inputs.
pub fn passthrough_elements(ms: &MsInterface, ps_inputs: Option<&[SigElement]>) -> usize {
    let slots = ranked(&ms.outputs, true);
    match ps_inputs {
        None => slots.len(),
        Some(ins) => ranked(ins, false).len() + slots.iter().filter(|o| matches!(o.system_value, 2 | 3)).count(),
    }
}

pub(super) fn hlsl_type(e: &SigElement) -> &'static str {
    match e.component_type {
        1 | 4 => "uint",
        2 | 5 => "int",
        _ => "float",
    }
}

/// Components of an output element: clip/cull distances by their mask, the rest as 4-vectors.
fn out_comps(e: &SigElement) -> usize {
    output_comp_count(e)
}

/// Interpolation modifier of every PS attribute from the I/J pair its v_interp uses.
pub fn ps_attr_modes(insts: &[Decoded], ena: u32) -> BTreeMap<u32, String> {
    let mut out = BTreeMap::new();
    for d in insts {
        let name = d.inst.name.to_ascii_lowercase();
        if !name.starts_with("v_interp_") {
            continue;
        }
        let (_, ij, attr, _, _) = Em::interp_fields(d);
        let mode = if name == "v_interp_mov_f32" {
            "nointerpolation"
        } else {
            let pair = [(0u32, "sample"), (1, ""), (2, "centroid"), (4, "noperspective sample"), (5, "noperspective"), (6, "noperspective centroid")]
                .into_iter()
                .find(|&(bit, _)| ps_input_vgpr(ena, bit).is_some_and(|b| ij == b || ij == b + 1));
            match pair {
                Some((_, m)) => m,
                None => continue,
            }
        };
        out.entry(attr as u32).or_insert_with(|| mode.to_string());
    }
    out
}

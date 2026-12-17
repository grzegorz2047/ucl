//! Once-per-shader audit of console VS/PS exports and direct-DXIL graphics I/O gaps.
//!
//! Lives outside `source_hash.rs`'s translator source lists so enabling this diagnostic
//! keeps the on-disk translated shader cache 100% warm.

use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use crate::gpu::rdna2;
use crate::gpu::recomp::{interface, ps_mrt_target_map, Mode, PsInterface, VsInterface};
use crate::gpu::xbox;

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct PsExportAudit {
    /// Bit `k` set if OSG1 declares `SV_Target<k>` (`system_value == 64`).
    pub declared_mrt_mask: u8,
    /// Bit `k` set if the shader executes `exp mrt<k>` with `EN != 0`.
    pub exported_mrt_mask: u8,
    /// Bit `k` set if raw `exp mrt<k>` writes to a target not declared in OSG1.
    pub dropped_mrt_mask: u8,
    /// Effective mapping applied by `ps_mrt_target_map`.
    pub mrt_map: [Option<u32>; 8],
    /// Bit `j` set if some active `exp mrt<k>` maps onto `SV_Target<j>`.
    pub mapped_mrt_mask: u8,
    /// Bit `k` set if active `exp mrt<k>` still drops after `ps_mrt_target_map`.
    pub mapped_dropped_mrt_mask: u8,
    /// True if OSG1 declares at least one `SV_Target` and skips `SV_Target0`.
    pub sparse_osg1: bool,
    /// True if OSG1 declares `SV_Coverage` (`66`) and `exp mrtz` writes channel 2.
    pub sv_coverage_out: bool,
    /// True if `SPI_PS_INPUT_ENA` bit 13 is set and ISG1 declares `SV_SampleIndex` (`10`).
    pub sv_sample_index_in: bool,
    /// True if OSG1 declares `SV_StencilRef` (`69`).
    pub sv_stencil_out: bool,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct VsExportAudit {
    /// True if OSG1 declares `SV_RenderTargetArrayIndex` (`4`).
    pub sv_rt_array_index: bool,
    /// True if OSG1 declares `SV_ViewportArrayIndex` (`5`).
    pub sv_viewport_array_index: bool,
    /// True if the shader executes `exp pos1` (`TGT == 13`) with `EN != 0`.
    pub exp_pos1: bool,
    /// Union of `EN` channel masks across all `exp pos1` (`TGT == 13`) instructions.
    pub exp_pos1_en: u8,
}

pub(super) fn analyze_ps_exports(ps: &PsInterface, code: &[u8]) -> PsExportAudit {
    let mut declared_mrt_mask = 0u8;
    let mut has_cov_sig = false;
    let mut sv_stencil_out = false;
    for e in &ps.outputs {
        match e.system_value {
            64 if e.index < 8 => declared_mrt_mask |= 1u8 << e.index,
            66 => has_cov_sig = true,
            69 => sv_stencil_out = true,
            _ => {}
        }
    }
    let mut insts = Vec::new();
    let mut exported_mrt_mask = 0u8;
    let mut writes_cov_chan = false;
    let mut off = 0usize;
    while off + 4 <= code.len() {
        let Ok(d) = rdna2::decode(&code[off..], off as u64) else { break };
        off += d.len;
        if d.enc.name == "ENC_EXP" {
            let tgt = rdna2::field_value(d.enc, &d.words, "TGT").unwrap_or(0);
            let en = rdna2::field_value(d.enc, &d.words, "EN").unwrap_or(0);
            let compr = rdna2::field_value(d.enc, &d.words, "COMPR").unwrap_or(0) != 0;
            if tgt < 8 && en != 0 {
                exported_mrt_mask |= 1u8 << tgt;
            } else if tgt == 8 {
                let chan2_enabled = if compr { (en & 0xC) != 0 } else { (en & 0x4) != 0 };
                if chan2_enabled {
                    writes_cov_chan = true;
                }
            }
        }
        insts.push(d);
    }
    let mrt_map = ps_mrt_target_map(ps, &insts);
    let mut mapped_mrt_mask = 0u8;
    let mut mapped_dropped_mrt_mask = 0u8;
    for k in 0..8usize {
        if (exported_mrt_mask >> k) & 1 == 0 {
            continue;
        }
        match mrt_map[k] {
            Some(sv) if sv < 8 && ((declared_mrt_mask >> sv) & 1) != 0 => mapped_mrt_mask |= 1u8 << sv,
            _ => mapped_dropped_mrt_mask |= 1u8 << k,
        }
    }
    let dropped_mrt_mask = exported_mrt_mask & !declared_mrt_mask;
    let sparse_osg1 = declared_mrt_mask != 0 && (declared_mrt_mask & 1) == 0;
    let sv_coverage_out = has_cov_sig && writes_cov_chan;
    let sv_sample_index_in = ((ps.input_ena >> 13) & 1 == 1) && ps.inputs.iter().any(|e| e.system_value == 10);
    PsExportAudit {
        declared_mrt_mask,
        exported_mrt_mask,
        dropped_mrt_mask,
        mrt_map,
        mapped_mrt_mask,
        mapped_dropped_mrt_mask,
        sparse_osg1,
        sv_coverage_out,
        sv_sample_index_in,
        sv_stencil_out,
    }
}

pub(super) fn analyze_vs_exports(vs: &VsInterface, code: &[u8]) -> VsExportAudit {
    let sv_rt_array_index = vs.outputs.iter().any(|e| e.system_value == 4);
    let sv_viewport_array_index = vs.outputs.iter().any(|e| e.system_value == 5);
    let mut exp_pos1 = false;
    let mut exp_pos1_en = 0u8;
    let mut off = 0usize;
    while off + 4 <= code.len() {
        let Ok(d) = rdna2::decode(&code[off..], off as u64) else { break };
        off += d.len;
        if d.enc.name != "ENC_EXP" {
            continue;
        }
        let tgt = rdna2::field_value(d.enc, &d.words, "TGT").unwrap_or(0);
        let en = rdna2::field_value(d.enc, &d.words, "EN").unwrap_or(0);
        if tgt == 13 && en != 0 {
            exp_pos1 = true;
            exp_pos1_en |= (en as u8) & 0xF;
        }
    }
    VsExportAudit { sv_rt_array_index, sv_viewport_array_index, exp_pos1, exp_pos1_en }
}

pub(super) fn rt_bound_mask(count: u32, formats: &[DXGI_FORMAT]) -> u8 {
    let mut mask = 0u8;
    let n = (count as usize).min(formats.len()).min(8);
    for (i, fmt) in formats[..n].iter().enumerate() {
        if fmt.0 != 0 {
            mask |= 1u8 << i;
        }
    }
    mask
}

/// Audit a console PS blob against its PSO render-target bindings once per `(hash, bound_mask)`.
pub(super) fn audit_console_ps(blob: &[u8], rt_count: u32, rt_formats: &[DXGI_FORMAT]) {
    let hash = crate::gpu::shader::fnv64(blob);
    let bound_mask = rt_bound_mask(rt_count, rt_formats);
    static SEEN: OnceLock<Mutex<HashSet<(u64, u8)>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    if !seen.lock().unwrap().insert((hash, bound_mask)) {
        return;
    }
    let Some(sh) = xbox::parse(blob) else { return };
    let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 5)) else { return };
    let Some(Mode::Pixel(ps)) = interface(blob, &sh, f) else { return };
    let Some(p) = f.programs.first() else { return };
    let Some(code) = f.data.get(p.offset..p.offset + p.len) else { return };
    let a = analyze_ps_exports(&ps, code);
    if a.dropped_mrt_mask != 0 || a.sparse_osg1 {
        let n = (rt_count as usize).min(rt_formats.len()).min(8);
        let fmts: Vec<i32> = rt_formats[..n].iter().map(|fmt| fmt.0).collect();
        let bound_dropped = a.mapped_dropped_mrt_mask & bound_mask;
        let osg1_targets: Vec<(u32, u32, u8, u32)> = ps
            .outputs
            .iter()
            .filter(|e| e.system_value == 64)
            .map(|e| (e.index, e.register, e.mask, e.component_type))
            .collect();
        let fssm_tail: Vec<u32> = (0x240..0x280)
            .step_by(4)
            .filter_map(|o| f.data.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())))
            .collect();
        crate::xlog_warn!(
            "[GFX-AUDIT] PS {hash:016x} exp_mrt={:#04x} -> mapped_mrt={:#04x} osg1_mrt={:#04x} raw_dropped={:#04x} mapped_dropped={:#04x} sparse_osg1={} pso_rt_count={} bound_mask={:#04x} bound_dropped={:#04x} rtv_fmts={fmts:?} osg1_targets={osg1_targets:?} fssm_240={fssm_tail:#x?}",
            a.exported_mrt_mask,
            a.mapped_mrt_mask,
            a.declared_mrt_mask,
            a.dropped_mrt_mask,
            a.mapped_dropped_mrt_mask,
            a.sparse_osg1,
            rt_count,
            bound_mask,
            bound_dropped,
        );
    }
    if a.sv_coverage_out || a.sv_sample_index_in || a.sv_stencil_out {
        crate::xlog_warn!(
            "[GFX-AUDIT] PS {hash:016x} direct-DXIL parity gap: sv_coverage_out={} sv_sample_index_in={} sv_stencil_out={}",
            a.sv_coverage_out,
            a.sv_sample_index_in,
            a.sv_stencil_out,
        );
    }
}

/// Audit a console VS blob once per unique shader hash for direct-DXIL `exp pos1` / layer / viewport gaps.
pub(super) fn audit_console_vs(blob: &[u8]) {
    let hash = crate::gpu::shader::fnv64(blob);
    static SEEN: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    if !seen.lock().unwrap().insert(hash) {
        return;
    }
    let Some(sh) = xbox::parse(blob) else { return };
    let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 4)) else { return };
    let Some(Mode::Vertex(vs)) = interface(blob, &sh, f) else { return };
    let Some(p) = f.programs.first() else { return };
    let Some(code) = f.data.get(p.offset..p.offset + p.len) else { return };
    let a = analyze_vs_exports(&vs, code);
    if a.sv_rt_array_index || a.sv_viewport_array_index || a.exp_pos1 {
        let osg1: Vec<(&str, u32, u32, u32, u8)> = vs
            .outputs
            .iter()
            .map(|e| (e.name.as_str(), e.index, e.system_value, e.register, e.mask))
            .collect();
        crate::xlog_warn!(
            "[GFX-AUDIT] VS {hash:016x} direct-DXIL parity gap: sv_rt_array_index={} sv_viewport_array_index={} exp_pos1={} exp_pos1_en={:#x} osg1={osg1:?}",
            a.sv_rt_array_index,
            a.sv_viewport_array_index,
            a.exp_pos1,
            a.exp_pos1_en,
        );
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;
    use crate::gpu::dxbc::SigElement;
    use crate::gpu::rdna2::encode;

    fn sig(name: &str, index: u32, system_value: u32) -> SigElement {
        SigElement {
            name: name.into(),
            index,
            system_value,
            component_type: 3,
            register: index,
            mask: 0xF,
            rw_mask: 0xF,
            stream: 0,
        }
    }

    fn prog(insts: &[(&str, &str, &[(&str, u64)])]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(name, enc, fields) in insts {
            let bytes = encode(name, enc, fields, None).expect("encode test inst");
            out.extend_from_slice(&bytes);
        }
        out
    }

    #[test]
    fn ps_audit_detects_dropped_sparse_mrt_and_ignores_disabled_null_export() {
        let ps = PsInterface {
            inputs: vec![],
            outputs: vec![sig("SV_Target", 1, 64), sig("SV_Target", 2, 64)],
            input_ena: 0,
            attrs: None,
        };
        // exp mrt0 with EN=0xF (dropped!), exp mrt1 with EN=0xF (declared), exp mrt3 with EN=0 (null/disabled)
        let code = prog(&[
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)]),
            ("EXP", "ENC_EXP", &[("TGT", 1), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)]),
            ("EXP", "ENC_EXP", &[("TGT", 3), ("EN", 0x0), ("VSRC0", 0), ("VSRC1", 0), ("VSRC2", 0), ("VSRC3", 0), ("DONE", 1)]),
        ]);
        let a = analyze_ps_exports(&ps, &code);
        assert_eq!(a.declared_mrt_mask, 0b0000_0110);
        assert_eq!(a.exported_mrt_mask, 0b0000_0011);
        assert_eq!(a.dropped_mrt_mask, 0b0000_0001);
        assert_eq!(a.mapped_mrt_mask, 0b0000_0110);
        assert_eq!(a.mapped_dropped_mrt_mask, 0);
        assert_eq!(a.mrt_map, [Some(1), Some(2), None, None, None, None, None, None]);
        assert!(a.sparse_osg1);
        assert!(!a.sv_coverage_out);
        assert!(!a.sv_sample_index_in);
        assert!(!a.sv_stencil_out);
    }

    #[test]
    fn ps_audit_detects_sv_coverage_output_and_sample_index_input() {
        let ps = PsInterface {
            inputs: vec![sig("SV_SampleIndex", 0, 10)],
            outputs: vec![sig("SV_Target", 0, 64), sig("SV_Coverage", 0, 66)],
            input_ena: 1 << 13,
            attrs: None,
        };
        let code_compr = prog(&[
            ("EXP", "ENC_EXP", &[("TGT", 8), ("EN", 0xC), ("COMPR", 1), ("VSRC0", 0), ("VSRC1", 1), ("DONE", 1)]),
        ]);
        let a = analyze_ps_exports(&ps, &code_compr);
        assert!(a.sv_coverage_out);
        assert!(a.sv_sample_index_in);
        assert_eq!(a.dropped_mrt_mask, 0);

        // Depth-only mrtz (EN=0x1, channel 2 disabled) must not trigger sv_coverage_out
        let code_depth_only = prog(&[
            ("EXP", "ENC_EXP", &[("TGT", 8), ("EN", 0x1), ("VSRC0", 0), ("DONE", 1)]),
        ]);
        let b = analyze_ps_exports(&ps, &code_depth_only);
        assert!(!b.sv_coverage_out);
        assert!(b.sv_sample_index_in);
    }

    #[test]
    fn vs_audit_detects_layer_viewport_and_exp_pos1() {
        let vs = VsInterface {
            inputs: vec![],
            outputs: vec![sig("SV_Position", 0, 1), sig("SV_RenderTargetArrayIndex", 0, 4)],
            attr_base: 4,
            params: None,
        };
        let code = prog(&[
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)]),
            ("EXP", "ENC_EXP", &[("TGT", 13), ("EN", 0x4), ("VSRC2", 4), ("DONE", 1)]),
        ]);
        let a = analyze_vs_exports(&vs, &code);
        assert!(a.sv_rt_array_index);
        assert!(!a.sv_viewport_array_index);
        assert!(a.exp_pos1);
        assert_eq!(a.exp_pos1_en, 0x4);
    }

    #[test]
    fn rt_bound_mask_tracks_nonzero_formats_within_count() {
        let fmts = [
            DXGI_FORMAT(0),
            DXGI_FORMAT(28),
            DXGI_FORMAT(10),
            DXGI_FORMAT(28),
        ];
        assert_eq!(rt_bound_mask(3, &fmts), 0b0110);
        assert_eq!(rt_bound_mask(0, &fmts), 0);
    }
}

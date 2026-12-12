//! Pure-Rust unit tests for the B6b NVIDIA visual-artifact DXIL fixes:
//! 1. NVIDIA graphics `IO_USER_ZERO` dynamic offset on user-data SGPR loads;
//! 2. Non-PoT constant point `SampleLevel` UV bias (`+(1/512)/mip_size`);
//! 3. Targeted exact `v_rcp_f32` (`fpext` -> `fdiv double` -> `fptrunc`) before integer rounding.

use std::cell::Cell;
use std::thread::LocalKey;

use super::bitreader_tests::{parse, Block};
use super::bitstream::signed;
use super::cfg::Cfg;
use super::kernel::{self, nv_user_zero_for, KernelOptions, NV_USER_ZERO_OVERRIDE};
use super::lower_image::{
    needs_point_sample_level_bias, point_sample_bias_for, point_sample_mip_filter_none, POINT_SAMPLE_BIAS_OVERRIDE,
};
use super::lower_valu::{exact_rcp_for, find_exact_rcp_pcs, EXACT_RCP_OVERRIDE};
use super::module::CastOp;
use super::validate;
use crate::gpu::dxbc::SigElement;
use crate::gpu::rdna2::encode;
use crate::gpu::recomp::{CsInterface, PsInterface, VsInterface, IO_USER_ZERO};

const V: u64 = 256;

// LLVM 3.7 bitcode block / record IDs matching `module.rs`.
const BLOCK_CONSTANTS: u32 = 11;
const BLOCK_FUNCTION: u32 = 12;
const BLOCK_VALUE_SYMTAB: u32 = 14;
const BLOCK_TYPE: u32 = 17;
const TYPE_CODE_DOUBLE: u32 = 4;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const VST_CODE_ENTRY: u32 = 1;
const FUNC_CODE_INST_CAST: u32 = 3;

// D3D_SHADER_REQUIRES_* bits in SFI0 matching `shader.rs`.
const SFI0_DOUBLES: u64 = 0x1;
const SFI0_DOUBLE_EXTENSIONS: u64 = 0x20;

struct OverrideGuard {
    cell: &'static LocalKey<Cell<Option<bool>>>,
    prev: Option<bool>,
}

impl OverrideGuard {
    fn set(cell: &'static LocalKey<Cell<Option<bool>>>, val: Option<bool>) -> Self {
        let prev = cell.with(|c| c.replace(val));
        Self { cell, prev }
    }
}

impl Drop for OverrideGuard {
    fn drop(&mut self) {
        self.cell.with(|c| c.set(self.prev));
    }
}

fn prog(list: &[(&str, &str, &[(&str, u64)], Option<u32>)]) -> Vec<u8> {
    let mut v = Vec::new();
    for (n, e, f, l) in list {
        v.extend(encode(n, e, f, *l).unwrap_or_else(|x| panic!("{n}: {x}")));
    }
    v.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    v
}

fn sig(name: &str, index: u32, sv: u32, ct: u32, reg: u32, mask: u8) -> SigElement {
    SigElement { name: name.into(), index, system_value: sv, component_type: ct, register: reg, mask, rw_mask: mask, stream: 0 }
}

fn dxbc_part<'a>(c: &'a [u8], cc: &[u8; 4]) -> Option<&'a [u8]> {
    let n = u32::from_le_bytes(c[28..32].try_into().ok()?) as usize;
    (0..n).find_map(|i| {
        let off = u32::from_le_bytes(c[32 + 4 * i..36 + 4 * i].try_into().ok()?) as usize;
        (&c[off..off + 4] == cc).then(|| {
            let len = u32::from_le_bytes(c[off + 4..off + 8].try_into().unwrap()) as usize;
            &c[off + 8..off + 8 + len]
        })
    })
}

fn bitcode_root(container: &[u8]) -> Block {
    let dxil = dxbc_part(container, b"DXIL").expect("DXIL part");
    assert!(dxil.len() > 24 && &dxil[24..28] == b"BC\xC0\xDE", "expected DXIL bitcode header");
    parse(&dxil[24..])
}

fn sfi0_flags(container: &[u8]) -> u64 {
    let sfi0 = dxbc_part(container, b"SFI0").expect("SFI0 part");
    u64::from_le_bytes(sfi0[..8].try_into().unwrap())
}

fn symtab_names(root: &Block) -> Vec<String> {
    fn walk(b: &Block, out: &mut Vec<String>) {
        if b.id == BLOCK_VALUE_SYMTAB {
            out.extend(
                b.records_with(VST_CODE_ENTRY)
                    .iter()
                    .map(|ops| String::from_utf8(ops[1..].iter().map(|&x| x as u8).collect()).unwrap()),
            );
        }
        for child in &b.blocks {
            walk(child, out);
        }
    }
    let mut out = Vec::new();
    walk(root, &mut out);
    out
}

fn has_double_type(root: &Block) -> bool {
    root.find(BLOCK_TYPE).is_some_and(|t| !t.records_with(TYPE_CODE_DOUBLE).is_empty())
}

fn has_const_i32(root: &Block, val: u32) -> bool {
    let want = signed(val as i32 as i64);
    root.find(BLOCK_CONSTANTS)
        .is_some_and(|c| c.records_with(CST_CODE_INTEGER).iter().any(|ops| ops.first() == Some(&want)))
}

fn has_const_float_bits(root: &Block, bits: u64) -> bool {
    root.find(BLOCK_CONSTANTS)
        .is_some_and(|c| c.records_with(CST_CODE_FLOAT).iter().any(|ops| ops.first() == Some(&bits)))
}

fn has_cast_op(root: &Block, op: CastOp) -> bool {
    let code = op as u64;
    root.find(BLOCK_FUNCTION)
        .is_some_and(|f| f.records_with(FUNC_CODE_INST_CAST).iter().any(|ops| ops.get(2) == Some(&code)))
}

fn maybe_validate(container: &[u8]) {
    if crate::gpu::recomp::dxc::create_instance().is_some() {
        validate::validate(container).expect("DXIL validator rejected translated shader");
    }
}

// =========================================================================
// Fix 1: NVIDIA graphics IO_USER_ZERO constant-offset workaround
// =========================================================================

#[test]
fn nv_user_zero_policy_gates_to_nvidia_and_honors_kill_switch() {
    assert!(nv_user_zero_for(0x10DE, None));
    assert!(nv_user_zero_for(0x10DE, Some("")));
    assert!(nv_user_zero_for(0x10DE, Some("1")));
    assert!(!nv_user_zero_for(0x10DE, Some("0")));
    assert!(!nv_user_zero_for(0x10DE, Some(" 0 ")));

    for vendor in [0u32, 0x1002, 0x8086, 0x1414] {
        assert!(!nv_user_zero_for(vendor, None), "vendor {vendor:#x} must default off");
        assert!(!nv_user_zero_for(vendor, Some("0")));
        assert!(nv_user_zero_for(vendor, Some("1")), "explicit opt-in must override vendor {vendor:#x}");
    }
}

#[test]
fn nv_user_zero_emits_dynamic_offset_for_ps_and_vs_only() {
    let ko = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
    let user_zero_off = (IO_USER_ZERO as u32) * 4;

    // Pixel shader reading user SGPR s8 -> SV_Target0.x.
    let ps_code = prog(&[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 8)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 242)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 242)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 242)], None),
        ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
    ]);
    let psi = PsInterface {
        inputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF)],
        outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
        input_ena: 0x2,
        attrs: None,
    };

    let ps_on = {
        let _g = OverrideGuard::set(&NV_USER_ZERO_OVERRIDE, Some(true));
        kernel::translate_pixel(&ps_code, ko, &psi).expect("PS on").dxil
    };
    let ps_off = {
        let _g = OverrideGuard::set(&NV_USER_ZERO_OVERRIDE, Some(false));
        kernel::translate_pixel(&ps_code, ko, &psi).expect("PS off").dxil
    };
    assert_ne!(ps_on, ps_off);
    assert!(has_const_i32(&bitcode_root(&ps_on), user_zero_off), "NVIDIA PS must load IO_USER_ZERO ({user_zero_off})");
    assert!(!has_const_i32(&bitcode_root(&ps_off), user_zero_off), "non-NVIDIA / disabled PS must not load IO_USER_ZERO");
    maybe_validate(&ps_on);
    maybe_validate(&ps_off);

    // Vertex shader reading user SGPR s8 -> SV_Position.x.
    let vs_code = prog(&[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 8)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 242)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
        ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1)], None),
    ]);
    let vsi = VsInterface {
        inputs: vec![sig("POSITION", 0, 0, 3, 0, 3)],
        outputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF)],
        attr_base: 4,
        params: None,
    };
    let vs_on = {
        let _g = OverrideGuard::set(&NV_USER_ZERO_OVERRIDE, Some(true));
        kernel::translate_vertex(&vs_code, ko, &vsi).expect("VS on").dxil
    };
    let vs_off = {
        let _g = OverrideGuard::set(&NV_USER_ZERO_OVERRIDE, Some(false));
        kernel::translate_vertex(&vs_code, ko, &vsi).expect("VS off").dxil
    };
    assert_ne!(vs_on, vs_off);
    assert!(has_const_i32(&bitcode_root(&vs_on), user_zero_off), "NVIDIA VS must load IO_USER_ZERO ({user_zero_off})");
    assert!(!has_const_i32(&bitcode_root(&vs_off), user_zero_off), "disabled VS must not load IO_USER_ZERO");
    maybe_validate(&vs_on);
    maybe_validate(&vs_off);

    // Compute shader reading user SGPR s8 -> global store: must remain untouched even when enabled.
    let cs_code = prog(&[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 8)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 4), ("SADDR", 0x7D), ("OFFSET", 8)], None),
    ]);
    let csi = CsInterface { threads: [64, 1, 1], user_sgprs: 12, tgid: [true, false, false], tg_size: false, tid_components: 1 };
    let cs_on = {
        let _g = OverrideGuard::set(&NV_USER_ZERO_OVERRIDE, Some(true));
        kernel::translate_compute(&cs_code, ko, &csi).expect("CS on").dxil
    };
    let cs_off = {
        let _g = OverrideGuard::set(&NV_USER_ZERO_OVERRIDE, Some(false));
        kernel::translate_compute(&cs_code, ko, &csi).expect("CS off").dxil
    };
    assert_eq!(cs_on, cs_off, "compute shaders must not emit IO_USER_ZERO workaround");
    assert!(!has_const_i32(&bitcode_root(&cs_on), user_zero_off));
}

// =========================================================================
// Fix 2: Non-PoT constant point SampleLevel UV bias
// =========================================================================

#[test]
fn needs_point_sample_level_bias_checks_trunc_coord_unorm_and_filter() {
    let clamp = 2 | (2 << 3) | (2 << 6);
    let point = [clamp, 0x00FF_F000, 1 << 26, 0];
    assert!(needs_point_sample_level_bias(point));

    // Aniso point (XY mag=2, min=2): still point sampling in D3D12.
    let aniso_point = [clamp, 0x00FF_F000, (2 << 20) | (2 << 22) | (1 << 26), 0];
    assert!(needs_point_sample_level_bias(aniso_point));

    // TRUNC_COORD (w[0] bit 27) set -> D3D12 truncation matches hardware, skip bias.
    let mut with_trunc = point;
    with_trunc[0] |= 1 << 27;
    assert!(!needs_point_sample_level_bias(with_trunc));

    // FORCE_UNORMALIZED (w[0] bit 15) set -> unnormalized coords, skip bias.
    let mut with_unorm = point;
    with_unorm[0] |= 1 << 15;
    assert!(!needs_point_sample_level_bias(with_unorm));

    // Bilinear mag, bilinear min, and aniso bilinear -> non-point, skip bias.
    assert!(!needs_point_sample_level_bias([clamp, 0x00FF_F000, 1 << 20, 0]));
    assert!(!needs_point_sample_level_bias([clamp, 0x00FF_F000, 1 << 22, 0]));
    assert!(!needs_point_sample_level_bias([clamp, 0x00FF_F000, (3 << 20) | (3 << 22), 0]));

    assert!(point_sample_bias_for(None));
    assert!(point_sample_bias_for(Some("1")));
    assert!(!point_sample_bias_for(Some("0")));
    assert!(!point_sample_bias_for(Some(" 0 ")));
}

fn ps_with_static_sampler(sampler: [u32; 4], op_name: &str, dim: u64, dmask: u64) -> Vec<u8> {
    let mut list: Vec<(&str, &str, Vec<(&str, u64)>, Option<u32>)> = Vec::new();
    for (k, &w) in sampler.iter().enumerate() {
        list.push(if w == 0 {
            ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 24 + k as u64), ("SSRC0", 128)], None)
        } else {
            ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 24 + k as u64), ("SSRC0", 255)], Some(w))
        });
    }
    // v0, v1 from barycentrics; populate v2 (slice / LOD) and v3 (LOD) so every dim fits.
    list.push(("V_MOV_B32", "ENC_VOP1", vec![("VDST", 2), ("SRC0", 8)], None));
    list.push(("V_MOV_B32", "ENC_VOP1", vec![("VDST", 3), ("SRC0", 9)], None));
    list.push((op_name, "ENC_MIMG", vec![("VDATA", 4), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", dmask), ("DIM", dim)], None));
    list.push(("EXP", "ENC_EXP", vec![("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None));
    let refs: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = list.iter().map(|(a, b, c, d)| (*a, *b, c.as_slice(), *d)).collect();
    prog(&refs)
}

#[test]
fn point_sample_level_bias_emits_only_for_non_truncating_2d_and_2darray_point_samples() {
    let clamp = 2 | (2 << 3) | (2 << 6);
    let point = [clamp, 0x00FF_F000, 1 << 26, 0];
    let point_trunc = [clamp | (1 << 27), 0x00FF_F000, 1 << 26, 0];
    let linear = [clamp, 0x00FF_F000, (1 << 20) | (1 << 22) | (2 << 26), 0];
    let bias_bits = (1.0f32 / 512.0).to_bits() as u64;

    let psi = PsInterface {
        inputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF)],
        outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
        input_ena: 0x2,
        attrs: None,
    };
    let ko = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };

    let translate_ps = |code: &[u8], enabled: bool| -> Vec<u8> {
        let _g1 = OverrideGuard::set(&POINT_SAMPLE_BIAS_OVERRIDE, Some(enabled));
        let _g2 = OverrideGuard::set(&NV_USER_ZERO_OVERRIDE, Some(false));
        let k = kernel::translate_pixel(code, ko, &psi).expect("translate PS");
        maybe_validate(&k.dxil);
        k.dxil
    };

    // 2D (DIM=1) and 2DArray (DIM=5) with point sampler and TRUNC_COORD=0 MUST emit bias.
    for (dim, op_name) in [(1, "IMAGE_SAMPLE_L"), (1, "IMAGE_SAMPLE_LZ"), (5, "IMAGE_SAMPLE_L")] {
        let code = ps_with_static_sampler(point, op_name, dim, 0xF);
        let on = translate_ps(&code, true);
        let off = translate_ps(&code, false);
        let bc_on = bitcode_root(&on);
        let bc_off = bitcode_root(&off);
        assert!(symtab_names(&bc_on).iter().any(|n| n == "dx.op.getDimensions"), "{op_name} dim={dim}: missing getDimensions");
        assert!(has_const_float_bits(&bc_on, bias_bits), "{op_name} dim={dim}: missing 1/512 bias constant");
        assert!(!symtab_names(&bc_off).iter().any(|n| n == "dx.op.getDimensions"), "{op_name} dim={dim} disabled: unexpected getDimensions");
        assert!(!has_const_float_bits(&bc_off, bias_bits), "{op_name} dim={dim} disabled: unexpected 1/512 bias constant");
    }

    // TRUNC_COORD=1, linear sampler, 1D (DIM=0), Cube (DIM=3), and Gather4 MUST NOT emit bias.
    for (label, sampler, op_name, dim, dmask) in [
        ("trunc_coord=1", point_trunc, "IMAGE_SAMPLE_L", 1, 0xF),
        ("linear", linear, "IMAGE_SAMPLE_L", 1, 0xF),
        ("1D", point, "IMAGE_SAMPLE_L", 0, 0xF),
        ("cube", point, "IMAGE_SAMPLE_L", 3, 0xF),
        ("gather4", point, "IMAGE_GATHER4_LZ", 1, 0x1),
    ] {
        let code = ps_with_static_sampler(sampler, op_name, dim, dmask);
        let dxil = translate_ps(&code, true);
        let bc = bitcode_root(&dxil);
        assert!(!has_const_float_bits(&bc, bias_bits), "{label}: must not emit 1/512 point bias");
        assert!(!symtab_names(&bc).iter().any(|n| n == "dx.op.getDimensions"), "{label}: must not emit getDimensions");
    }
}

#[test]
fn point_sample_level_bias_uses_mip_zero_when_mip_filter_is_none() {
    let clamp = 2 | (2 << 3) | (2 << 6);
    // RDNA2 SQ_IMG_SAMP_WORD2: Z_FILTER is [25:24], MIP_FILTER is [27:26] (0=none, 1=point, 2=linear).
    let mip_none = [clamp, 0x00FF_F000, 0, 0];
    let mip_none_zflt = [clamp, 0x00FF_F000, 1 << 24, 0];
    let mip_point = [clamp, 0x00FF_F000, 1 << 26, 0];
    let mip_linear = [clamp, 0x00FF_F000, 2 << 26, 0];

    assert!(point_sample_mip_filter_none(mip_none));
    assert!(point_sample_mip_filter_none(mip_none_zflt));
    assert!(!point_sample_mip_filter_none(mip_point));
    assert!(!point_sample_mip_filter_none(mip_linear));

    let bias_bits = (1.0f32 / 512.0).to_bits() as u64;
    let psi = PsInterface {
        inputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF)],
        outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
        input_ena: 0x2,
        attrs: None,
    };
    let ko = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };

    let translate_ps = |sampler: [u32; 4]| -> Vec<u8> {
        let code = ps_with_static_sampler(sampler, "IMAGE_SAMPLE_L", 1, 0xF);
        let _g1 = OverrideGuard::set(&POINT_SAMPLE_BIAS_OVERRIDE, Some(true));
        let _g2 = OverrideGuard::set(&NV_USER_ZERO_OVERRIDE, Some(false));
        let k = kernel::translate_pixel(&code, ko, &psi).expect("translate PS");
        maybe_validate(&k.dxil);
        k.dxil
    };

    // MIP_FILTER == NONE: queries GetDimensions at constant mip 0 (no ROUND_NE / FMAX / FPToUI).
    for (label, sampler) in [("mip_none", mip_none), ("mip_none_zflt", mip_none_zflt)] {
        let dxil = translate_ps(sampler);
        let bc = bitcode_root(&dxil);
        let names = symtab_names(&bc);
        assert!(names.iter().any(|n| n == "dx.op.getDimensions"), "{label}: missing getDimensions");
        assert!(has_const_float_bits(&bc, bias_bits), "{label}: missing 1/512 bias constant");
        assert!(!names.iter().any(|n| n == "dx.op.unary.f32"), "{label}: MIP_FILTER==NONE must not round lod");
        assert!(!names.iter().any(|n| n == "dx.op.binary.f32"), "{label}: MIP_FILTER==NONE must not clamp lod with fmax");
        assert!(!has_cast_op(&bc, CastOp::FPToUI), "{label}: MIP_FILTER==NONE must pass constant mip 0 to getDimensions");
    }

    // MIP_FILTER != NONE: queries GetDimensions at round(max(lod, 0)) -> emits ROUND_NE + FMAX + FPToUI.
    for (label, sampler) in [("mip_point", mip_point), ("mip_linear", mip_linear)] {
        let dxil = translate_ps(sampler);
        let bc = bitcode_root(&dxil);
        let names = symtab_names(&bc);
        assert!(names.iter().any(|n| n == "dx.op.getDimensions"), "{label}: missing getDimensions");
        assert!(has_const_float_bits(&bc, bias_bits), "{label}: missing 1/512 bias constant");
        assert!(names.iter().any(|n| n == "dx.op.unary.f32"), "{label}: MIP_FILTER!=NONE must emit ROUND_NE for lod");
        assert!(names.iter().any(|n| n == "dx.op.binary.f32"), "{label}: MIP_FILTER!=NONE must emit FMAX for lod");
        assert!(has_cast_op(&bc, CastOp::FPToUI), "{label}: MIP_FILTER!=NONE must convert rounded lod via FPToUI");
    }
}

// =========================================================================
// Fix 3: Targeted exact v_rcp_f32 before integer rounding
// =========================================================================

#[test]
fn exact_rcp_policy_and_def_use_walk_match_rounding_chains_safely() {
    // Unknown/test (0) and NVIDIA (0x10DE) default ON and honor UCL_EXACT_RCP=0 kill switch.
    for vendor in [0u32, 0x10DE] {
        assert!(exact_rcp_for(vendor, None), "vendor {vendor:#x} must default on");
        assert!(exact_rcp_for(vendor, Some("")));
        assert!(exact_rcp_for(vendor, Some("1")));
        assert!(!exact_rcp_for(vendor, Some("0")));
        assert!(!exact_rcp_for(vendor, Some(" 0 ")));
    }
    // Non-NVIDIA adapters default OFF so non-FP64 devices never emit fdiv double unless forced.
    for vendor in [0x1002u32, 0x8086, 0x1414] {
        assert!(!exact_rcp_for(vendor, None), "vendor {vendor:#x} must default off");
        assert!(!exact_rcp_for(vendor, Some("")));
        assert!(!exact_rcp_for(vendor, Some("0")));
        assert!(exact_rcp_for(vendor, Some("1")), "explicit opt-in must override vendor {vendor:#x}");
        assert!(exact_rcp_for(vendor, Some(" 1 ")));
    }

    // 1. Direct V_RCP_F32 -> every supported f32 rounding / int-convert op.
    for round_op in [
        "V_FLOOR_F32",
        "V_CEIL_F32",
        "V_TRUNC_F32",
        "V_RNDNE_F32",
        "V_FRACT_F32",
        "V_CVT_I32_F32",
        "V_CVT_U32_F32",
        "V_CVT_RPI_I32_F32",
        "V_CVT_FLR_I32_F32",
    ] {
        let code = prog(&[
            ("V_RCP_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
            (round_op, "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 1)], None),
        ]);
        let cfg = Cfg::build(&code).expect("cfg");
        let pcs = find_exact_rcp_pcs(&cfg);
        assert!(pcs.contains(&0), "direct V_RCP_F32 -> {round_op} must be marked exact");
    }

    // 2. V_RCP_IFLAG_F32 -> V_FLOOR_F32.
    let iflag = prog(&[
        ("V_RCP_IFLAG_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
        ("V_FLOOR_F32", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 1)], None),
    ]);
    assert!(find_exact_rcp_pcs(&Cfg::build(&iflag).unwrap()).contains(&0));

    // 3. Chained passthrough (depth 2 <= 4) and in-place update -> V_FLOOR_F32.
    let chained = prog(&[
        ("V_RCP_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
        ("V_MUL_F32", "ENC_VOP2", &[("VDST", 2), ("SRC0", V + 1), ("VSRC1", 3)], None),
        ("V_ADD_F32", "ENC_VOP2", &[("VDST", 4), ("SRC0", V + 2), ("VSRC1", 5)], None),
        ("V_FLOOR_F32", "ENC_VOP1", &[("VDST", 6), ("SRC0", V + 4)], None),
    ]);
    assert!(find_exact_rcp_pcs(&Cfg::build(&chained).unwrap()).contains(&0));

    let in_place = prog(&[
        ("V_RCP_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
        ("V_MUL_F32", "ENC_VOP2", &[("VDST", 1), ("SRC0", V + 1), ("VSRC1", 3)], None),
        ("V_FLOOR_F32", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 1)], None),
    ]);
    assert!(find_exact_rcp_pcs(&Cfg::build(&in_place).unwrap()).contains(&0));

    // 4. Unrelated V_RCP_F32 (no rounding consumer) -> must stay fast.
    let unrelated = prog(&[
        ("V_RCP_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
        ("V_MUL_F32", "ENC_VOP2", &[("VDST", 2), ("SRC0", V + 1), ("VSRC1", 3)], None),
    ]);
    assert!(find_exact_rcp_pcs(&Cfg::build(&unrelated).unwrap()).is_empty());

    // 5. Overwritten VGPR before rounding -> killed, must stay fast.
    let overwritten = prog(&[
        ("V_RCP_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 5)], None),
        ("V_FLOOR_F32", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 1)], None),
    ]);
    assert!(find_exact_rcp_pcs(&Cfg::build(&overwritten).unwrap()).is_empty());

    // 6. Chain exceeding EXACT_RCP_MAX_DEPTH (5 hops > 4) -> bounded, must stop safely.
    let deep = prog(&[
        ("V_RCP_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 1)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", V + 2)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 3)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", V + 4)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", V + 5)], None),
        ("V_FLOOR_F32", "ENC_VOP1", &[("VDST", 7), ("SRC0", V + 6)], None),
    ]);
    assert!(find_exact_rcp_pcs(&Cfg::build(&deep).unwrap()).is_empty());

    // 7. Cyclic CFG back-edge loop without rounding op -> terminates immediately and returns empty.
    let cyclic = prog(&[
        ("V_RCP_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
        ("V_ADD_F32", "ENC_VOP2", &[("VDST", 1), ("SRC0", V + 1), ("VSRC1", 2)], None),
        // Jump back to V_ADD_F32 (PC = 4): target = (PC + 4) + (-2 * 4) = 12 - 8 = 4.
        ("S_BRANCH", "ENC_SOPP", &[("SIMM16", 0xFFFE)], None),
    ]);
    assert!(find_exact_rcp_pcs(&Cfg::build(&cyclic).unwrap()).is_empty());
}

#[test]
fn exact_rcp_emits_double_precision_div_only_when_feeding_round() {
    let ko = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let one_f64_bits = 1.0f64.to_bits();

    let round_prog = prog(&[
        ("V_RCP_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
        ("V_FLOOR_F32", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 1)], None),
    ]);
    let fast_prog = prog(&[
        ("V_RCP_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
        ("V_MUL_F32", "ENC_VOP2", &[("VDST", 2), ("SRC0", V + 1), ("VSRC1", 3)], None),
    ]);

    let exact_on = {
        let _g = OverrideGuard::set(&EXACT_RCP_OVERRIDE, Some(true));
        kernel::translate(&round_prog, ko).expect("exact rcp on")
    };
    let exact_off = {
        let _g = OverrideGuard::set(&EXACT_RCP_OVERRIDE, Some(false));
        kernel::translate(&round_prog, ko).expect("exact rcp off")
    };
    let unrelated_on = {
        let _g = OverrideGuard::set(&EXACT_RCP_OVERRIDE, Some(true));
        kernel::translate(&fast_prog, ko).expect("unrelated rcp")
    };

    // Rounding-fed v_rcp_f32 with feature ON uses pure FP32 Dekker bitwise-split NR —
    // NEVER `Feature::Doubles` / `Feature::DoubleExtensions` / `fpext` / `fptrunc` / `FMad`,
    // and preserves `Feature::DisableMathRefactoring` when combined with legacy ops!
    let bc_exact = bitcode_root(&exact_on);
    let flags_exact = sfi0_flags(&exact_on);
    assert_eq!(flags_exact & (SFI0_DOUBLES | SFI0_DOUBLE_EXTENSIONS), 0);
    assert!(!has_double_type(&bc_exact));
    assert!(!has_const_float_bits(&bc_exact, one_f64_bits));
    assert!(!has_cast_op(&bc_exact, CastOp::FPExt));
    assert!(!has_cast_op(&bc_exact, CastOp::FPTrunc));
    maybe_validate(&exact_on);
    if crate::gpu::recomp::dxc::create_instance().is_some() {
        let dis = validate::disassemble(&exact_on).expect("disasm exact_on");
        assert_eq!(dis.matches("@dx.op.tertiary.f32(i32 46,").count(), 0, "exact_rcp_f32 must not emit FMad:\n{dis}");
        assert_eq!(dis.matches(", -4096").count(), 2, "exact_rcp_f32 must split x and r with & 0xFFFF_F000:\n{dis}");
        assert!(dis.contains("201326592") && dis.contains("1920991232"), "exact_rcp_f32 must guard 0x0C000000..=0x72800000:\n{dis}");
        let dis_off = validate::disassemble(&exact_off).expect("disasm exact_off");
        assert_eq!(dis_off.matches(", -4096").count(), 0, "exact_rcp off must stay plain fdiv:\n{dis_off}");
        let dis_fast = validate::disassemble(&unrelated_on).expect("disasm unrelated_on");
        assert_eq!(dis_fast.matches(", -4096").count(), 0, "unrelated rcp must stay plain fdiv:\n{dis_fast}");

        // Combining V_MAD_F32 (`mad_nf`, which requires DisableMathRefactoring) + exact_rcp_f32
        // MUST preserve DisableMathRefactoring (entry-point metadata flag bit 1).
        let legacy_rcp = prog(&[
            ("V_MAD_F32", "ENC_VOP3", &[("VDST", 3), ("SRC0", V + 4), ("SRC1", V + 5), ("SRC2", V + 6)], None),
            ("V_RCP_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
            ("V_FLOOR_F32", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 1)], None),
        ]);
        let legacy_dxil = {
            let _g = OverrideGuard::set(&EXACT_RCP_OVERRIDE, Some(true));
            kernel::translate(&legacy_rcp, ko).expect("translate legacy+exact_rcp")
        };
        validate::validate(&legacy_dxil).expect("validate legacy+exact_rcp");
        let legacy_dis = validate::disassemble(&legacy_dxil).expect("disasm legacy+exact_rcp");
        let entry_flags: u64 = legacy_dis
            .lines()
            .find_map(|l| l.split("!{i32 0, i64 ").nth(1))
            .and_then(|rest| rest.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|n| n.parse().ok())
            .unwrap_or_else(|| panic!("missing entry-point flags metadata:\n{legacy_dis}"));
        assert_ne!(
            entry_flags & (1 << 1),
            0,
            "exact_rcp_f32 must not clear Feature::DisableMathRefactoring (bit 1, flags={entry_flags:#x}):\n{legacy_dis}"
        );
    }

    // Kill switch OFF keeps fast f32 reciprocal (no double flags or casts).
    let bc_off = bitcode_root(&exact_off);
    assert_eq!(sfi0_flags(&exact_off) & (SFI0_DOUBLES | SFI0_DOUBLE_EXTENSIONS), 0);
    assert!(!has_const_float_bits(&bc_off, one_f64_bits));
    assert!(!has_cast_op(&bc_off, CastOp::FPExt));
    assert!(!has_cast_op(&bc_off, CastOp::FPTrunc));
    maybe_validate(&exact_off);

    // Unrelated v_rcp_f32 stays on the fast f32 path even with feature ON.
    let bc_fast = bitcode_root(&unrelated_on);
    assert_eq!(sfi0_flags(&unrelated_on) & (SFI0_DOUBLES | SFI0_DOUBLE_EXTENSIONS), 0);
    assert!(!has_const_float_bits(&bc_fast, one_f64_bits));
    assert!(!has_cast_op(&bc_fast, CastOp::FPExt));
    assert!(!has_cast_op(&bc_fast, CastOp::FPTrunc));
    maybe_validate(&unrelated_on);
}

#[test]
fn gpu_exact_rcp_f32_fp32_nr_accuracy_and_specials() {
    use crate::gpu::recomp::{runner, CsInterface};
    if !matches!(runner::wave32_supported(), Ok(true)) {
        runner::skip_test("no wave32 GPU");
        return;
    }

    // 1. Compute kernel testing n = 1..=2048 (64 groups x 32 lanes):
    //    v1 = uitof(gid.x * 32 + tid.x + 1)
    //    v2 = v_rcp_f32(v1)            (feeds v_floor_f32 -> exact_rcp_f32!)
    //    v3 = v_mul_f32(v1, v2)
    //    v4 = v_floor_f32(v3)
    //    mem[idx * 2] = v2, mem[idx * 2 + 1] = v4
    let mut cs_code = Vec::new();
    for (name, enc, fields) in [
        ("S_LSHL_B32", "ENC_SOP2", &[("SDST", 2), ("SSRC0", 0), ("SSRC1", 133)][..]), // s2 = gid.x << 5
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 2), ("VSRC1", 0)]),      // v5 = idx (0..2047)
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 129), ("VSRC1", 5)]),    // v6 = n (1..2048)
        ("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 6)]),               // v1 = float(n)
        ("V_RCP_F32", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 1)]),                   // v2 = exact_rcp(n)
        ("V_MUL_F32", "ENC_VOP2", &[("VDST", 3), ("SRC0", V + 1), ("VSRC1", 2)]),     // v3 = n * rcp(n)
        ("V_FLOOR_F32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 3)]),                 // v4 = floor(n * rcp(n))
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 8), ("SRC0", 131), ("VSRC1", 5)]),   // v8 = idx * 8 (byte off)
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)]),                     // v9 = 0
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 2), ("SADDR", 0x7D), ("OFFSET", 0)]),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 4), ("SADDR", 0x7D), ("OFFSET", 4)]),
        ("S_ENDPGM", "ENC_SOPP", &[]),
    ] {
        cs_code.extend(encode(name, enc, fields, None).unwrap());
    }
    let cs = CsInterface { threads: [32, 1, 1], user_sgprs: 0, tgid: [true, false, false], tg_size: false, tid_components: 1 };
    let ko = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let k = {
        let _g = OverrideGuard::set(&EXACT_RCP_OVERRIDE, Some(true));
        kernel::translate_compute(&cs_code, ko, &cs).expect("translate exact_rcp sweep")
    };
    assert_eq!(sfi0_flags(&k.dxil) & (SFI0_DOUBLES | SFI0_DOUBLE_EXTENSIONS), 0, "must have zero FP64 flags");
    validate::validate(&k.dxil).expect("validate exact_rcp sweep");

    let mem = vec![0u32; 2048 * 2];
    let out = runner::dispatch(&k.dxil, [64, 1, 1], &[], &mem).expect("GPU run exact_rcp 1..=2048");
    let mut max_ulp = 0u32;
    for n in 1u32..=2048 {
        let idx = (n - 1) as usize;
        let got_bits = out[idx * 2];
        let got_floor = f32::from_bits(out[idx * 2 + 1]);
        let nf = n as f32;
        let want = 1.0f32 / nf;
        let ulp = got_bits.abs_diff(want.to_bits());
        max_ulp = max_ulp.max(ulp);
        assert!(
            ulp <= 1,
            "exact_rcp({n}) exceeded 1 ULP: got={:#010x} ({}) want={:#010x} ({want}) ulp={ulp}",
            got_bits,
            f32::from_bits(got_bits),
            want.to_bits()
        );
        let ieee_floor = (nf * want).floor();
        assert_eq!(
            got_floor, ieee_floor,
            "floor({n} * exact_rcp({n})) mismatch: got={got_floor} want={ieee_floor}"
        );
        if n.is_power_of_two() || n <= 40 {
            assert_eq!(got_floor, 1.0, "floor({n} * exact_rcp({n})) must be 1.0");
        }
    }
    eprintln!("gpu_exact_rcp_f32_fp32_nr_accuracy_and_specials: n=1..=2048 max_ulp={max_ulp}");

    // 2. Special values: ±0, ±Inf, NaN, MIN_POSITIVE, MAX, subnormal 1e-40, boundary 2^126.
    let spec_code = prog(&[
        ("V_RCP_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
        ("V_FLOOR_F32", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 1)], None),
    ]);
    let spec_dxil = {
        let _g = OverrideGuard::set(&EXACT_RCP_OVERRIDE, Some(true));
        kernel::translate(&spec_code, ko).expect("translate exact_rcp specials")
    };
    assert_eq!(sfi0_flags(&spec_dxil) & (SFI0_DOUBLES | SFI0_DOUBLE_EXTENSIONS), 0);
    validate::validate(&spec_dxil).expect("validate exact_rcp specials");

    let specials: [f32; 17] = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MIN_POSITIVE,            // 2^-126
        -f32::MIN_POSITIVE,           // -2^-126
        f32::MAX,
        -f32::MAX,
        1e-40_f32,
        -1e-40_f32,
        f32::from_bits(0x7E80_0000),  // 2^126 (1/x = MIN_POSITIVE)
        f32::from_bits(0x7E80_0001),  // 2^126 + 1 ULP
        f32::from_bits(0x007F_FFFF),  // max positive subnormal
        f32::from_bits(0x7E00_0000),  // 2^125 (1/x = 2^-125)
        f32::from_bits(0x72C0_0000),  // 1.5 * 2^102 (near upper Dekker band)
        f32::from_bits(0x0C40_0000),  // 1.5 * 2^-103 (near lower Dekker band)
    ];
    let mut st = runner::KernelState::default();
    for (i, &x) in specials.iter().enumerate() {
        st.vgpr[i][0] = x.to_bits();
    }
    let r = runner::run(&spec_dxil, &st, &[]).expect("GPU run exact_rcp specials");
    let got = |i: usize| f32::from_bits(r.vgpr[i][1]);
    assert_eq!(got(0).to_bits(), f32::INFINITY.to_bits(), "+0.0 -> +Inf");
    assert_eq!(got(1).to_bits(), f32::NEG_INFINITY.to_bits(), "-0.0 -> -Inf");
    assert_eq!(got(2).to_bits(), 0.0f32.to_bits(), "+Inf -> +0.0");
    assert_eq!(got(3).to_bits(), (-0.0f32).to_bits(), "-Inf -> -0.0");
    assert!(got(4).is_nan(), "NaN -> NaN");
    assert!(got(5).to_bits().abs_diff((1.0f32 / f32::MIN_POSITIVE).to_bits()) <= 1, "MIN_POSITIVE: got={}", got(5));
    assert!(got(6).to_bits().abs_diff((1.0f32 / -f32::MIN_POSITIVE).to_bits()) <= 1, "-MIN_POSITIVE: got={}", got(6));
    assert!(!got(7).is_nan() && got(7) >= 0.0 && got(7) <= 1e-37, "f32::MAX must not produce NaN/Inf: got={}", got(7));
    assert!(!got(8).is_nan() && got(8) <= 0.0 && got(8) >= -1e-37, "-f32::MAX must not produce NaN/Inf: got={}", got(8));
    assert!(!got(9).is_nan() && (got(9).is_infinite() && got(9).is_sign_positive() || got(9) > 1e38), "1e-40 subnormal: got={}", got(9));
    assert!(!got(10).is_nan() && (got(10).is_infinite() && got(10).is_sign_negative() || got(10) < -1e38), "-1e-40 subnormal: got={}", got(10));
    assert!(got(11).to_bits().abs_diff(f32::MIN_POSITIVE.to_bits()) <= 1, "2^126 -> MIN_POSITIVE: got={}", got(11));
    assert!(!got(12).is_nan() && got(12) >= 0.0 && got(12) <= f32::MIN_POSITIVE, "2^126 + 1 ULP: got={}", got(12));
    assert!(!got(13).is_nan() && (got(13).is_infinite() && got(13).is_sign_positive() || got(13) > 1e37), "max subnormal: got={}", got(13));
    assert_eq!(got(14).to_bits(), f32::from_bits(0x0100_0000).to_bits(), "2^125 -> 2^-125");
    assert!(got(15).to_bits().abs_diff((1.0f32 / specials[15]).to_bits()) <= 1, "1.5 * 2^102: got={}", got(15));
    assert!(got(16).to_bits().abs_diff((1.0f32 / specials[16]).to_bits()) <= 1, "1.5 * 2^-103: got={}", got(16));
}

//! Instruction semantics: one RDNA2 instruction → HLSL statements.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use super::{elements_at, output_comp_count, output_comp_start, output_param, pos_clip_exports, ps_attribute_slot, ps_input_vgpr, ps_interp_f16_target, ps_mov_is_fp16, ps_slot_attribute, ranked, Mode, MsInterface, Options, ParamPacking, KERNEL_EXPORTS, KERNEL_LANES, KERNEL_SCC_SLOT, KERNEL_SGPRS, KERNEL_SPLIT_MAGIC, KERNEL_SPLIT_SGPRS, KERNEL_VGPRS, MESH_HEADER};
use super::upper_lanes::Read;
use crate::gpu::dxbc::SigElement;
use crate::gpu::rdna2::{self, Decoded, Encoding, Operand, Variant};

pub(super) enum Flow {
    Next,
    Jump(u64),
    JumpExpr(String),
    Cond(String, u64),
    End,
}

pub(super) struct Em {
    /// whole-wave reductions (`graphics_reductions`)
    pub reductions: super::Reductions,
    opt: Options,
    out: String,
    pub indent: usize,
    sgprs: BTreeSet<u64>,
    vgprs: BTreeSet<u64>,
    pub unsupported: BTreeMap<String, usize>,
    /// "mnemonic: reason" → count
    pub unsupported_why: BTreeMap<String, usize>,
    pub ignored: BTreeMap<String, usize>,
    tmp: usize,
    /// extra write enable of the current DPP16 instruction
    dpp_enable: Option<String>,
    /// PS: interpolation modifier per attribute ("", "centroid", "nointerpolation" …)
    pub ps_modes: BTreeMap<u32, String>,
    /// PS: an export controlling pixel survival (VM=1, or DONE=1 fallback) was emitted
    ps_done: bool,
    /// PS: program has at least one EXP with VM=1 (pixel survival follows VM rather than DONE)
    has_ps_vm: bool,
    /// PS: an exp mrtz wrote the sample mask (declare and default-init SV_Coverage)
    ps_writes_mask: bool,
    /// PS: mapping from RDNA2 `exp mrt<k>` target index to declared OSG1 `SV_Target<j>` index
    pub ps_mrt_map: [Option<u32>; 8],
    /// VS/MS: starting `exp posN` target (`13`/`14`) for clip/cull vectors (`pos_clip_base`)
    pub pos_clip_base: Option<u64>,
    /// LDS used (compute): declare the groupshared array
    uses_lds: bool,
    /// scratch_* used: declare the per-lane private memory
    uses_scratch: bool,
    /// split wave64 (`x64`): words one exchange carries (1: masks and lane reads, up to 16:
    /// coherent scalar loads, 32: `ds_bpermute`)
    x64_words: usize,
    /// Mask-producing instruction PC and starting SGPR destinations that require
    /// full reconstruction (split-wave exchange or pixel helper quad reads).
    pub full_mask_destinations: BTreeMap<u64, u128>,
    /// wave64 VS / PS on a GPU with 32-lane waves only: what the console's lanes 32..63 hold
    /// where the program reads them (`upper_lanes`), used when the wave has 32 lanes
    pub upper: Option<super::upper_lanes::UpperLanes>,
    /// pc of the instruction being emitted
    cur_pc: u64,
    /// MIMG instruction address → its sampler's S# when the code builds it from constants
    pub static_ss: BTreeMap<u64, [u32; 4]>,
    /// loops emitted so far with a pass count of their own (`loop_guard`)
    loop_ids: u32,
    /// the static samplers sampled with: (S#, comparison), in register order
    pub static_used: Vec<([u32; 4], bool)>,
    /// highest VGPR the program references (v_movrel* ranges)
    pub max_vgpr: u64,
    /// program contains an f16 VALU/interp instruction whose rounding obeys `MODE[3:2]`
    has_f16_round_op: bool,
    /// program contains an f64 instruction whose rounding obeys `MODE[3:2]`
    has_f64_round_op: bool,
    /// program writes a non-default `MODE[3:2]` and uses f16 ops (emits `ucl_fp16_rm`)
    dynamic_f16_rm: bool,
    track_frexp_denorm: bool,
    /// multi-warp Compute/Mesh shader containing `s_barrier`: use early-exit-safe, bounded
    /// LDS arrival barrier (`ucl_s_barrier`) so RDNA2 early `s_endpgm`, `LOOP_GUARD` exits,
    /// or split-wave64 desyncs cannot permanently hang an NVIDIA SM at `bar.sync`.
    safe_barrier: bool,
    /// any console group barrier; with LDS, this excludes cross-wave-local remapping
    has_s_barrier: bool,
    group_uav_fence: bool,
    /// the T# SGPRs of the program's image stores and atomics (`image_write_srsrcs`)
    img_writes: Vec<u64>,
    /// compute program needs `globallycoherent` on flat memory windows (`needs_coherent_mem`)
    pub coherent_mem: bool,
    /// `UCL_PER_ACCESS_COHERENT=1`: annotate `globallycoherent` per-access on heap windows
    /// (when `coherent_mem && opt.heap_windows && windows > 1 && !has_mem_cache_inv`)
    pub per_access_coherent: bool,
    /// `UCL_COHERENT_IMAGES=1`/`all` (or `sync` on selected non-graphics shaders): route GLC/DLC
    /// image ops and image atomics through `globallycoherent RWTexture*` and emit
    /// `DeviceMemoryBarrier()` on console global fences
    pub coherent_images: bool,
    /// `coherent_images` && program combines stores with cross-workgroup sync (`has_global_uav_sync`)
    pub global_uav_sync: bool,
    /// `coherent_images` && program has GLC/DLC image loads (`has_glc_or_dlc_image_load`)
    pub coherent_image_load: bool,
    /// the program writes LDS (`writes_lds`): in the split wave64 form its LDS reads and
    /// atomics keep the console wave's order (`ucl_x_lw`)
    pub writes_lds: bool,
}

/// Instructions without an effect in this execution model.
const NOOPS: &[&str] = &[
    "s_nop", "s_waitcnt", "s_waitcnt_vscnt", "s_waitcnt_vmcnt", "s_waitcnt_expcnt", "s_waitcnt_lgkmcnt", "s_waitcnt_depctr",
    "s_inst_prefetch", "s_clause", "s_code_end", "s_setprio", "s_sleep", "s_icache_inv", "s_dcache_inv", "s_gl1_inv", "s_ttracedata",
    "s_ttracedata_imm", "v_nop", "s_denorm_mode", "s_sendmsg", "s_sendmsghalt",
    "s_set_gpr_idx_off", "s_version", "buffer_gl0_inv", "buffer_gl1_inv", "ds_nop",
];

fn sname(code: u64) -> Option<String> {
    Some(match code {
        0..=105 => format!("s{code}"),
        106 => "vcc_lo".into(),
        107 => "vcc_hi".into(),
        108..=123 => format!("ttmp{}", code - 108),
        124 => "m0".into(),
        126 => "exec_lo".into(),
        127 => "exec_hi".into(),
        _ => return None,
    })
}

fn f32_const(code: u64) -> Option<f32> {
    Some(match code {
        240 => 0.5,
        241 => -0.5,
        242 => 1.0,
        243 => -1.0,
        244 => 2.0,
        245 => -2.0,
        246 => 4.0,
        247 => -4.0,
        248 => 0.159_154_94,
        _ => return None,
    })
}

fn f16_const(code: u64) -> Option<u32> {
    Some(match code {
        240 => 0x3800,
        241 => 0xB800,
        242 => 0x3C00,
        243 => 0xBC00,
        244 => 0x4000,
        245 => 0xC000,
        246 => 0x4400,
        247 => 0xC400,
        248 => 0x3118,
        _ => return None,
    })
}

fn hex(v: u32) -> String {
    format!("0x{v:08X}u")
}

/// Layout of the SDWA / DPP extension dword for this instruction's base encoding.
pub(crate) fn ext_encoding(d: &Decoded) -> Option<&'static Encoding> {
    let base = match d.enc.name {
        "ENC_VOP1" => "VOP1",
        "ENC_VOP2" => "VOP2",
        "ENC_VOPC" => "VOPC",
        _ => return None,
    };
    let name = match (d.variant, base) {
        (Variant::Sdwa, "VOPC") => "VOPC_VOP_SDWA_SDST_ENC".to_string(),
        (Variant::Sdwa, b) => format!("{b}_VOP_SDWA"),
        (Variant::Dpp16, b) => format!("{b}_VOP_DPP16"),
        (Variant::Dpp8, b) => format!("{b}_VOP_DPP8"),
        _ => return None,
    };
    rdna2::encoding(&name)
}

/// A destination register (pair).
#[derive(Clone)]
enum Dst {
    V(u64),
    S(u64),
    Null,
}

/// Decode `OPR_HWREG` (`SIMM16` of `s_setreg*`): `(id, offset, width)`.
/// `id == 1` is `HW_REG_MODE`, where `[1:0]` is `FP_ROUND_MODE_SP` (f32) and `[3:2]` is
/// `FP_ROUND_MODE_DP` (f64 and f16).
fn decode_hwreg(simm16: u16) -> (u32, u32, u32) {
    let id = (simm16 & 0x3F) as u32;
    let offset = ((simm16 >> 6) & 0x1F) as u32;
    let width = (((simm16 >> 11) & 0x1F) + 1) as u32;
    (id, offset, width)
}

/// Source bit that a `s_setreg*` field writes to MODE[4] (FP32 denormal input preserve).
fn frexp_f32_denorm_shift(simm16: u16) -> Option<u32> {
    let (id, offset, width) = decode_hwreg(simm16);
    (id == 1 && (offset..offset + width).contains(&4)).then(|| 4 - offset)
}

pub(crate) fn writes_frexp_f32_denorm(d: &Decoded) -> bool {
    match d.inst.name {
        "S_DENORM_MODE" => true,
        "S_SETREG_IMM32_B32" | "S_SETREG_B32" => {
            let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) as u16;
            frexp_f32_denorm_shift(simm).is_some()
        }
        _ => false,
    }
}

pub(crate) fn tracks_frexp_f32_denorm(insts: &[Decoded]) -> bool {
    insts.iter().any(|d| d.inst.name == "V_FREXP_EXP_I32_F32")
        && insts.iter().any(writes_frexp_f32_denorm)
}

/// Bits of `MODE[1:0]` (sp) and `MODE[3:2]` (dp/f16) touched by a `s_setreg*` `SIMM16`.
/// Returns `(sp_mask, dp_mask)` (each 2 bits) and `offset`. Non-`MODE` registers return `(0, 0, 0)`.
fn hwreg_mode_round_masks(simm16: u16) -> (u32, u32, u32) {
    let (id, offset, width) = decode_hwreg(simm16);
    if id != 1 {
        return (0, 0, 0);
    }
    let covers = |b: u32| b >= offset && b < offset + width;
    let sp = (covers(0) as u32) | ((covers(1) as u32) << 1);
    let dp = (covers(2) as u32) | ((covers(3) as u32) << 1);
    (sp, dp, offset)
}

/// Immediate value written to `MODE[base +: 2]` (masked to `mask`) by `s_setreg_imm32_b32`.
fn hwreg_imm_field(imm: u32, offset: u32, base: u32, mask: u32) -> u32 {
    let mut v = 0u32;
    if mask & 1 != 0 {
        v |= (imm >> (base - offset)) & 1;
    }
    if mask & 2 != 0 {
        v |= ((imm >> (base + 1 - offset)) & 1) << 1;
    }
    v
}

/// Instructions whose f16 output rounding obeys `MODE[3:2]` (`FP_ROUND_MODE_DP`).
fn is_f16_rounded_op(name: &str) -> bool {
    matches!(
        name,
        "v_interp_p2_f16"
            | "v_cvt_f16_f32"
            | "v_fma_mixlo_f16"
            | "v_fma_mixhi_f16"
            | "v_pk_add_f16"
            | "v_pk_mul_f16"
            | "v_pk_fma_f16"
            | "v_pk_fmac_f16"
            | "v_pk_min_f16"
            | "v_pk_max_f16"
            | "v_add_f16"
            | "v_sub_f16"
            | "v_subrev_f16"
            | "v_mul_f16"
            | "v_min_f16"
            | "v_max_f16"
            | "v_fma_f16"
            | "v_med3_f16"
            | "v_min3_f16"
            | "v_max3_f16"
            | "v_frexp_mant_f16"
            | "v_mad_f16"
            | "v_div_fixup_f16"
            | "v_fmac_f16"
            | "v_fmamk_f16"
            | "v_fmaak_f16"
            | "v_ldexp_f16"
            | "v_rcp_f16"
            | "v_rsq_f16"
            | "v_sqrt_f16"
            | "v_log_f16"
            | "v_exp_f16"
            | "v_sin_f16"
            | "v_cos_f16"
            | "v_fract_f16"
            | "v_floor_f16"
            | "v_ceil_f16"
            | "v_trunc_f16"
            | "v_rndne_f16"
            | "v_cvt_f16_u16"
            | "v_cvt_f16_i16"
    )
}

/// Instructions whose f64 rounding obeys `MODE[3:2]` (`FP_ROUND_MODE_DP`).
fn is_f64_rounded_op(name: &str) -> bool {
    name.contains("_f64")
        && !name.starts_with("v_cmp_")
        && !name.starts_with("v_cmpx_")
        && !matches!(name, "v_cvt_f32_f64" | "v_cvt_i32_f64" | "v_cvt_u32_f64" | "v_frexp_exp_i32_f64")
}

/// HLSL expression converting float expression `e` to a 16-bit half (`0..=0xFFFF`).
fn to_f16_expr(dynamic_rm: bool, e: &str) -> String {
    if dynamic_rm {
        to_f16_rounded_expr(true, e)
    } else {
        format!("(f32tof16({e}) & 0xFFFFu)")
    }
}

/// Round an exact binary32 input in the selected RDNA mode. Legacy `f32tof16`
/// uses round-toward-zero. The default RDNA mode is round-to-nearest-even.
fn to_f16_rounded_expr(dynamic_rm: bool, e: &str) -> String {
    let rm = if dynamic_rm { "ucl_fp16_rm" } else { "0u" };
    format!("f32_to_f16_rm({e}, {rm})")
}


/// `ucl_x_lw` bits: LDS written, LDS read since the halves last met.
pub(crate) const LDS_WROTE: u32 = 1;
pub(crate) const LDS_READ: u32 = 2;

impl Em {
    pub fn new(opt: Options) -> Self {
        Em {
            opt,
            reductions: Default::default(),
            out: String::new(),
            indent: 1,
            sgprs: BTreeSet::new(),
            vgprs: BTreeSet::new(),
            unsupported: BTreeMap::new(),
            unsupported_why: BTreeMap::new(),
            ignored: BTreeMap::new(),
            tmp: 0,
            dpp_enable: None,
            ps_modes: BTreeMap::new(),
            ps_done: false,
            has_ps_vm: false,
            ps_writes_mask: false,
            ps_mrt_map: [None; 8],
            pos_clip_base: None,
            uses_lds: false,
            uses_scratch: false,
            x64_words: 1,
            full_mask_destinations: BTreeMap::new(),
            upper: None,
            cur_pc: 0,
            static_ss: BTreeMap::new(),
            loop_ids: 0,
            static_used: Vec::new(),
            max_vgpr: 0,
            has_f16_round_op: false,
            has_f64_round_op: false,
            dynamic_f16_rm: false,
            track_frexp_denorm: false,
            safe_barrier: false,
            has_s_barrier: false,
            group_uav_fence: false,
            img_writes: Vec::new(),
            coherent_mem: false,
            per_access_coherent: false,
            coherent_images: false,
            global_uav_sync: false,
            coherent_image_load: false,
            writes_lds: false,
        }
    }

    /// Hardware wave count for Compute / Mesh threadgroups (`None` for other stages).
    fn compute_or_mesh_hw_waves(&self) -> Option<u32> {
        let threads = match &self.opt.mode {
            Mode::Compute(cs) => cs.threads.iter().product::<u32>(),
            Mode::Mesh(ms) => ms.threads,
            _ => return None,
        };
        let hw_lanes = if self.x64() || !self.opt.wave64 { 32 } else { 64 };
        Some(threads.div_ceil(hw_lanes).max(1))
    }

    /// Pre-scan the program for f16/f64 rounding-sensitive ops, non-default `MODE[3:2]` writes,
    /// and multi-warp `s_barrier` usage (for early-exit-safe, bounded `ucl_s_barrier`).
    pub fn configure_round_modes(&mut self, insts: &[Decoded], stop_at_endpgm: bool) {
        self.track_frexp_denorm = tracks_frexp_f32_denorm(insts);
        self.img_writes = image_write_srsrcs(insts);
        let gfx = matches!(self.opt.mode, Mode::Vertex(_) | Mode::Pixel(_));
        self.coherent_images = coherent_images_for_insts(insts, gfx);
        self.global_uav_sync = self.coherent_images && has_global_uav_sync(insts);
        self.coherent_image_load = self.coherent_images && has_glc_or_dlc_image_load(insts);
        let mut writes_nonzero_dp = false;
        let mut has_s_barrier = false;
        for d in insts {
            let name = d.inst.name.to_ascii_lowercase();
            if stop_at_endpgm && matches!(name.as_str(), "s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done") {
                break;
            }
            if name == "s_barrier" {
                has_s_barrier = true;
            }
            if matches!(self.opt.mode, Mode::Pixel(_)) && d.enc.name == "ENC_EXP" && rdna2::field_value(d.enc, &d.words, "VM") == Some(1) {
                self.has_ps_vm = true;
            }
            if is_f16_rounded_op(&name) {
                self.has_f16_round_op = true;
            }
            if is_f64_rounded_op(&name) {
                self.has_f64_round_op = true;
            }
            match name.as_str() {
                "s_round_mode" => {
                    let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) as u16;
                    if (simm >> 2) & 3 != 0 {
                        writes_nonzero_dp = true;
                    }
                }
                "s_setreg_imm32_b32" => {
                    let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) as u16;
                    let (_, dp_mask, off) = hwreg_mode_round_masks(simm);
                    if dp_mask != 0 && hwreg_imm_field(d.literal.unwrap_or(0), off, 2, dp_mask) != 0 {
                        writes_nonzero_dp = true;
                    }
                }
                "s_setreg_b32" => {
                    let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) as u16;
                    let (_, dp_mask, _) = hwreg_mode_round_masks(simm);
                    if dp_mask != 0 {
                        writes_nonzero_dp = true;
                    }
                }
                _ => {}
            }
        }
        self.dynamic_f16_rm = writes_nonzero_dp && self.has_f16_round_op && !self.has_f64_round_op;
        self.has_s_barrier = has_s_barrier;
        self.group_uav_fence = has_s_barrier && self.opt.wave64 && matches!(self.opt.mode, Mode::Compute(_))
            && crate::gpu::dxil::has_global_store_and_load(insts);
        self.safe_barrier = has_s_barrier
            && self.compute_or_mesh_hw_waves().is_some_and(|w| w > 1)
            && safe_barrier_wanted();
    }

    pub fn take(&mut self) -> String {
        std::mem::take(&mut self.out)
    }

    fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn t(&mut self) -> String {
        self.tmp += 1;
        format!("t{}", self.tmp)
    }

    /// A wave64 program on a GPU with 32-lane waves only: each console wave runs as two
    /// hardware wave32 halves that exchange masks and lane values (`PRELUDE_X64`,
    /// docs/wave64-on-wave32.md).
    fn x64(&self) -> bool {
        self.opt.wave64 && self.opt.split_wave64 && matches!(self.opt.mode, Mode::Kernel | Mode::Compute(_) | Mode::Mesh(_) | Mode::Geometry(_))
    }

    /// An upper-lane spill shadow may need to distinguish a present native lane from a lane
    /// that the PC wave did not launch.
    fn upper_presence(&self) -> bool {
        self.upper.as_ref().is_some_and(|u| u.shadows.iter().any(|&(_, l)| l >= 32))
    }

    /// A wave64 VS / PS needs `ucl_hw32` only when a read replaces an absent upper lane with a
    /// proven constant in 32-lane hardware waves.
    fn upper_const(&self) -> bool {
        self.upper.as_ref().is_some_and(|u| u.reads.values().any(|r| matches!(r, Read::Const(_))))
    }

    /// `ballot` of the program's wave (both halves' words in the split form, the helper lanes'
    /// bits in a pixel shader).
    fn ballot_fn(&self) -> &'static str {
        if self.x64() {
            "ucl_x_ballot"
        } else if matches!(self.opt.mode, Mode::Pixel(_)) {
            "ballot_px"
        } else {
            "ballot"
        }
    }

    /// Lane read whose source lane the ISA keeps in the reader's 32-lane half (DPP16, DPP8,
    /// ds_swizzle, v_permlane(x)16).
    fn rla_half_fn(&self) -> &'static str {
        if self.x64() {
            "ucl_x_rla_half"
        } else {
            "rla"
        }
    }

    /// Lane read with the same lane index in every lane (v_readlane, v_readfirstlane).
    fn rla_uniform_fn(&self) -> &'static str {
        if self.x64() {
            "ucl_x_rla_uniform"
        } else if matches!(self.opt.mode, Mode::Pixel(_)) {
            "rla_uniform"
        } else {
            "rla"
        }
    }

    fn act(&self) -> &'static str {
        // no short-circuit `?:` (HLSL 2021 makes it a branch – one per instruction at -O0)
        if self.opt.wave64 {
            "lanebit(exec_lo, exec_hi)"
        } else {
            "(((exec_lo >> lane_id) & 1u) != 0u)"
        }
    }

    fn unsupported(&mut self, d: &Decoded, why: &str) {
        let m = rdna2::mnemonic(d);
        *self.unsupported_why.entry(format!("{m}: {why}")).or_default() += 1;
        *self.unsupported.entry(m).or_default() += 1;
        let txt = rdna2::format(d);
        self.line(&format!("/* UNSUPPORTED ({why}): {txt} */"));
    }

    // ---------------------------------------------------------------- registers

    fn sreg(&mut self, code: u64) -> String {
        match sname(code) {
            Some(n) => {
                self.sgprs.insert(code);
                n
            }
            None => "0u".into(),
        }
    }

    fn vreg(&mut self, n: u64) -> String {
        self.vgprs.insert(n);
        format!("v{n}")
    }

    fn mask_zero(&mut self, lo: u64) -> String {
        let l = self.sreg(lo);
        if self.opt.wave64 {
            let h = self.sreg(lo + 1);
            format!("({l} | {h}) == 0u")
        } else {
            format!("{l} == 0u")
        }
    }

    /// 32-bit value of a scalar source code (0..255) or VALU source (256+ = VGPR).
    fn code32(&mut self, code: u64, lit: Option<u32>, f16: bool) -> Option<String> {
        Some(match code {
            0..=124 | 126 | 127 => self.sreg(code),
            125 => "0u".into(),
            128..=192 => format!("{}u", code - 128),
            193..=208 => hex((-((code - 192) as i64)) as u32),
            240..=248 => {
                if f16 {
                    hex(f16_const(code)?)
                } else {
                    hex(f32_const(code)?.to_bits())
                }
            }
            251 => format!("(uint)({})", self.mask_zero(106)),
            252 => format!("(uint)({})", self.mask_zero(126)),
            253 => "scc".into(),
            255 => hex(lit?),
            256..=511 => self.vreg(code - 256),
            // flat apertures (shared/private base and limit): the flat memory model has none
            235..=238 => "0u".into(),
            // POPS exiting wave id: every overlapping earlier wave has already left, so the
            // ordered-section wait passes at once (no ROV ordering yet – known limitation)
            239 => "0x7FFFFFFFu".into(),
            _ => return None,
        })
    }

    /// 64-bit value (lo, hi) of a scalar source code.
    /// In RDNA2 ISA, a 32-bit literal (`code == 255`) goes in the high 32 bits for f64
    /// operands (`{0, lit}`) and in the low 32 bits for integer/bitmask operands (`{lit, 0}`).
    fn code64(&mut self, code: u64, lit: Option<u32>, f64: bool) -> Option<(String, String)> {
        Some(match code {
            0..=123 | 126 => (self.sreg(code), self.sreg(code + 1)),
            125 => ("0u".into(), "0u".into()),
            128..=192 => (format!("{}u", code - 128), "0u".into()),
            193..=208 => (hex((-((code - 192) as i64)) as u32), hex(0xFFFF_FFFF)),
            248 => (hex(0x6DC9_C882), hex(0x3FC4_5F30)), // 1/(2*pi) as a double
            240..=247 => {
                let b = (f32_const(code)? as f64).to_bits();
                (hex(b as u32), hex((b >> 32) as u32))
            }
            251 => (format!("(uint)({})", self.mask_zero(106)), "0u".into()),
            252 => (format!("(uint)({})", self.mask_zero(126)), "0u".into()),
            253 => ("scc".into(), "0u".into()),
            255 => if f64 { ("0u".into(), hex(lit?)) } else { (hex(lit?), "0u".into()) },
            256..=510 => (self.vreg(code - 256), self.vreg(code - 255)),
            _ => return None,
        })
    }

    fn field(d: &Decoded, f: &str) -> u64 {
        rdna2::field_value(d.enc, &d.words, f).unwrap_or(0) * rdna2::register_scale(f)
    }

    /// Value of an input operand as one 32-bit expression.
    fn read(&mut self, d: &Decoded, o: &Operand, f16: bool) -> Option<String> {
        match o.field {
            Some("LITERAL") => Some(hex(d.literal?)),
            Some(f) => {
                let v = Self::field(d, f);
                let width = d.enc.field_width(f);
                if o.ty.starts_with("OPR_VGPR") && width <= 8 {
                    return Some(self.vreg(v));
                }
                match o.ty {
                    "OPR_SIMM16" => Some(format!("{}u", v)),
                    "OPR_SIMM32" => Some(hex(d.literal?)),
                    _ if width >= 9 => self.code32(v, d.literal, f16),
                    _ => self.code32(v, d.literal, f16),
                }
            }
            None => match o.ty {
                "OPR_VCC" => Some(self.sreg(106)),
                "OPR_EXEC" | "OPR_SDST_EXEC" => Some(self.sreg(126)),
                "OPR_SDST_M0" => Some(self.sreg(124)),
                "OPR_SSRC_SPECIAL_SCC" => Some("scc".into()),
                _ => None,
            },
        }
    }

    fn read64(&mut self, d: &Decoded, o: &Operand, f64: bool) -> Option<(String, String)> {
        match o.field {
            Some(f) => {
                let v = Self::field(d, f);
                if o.ty.starts_with("OPR_VGPR") && d.enc.field_width(f) <= 8 {
                    return Some((self.vreg(v), self.vreg(v + 1)));
                }
                self.code64(v, d.literal, f64)
            }
            None => match o.ty {
                "OPR_VCC" => Some((self.sreg(106), self.sreg(107))),
                "OPR_EXEC" | "OPR_SDST_EXEC" => Some((self.sreg(126), self.sreg(127))),
                _ => None,
            },
        }
    }

    fn dst_of(d: &Decoded, o: &Operand) -> Dst {
        match o.field {
            Some(f) => {
                let v = Self::field(d, f);
                match o.ty {
                    "OPR_EXEC" => Dst::S(126),
                    "OPR_VCC" => Dst::S(106),
                    t if t.starts_with("OPR_VGPR") => Dst::V(v),
                    _ if v == 125 => Dst::Null,
                    _ if v > 127 => Dst::Null,
                    _ => Dst::S(v),
                }
            }
            None => match o.ty {
                "OPR_VCC" => Dst::S(106),
                "OPR_EXEC" => Dst::S(126),
                _ => Dst::Null,
            },
        }
    }

    /// Explicit operands: (outputs, inputs) in spec order.
    fn ops(d: &Decoded) -> (Vec<&'static Operand>, Vec<&'static Operand>) {
        let mut outs = Vec::new();
        let mut ins = Vec::new();
        for o in d.ienc.operands {
            if o.implicit && !(o.field.is_none() && o.ty == "OPR_VCC") {
                continue;
            }
            if o.output {
                outs.push(o);
            } else if o.input {
                ins.push(o);
            }
        }
        (outs, ins)
    }

    fn write32(&mut self, dst: &Dst, val: &str) {
        match dst {
            // select, not `if`: straight-line code (a branch per VALU write was more than the
            // driver's compiler could take on a 15 000-instruction console shader)
            Dst::V(n) => {
                let v = self.vreg(*n);
                let a = self.act();
                self.line(&format!("{v} = select({a}, {val}, {v});"));
            }
            Dst::S(n) => {
                let s = self.sreg(*n);
                self.line(&format!("{s} = {val};"));
            }
            Dst::Null => {}
        }
    }

    fn write64(&mut self, dst: &Dst, lo: &str, hi: &str) {
        match dst {
            Dst::V(n) => {
                let (a, b) = (self.vreg(*n), self.vreg(*n + 1));
                let act = self.act();
                self.line(&format!("{a} = select({act}, {lo}, {a}); {b} = select({act}, {hi}, {b});"));
            }
            Dst::S(n) => {
                let (a, b) = (self.sreg(*n), self.sreg(*n + 1));
                self.line(&format!("{a} = {lo}; {b} = {hi};"));
            }
            Dst::Null => {}
        }
    }

    /// Lane mask from a per-lane condition (inactive lanes give 0) into a register pair.
    fn write_mask(&mut self, dst: &Dst, cond: &str) {
        let a = self.act();
        let m = self.t();
        let mut ballot = self.ballot_fn();
        // no exchange (split) or quad reads (pixel) for a mask that is only ever read lane by
        // lane (the half's own word, the lane's own bit are enough), that goes nowhere, or that
        // is 0 in every lane anyway
        let local = match *dst {
            Dst::S(n) => n < 126 && self.full_mask_destinations.get(&self.cur_pc).is_some_and(|live| live & (1u128 << n) == 0),
            Dst::Null => true,
            Dst::V(_) => false,
        };
        if local || cond == "false" {
            if self.x64() {
                ballot = "ucl_x_ballot_local";
            } else if matches!(self.opt.mode, Mode::Pixel(_)) {
                ballot = "ballot_px_local";
            }
        }
        match if ballot == "ballot_px" { quad_bits(a, cond, &m) } else { None } {
            Some((reads, q)) => {
                if !reads.is_empty() {
                    self.line(&reads);
                }
                self.line(&format!("uint2 {m} = ballot_px_quad({q});"));
            }
            None => self.line(&format!("uint2 {m} = {ballot}(and({a}, ({cond})));")),
        }
        if self.opt.wave64 {
            self.write64(dst, &format!("{m}.x"), &format!("{m}.y"));
        } else {
            self.write32(dst, &format!("{m}.x"));
        }
    }

    fn lane_of(&mut self, lo: &str, hi: &str) -> String {
        if self.opt.wave64 {
            format!("lanebit({lo}, {hi})")
        } else {
            format!("lanebit({lo}, 0u)")
        }
    }

    // ---------------------------------------------------------------- one instruction

    /// Emit one basic block's instructions in order; stops at the first non-fallthrough flow.
    /// In split-wave64 mode, folds cross-half reduction tails (`v_readlane(v, L)` -> `v_op(v, s, v)`
    /// -> `v_readlane(v, L^32)`, 32-bit and 64-bit `v_add_f64`) into a single `ucl_x_meet()`.
    pub fn emit_insts(&mut self, block: &[Decoded], end: u64) -> Flow {
        let mut flow = Flow::Next;
        let mut i = 0;
        while i < block.len() {
            let emitted_from = self.out.len();
            if self.x64() {
                if let Some(consumed) = self.try_emit_x64_reduction_tail(&block[i..]) {
                    i += consumed;
                    self.x64_fail_closed_since(emitted_from);
                    continue;
                }
            }
            let next = block.get(i + 1).map(|n| n.pc).unwrap_or(end);
            flow = self.inst(&block[i], next);
            // A counter-paired half that timed out must not continue with the helper's
            // placeholder value: later stores would turn a synchronization failure into
            // plausible but undefined game output. The other half either returns here too
            // or times out at the same exchange.
            self.x64_fail_closed_since(emitted_from);
            if !matches!(flow, Flow::Next) {
                break;
            }
            i += 1;
        }
        flow
    }

    /// If `d` is a plain split-wave64 `v_readlane_b32` reading VGPR `v` at constant lane `0..63`
    /// that will emit an exchange, returns `(dst, v, lane)`.
    fn x64_const_readlane(&self, d: &Decoded) -> Option<(Dst, u64, u64)> {
        if d.variant != Variant::Plain || d.inst.name != "V_READLANE_B32" {
            return None;
        }
        if self.upper.as_ref().and_then(|u| u.reads.get(&d.pc)).is_some() {
            return None;
        }
        let src0 = rdna2::field_value(d.enc, &d.words, "SRC0")?;
        let v = src0.checked_sub(256)?;
        let src1 = rdna2::field_value(d.enc, &d.words, "SRC1")?;
        let lane = match src1 {
            128..=192 => src1 - 128,
            255 => d.literal? as u64,
            _ => return None,
        };
        let (outs, _) = Self::ops(d);
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        if !matches!(dst, Dst::S(_) | Dst::Null) {
            return None;
        }
        Some((dst, v, lane & 63))
    }

    /// Check that `mid` is a plain, modifier-free binary VALU op writing VGPR `v` with inputs
    /// `{S(s_in), V(v)}` in either order. Returns `Some(s_first)` (`true` if `ins[0]` is `S(s_in)`).
    fn x64_match_binary_valu(mid: &Decoded, v: u64, s_in: u64) -> Option<bool> {
        if mid.variant != Variant::Plain {
            return None;
        }
        let m = Self::mods(mid);
        if m.clamp || m.omod != 0 || m.opsel != 0 || m.abs.iter().any(|&x| x) || m.neg.iter().any(|&x| x) {
            return None;
        }
        let (outs, ins) = Self::ops(mid);
        if outs.len() != 1 || ins.len() != 2 {
            return None;
        }
        if !matches!(Self::dst_of(mid, &outs[0]), Dst::V(dv) if dv == v) {
            return None;
        }
        let decode_op = |o: &Operand| -> Option<(bool, u64)> {
            let f = o.field?;
            let raw = rdna2::field_value(mid.enc, &mid.words, f)? * rdna2::register_scale(f);
            if f == "VSRC1" || o.ty.starts_with("OPR_VGPR") {
                Some((false, raw))
            } else if raw >= 256 {
                Some((false, raw - 256))
            } else if raw <= 124 || raw == 126 || raw == 127 {
                Some((true, raw))
            } else {
                None
            }
        };
        let (op0, op1) = (decode_op(&ins[0])?, decode_op(&ins[1])?);
        if op0 == (true, s_in) && op1 == (false, v) {
            Some(true)
        } else if op0 == (false, v) && op1 == (true, s_in) {
            Some(false)
        } else {
            None
        }
    }

    /// Scalar HLSL expression matching `emit.rs` for one lane of a supported 32-bit reduction op.
    fn x64_reduction_expr32(&self, name: &str, lhs: &str, rhs: &str, old: &str) -> Option<String> {
        Some(match name {
            "V_ADD_NC_U32" => format!("({lhs} + {rhs})"),
            "V_ADD_F32" => format!("asuint(asfloat({lhs}) + asfloat({rhs}))"),
            "V_MIN_F32" => format!("asuint(min(asfloat({lhs}), asfloat({rhs})))"),
            "V_MAX_F32" => format!("asuint(max(asfloat({lhs}), asfloat({rhs})))"),
            "V_MIN_U32" => format!("min({lhs}, {rhs})"),
            "V_MAX_U32" => format!("max({lhs}, {rhs})"),
            "V_MIN_I32" => format!("(uint)min((int){lhs}, (int){rhs})"),
            "V_MAX_I32" => format!("(uint)max((int){lhs}, (int){rhs})"),
            "V_AND_B32" => format!("({lhs} & {rhs})"),
            "V_OR_B32" => format!("({lhs} | {rhs})"),
            "V_XOR_B32" => format!("({lhs} ^ {rhs})"),
            "V_ADD_F16" => {
                let sum = to_f16_rounded_expr(self.dynamic_f16_rm, &format!("(f16tof32({lhs} & 0xFFFFu) + f16tof32({rhs} & 0xFFFFu))"));
                format!("(({old} & 0xFFFF0000u) | {sum})")
            }
            _ => return None,
        })
    }

    /// Fold split-wave64 cross-half `v_readlane_b32` reduction tails (and direct `(L, L^32)` pairs)
    /// into a single `ucl_x_meet()` exchange. Both halves already receive both `v[L]` and `v[L^32]`
    /// from the first exchange, so the trailing `v_readlane_b32` of the updated lane needs no
    /// second exchange.
    fn try_emit_x64_reduction_tail(&mut self, rest: &[Decoded]) -> Option<usize> {
        let (dst1, v1, l1) = self.x64_const_readlane(&rest[0])?;
        let l2 = l1 ^ 32;
        let lane32 = l1 & 31;

        // 1. Direct pair: v_readlane(s1, v, L) ; v_readlane(s2, v, L^32)
        if rest.len() >= 2 {
            if let Some((dst2, v2, l_b)) = self.x64_const_readlane(&rest[1]) {
                if v2 == v1 && l_b == l2 {
                    self.line(&format!("// {:04x}: {}", rest[0].pc, rdna2::format(&rest[0])));
                    self.line(&format!("// {:04x}: {}", rest[1].pc, rdna2::format(&rest[1])));
                    self.cur_pc = rest[1].pc;
                    let v = self.vreg(v1);
                    let t = self.t();
                    self.line(&format!("uint {t}_m = WaveReadLaneAt({v}, {lane32}u);"));
                    self.line(&format!("ucl_x_put(0u, {t}_m);"));
                    self.line(&format!("uint {t}_o = ucl_x_meet() ? ucl_x_get(0u) : 0u;"));
                    self.line(&format!("uint {t}_r1 = ucl_half == {}u ? {t}_m : {t}_o;", l1 >> 5));
                    self.line(&format!("uint {t}_r2 = ucl_half == {}u ? {t}_m : {t}_o;", l2 >> 5));
                    self.write32(&dst1, &format!("{t}_r1"));
                    self.write32(&dst2, &format!("{t}_r2"));
                    return Some(2);
                }
            }
        }

        // 2. 32-bit reduction tail: v_readlane(s1, v, L) ; v_op(v, s1, v) ; v_readlane(s2, v, L^32)
        if rest.len() >= 3 {
            if let (&Dst::S(s1), Some((dst2, v2, l_b))) = (&dst1, self.x64_const_readlane(&rest[2])) {
                if s1 != 126 && s1 != 127 && v2 == v1 && l_b == l2 {
                    if let Some(s_first) = Self::x64_match_binary_valu(&rest[1], v1, s1) {
                        let t = self.t();
                        let (r1, r2) = (format!("{t}_r1"), format!("{t}_r2"));
                        let (lhs, rhs) = if s_first { (r1.as_str(), r2.as_str()) } else { (r2.as_str(), r1.as_str()) };
                        if let Some(expr) = self.x64_reduction_expr32(rest[1].inst.name, lhs, rhs, &r2) {
                            self.line(&format!("// {:04x}: {}", rest[0].pc, rdna2::format(&rest[0])));
                            self.cur_pc = rest[0].pc;
                            let v = self.vreg(v1);
                            self.line(&format!("uint {t}_m = WaveReadLaneAt({v}, {lane32}u);"));
                            self.line(&format!("ucl_x_put(0u, {t}_m);"));
                            self.line(&format!("uint {t}_o = ucl_x_meet() ? ucl_x_get(0u) : 0u;"));
                            self.line(&format!("uint {r1} = ucl_half == {}u ? {t}_m : {t}_o;", l1 >> 5));
                            self.line(&format!("uint {r2} = ucl_half == {}u ? {t}_m : {t}_o;", l2 >> 5));
                            self.write32(&Dst::S(s1), &r1);
                            // Emit the VALU instruction normally so all 64 lanes of v stay exact
                            self.inst(&rest[1], rest[2].pc);
                            self.line(&format!("// {:04x}: {}", rest[2].pc, rdna2::format(&rest[2])));
                            self.cur_pc = rest[2].pc;
                            let exec_w = self.sreg(if l2 < 32 { 126 } else { 127 });
                            let mask = 1u32 << (l2 & 31);
                            self.line(&format!("uint {t}_out = (({exec_w} & {mask:#x}u) != 0u) ? ({expr}) : {r2};"));
                            self.write32(&dst2, &format!("{t}_out"));
                            return Some(3);
                        }
                    }
                }
            }
        }

        // 3. 64-bit reduction tail:
        //    v_readlane(s, v, L) ; v_readlane(s+1, v+1, L) ; v_add_f64 v[v:v+1], s[s:s+1], v[v:v+1] ;
        //    v_readlane(o0, v, L^32) ; v_readlane(o1, v+1, L^32)
        if rest.len() >= 5 && rest[2].inst.name == "V_ADD_F64" {
            if let (&Dst::S(s_lo), Some((Dst::S(s_hi), v_hi, l_hi)), Some((out_lo, vo0, lo0)), Some((out_hi, vo1, lo1))) = (
                &dst1,
                self.x64_const_readlane(&rest[1]),
                self.x64_const_readlane(&rest[3]),
                self.x64_const_readlane(&rest[4]),
            ) {
                if s_hi == s_lo + 1
                    && s_lo != 126
                    && s_lo != 127
                    && s_hi != 126
                    && s_hi != 127
                    && v_hi == v1 + 1
                    && l_hi == l1
                    && vo0 == v1
                    && vo1 == v1 + 1
                    && lo0 == l2
                    && lo1 == l2
                {
                    if let Some(s_first) = Self::x64_match_binary_valu(&rest[2], v1, s_lo) {
                        self.x64_words = self.x64_words.max(2);
                        self.line(&format!("// {:04x}: {}", rest[0].pc, rdna2::format(&rest[0])));
                        self.line(&format!("// {:04x}: {}", rest[1].pc, rdna2::format(&rest[1])));
                        self.cur_pc = rest[1].pc;
                        let (vl, vh) = (self.vreg(v1), self.vreg(v1 + 1));
                        let t = self.t();
                        self.line(&format!("uint {t}_ml = WaveReadLaneAt({vl}, {lane32}u);"));
                        self.line(&format!("uint {t}_mh = WaveReadLaneAt({vh}, {lane32}u);"));
                        self.line(&format!("ucl_x_put(0u, {t}_ml); ucl_x_put(1u, {t}_mh);"));
                        self.line(&format!("bool {t}_ok = ucl_x_meet();"));
                        self.line(&format!("uint {t}_ol = {t}_ok ? ucl_x_get(0u) : 0u;"));
                        self.line(&format!("uint {t}_oh = {t}_ok ? ucl_x_get(1u) : 0u;"));
                        let (h1, h2) = (l1 >> 5, l2 >> 5);
                        self.line(&format!("uint {t}_l1 = ucl_half == {h1}u ? {t}_ml : {t}_ol;"));
                        self.line(&format!("uint {t}_h1 = ucl_half == {h1}u ? {t}_mh : {t}_oh;"));
                        self.line(&format!("uint {t}_l2 = ucl_half == {h2}u ? {t}_ml : {t}_ol;"));
                        self.line(&format!("uint {t}_h2 = ucl_half == {h2}u ? {t}_mh : {t}_oh;"));
                        self.write32(&Dst::S(s_lo), &format!("{t}_l1"));
                        self.write32(&Dst::S(s_hi), &format!("{t}_h1"));
                        self.inst(&rest[2], rest[3].pc);
                        self.line(&format!("// {:04x}: {}", rest[3].pc, rdna2::format(&rest[3])));
                        self.line(&format!("// {:04x}: {}", rest[4].pc, rdna2::format(&rest[4])));
                        self.cur_pc = rest[4].pc;
                        let (d1, d2) = (format!("asdouble({t}_l1, {t}_h1)"), format!("asdouble({t}_l2, {t}_h2)"));
                        let sum = if s_first { format!("{d1} + {d2}") } else { format!("{d2} + {d1}") };
                        self.line(&format!("double {t}_d = {sum}; uint {t}_sl, {t}_sh; asuint({t}_d, {t}_sl, {t}_sh);"));
                        let exec_w = self.sreg(if l2 < 32 { 126 } else { 127 });
                        let mask = 1u32 << (l2 & 31);
                        self.line(&format!("bool {t}_act = ({exec_w} & {mask:#x}u) != 0u;"));
                        self.line(&format!("uint {t}_outl = {t}_act ? {t}_sl : {t}_l2;"));
                        self.line(&format!("uint {t}_outh = {t}_act ? {t}_sh : {t}_h2;"));
                        self.write32(&out_lo, &format!("{t}_outl"));
                        self.write32(&out_hi, &format!("{t}_outh"));
                        return Some(5);
                    }
                }
            }
        }

        None
    }

    pub fn inst(&mut self, d: &Decoded, next: u64) -> Flow {
        let name = d.inst.name.to_ascii_lowercase();
        let text = rdna2::format(d);
        self.line(&format!("// {:04x}: {text}", d.pc));
        self.cur_pc = d.pc;
        // a far jump (`rdna2::resolve_far_jumps`) is an unconditional branch
        if let Some(t) = d.far_target {
            return Flow::Jump(t);
        }
        // geometry mode: the ES's s_setpc_b64 continues into the GS code (ES alone: the end)
        if name == "s_setpc_b64" {
            if let Mode::Geometry(g) = &self.opt.mode {
                return match g.gs_start {
                    Some(s) if s > 0 && self.x64() => Flow::JumpExpr(format!("select(ucl_es_phase, 0xFFFFFFFFu, {s}u)")),
                    Some(s) if s > 0 => Flow::Jump(s),
                    _ => Flow::End,
                };
            }
        }
        // s_sendmsg is a no-op except GS_ALLOC_REQ (mesh) and GS emit/cut (geometry)
        let mesh_msg = name == "s_sendmsg" && matches!(self.opt.mode, Mode::Mesh(_) | Mode::Geometry(_));
        let frexp_denorm_write = name == "s_denorm_mode" && self.track_frexp_denorm;
        // `UCL_COHERENT_IMAGES=1`: map console global cache invalidations and zero-count vector
        // store waits in cross-workgroup synchronizing compute/mesh/geometry shaders to a device
        // memory fence (never in VS/PS, where DXIL forbids barriers).
        if self.coherent_images && !matches!(self.opt.mode, Mode::Vertex(_) | Mode::Pixel(_)) {
            let is_inv = matches!(name.as_str(), "buffer_gl0_inv" | "buffer_gl1_inv" | "s_gl1_inv");
            let is_vscnt0 = name == "s_waitcnt_vscnt"
                && self.global_uav_sync
                && (rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(1) & 0x3F) == 0;
            if is_inv || is_vscnt0 {
                self.line("DeviceMemoryBarrier();");
                return Flow::Next;
            }
        }
        if NOOPS.contains(&name.as_str()) && !mesh_msg && !frexp_denorm_write {
            *self.ignored.entry(name).or_default() += 1;
            return Flow::Next;
        }
        let seed = self.reductions.seeds.get(&d.pc).copied();
        let emitted_from = self.out.len();
        let r = match d.enc.name {
            "ENC_SOPP" => return self.sopp(d, &name, next),
            "ENC_SOP1" | "ENC_SOP2" | "ENC_SOPC" | "ENC_SOPK" => self.salu(d, &name),
            "ENC_SMEM" => self.smem(d, &name),
            "ENC_MUBUF" | "ENC_MTBUF" => self.mubuf(d, &name),
            "ENC_EXP" => self.export(d),
            "ENC_DS" => self.ds(d, &name),
            "ENC_VINTRP" => self.interp(d, &name),
            "ENC_MIMG" => self.mimg(d, &name),
            "ENC_FLAT" | "ENC_FLAT_GLBL" | "ENC_FLAT_SCRATCH" => self.flat(d, &name),
            e if e.starts_with("ENC_VOP") || e.starts_with("VOP") => self.valu(d, &name),
            _ => Err("encoding"),
        };
        if self.per_access_coherent && crate::gpu::recomp::inst_is_coherent_mem(d).is_some() {
            let rewritten = rewrite_coherent_mem_calls(&self.out[emitted_from..]);
            self.out.replace_range(emitted_from.., &rewritten);
        }
        if let Err(why) = r {
            self.unsupported(d, why);
        }
        if let Some(v) = seed {
            let v = self.vreg(v);
            self.line(&format!("uint ucl_seed_{:x} = {v};", d.pc));
        }
        Flow::Next
    }

    fn sopp(&mut self, d: &Decoded, name: &str, _next: u64) -> Flow {
        match name {
            "s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done" => Flow::End,
            "s_barrier" => {
                if self.x64() && matches!(self.opt.mode, Mode::Geometry(_)) {
                    // split ES+GS: the GS phase runs in the lower hardware wave alone (one console
                    // wave: nothing to wait for), a group barrier there would wait for the other
                    self.line("if (ucl_es_phase) GroupMemoryBarrierWithGroupSync();");
                } else if matches!(self.opt.mode, Mode::Compute(_) | Mode::Mesh(_)) {
                    if self.safe_barrier {
                        if self.group_uav_fence {
                            self.line("DeviceMemoryBarrier();");
                        }
                        self.line("ucl_s_barrier();");
                        if self.group_uav_fence {
                            self.line("DeviceMemoryBarrier();");
                        }
                    } else if self.compute_or_mesh_hw_waves() == Some(1) {
                        self.line(if self.group_uav_fence { "AllMemoryBarrier();" } else { "GroupMemoryBarrier();" });
                    } else {
                        self.line(if self.group_uav_fence { "AllMemoryBarrierWithGroupSync();" } else { "GroupMemoryBarrierWithGroupSync();" });
                    }
                } else if matches!(self.opt.mode, Mode::Kernel | Mode::Geometry(_)) {
                    self.line("GroupMemoryBarrierWithGroupSync();");
                }
                // split wave64: both halves made their LDS writes before the barrier (a half
                // without a partner has nothing to wait for)
                if self.x64() && self.writes_lds {
                    self.line("ucl_x_lw = 0u;");
                }
                Flow::Next
            }
            "s_sendmsg" if matches!(self.opt.mode, Mode::Geometry(_)) => {
                // MSG_GS (2) and MSG_GS_DONE (3): op 1 cut, 2 emit, 3 emit + cut (stream 0); the rest: nothing
                let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0);
                let (msg, op, stream) = (simm & 0xF, (simm >> 4) & 3, (simm >> 8) & 3);
                if let (2 | 3, 0, Mode::Geometry(g)) = (msg, stream, &self.opt.mode) {
                    let maxt = g.max_vertex_count.saturating_sub(2).max(1);
                    let act = self.act();
                    if op & 2 != 0 {
                        // strip triangle j = (j, j+1, j+2), odd j with the first two swapped
                        self.line(&format!(
                            "if ({act}) {{ uint k = ucl_emitted; if (ucl_strip >= 2u && ucl_ntri < {maxt}u) {{ ucl_tri[ucl_ntri] = ((ucl_strip & 1u) == 0u) ? ((k - 2u) | ((k - 1u) << 10) | (k << 20)) : ((k - 1u) | ((k - 2u) << 10) | (k << 20)); ucl_ntri++; }} ucl_emitted++; ucl_strip++; }}"
                        ));
                    }
                    if op & 1 != 0 {
                        self.line(&format!("if ({act}) ucl_strip = 0u;"));
                    }
                }
                Flow::Next
            }
            "s_sendmsg" if matches!(self.opt.mode, Mode::Mesh(_)) => {
                // GS_ALLOC_REQ: M0 = primitives << 12 | vertices (scalar: whatever EXEC is;
                // written once per threadgroup by thread 0 so multi-wave groups do not race)
                if rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) & 0xF == 9 {
                    let m0 = self.sreg(124);
                    self.line(&format!(
                        "if (ucl_slot == 0u) {{ res.Store2(ucl_rec * 4u, uint2({m0} & 0x3FFu, ({m0} >> 12) & 0x7FFu)); }}"
                    ));
                }
                Flow::Next
            }
            "s_denorm_mode" => {
                let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0);
                self.line(&format!("ucl_frexp_f32_denorm = {}u;", 1 + (simm & 1)));
                Flow::Next
            }
            "s_round_mode" => {
                // MODE[3:0] = SIMM16[3:0]: [1:0] = f32 (SP), [3:2] = f64/f16 (DP).
                // 0 = RNE (HLSL default), 1 = +inf, 2 = -inf, 3 = RTZ.
                let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) as u16;
                let sp = (simm & 3) as u32;
                let dp = ((simm >> 2) & 3) as u32;
                if sp != 0 {
                    self.unsupported(d, "non-default f32 round mode");
                } else if dp != 0 && self.has_f64_round_op {
                    self.unsupported(d, "non-default f64 round mode");
                } else if self.dynamic_f16_rm {
                    self.line(&format!("ucl_fp16_rm = {dp}u;"));
                } else {
                    *self.ignored.entry(name.to_string()).or_default() += 1;
                }
                Flow::Next
            }
            _ => {
                let Some(t) = rdna2::branch_target(d) else {
                    if NOOPS.contains(&name) {
                        return Flow::Next;
                    }
                    self.unsupported(d, "SOPP");
                    return Flow::Next;
                };
                match name {
                    "s_branch" => Flow::Jump(t),
                    "s_cbranch_scc0" => Flow::Cond("scc == 0u".into(), t),
                    "s_cbranch_scc1" => Flow::Cond("scc != 0u".into(), t),
                    "s_cbranch_vccz" => Flow::Cond(self.mask_zero(106), t),
                    "s_cbranch_vccnz" => Flow::Cond(format!("!({})", self.mask_zero(106)), t),
                    "s_cbranch_execz" => Flow::Cond(self.mask_zero(126), t),
                    "s_cbranch_execnz" => Flow::Cond(format!("!({})", self.mask_zero(126)), t),
                    _ => {
                        self.unsupported(d, "conditional branch");
                        Flow::Next
                    }
                }
            }
        }
    }
}

mod salu;

mod valu;
use valu::*;

mod mem;
use mem::*;
pub use mem::buf_format_info;
#[cfg(test)]
pub use mem::BUF_FORMATS;
pub(crate) use mem::swizzle_lane;

mod image;
pub use image::image_write_srsrcs;

mod gfx;
use gfx::*;
pub use gfx::{rect_list_gs, rect_list_general_enabled, mesh_passthrough, mesh_passthrough_for, vertex_passthrough_for, passthrough_draw_vertices, passthrough_split, passthrough_elements, ps_attr_modes};
#[cfg(test)]
pub use gfx::rect_list_gs_with_general;
#[cfg(test)]
pub(crate) use gfx::{position_mode_from, with_positions, without_mesh_output};

mod shader;

mod prelude;
use prelude::*;
pub(crate) use prelude::{
    byte_store_check_wanted, code_needs_selective_coherent_images, code_slices_need_selective_coherent_images,
    coherent_images_for_insts, coherent_images_mode, direct_mesh_wanted, has_glc_or_dlc_image_load,
    has_global_uav_sync, lds_order_wanted, native_16bit_store_wanted,
    parse_coherent_images_mode, parse_opt_in_flag, parse_opt_out_flag,
    parse_x64_global_waitcnt_order,
    per_access_coherent_wanted,
    safe_barrier_wanted, set_native_16bit_ops_supported, two_pass_mesh_preclear_nan_wanted,
    uniform_mem_handles_wanted,
    wave_uniform_handles_wanted, writes_lds, x64_compute_linearize_wanted,
    x64_global_waitcnt_order_wanted, x64_lds_mask_demand_wanted, x64_lds_order,
    x64_partner_present_verified_wanted, x64_pure_lane_w32_wanted,
    x64_uniform_barrier_sync_wanted, CoherentImagesMode,
};
#[cfg(test)]
pub(crate) use prelude::{
    byte_store_check_test_override, coherent_images_test_override, native_16bit_store_test_override,
    per_access_coherent_test_override, set_byte_store_check_for_test, set_coherent_images_for_test,
    set_coherent_images_mode_for_test, set_native_16bit_store_for_test,
    set_per_access_coherent_for_test, set_two_pass_mesh_preclear_nan_for_test,
    set_uniform_mem_handles_for_test,
    set_wave_uniform_handles_for_test, set_x64_compute_linearize_for_test,
    set_x64_global_waitcnt_order_for_test, set_x64_lds_mask_demand_for_test,
    set_x64_partner_present_verified_for_test, set_x64_pure_lane_w32_for_test,
    set_x64_uniform_barrier_sync_for_test, two_pass_mesh_preclear_nan_test_override,
    uniform_mem_handles_test_override, wave_uniform_handles_test_override,
    x64_compute_linearize_test_override, x64_global_waitcnt_order_test_override,
    x64_lds_mask_demand_test_override, x64_partner_present_verified_test_override,
    x64_pure_lane_w32_test_override, x64_uniform_barrier_sync_test_override,
};
pub(super) use prelude::linked_form;
#[cfg(test)]
pub(super) use prelude::{x64_spin_for, lds_order_for};

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-recomp")]
    use super::{mem_accessors, PRELUDE, PRELUDE_MEM};

    #[test]
    fn heap_window_loads_and_stores_use_null_descriptors_without_branches() {
        let h = mem_accessors(4, Some("globallycoherent "));
        let load = format!("select(ucl_o, {}u,", super::super::MEM_NULL_LOAD);
        let store = format!("select(ucl_o, {}u,", super::super::MEM_NULL_STORE);
        assert!(h.contains(&load), "load accessor did not select the null-load UAV:\n{h}");
        assert!(h.contains(&store), "store accessor did not select the null-store UAV:\n{h}");
        assert!(h.contains("ucl_mInterlockedAdd(uint a, uint v, out uint o) { [branch] if"), "atomic guard was removed:\n{h}");
        assert!(!h.contains("ucl_mLoad(uint a) { [branch]"), "ordinary load kept a divergent guard:\n{h}");
        assert!(!h.contains("ucl_mStore(uint a, uint v) { [branch]"), "ordinary store kept a divergent guard:\n{h}");
    }

    #[test]
    fn format_helpers_select_uint4_components_without_runtime_indexing() {
        for indexed in ["r[i]", "r[i + 1u]", "c[(sel - 4u) & 3u]"] {
            assert!(!PRELUDE_MEM.contains(indexed), "runtime vector index remains: {indexed}");
        }
        assert!(!PRELUDE_MEM.contains("bc[tid"), "runtime local-array index remains in bvh_intersect");
        assert!(PRELUDE_MEM.contains("uint pick4(uint4 v, uint i)"));
        assert!(PRELUDE_MEM.contains("void or_at4(inout uint4 r, uint i, uint v)"));
    }

    #[test]
    fn rla_pixel_helper_avoids_runtime_vector_indexing_and_branches() {
        let start = PRELUDE.find("uint rla(uint v, uint l) {").expect("rla in PRELUDE");
        let rest = &PRELUDE[start..];
        let end = rest.find("\n}\n").expect("rla closing brace");
        let rla = &rest[..end + 2];
        assert!(!rla.contains("ucl_lv["), "runtime vector index remains in rla():\n{rla}");
        assert!(!rla.contains(" ? "), "scalar ternary remains in rla():\n{rla}");
        assert!(!rla.contains("if ("), "scalar if-branch remains in rla():\n{rla}");
        assert!(!rla.contains("pick4("), "PRELUDE::rla() must not depend on PRELUDE_MEM::pick4():\n{rla}");
        for comp in ["ucl_lv.x", "ucl_lv.y", "ucl_lv.z", "ucl_lv.w", "select("] {
            assert!(rla.contains(comp), "missing {comp} in rla():\n{rla}");
        }
    }

    #[test]
    fn rla_pixel_shader_compiles_without_local_arrays() {
        let Ok(dxc_dir) = super::super::dxc::location() else {
            super::super::runner::skip_test("no DXC");
            return;
        };
        let dxc_exe = dxc_dir.join("dxc.exe");
        if !dxc_exe.is_file() {
            super::super::runner::skip_test("no dxc.exe");
            return;
        }
        // Self-contained pixel shader (no PRELUDE_MEM) with 3 dynamic-lane rla() calls.
        let src = format!(
            "#define UCL_PIXEL 1\n{PRELUDE}\n\
            float4 main(float4 p : SV_Position) : SV_Target {{\n\
                lane_id = WaveGetLaneIndex();\n\
                uint v = (uint)p.x + ((uint)p.y << 8);\n\
                uint a = rla(v, lane_id ^ 1u);\n\
                uint b = rla(v, ((uint)p.x + lane_id) & 63u);\n\
                uint c = rla(v, ((uint)p.y + 3u) & 127u);\n\
                return float4(asfloat(a), asfloat(b), asfloat(c), 1.0);\n\
            }}\n"
        );
        let dxil = super::super::dxc::compile(&src, "main", "ps_6_6", &[]).expect("DXC ps_6_6 compile");
        let tmp = std::env::temp_dir().join(format!("ucl_rla_test_{}.dxil", std::process::id()));
        std::fs::write(&tmp, &dxil).expect("write temp dxil");
        let out = std::process::Command::new(&dxc_exe).args(["-dumpbin", tmp.to_str().unwrap()]).output().expect("dxc -dumpbin");
        let _ = std::fs::remove_file(&tmp);
        assert!(out.status.success(), "dxc -dumpbin failed: {}", String::from_utf8_lossy(&out.stderr));
        let ir = String::from_utf8_lossy(&out.stdout);
        let body = ir.split("define void @main(").nth(1).expect("main body in DXIL disassembly");
        let body = body.split("\n}\n").next().unwrap_or(body);
        let allocas = body.lines().filter(|l| l.contains(" = alloca ") || l.trim_start().starts_with("alloca ")).count();
        let cond_branches = body.lines().filter(|l| l.trim_start().starts_with("br i1 ")).count();
        assert_eq!(allocas, 0, "expected 0 local arrays in rla() DXIL, got {allocas}");
        assert_eq!(cond_branches, 0, "expected 0 conditional branches in rla() DXIL, got {cond_branches}");
    }

    #[test]
    fn gpu_rla_pixel_shader_matches_reference_including_helper_lanes() {
        use super::super::{dxc, runner};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;
        match (runner::adapter(), runner::wave64_programs_supported(), dxc::location()) {
            (Ok(_), Ok(true), Ok(_)) => {}
            (a, w, d) => {
                runner::skip_test(if a.is_err() || w.is_err() {
                    "no GPU"
                } else if d.is_err() {
                    "no DXC"
                } else {
                    "no 32/64-lane waves"
                });
                return;
            }
        }
        let vs = dxc::compile("float4 main(float2 p : POSITION) : SV_Position { return float4(p, 0.5, 1.0); }\n", "main", "vs_6_6", &[]).unwrap();
        let ref_rla = "\
            uint rla_ref(uint v, uint l) {\n\
                uint w = WaveReadLaneAt(v, l + 32u * ucl_half);\n\
                uint q0 = QuadReadLaneAt(v, 0u), q1 = QuadReadLaneAt(v, 1u), q2 = QuadReadLaneAt(v, 2u), q3 = QuadReadLaneAt(v, 3u);\n\
                uint q = (l & 2u) != 0u ? ((l & 1u) != 0u ? q3 : q2) : ((l & 1u) != 0u ? q1 : q0);\n\
                uint h = l + 32u * ucl_half;\n\
                uint4 ucl_lv = WaveActiveBallot(true);\n\
                uint nib = (ucl_lv[min(h >> 5, 3u)] >> (h & 28u)) & 15u;\n\
                uint src = (h & ~3u) + firstbitlow(nib);\n\
                uint r0 = WaveReadLaneAt(q0, src), r1 = WaveReadLaneAt(q1, src), r2 = WaveReadLaneAt(q2, src), r3 = WaveReadLaneAt(q3, src);\n\
                uint r = (l & 2u) != 0u ? ((l & 1u) != 0u ? r3 : r2) : ((l & 1u) != 0u ? r1 : r0);\n\
                if (nib != 0u && ((nib >> (h & 3u)) & 1u) == 0u) w = r;\n\
                if ((l >> 2) == (lane_id >> 2)) w = q;\n\
                return w;\n\
            }\n";
        let src = format!(
            "#define UCL_PIXEL 1\n{PRELUDE}\n{ref_rla}\n\
            float4 main(float4 p : SV_Position) : SV_Target {{\n\
                lane_id = WaveGetLaneIndex();\n\
                uint v = ((uint)p.x + 1u) + (((uint)p.y + 1u) << 8);\n\
                uint4 live = WaveActiveBallot(true);\n\
                uint first_word = live.x != 0u ? 0u : live.y != 0u ? 1u : live.z != 0u ? 2u : 3u;\n\
                uint last_word = live.w != 0u ? 3u : live.z != 0u ? 2u : live.y != 0u ? 1u : 0u;\n\
                uint first_q = 32u * first_word + firstbitlow(wqm(live[first_word]));\n\
                uint first_live = 32u * first_word + firstbitlow(live[first_word]);\n\
                uint last_live = 32u * last_word + firstbithigh(live[last_word]);\n\
                // WaveReadLaneAt in rla_ref is undefined for a completely inactive quad.\n\
                uint empty_q = firstbitlow(~wqm(live.x));\n\
                uint eq = empty_q & 31u;\n\
                uint eq_d = (eq ^ lane_id) & ~3u;\n\
                uint eq_fbh = eq_d != 0u ? (uint)firstbithigh(eq_d) : 2u;\n\
                uint eq_s = 1u << eq_fbh;\n\
                uint eq_base = eq & ~(eq_s - 1u);\n\
                uint eq_bmask = eq_s >= 32u ? 0xFFFFFFFFu : ((1u << (eq_s & 31u)) - 1u) << (eq_base & 31u);\n\
                uint eq_m = live.x & eq_bmask;\n\
                uint eq_want = eq_m != 0u ? rla_ref(v, (firstbitlow(eq_m) & ~3u) | (eq & 3u)) : v;\n\
                bool ok_empty = empty_q == 0xFFFFFFFFu || rla(v, eq) == eq_want;\n\
                uint qx = rla(v, lane_id ^ 1u);\n\
                uint qy = rla(v, lane_id ^ 2u);\n\
                bool ok_q = qx == rla_ref(v, lane_id ^ 1u) && qy == rla_ref(v, lane_id ^ 2u) && rla(v, lane_id ^ 3u) == rla_ref(v, lane_id ^ 3u);\n\
                bool ok_x = rla(v, first_q) == rla_ref(v, first_q) && rla(v, first_live) == rla_ref(v, first_live) && rla(v, last_live) == rla_ref(v, last_live);\n\
                return float4((float)qx, (float)qy, ok_q ? 1.0 : 0.0, (ok_x && ok_empty) ? 1.0 : 0.0);\n\
            }}\n"
        );
        let ps = dxc::compile(&src, "main", "ps_6_6", &[]).unwrap();
        // Two triangles sharing the diagonal x = y so diagonal quads contain live + helper lanes.
        let quad = [-1.0f32, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
        let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
        let size = 32usize;
        let px = runner::draw(&vs, &ps, &layout, &quad, 8, &[], &[], size as u32, [-1.0; 4]).unwrap();
        assert_eq!(px.len(), size * size);
        for y in 0..size {
            for x in 0..size {
                let p = px[y * size + x];
                let want_x = (((x ^ 1) + 1) + ((y + 1) << 8)) as f32;
                let want_y = ((x + 1) + (((y ^ 1) + 1) << 8)) as f32;
                assert_eq!(p, [want_x, want_y, 1.0, 1.0], "pixel ({x}, {y}) mismatch: {p:?}");
            }
        }
    }

    #[test]
    fn quad_ballot_pixel_helper_has_no_loop_for_dxc_to_unroll() {
        let pixel = super::PRELUDE_PIXEL;
        let start = pixel.find("uint2 ballot_px_quad(uint q) {").expect("ballot_px_quad in PRELUDE_PIXEL");
        let rest = &pixel[start..];
        let quad = &rest[..rest.find("\n}\n").expect("ballot_px_quad closing brace") + 2];
        let looped = quad.split(|c: char| !(c.is_alphanumeric() || c == '_')).any(|w| ["for", "while", "unroll"].contains(&w));
        assert!(!looped, "a loop remains in ballot_px_quad():\n{quad}");
    }
}

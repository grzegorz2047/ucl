use super::*;

/// Draw console wave64 VS + PS (`vs` None: position and COLOR passed through; `ps` None:
/// COLOR interpolated) with triangles given in pixels of a 16 × 16 target, cleared to -1.
/// Translated for this adapter (`runner::options`: on a GPU with 32-lane waves only, the
/// form of `upper_lanes`).
fn draw_console(vs: Option<&[u8]>, ps: Option<&[u8]>, tris_px: &[[f32; 2]]) -> Vec<[f32; 4]> {
    draw_console_views(vs, ps, tris_px, &[], &[], &[])
}

/// 48 SGPR spill slots in lanes 0..47 of v30 (`v_writelane` / `v_readlane`, as 287 retail
/// pixel shaders do – 11 up to lane 47): slot k = `slot(k)`, then s44 = the sum of slots
/// 0..31, s45 = the sum of slots 32..47.
fn spill_slots(slot: fn(u32) -> u32) -> Vec<u8> {
    let mut code = Vec::new();
    for k in 0..48u32 {
        code.extend(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 255)], Some(slot(k))));
        code.extend(ins("V_WRITELANE_B32", "ENC_VOP3", &[("VDST", 30), ("SRC0", 20), ("SRC1", 128 + k as u64)], None));
    }
    code.extend(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 44), ("SSRC0", 128)], None));
    code.extend(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 45), ("SSRC0", 128)], None));
    for k in 0..48u64 {
        code.extend(ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 20), ("SRC0", V + 30), ("SRC1", 128 + k)], None));
        let sum = if k < 32 { 44 } else { 45 };
        code.extend(ins("S_ADD_U32", "ENC_SOP2", &[("SDST", sum), ("SSRC0", sum), ("SSRC1", 20)], None));
    }
    code
}

#[test]
fn wave64_graphics_spill_shadows_cover_native_partial_waves() {
    let code = program_of(&[
        ins("V_WRITELANE_B32", "ENC_VOP3", &[("VDST", 30), ("SRC0", 20), ("SRC1", 128 + 5)], None),
        ins("V_WRITELANE_B32", "ENC_VOP3", &[("VDST", 30), ("SRC0", 21), ("SRC1", 128 + 36)], None),
        ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 22), ("SRC0", V + 30), ("SRC1", 128 + 5)], None),
        ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 23), ("SRC0", V + 30), ("SRC1", 128 + 36)], None),
        // With the analyzer's missing upper lanes EXEC_HI is zero, so this clears the low
        // shadow but leaves the console's lane-36 spill. A physically present lane 36 does
        // execute the move, however, and its native value must win over that shadow.
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 30), ("SRC0", 20)], None),
        ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 24), ("SRC0", V + 30), ("SRC1", 128 + 36)], None),
    ]);
    for split_wave64 in [false, true] {
        let ps = translate(&code, &Options { mode: Mode::Pixel(draw_psi()), wave64: true, split_wave64, ..Default::default() }).unwrap().hlsl;
        assert!(ps.contains("ucl_present = ballot_px(true);") && ps.contains(" = ucl_sh30_5;"), "{ps}");
        assert_eq!(ps.matches("lanebit_at(ucl_present.x, ucl_present.y, 36u)").count(), 2, "{ps}");
        let vs = translate(&code, &Options { mode: Mode::Vertex(draw_vsi()), wave64: true, split_wave64, ..Default::default() }).unwrap().hlsl;
        assert!(vs.contains("ucl_present = ballot(true);"), "{vs}");
        assert_eq!(vs.matches("lanebit_at(ucl_present.x, ucl_present.y, 36u)").count(), 2, "{vs}");
    }
    for split in [false, true] {
        let o = crate::gpu::dxil::kernel::KernelOptions { wave64: true, split, mem_windows: 1, sampler_base: 0 };
        let e = crate::gpu::dxil::kernel::translate_pixel(&code, o, &draw_psi()).err().expect("direct DXIL accepted a spill shadow");
        assert!(e.contains("v_writelane spill needs the HLSL path"), "{e}");
    }
}

#[test]
fn wave32_graphics_spill_shadows_and_direct_fallback() {
    let code = program_of(&[
        // write lane 5, then read via wrapped selector 37 (37 & 31 = 5)
        ins("V_WRITELANE_B32", "ENC_VOP3", &[("VDST", 30), ("SRC0", 20), ("SRC1", 128 + 5)], None),
        ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 22), ("SRC0", V + 30), ("SRC1", 128 + 37)], None),
        // overwrite v30: subsequent read must stay native
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 30), ("SRC0", 20)], None),
        ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 23), ("SRC0", V + 30), ("SRC1", 128 + 5)], None),
    ]);
    for mode in [Mode::Pixel(draw_psi()), Mode::Vertex(draw_vsi())] {
        let hlsl = translate(&code, &Options { mode, wave64: false, split_wave64: false, ..Default::default() }).unwrap().hlsl;
        assert!(hlsl.contains("static uint ucl_sh30_5 = 0u;"), "{hlsl}");
        assert!(hlsl.contains("ucl_sh30_5 = s20;"), "{hlsl}");
        assert_eq!(hlsl.matches(" = ucl_sh30_5;").count(), 1, "{hlsl}");
        assert!(!hlsl.contains("ucl_hw32") && !hlsl.contains("ucl_present"), "{hlsl}");
    }
    let o = crate::gpu::dxil::kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    for e in [
        crate::gpu::dxil::kernel::translate_pixel(&code, o, &draw_psi()).err().expect("direct DXIL accepted wave32 PS spill"),
        crate::gpu::dxil::kernel::translate_vertex(&code, o, &draw_vsi()).err().expect("direct DXIL accepted wave32 VS spill"),
    ] {
        assert!(e.contains("v_writelane spill needs the HLSL path"), "{e}");
    }
    // Without an active spill read, wave32 VS/PS stays on direct DXIL.
    let overwritten = program_of(&[
        ins("V_WRITELANE_B32", "ENC_VOP3", &[("VDST", 30), ("SRC0", 20), ("SRC1", 128 + 5)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 30), ("SRC0", 20)], None),
        ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 23), ("SRC0", V + 30), ("SRC1", 128 + 5)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 242)], None),
        ins("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 0), ("VSRC2", 0), ("VSRC3", 0), ("DONE", 1), ("VM", 1)], None),
    ]);
    crate::gpu::dxil::kernel::translate_pixel(&overwritten, o, &draw_psi()).expect("overwritten VGPR must stay on direct DXIL");
}

/// The compiler's whole-wave reduction: wave64 adds the upper half through lane 32.
fn whole_reduction(op: &str, identity: u64, out: u64, wave64: bool, saved_mask: bool, upper_lane: u64, clobber: Option<u64>) -> Vec<u8> {
    let width = if wave64 { "B64" } else { "B32" };
    let mut c = vec![ins(&format!("S_OR_SAVEEXEC_{width}"), "ENC_SOP1", &[("SDST", 30), ("SSRC0", 193)], None)];
    if clobber == Some(30) {
        c.push(ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 193)], None));
    } else if clobber == Some(31) {
        c.push(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 193)], None));
    } else if clobber == Some(203) {
        c.push(ins("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 40), ("SSRC0", 42)], None));
    }
    c.push(ins(
        &format!("S_AND_{width}"),
        "ENC_SOP2",
        &[("SDST", 10), ("SSRC0", 18), ("SSRC1", if saved_mask { 30 } else { 20 })],
        None,
    ));
    if clobber == Some(10) {
        c.push(ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 193)], None));
    } else if clobber == Some(11) {
        c.push(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 11), ("SSRC0", 193)], None));
    }
    c.push(ins("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 6), ("SRC0", identity), ("SRC1", V + 13), ("SRC2", 10)], None));
    if clobber == Some(126) {
        c.push(ins("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 6)], None));
    }
    let names = ["LANE_SEL_0", "LANE_SEL_1", "LANE_SEL_2", "LANE_SEL_3", "LANE_SEL_4", "LANE_SEL_5", "LANE_SEL_6", "LANE_SEL_7"];
    for (step, mut sel) in [[1u64, 0, 3, 2, 5, 4, 7, 6], [2, 3, 0, 1, 6, 7, 4, 5], [4, 5, 6, 7, 0, 1, 2, 3]].into_iter().enumerate() {
        if clobber == Some(200) && step == 0 {
            sel[0] = 0;
        }
        let mut f = vec![("VDST", 6u64), ("SRC0", 0xE9), ("VSRC0", 6), ("VSRC1", 6)];
        f.extend(names.iter().copied().zip(sel));
        c.push(ins(op, "VOP2_VOP_DPP8", &f, None));
    }
    let mut cross = vec![("VDST", 7), ("SRC0", V + 6), ("SRC1", 128), ("SRC2", 128)];
    if clobber == Some(201) {
        cross.push(("NEG", 1));
    }
    c.extend([
        ins(op, "VOP2_VOP_DPP16", &[("VDST", 6), ("SRC0", 0xFA), ("VSRC0", 6), ("VSRC1", 6), ("DPP_CTRL", 0x140), ("ROW_MASK", 0xF), ("BANK_MASK", 0xF)], None),
        ins("V_PERMLANEX16_B32", "ENC_VOP3", &cross, None),
        ins(op, "ENC_VOP2", &[("VDST", 6), ("SRC0", V + 7), ("VSRC1", 6)], None),
    ]);
    if wave64 {
        c.extend([
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 10), ("SRC0", V + 6), ("SRC1", 128 + upper_lane)], None),
            ins(op, "ENC_VOP2", &[("VDST", 6), ("SRC0", if clobber == Some(202) { 11 } else { 10 }), ("VSRC1", 6)], None),
        ]);
    }
    c.extend([
        ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", out), ("SRC0", V + 6), ("SRC1", 128)], None),
        ins(&format!("S_MOV_{width}"), "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)], None),
    ]);
    c.concat()
}

#[test]
fn graphics_whole_reductions_use_wave_ops() {
    let translated = |code: &[u8], wave64: bool, mode| translate(code, &Options { mode, wave64, ..Default::default() }).unwrap().hlsl;
    for (op, identity, name) in [
        ("V_OR_B32", 128, "or"),
        ("V_MAX_U32", 128, "max"),
        ("V_AND_B32", 193, "and"),
        ("V_MIN_U32", 193, "min"),
    ] {
        let code = program_of(&[whole_reduction(op, identity, 40, true, true, 32, None)]);
        let hlsl = translated(&code, true, Mode::Pixel(draw_psi()));
        let call = format!("= ucl_red64_{name}(ucl_seed_");
        let p = hlsl.find(&call).unwrap_or_else(|| panic!("{op}:\n{hlsl}"));
        assert!(hlsl[p..hlsl.len().min(p + 300)].contains("v6 = select("), "{op}: accumulator not repaired:\n{hlsl}");
    }
    let code32 = program_of(&[whole_reduction("V_MIN_U32", 193, 40, false, true, 32, None)]);
    let hlsl32 = translated(&code32, false, Mode::Pixel(draw_psi()));
    assert!(hlsl32.contains("= ucl_red_min(ucl_seed_") && !hlsl32.contains("= ucl_red64_min(ucl_seed_"), "{hlsl32}");

    let min64 = program_of(&[whole_reduction("V_MIN_U32", 193, 40, true, true, 32, None)]);
    let vs = translated(&min64, true, Mode::Vertex(draw_vsi()));
    assert!(vs.contains("= ucl_red64_min(ucl_seed_"), "{vs}");
    for bad in [
        whole_reduction("V_MIN_U32", 193, 40, true, false, 32, None),
        whole_reduction("V_MIN_U32", 193, 40, true, true, 31, None),
        whole_reduction("V_MIN_U32", 193, 40, true, true, 32, Some(30)),
        whole_reduction("V_MIN_U32", 193, 40, true, true, 32, Some(31)),
        whole_reduction("V_MIN_U32", 193, 40, true, true, 32, Some(10)),
        whole_reduction("V_MIN_U32", 193, 40, true, true, 32, Some(11)),
        whole_reduction("V_MIN_U32", 193, 40, true, true, 32, Some(126)),
        whole_reduction("V_MIN_U32", 193, 40, true, true, 32, Some(200)),
        whole_reduction("V_MIN_U32", 193, 40, true, true, 32, Some(201)),
        whole_reduction("V_MIN_U32", 193, 40, true, true, 32, Some(202)),
        whole_reduction("V_MIN_U32", 193, 40, true, true, 32, Some(203)),
        whole_reduction("V_ADD_NC_U32", 128, 40, true, true, 32, None),
    ] {
        let hlsl = translated(&program_of(&[bad]), true, Mode::Pixel(draw_psi()));
        assert!(!hlsl.contains("= ucl_red64_"), "{hlsl}");
    }

    let o = crate::gpu::dxil::kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
    let e = crate::gpu::dxil::kernel::translate_pixel(&min64, o, &draw_psi()).err().expect("direct DXIL accepted a partial-wave reduction");
    assert!(e.contains("graphics whole-wave reduction needs the HLSL path"), "{e}");
    let trivial = program_of(&[ins(
        "EXP",
        "ENC_EXP",
        &[("TGT", 0), ("EN", 0xf), ("VSRC0", 2), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)],
        None,
    )]);
    crate::gpu::dxil::kernel::translate_pixel(&trivial, o, &draw_psi()).expect("a non-reduction PS must stay on direct DXIL");
}

/// The whole-wave reduction of the retail pixel shaders (`upper_lanes`), run as a wave64 PS:
/// identity into the lanes outside the mask, DPP8 xor 1 / 2 / 4, row_mirror, the other row
/// through `v_permlanex16`, `v_readlane` 32 for the upper half's result, `v_readlane` 0 for
/// the total – as min (identity -1, as in the pack) and as a sum (identity 0: wrong if lane
/// 32 is read as anything but the identity, e.g. as lane 0, where a 32-lane GPU's wave read
/// wraps). Over the odd pixels of each wave; also the waterfall read of the pack
/// (`v_readlane` of the lane `s_ff1` picks from mask & EXEC). The waves are found from the
/// pixels: each exports its wave's `v_readfirstlane` of the pixel number and its lane
/// (`v_mbcnt`), and the CPU computes what a console wave of those lanes gives.
#[test]
fn gpu_wave64_ps_whole_wave_reductions() {
    use std::collections::{BTreeMap, BTreeSet};
    if !gpu_ready() {
        return;
    }
    let code = program_of(&[
        // v12 = pixel number y·16 + x, v13 = v12 + 1, s[18:19] = the odd pixels
        ins("V_CVT_U32_F32", "ENC_VOP1", &[("VDST", 10), ("SRC0", V + 2)], None),
        ins("V_CVT_U32_F32", "ENC_VOP1", &[("VDST", 11), ("SRC0", V + 3)], None),
        ins("V_LSHL_ADD_U32", "ENC_VOP3", &[("VDST", 12), ("SRC0", V + 11), ("SRC1", 128 + 4), ("SRC2", V + 10)], None),
        ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 13), ("SRC0", 129), ("VSRC1", 12)], None),
        ins("V_AND_B32", "ENC_VOP2", &[("VDST", 14), ("SRC0", 129), ("VSRC1", 12)], None),
        ins("V_CMP_NE_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 14)], None),
        ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 18), ("SSRC0", 106)], None),
        // the wave: its first lane's pixel number; the lane
        ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 62), ("SRC0", V + 12)], None),
        ins("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 15), ("SRC0", 193), ("SRC1", 128)], None),
        ins("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 15), ("SRC0", 193), ("SRC1", V + 15)], None),
        whole_reduction("V_MIN_U32", 193, 40, true, true, 32, None),
        whole_reduction("V_ADD_NC_U32", 128, 41, true, true, 32, None),
        ins("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 18), ("SSRC1", 126)], None),
        ins("S_FF1_I32_B64", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 0)], None),
        ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 43), ("SRC0", V + 13), ("SRC1", 0)], None),
        ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 20), ("SRC0", 40)], None),
        ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 21), ("SRC0", 41)], None),
        ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 22), ("SRC0", 43)], None),
        ins("V_LSHL_ADD_U32", "ENC_VOP3", &[("VDST", 23), ("SRC0", 62), ("SRC1", 128 + 6), ("SRC2", V + 15)], None),
        ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 23), ("SRC0", V + 23)], None),
        ins("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 20), ("VSRC1", 21), ("VSRC2", 22), ("VSRC3", 23), ("DONE", 1), ("VM", 1)], None),
    ]);
    let px = draw_console(None, Some(&code), &[[0.0, 0.0], [0.0, 32.0], [32.0, 0.0]]);
    // by wave (its first lane's pixel number): (pixel number, lane, results)
    let mut waves: BTreeMap<u32, Vec<(u32, u32, [f32; 4])>> = BTreeMap::new();
    for (id, p) in px.iter().enumerate() {
        let kl = p[3] as u32;
        waves.entry(kl >> 6).or_default().push((id as u32, kl & 63, *p));
    }
    println!("waves of {:?} pixels", waves.values().map(|w| w.len()).collect::<Vec<_>>());
    for (first, w) in &waves {
        let lanes: BTreeSet<u32> = w.iter().map(|x| x.1).collect();
        assert_eq!(lanes.len(), w.len(), "wave of pixel {first}: a lane twice");
        let lowest = w.iter().min_by_key(|x| x.1).unwrap();
        assert_eq!(lowest.0, *first, "v_readfirstlane: the wave's lowest lane");
        let odd: Vec<&(u32, u32, [f32; 4])> = w.iter().filter(|x| x.0 % 2 == 1).collect();
        let Some(first_odd) = odd.iter().min_by_key(|x| x.1) else { continue };
        let want = [odd.iter().map(|x| x.0 + 1).min().unwrap(), odd.iter().map(|x| x.0 + 1).sum(), first_odd.0 + 1];
        for (id, lane, p) in w {
            let got = [p[0] as u32, p[1] as u32, p[2] as u32];
            assert_eq!(got, want, "pixel {id} (lane {lane}, wave of pixel {first}): min / sum over the odd pixels, waterfall read");
        }
    }
    // Six covered pixels in three quads, with the rest of the hardware wave unlaunched.
    let small = draw_console(None, Some(&code), &[[0.0, 0.0], [3.2, 0.0], [0.0, 3.2]]);
    for i in [0usize, 1, 2, 16, 17, 32] {
        assert_eq!(small[i][0] as u32, 2, "pixel {i}, partial wave: min over odd covered pixels");
    }
}

#[test]
fn gpu_wave64_ps_permlanex16_reads_zero_from_an_unlaunched_row() {
    if !gpu_ready() {
        return;
    }
    // One covered pixel. The saved mask seeds its lane with 1.0 and every
    // other lane with 0.0, including the opposite row selected by permlanex16.
    let code = program_of(&[
        ins("S_OR_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 193)], None),
        ins("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 6), ("SRC0", 128), ("SRC1", 242), ("SRC2", 30)], None),
        ins("V_PERMLANEX16_B32", "ENC_VOP3", &[("VDST", 7), ("SRC0", V + 6), ("SRC1", 128), ("SRC2", 128)], None),
        ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)], None),
        ins("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xf), ("VSRC0", 6), ("VSRC1", 7), ("VSRC2", 6), ("VSRC3", 6), ("DONE", 1), ("VM", 1)], None),
    ]);
    let px = draw_console(None, Some(&code), &[[0.0, 0.0], [1.5, 0.0], [0.0, 1.5]]);
    assert_eq!(px[0], [1.0, 0.0, 1.0, 1.0]);
    assert!(px[1..].iter().all(|p| *p == [-1.0; 4]));
}

/// SGPR spill slots in lanes 0..47 of a VGPR (`spill_slots`) in a wave64 PS: slots ≥ 32 do
/// not exist in a 32-lane wave, and a slot in a lane that was not launched is lost in a
/// partial wave (a primitive's edge). Drawn over the whole target and as a 6-pixel triangle.
#[test]
fn gpu_wave64_ps_spill_slots() {
    if !gpu_ready() {
        return;
    }
    let slot: fn(u32) -> u32 = |k| k * k + 7 * k + 1;
    let code = program_of(&[
        spill_slots(slot),
        ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 20), ("SRC0", 44)], None),
        ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 21), ("SRC0", 45)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 22), ("SRC0", 242)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 23), ("SRC0", 242)], None),
        ins("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 20), ("VSRC1", 21), ("VSRC2", 22), ("VSRC3", 23), ("DONE", 1), ("VM", 1)], None),
    ]);
    let want = [(0..32).map(slot).sum::<u32>() as f32, (32..48).map(slot).sum::<u32>() as f32];
    let full = draw_console(None, Some(&code), &[[0.0, 0.0], [0.0, 32.0], [32.0, 0.0]]);
    for (i, p) in full.iter().enumerate() {
        assert_eq!([p[0], p[1]], want, "pixel {i}, full waves: slots 0..31, 32..47");
    }
    // pixels (0..2, 0), (0..1, 1), (0, 2): three quads
    let small = draw_console(None, Some(&code), &[[0.0, 0.0], [3.2, 0.0], [0.0, 3.2]]);
    let covered: Vec<(usize, &[f32; 4])> = small.iter().enumerate().filter(|(_, p)| p[3] == 1.0).collect();
    assert_eq!(covered.len(), 6);
    for (i, p) in covered {
        println!("pixel {i}, partial wave: {:?} (want {want:?})", &p[..2]);
        assert_eq!([p[0], p[1]], want, "pixel {i}, partial wave: slots 0..31, 32..47");
    }
}

/// A wave64 VS with SGPR spill slots in lanes 0..47 (`spill_slots`) and a whole-wave identity
/// read from lane 32 (`v_cndmask` with the saved EXEC, `v_readlane` 32): three vertices, so a
/// wave of three lanes. The VS exports the slots' sums and whether lane 32 held the identity
/// as param0, which the PS interpolates (the same at every vertex: exact).
#[test]
fn gpu_wave64_vs_spill_slots_and_identity() {
    if !gpu_ready() {
        return;
    }
    let slot: fn(u32) -> u32 = |k| 3 * k * k + k + 5;
    let code = program_of(&[
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 4)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 5)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
        spill_slots(slot),
        ins("S_OR_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 193)], None),
        ins("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 6), ("SRC0", 193), ("SRC1", V), ("SRC2", 30)], None),
        ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 10), ("SRC0", V + 6), ("SRC1", 128 + 32)], None),
        ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)], None),
        ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 193)], None),
        ins("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 11), ("SSRC0", 242), ("SSRC1", 128)], None),
        ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 44)], None),
        ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 45)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 11)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 242)], None),
        ins("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1)], None),
        ins("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 8), ("VSRC1", 9), ("VSRC2", 10), ("VSRC3", 11)], None),
    ]);
    let px = draw_console(Some(&code), None, &[[0.0, 0.0], [0.0, 32.0], [32.0, 0.0]]);
    let want = [(0..32).map(slot).sum::<u32>() as f32, (32..48).map(slot).sum::<u32>() as f32, 1.0, 1.0];
    // Spill slots are exact at either hardware wave size. The unrelated whole-wave identity is
    // still reconstructed only in the 32-lane form.
    let identity = runner::wave64_supported() == Ok(false);
    println!("{:?} (want {want:?})", px[0]);
    for (i, p) in px.iter().enumerate() {
        assert_eq!(&p[..2], &want[..2], "pixel {i}: slots 0..31, 32..47");
        if identity {
            assert_eq!(&p[2..], &want[2..], "pixel {i}: lane 32 identity");
        }
    }
}

/// SGPR spill slots in lanes 0..31 of a VGPR in a wave32 PS (6-pixel partial triangle, 3 quads =
/// 12 launched lanes) and a wave32 VS (3-vertex triangle, 3 launched lanes): without scalar
/// shadows for wave32 graphics shaders, lanes past the launched ones lose their spilled SGPRs.
#[test]
fn gpu_wave32_ps_and_vs_spill_slots_in_partial_waves() {
    if !gpu_ready() {
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32_FLOAT};
    let slot: fn(u32) -> u32 = |k| k * k + 5 * k + 3;
    let mut spill32 = Vec::new();
    for k in 0..32u32 {
        spill32.extend(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 255)], Some(slot(k))));
        spill32.extend(ins("V_WRITELANE_B32", "ENC_VOP3", &[("VDST", 30), ("SRC0", 20), ("SRC1", 128 + k as u64)], None));
    }
    spill32.extend(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 44), ("SSRC0", 128)], None));
    for k in 0..32u64 {
        // exercise wave32 lane wrap (32 + 5 -> lane 5) on one slot
        let sel = if k == 5 { 37 } else { k };
        spill32.extend(ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 20), ("SRC0", V + 30), ("SRC1", 128 + sel)], None));
        spill32.extend(ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 44), ("SSRC0", 44), ("SSRC1", 20)], None));
    }
    let want = (0..32).map(slot).sum::<u32>() as f32;
    let compile_w32 = |code: &[u8], mode: Mode, profile: &str| {
        let t = translate(code, &Options { mode, wave64: false, split_wave64: false, ..Default::default() }).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        super::super::dxc::compile(&t.hlsl, "main", profile, &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl))
    };
    let layout = [
        runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 },
        runner::VertexElement { semantic: "COLOR", index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT, offset: 8 },
    ];
    let verts_of = |tris_px: &[[f32; 2]]| -> Vec<f32> {
        tris_px.iter().flat_map(|p| [p[0] / 8.0 - 1.0, 1.0 - p[1] / 8.0, 0.0, 0.0, 0.0, 0.0]).collect()
    };

    // 1. Wave32 PS on a 6-pixel partial triangle (3 quads: lanes 12..31 are never launched).
    let ps_code = program_of(&[
        spill32.clone(),
        ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 20), ("SRC0", 44)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 21), ("SRC0", 242)], None),
        ins("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 20), ("VSRC1", 21), ("VSRC2", 21), ("VSRC3", 21), ("DONE", 1), ("VM", 1)], None),
    ]);
    let pass_vs = compile_w32(&draw_passthrough_vs(), Mode::Vertex(draw_vsi()), "vs_6_6");
    let psb = compile_w32(&ps_code, Mode::Pixel(draw_psi()), "ps_6_6");
    let small = runner::draw_views(&pass_vs, &psb, &layout, &verts_of(&[[0.0, 0.0], [3.2, 0.0], [0.0, 3.2]]), 24, &[], &[], &[], &[], 16, [-1.0; 4]).unwrap();
    let covered: Vec<(usize, &[f32; 4])> = small.iter().enumerate().filter(|(_, p)| p[3] == 1.0).collect();
    assert_eq!(covered.len(), 6);
    for (i, p) in covered {
        assert_eq!(p[0], want, "wave32 PS pixel {i}, partial wave: slots 0..31");
    }

    // 2. Wave32 VS on a 3-vertex triangle (only lanes 0..2 launched; lanes 3..31 never launched).
    let vs_code = program_of(&[
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 4)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 5)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
        spill32,
        ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 44)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 242)], None),
        ins("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1)], None),
        ins("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 8), ("VSRC1", 9), ("VSRC2", 9), ("VSRC3", 9)], None),
    ]);
    let pass_ps = prog(&[
        ("V_INTERP_P1_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 0), ("ATTR", 0), ("ATTRCHAN", 0)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 0)], None),
        ("V_INTERP_P1_F32", "ENC_VINTRP", &[("VDST", 5), ("VSRC", 0), ("ATTR", 0), ("ATTRCHAN", 1)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 5), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 1)], None),
        ("V_INTERP_P1_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 0), ("ATTR", 0), ("ATTRCHAN", 2)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 2)], None),
        ("V_INTERP_P1_F32", "ENC_VINTRP", &[("VDST", 7), ("VSRC", 0), ("ATTR", 0), ("ATTRCHAN", 3)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 7), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 3)], None),
        ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
    ]);
    let vsb = compile_w32(&vs_code, Mode::Vertex(draw_vsi()), "vs_6_6");
    let pass_psb = compile_w32(&pass_ps, Mode::Pixel(draw_psi()), "ps_6_6");
    let px = runner::draw_views(&vsb, &pass_psb, &layout, &verts_of(&[[0.0, 0.0], [0.0, 32.0], [32.0, 0.0]]), 24, &[], &[], &[], &[], 16, [-1.0; 4]).unwrap();
    for (i, p) in px.iter().enumerate() {
        assert_eq!(p[0], want, "wave32 VS pixel {i}, 3-lane wave: slots 0..31");
    }
}

/// Masks in whole-quad mode hold the helper lanes (#105): after `s_wqm` the helper pixels of a
/// quad a primitive's edge splits are in EXEC, and the console's `v_cmp` sets their bits like
/// any other lane's. Wave ops leave helper lanes out before SM 6.7, so a mask taken with
/// `WaveActiveBallot` alone had them 0: `v_cndmask` gave them the false value, `s_and_saveexec`
/// dropped them, and a derivative taken across the quad by hand (DPP) was wrong along the
/// diagonal of two triangles. A waterfall loop over `v_readfirstlane` never removed a helper
/// lane from EXEC and ran into the loop budget. The target is two triangles sharing the
/// diagonal; per pixel: |ddx| of a value picked by `v_cndmask`, |ddy| of a value written
/// under `s_and_saveexec` (both 1 everywhere), and the waterfall loop's iteration count.
#[test]
fn gpu_ps_masks_hold_helper_lanes_on_triangle_edges() {
    if !gpu_ready() {
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;
    let vs = super::super::dxc::compile("float4 main(float2 p : POSITION) : SV_Position { return float4(p, 0.5, 1.0); }\n", "main", "vs_6_6", &[]).unwrap();
    for wave64 in [true, false] {
        let pt = helper_lane_masks_ps(wave64);
        assert!(pt.complete(), "{:?}\n{}", pt.unsupported_why, pt.hlsl);
        let ps = super::super::dxc::compile(&pt.hlsl, "main", "ps_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", pt.hlsl));
        // the whole target as two triangles sharing the diagonal x = y
        let quad = [-1.0f32, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
        let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
        let size = 32usize;
        let px = runner::draw(&vs, &ps, &layout, &quad, 8, &[], &[], size as u32, [9.0; 4]).unwrap();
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
        println!("wave64 {wave64}: {} of {} pixels wrong (ddx {dx}, ddy {dy}, loop {it}), first: {:?}", bad.len(), size * size, bad.iter().take(6).collect::<Vec<_>>());
        assert!(bad.is_empty(), "wave64 {wave64}: {} pixels wrong (ddx {dx}, ddy {dy}, loop {it}; |ddx|, |ddy|, loop iterations, 1), first {:?}", bad.len(), &bad[..bad.len().min(6)]);
    }
}

/// The masks of a waterfall loop in a pixel shader take the helper lanes' bits from quad reads
/// of the compare's vector operand, not of the compare (#134): AMD's RDNA2 compiler crashed in
/// `CreateGraphicsPipelineState` on quad reads of a value computed from a `WaveReadLaneAt` in a
/// loop (WarmMilkCodes, RX 6600 XT), which `ballot_px` gave the loop's `v_cmp`. Outside loops too:
/// AMD's RDNA3 compiler crashed on a `WaveReadLaneAt` whose lane came from such a mask, with no
/// loop (`s_ff1` of it → `v_readlane`, RX 7800 XT), so every mask `quad_bits` can express takes
/// this form. CPU only: what the GPU sees is `gpu_ps_masks_hold_helper_lanes_on_triangle_edges`.
#[test]
fn ps_masks_in_loops_quad_read_the_operands_not_the_compare() {
    for wave64 in [true, false] {
        let pt = helper_lane_masks_ps(wave64);
        assert!(pt.complete(), "{:?}\n{}", pt.unsupported_why, pt.hlsl);
        let (before, rest) = pt.hlsl.split_once("[loop] for (;;) {").unwrap_or_else(|| panic!("no loop\n{}", pt.hlsl));
        let body = &rest[..rest.find("\n    }\n").unwrap_or_else(|| panic!("no loop end\n{}", pt.hlsl))];
        assert!(!body.contains("ballot_px(") && !body.contains("QuadReadAcross"), "wave64 {wave64}: a quad read of a compare in the loop\n{body}");
        assert!(body.contains("ballot_px_quad(") && body.contains("QuadReadLaneAt(v2, 3u)"), "wave64 {wave64}: the loop's v_cmp without its operand's quad reads\n{body}");
        // one read per register and member, though the float compare names v2 twice (NaN test, ==)
        assert_eq!(body.matches("QuadReadLaneAt(v2, ").count(), 4, "wave64 {wave64}\n{body}");
        assert!(!before.contains("= ballot_px(and(") && before.contains("ballot_px_quad("), "wave64 {wave64}: a mask before the loop quad-reads its compare\n{before}");
    }
}

/// The pixel shader of the two tests above, translated: after `s_wqm`, a mask read by
/// `v_cndmask` (A), one for `s_and_saveexec` (B) and a waterfall loop over `v_readfirstlane` of
/// pos.x (C); exports |ddx| of A, |ddy| of B, C's iteration count and 1.
fn helper_lane_masks_ps(wave64: bool) -> super::super::Translation {
    use super::super::PsInterface;
    {
        // the wave-size forms of the scalar mask instructions; EXEC / VCC = their low words in wave32
        let (mov, wqm, and_save, xor) = if wave64 {
            ("S_MOV_B64", "S_WQM_B64", "S_AND_SAVEEXEC_B64", "S_XOR_B64")
        } else {
            ("S_MOV_B32", "S_WQM_B32", "S_AND_SAVEEXEC_B32", "S_XOR_B32")
        };
        let sop1 = |n: &'static str, d: u64, s: u64| (n, "ENC_SOP1", vec![("SDST", d), ("SSRC0", s)], None);
        type I = (&'static str, &'static str, Vec<(&'static str, u64)>, Option<u32>);
        let head: Vec<I> = vec![
            sop1(mov, 20, 126), // s[20:21] = the live lanes
            sop1(wqm, 126, 126),
            // A: v4 = v_cndmask(0, pos.x, 0 < pos.x) – pos.x in every lane; v6 = v4 of the quad's
            // other column (quad_perm [1,0,3,2]) - v4
            ("V_CMP_LT_F32", "ENC_VOPC", vec![("SRC0", 128), ("VSRC1", 2)], None),
            ("V_CNDMASK_B32", "ENC_VOP2", vec![("VDST", 4), ("SRC0", 128), ("VSRC1", 2)], None),
            ("V_MOV_B32", "VOP1_VOP_DPP16", vec![("VDST", 5), ("SRC0", 0xFA), ("VSRC0", 4), ("DPP_CTRL", 0xB1), ("ROW_MASK", 0xF), ("BANK_MASK", 0xF)], None),
            ("V_SUB_F32", "ENC_VOP2", vec![("VDST", 6), ("SRC0", V + 5), ("VSRC1", 4)], None),
            // B: v7 = pos.y under s_and_saveexec(0 < pos.y); v9 = v7 of the quad's other row
            // (quad_perm [2,3,0,1]) - v7
            ("V_CMP_LT_F32", "ENC_VOPC", vec![("SRC0", 128), ("VSRC1", 3)], None),
            sop1(and_save, 22, 106),
            ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 7), ("SRC0", V + 3)], None),
            sop1(mov, 126, 22),
            ("V_MOV_B32", "VOP1_VOP_DPP16", vec![("VDST", 8), ("SRC0", 0xFA), ("VSRC0", 7), ("DPP_CTRL", 0x4E), ("ROW_MASK", 0xF), ("BANK_MASK", 0xF)], None),
            ("V_SUB_F32", "ENC_VOP2", vec![("VDST", 9), ("SRC0", V + 8), ("VSRC1", 7)], None),
            // C: a waterfall loop over pos.x, s8 = its iterations
            ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 8), ("SSRC0", 128)], None),
            sop1(mov, 24, 126),
        ];
        let body: Vec<I> = vec![
            ("V_READFIRSTLANE_B32", "ENC_VOP1", vec![("VDST", 4), ("SRC0", V + 2)], None),
            ("V_CMP_EQ_F32", "ENC_VOPC", vec![("SRC0", 4), ("VSRC1", 2)], None),
            sop1(and_save, 26, 106),
            ("S_ADD_U32", "ENC_SOP2", vec![("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None),
            (xor, "ENC_SOP2", vec![("SDST", 126), ("SSRC0", 26), ("SSRC1", 126)], None),
        ];
        let tail: Vec<I> = vec![
            sop1(mov, 126, 24),
            ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 10), ("SRC0", 8)], None),
            ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 11), ("SRC0", 242)], None),
            sop1(mov, 126, 20), // back to the live lanes for the export
            ("EXP", "ENC_EXP", vec![("TGT", 0), ("EN", 0xF), ("VSRC0", 6), ("VSRC1", 9), ("VSRC2", 10), ("VSRC3", 11), ("DONE", 1), ("VM", 1)], None),
        ];
        let enc = |l: &[I]| -> Vec<u8> { l.iter().flat_map(|(n, e, f, x)| encode(n, e, f, *x).unwrap_or_else(|err| panic!("{n}: {err}"))).collect() };
        let body_code = enc(&body);
        let back = (-((body_code.len() as i64 + 4) / 4)) as u16 as u64;
        let mut ps_code = enc(&head);
        ps_code.extend(&body_code);
        ps_code.extend(encode("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", back)], None).unwrap());
        ps_code.extend(enc(&tail));
        ps_code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let psi = PsInterface { inputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF)], outputs: vec![el("SV_Target", 0, 64, 3, 0, 0xF)], input_ena: 0x302, attrs: None };
        translate(&ps_code, &Options { mode: Mode::Pixel(psi), wave64, ..Default::default() }).unwrap()
    }
}

/// What the pixel shaders' masks (`ballot_px`) and lane reads (`rla`) rely on, checked on the
/// adapter with native HLSL on the same two triangles: a quad is hardware lanes 4k..4k+3 (X = ^1,
/// Y = ^2, diagonal = ^3), and a helper lane gets the wave's result of a `WaveActiveBallot` –
/// each lane holds its own copy of EXEC, a helper lane's included. Not every wave op does that:
/// `WaveActiveBitOr` gave helper lanes another value on an RTX 5070 Ti (printed, not checked).
#[test]
fn gpu_ps_helper_lanes_see_ballots_and_quads_are_lanes_4k() {
    if !gpu_ready() {
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;
    let vs = super::super::dxc::compile("float4 main(float2 p : POSITION) : SV_Position { return float4(p, 0.5, 1.0); }\n", "main", "vs_6_6", &[]).unwrap();
    // per pixel: is the quad's other column a helper lane; does it see this lane's ballot and
    // bit-or; are this lane and that one at lanes 4k..4k+3
    let src = "float4 main(float4 p : SV_Position) : SV_Target {\n\
        uint l = WaveGetLaneIndex();\n\
        uint hl = IsHelperLane() ? 1u : 0u;\n\
        uint b = WaveActiveBallot(((uint)p.x & 3u) == 1u).x;\n\
        uint o = WaveActiveBitOr(1u << (l & 31u));\n\
        bool lay = QuadReadAcrossX(l) == (l ^ 1u) && QuadReadAcrossY(l) == (l ^ 2u) && QuadReadAcrossDiagonal(l) == (l ^ 3u) && QuadReadLaneAt(l, 0u) == (l & ~3u);\n\
        bool both = lay && QuadReadAcrossX((uint)lay) != 0u;\n\
        return float4(QuadReadAcrossX(hl), QuadReadAcrossX(b) == b ? 1.0 : 0.0, QuadReadAcrossX(o) == o ? 1.0 : 0.0, both ? 1.0 : 0.0);\n}\n";
    let ps = super::super::dxc::compile(src, "main", "ps_6_6", &[]).unwrap_or_else(|e| panic!("{e}"));
    let quad = [-1.0f32, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
    let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
    let px = runner::draw(&vs, &ps, &layout, &quad, 8, &[], &[], 32, [9.0; 4]).unwrap();
    let helpers: Vec<[f32; 4]> = px.iter().copied().filter(|p| p[0] == 1.0).collect();
    let ballot = helpers.iter().filter(|p| p[1] == 1.0).count();
    let bit_or = helpers.iter().filter(|p| p[2] == 1.0).count();
    let quads = px.iter().filter(|p| p[3] == 1.0).count();
    println!("{:?}: {} pixels next to a helper lane; its ballot right in {ballot}, its bit-or in {bit_or}; quads at lanes 4k in {quads} of {}", runner::adapter(), helpers.len(), px.len());
    assert!(!helpers.is_empty(), "no helper lanes along the diagonal");
    assert_eq!(ballot, helpers.len(), "helper lanes without the wave's ballot");
    assert_eq!(quads, px.len(), "quads not at hardware lanes 4k..4k+3");
}

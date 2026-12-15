use super::*;

/// 64-lane hardware waves (a test of how a program runs in them).
fn wave64_hardware() -> bool {
    let w = runner::wave64_supported() == Ok(true);
    if !w {
        println!("no 64-lane waves on this GPU – skipping");
        runner::skip_test("no wave64");
    }
    w
}

/// Checks the compute ABI read from the FSSM stage descriptor (+0x38 COMPUTE_PGM_RSRC2,
/// +0x3C.. numthreads) on every CS of the pack against PSV0 and the SGPRs/VGPRs the code reads.
#[test]
#[ignore]
fn compute_abi_survey() {
    let Ok(path) = std::env::var("UCL_SAMPLE_RPF") else { return };
    let data = std::fs::read(path).unwrap();
    let (mut n, mut threads_ok, mut sgpr_ok, mut vgpr_ok) = (0, 0, 0, 0);
    for r in crate::gpu::pack::scan(&data, 0x40) {
        // compute records are recognised by their hardware stage below, not by name
        let Some(blob) = crate::gpu::pack::inflate(&data, &r) else { continue };
        let Some(sh) = crate::gpu::xbox::parse(&blob) else { continue };
        let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 6)) else { continue };
        let d = f.stages[0].offset;
        let rd = |o: usize| u32::from_le_bytes(f.data[d + o..d + o + 4].try_into().unwrap());
        let rsrc2 = rd(0x38);
        let nt = [rd(0x3C), rd(0x40), rd(0x44)];
        let user = (rsrc2 >> 1) & 31;
        let tg = [(rsrc2 >> 7) & 1, (rsrc2 >> 8) & 1, (rsrc2 >> 9) & 1, (rsrc2 >> 10) & 1];
        let tid = (rsrc2 >> 11) & 3;
        let sys = tg.iter().sum::<u32>();
        n += 1;
        let psv = crate::gpu::dxbc::psv(&blob).and_then(|p| p.numthreads);
        threads_ok += (psv == Some(nt)) as usize;
        // registers read before written
        let p = f.programs[0];
        let code = &f.data[p.offset..p.offset + p.len];
        let (mut sr, mut sw, mut vr, mut vw) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new(), std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
        let mut off = 0;
        while off + 4 <= code.len() {
            let Ok(dd) = crate::gpu::rdna2::decode(&code[off..], off as u64) else { break };
            off += dd.len;
            let (r, w) = crate::gpu::rdna2::sgpr_uses(&dd);
            sr.extend(r.into_iter().filter(|x| !sw.contains(x) && *x < 106));
            sw.extend(w);
            let (r, w) = crate::gpu::rdna2::vgpr_uses(&dd);
            vr.extend(r.into_iter().filter(|x| !vw.contains(x)));
            vw.extend(w);
        }
        let max_s = sr.iter().max().copied().unwrap_or(0);
        let s_in = max_s < (user + sys) as u64;
        sgpr_ok += s_in as usize;
        let v_in = vr.iter().all(|&v| v <= tid as u64);
        vgpr_ok += v_in as usize;
        if !(s_in && v_in && psv == Some(nt)) {
            println!("{}: rsrc2 {rsrc2:#x} user {user} tgid {tg:?} tid {tid} threads {nt:?} psv {psv:?} SGPRs read {sr:?} VGPR {vr:?}", r.name);
        }
    }
    println!("CS: {n}, numthreads = PSV0: {threads_ok}, SGPRs within user+system: {sgpr_ok}, VGPRs within the thread ID: {vgpr_ok}");
}

/// Compute mode with the console dispatch ABI: numthreads 16×8 (two wave64 waves per group),
/// 2×3 groups; group ids from the SGPRs after the user data, thread ids in v0/v1; LDS shared
/// across the two waves through a barrier.
#[test]
fn gpu_compute_mode_dispatch_abi() {
    if !gpu_ready() {
        return;
    }
    use super::super::{dxc, CsInterface};
    let cs = CsInterface { threads: [16, 8, 1], user_sgprs: 2, tgid: [true, true, false], tg_size: false, tid_components: 2, lds_bytes: None };
    let p = prog(&[
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 132), ("VSRC1", 1)], None), // y · 16
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", V + 2), ("VSRC1", 0)], None), // index in group
        ("S_LSHL_B32", "ENC_SOP2", &[("SDST", 4), ("SSRC0", 2), ("SSRC1", 132)], None), // group x · 16
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 4), ("VSRC1", 0)], None), // global x
        ("S_LSHL_B32", "ENC_SOP2", &[("SDST", 5), ("SSRC0", 3), ("SSRC1", 131)], None), // group y · 8
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 5), ("VSRC1", 1)], None), // global y
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 144), ("VSRC1", 4)], None),
        ("V_OR_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", V + 5), ("VSRC1", 3)], None), // x | y << 16
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 2)], None),
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 6), ("DATA0", 5)], None),
        ("S_BARRIER", "ENC_SOPP", &[], None),
        ("V_SUB_NC_U32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 255), ("VSRC1", 2)], Some(127)), // partner in the other wave
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 130), ("VSRC1", 7)], None),
        ("DS_READ_B32", "ENC_DS", &[("VDST", 12), ("ADDR", 7)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", V + 5)], None),
        ("V_MUL_LO_U32", "ENC_VOP3", &[("VDST", 9), ("SRC0", V + 4), ("SRC1", 1)], None), // y · width
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 9), ("SRC0", V + 9), ("VSRC1", 3)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 9), ("SRC0", 131), ("VSRC1", 9)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 9), ("SRC0", 0), ("VSRC1", 9)], None), // + output base
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORDX2", "ENC_FLAT_GLBL", &[("ADDR", 9), ("DATA", 11), ("SADDR", 0x7D)], None),
    ]);
    let opt = on_gpu(Options { mode: Mode::Compute(cs.clone()), wave64: true, ..Default::default() });
    let t = translate(&p, &opt).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    let hlsl_dxil = dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}"));
    let split = opt.wave64 && (opt.split_wave64 || runner::split_wave64());
    // (None: a form the runtime leaves to the HLSL path, `routed_to_hlsl`)
    let direct_dxil = match crate::gpu::dxil::kernel::translate_compute(
        &p,
        crate::gpu::dxil::kernel::KernelOptions { wave64: opt.wave64, split, mem_windows: opt.mem_windows, sampler_base: opt.static_sampler_base },
        &cs,
    ) {
        Ok(k) => Some(k.dxil),
        Err(e) if routed_to_hlsl(&e) => None,
        Err(e) => panic!("direct DXIL: {e}"),
    };
    let dxil = match &direct_dxil {
        Some(direct) if direct_enabled(&opt) => direct.clone(),
        _ => hlsl_dxil.clone(),
    };
    let (w, h, base) = (32usize, 24usize, 0x100usize);
    let mut io = vec![0u32; 128];
    io[0] = base as u32;
    io[1] = w as u32;
    let out = runner::dispatch(&dxil, [2, 3, 1], &io, &vec![0u32; (base + w * h * 8) / 4]).unwrap();
    for y in 0..h {
        for x in 0..w {
            let at = (base + (y * w + x) * 8) / 4;
            assert_eq!(out[at], (x | y << 16) as u32, "({x}, {y}): own value");
            let (gx, gy, i) = (x / 16, y / 8, (y % 8) * 16 + x % 16);
            let (px, py) = (gx * 16 + (127 - i) % 16, gy * 8 + (127 - i) / 16);
            assert_eq!(out[at + 1], (px | py << 16) as u32, "({x}, {y}): value of thread {} through LDS", 127 - i);
        }
    }

    // DispatchX thread limits seed EXEC in both backends. The hardware groups still contain
    // 32x24 threads, but only the 20x17 console dispatch rectangle may reach memory.
    for (backend, dxil) in [("HLSL", Some(hlsl_dxil)), ("direct DXIL", direct_dxil)] {
        let Some(dxil) = dxil else { continue };
        let mut limited_io = io.clone();
        limited_io[super::super::IO_THREAD_LIMIT[0]] = 20;
        limited_io[super::super::IO_THREAD_LIMIT[1]] = 17;
        let sentinel = 0xA5A5_5A5Au32;
        let out = runner::dispatch(&dxil, [2, 3, 1], &limited_io, &vec![sentinel; (base + w * h * 8) / 4]).unwrap();
        for y in 0..h {
            for x in 0..w {
                let at = (base + (y * w + x) * 8) / 4;
                let written = x < 20 && y < 17;
                assert_eq!(out[at] != sentinel, written, "{backend} ({x}, {y}) own write");
                assert_eq!(out[at + 1] != sentinel, written, "{backend} ({x}, {y}) partner write");
            }
        }
    }
}

/// A console compute container (`pso::direct_compute`'s input): `code` in groups of `threads`,
/// with 3 user SGPRs and the thread id in v0..v2.
fn cs_container(code: &[u8], threads: [u32; 3], wave64: bool) -> Vec<u8> {
    use crate::gpu::xbox::tests::{fssm, sample};
    let mut f = fssm(code, &[(6, 0)]);
    f[0x138..0x13C].copy_from_slice(&(3u32 << 1 | 2 << 11).to_le_bytes());
    for (k, t) in threads.iter().enumerate() {
        f[0x13C + 4 * k..0x140 + 4 * k].copy_from_slice(&t.to_le_bytes());
    }
    if !wave64 {
        f[0xD4..0xD8].copy_from_slice(&0x20u32.to_le_bytes());
    }
    sample(5, &[f])
}

/// Each lane stores its lane and its wave's first thread index at s0 + 8 · its thread index
/// (s1 = x, s2 = x · y).
fn wave_threads_program(wave64: bool) -> Vec<u8> {
    program_of(&[
        ins("V_MAD_U32_U24", "ENC_VOP3", &[("VDST", 3), ("SRC0", V + 1), ("SRC1", 1), ("SRC2", V)], None),
        ins("V_MAD_U32_U24", "ENC_VOP3", &[("VDST", 3), ("SRC0", V + 2), ("SRC1", 2), ("SRC2", V + 3)], None), // thread index
        ins("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 193), ("SRC1", 128)], None),
        if wave64 { ins("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 193), ("SRC1", V + 5)], None) } else { Vec::new() }, // lane
        ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", V + 3)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 3)], None),
        ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 131), ("VSRC1", 3)], None),
        ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 0), ("VSRC1", 7)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 128)], None),
        ins("GLOBAL_STORE_DWORDX2", "ENC_FLAT_GLBL", &[("ADDR", 7), ("DATA", 5), ("SADDR", 0x7D)], None),
    ])
}

#[test]
fn direct_compute_translates_2d_and_3d_groups() {
    for threads in [[8, 8, 1], [4, 4, 4]] {
        for (wave64, split) in [(false, false), (true, false), (true, true)] {
            let blob = cs_container(&wave_threads_program(wave64), threads, wave64);
            super::super::pso::direct_compute(&blob, 0, 1, split).unwrap_or_else(|e| panic!("{threads:?} wave64 {wave64} split {split}: {e}"));
        }
    }
}

/// Each wave of a 2-D or 3-D group takes consecutive console threads, lane l the l-th, as on
/// the console (the PC driver need not form its waves that way).
#[test]
fn gpu_direct_compute_waves_take_consecutive_threads_of_2d_and_3d_groups() {
    if !gpu_ready() {
        return;
    }
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        for threads in [[8, 8, 1], [4, 4, 4], [8, 8, 4]] {
            let blob = cs_container(&wave_threads_program(wave64), threads, wave64);
            let what = format!("{threads:?} wave64 {wave64}");
            let dxil = super::super::pso::direct_compute(&blob, 0, 1, wave64 && runner::split_wave64()).unwrap_or_else(|e| panic!("{what}: {e}")).dxil;
            let total = threads.iter().product::<u32>() as usize;
            let base = 0x100usize;
            let mut io = vec![0u32; 128];
            io[..3].copy_from_slice(&[base as u32, threads[0], threads[0] * threads[1]]);
            let out = runner::dispatch(&dxil, [1, 1, 1], &io, &vec![u32::MAX; (base + total * 8) / 4]).unwrap();
            for t in 0..total {
                let at = (base + t * 8) / 4;
                assert_eq!((out[at], out[at + 1]), ((t % lanes) as u32, (t - t % lanes) as u32), "{what}: thread {t} (lane, the wave's first thread)");
            }
        }
    }
}

/// A wave32 program in a 64-lane hardware wave (what VS / PS may get from the driver): the
/// two halves behave as separate waves – ballots, lane counts, readlane and mbcnt per half.
#[test]
fn gpu_wave32_program_in_wave64_hardware() {
    if !gpu_ready() || !wave64_hardware() {
        return;
    }
    let p = prog(&[
        ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 138), ("VSRC1", 0)], None), // vcc_lo = lanes with v0 < 10
        ("S_BCNT1_I32_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 106)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 0)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 1), ("SRC0", V), ("SRC1", 131)], None), // s1 = v0 of lane 3
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 1)], None),
        ("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 3), ("SRC0", 193), ("SRC1", 128)], None),
    ]);
    let t = translate(&p, &Options { mode: Mode::Kernel, wave64: false, hw_wave: 64, ..Default::default() }).unwrap();
    assert!(t.hlsl.contains("[WaveSize(64)]") && t.hlsl.contains("ucl_half"), "{}", t.hlsl);
    let dxil = direct_or(&p, &Options { mode: Mode::Kernel, wave64: false, hw_wave: 64, ..Default::default() }, super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap());
    let mut st = KernelState::default();
    st.sgpr[126] = u32::MAX; // exec of each half
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = (l % 32 + if l >= 32 { 5 } else { 0 }) as u32; // second half shifted by 5
    }
    let r = runner::run(&dxil, &st, &[]).unwrap();
    for l in 0..64 {
        let half = l / 32;
        let v = &r.vgpr[l];
        assert_eq!(v[1], if half == 0 { 10 } else { 5 }, "lane {l}: active lanes of its own half");
        assert_eq!(v[2], 3 + 5 * half as u32, "lane {l}: readlane 3 of its own half");
        assert_eq!(v[3], (l % 32) as u32, "lane {l}: lane index within the half");
    }
}

/// SV_VertexID / SV_InstanceID listed in ISG1 with a register arrive like attributes,
/// v[4 + 4r] (retail VInstanced* shaders read the instance id in v8 = register 1).
#[test]
fn vs_system_values_in_isg1_registers() {
    use super::super::VsInterface;
    let sig = |name: &str, sv: u32, reg: u32| crate::gpu::dxbc::SigElement {
        name: name.into(),
        index: 0,
        system_value: sv,
        component_type: if sv == 0 { 3 } else { 1 },
        register: reg,
        mask: if sv == 0 { 7 } else { 1 },
        rw_mask: 1,
        stream: 0,
    };
    let vs = VsInterface {
        inputs: vec![sig("POSITION", 0, 0), sig("SV_InstanceID", 8, 1), sig("SV_VertexID", 6, 2)],
        outputs: vec![sig("SV_Position", 1, 0)],
        attr_base: 4,
        params: None,
    };
    let code = prog(&[
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 20), ("SRC0", V + 8), ("VSRC1", 12)], None),
        ("V_ADD_F32", "ENC_VOP2", &[("VDST", 21), ("SRC0", V + 4), ("VSRC1", 5)], None),
    ]);
    let t = translate(&code, &Options { mode: Mode::Vertex(vs), wave64: true, ..Default::default() }).unwrap();
    assert!(t.hlsl.contains("uint v8 = xi.ucl_iid;") && t.hlsl.contains("uint v12 = xi.ucl_vid;"), "{}", t.hlsl);
    assert!(t.hlsl.contains("uint v4 = asuint(xi.a0[0]);"), "{}", t.hlsl);
}

/// A VS that exports pos0, then pos1 with EN `pos1_en` from v4..v7 (z from v5), then param0
/// and param1, translated with these outputs.
fn vs_pos1_hlsl(outputs: Vec<crate::gpu::dxbc::SigElement>, pos1_en: u64) -> String {
    let code = prog(&[
        ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3)], None),
        ("EXP", "ENC_EXP", &[("TGT", 13), ("EN", pos1_en), ("VSRC0", 4), ("VSRC1", 6), ("VSRC2", 5), ("VSRC3", 7), ("DONE", 1)], None),
        ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 8), ("VSRC1", 9), ("VSRC2", 10), ("VSRC3", 11)], None),
        ("EXP", "ENC_EXP", &[("TGT", 33), ("EN", 0x7), ("VSRC0", 12), ("VSRC1", 13), ("VSRC2", 14), ("VSRC3", 15)], None),
    ]);
    let vs = super::super::VsInterface { outputs, attr_base: 4, ..Default::default() };
    let t = translate(&code, &Options { mode: Mode::Vertex(vs), wave64: true, ..Default::default() }).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported);
    t.hlsl
}

/// SV_RenderTargetArrayIndex / SV_ViewportArrayIndex of a VS are the misc vector, `exp pos1`
/// right after the position: the layer in z[10:0], the viewport index in z[19:16] (Mesa,
/// `ac_nir_export_position`). Both reach the PC's rasteriser from the output struct.
#[test]
fn vs_layer_and_viewport_index_from_the_misc_vector() {
    let pos = el("SV_Position", 0, 1, 3, 0, 0xF);
    let h = vs_pos1_hlsl(vec![pos.clone(), el("SV_RenderTargetArrayIndex", 0, 4, 1, 1, 1), el("TEXCOORD", 0, 0, 3, 2, 0xF)], 0x4);
    assert!(h.contains("uint ucl_layer : SV_RenderTargetArrayIndex;") && !h.contains("SV_ViewportArrayIndex"), "{h}");
    assert!(h.contains("xo.ucl_layer = v5 & 0x7FFu;") && h.contains("xo.p0[0] = asfloat(v8);"), "{h}");
    let h = vs_pos1_hlsl(vec![pos.clone(), el("SV_ViewportArrayIndex", 0, 5, 1, 1, 1)], 0x4);
    assert!(h.contains("uint ucl_viewport : SV_ViewportArrayIndex;") && !h.contains("SV_RenderTargetArrayIndex"), "{h}");
    assert!(h.contains("xo.ucl_viewport = (v5 >> 16) & 0xFu;"), "{h}");
    let both = vec![pos, el("SV_RenderTargetArrayIndex", 0, 4, 1, 1, 1), el("SV_ViewportArrayIndex", 0, 5, 1, 1, 2)];
    let h = vs_pos1_hlsl(both.clone(), 0x4);
    assert!(h.contains("xo.ucl_layer = v5 & 0x7FFu; xo.ucl_viewport = (v5 >> 16) & 0xFu;"), "{h}");
    // a rect list's GS passes them on with the rest of the struct
    let g = super::super::emit::rect_list_gs(&both);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&h, "main", "vs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{h}"));
        super::super::dxc::compile(&g, "main", "gs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{g}"));
    }
}

/// Without a layer or viewport index there is no misc vector and pos1 holds clip / cull
/// distances, which come from their param: nothing is taken from pos1, whichever channels it has.
#[test]
fn vs_pos1_without_layer_or_viewport_index_writes_nothing() {
    let outputs = vec![el("SV_Position", 0, 1, 3, 0, 0xF), el("TEXCOORD", 0, 0, 3, 1, 0xF), el("SV_ClipDistance", 0, 2, 3, 2, 0x7)];
    for en in [0x1, 0x4, 0x7] {
        let h = vs_pos1_hlsl(outputs.clone(), en);
        let writes: Vec<&str> = h.lines().filter(|l| l.contains("xo.")).collect();
        let want = ["xo.pos[0] = asfloat(v0); xo.pos[1] = asfloat(v1); xo.pos[2] = asfloat(v2); xo.pos[3] = asfloat(v3);", "xo.p0[0] = asfloat(v8);", "xo.p1[0] = asfloat(v12);"];
        assert_eq!(writes.len(), 3, "EN {en:#x}: {h}");
        assert!(want.iter().zip(&writes).all(|(w, l)| l.contains(w)), "EN {en:#x}: {h}");
        assert!(!h.contains("ucl_layer") && !h.contains("ucl_viewport") && !h.contains("ArrayIndex"), "EN {en:#x}: {h}");
    }
}

#[test]
#[ignore]
fn probe_standard_swizzle_support() {
    use windows::Win32::Graphics::Direct3D12::*;
    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut dev).unwrap();
        let dev = dev.unwrap();
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut _, std::mem::size_of_val(&o) as u32).unwrap();
        println!("StandardSwizzle64KBSupported = {:?}", o.StandardSwizzle64KBSupported);
    }
}

/// TG_SIZE (the SGPR after the group ids): the group's wave count | the thread's wave index
/// << 6. A group that is not a multiple of the wave size has a last, partial wave: 96 threads
/// are 2 console waves of 64 (3 of 32), not 96 / 64 = 1.
#[test]
fn gpu_compute_tg_size_counts_a_partial_last_wave() {
    if !gpu_ready() {
        return;
    }
    // global_store_dword [v0 * 4], s2 (TG_SIZE: user SGPRs s0, s1, no group ids)
    let p = prog(&[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 2)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 0x7D)], None),
    ]);
    for (threads, wave64) in [(96u32, true), (96, false), (64, true), (40, false), (128, true)] {
        let lanes = if wave64 { 64 } else { 32 };
        let cs = super::super::CsInterface { threads: [threads, 1, 1], user_sgprs: 2, tgid: [false; 3], tg_size: true, tid_components: 1, lds_bytes: None };
        let opt = on_gpu(Options { mode: Mode::Compute(cs), wave64, ..Default::default() });
        let t = translate(&p, &opt).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        // `UCL_DIRECT_DXIL=1`: the direct translator's kernel, which sets up TG_SIZE on its own
        let remap = if direct_enabled(&opt) { None } else { t.dispatch_remap };
        let dxil = direct_or(&p, &opt, super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl)));
        let mem = runner::dispatch_remapped(&dxil, [1, 1, 1], remap, &[0u32; 128], &vec![0xFFFF_FFFFu32; threads as usize]).unwrap();
        let waves = threads.div_ceil(lanes);
        for (k, &got) in mem.iter().take(threads as usize).enumerate() {
            assert_eq!(got, waves | (k as u32 / lanes) << 6, "{threads} threads, wave{lanes}: thread {k}");
        }
    }
}

/// A loop that only ends when its counter wraps to 0, then global_store_dword [v0 * 4], the
/// counter: the passes a lane ran before the loop was ended.
fn endless_loop_program() -> Vec<u8> {
    prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 128)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 129)], None),
        ("S_CMP_LG_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 128)], None),
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0xFFFD)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 10)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 0x7D)], None),
    ])
}

/// The same loop inside one of three passes: global_store_dword [v0 * 4], the sum of the
/// inner loop's passes over its three entries.
fn endless_loop_entered_three_times() -> Vec<u8> {
    prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 11), ("SSRC0", 128)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 128)], None),
        // the outer loop: three passes
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 128)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 129)], None),
        ("S_CMP_LG_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 128)], None),
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0xFFFD)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 12), ("SSRC0", 12), ("SSRC1", 10)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 11), ("SSRC0", 11), ("SSRC1", 129)], None),
        ("S_CMP_LG_U32", "ENC_SOPC", &[("SSRC0", 11), ("SSRC1", 131)], None),
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0xFFF8)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 12)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 0x7D)], None),
    ])
}

/// `IO_LOOP_BUDGET`: one thread group's share of `DISPATCH_LOOP_PASSES` – all of it for a
/// dispatch of one group, less the more groups there are, and never 0 ("not known").
#[test]
fn dispatch_loop_budget_shrinks_with_the_groups() {
    use super::super::{dispatch_loop_budget as budget, DISPATCH_LOOP_PASSES};
    assert_eq!(budget([1, 1, 1]) as u64, DISPATCH_LOOP_PASSES);
    assert_eq!(budget([16, 16, 16]) as u64, DISPATCH_LOOP_PASSES / 4096);
    // 64 threads a group: 1024 passes a lane
    assert_eq!(budget([16, 16, 16]) / 64, 1024);
    // a count of 0 dispatches nothing: as 1
    assert_eq!(budget([0, 8, 0]), budget([1, 8, 1]));
    assert_eq!(budget([65_535, 65_535, 65_535]), 1);
}

/// Only the loops of a compute program count their own passes against the dispatch's share:
/// the HLSL of every other program (and with it the DXIL cache's key) is as it was.
#[test]
fn only_compute_programs_with_a_loop_read_the_dispatch_loop_budget() {
    let cs = super::super::CsInterface { threads: [8, 4, 2], user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
    let compute = Options { mode: Mode::Compute(cs), wave64: false, ..Default::default() };
    let looping = translate(&endless_loop_program(), &compute).unwrap();
    assert!(looping.complete(), "{:?}", looping.unsupported_why);
    let read = format!("uint ucl_gb = io.Load({}u); if (ucl_gb != 0u) ucl_cap = clamp(ucl_gb / 64u, 1024u, 1u << 16);", super::super::IO_LOOP_BUDGET * 4);
    assert_eq!(looping.hlsl.matches(&read).count(), 1, "{}", looping.hlsl);
    assert_eq!(looping.hlsl.matches("static uint ucl_cap = 1u << 16;").count(), 1, "{}", looping.hlsl);
    assert!(looping.hlsl.contains("uint ucl_n1 = ucl_cap;"), "{}", looping.hlsl);
    assert!(looping.hlsl.contains("if (ucl_n1 == 0u) break; ucl_n1--; if (ucl_budget == 0u) break; ucl_budget--;"), "{}", looping.hlsl);
    // each loop has a count of its own
    let nested = translate(&endless_loop_entered_three_times(), &compute).unwrap();
    assert!(nested.hlsl.contains("uint ucl_n1 = ucl_cap;") && nested.hlsl.contains("uint ucl_n2 = ucl_cap;"), "{}", nested.hlsl);
    // the same program as a kernel, and a compute program without a loop
    let kernel = translate(&endless_loop_program(), &Options { wave64: false, ..Default::default() }).unwrap();
    assert!(kernel.hlsl.contains("ucl_budget--") && !kernel.hlsl.contains("ucl_cap") && !kernel.hlsl.contains("ucl_gb"), "{}", kernel.hlsl);
    let straight = prog(&[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 2)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 0x7D)], None),
    ]);
    let straight = translate(&straight, &compute).unwrap();
    assert!(!straight.hlsl.contains("ucl_cap") && !straight.hlsl.contains("ucl_gb") && !straight.hlsl.contains("ucl_budget--"), "{}", straight.hlsl);
}

/// DXC takes a compute program's loop counts (the GPU test above needs a GPU before it compiles).
#[test]
fn compute_loop_counts_compile() {
    if super::super::dxc::location().is_err() {
        return runner::skip_test("no DXC");
    }
    let cs = super::super::CsInterface { threads: [8, 4, 2], user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
    for wave64 in [false, true] {
        let compute = Options { mode: Mode::Compute(cs.clone()), wave64, ..Default::default() };
        for code in [endless_loop_program(), endless_loop_entered_three_times()] {
            let t = translate(&code, &compute).unwrap();
            assert!(t.hlsl.contains("ucl_cap;"), "{}", t.hlsl);
            super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("wave64 {wave64}: {e}\n{}", t.hlsl));
        }
    }
}

/// A compute program's loop that never meets its exit runs the passes its dispatch gives one
/// entry of a loop: `IO_LOOP_BUDGET` among the group's threads, between 1024 and 65 536 a
/// lane, the same in every thread (both halves of a split wave64). A dispatch that does not
/// say (0) leaves it the lane's 65 536. Entered three times the loop runs them three times:
/// loops inside one another are not cut to one loop's share. The HLSL path: the direct
/// translator's is `dxil::core_tests::gpu_direct_compute_loop_passes_follow_the_dispatch`.
#[test]
fn gpu_compute_loop_passes_follow_the_dispatch() {
    if !gpu_ready() {
        return;
    }
    let threads = 64u32;
    let run = |p: &[u8], wave64: bool, slot: u32| -> u32 {
        let cs = super::super::CsInterface { threads: [threads, 1, 1], user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
        let opt = on_gpu(Options { mode: Mode::Compute(cs), wave64, ..Default::default() });
        let t = translate(p, &opt).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        let dxil = super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        let mut io = [0u32; 128];
        io[super::super::IO_LOOP_BUDGET] = slot;
        let mem = runner::dispatch(&dxil, [1, 1, 1], &io, &vec![0xFFFF_FFFFu32; threads as usize]).unwrap();
        for (k, &got) in mem.iter().take(threads as usize).enumerate() {
            assert_eq!(got, mem[0], "wave{}, slot {slot}: thread {k}", if wave64 { 64 } else { 32 });
        }
        mem[0]
    };
    for wave64 in [false, true] {
        // (the slot, passes): not known; 5000 a lane; shares below and above the bounds
        for (slot, passes) in [(0u32, 65_536u32), (threads * 5000, 5000), (1, 1024), (u32::MAX, 65_536)] {
            assert_eq!(run(&endless_loop_program(), wave64, slot), passes, "wave64 {wave64}, slot {slot}");
        }
        // three entries of 1024 passes; without a share the first entry spends the lane's
        // budget (but for the outer loop's own pass) and ends the program
        assert_eq!(run(&endless_loop_entered_three_times(), wave64, 1), 3 * 1024, "wave64 {wave64}");
        assert_eq!(run(&endless_loop_entered_three_times(), wave64, 0), 65_535, "wave64 {wave64}");
    }
}

/// A dispatch of more groups in X than D3D12 takes, folded into Y (`IO_GROUP_LIMIT`): each of
/// the console's groups runs once with its own id in X, none past its count; with no count in io
/// the groups are the dispatch's own (a retail game's 72 512 × 1 × 1 hung the GPU unfolded).
/// The HLSL path, then the direct translator (`gpu::dxil`, wave32 / wave64 / split wave64) and
/// its per-lane form (`lower_dxil`): `bind` and `clamp` fold for every translated pipeline.
#[test]
fn gpu_compute_folded_dispatch_runs_each_console_group_once() {
    if !gpu_ready() {
        return;
    }
    // global_store_dword [s2 * 4], s2 (s2: the group id in X after user SGPRs s0, s1)
    let p = prog(&[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 2)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 4)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 0x7D)], None),
    ]);
    let fold = super::super::FOLD_X;
    // each console group once, none past the count; unfolded, the dispatch's own groups
    let check = |dxil: &[u8], what: &str| {
        for n in [72_512u32, fold + 1] {
            let rows = n.div_ceil(fold);
            let mut io = vec![0u32; 128];
            io[super::super::IO_GROUP_LIMIT] = n;
            let mem = runner::dispatch(dxil, [fold, rows, 1], &io, &vec![0xFFFF_FFFFu32; (fold * rows) as usize]).unwrap_or_else(|e| panic!("{what}: {e}"));
            for (k, &got) in mem.iter().enumerate() {
                let want = if (k as u32) < n { k as u32 } else { 0xFFFF_FFFF };
                assert_eq!(got, want, "{what}: {n} groups folded into {fold} x {rows}, group {k}");
            }
        }
        let mem = runner::dispatch(dxil, [100, 1, 1], &[0u32; 128], &vec![0xFFFF_FFFFu32; 128]).unwrap();
        for (k, &got) in mem.iter().enumerate() {
            assert_eq!(got, if k < 100 { k as u32 } else { 0xFFFF_FFFF }, "{what}: unfolded group {k}");
        }
    };
    let cs = super::super::CsInterface { threads: [1, 1, 1], user_sgprs: 2, tgid: [true, false, false], tg_size: false, tid_components: 1, lds_bytes: None };
    // the native wave64 forms need a GPU that runs wave64 (the split form runs anywhere)
    let wave64_ok = runner::wave64_supported() == Ok(true);
    for wave64 in [false, true] {
        let t = translate(&p, &on_gpu(Options { mode: Mode::Compute(cs.clone()), wave64, ..Default::default() })).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        let dxil = super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}
{}", t.hlsl));
        check(&dxil, &format!("HLSL, wave64 {wave64}"));
        if !wave64 || wave64_ok {
            let dxil = super::super::lower_dxil::compute_code(&p, &cs, wave64).unwrap();
            check(&dxil, &format!("per-lane, wave64 {wave64}"));
        }
    }
    for (wave64, split) in [(false, false), (true, false), (true, true)].into_iter().filter(|&(w, s)| !w || s || wave64_ok) {
        let o = crate::gpu::dxil::kernel::KernelOptions { wave64, split, mem_windows: 1, sampler_base: 0 };
        let k = crate::gpu::dxil::kernel::translate_compute(&p, o, &cs).unwrap();
        check(&k.dxil, &format!("direct, wave64 {wave64}, split {split}"));
    }
}

/// The HLSL compute prologue leaves the lanes past a dispatch's thread limit
/// (`IO_THREAD_LIMIT`: one 12-byte load) out of the launch EXEC, by the console's thread of the
/// lane (the console's group, unfolded, times the group size plus `gtid`, which the split form
/// and a 2-D group number as their waves arrive): wave32, wave64, the split form, a 2-D group;
/// a wave left with no thread leaves, from the early-exit-safe barrier too, but not where a
/// plain group barrier would wait for it. DXC compiles each (when it is there).
#[test]
fn compute_prologues_leave_the_lanes_past_a_thread_limit_out_of_exec() {
    // global_store_dword [((s2 << 3) + v0) * 4], (s2 << 3) + v0
    let store: [(&str, &str, &[(&str, u64)], Option<u32>); 4] = [
        ("V_LSHL_ADD_U32", "ENC_VOP3", &[("VDST", 4), ("SRC0", 2), ("SRC1", 131), ("SRC2", 256)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 4)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 0x7D)], None),
    ];
    for (wave64, split, threads, with_barrier) in [
        (false, false, [64, 1, 1], false),
        (true, false, [64, 1, 1], false),
        (true, true, [64, 1, 1], false),
        (true, true, [128, 1, 1], false),
        (false, false, [8, 8, 1], false),
        (true, false, [128, 1, 1], true),
        (false, false, [64, 1, 1], true),
    ] {
        let what = format!("wave64 {wave64}, split {split}, {threads:?}, barrier {with_barrier}");
        let cs = super::super::CsInterface { threads, user_sgprs: 2, tgid: [true, true, false], tg_size: false, tid_components: 2, lds_bytes: None };
        let mut lines = store.to_vec();
        if with_barrier {
            lines.insert(0, ("S_BARRIER", "ENC_SOPP", &[], None));
        }
        let t = translate(&prog(&lines), &Options { mode: Mode::Compute(cs), wave64, split_wave64: split, ..Default::default() }).unwrap();
        assert!(t.complete(), "{what}: {:?}", t.unsupported_why);
        let [x, y, z] = threads;
        let ballot = if split { "ucl_x_ballot" } else { "ballot" };
        // (a wave-local remap's hardware groups share their console group: `ucl_cg`)
        let group = if t.dispatch_remap.is_some() { "ucl_cg" } else { "ucl_gid" };
        for want in [
            format!("uint3 ucl_tl = io.Load3({}u) - 1u;", super::super::IO_THREAD_LIMIT[0] * 4),
            format!("uint2 e0 = {ballot}(all({group} * uint3({x}u, {y}u, {z}u) + gtid <= ucl_tl));"),
        ] {
            assert!(t.hlsl.contains(&want), "{what}: no {want}\n{}", t.hlsl);
        }
        let leaves = t.hlsl.lines().find(|l| l.contains("if ((exec_lo | exec_hi) == 0u)")).map(str::trim);
        let safe = t.hlsl.contains("ucl_s_barrier();");
        if with_barrier && !safe {
            // `UCL_SAFE_BARRIER=0`: the plain group barrier, which a wave that left would hang
            assert_eq!(leaves, None, "{what}\n{}", t.hlsl);
        } else {
            let want = if safe { "if ((exec_lo | exec_hi) == 0u) { ucl_s_barrier_exit(); return; }" } else { "if ((exec_lo | exec_hi) == 0u) { return; }" };
            assert_eq!(leaves, Some(want), "{what}\n{}", t.hlsl);
        }
        if super::super::dxc::location().is_ok() {
            super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{what}: {e}\n{}", t.hlsl));
        }
    }
}

/// The code of a `lower::tests` program.
fn code_of(lines: &[super::super::lower::tests::I]) -> Vec<u8> {
    lines.iter().flat_map(super::super::lower::tests::encode_line).collect()
}

/// The lanes past a dispatch's thread limit (`IO_THREAD_LIMIT`) run as threads the console never
/// started, in every form a compute program takes: the HLSL path (wave32, wave64, split wave64),
/// the direct translator (`gpu::dxil`: the same three) and its per-lane form (`lower_dxil`). Each
/// thread stores its index; only those below the limit are written: in the last console wave of
/// a group and in the upper half of a wave64, folded into Y, in Y of 8 x 8 groups and in X and Y;
/// a limit of 0 limits nothing. EXEC (`s_bcnt1`) counts only the threads below the limit.
#[test]
fn gpu_compute_thread_limits_leave_the_lanes_past_them_out() {
    use super::super::lower::tests::{decode, thread_index_program, I};
    use super::super::{CsInterface, FOLD_X, IO_GROUP_LIMIT, IO_THREAD_LIMIT};
    use crate::gpu::dxil::kernel::{translate_compute, KernelOptions};
    const NONE: u32 = 0xFFFF_FFFF;
    if runner::adapter().is_err() || runner::wave32_supported() != Ok(true) || super::super::dxc::location().is_err() {
        return runner::skip_test(if super::super::dxc::location().is_err() { "no DXC" } else { "no GPU" });
    }
    let w64 = runner::wave64_supported() == Ok(true);
    // (name, wave64, the form's DXIL for a program and its group), on this adapter
    type Form = (&'static str, bool, fn(&[I], &CsInterface) -> Vec<u8>);
    let mut forms: Vec<Form> = vec![
        ("HLSL wave32", false, |l, cs| super::super::dxc::compile(&translate(&code_of(l), &Options { mode: Mode::Compute(cs.clone()), wave64: false, ..Default::default() }).unwrap().hlsl, "main", "cs_6_6", &[]).unwrap()),
        ("HLSL split wave64", true, |l, cs| super::super::dxc::compile(&translate(&code_of(l), &Options { mode: Mode::Compute(cs.clone()), wave64: true, split_wave64: true, ..Default::default() }).unwrap().hlsl, "main", "cs_6_6", &[]).unwrap()),
        ("direct wave32", false, |l, cs| translate_compute(&code_of(l), KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 }, cs).unwrap().dxil),
        ("direct split wave64", true, |l, cs| translate_compute(&code_of(l), KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 }, cs).unwrap().dxil),
        ("per-lane wave32", false, |l, cs| super::super::lower_dxil::compute_code(&code_of(l), cs, false).unwrap()),
        ("per-lane split wave64", true, |l, cs| super::super::lower_dxil::compute_split(&decode(l), cs).unwrap()),
    ];
    if w64 {
        forms.push(("HLSL wave64", true, |l, cs| super::super::dxc::compile(&translate(&code_of(l), &Options { mode: Mode::Compute(cs.clone()), wave64: true, ..Default::default() }).unwrap().hlsl, "main", "cs_6_6", &[]).unwrap()));
        forms.push(("direct wave64", true, |l, cs| translate_compute(&code_of(l), KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }, cs).unwrap().dxil));
        forms.push(("per-lane wave64", true, |l, cs| super::super::lower_dxil::compute_code(&code_of(l), cs, true).unwrap()));
    }
    let cs = |threads: [u32; 3], y: bool| CsInterface { threads, user_sgprs: 2, tgid: [true, y, false], tg_size: false, tid_components: if y { 2 } else { 1 }, lds_bytes: None };
    let io = |x: u32, y: u32, folded: u32| {
        let mut io = vec![0u32; 128];
        (io[IO_THREAD_LIMIT[0]], io[IO_THREAD_LIMIT[1]], io[IO_GROUP_LIMIT]) = (x, y, folded);
        io
    };
    for (name, wave64, build) in forms {
        let lanes = if wave64 { 64 } else { 32 };
        // 64 threads a group, 4 groups: thread indices, then EXEC's count
        let index = build(&thread_index_program(6, None, None), &cs([64, 1, 1], false));
        let count = build(&thread_index_program(6, None, Some(wave64)), &cs([64, 1, 1], false));
        for l in [3 * 64 + 40, 3 * 64 + 20, 0] {
            let mem = runner::dispatch(&index, [4, 1, 1], &io(l, 0, 0), &[NONE; 256]).unwrap_or_else(|e| panic!("{name}: {e}"));
            for (k, &got) in mem.iter().enumerate() {
                assert_eq!(got, if l == 0 || (k as u32) < l { k as u32 } else { NONE }, "{name}, limit {l}: thread {k}");
            }
            let mem = runner::dispatch(&count, [4, 1, 1], &io(l, 0, 0), &[NONE; 256]).unwrap_or_else(|e| panic!("{name}: {e}"));
            for (k, &got) in mem.iter().enumerate() {
                let first = k as u32 / lanes * lanes;
                let n = if l == 0 { lanes } else { l.saturating_sub(first).min(lanes) };
                assert_eq!(got, if l == 0 || (k as u32) < l { n } else { NONE }, "{name}, limit {l}: thread {k}'s EXEC");
            }
        }
        // 65 537 console groups of 4 threads folded into 65 535 x 2, the last one ending at its
        // fourth thread
        let folded = build(&thread_index_program(2, None, None), &cs([4, 1, 1], false));
        let (n, l) = (FOLD_X + 2, 4 * (FOLD_X + 1) + 3);
        let mem = runner::dispatch(&folded, [FOLD_X, 2, 1], &io(l, 0, n), &vec![NONE; 4 * 2 * FOLD_X as usize]).unwrap_or_else(|e| panic!("{name}: {e}"));
        for (k, &got) in mem.iter().enumerate() {
            assert_eq!(got, if (k as u32) < l { k as u32 } else { NONE }, "{name}, folded: thread {k}");
        }
        // 2 x 2 groups of 8 x 8, limits in Y and in X and Y
        let rows = build(&thread_index_program(3, Some(2), None), &cs([8, 8, 1], true));
        for (lx, ly) in [(0, 13), (11, 13), (0, 0)] {
            let mem = runner::dispatch(&rows, [2, 2, 1], &io(lx, ly, 0), &[NONE; 256]).unwrap_or_else(|e| panic!("{name}: {e}"));
            for (k, &got) in mem.iter().enumerate() {
                let (x, y) = (k as u32 % 16, k as u32 / 16);
                let ran = (lx == 0 || x < lx) && (ly == 0 || y < ly);
                assert_eq!(got, if ran { k as u32 } else { NONE }, "{name}, limit {lx} x {ly}: thread ({x}, {y})");
            }
        }
    }
}

use super::*;

/// The compiler's far jump (`s_getpc_b64`, add of a 64-bit constant, `s_setpc_b64`) out of
/// `s_branch` range is a direct branch: it gets its target, the program stays structured and
/// complete, and the code it jumps over does not run.
#[test]
fn far_jumps_are_direct_branches() {
    let far = |sub: bool, offset: u32| -> Vec<u8> {
        let (lo, hi) = if sub { ("S_SUB_U32", "S_SUBB_U32") } else { ("S_ADD_U32", "S_ADDC_U32") };
        prog(&[
            ("S_GETPC_B64", "ENC_SOP1", &[("SDST", 4)], None),
            (lo, "ENC_SOP2", &[("SDST", 4), ("SSRC0", 4), ("SSRC1", 255)], Some(offset)),
            (hi, "ENC_SOP2", &[("SDST", 5), ("SSRC0", 5), ("SSRC1", 128)], None),
            ("S_SETPC_B64", "ENC_SOP1", &[("SSRC0", 4)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 135)], None), // 0x14: v1 = 7 (jumped over)
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 137)], None), // 0x18: v2 = 9
        ])
    };
    let decoded = |code: &[u8]| {
        let mut v = Vec::new();
        let mut off = 0;
        while off + 4 <= code.len() {
            let d = crate::gpu::rdna2::decode(&code[off..], off as u64).unwrap();
            off += d.len;
            v.push(d);
        }
        crate::gpu::rdna2::resolve_far_jumps(&mut v);
        v
    };
    // s_getpc_b64 returns 0x4 (the next instruction): 0x4 + 0x14 = 0x18
    let code = far(false, 0x14);
    let insts = decoded(&code);
    assert_eq!(insts[3].far_target, Some(0x18));
    assert_eq!(crate::gpu::rdna2::branch_target(&insts[3]), Some(0x18));
    // backward form: 0x4 − 4 = 0x0
    assert_eq!(decoded(&far(true, 4))[3].far_target, Some(0));
    // an s_setpc_b64 of another register pair stays indirect
    let mut other = code.clone();
    other[0x10..0x14].copy_from_slice(&encode("S_SETPC_B64", "ENC_SOP1", &[("SSRC0", 6)], None).unwrap());
    assert_eq!(decoded(&other)[3].far_target, None);
    let t = super::super::translate(&other, &Options::default()).unwrap();
    assert!(!t.complete());

    let t = super::super::translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported);
    assert!(!t.hlsl.contains("pc =="), "far jump left the structured form:\n{}", t.hlsl);
    if !gpu_ready() {
        return;
    }
    let mut st = KernelState::default();
    for r in st.vgpr.iter_mut() {
        r[1] = 1;
        r[2] = 2;
    }
    let r = runner::run_code(&code, &st, &[]).unwrap();
    for l in 0..64 {
        assert_eq!((r.vgpr[l][1], r.vgpr[l][2]), (1, 9), "lane {l}");
    }
}

/// Mesh mode for a GPU with 32-lane waves only: the console's two wave64s per group as four
/// hardware wave32s exchanging masks and lane reads (counter-paired: two console waves),
/// programs with cross-half operations included; native wave64 and wave32 programs unchanged.
#[test]
fn mesh_split_wave64_form() {
    let ms = super::super::MsInterface { threads: 128, max_vertices: 64, max_primitives: 64, outputs: vec![], params: None };
    let lane = prog(&[("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V)], None)]);
    let branch = prog(&[("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 0)], None)]);
    for code in [&lane, &branch] {
        let native = super::super::translate_mesh(code, ms.clone(), true, false, 1).unwrap();
        assert!(native.hlsl.contains("[WaveSize(64)]") && native.hlsl.contains("[numthreads(128, 1, 1)]") && !native.hlsl.contains("ucl_x_"));
        let split = super::super::translate_mesh(code, ms.clone(), true, true, 1).unwrap();
        assert!(split.complete(), "{:?}", split.unsupported_why);
        assert!(split.hlsl.contains("[WaveSize(32)]") && split.hlsl.contains("[numthreads(128, 1, 1)]"));
        assert!(split.hlsl.contains("uint ucl_tid = ucl_x_thread(gi);") && split.hlsl.contains("#define UCL_X_SPIN 1"));
        assert!(split.hlsl.contains("ucl_x_ballot(true)"));
        // a wave32 program is not split
        let w32 = super::super::translate_mesh(code, ms.clone(), false, true, 1).unwrap();
        assert!(w32.hlsl.contains("[WaveSize(32)]") && !w32.hlsl.contains("ucl_x_"));
        if super::super::dxc::location().is_ok() {
            super::super::dxc::compile(&split.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", split.hlsl));
        }
    }
    assert!(super::super::translate_mesh(&lane, ms, true, true, 1).unwrap().hlsl.contains("ucl_x_rla_uniform("));
}

/// How the split halves meet (`x64_spin_for`): a group barrier in a hardware group of one
/// console wave, bounded arrival counters in a group of several; `UCL_WAVE64_SPIN=1` forces
/// the counters, while `=0` keeps the barrier where there is one console wave.
#[test]
fn split_wave64_meet_form_by_group_size() {
    use super::super::emit::x64_spin_for;
    use super::super::CsInterface;
    for threads in [16u32, 32, 40, 64] {
        assert!(!x64_spin_for(threads, None), "{threads}: barrier by default");
        assert!(!x64_spin_for(threads, Some("0")), "{threads}: UCL_WAVE64_SPIN=0");
        assert!(!x64_spin_for(threads, Some("")), "{threads}: UCL_WAVE64_SPIN empty");
        assert!(x64_spin_for(threads, Some("1")), "{threads}: UCL_WAVE64_SPIN=1");
        assert!(x64_spin_for(threads, Some(" 1 ")), "{threads}: UCL_WAVE64_SPIN=' 1 '");
    }
    for threads in [65u32, 96, 128, 256, 1024] {
        for env in [None, Some("0"), Some("1")] {
            assert!(x64_spin_for(threads, env), "{threads}, {env:?}: several console waves always spin");
        }
    }
    // Force the unremapped form here so this verifies selection by hardware group size; remapped
    // compute groups are one 64-thread console wave and are covered by the remap test below.
    let env = std::env::var("UCL_WAVE64_SPIN").ok();
    let lane = prog(&[("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V)], None)]);
    for dims in [[64u32, 1, 1], [8, 8, 1], [4, 4, 4], [40, 1, 1], [256, 1, 1], [8, 8, 4]] {
        let threads = dims.iter().product::<u32>();
        let cs = CsInterface { threads: dims, user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
        let t = translate(&lane, &Options { mode: Mode::Compute(cs), wave64: true, split_wave64: true, no_remap: true, ..Default::default() }).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        assert!(t.hlsl.contains(&format!("#define UCL_X_THREADS {threads}u")), "{dims:?}");
        let want = x64_spin_for(threads, env.as_deref());
        assert!(t.hlsl.contains(&format!("#define UCL_X_SPIN {}\n", want as u8)), "{dims:?}");
    }
    // A half without a partner (32 threads or fewer: `ucl_xn == 0`) leaves before either form.
    let t = translate(&lane, &Options { mode: Mode::Compute(CsInterface { threads: [32, 1, 1], user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None }), wave64: true, split_wave64: true, ..Default::default() }).unwrap();
    let meet = &t.hlsl[t.hlsl.find("bool ucl_x_meet()").unwrap()..];
    let (leave, spin, barrier) = (meet.find("if (ucl_xn == 0u) return false;").unwrap(), meet.find("#if UCL_X_SPIN").unwrap(), meet.find("GroupMemoryBarrierWithGroupSync();").unwrap());
    assert!(leave < spin && spin < barrier);

    // A multi-wave production entry checks both its initial EXEC exchange and an
    // instruction exchange before any following instruction can consume the timeout value.
    let cs = CsInterface { threads: [128, 1, 1], user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
    let split = translate(&lane, &Options { mode: Mode::Compute(cs.clone()), wave64: true, split_wave64: true, no_remap: true, ..Default::default() }).unwrap();
    assert!(split.hlsl.contains("static const uint UCL_X_FAIL = 0x80000000u;"));
    assert!(split.hlsl.contains("((o | (o + lanes) | need) & UCL_X_FAIL) != 0u"));
    assert!(split.hlsl.contains("InterlockedCompareExchange(UCL_XC(other), c, c | UCL_X_FAIL, actual);"));
    assert!(split.hlsl.contains("ucl_x_dead = true; return false;"));
    assert!(!split.hlsl.contains("abort();"));
    assert!(split.hlsl.matches("if (ucl_x_dead) return;").count() >= 2, "{}", split.hlsl);

    // An LDS instruction must not execute after its rendezvous reports a dead partner.
    let lds = prog(&[("DS_WRITE_B32", "ENC_DS", &[("ADDR", 0), ("DATA0", 1)], None)]);
    let split_lds = translate(&lds, &Options { mode: Mode::Compute(CsInterface { threads: [128, 1, 1], ..Default::default() }), wave64: true, split_wave64: true, no_remap: true, ..Default::default() }).unwrap();
    let meet = split_lds.hlsl.rfind("ucl_x_meet();").expect("LDS rendezvous");
    let guard = split_lds.hlsl[meet..].find("if (ucl_x_dead) return;").map(|at| meet + at).expect("post-rendezvous guard");
    let access = split_lds.hlsl[meet..].find("ucl_lds[").map(|at| meet + at).expect("LDS write");
    assert!(meet < guard && guard < access, "{}", split_lds.hlsl);
    let native = translate(&lane, &Options { mode: Mode::Compute(cs), wave64: true, split_wave64: false, ..Default::default() }).unwrap();
    assert!(!native.hlsl.contains("ucl_x_dead"));
}

/// The split form keeps the console wave's order of LDS accesses across its halves
/// (`ucl_x_lw`): an LDS read meets the other half first when LDS may have been written since the
/// halves last met, a write when it may have been read (on the console every lane reads before
/// any lane of a later instruction writes), an atomic in either case; every meet and `s_barrier`
/// clears the bits. A program that writes no LDS gets no such meet, nor does the native form.
#[test]
fn split_wave64_lds_reads_meet_after_writes() {
    type Inst = (&'static str, &'static str, &'static [(&'static str, u64)], Option<u32>);
    let write: Inst = ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 0)], None);
    let read: Inst = ("DS_READ_B32", "ENC_DS", &[("VDST", 2), ("ADDR", 1)], None);
    let add: Inst = ("DS_ADD_U32", "ENC_DS", &[("ADDR", 1), ("DATA0", 0)], None);
    let barrier: Inst = ("S_BARRIER", "ENC_SOPP", &[], None);
    let lane: Inst = ("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V)], None);
    // a read waits for writes (bit 1), a write for reads (bit 2), an atomic for both
    const AFTER_WRITE: &str = "if ((ucl_x_lw & 1u) != 0u) ucl_x_meet();";
    const AFTER_READ: &str = "if ((ucl_x_lw & 2u) != 0u) ucl_x_meet();";
    const AFTER_ANY: &str = "if ((ucl_x_lw & 3u) != 0u) ucl_x_meet();";
    const WROTE: &str = "ucl_x_lw |= 1u;";
    const READ: &str = "ucl_x_lw |= 2u;";
    const BOTH: &str = "ucl_x_lw |= 3u;";
    const CLEAR: &str = "ucl_x_lw = 0u;";
    let split = Options { mode: Mode::Kernel, wave64: true, split_wave64: true, ..Default::default() };
    let hlsl = |list: &[Inst], o: &Options| {
        let t = translate(&prog(list), o).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        if super::super::dxc::location().is_ok() {
            super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        }
        t.hlsl
    };
    let main = |h: &str| h[h.find("void main(").unwrap()..].to_string();
    // every meet clears the bits, also one without a partner half
    let h = hlsl(&[write, read], &split);
    let meet = &h[h.find("bool ucl_x_meet()").unwrap()..];
    assert!(meet.find(CLEAR).unwrap() < meet.find("if (ucl_xn == 0u) return false;").unwrap(), "{meet}");
    // the hazard: a write, then a read with nothing between: the read meets first
    let m = main(&h);
    let (wrote, wait, at) = (m.find(WROTE).unwrap(), m.find(AFTER_WRITE).unwrap(), m.rfind("= ucl_lds[").unwrap());
    assert!(wrote < wait && wait < at, "the meet between the write and the read:\n{m}");
    // the other way round: a read, then a write – the write meets first, so the other half has
    // read before this one writes
    let m = main(&hlsl(&[read, write], &split));
    let (read_at, wait, write_at) = (m.find("= ucl_lds[").unwrap(), m.find(AFTER_READ).unwrap(), m.find("] = v0;").unwrap());
    assert!(m.find(READ).unwrap() < wait && read_at < wait && wait < write_at, "the meet between the read and the write:\n{m}");
    // an atomic waits for both and sets both
    let m = main(&hlsl(&[read, write, add, read], &split));
    assert_eq!([AFTER_WRITE, AFTER_READ, AFTER_ANY, WROTE, READ, BOTH].map(|x| m.matches(x).count()), [2, 1, 1, 1, 2, 1], "{m}");
    // s_barrier: both halves made their accesses before it
    let m = main(&hlsl(&[write, barrier, read], &split));
    let (sync, clear, wait) = (m.find("GroupMemoryBarrierWithGroupSync();").unwrap(), m.find(CLEAR).unwrap(), m.find(AFTER_WRITE).unwrap());
    assert!(sync < clear && clear < wait, "{m}");
    // no LDS write: no bits at all, LDS or not; the native form has none either
    for (what, list, o) in [
        ("reads only", &[read, read][..], split.clone()),
        ("no LDS", &[lane][..], split.clone()),
        ("native wave64", &[write, read, add][..], Options { split_wave64: false, ..split.clone() }),
    ] {
        let m = main(&hlsl(list, &o));
        assert!(!m.contains("ucl_x_lw"), "{what}:\n{m}");
    }
    // a compute group of several console waves (the counters' meet) and one of a single half
    for threads in [128u32, 32] {
        let cs = super::super::CsInterface { threads: [threads, 1, 1], user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
        let h = hlsl(&[write, read], &Options { mode: Mode::Compute(cs), ..split.clone() });
        assert!(h.contains(AFTER_WRITE) && h.contains(WROTE), "{threads} threads");
    }
    // `UCL_X_LDS_ORDER=0` turns it off (the earlier form)
    use super::super::emit::lds_order_for;
    assert!(lds_order_for(None) && lds_order_for(Some("1")) && lds_order_for(Some("")));
    assert!(!lds_order_for(Some("0")) && !lds_order_for(Some(" 0 ")));
}

/// Operations whose result spans both 32-lane halves of a wave64 – what the split form
/// exchanges: masks with bits in either half (counted, scanned, branched on), readlane /
/// readfirstlane of a lane in the other half, ds_bpermute across the halves, a GLC scalar
/// load. The same results natively (64-lane waves) and split (32-lane waves only); split,
/// the runner also checks both halves end with the same SGPRs.
#[test]
fn gpu_split_wave64_cross_half_operations() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 0)], Some(40)), // vcc = lanes 0..39
        ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 106)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 1), ("SRC0", V + 1), ("SRC1", 2)], None), // lane s2 = 37
        ("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 106), ("SRC1", 128)], None),
        ("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 107), ("SRC1", V + 5)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 128)], None), // exec = lanes 48..63
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 127), ("SSRC0", 255)], Some(0xFFFF_0000)),
        ("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", V + 1)], None),
        ("S_FF1_I32_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 126)], None),
        ("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 1)], None), // not taken: only the upper half is active
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 3)], None),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 193)], None),
        ("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 6), ("ADDR", 4), ("DATA0", 1)], None), // lane 63 - l
        ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 0)], Some(50)), // vcc = lane 50 only
        ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 1)], None), // not taken
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 5), ("SSRC0", 129)], None),
        ("S_AND_B64", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 126), ("SSRC1", 106)], None), // scc = vcc != 0
        ("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 7), ("SSRC0", 129), ("SSRC1", 130)], None),
        // s[8:9] = 0: the test memory
        ("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 12), ("SBASE", 4), ("OFFSET", 0), ("SOFFSET", 125), ("GLC", 1)], None),
    ]);
    let mut st = KernelState::default();
    st.sgpr[2] = 37;
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = l as u32;
        r[1] = 1000 + l as u32;
        r[2] = 0x77;
        r[4] = (63 - l as u32) * 4;
    }
    let mem = [0xABCDu32, 0x1234, 0x5678, 0x9ABC];
    let r = runner::run_code(&code, &st, &mem).unwrap();
    assert_eq!(r.sgpr[0], 40, "s_bcnt1 of a mask over both halves");
    assert_eq!(r.sgpr[1], 1037, "readlane of lane 37 (upper half)");
    assert_eq!(r.sgpr[3], 1048, "readfirstlane with only the upper half active");
    assert_eq!(r.sgpr[4], 48, "s_ff1 of exec");
    assert_eq!(r.sgpr[5], 1, "branch on a vcc with a bit in the upper half only");
    assert_eq!(r.sgpr[7], 1, "scc from a 64-bit mask operation");
    assert_eq!((r.sgpr[10], r.sgpr[11]), (0, 1 << 18), "s_and_b64 exec, vcc");
    assert_eq!(&r.sgpr[12..16], &mem, "s_load_dwordx4 glc");
    for l in 0..64 {
        let v = &r.vgpr[l];
        assert_eq!(v[5], (l as u32).min(40), "lane {l}: v_mbcnt over vcc");
        assert_eq!(v[2], if l >= 48 { 1048 } else { 0x77 }, "lane {l}: write under exec of the upper half");
        assert_eq!(v[6], 1000 + 63 - l as u32, "lane {l}: ds_bpermute from lane {}", 63 - l);
    }
}

/// Masks only read lane by lane (`x64_masks`): a v_cndmask selector and a 64-bit carry chain,
/// both with bits in the two halves, need no exchange in the split form – and give the same
/// lanes as a whole-wave mask.
#[test]
fn gpu_split_wave64_lane_local_masks() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 0)], Some(40)), // vcc = lanes 0..39
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", V + 2), ("VSRC1", 3)], None),
        // s[20:21] = lanes 0..49, as a VOP3 selector
        ("V_CMP_LT_U32", "ENC_VOP3", &[("VDST", 20), ("SRC0", V), ("SRC1", 255)], Some(50)),
        ("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 2), ("SRC1", V + 3), ("SRC2", 20)], None),
        // v[4:5] + v[6:7] as 64-bit numbers: the carry of the low words feeds the high words
        ("V_ADD_CO_U32", "VOP3_SDST_ENC", &[("VDST", 4), ("SDST", 106), ("SRC0", V + 4), ("SRC1", V + 6)], None),
        ("V_ADD_CO_CI_U32", "ENC_VOP2", &[("VDST", 5), ("SRC0", V + 5), ("VSRC1", 7)], None),
        // the masks end dead (the kernel runner reads every SGPR back)
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 106), ("SSRC0", 128)], None),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 128)], None),
    ]);
    if runner::split_wave64() {
        let t = translate(&code, &runner::options(Mode::Kernel)).unwrap();
        assert_eq!(t.hlsl.matches("= ucl_x_ballot_local(and(").count(), 4, "every mask stays in its half");
        assert_eq!(t.hlsl.matches("= ucl_x_ballot(and(").count(), 0);
    }
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let l = l as u32;
        r[0] = l;
        r[2] = 100 + l;
        r[3] = 200 + l;
        // a carry out of the low word in every third lane
        r[4] = if l.is_multiple_of(3) { 0xFFFF_FFF0 } else { l };
        r[5] = 1000 + l;
        r[6] = 0x20;
        r[7] = 7;
    }
    let r = runner::run_code(&code, &st, &[]).unwrap();
    for l in 0..64u32 {
        let v = &r.vgpr[l as usize];
        assert_eq!(v[1], if l < 40 { 200 + l } else { 100 + l }, "lane {l}: v_cndmask on vcc");
        assert_eq!(v[8], if l < 50 { 200 + l } else { 100 + l }, "lane {l}: v_cndmask on s[20:21]");
        let a = ((1000 + l as u64) << 32) | if l % 3 == 0 { 0xFFFF_FFF0 } else { l as u64 };
        let sum = a + ((7u64 << 32) | 0x20);
        assert_eq!((v[4], v[5]), (sum as u32, (sum >> 32) as u32), "lane {l}: 64-bit add with carry");
    }
}

#[test]
fn masked_wave64_half_add_rounds_each_pair_and_preserves_lane_zero_high_bits() {
    use crate::gpu::dxil::{kernel, validate};
    let code = prog(&[
        ("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 128), ("SRC1", V), ("SRC2", 6)], None),
        ("V_ADD_F16", "VOP2_VOP_DPP16", &[("VDST", 2), ("SRC0", 0xFA), ("VSRC0", 2), ("VSRC1", 2),
            ("DPP_CTRL", 0xB1), ("ROW_MASK", 15), ("BANK_MASK", 15)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 10), ("SRC0", V + 2), ("SRC1", 160)], None),
        ("V_ADD_F16", "ENC_VOP2", &[("VDST", 2), ("SRC0", 10), ("VSRC1", 2)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 11), ("SRC0", V + 2), ("SRC1", 128)], None),
        ("V_PK_ADD_F16", "ENC_VOP3P", &[("VDST", 3), ("SRC0", V + 4), ("SRC1", V + 5), ("OP_SEL_HI", 3)], None),
    ]);
    let opt = kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
    let native = kernel::translate(&code, opt).unwrap();
    validate::validate(&native).unwrap();
    let split = kernel::translate(&code, kernel::KernelOptions { split: true, ..opt }).unwrap();
    validate::validate(&split).unwrap();
    if runner::wave32_supported() != Ok(true) || super::super::dxc::location().is_err() {
        return runner::skip_test("wave32 and DXC required");
    }
    let h = translate(&code, &Options { mode: Mode::Kernel, wave64: true, split_wave64: true, hw_wave: 32, ..Default::default() }).unwrap();
    assert!(h.complete(), "{:?}", h.unsupported_why);
    let hlsl = super::super::dxc::compile(&h.hlsl, "main", "cs_6_6", &[]).unwrap();
    let mut st = KernelState::default();
    for r in st.vgpr.iter_mut() {
        r[0] = 0x7e00; // excluded lanes contain NaNs
        r[4] = 0xBC01_3C01;
        r[5] = 0x9000_1000;
    }
    st.vgpr[0][0] = 0xCAFE_3C01;
    st.vgpr[1][0] = 0x1000;
    st.vgpr[32][0] = 0xBEEF_1000;
    st.vgpr[33][0] = 0x3C01;
    for (lo, hi, expected) in [(1, 1, 0xCAFE_3C02), (3, 0, 0xCAFE_3C02), (0, 3, 0x3C02), (0, 0, 0)] {
        st.sgpr[6] = lo;
        st.sgpr[7] = hi;
        for (path, blob) in [("DXIL", &split), ("HLSL", &hlsl)] {
            let r = runner::run(blob, &st, &[]).unwrap();
            assert_eq!(r.sgpr[11], expected, "{path} mask {lo}:{hi}");
            assert_eq!(r.vgpr[0][3], 0xBC02_3C02, "{path} packed ties");
        }
    }
}

/// Split-wave64 reduction-tail folding rules: 32-bit reduction tails, 64-bit `v_add_f64` tails,
/// and direct `(L, L^32)` pairs fold into one `ucl_x_meet()`, while modifiers, mismatched lanes,
/// `EXEC` writes, jump targets, and native wave64 stay untouched.
#[test]
fn split_wave64_reduction_tail_rules() {
    let split = Options { mode: Mode::Kernel, wave64: true, split_wave64: true, ..Default::default() };

    // 32-bit reduction tail: v_readlane(s8, v2, 32) ; v_min_u32 v2, s8, v2 ; v_readlane(s12, v2, 0)
    let tail32 = prog(&[
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 2), ("SRC1", 128 + 32)], None),
        ("V_MIN_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 8), ("VSRC1", 2)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 12), ("SRC0", V + 2), ("SRC1", 128)], None),
    ]);
    let t = translate(&tail32, &split).unwrap();
    assert_eq!(t.hlsl.matches("ucl_x_meet() ?").count(), 1 + 3, "1 folded meet + 3 in prelude:\n{}", t.hlsl);
    assert_eq!(t.hlsl.matches("= ucl_x_rla_uniform(").count(), 0);

    // Native wave64 is unchanged
    let t_native = translate(&tail32, &Options { mode: Mode::Kernel, wave64: true, split_wave64: false, ..Default::default() }).unwrap();
    assert!(!t_native.hlsl.contains("ucl_x_meet"));

    // 64-bit v_add_f64 reduction tail: 4 readlanes -> 1 2-word meet
    let tail64 = prog(&[
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 2), ("SRC0", V + 2), ("SRC1", 128 + 32)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 3), ("SRC0", V + 3), ("SRC1", 128 + 32)], None),
        ("V_ADD_F64", "ENC_VOP3", &[("VDST", 2), ("SRC0", 2), ("SRC1", V + 2)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 2), ("SRC0", V + 2), ("SRC1", 128)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 3), ("SRC0", V + 3), ("SRC1", 128)], None),
    ]);
    let t = translate(&tail64, &split).unwrap();
    assert_eq!(t.hlsl.matches("= ucl_x_meet();").count(), 1, "64-bit tail shares 1 meet");
    assert_eq!(t.hlsl.matches("= ucl_x_rla_uniform(").count(), 0);
    assert!(t.hlsl.contains("#define UCL_X_SLOT 2u"));

    // Direct (L, L^32) pair: 2 readlanes -> 1 meet
    let direct = prog(&[
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 2), ("SRC1", 128 + 5)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 9), ("SRC0", V + 2), ("SRC1", 128 + 37)], None),
    ]);
    let t = translate(&direct, &split).unwrap();
    assert_eq!(t.hlsl.matches("= ucl_x_rla_uniform(").count(), 0);

    // Negative guards: CLAMP modifier, mismatched lanes, jump target in middle
    let clamped = prog(&[
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 2), ("SRC1", 128 + 32)], None),
        ("V_ADD_F32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 8), ("SRC1", V + 2), ("CLAMP", 1)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 12), ("SRC0", V + 2), ("SRC1", 128)], None),
    ]);
    assert_eq!(translate(&clamped, &split).unwrap().hlsl.matches("= ucl_x_rla_uniform(").count(), 2);

    let mismatched = prog(&[
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 2), ("SRC1", 128 + 32)], None),
        ("V_MIN_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 8), ("VSRC1", 2)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 12), ("SRC0", V + 2), ("SRC1", 128 + 1)], None),
    ]);
    assert_eq!(translate(&mismatched, &split).unwrap().hlsl.matches("= ucl_x_rla_uniform(").count(), 2);

    let branched = prog(&[
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 2)], None), // targets v_min_u32 (past 8-byte VOP3 readlane)
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 2), ("SRC1", 128 + 32)], None),
        ("V_MIN_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 8), ("VSRC1", 2)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 12), ("SRC0", V + 2), ("SRC1", 128)], None),
    ]);
    assert_eq!(translate(&branched, &split).unwrap().hlsl.matches("= ucl_x_rla_uniform(").count(), 2);
}

/// GPU verification of folded split-wave64 reduction tails: 32-bit `v_min_u32` / `v_add_f32` /
/// `v_add_f16` (preserving high 16 bits), 64-bit `v_add_f64`, inactive lane 0 under `EXEC`, and
/// direct `(L, L^32)` pair.
#[test]
fn gpu_split_wave64_reduction_tails() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        // 1. v_min_u32 reduction tail: v0[32] & v0[0] -> s10 = v0[32], s11 = min(v0[32], v0[0])
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 10), ("SRC0", V + 0), ("SRC1", 128 + 32)], None),
        ("V_MIN_U32", "ENC_VOP2", &[("VDST", 0), ("SRC0", 10), ("VSRC1", 0)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 11), ("SRC0", V + 0), ("SRC1", 128)], None),
        // 2. v_add_f32 reduction tail (swapped operand order VOP3: v1, s12)
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 12), ("SRC0", V + 1), ("SRC1", 128 + 32)], None),
        ("V_ADD_F32", "ENC_VOP3", &[("VDST", 1), ("SRC0", V + 1), ("SRC1", 12)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 13), ("SRC0", V + 1), ("SRC1", 128)], None),
        // 3. v_add_f16 reduction tail: high 16 bits of v2[0] must stay intact
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 14), ("SRC0", V + 2), ("SRC1", 128 + 32)], None),
        ("V_ADD_F16", "ENC_VOP2", &[("VDST", 2), ("SRC0", 14), ("VSRC1", 2)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 15), ("SRC0", V + 2), ("SRC1", 128)], None),
        // 4. 64-bit v_add_f64 reduction tail on v[4:5] -> s[16:17]
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 16), ("SRC0", V + 4), ("SRC1", 128 + 32)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 17), ("SRC0", V + 5), ("SRC1", 128 + 32)], None),
        ("V_ADD_F64", "ENC_VOP3", &[("VDST", 4), ("SRC0", 16), ("SRC1", V + 4)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 16), ("SRC0", V + 4), ("SRC1", 128)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 17), ("SRC0", V + 5), ("SRC1", 128)], None),
        // 5. Direct (lane 5, lane 37) pair on v6 -> s18, s19
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 18), ("SRC0", V + 6), ("SRC1", 128 + 5)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 19), ("SRC0", V + 6), ("SRC1", 128 + 37)], None),
        // 6. Lane 0 masked off in EXEC: v_add_nc_u32 must NOT alter lane 0, so s21 stays old v7[0]
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 128)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 20), ("SRC0", V + 7), ("SRC1", 128 + 32)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 20), ("VSRC1", 7)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 21), ("SRC0", V + 7), ("SRC1", 128)], None),
    ]);
    if runner::split_wave64() {
        let t = translate(&code, &runner::options(Mode::Kernel)).unwrap();
        assert_eq!(t.hlsl.matches("= ucl_x_rla_uniform(").count(), 0, "all 6 patterns folded:\n{}", t.hlsl);
    }
    let mut st = KernelState::default();
    let d0 = 123456.75f64.to_bits();
    let d32 = 876543.125f64.to_bits();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = match l { 0 => 500, 32 => 123, _ => 999 };
        r[1] = match l { 0 => 1.5f32.to_bits(), 32 => 2.25f32.to_bits(), _ => 0 };
        // f16: 1.5 (0x3E00) + 2.5 (0x4100) = 4.0 (0x4400); high 16 bits = 0xCAFE on lane 0
        r[2] = match l { 0 => 0xCAFE_3E00, 32 => 0xBEEF_4100, _ => 0 };
        let db = match l { 0 => d0, 32 => d32, _ => 0 };
        r[4] = db as u32;
        r[5] = (db >> 32) as u32;
        r[6] = 0x6000 + l as u32;
        r[7] = match l { 0 => 0x1111, 32 => 0x2222, _ => 0 };
    }
    let r = runner::run_code(&code, &st, &[]).unwrap();
    assert_eq!(r.sgpr[10], 123, "v_min_u32 s_tmp = v0[32]");
    assert_eq!(r.sgpr[11], 123, "v_min_u32 s_out = min(500, 123)");
    assert_eq!(r.vgpr[0][0], 123, "v0[0] updated in VGPR too");
    assert_eq!(r.sgpr[13], 3.75f32.to_bits(), "v_add_f32 reduction");
    assert_eq!(r.sgpr[15], 0xCAFE_4400, "v_add_f16 reduction preserves high 16 bits");
    let got_d = (r.sgpr[16] as u64) | ((r.sgpr[17] as u64) << 32);
    assert_eq!(got_d, (123456.75f64 + 876543.125f64).to_bits(), "v_add_f64 64-bit reduction");
    assert_eq!(r.sgpr[18], 0x6005, "direct pair lane 5");
    assert_eq!(r.sgpr[19], 0x6025, "direct pair lane 37");
    assert_eq!(r.sgpr[20], 0x2222, "inactive-lane-0 s_tmp still reads lane 32");
    assert_eq!(r.sgpr[21], 0x1111, "inactive-lane-0 s_out keeps unmodified old v7[0]");
}

/// Masks that are read whole after a write `x64_masks` must not take for an overwrite (an
/// SDWA compare into its SDST, `s_bitset1`, `s_movreld`) or through a read the operand
/// tables do not show (`s_movrels`, an SMEM register offset, an SDWA scalar src1): each is
/// still exchanged, and both halves end with the same SGPRs (the runner checks) and the
/// whole-wave values. A mask that goes nowhere is not exchanged.
#[test]
fn gpu_split_wave64_masks_read_whole_after_partial_writes() {
    if !gpu_ready() {
        return;
    }
    type Inst = (&'static str, &'static str, &'static [(&'static str, u64)], Option<u32>);
    // vcc / s[20:21] = lanes 0..39, or lane 2 only (low word 4)
    let cmp_vcc: Inst = ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 0)], Some(40));
    let cmp_s20: Inst = ("V_CMP_GT_U32", "ENC_VOP3", &[("VDST", 20), ("SRC0", 255), ("SRC1", V)], Some(40));
    let lane2_s20: Inst = ("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 20), ("SRC0", V), ("SRC1", 130)], None);
    let s20_dead: Inst = ("S_MOV_B64", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 128)], None);
    let cases: Vec<(&str, Vec<Inst>)> = vec![
        (
            "SDWA compare into s[22:23]",
            vec![
                cmp_vcc,
                ("V_CMP_EQ_U32", "VOPC_VOP_SDWA_SDST_ENC", &[("SRC0", 0xF9), ("VSRC0", 0), ("VSRC1", 0), ("SRC0_SEL", 6), ("SRC1_SEL", 6), ("SD", 1), ("SDST", 22)], None),
                ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 106)], None),
            ],
        ),
        ("s_bitset1_b64", vec![cmp_s20, ("S_BITSET1_B64", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 191)], None), ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 20)], None)]),
        (
            "s_movrels_b64 from VCC",
            vec![
                cmp_vcc,
                ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 134)], None), // m0 = 6
                ("S_MOVRELS_B64", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 100)], None), // s[0:1] = s[106:107]
                ("S_MOV_B64", "ENC_SOP1", &[("SDST", 106), ("SSRC0", 128)], None),
                ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 0)], None),
            ],
        ),
        (
            "s_movreld_b64 past the mask",
            vec![
                cmp_s20,
                ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 132)], None), // m0 = 4
                ("S_MOVRELD_B64", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 2)], None), // s[24:25] = s[2:3]
                ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 20)], None),
            ],
        ),
        ("SMEM register offset", vec![lane2_s20, ("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 0), ("SBASE", 4), ("OFFSET", 0), ("SOFFSET", 20)], None), s20_dead]),
        (
            "SDWA scalar src1",
            vec![
                lane2_s20,
                ("V_ADD_NC_U32", "VOP2_VOP_SDWA", &[("VDST", 9), ("SRC0", 0xF9), ("VSRC0", 0), ("VSRC1", 20), ("S1", 1), ("SRC0_SEL", 6), ("SRC1_SEL", 6), ("DST_SEL", 6)], None),
                s20_dead,
            ],
        ),
    ];
    let mem = [11u32, 22, 33, 44];
    for (what, list) in cases {
        let code = prog(&list);
        if runner::split_wave64() {
            let t = translate(&code, &runner::options(Mode::Kernel)).unwrap();
            assert!(t.hlsl.contains("= ucl_x_ballot(and("), "{what}: the mask is exchanged");
        }
        let mut st = KernelState::default();
        for (l, r) in st.vgpr.iter_mut().enumerate() {
            r[0] = l as u32;
        }
        st.sgpr[2] = 0x1234;
        let r = runner::run_code(&code, &st, &mem).unwrap_or_else(|e| panic!("{what}: {e}"));
        match what {
            "SDWA compare into s[22:23]" => {
                assert_eq!(r.sgpr[0], 40, "{what}");
                assert_eq!((r.sgpr[22], r.sgpr[23]), (!0, !0), "{what}");
            }
            "s_bitset1_b64" => assert_eq!(r.sgpr[0], 41, "{what}"),
            "s_movrels_b64 from VCC" => assert_eq!(r.sgpr[0], 40, "{what}"),
            "s_movreld_b64 past the mask" => {
                assert_eq!(r.sgpr[0], 40, "{what}");
                assert_eq!(r.sgpr[24], 0x1234, "{what}");
            }
            "SMEM register offset" => assert_eq!(r.sgpr[0], mem[1], "{what}"),
            _ => {
                for l in 0..64u32 {
                    assert_eq!(r.vgpr[l as usize][9], l + 4, "{what}: lane {l}");
                }
            }
        }
    }
    if runner::split_wave64() {
        // v_cmp into NULL: nothing to exchange
        let code = prog(&[("V_CMP_GT_U32", "ENC_VOP3", &[("VDST", 125), ("SRC0", V), ("SRC1", V + 1)], None)]);
        let t = translate(&code, &runner::options(Mode::Kernel)).unwrap();
        assert_eq!(t.hlsl.matches("= ucl_x_ballot(and(").count(), 0);
        assert_eq!(t.hlsl.matches("= ucl_x_ballot_local(and(").count(), 1);
    }
}

/// Four wave64s per group whose waves loop a different number of times (the counter-paired
/// form on 32-lane GPUs): each iteration a mask read lane by lane (`v_cndmask`) that only the
/// odd waves also read whole (`s_bcnt1`, on their own path), and a 64-bit carry chain (not
/// exchanged). The exchanged and the local masks interleave without the halves losing step.
#[test]
fn gpu_split_wave64_local_and_exchanged_masks_in_diverging_waves() {
    if !gpu_ready() {
        return;
    }
    use super::super::{dxc, CsInterface};
    let p = prog(&[
        // v0 = thread index in the group, v1 = wave, v2 = lane (as gpu_split_wave64_waves_diverge)
        ("V_MAD_U32_U24", "ENC_VOP3", &[("VDST", 20), ("SRC0", V + 1), ("SRC1", 1), ("SRC2", V)], None),
        ("V_MAD_U32_U24", "ENC_VOP3", &[("VDST", 0), ("SRC0", V + 2), ("SRC1", 2), ("SRC2", V + 20)], None),
        ("V_LSHRREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 134), ("VSRC1", 0)], None),
        ("V_AND_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 255), ("VSRC1", 0)], Some(63)),
        ("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", V + 1)], None),
        ("S_AND_B32", "ENC_SOP2", &[("SDST", 17), ("SSRC0", 10), ("SSRC1", 129)], None), // odd wave
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 129)], None),
        ("S_LSHL_B32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 129)], None), // n = 2 (w + 1)
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 11), ("SSRC0", 128)], None), // sum (odd waves)
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 128)], None), // i
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 128)], None), // per-lane count
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 255), ("VSRC1", 2)], Some(0x9E37_79B9)),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)], None),
        // loop: k = 5 i + 3
        ("S_MUL_I32", "ENC_SOP2", &[("SDST", 13), ("SSRC0", 12), ("SSRC1", 133)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 13), ("SSRC0", 13), ("SSRC1", 131)], None),
        ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 13), ("VSRC1", 2)], None), // vcc = lanes < k
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 129), ("VSRC1", 4)], None),
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", V + 4), ("VSRC1", 5)], None), // count += lane < k
        ("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 17), ("SSRC1", 128)], None),
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 2)], None), // even waves: skip
        ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 106)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 11), ("SSRC0", 11), ("SSRC1", 14)], None),
        // v[8:9] += 0x9E3779B9 + lane, through s[20:21]
        ("V_ADD_CO_U32", "VOP3_SDST_ENC", &[("VDST", 8), ("SDST", 20), ("SRC0", V + 8), ("SRC1", V + 6)], None),
        ("V_ADD_CO_CI_U32", "VOP3_SDST_ENC", &[("VDST", 9), ("SDST", 20), ("SRC0", V + 9), ("SRC1", 128), ("SRC2", 20)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 12), ("SSRC0", 12), ("SSRC1", 129)], None),
        ("S_CMP_LG_U32", "ENC_SOPC", &[("SSRC0", 12), ("SSRC1", 10)], None),
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0xFFF0)], None), // → loop
        // out[group · 256 + thread] = (count, sum, v8, v9)
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 24), ("SRC0", V + 4)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 25), ("SRC0", 11)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 26), ("SRC0", V + 8)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 27), ("SRC0", V + 9)], None),
        ("S_LSHL_B32", "ENC_SOP2", &[("SDST", 16), ("SSRC0", 4), ("SSRC1", 136)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 30), ("SRC0", 16), ("VSRC1", 0)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 30), ("SRC0", 132), ("VSRC1", 30)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 30), ("SRC0", 0), ("VSRC1", 30)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 31), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORDX4", "ENC_FLAT_GLBL", &[("ADDR", 30), ("DATA", 24), ("SADDR", 0x7D)], None),
    ]);
    for dims in [[256u32, 1, 1], [8, 8, 4]] {
        let threads = dims.iter().product::<u32>();
        let cs = CsInterface { threads: dims, user_sgprs: 4, tgid: [true, false, false], tg_size: false, tid_components: 3, lds_bytes: None };
        let opt = on_gpu(Options { mode: Mode::Compute(cs), wave64: true, ..Default::default() });
        let t = translate(&p, &opt).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        if runner::split_wave64() {
            assert_eq!(t.hlsl.matches("= ucl_x_ballot(and(").count(), 1, "the v_cmp: read whole by the odd waves");
            assert_eq!(t.hlsl.matches("= ucl_x_ballot_local(and(").count(), 2, "the carries");
        }
        let remap = if direct_enabled(&opt) { None } else { t.dispatch_remap };
        let dxil = direct_or(&p, &opt, dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}")));
        let base = 0x100usize;
        let mut io = vec![0u32; 128];
        io[0] = base as u32;
        io[1] = dims[0];
        io[2] = dims[0] * dims[1];
        let groups = 3usize;
        let out = runner::dispatch_remapped(&dxil, [groups as u32, 1, 1], remap, &io, &vec![0u32; (base + groups * 256 * 16) / 4]).unwrap();
        for g in 0..groups {
            for tid in 0..threads as usize {
                let (w, l) = (tid / 64, (tid % 64) as u32);
                let n = 2 * (w as u32 + 1);
                let count = (0..n).filter(|i| 5 * i + 3 > l).count() as u32;
                let sum = if w % 2 == 1 { (0..n).map(|i| (5 * i + 3).min(64)).sum() } else { 0 };
                let acc = n as u64 * (0x9E37_79B9u64 + l as u64);
                let at = (base + (g * 256 + tid) * 16) / 4;
                let what = format!("{dims:?}, group {g} thread {tid} (wave {w}, lane {l})");
                assert_eq!(out[at], count, "{what}: per-lane count");
                assert_eq!(out[at + 1], sum, "{what}: s_bcnt1 sum");
                assert_eq!((out[at + 2], out[at + 3]), (acc as u32, (acc >> 32) as u32), "{what}: 64-bit carry chain");
            }
        }
    }
}

/// A group of four wave64s whose waves take different paths: each loops 2 · (wave + 1)
/// times through a ballot, s_bcnt1 and a readlane, then exchanges lanes across its halves
/// with ds_bpermute. Split (32-lane GPUs) this is the counter-paired form – a group barrier
/// per exchange would deadlock or mix the waves up. 3-D groups too: NVIDIA does not form its
/// waves from consecutive thread indices there (8 × 8 × 4), the console does.
#[test]
fn gpu_split_wave64_waves_diverge() {
    if !gpu_ready() {
        return;
    }
    use super::super::{dxc, CsInterface};
    let p = prog(&[
        // v0 = thread index in the group: v0 + v1 · s1 + v2 · s2 (s1 = x, s2 = x · y)
        ("V_MAD_U32_U24", "ENC_VOP3", &[("VDST", 20), ("SRC0", V + 1), ("SRC1", 1), ("SRC2", V)], None),
        ("V_MAD_U32_U24", "ENC_VOP3", &[("VDST", 0), ("SRC0", V + 2), ("SRC1", 2), ("SRC2", V + 20)], None),
        ("V_LSHRREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 134), ("VSRC1", 0)], None), // wave
        ("V_AND_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 255), ("VSRC1", 0)], Some(63)), // lane
        ("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", V + 1)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 129)], None),
        ("S_LSHL_B32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 129)], None), // n = 2 (w + 1)
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 11), ("SSRC0", 128)], None), // sum
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 128)], None), // i
        // loop: k = 5 i + 3; sum += popcount(lanes < k) + v0 of lane k
        ("S_MUL_I32", "ENC_SOP2", &[("SDST", 13), ("SSRC0", 12), ("SSRC1", 133)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 13), ("SSRC0", 13), ("SSRC1", 131)], None),
        ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 13), ("VSRC1", 2)], None),
        ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 106)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 11), ("SSRC0", 11), ("SSRC1", 14)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 15), ("SRC0", V), ("SRC1", 13)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 11), ("SSRC0", 11), ("SSRC1", 15)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 12), ("SSRC0", 12), ("SSRC1", 129)], None),
        ("S_CMP_LG_U32", "ENC_SOPC", &[("SSRC0", 12), ("SSRC1", 10)], None),
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0xFFF5)], None), // → loop
        ("V_XOR_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 255), ("VSRC1", 2)], Some(33)),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 130), ("VSRC1", 3)], None),
        ("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 6), ("ADDR", 3), ("DATA0", 0)], None), // v0 of lane ^ 33
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 11)], None),
        ("S_LSHL_B32", "ENC_SOP2", &[("SDST", 16), ("SSRC0", 4), ("SSRC1", 136)], None), // group · 256
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 16), ("VSRC1", 0)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 131), ("VSRC1", 7)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 0), ("VSRC1", 7)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORDX2", "ENC_FLAT_GLBL", &[("ADDR", 7), ("DATA", 5), ("SADDR", 0x7D)], None),
    ]);
    for dims in [[256u32, 1, 1], [64, 1, 1], [8, 8, 4], [16, 4, 1]] {
        let threads = dims.iter().product::<u32>();
        let cs = CsInterface { threads: dims, user_sgprs: 4, tgid: [true, false, false], tg_size: false, tid_components: 3, lds_bytes: None };
        let opt = on_gpu(Options { mode: Mode::Compute(cs), wave64: true, ..Default::default() });
        let t = translate(&p, &opt).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        if runner::split_wave64() {
            let hw_threads = if t.dispatch_remap.is_some() { 64 } else { threads };
            let spin = super::super::emit::x64_spin_for(hw_threads, std::env::var("UCL_WAVE64_SPIN").ok().as_deref());
            assert!(t.hlsl.contains("[WaveSize(32)]") && t.hlsl.contains(&format!("#define UCL_X_SPIN {}\n", spin as u8)), "{dims:?}");
        }
        let remap = if direct_enabled(&opt) { None } else { t.dispatch_remap };
        let dxil = direct_or(&p, &opt, dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}")));
        let base = 0x100usize;
        let mut io = vec![0u32; 128];
        io[0] = base as u32;
        io[1] = dims[0];
        io[2] = dims[0] * dims[1];
        let groups = 3usize;
        let out = runner::dispatch_remapped(&dxil, [groups as u32, 1, 1], remap, &io, &vec![0u32; (base + groups * 256 * 8) / 4]).unwrap();
        for g in 0..groups {
            for tid in 0..threads as usize {
                let (w, l) = (tid / 64, tid % 64);
                let want: u32 = (0..2 * (w + 1)).map(|i| (5 * i + 3).min(64) as u32 + (w * 64 + 5 * i + 3) as u32).sum();
                let at = (base + (g * 256 + tid) * 8) / 4;
                assert_eq!(out[at], want, "{dims:?}, group {g} thread {tid}: loop of wave {w}");
                assert_eq!(out[at + 1], (w * 64 + (l ^ 33)) as u32, "{dims:?}, group {g} thread {tid}: ds_bpermute");
            }
        }
    }
}

/// LDS written by the upper half and read by lane 0 with nothing between that makes the halves
/// meet: the console's wave runs both for all 64 lanes in order, so lane 0 sees the writes. The
/// upper half writes only after a chain of dependent global loads its lanes alone make, so in
/// the split form (32-lane GPUs) the lower half reaches the read first unless the read waits
/// for it (`ucl_x_lw`). A plain store and an atomic or; then the other order: every lane reads
/// (the upper half late) and lane 0 overwrites what they read, which the lower half must not do
/// before the upper half has read. Groups of one console wave (the group barrier's meet) and
/// of several (the counters').
#[test]
fn gpu_split_wave64_lds_write_then_read_across_halves() {
    if !gpu_ready() {
        return;
    }
    use super::super::{dxc, CsInterface};
    const LOADS: usize = 16;
    const MARKER: u32 = 0x600D;
    // s0 = output base, s1 = the load chain's first address, s2 = MARKER - 1, s3 =
    // log2(threads), s4 = MARKER, s5 = group id; v0 = thread index in the group
    let mut list: Vec<(&str, &str, Vec<(&str, u64)>, Option<u32>)> = vec![
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 5), ("SRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 6), ("SRC0", 128)], None),
        ("V_AND_B32", "ENC_VOP2", vec![("VDST", 2), ("SRC0", 128 + 31), ("VSRC1", 0)], None), // lane & 31
        ("V_LSHRREV_B32", "ENC_VOP2", vec![("VDST", 1), ("SRC0", 134), ("VSRC1", 0)], None), // console wave
        ("V_LSHLREV_B32", "ENC_VOP2", vec![("VDST", 1), ("SRC0", 130), ("VSRC1", 1)], None), // its LDS dword
        // lane 0 clears the wave's two dwords (at v1 and v1 + 256)
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 129)], None),
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 127), ("SSRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 3), ("SRC0", 128)], None),
        ("DS_WRITE2_B32", "ENC_DS", vec![("ADDR", 1), ("DATA0", 3), ("DATA1", 3), ("OFFSET0", 0), ("OFFSET1", 64)], None),
        // a mask read whole: the halves meet (after the clear, before the writes below)
        ("S_MOV_B64", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 193)], None),
        ("V_CMP_GT_U32", "ENC_VOPC", vec![("SRC0", 255), ("VSRC1", 0)], Some(40)),
        ("S_BCNT1_I32_B64", "ENC_SOP1", vec![("SDST", 20), ("SSRC0", 106)], None),
        // lanes 32..63: the load chain, then lds[v1] = MARKER, lds[v1 + 256] |= 1 << (lane - 32)
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 128)], None),
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 127), ("SSRC0", 193)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 10), ("SRC0", 1)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 11), ("SRC0", 128)], None),
    ];
    for _ in 0..LOADS {
        list.push(("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", vec![("VDST", 10), ("ADDR", 10), ("SADDR", 0x7D)], None));
    }
    list.extend([
        ("DS_WRITE_B32", "ENC_DS", vec![("ADDR", 1), ("DATA0", 10)], None),
        ("V_SUBREV_NC_U32", "ENC_VOP2", vec![("VDST", 12), ("SRC0", 2), ("VSRC1", 10)], None), // v10 - s2 = 1
        ("V_LSHLREV_B32", "ENC_VOP2", vec![("VDST", 12), ("SRC0", V + 2), ("VSRC1", 12)], None),
        ("DS_OR_B32", "ENC_DS", vec![("ADDR", 1), ("DATA0", 12), ("OFFSET0", 0), ("OFFSET1", 1)], None),
        // lane 0 reads both, no exchange since the writes
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 129)], None),
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 127), ("SSRC0", 128)], None),
        ("DS_READ2_B32", "ENC_DS", vec![("VDST", 5), ("ADDR", 1), ("OFFSET0", 0), ("OFFSET1", 64)], None),
        // read, then write: every lane reads lds[v1] (MARKER), the upper half only after a
        // second load chain (its address depends on it); then lane 0 clears it with nothing
        // between – the console's lanes all read before the clear
        ("S_MOV_B64", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 193)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 14), ("SRC0", 4)], None), // MARKER
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 128)], None),
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 127), ("SSRC0", 193)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 14), ("SRC0", 1)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 15), ("SRC0", 128)], None),
    ]);
    for _ in 0..LOADS {
        list.push(("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", vec![("VDST", 14), ("ADDR", 14), ("SADDR", 0x7D)], None));
    }
    list.extend([
        ("S_MOV_B64", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 193)], None),
        ("V_SUBREV_NC_U32", "ENC_VOP2", vec![("VDST", 15), ("SRC0", 4), ("VSRC1", 14)], None), // 0
        ("V_ADD_NC_U32", "ENC_VOP2", vec![("VDST", 15), ("SRC0", V + 1), ("VSRC1", 15)], None), // v1
        ("DS_READ_B32", "ENC_DS", vec![("VDST", 7), ("ADDR", 15)], None),
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 129)], None),
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 127), ("SSRC0", 128)], None),
        ("DS_WRITE_B32", "ENC_DS", vec![("ADDR", 1), ("DATA0", 3)], None),
        // out[group · threads + thread] = (v5, v6, v7, 0)
        ("S_MOV_B64", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 193)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 8), ("SRC0", 128)], None),
        ("S_LSHL_B32", "ENC_SOP2", vec![("SDST", 16), ("SSRC0", 5), ("SSRC1", 3)], None), // s3 = log2(threads)
        ("V_ADD_NC_U32", "ENC_VOP2", vec![("VDST", 20), ("SRC0", 16), ("VSRC1", 0)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", vec![("VDST", 20), ("SRC0", 132), ("VSRC1", 20)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", vec![("VDST", 20), ("SRC0", 0), ("VSRC1", 20)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 21), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORDX4", "ENC_FLAT_GLBL", vec![("ADDR", 20), ("DATA", 5), ("SADDR", 0x7D)], None),
    ]);
    let refs: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = list.iter().map(|(n, e, f, l)| (*n, *e, &f[..], *l)).collect();
    let p = prog(&refs);
    let chain = 0x40u32;
    let base = 0x1000usize;
    let groups = 64usize;
    for threads in [64u32, 128, 256] {
        let cs = CsInterface { threads: [threads, 1, 1], user_sgprs: 5, tgid: [true, false, false], tg_size: false, tid_components: 1, lds_bytes: None };
        let opt = on_gpu(Options { mode: Mode::Compute(cs), wave64: true, ..Default::default() });
        let t = translate(&p, &opt).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        if runner::split_wave64() {
            // every LDS instruction tests the bits (2 writes, the or, 2 reads, the clear)
            assert_eq!(t.hlsl.matches(") != 0u) ucl_x_meet();").count(), 6, "{threads} threads");
        }
        let dxil = direct_or(&p, &opt, dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}")));
        let mut io = vec![0u32; 128];
        io[..5].copy_from_slice(&[base as u32, chain, MARKER - 1, threads.trailing_zeros(), MARKER]);
        let mut mem = vec![0u32; (base + groups * threads as usize * 16) / 4];
        // mem[chain + 4k] = chain + 4 (k + 1), the last one MARKER
        for k in 0..LOADS {
            mem[chain as usize / 4 + k] = if k + 1 == LOADS { MARKER } else { chain + 4 * (k as u32 + 1) };
        }
        let out = runner::dispatch(&dxil, [groups as u32, 1, 1], &io, &mem).unwrap();
        for g in 0..groups {
            for tid in 0..threads as usize {
                let at = (base + (g * threads as usize + tid) * 16) / 4;
                let want = if tid % 64 == 0 { (MARKER, u32::MAX) } else { (0, 0) };
                assert_eq!((out[at], out[at + 1]), want, "{threads} threads, group {g} thread {tid}: the upper half's store and or");
                assert_eq!(out[at + 2], MARKER, "{threads} threads, group {g} thread {tid}: read before lane 0's clear");
            }
        }
    }
}

/// Groups of one console wave (64 threads or fewer), which meet at a group barrier when split
/// (`x64_spin_for`): an exchange, then odd groups end early (`s_endpgm` on a scalar branch),
/// even ones exchange once more and store. Neither half may be left waiting at the barrier
/// (that would hang the dispatch), and partial groups (40, 48 threads) meet like full ones.
#[test]
fn gpu_split_wave64_one_wave_groups_end_early() {
    if !gpu_ready() {
        return;
    }
    use super::super::{dxc, CsInterface};
    // s0 = output base, s2 = group id
    let p = prog(&[
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 255), ("VSRC1", 0)], Some(1000)), // v1 = 1000 + thread
        ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 0)], Some(40)), // vcc = threads 0..39
        ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 106)], None),
        ("S_AND_B32", "ENC_SOP2", &[("SDST", 21), ("SSRC0", 2), ("SSRC1", 129)], None), // scc = odd group
        ("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 1)], None),
        ("S_ENDPGM", "ENC_SOPP", &[], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 21), ("SRC0", V + 1), ("SRC1", 165)], None), // lane 37 (upper half)
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 20)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 21), ("VSRC1", 4)], None),
        ("S_LSHL_B32", "ENC_SOP2", &[("SDST", 16), ("SSRC0", 2), ("SSRC1", 134)], None), // group · 64
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 16), ("VSRC1", 0)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 130), ("VSRC1", 7)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 0), ("VSRC1", 7)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 7), ("DATA", 4), ("SADDR", 0x7D)], None),
    ]);
    for threads in [64u32, 48, 40] {
        let cs = CsInterface { threads: [threads, 1, 1], user_sgprs: 2, tgid: [true, false, false], tg_size: false, tid_components: 1, lds_bytes: None };
        let opt = on_gpu(Options { mode: Mode::Compute(cs), wave64: true, ..Default::default() });
        let t = translate(&p, &opt).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        if runner::split_wave64() {
            let spin = super::super::emit::x64_spin_for(threads, std::env::var("UCL_WAVE64_SPIN").ok().as_deref());
            assert!(t.hlsl.contains(&format!("#define UCL_X_SPIN {}\n", spin as u8)), "{threads}");
        }
        let dxil = direct_or(&p, &opt, dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}")));
        let base = 0x100usize;
        let groups = 64usize;
        let mut io = vec![0u32; 128];
        io[0] = base as u32;
        let out = runner::dispatch(&dxil, [groups as u32, 1, 1], &io, &vec![0u32; (base + groups * 64 * 4) / 4]).unwrap();
        for g in 0..groups {
            for tid in 0..64usize {
                let want = if g % 2 == 1 || tid >= threads as usize { 0 } else { 40 + 1037 };
                assert_eq!(out[(base + (g * 64 + tid) * 4) / 4], want, "{threads} threads, group {g} thread {tid}");
            }
        }
    }
}

/// A console wave64 runs an instruction in all 64 lanes before the next one. Each half writes
/// a word per lane, the other half reads it, then the writer overwrites it, with constant EXEC
/// masks so nothing else makes the split wave32 halves meet between the six accesses.
fn lds_order_program() -> Vec<u8> {
    prog(&[
        ("S_LSHL_B32", "ENC_SOP2", &[("SDST", 5), ("SSRC0", 4), ("SSRC1", 1)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 5), ("VSRC1", 0)], None),
        ("V_OR_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 255), ("VSRC1", 10)], Some(0x1000_0000)),
        ("V_OR_B32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 255), ("VSRC1", 10)], Some(0x2000_0000)),
        ("V_OR_B32", "ENC_VOP2", &[("VDST", 8), ("SRC0", 255), ("VSRC1", 10)], Some(0x3000_0000)),
        ("V_OR_B32", "ENC_VOP2", &[("VDST", 9), ("SRC0", 255), ("VSRC1", 10)], Some(0x4000_0000)),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 0)], None),
        ("V_XOR_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 160), ("VSRC1", 0)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 130), ("VSRC1", 2)], None),
        // lanes 32..63: a[own] = 1 << 28 | n
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 128)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 127), ("SSRC0", 193)], None),
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 6)], None),
        // lanes 0..31: v4 = a[other], b[own] = 2 << 28 | n
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 193)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 127), ("SSRC0", 128)], None),
        ("DS_READ_B32", "ENC_DS", &[("VDST", 4), ("ADDR", 2)], None),
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 7), ("OFFSET1", 4)], None),
        // lanes 32..63: v5 = b[other], then overwrite a
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 128)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 127), ("SSRC0", 193)], None),
        ("DS_READ_B32", "ENC_DS", &[("VDST", 5), ("ADDR", 2), ("OFFSET1", 4)], None),
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 8)], None),
        // lanes 0..31: overwrite b after the other half read it
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 193)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 127), ("SSRC0", 128)], None),
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 9), ("OFFSET1", 4)], None),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 193)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 12), ("SRC0", 131), ("VSRC1", 10)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 12), ("SRC0", 0), ("VSRC1", 12)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORDX2", "ENC_FLAT_GLBL", &[("ADDR", 12), ("DATA", 4), ("SADDR", 0x7D)], None),
    ])
}

fn lds_order_cs(threads: u32) -> super::super::CsInterface {
    super::super::CsInterface { threads: [threads, 1, 1], user_sgprs: 4, tgid: [true, false, false], tg_size: false, tid_components: 1, lds_bytes: None }
}

#[test]
fn split_wave64_meets_before_each_lds_access() {
    let meets = |code: &[u8], wave64: bool, split_wave64: bool| {
        let t = translate(code, &Options { mode: Mode::Compute(lds_order_cs(64)), wave64, split_wave64, ..Default::default() }).unwrap();
        (t.hlsl.matches("ucl_x_meet();").count(), t.complete())
    };
    let p = lds_order_program();
    assert_eq!(meets(&p, true, true), (6, true));
    assert_eq!(meets(&p, true, false), (0, true), "native wave64");
    assert_eq!(meets(&p, false, true), (0, true), "a wave32 program");
    let gds = prog(&[("DS_READ_ADDTID_B32", "ENC_DS", &[("VDST", 3), ("GDS", 1)], None)]);
    assert_eq!(meets(&gds, true, true), (0, false), "GDS: not translated");
}

#[test]
fn gpu_split_wave64_lds_follows_instruction_order() {
    if !gpu_ready() {
        return;
    }
    let p = lds_order_program();
    for threads in [64usize, 256] {
        let t = translate(&p, &on_gpu(Options { mode: Mode::Compute(lds_order_cs(threads as u32)), wave64: true, ..Default::default() })).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        if runner::split_wave64() {
            assert!(t.hlsl.contains("[WaveSize(32)]"));
        }
        let dxil = super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        let (groups, base) = (1024usize, 0x100usize);
        let mut io = vec![0u32; 128];
        io[0] = base as u32;
        io[1] = threads.trailing_zeros();
        let out = runner::dispatch(&dxil, [groups as u32, 1, 1], &io, &vec![0u32; (base + groups * threads * 8) / 4]).unwrap();
        let mut wrong = Vec::new();
        for n in 0..groups * threads {
            let (at, lane, other) = ((base + n * 8) / 4, n % 64, (n ^ 32) as u32);
            let want = if lane < 32 { [0x1000_0000 | other, 0] } else { [0, 0x2000_0000 | other] };
            if out[at..at + 2] != want {
                wrong.push(format!("group {} thread {}: read {:x?}, not {want:x?}", n / threads, n % threads, &out[at..at + 2]));
            }
        }
        assert!(wrong.is_empty(), "{threads} threads per group: {} of {} threads read LDS out of instruction order: {}", wrong.len(), groups * threads, wrong[..wrong.len().min(4)].join("; "));
    }
}

type LdsInst = (&'static str, &'static str, &'static [(&'static str, u64)], Option<u32>);
const LDS_W: LdsInst = ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 6)], None);
const LDS_R: LdsInst = ("DS_READ_B32", "ENC_DS", &[("VDST", 4), ("ADDR", 2)], None);
const LANE_X: LdsInst = ("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", V + 3)], None);

fn lds_read_run_program(exchange: bool) -> Vec<u8> {
    let head: [LdsInst; 11] = [
        ("S_LSHL_B32", "ENC_SOP2", &[("SDST", 5), ("SSRC0", 4), ("SSRC1", 1)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 5), ("VSRC1", 0)], None),
        ("V_OR_B32", "ENC_VOP2", &[("VDST", 12), ("SRC0", 255), ("VSRC1", 10)], Some(0x1000_0000)),
        ("V_OR_B32", "ENC_VOP2", &[("VDST", 13), ("SRC0", 255), ("VSRC1", 10)], Some(0x2000_0000)),
        ("V_OR_B32", "ENC_VOP2", &[("VDST", 14), ("SRC0", 255), ("VSRC1", 10)], Some(0x3000_0000)),
        ("V_OR_B32", "ENC_VOP2", &[("VDST", 15), ("SRC0", 255), ("VSRC1", 10)], Some(0x4000_0000)),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 0)], None),
        ("V_XOR_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 160), ("VSRC1", 0)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 130), ("VSRC1", 2)], None),
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 12)], None),
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 13), ("OFFSET1", 4)], None),
    ];
    let reads: [LdsInst; 4] = [
        ("DS_READ_B32", "ENC_DS", &[("VDST", 4), ("ADDR", 2)], None),
        ("DS_READ_B32", "ENC_DS", &[("VDST", 5), ("ADDR", 2), ("OFFSET1", 4)], None),
        ("DS_READ_B32", "ENC_DS", &[("VDST", 6), ("ADDR", 2)], None),
        ("DS_READ_B32", "ENC_DS", &[("VDST", 7), ("ADDR", 2), ("OFFSET1", 4)], None),
    ];
    let tail: [LdsInst; 5] = [
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 14)], None),
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 15), ("OFFSET1", 4)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 16), ("SRC0", 132), ("VSRC1", 10)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 16), ("SRC0", 0), ("VSRC1", 16)], None),
        ("GLOBAL_STORE_DWORDX4", "ENC_FLAT_GLBL", &[("ADDR", 16), ("DATA", 4), ("SADDR", 0x7D)], None),
    ];
    let x = exchange.then_some(LANE_X);
    prog(&head.into_iter().chain(x).chain(reads).chain(x).chain(tail).collect::<Vec<_>>())
}

fn x64_lds_meets(code: &[u8]) -> (usize, String) {
    let t = translate(code, &Options { mode: Mode::Compute(lds_order_cs(64)), wave64: true, split_wave64: true, ..Default::default() }).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    (t.hlsl.matches("ucl_x_meet();").count(), t.hlsl)
}

/// The split form's LDS order is kept at run time (`ucl_x_lw`, `emit::x64_lds_order`): each LDS
/// access of a program that writes LDS has its one conditional meet, which runs only when the
/// other half may have made a conflicting access since the halves last met (every meet, also an
/// exchange's, clears the bits); a program without LDS writes has none.
#[test]
fn split_wave64_meets_once_per_read_run() {
    let meets = |l: &[LdsInst]| x64_lds_meets(&prog(l)).0;
    let (w, r, x) = (LDS_W, LDS_R, LANE_X);
    let br: LdsInst = ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0)], None);
    assert_eq!(x64_lds_meets(&lds_read_run_program(false)).0, 8, "two writes, four reads, two writes");
    assert_eq!(x64_lds_meets(&lds_read_run_program(true)).0, 8, "the same with two exchanges (they clear the bits at run time)");
    assert_eq!(meets(&[w, r, r, r, r]), 5);
    assert_eq!(meets(&[r, r, w]), 3);
    assert_eq!(meets(&[w, x, r, x, w]), 3);
    assert_eq!(meets(&[r, br, r]), 0, "no LDS write: nothing to order");
    let (_, hlsl) = x64_lds_meets(&prog(&[w, x, r]));
    let meet = &hlsl[hlsl.find("bool ucl_x_meet()").unwrap()..];
    assert!(meet.contains("ucl_x_lw = 0u;"), "every meet clears the order bits:\n{meet}");
}

#[test]
fn split_wave64_reduction_exchange_orders_the_next_lds_access() {
    let lo: LdsInst = ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 2), ("SRC1", 128 + 32)], None);
    let hi: LdsInst = ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 9), ("SRC0", V + 2), ("SRC1", 128)], None);
    let (n, hlsl) = x64_lds_meets(&prog(&[LDS_W, lo, hi, LDS_R]));
    assert_eq!(hlsl.matches("ucl_x_meet() ?").count(), 4, "one folded exchange and three prelude calls:\n{hlsl}");
    assert_eq!(hlsl.matches("= ucl_x_rla_uniform(").count(), 0, "the pair was not folded:\n{hlsl}");
    // the write's and the read's conditional meets; the folded exchange clears `ucl_x_lw`, so
    // the read's does not run
    assert_eq!(n, 2, "{hlsl}");
}

#[test]
fn split_wave64_reduction32_exchange_orders_the_next_lds_access() {
    let read_hi: LdsInst = ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 2), ("SRC1", 128 + 32)], None);
    let reduce: LdsInst = ("V_MIN_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 8), ("VSRC1", 2)], None);
    let read_lo: LdsInst = ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 12), ("SRC0", V + 2), ("SRC1", 128)], None);
    let (n, hlsl) = x64_lds_meets(&prog(&[LDS_W, read_hi, reduce, read_lo, LDS_R]));
    assert_eq!(hlsl.matches("ucl_x_meet() ?").count(), 4, "one folded exchange and three prelude calls:\n{hlsl}");
    assert_eq!(hlsl.matches("= ucl_x_rla_uniform(").count(), 0, "the 32-bit tail was not folded:\n{hlsl}");
    assert_eq!(n, 2, "the write's and the read's conditional meets:\n{hlsl}");
}

#[test]
fn split_wave64_reduction64_exchange_orders_the_next_lds_access() {
    let read_hi_lo: LdsInst = ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 2), ("SRC0", V + 2), ("SRC1", 128 + 32)], None);
    let read_hi_hi: LdsInst = ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 3), ("SRC0", V + 3), ("SRC1", 128 + 32)], None);
    let reduce: LdsInst = ("V_ADD_F64", "ENC_VOP3", &[("VDST", 2), ("SRC0", 2), ("SRC1", V + 2)], None);
    let read_lo_lo: LdsInst = ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 2), ("SRC0", V + 2), ("SRC1", 128)], None);
    let read_lo_hi: LdsInst = ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 3), ("SRC0", V + 3), ("SRC1", 128)], None);
    let (n, hlsl) = x64_lds_meets(&prog(&[LDS_W, read_hi_lo, read_hi_hi, reduce, read_lo_lo, read_lo_hi, LDS_R]));
    assert_eq!(hlsl.matches("= ucl_x_meet();").count(), 1, "the 64-bit tail did not fold to one exchange:\n{hlsl}");
    assert_eq!(hlsl.matches("= ucl_x_rla_uniform(").count(), 0, "the 64-bit tail was not folded:\n{hlsl}");
    assert_eq!(n, 3, "the write's and the read's conditional meets plus the folded 64-bit exchange:\n{hlsl}");
}

#[test]
fn split_wave64_lds_local_mask_is_no_meeting() {
    let cmp: LdsInst = ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 0)], None);
    let bcnt: LdsInst = ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 9), ("SSRC0", 106)], None);
    let (n, hlsl) = x64_lds_meets(&prog(&[LDS_W, cmp, LDS_R]));
    assert!(hlsl.contains("ucl_x_ballot_local(and("), "{hlsl}");
    assert_eq!(n, 2);
    let (n, hlsl) = x64_lds_meets(&prog(&[LDS_W, cmp, bcnt, LDS_R]));
    assert!(hlsl.contains("ucl_x_ballot(and("), "{hlsl}");
    // (the ballot's exchange clears `ucl_x_lw`: the read's meet does not run)
    assert_eq!(n, 2);
}

#[test]
fn split_wave64_lds_meets_at_loop_head() {
    let back: LdsInst = ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0xFFFD)], None);
    assert_eq!(x64_lds_meets(&prog(&[LDS_R, LDS_R, back])).0, 0, "no LDS write: nothing to order");
    // the order bits carry around the loop at run time: each access keeps its conditional meet
    assert_eq!(x64_lds_meets(&prog(&[LDS_W, LDS_R, back])).0, 2);
}

#[test]
fn gpu_split_wave64_lds_read_run_follows_instruction_order() {
    if !gpu_ready() {
        return;
    }
    for (exchange, threads) in [(false, 64usize), (false, 256), (true, 64), (true, 256)] {
        let p = lds_read_run_program(exchange);
        let t = translate(&p, &on_gpu(Options { mode: Mode::Compute(lds_order_cs(threads as u32)), wave64: true, ..Default::default() })).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        let dxil = super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        let (groups, base) = (1024usize, 0x100usize);
        let mut io = vec![0u32; 128];
        io[0] = base as u32;
        io[1] = threads.trailing_zeros();
        let out = runner::dispatch(&dxil, [groups as u32, 1, 1], &io, &vec![0u32; (base + groups * threads * 16) / 4]).unwrap();
        let mut wrong = Vec::new();
        for n in 0..groups * threads {
            let (at, o) = ((base + n * 16) / 4, (n ^ 32) as u32);
            let want = [0x1000_0000 | o, 0x2000_0000 | o, 0x1000_0000 | o, 0x2000_0000 | o];
            if out[at..at + 4] != want {
                wrong.push(format!("group {} thread {}: read {:x?}, not {want:x?}", n / threads, n % threads, &out[at..at + 4]));
            }
        }
        assert!(wrong.is_empty(), "exchange {exchange}, {threads} threads per group: {} of {} threads wrong: {}", wrong.len(), groups * threads, wrong[..wrong.len().min(4)].join("; "));
    }
}

#[test]
fn wave_local_remap_decision_and_console_ids() {
    use super::super::{CsInterface, Mode, Options};
    let store = prog(&[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 0), ("SADDR", 0x7D)], None),
    ]);
    let translate_as = |code: &[u8], threads, tgid, no_remap| {
        let cs = CsInterface { threads, user_sgprs: 2, tgid, tg_size: false, tid_components: 3, lds_bytes: None };
        translate(code, &Options { mode: Mode::Compute(cs), wave64: true, split_wave64: true, no_remap, ..Default::default() }).unwrap()
    };
    for (threads, remap, shape, group_id) in [
        ([128, 1, 1], Some((2, 0)), "numthreads(64, 1, 1)", "gid.x / 2u"),
        ([8, 16, 1], Some((2, 1)), "numthreads(8, 8, 1)", "gid.y / 2u"),
        ([256, 1, 1], Some((4, 0)), "numthreads(64, 1, 1)", "gid.x / 4u"),
    ] {
        let t = translate_as(&store, threads, [true; 3], false);
        assert_eq!(t.dispatch_remap, remap, "{threads:?}");
        assert!(t.hlsl.contains(shape) && t.hlsl.contains(group_id), "{threads:?}");
        let spin = super::super::emit::x64_spin_for(64, std::env::var("UCL_WAVE64_SPIN").ok().as_deref());
        assert!(t.hlsl.contains(&format!("#define UCL_X_SPIN {}\n", spin as u8)), "{threads:?}");
    }
    let barrier = prog(&[("S_BARRIER", "ENC_SOPP", &[], None)]);
    let lds = prog(&[("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 0)], None)]);
    for (code, threads) in [(&store[..], [8, 8, 4]), (&store[..], [96, 1, 1]), (&barrier, [128, 1, 1]), (&lds, [128, 1, 1])] {
        assert_eq!(translate_as(code, threads, [false; 3], false).dispatch_remap, None, "{threads:?}");
    }
    let fallback = translate_as(&store, [128, 1, 1], [false; 3], true);
    assert_eq!(fallback.dispatch_remap, None);
    assert!(fallback.hlsl.contains("numthreads(128, 1, 1)") && fallback.hlsl.contains("#define UCL_X_SPIN 1\n"));
}

#[test]
fn dispatch_thread_limits_seed_compute_exec_for_native_and_remapped_groups() {
    use super::super::{CsInterface, Mode, Options};
    let p = prog(&[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 0), ("SADDR", 0x7D)], None),
    ]);
    let translated = |threads, split_wave64| {
        translate(
            &p,
            &Options {
                mode: Mode::Compute(CsInterface { threads, user_sgprs: 2, tgid: [true; 3], tg_size: false, tid_components: 3, lds_bytes: None }),
                wave64: true,
                split_wave64,
                ..Default::default()
            },
        )
        .unwrap()
    };

    // one load of the three counts (`IO_THREAD_LIMIT`), each less 1, and one compare an axis:
    // no branch around the entry ballot (a split-wave rendezvous stays out of divergent flow)
    let load = format!("uint3 ucl_tl = io.Load3({}u) - 1u;", super::super::IO_THREAD_LIMIT[0] * 4);
    let native = translated([8, 8, 1], false);
    assert!(native.hlsl.contains(&load), "{}", native.hlsl);
    assert!(native.hlsl.contains("(all(ucl_gid * uint3(8u, 8u, 1u) + gtid <= ucl_tl))"));
    assert!(!native.hlsl.contains("WaveActiveAllTrue(ucl_dispatch_limited)"));

    let remapped = translated([128, 1, 1], true);
    assert_eq!(remapped.dispatch_remap, Some((2, 0)));
    assert!(remapped.hlsl.contains("uint3 ucl_cg = ucl_gid; ucl_cg.x = ucl_gid.x / 2u;"), "{}", remapped.hlsl);
    assert!(remapped.hlsl.contains("ucl_x_ballot(all(ucl_cg * uint3(128u, 1u, 1u) + gtid <= ucl_tl))"));
}

#[test]
fn hlsl_safe_barrier_prelude_uses_same_gen_cas_decrement_and_ramping_backoff() {
    use super::super::{dxc, CsInterface, Mode, Options};

    let code = prog(&[
        ("S_BARRIER", "ENC_SOPP", &[], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 129), ("VSRC1", 0)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 0x7D)], None),
    ]);
    let cs = CsInterface { threads: [128, 1, 1], tid_components: 1, ..Default::default() };
    let t = translate(
        &code,
        &Options { mode: Mode::Compute(cs), wave64: true, split_wave64: true, no_remap: true, ..Default::default() },
    )
    .unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    assert!(
        t.hlsl.contains("1u << 8")
            && t.hlsl.contains("1u << 22")
            && t.hlsl.contains("1664525u")
            && t.hlsl.contains("_t < 256u")
            && t.hlsl.contains("_at < 256u")
            && t.hlsl.contains("_tt < 256u")
            && t.hlsl.contains("((_gen << 16) | (_tnew_alive << 8) | _trem_arr)")
            && t.hlsl.contains("if (!_raced_ok && (_tcur >> 16) != _gen) _raced_ok = true;")
            && !t.hlsl.contains("InterlockedAdd(UCL_BAR_ALIVE, 0xFFFFFFFFu"),
        "HLSL ucl_s_barrier must mirror single-word packed (gen<<16)|(alive<<8)|arrived CAS protocol:\n{}",
        t.hlsl
    );
    if dxc::location().is_ok() {
        let dxil = dxc::compile(&t.hlsl, "main", "cs_6_6", &[])
            .unwrap_or_else(|e| panic!("HLSL safe barrier DXC compile failed: {e}\n{}", t.hlsl));
        if gpu_ready() && runner::wave32_supported() == Ok(true) {
            let io = vec![0u32; 128];
            let mem = vec![0u32; 128];
            let out = runner::dispatch(&dxil, [1, 1, 1], &io, &mem).unwrap();
            for (i, &v) in out.iter().enumerate() {
                assert_eq!(v, (i as u32) + 1, "HLSL safe barrier GPU dispatch lane {i}");
            }
        }
    }
}

/// What the split wave64 form costs (`cargo test --release -- --ignored bench_split_wave64
/// --nocapture`): a loop of a few VALU instructions and one mask (`v_cmp`, an exchange in the
/// split form), plus a readfirstlane (another exchange) in the second variant, as a wave32
/// program (no exchanges) and as a wave64 program – natively on a GPU with 64-lane waves,
/// split on one with 32-lane waves only. GPU time of the dispatch (timestamps), median of 9.
#[test]
#[ignore]
fn bench_split_wave64() {
    if !gpu_ready() {
        return;
    }
    use super::super::{dxc, CsInterface};
    let body = |readfirstlane: bool| {
        let mut l: Vec<(&str, &str, Vec<(&str, u64)>, Option<u32>)> = vec![
            ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 10), ("SSRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 2), ("SRC0", V)], None),
            ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 4), ("SRC0", 128)], None),
            // loop: an LCG step, a mask from it, a conditional count
            ("V_MUL_LO_U32", "ENC_VOP3", vec![("VDST", 2), ("SRC0", V + 2), ("SRC1", 255)], Some(1_103_515_245)),
            ("V_ADD_NC_U32", "ENC_VOP2", vec![("VDST", 2), ("SRC0", 255), ("VSRC1", 2)], Some(12345)),
            ("V_LSHRREV_B32", "ENC_VOP2", vec![("VDST", 3), ("SRC0", 144), ("VSRC1", 2)], None),
            ("V_CMP_GT_U32", "ENC_VOPC", vec![("SRC0", 255), ("VSRC1", 3)], Some(0x4000)),
            ("V_ADD_NC_U32", "ENC_VOP2", vec![("VDST", 5), ("SRC0", 129), ("VSRC1", 4)], None),
            ("V_CNDMASK_B32", "ENC_VOP2", vec![("VDST", 4), ("SRC0", V + 4), ("VSRC1", 5)], None),
        ];
        let mut back = 0xFFF3u64; // → the loop start: 48 bytes of loop body before the branch
        if readfirstlane {
            l.push(("V_READFIRSTLANE_B32", "ENC_VOP1", vec![("VDST", 11), ("SRC0", V + 3)], None));
            l.push(("V_ADD_NC_U32", "ENC_VOP2", vec![("VDST", 4), ("SRC0", 11), ("VSRC1", 4)], None));
            back -= 2;
        }
        l.extend([
            ("S_ADD_U32", "ENC_SOP2", vec![("SDST", 10), ("SSRC0", 10), ("SSRC1", 129)], None),
            ("S_CMP_LG_U32", "ENC_SOPC", vec![("SSRC0", 10), ("SSRC1", 1)], None),
            ("S_CBRANCH_SCC1", "ENC_SOPP", vec![("SIMM16", back)], None),
            ("V_LSHLREV_B32", "ENC_VOP2", vec![("VDST", 6), ("SRC0", 130), ("VSRC1", 0)], None),
            ("V_ADD_NC_U32", "ENC_VOP2", vec![("VDST", 6), ("SRC0", 0), ("VSRC1", 6)], None),
            ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 7), ("SRC0", 128)], None),
            ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", vec![("ADDR", 6), ("DATA", 4), ("SADDR", 0x7D)], None),
        ]);
        let refs: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = l.iter().map(|(a, b, c, d)| (*a, *b, c.as_slice(), *d)).collect();
        prog(&refs)
    };
    let iterations = 32768u32;
    println!("GPU: {} ({} lanes per wave at most)", runner::adapter().unwrap(), if runner::wave64_supported() == Ok(true) { 64 } else { 32 });
    for readfirstlane in [false, true] {
        let p = body(readfirstlane);
        for threads in [64u32, 256] {
            let mut ms = Vec::new();
            let mut exchanges = 0;
            let mut spin = false;
            for wave64 in [false, true] {
                let cs = CsInterface { threads: [threads, 1, 1], user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
                let opt = on_gpu(Options { mode: Mode::Compute(cs), wave64, ..Default::default() });
                let t = translate(&p, &opt).unwrap();
                // the loop's exchanges: masks read whole (`x64_masks`: not the v_cndmask
                // selector, unless `UCL_X64_ALL_MASKS`) and the readfirstlane
                exchanges = t.hlsl.matches("= ucl_x_ballot(and(").count() + t.hlsl.matches("ucl_x_rla_uniform(").count().saturating_sub(1);
                if wave64 {
                    spin = t.hlsl.contains("#define UCL_X_SPIN 1\n");
                }
                assert!(t.complete(), "{:?}", t.unsupported_why);
                let dxil = direct_or(&p, &opt, dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}")));
                let groups = (1u32 << 18) / threads;
                let mut io = vec![0u32; 128];
                io[0] = 0;
                io[1] = iterations;
                let mem = vec![0u32; threads as usize];
                // GPU time of each dispatch (timestamps: no pipeline creation, uploads or CPU
                // wait in it), the median of 9
                let mut t = runner::dispatch_timed(&dxil, [groups, 1, 1], &io, &mem, 9).unwrap();
                t.sort_by(f64::total_cmp);
                ms.push(t[t.len() / 2]);
            }
            // Report the emitted hardware-group form: remapping can turn a 256-thread console
            // group into four independent 64-thread groups, each using the one-wave barrier.
            let form = if runner::split_wave64() { if spin { "split, counter-paired" } else { "split, barrier" } } else { "native" };
            println!(
                "v_cmp + v_cndmask{}: {exchanges} exchange(s) / iteration, {threads} threads per group, 2^18 threads x {iterations} iterations: wave32 {:.1} ms, wave64 ({form}) {:.1} ms = {:.2}x",
                if readfirstlane { " + v_readfirstlane" } else { "" },
                ms[0],
                ms[1],
                ms[1] / ms[0]
            );
        }
    }
}

use super::*;

#[test]
fn fspx_compute_user_sgprs_from_rsrc2() {
    use crate::gpu::xbox::tests::container;

    let counts = [4u32, 8].map(|count| {
        // Two directory entries: type 0 holds the compute registers, type 6 holds the code.
        let mut part = Vec::from(*b"FSPX");
        for word in [1u32, 2, 0x74, 0, 0x30, 0x1c, 0, 6, 0x4c, 0x28, 0] {
            part.extend_from_slice(&word.to_le_bytes());
        }
        part.resize(0x74, 0);
        let header = &mut part[0x30..0x4c];
        header[0x0c..0x12].copy_from_slice(&[1, 0, 1, 0, 1, 0]); // numthreads(1, 1, 1)
        let rsrc2 = (count << 1) | 0x81; // set unrelated bits on both sides of USER_SGPR
        header[0x18..0x1c].copy_from_slice(&rsrc2.to_le_bytes());
        part[0x70..].copy_from_slice(&0xbf81_0000u32.to_le_bytes()); // s_endpgm
        let blob = container(&[(b"ACCC", &part)]);
        assert_eq!(super::super::pso::fspx(&blob).unwrap().rsrc2, rsrc2);
        super::super::pso::compute_user_sgprs(&blob)
    });
    assert_eq!(counts, [Some(4), Some(8)]);
}

/// Verifies early-exit-safe, bounded `ucl_s_barrier()` on real multi-warp compute shaders:
/// 1. All 4 hardware wave32s in `numthreads(128, 1, 1)` exchange LDS values across two back-to-back
///    `s_barrier` generations (both split-wave64 and native wave32).
/// 2. Upper console wave (`tid >= 64`) takes an early `s_endpgm` while the lower console wave
///    (`tid 0..63`, 2 hardware wave32s) executes two `s_barrier`s and exchanges LDS across its
///    surviving warps — legal on RDNA2, would permanently deadlock `bar.sync 0` on NVIDIA.
#[test]
fn gpu_safe_s_barrier_multi_warp_and_early_endpgm() {
    if !gpu_ready() {
        return;
    }
    use super::super::{dxc, CsInterface};

    // Shader 1: 4 hardware wave32s, 2 consecutive s_barrier generations exchanging across waves
    // using disjoint LDS banks (bank 0: 0..512, bank 1: 512..1024) so there is no WAR data race.
    let p_all = prog(&[
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 0)], None),           // v1 = tid * 4 (bank 0)
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 9), ("SRC0", 255), ("VSRC1", 1)], Some(512)),       // v9 = 512 + tid * 4 (bank 1)
        ("V_XOR_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 192), ("VSRC1", 0)], None),               // v2 = tid ^ 64
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 130), ("VSRC1", 2)], None),           // v2 = (tid ^ 64) * 4 (bank 0)
        ("V_XOR_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 160), ("VSRC1", 0)], None),               // v3 = tid ^ 32
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 130), ("VSRC1", 3)], None),           // v3 = (tid ^ 32) * 4
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 255), ("VSRC1", 3)], Some(512)),       // v3 = 512 + (tid ^ 32) * 4 (bank 1)
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 255), ("VSRC1", 0)], Some(0x100)),
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 6)], None),
        ("S_BARRIER", "ENC_SOPP", &[], None),
        ("DS_READ_B32", "ENC_DS", &[("VDST", 4), ("ADDR", 2)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 129), ("VSRC1", 4)], None),            // +1
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 9), ("DATA0", 4)], None),
        ("S_BARRIER", "ENC_SOPP", &[], None),
        ("DS_READ_B32", "ENC_DS", &[("VDST", 5), ("ADDR", 3)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 0), ("VSRC1", 1)], None),              // s0 + tid*4
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 7), ("DATA", 5), ("SADDR", 0x7D)], None),
    ]);

    let cs = CsInterface { threads: [128, 1, 1], user_sgprs: 2, tgid: [false, false, false], tg_size: false, tid_components: 1, lds_bytes: None };
    let base = 0x100usize;
    let mut io = vec![0u32; 128];
    io[0] = base as u32;
    for wave64 in [true, false] {
        let t = translate(&p_all, &on_gpu(Options { mode: Mode::Compute(cs.clone()), wave64, ..Default::default() })).unwrap();
        assert!(t.complete(), "wave64={wave64}: {:?}", t.unsupported_why);
        if std::env::var("UCL_SAFE_BARRIER").map_or(true, |v| v.trim() != "0") {
            assert!(t.hlsl.contains("ucl_s_barrier();"), "wave64={wave64}: expected ucl_s_barrier()");
        }
        let dxil = dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        let out = runner::dispatch(&dxil, [1, 1, 1], &io, &vec![0u32; (base + 128 * 4) / 4]).unwrap();
        for tid in 0..128usize {
            let want = ((tid ^ 96) + 0x101) as u32;
            assert_eq!(out[(base + tid * 4) / 4], want, "wave64={wave64} tid={tid}: 2-gen ucl_s_barrier LDS exchange");
        }
    }

    // Shader 2: upper console wave (tid >= 64) exits early via `s_endpgm` before 2 `s_barrier`s;
    // lower console wave (tid 0..63, 2 hardware wave32s) synchronizes and exchanges LDS across halves.
    let p_early = prog(&[
        ("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", V)], None),                    // s10 = first tid in wave
        ("S_CMP_GE_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 192)], None),                       // scc = (s10 >= 64)
        ("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 1)], None),                                     // skip s_endpgm if < 64
        ("S_ENDPGM", "ENC_SOPP", &[], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 0)], None),           // v1 = tid * 4 (bank 0)
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 9), ("SRC0", 255), ("VSRC1", 1)], Some(512)),       // v9 = 512 + tid * 4 (bank 1)
        ("V_XOR_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 160), ("VSRC1", 0)], None),               // v3 = tid ^ 32
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 130), ("VSRC1", 3)], None),           // v3 = (tid ^ 32) * 4 (bank 0)
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 255), ("VSRC1", 3)], Some(512)),       // v2 = 512 + (tid ^ 32) * 4 (bank 1)
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 255), ("VSRC1", 0)], Some(0x200)),
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 6)], None),
        ("S_BARRIER", "ENC_SOPP", &[], None),
        ("DS_READ_B32", "ENC_DS", &[("VDST", 4), ("ADDR", 3)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 135), ("VSRC1", 4)], None),            // +7
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 9), ("DATA0", 4)], None),
        ("S_BARRIER", "ENC_SOPP", &[], None),
        ("DS_READ_B32", "ENC_DS", &[("VDST", 5), ("ADDR", 2)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 0), ("VSRC1", 1)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 128)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 7), ("DATA", 5), ("SADDR", 0x7D)], None),
    ]);
    let t = translate(&p_early, &on_gpu(Options { mode: Mode::Compute(cs), wave64: true, ..Default::default() })).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    let dxil = dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
    let out = runner::dispatch(&dxil, [2, 1, 1], &io, &vec![0u32; (base + 128 * 4) / 4]).unwrap();
    for tid in 0..64usize {
        assert_eq!(out[(base + tid * 4) / 4], (tid + 0x207) as u32, "tid={tid}: surviving warps must pass 2 s_barriers after upper wave early s_endpgm");
    }
    for tid in 64..128usize {
        assert_eq!(out[(base + tid * 4) / 4], 0, "tid={tid}: exited wave must not store");
    }
}

/// `UCL_SAMPLE_BARRIER=<folder>` (a title's dumped shaders, `<data>\shaders`, or a part of them;
/// `UCL_DIRECT_DXIL=1` as its runs have it): every compute and mesh program there with
/// `s_barrier` in a thread group of several 32-lane hardware waves is refused by the direct
/// translator for that reason, and translates completely on the HLSL path with 16 memory windows
/// from the descriptor heap in the split form, which DXC compiles. The direct translator leaves
/// those programs to the HLSL path's bounded barrier (`dxil::lower`'s s_barrier): one the HLSL
/// path could not translate would lose its draws or dispatches altogether.
#[test]
#[ignore]
fn programs_left_to_the_hlsl_path_for_their_barrier_translate_and_compile() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let Some(dir) = std::env::var_os("UCL_SAMPLE_BARRIER") else { return };
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    let mut todo = vec![std::path::PathBuf::from(dir)];
    while let Some(d) = todo.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                todo.push(p);
            } else if p.extension().is_some_and(|x| x == "bin") && !p.to_string_lossy().contains(".fssm") {
                files.push(p);
            }
        }
    }
    files.sort();
    const REFUSAL: &str = "s_barrier in a group of several hardware waves";
    let windows = super::super::HEAP_WINDOWS | 16;
    let next = AtomicUsize::new(0);
    // programs with the barrier in a group of several waves, of them refused by the direct
    // translator for it, complete on the HLSL path, compiled by DXC
    let (n, refused, complete, compiled) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let failures: Mutex<Vec<String>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..super::super::dxc::compile_threads() {
            s.spawn(|| loop {
                let Some(path) = files.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                let blob = std::fs::read(path).unwrap();
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                let Some(sh) = crate::gpu::xbox::parse(&blob) else { continue };
                for f in &sh.fssm {
                    let Some(mode) = super::super::interface(&blob, &sh, f) else { continue };
                    let threads = match &mode {
                        Mode::Compute(cs) => cs.threads.iter().product::<u32>(),
                        Mode::Mesh(ms) => ms.threads,
                        _ => continue,
                    };
                    let Some(p) = f.programs.first() else { continue };
                    let code = &f.data[p.offset..p.offset + p.len];
                    let has_barrier = {
                        let mut off = 0;
                        let mut found = false;
                        while off + 4 <= code.len() {
                            let Ok(d) = crate::gpu::rdna2::decode(&code[off..], off as u64) else { break };
                            found |= d.inst.name == "S_BARRIER";
                            off += d.len;
                        }
                        found
                    };
                    if !has_barrier || threads <= 32 {
                        continue;
                    }
                    n.fetch_add(1, Ordering::Relaxed);
                    let wave64 = super::super::fssm_wave64(f, code);
                    let o = crate::gpu::dxil::kernel::KernelOptions { wave64, split: wave64, mem_windows: windows, sampler_base: 0 };
                    let direct = match &mode {
                        Mode::Compute(cs) => crate::gpu::dxil::kernel::translate_compute(code, o, cs).map(|_| ()),
                        Mode::Mesh(ms) => crate::gpu::dxil::kernel::translate_mesh(code, o, ms).map(|_| ()),
                        _ => unreachable!(),
                    };
                    match direct {
                        Err(e) if e.contains(REFUSAL) => {
                            refused.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => failures.lock().unwrap().push(format!("{name}: the direct translator fails otherwise: {}", e.lines().next().unwrap_or(""))),
                        Ok(()) => failures.lock().unwrap().push(format!("{name}: the direct translator took it ({threads} threads)")),
                    }
                    let opt = Options { mode: mode.clone(), wave64, split_wave64: true, mem_windows: windows, ..Default::default() };
                    let t = match translate(code, &opt) {
                        Ok(t) => t,
                        Err(e) => {
                            failures.lock().unwrap().push(format!("{name}: HLSL path: {e}"));
                            continue;
                        }
                    };
                    if !t.complete() {
                        failures.lock().unwrap().push(format!("{name}: HLSL path incomplete: {:?} {:?}", t.unsupported, t.unsupported_why));
                        continue;
                    }
                    complete.fetch_add(1, Ordering::Relaxed);
                    if !t.hlsl.contains("ucl_s_barrier();") {
                        failures.lock().unwrap().push(format!("{name}: the HLSL has no bounded barrier"));
                    }
                    match super::super::dxc::compile_cached(&t.hlsl, "main", "cs_6_6") {
                        Ok(_) => {
                            compiled.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => failures.lock().unwrap().push(format!("{name}: DXC: {}", e.lines().find(|l| l.contains("error")).unwrap_or(e.lines().next().unwrap_or("")))),
                    }
                }
            });
        }
    });
    let (n, refused, complete, compiled) = (n.into_inner(), refused.into_inner(), complete.into_inner(), compiled.into_inner());
    let failures = failures.into_inner().unwrap();
    println!("barrier programs in groups of several waves: {n}; refused by the direct translator for the barrier: {refused}; complete on the HLSL path: {complete}; compiled: {compiled}");
    for f in failures.iter().take(40) {
        println!("  {f}");
    }
    assert!(failures.is_empty(), "{} of {n} programs", failures.len());
}

/// `UCL_SAMPLE_FSPX=<folder>`: every `*.bin` there that is an FSPX (driver) compute container –
/// e.g. the FSR4 pipelines UCL dumps to `<data>\shaders` – translates and compiles.
#[test]
#[ignore]
fn fspx_containers_translate_and_compile() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let Some(dir) = std::env::var_os("UCL_SAMPLE_FSPX") else { return };
    let files: Vec<std::path::PathBuf> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).collect();
    let next = AtomicUsize::new(0);
    let (n, ok) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|s| {
        for _ in 0..super::super::dxc::compile_threads() {
            s.spawn(|| loop {
                let Some(path) = files.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                let blob = std::fs::read(path).unwrap();
                let Some(f) = super::super::pso::fspx(&blob) else { continue };
                n.fetch_add(1, Ordering::Relaxed);
                let t0 = std::time::Instant::now();
                let name = path.file_name().unwrap().to_string_lossy();
                match super::super::pso::console_to_dxil(&blob, super::super::pso::Stage::Compute, 0) {
                    Ok(c) => {
                        ok.fetch_add(1, Ordering::Relaxed);
                        println!("FSPX {name}: threads {:?} rsrc2 {:#x}, {} B code -> {} B DXIL, {:.2} s", f.threads, f.rsrc2, f.code.len(), c.dxil.len(), t0.elapsed().as_secs_f64());
                    }
                    Err(err) => println!("FSPX {name}: FAILED {err}"),
                }
            });
        }
    });
    let (n, ok) = (n.into_inner(), ok.into_inner());
    println!("FSPX: {ok} / {n} translated and compiled");
    assert_eq!(ok, n);
}

/// Structured code past `STRUCTURED_BYTES_PER_CODE_BYTE` is translated in the `pc` form (#1307).
/// n conditional forward jumps whose targets all come after them, in the same order, keep up to
/// n skip flags pending, and every guard lists them: 200 cross the bound, 50 do not. This checks
/// the switch only. Here the `pc` form keeps the same stretch under one `pc` guard and is no
/// smaller; the gain is on programs whose `pc` form is split into blocks, such as the retail
/// one of #1307 (148 MB -> 14 MB).
#[test]
fn oversized_structured_code_falls_back_to_pc_blocks() {
    let crossing = |n: usize| {
        let i = |name: &str, e: &str, f: &[(&str, u64)]| encode(name, e, f, None).unwrap();
        let mut code: Vec<u8> = Vec::new();
        let mut at = Vec::new();
        for k in 0..n as u64 {
            code.extend(i("S_ADD_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 129)]));
            code.extend(i("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128 + k % 16)]));
            at.push(code.len());
            code.extend(i("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0)]));
        }
        for a in at {
            let d = ((code.len() - a) / 4 - 1) as u16;
            code[a..a + 2].copy_from_slice(&d.to_le_bytes());
            code.extend(i("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 0), ("VSRC1", 1)]));
        }
        code.extend(i("S_ENDPGM", "ENC_SOPP", &[]));
        let t = translate(&code, &Options::default()).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        t.hlsl.contains("pc ==")
    };
    assert!(!crossing(50), "50 crossing jumps: structured");
    assert!(crossing(200), "200 crossing jumps: past the bound, pc blocks");
}

/// Random nests of loops with `continue` / `break` of any loop around them – backward jumps out of
/// inner loops, loops whose end is an inner loop's – give the same state as structured code and as
/// the block dispatcher (`structured: false`).
#[test]
fn jumps_to_outer_loop_heads_are_structured() {
    let i = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap_or_else(|x| panic!("{n}: {x}"));
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) % n
    };
    /// (loop head, jumps to its end and into its middle to be filled in)
    struct Open {
        head: usize,
        ends: Vec<usize>,
        entries: Vec<usize>,
    }
    let (mut structured, mut ran, mut entered) = (0, 0, 0);
    for round in 0..120 {
        let mut code: Vec<u8> = Vec::new();
        let mut open: Vec<Open> = Vec::new();
        // s20: steps left – every backward jump is taken only while there are some; s0 - s3: state
        let work = |code: &mut Vec<u8>, k: u64| {
            code.extend(i("S_ADD_U32", "ENC_SOP2", &[("SDST", k % 4), ("SSRC0", k % 4), ("SSRC1", 129 + k % 7)]));
            code.extend(i("S_XOR_B32", "ENC_SOP2", &[("SDST", (k + 1) % 4), ("SSRC0", (k + 1) % 4), ("SSRC1", k % 4)]));
            code.extend(i("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1 + k % 3), ("SRC0", k % 4), ("VSRC1", 1 + k % 3)]));
        };
        // a step used up; SCC = some left and a bit of the state
        let test = |code: &mut Vec<u8>, bit: u64| {
            code.extend(i("S_SUB_U32", "ENC_SOP2", &[("SDST", 20), ("SSRC0", 20), ("SSRC1", 129)]));
            code.extend(i("S_LSHR_B32", "ENC_SOP2", &[("SDST", 21), ("SSRC0", bit % 4), ("SSRC1", 128 + bit % 3)]));
            code.extend(i("S_AND_B32", "ENC_SOP2", &[("SDST", 21), ("SSRC0", 21), ("SSRC1", 129)]));
            code.extend(i("S_CMP_GT_I32", "ENC_SOPC", &[("SSRC0", 20), ("SSRC1", 128)]));
            code.extend(i("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 21), ("SSRC0", 21), ("SSRC1", 128)]));
            code.extend(i("S_CMP_LG_U32", "ENC_SOPC", &[("SSRC0", 21), ("SSRC1", 128)]));
        };
        let branch = |code: &mut Vec<u8>, name: &str, to: Option<usize>| -> usize {
            let at = code.len();
            let d = to.map_or(0, |t| (t as i64 - at as i64) / 4 - 1);
            code.extend(i(name, "ENC_SOPP", &[("SIMM16", d as u64 & 0xFFFF)]));
            at
        };
        let patch = |code: &mut Vec<u8>, at: usize| {
            let d = ((code.len() - at) / 4 - 1) as u16;
            code[at..at + 2].copy_from_slice(&d.to_le_bytes());
        };
        for _ in 0..(8 + rnd(14)) {
            let k = rnd(1000);
            work(&mut code, k);
            match rnd(10) {
                0..=2 if open.len() < 4 => {
                    // half of them entered in their middle by a jump from before
                    let mut entries = vec![];
                    if rnd(2) == 0 {
                        test(&mut code, k + 1);
                        entries.push(branch(&mut code, "S_CBRANCH_SCC1", None));
                        work(&mut code, k + 2);
                    }
                    open.push(Open { head: code.len(), ends: vec![], entries });
                }
                8 | 9 if open.last().is_some_and(|o| !o.entries.is_empty()) => {
                    for at in std::mem::take(&mut open.last_mut().unwrap().entries) {
                        patch(&mut code, at);
                        entered += 1;
                    }
                    work(&mut code, k + 3);
                }
                3 | 4 if !open.is_empty() => {
                    // conditional `continue` of any loop around
                    let l = rnd(open.len() as u64) as usize;
                    test(&mut code, k);
                    let head = open[l].head;
                    branch(&mut code, "S_CBRANCH_SCC1", Some(head));
                }
                5 if !open.is_empty() => {
                    // conditional `break` of any loop around
                    let l = rnd(open.len() as u64) as usize;
                    test(&mut code, k);
                    let at = branch(&mut code, "S_CBRANCH_SCC1", None);
                    open[l].ends.push(at);
                }
                6 | 7 if !open.is_empty() => {
                    // the innermost loop ends, with a back edge of its own or without
                    let o = open.pop().unwrap();
                    for at in o.entries {
                        patch(&mut code, at);
                        work(&mut code, k + 4);
                    }
                    if rnd(3) > 0 {
                        test(&mut code, k);
                        branch(&mut code, "S_CBRANCH_SCC1", Some(o.head));
                    }
                    for at in o.ends {
                        patch(&mut code, at);
                    }
                }
                _ => {}
            }
        }
        while let Some(o) = open.pop() {
            for at in o.entries {
                patch(&mut code, at);
                work(&mut code, 4);
            }
            test(&mut code, 3);
            branch(&mut code, "S_CBRANCH_SCC1", Some(o.head));
            for at in o.ends {
                patch(&mut code, at);
            }
        }
        work(&mut code, 5);
        code.extend(i("S_ENDPGM", "ENC_SOPP", &[]));
        let t = |s: bool| translate(&code, &Options { structured: s, ..Options::default() }).unwrap();
        let (a, b) = (t(true), t(false));
        assert!(a.complete() && b.complete(), "{:?}", a.unsupported_why);
        structured += !a.hlsl.contains("if (pc ==") as usize;
        if !gpu_waves().contains(&true) {
            continue;
        }
        ran += 1;
        let mut st = KernelState::default();
        for k in 0..4 {
            st.sgpr[k] = rnd(1 << 16) as u32;
        }
        st.sgpr[20] = 60;
        let mem: Vec<u32> = code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let run = |h: &str| runner::run(&super::super::dxc::compile(h, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{h}")), &st, &mem).unwrap();
        let (u, w) = (run(&a.hlsl), run(&b.hlsl));
        assert_eq!((&u.sgpr[..24], u.scc), (&w.sgpr[..24], w.scc), "round {round}\n{}", a.hlsl);
        assert_eq!(u.vgpr, w.vgpr, "round {round}");
    }
    println!("{structured} of 120 programs structured ({entered} jumps into a loop), {ran} run both ways");
    assert!(structured >= 100 && entered > 20, "{structured} structured, {entered} jumps into loops");
}

/// Compute shaders only declare `globallycoherent` on their flat memory windows (`mem`, `mem1`…
/// and `UCL_HEAP_WINDOWS` heap views) when the program uses cross-workgroup coherence: memory
/// atomics, `GLC`/`DLC`/`SLC` memory ops, or cache invalidations. Both the HLSL and direct DXIL
/// backends follow the same predicate.
#[test]
fn compute_globallycoherent_only_when_needed() {
    let cs = super::super::CsInterface { threads: [64, 1, 1], user_sgprs: 4, tgid: [true, false, false], tg_size: false, tid_components: 1, lds_bytes: None };
    let enc = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap_or_else(|x| panic!("{n}: {x}"));
    let prog = |insts: &[(&str, &str, &[(&str, u64)])]| {
        let mut c = Vec::new();
        for &(n, e, f) in insts {
            c.extend(enc(n, e, f));
        }
        c.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        c
    };

    // Plain compute: SMEM + MUBUF load/store + LDS + s_barrier, no GLC/DLC/SLC/atomics/inv.
    let plain = prog(&[
        ("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 8), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125)]),
        ("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 1), ("ADDR", 0), ("SADDR", 0)]),
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 0), ("DATA0", 1)]),
        ("S_BARRIER", "ENC_SOPP", &[]),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 1), ("SADDR", 0)]),
    ]);

    let coherent_cases: Vec<(&str, Vec<u8>)> = vec![
        ("smem glc", prog(&[("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 8), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125), ("GLC", 1)])])),
        ("smem dlc", prog(&[("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 8), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125), ("DLC", 1)])])),
        ("mubuf glc", prog(&[("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 1), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("GLC", 1)])])),
        ("global dlc", prog(&[("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 1), ("ADDR", 0), ("SADDR", 0), ("DLC", 1)])])),
        ("mubuf slc", prog(&[("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 1), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128), ("SLC", 1)])])),
        ("buffer_atomic", prog(&[("BUFFER_ATOMIC_ADD", "ENC_MUBUF", &[("VDATA", 1), ("VADDR", 0), ("SRSRC", 0), ("SOFFSET", 128)])])),
        ("global_atomic", prog(&[("GLOBAL_ATOMIC_ADD", "ENC_FLAT_GLBL", &[("VDST", 1), ("ADDR", 0), ("DATA", 2), ("SADDR", 0)])])),
        ("flat_atomic", prog(&[("FLAT_ATOMIC_ADD", "ENC_FLAT", &[("VDST", 1), ("ADDR", 2), ("DATA", 4)])])),
        ("s_dcache_inv", prog(&[("S_DCACHE_INV", "ENC_SMEM", &[])])),
        ("s_gl1_inv", prog(&[("S_GL1_INV", "ENC_SMEM", &[])])),
        ("buffer_gl0_inv", prog(&[("BUFFER_GL0_INV", "ENC_MUBUF", &[])])),
        ("buffer_gl1_inv", prog(&[("BUFFER_GL1_INV", "ENC_MUBUF", &[])])),
    ];

    for (windows, heap) in [(1u32, false), (2, false), (2, true)] {
        let opt = Options { mode: Mode::Compute(cs.clone()), wave64: false, mem_windows: windows, heap_windows: heap, ..Default::default() };
        let t = translate(&plain, &opt).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        assert!(!t.hlsl.contains("globallycoherent"), "plain CS (windows={windows}, heap={heap}) must not emit globallycoherent:\n{}", t.hlsl);

        for (label, code) in &coherent_cases {
            let t = translate(code, &opt).unwrap();
            assert!(t.complete(), "{label}: {:?}", t.unsupported_why);
            assert!(t.hlsl.contains("globallycoherent"), "{label} (windows={windows}, heap={heap}) must emit globallycoherent");
            if heap {
                if label.ends_with("_inv") {
                    assert!(t.hlsl.contains("#define UCL_MW globallycoherent RWByteAddressBuffer"), "{label}: inv heap window accessor must stay whole-program globallycoherent");
                } else {
                    assert!(
                        t.hlsl.contains("globallycoherent RWByteAddressBuffer"),
                        "{label}: per-access heap window accessor must emit globallycoherent RWByteAddressBuffer"
                    );
                }
                let _off = super::super::emit::set_per_access_coherent_for_test(false);
                let t_off = translate(code, &opt).unwrap();
                assert!(t_off.complete(), "{label} (off): {:?}", t_off.unsupported_why);
                assert!(
                    t_off.hlsl.contains("#define UCL_MW globallycoherent RWByteAddressBuffer"),
                    "{label}: UCL_PER_ACCESS_COHERENT=0 must restore whole-program globallycoherent heap accessor"
                );
            }
        }
    }

    // Kernel mode stays non-coherent even with atomics.
    let k = translate(&coherent_cases[6].1, &Options { mode: Mode::Kernel, wave64: false, ..Default::default() }).unwrap();
    assert!(!k.hlsl.contains("globallycoherent"), "kernel mode must not emit globallycoherent");

    // Direct DXIL backend: check the IsGloballyCoherent bit (0x4000) in annotateHandle properties
    // (RAW_BUFFER=11 | IsUAV=0x1000 = 4107 vs RAW_BUFFER=11 | IsUAV=0x1000 | IsGloballyCoherent=0x4000 = 20491).
    // (the plain program in a group of one 32-lane wave: its s_barrier in a group of several
    // hardware waves is left to the HLSL path)
    let one_wave = super::super::CsInterface { threads: [32, 1, 1], ..cs.clone() };
    for mw in [1u32, super::super::HEAP_WINDOWS | 2] {
        let o = crate::gpu::dxil::kernel::KernelOptions { wave64: false, split: false, mem_windows: mw, sampler_base: 0 };
        let plain_k = crate::gpu::dxil::kernel::translate_compute(&plain, o, &one_wave).unwrap();
        let coh_k = crate::gpu::dxil::kernel::translate_compute(&coherent_cases[6].1, o, &cs).unwrap();
        if super::super::dxc::location().is_ok() {
            let plain_dis = crate::gpu::dxil::validate::disassemble(&plain_k.dxil).unwrap();
            let coh_dis = crate::gpu::dxil::validate::disassemble(&coh_k.dxil).unwrap();
            assert!(!plain_dis.contains("i32 20491"), "direct DXIL plain CS (mw={mw:#x}) must not set IsGloballyCoherent:\n{plain_dis}");
            assert!(coh_dis.contains("i32 20491"), "direct DXIL atomic CS (mw={mw:#x}) must set IsGloballyCoherent:\n{coh_dis}");
        }
    }
}

/// Real GPU check of both non-coherent (cached) and coherent (cross-workgroup atomic + GLC)
/// compute shaders across HLSL and direct DXIL.
#[test]
fn gpu_compute_coherent_and_cached_loads() {
    if !gpu_ready() {
        return;
    }
    let cs = super::super::CsInterface { threads: [32, 1, 1], user_sgprs: 2, tgid: [true, false, false], tg_size: false, tid_components: 1, lds_bytes: None };
    let enc = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap_or_else(|x| panic!("{n}: {x}"));

    // 1. Plain cached compute: each thread reads a uniform dword via SMEM (s[0:1] = 0x100) and
    //    writes (val + group_id * 32 + tid) to mem[0x200 + (group_id * 32 + tid) * 4].
    let mut plain = Vec::new();
    plain.extend(enc("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 4), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125)]));
    plain.extend(enc("S_LSHL_B32", "ENC_SOP2", &[("SDST", 3), ("SSRC0", 2), ("SSRC1", 133)])); // s3 = tgid * 32
    plain.extend(enc("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 3), ("VSRC1", 0)])); // v1 = tgid * 32 + v0
    plain.extend(enc("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 4), ("VSRC1", 1)])); // v2 = mem[0x100] + idx
    plain.extend(enc("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 130), ("VSRC1", 1)])); // v3 = idx * 4
    plain.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 128)]));
    plain.extend(enc("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 3), ("DATA", 2), ("SADDR", 0x7D), ("OFFSET", 0x200)]));
    plain.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

    let t_plain = translate(&plain, &Options { mode: Mode::Compute(cs.clone()), wave64: false, ..Default::default() }).unwrap();
    assert!(t_plain.complete(), "{:?}", t_plain.unsupported_why);
    assert!(!t_plain.hlsl.contains("globallycoherent"));
    let dxil_plain_hlsl = super::super::dxc::compile(&t_plain.hlsl, "main", "cs_6_6", &[]).unwrap();
    let dxil_plain_direct = crate::gpu::dxil::kernel::translate_compute(&plain, crate::gpu::dxil::kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 }, &cs).unwrap().dxil;

    let mut io = vec![0u32; super::super::KERNEL_SGPRS];
    io[0] = 0x100;
    let mut mem = vec![0u32; 0x400 / 4];
    mem[0x100 / 4] = 0x1234_0000;
    for (tag, dxil) in [("hlsl", &dxil_plain_hlsl), ("direct", &dxil_plain_direct)] {
        let out = runner::dispatch(dxil, [4, 1, 1], &io, &mem).unwrap();
        for idx in 0..128usize {
            assert_eq!(out[(0x200 + idx * 4) / 4], 0x1234_0000 + idx as u32, "{tag} plain cached idx={idx}");
        }
    }

    // 2. Cross-workgroup coherent compute: 16 groups of 32 threads atomically increment a shared
    //    counter at mem[0x100] and record their returned ticket at mem[0x200 + ticket * 4].
    let mut coh = Vec::new();
    coh.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)])); // v1 = 0
    coh.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 129)])); // v2 = 1
    coh.extend(enc("GLOBAL_ATOMIC_ADD", "ENC_FLAT_GLBL", &[("VDST", 3), ("ADDR", 1), ("DATA", 2), ("SADDR", 0), ("GLC", 1)]));
    coh.extend(enc("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 130), ("VSRC1", 3)])); // v4 = ticket * 4
    coh.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 128)]));
    coh.extend(enc("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 4), ("DATA", 3), ("SADDR", 0x7D), ("OFFSET", 0x200), ("GLC", 1)]));
    coh.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

    let t_coh = translate(&coh, &Options { mode: Mode::Compute(cs.clone()), wave64: false, ..Default::default() }).unwrap();
    assert!(t_coh.complete(), "{:?}", t_coh.unsupported_why);
    assert!(t_coh.hlsl.contains("globallycoherent"));
    let dxil_coh_hlsl = super::super::dxc::compile(&t_coh.hlsl, "main", "cs_6_6", &[]).unwrap();
    let dxil_coh_direct = crate::gpu::dxil::kernel::translate_compute(&coh, crate::gpu::dxil::kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 }, &cs).unwrap().dxil;

    let mem2 = vec![0u32; (0x200 + 512 * 4) / 4];
    for (tag, dxil) in [("hlsl", &dxil_coh_hlsl), ("direct", &dxil_coh_direct)] {
        let out = runner::dispatch(dxil, [16, 1, 1], &io, &mem2).unwrap();
        assert_eq!(out[0x100 / 4], 512, "{tag} coherent cross-group counter");
        for ticket in 0..512usize {
            assert_eq!(out[(0x200 + ticket * 4) / 4], ticket as u32, "{tag} coherent ticket={ticket}");
        }
    }
}

#[test]
fn first_coherent_trigger_reports_first_glc_atomic_or_inv() {
    let dec = |ops: &[(&str, &str, &[(&str, u64)])]| -> Vec<crate::gpu::rdna2::Decoded> {
        let mut code = Vec::new();
        for &(n, e, f) in ops {
            code.extend(encode(n, e, f, None).unwrap_or_else(|x| panic!("{n}: {x}")));
        }
        code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let mut insts = Vec::new();
        let mut off = 0usize;
        while off + 4 <= code.len() {
            let d = crate::gpu::rdna2::decode(&code[off..], off as u64).unwrap();
            off += d.len;
            insts.push(d);
        }
        insts
    };

    let plain = dec(&[("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 4), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125)])]);
    assert_eq!(super::super::first_coherent_trigger(&plain), None);
    assert!(!super::super::has_mem_cache_inv(&plain));

    let glc = dec(&[
        ("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 4), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125)]),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 1), ("SADDR", 0x7D), ("GLC", 1)]),
    ]);
    assert_eq!(super::super::first_coherent_trigger(&glc), Some((8, "GLOBAL_STORE_DWORD", "glc_dlc_slc")));
    assert!(!super::super::has_mem_cache_inv(&glc));

    let inv = dec(&[
        ("S_DCACHE_INV", "ENC_SMEM", &[]),
        ("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 4), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125)]),
    ]);
    assert_eq!(super::super::first_coherent_trigger(&inv), Some((0, "S_DCACHE_INV", "inv")));
    assert!(super::super::has_mem_cache_inv(&inv));

    if std::env::var_os("UCL_PER_ACCESS_COHERENT").is_none() {
        assert!(super::super::emit::per_access_coherent_wanted(), "per-access coherence must default on");
    }
    {
        let _off = super::super::emit::set_per_access_coherent_for_test(false);
        assert!(!super::super::emit::per_access_coherent_wanted());
    }
}

/// `UCL_PER_ACCESS_COHERENT=1` annotates only GLC/DLC/SLC and atomic instructions as
/// `globallycoherent` on heap-window compute shaders, keeping plain uniform/weight loads on L1-cached
/// views, while falling back to whole-program coherence when any cache invalidation (`S_DCACHE_INV`
/// / `BUFFER_GL0_INV`) is present. Also verifies identical real-GPU results on both backends.
#[test]
fn gpu_per_access_coherent_keeps_plain_loads_cached_and_matches_whole_program() {
    let cs = super::super::CsInterface { threads: [32, 1, 1], user_sgprs: 2, tgid: [true, false, false], tg_size: false, tid_components: 1, lds_bytes: None };
    let enc = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap_or_else(|x| panic!("{n}: {x}"));

    // Compute shader with plain (non-GLC) weight loads + one GLC store at the end (mirroring
    // the 507x1x1 neural-style kernels that read thousands of weights and do a single GLC store).
    let mut mixed = Vec::new();
    mixed.extend(enc("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 4), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125)]));
    mixed.extend(enc("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 5), ("SBASE", 0), ("OFFSET", 4), ("SOFFSET", 125)]));
    mixed.extend(enc("S_LSHL_B32", "ENC_SOP2", &[("SDST", 3), ("SSRC0", 2), ("SSRC1", 133)])); // s3 = tgid * 32
    mixed.extend(enc("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 3), ("VSRC1", 0)])); // v1 = idx
    mixed.extend(enc("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 4), ("VSRC1", 1)])); // v2 = w0 + idx
    mixed.extend(enc("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 5), ("VSRC1", 2)])); // v2 = w0 + w1 + idx
    mixed.extend(enc("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 130), ("VSRC1", 1)])); // v3 = idx * 4
    mixed.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 128)]));
    mixed.extend(enc("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 3), ("DATA", 2), ("SADDR", 0x7D), ("OFFSET", 0x200), ("GLC", 1)]));
    mixed.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

    // Shader with S_DCACHE_INV + plain load: must stay whole-program coherent even with switch ON.
    let mut with_inv = Vec::new();
    with_inv.extend(enc("S_DCACHE_INV", "ENC_SMEM", &[]));
    with_inv.extend(enc("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 4), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125)]));
    with_inv.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 4)]));
    with_inv.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 128)]));
    with_inv.extend(enc("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 3), ("DATA", 2), ("SADDR", 0x7D), ("OFFSET", 0x200)]));
    with_inv.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

    let heap_opt = Options { mode: Mode::Compute(cs.clone()), wave64: false, mem_windows: 2, heap_windows: true, ..Default::default() };
    let heap_ko = crate::gpu::dxil::kernel::KernelOptions {
        wave64: false,
        split: false,
        mem_windows: super::super::HEAP_WINDOWS | 2,
        sampler_base: 0,
    };

    // Count descriptor-heap raw UAV annotations (`createHandleFromHeap` immediately followed by
    // `annotateHandle` with 4107 = plain vs 20491 = globallycoherent), ignoring root binding `u0` (`io`).
    let heap_raw_counts = |dis: &str| -> (usize, usize) {
        let lines: Vec<&str> = dis.lines().collect();
        let (mut plain, mut coh) = (0usize, 0usize);
        for w in lines.windows(2) {
            if w[0].contains("@dx.op.createHandleFromHeap") {
                if w[1].contains("i32 4107") {
                    plain += 1;
                } else if w[1].contains("i32 20491") {
                    coh += 1;
                }
            }
        }
        (plain, coh)
    };

    // 1. Default OFF: whole-program coherent (zero plain heap handles, all 20491).
    let (off_hlsl_dxil, off_direct_dxil) = {
        let _off = super::super::emit::set_per_access_coherent_for_test(false);
        let t = translate(&mixed, &heap_opt).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        assert!(!t.hlsl.contains("ucl_mcStore("), "off must not emit per-access ucl_mcStore");
        let k = crate::gpu::dxil::kernel::translate_compute(&mixed, heap_ko, &cs).unwrap();
        if super::super::dxc::location().is_ok() {
            let dis = crate::gpu::dxil::validate::disassemble(&k.dxil).unwrap();
            let (plain, coh) = heap_raw_counts(&dis);
            assert!(coh >= 3, "off must emit globallycoherent heap raw UAVs (got plain={plain}, coh={coh}):\n{dis}");
            assert_eq!(plain, 0, "off must not emit plain heap raw UAVs (got plain={plain}, coh={coh}):\n{dis}");
        }
        let h_dxil = super::super::dxc::location().ok().map(|_| super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap());
        (h_dxil, k.dxil)
    };

    // 2. Enabled ON: plain loads use plain 4107 / ucl_mLoad, GLC store uses coherent 20491 / ucl_mcStore;
    //    cache-inv shader stays whole-program coherent (zero plain heap handles).
    let (on_hlsl_dxil, on_direct_dxil) = {
        let _on = super::super::emit::set_per_access_coherent_for_test(true);
        let t = translate(&mixed, &heap_opt).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        assert!(t.hlsl.contains("ucl_mcStore("), "per-access HLSL must route GLC store through ucl_mcStore:\n{}", t.hlsl);
        assert!(t.hlsl.contains("uint ucl_mLoad(uint a) { bool ucl_o = ucl_w >= 2u; RWByteAddressBuffer"), "per-access HLSL ucl_mLoad must be plain");
        assert!(t.hlsl.contains("void ucl_mcStore(uint a, uint v) { bool ucl_o = ucl_w >= 2u; globallycoherent RWByteAddressBuffer"), "per-access HLSL ucl_mcStore must be globallycoherent");

        let k = crate::gpu::dxil::kernel::translate_compute(&mixed, heap_ko, &cs).unwrap();
        crate::gpu::dxil::validate::validate(&k.dxil).expect("per-access direct DXIL validate");
        if super::super::dxc::location().is_ok() {
            let dis = crate::gpu::dxil::validate::disassemble(&k.dxil).unwrap();
            let (plain, coh) = heap_raw_counts(&dis);
            assert!(plain >= 2, "per-access direct DXIL must keep plain loads on non-coherent heap UAVs (got plain={plain}, coh={coh}):\n{dis}");
            assert!((1..=2).contains(&coh), "per-access direct DXIL must keep only the GLC store on coherent heap UAV handle(s) (1 direct or 2 wave-hoisted; got plain={plain}, coh={coh}):\n{dis}");
        }

        // Cache-invalidation shader must stay whole-program coherent even with UCL_PER_ACCESS_COHERENT=1.
        let t_inv = translate(&with_inv, &heap_opt).unwrap();
        assert!(t_inv.complete(), "{:?}", t_inv.unsupported_why);
        assert!(t_inv.hlsl.contains("uint ucl_mLoad(uint a) { bool ucl_o = ucl_w >= 2u; globallycoherent RWByteAddressBuffer"), "S_DCACHE_INV HLSL must stay whole-program coherent");
        let k_inv = crate::gpu::dxil::kernel::translate_compute(&with_inv, heap_ko, &cs).unwrap();
        crate::gpu::dxil::validate::validate(&k_inv.dxil).expect("inv direct DXIL validate");
        if super::super::dxc::location().is_ok() {
            let dis_inv = crate::gpu::dxil::validate::disassemble(&k_inv.dxil).unwrap();
            let (plain_inv, coh_inv) = heap_raw_counts(&dis_inv);
            assert!(coh_inv >= 2, "S_DCACHE_INV direct DXIL must stay coherent (got plain={plain_inv}, coh={coh_inv}):\n{dis_inv}");
            assert_eq!(plain_inv, 0, "S_DCACHE_INV direct DXIL must not emit plain heap UAVs (got plain={plain_inv}, coh={coh_inv}):\n{dis_inv}");
        }

        let h_dxil = super::super::dxc::location().ok().map(|_| super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap());
        (h_dxil, k.dxil)
    };

    if !gpu_ready() {
        return;
    }
    let mut io = vec![0u32; super::super::KERNEL_SGPRS];
    io[0] = 0x100;
    let mut mem = vec![0u32; 0x400 / 4];
    mem[0x100 / 4] = 0x1000_0000;
    mem[0x104 / 4] = 0x0002_0000;

    let want_direct = runner::dispatch(&off_direct_dxil, [4, 1, 1], &io, &mem).unwrap();
    let got_direct = runner::dispatch(&on_direct_dxil, [4, 1, 1], &io, &mem).unwrap();
    assert_eq!(got_direct, want_direct, "per-access direct DXIL GPU output must match whole-program coherent");
    for idx in 0..128usize {
        assert_eq!(got_direct[(0x200 + idx * 4) / 4], 0x1002_0000 + idx as u32, "direct idx={idx}");
    }
    if let (Some(off_h), Some(on_h)) = (off_hlsl_dxil, on_hlsl_dxil) {
        let want_hlsl = runner::dispatch(&off_h, [4, 1, 1], &io, &mem).unwrap();
        let got_hlsl = runner::dispatch(&on_h, [4, 1, 1], &io, &mem).unwrap();
        assert_eq!(got_hlsl, want_hlsl, "per-access HLSL GPU output must match whole-program coherent");
    }
}

/// Real-GPU same-address read-after-write test through split plain (L1-cached) vs coherent (GLC)
/// descriptor-heap views within one dispatch (review 1105):
/// 1. Every lane warms L1 via plain `GLOBAL_LOAD_DWORD` (X1, X2) and plain `S_LOAD_DWORD` (X3).
/// 2. `s_barrier`, then lane 0 writes new values to X1, X2, X3 via `GLOBAL_STORE_DWORD glc`
///    and immediately reads X2 back via a plain `GLOBAL_LOAD_DWORD` (single-lane RAW).
/// 3. `s_barrier`, then every lane reads X1 via plain `GLOBAL_LOAD_DWORD` and X3 via plain
///    `S_LOAD_DWORD` (cross-lane and cross-wave same-group RAW).
#[test]
fn gpu_per_access_coherent_same_address_raw_across_plain_and_glc_views() {
    let raw_prog = prog(&[
        // s6 = s0 + (tgid.x << 11), s7 = 0  (0x800-byte stride per group)
        ("S_LSHL_B32", "ENC_SOP2", &[("SDST", 3), ("SSRC0", 2), ("SSRC1", 139)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 6), ("SSRC0", 0), ("SSRC1", 3)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 7), ("SSRC0", 128)], None),
        // v[1:2] = (s6, 0) group base; v[4:5] = (s6 + tid*4, 0) per-lane slot
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 6)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 130), ("VSRC1", 0)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 6), ("VSRC1", 3)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 128)], None),
        // 1. Warm L1 with plain loads of X1 (+0), X2 (+4), X3 (+8) and observe them at +0x100.
        ("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 10), ("ADDR", 1), ("SADDR", 0x7D), ("OFFSET", 0)], None),
        ("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 11), ("ADDR", 1), ("SADDR", 0x7D), ("OFFSET", 4)], None),
        ("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 4), ("SBASE", 3), ("OFFSET", 8), ("SOFFSET", 125)], None),
        ("V_XOR_B32", "ENC_VOP2", &[("VDST", 12), ("SRC0", V + 10), ("VSRC1", 11)], None),
        ("V_XOR_B32", "ENC_VOP2", &[("VDST", 12), ("SRC0", 4), ("VSRC1", 12)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 4), ("DATA", 12), ("SADDR", 0x7D), ("OFFSET", 0x100)], None),
        // 2. Ensure all lanes have warmed L1 before lane 0 overwrites X1/X2/X3 via GLC stores.
        ("S_BARRIER", "ENC_SOPP", &[], None),
        ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 0)], None),
        ("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 106)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 20), ("SRC0", 255)], Some(0x2222_2222)),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 21), ("SRC0", 255)], Some(0x3333_3333)),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 22), ("SRC0", 255)], Some(0x6666_6666)),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 1), ("DATA", 20), ("SADDR", 0x7D), ("OFFSET", 0), ("GLC", 1)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 1), ("DATA", 21), ("SADDR", 0x7D), ("OFFSET", 4), ("GLC", 1)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 1), ("DATA", 22), ("SADDR", 0x7D), ("OFFSET", 8), ("GLC", 1)], None),
        // Single-lane RAW: immediate plain load of X2 (+4) after GLC store to X2, stored at +0x40.
        ("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 23), ("ADDR", 1), ("SADDR", 0x7D), ("OFFSET", 4)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 1), ("DATA", 23), ("SADDR", 0x7D), ("OFFSET", 0x40)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 10)], None),
        // 3. Barrier, then every lane plain-loads X1 (+0) and X3 (+8) and writes to +0x200 / +0x300.
        ("S_BARRIER", "ENC_SOPP", &[], None),
        ("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 24), ("ADDR", 1), ("SADDR", 0x7D), ("OFFSET", 0)], None),
        ("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 5), ("SBASE", 3), ("OFFSET", 8), ("SOFFSET", 125)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 25), ("SRC0", 5)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 4), ("DATA", 24), ("SADDR", 0x7D), ("OFFSET", 0x200)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 4), ("DATA", 25), ("SADDR", 0x7D), ("OFFSET", 0x300)], None),
    ]);

    let heap_raw_counts = |dis: &str| -> (usize, usize) {
        let lines: Vec<&str> = dis.lines().collect();
        let (mut plain, mut coh) = (0usize, 0usize);
        for w in lines.windows(2) {
            if w[0].contains("@dx.op.createHandleFromHeap") {
                if w[1].contains("i32 4107") {
                    plain += 1;
                } else if w[1].contains("i32 20491") {
                    coh += 1;
                }
            }
        }
        (plain, coh)
    };

    const GROUPS: usize = 8;
    const STRIDE: usize = 0x800;
    const BASE: usize = 0x100;
    let mut io = vec![0u32; super::super::KERNEL_SGPRS];
    io[0] = BASE as u32;
    let mut mem = vec![0u32; (BASE + GROUPS * STRIDE) / 4];
    for g in 0..GROUPS {
        let b = BASE + g * STRIDE;
        mem[b / 4] = 0x1111_1111;
        mem[(b + 4) / 4] = 0x4444_4444;
        mem[(b + 8) / 4] = 0x5555_5555;
    }

    let check_out = |label: &str, out: &[u32], lanes: usize| {
        let warm_want = 0x1111_1111u32 ^ 0x4444_4444 ^ 0x5555_5555;
        for g in 0..GROUPS {
            let b = BASE + g * STRIDE;
            assert_eq!(out[(b + 0x40) / 4], 0x3333_3333, "{label} g={g}: single-lane plain load after GLC store stale");
            for tid in 0..lanes {
                assert_eq!(out[(b + 0x100 + tid * 4) / 4], warm_want, "{label} g={g} tid={tid}: warmup load mismatch");
                assert_eq!(
                    out[(b + 0x200 + tid * 4) / 4],
                    0x2222_2222,
                    "{label} g={g} tid={tid}: cross-lane plain GLOBAL_LOAD after GLC store stale"
                );
                assert_eq!(
                    out[(b + 0x300 + tid * 4) / 4],
                    0x6666_6666,
                    "{label} g={g} tid={tid}: cross-lane plain S_LOAD after GLC store stale"
                );
            }
        }
    };

    // Case A: 32 lanes (1 wave32) — runs on BOTH Direct DXIL and HLSL.
    let cs32 = super::super::CsInterface { threads: [32, 1, 1], user_sgprs: 2, tgid: [true, false, false], tg_size: false, tid_components: 1, lds_bytes: None };
    let opt32 = Options { mode: Mode::Compute(cs32.clone()), wave64: false, mem_windows: 2, heap_windows: true, ..Default::default() };
    let ko = crate::gpu::dxil::kernel::KernelOptions {
        wave64: false,
        split: false,
        mem_windows: super::super::HEAP_WINDOWS | 2,
        sampler_base: 0,
    };

    // Case B: 64 lanes (2 hardware wave32s in one group) — tests cross-wave RAW on HLSL.
    let cs64 = super::super::CsInterface { threads: [64, 1, 1], user_sgprs: 2, tgid: [true, false, false], tg_size: false, tid_components: 1, lds_bytes: None };
    let opt64 = Options { mode: Mode::Compute(cs64), wave64: false, mem_windows: 2, heap_windows: true, ..Default::default() };

    let (direct32_on, hlsl32_on, hlsl64_on) = {
        let _on = super::super::emit::set_per_access_coherent_for_test(true);
        let k32 = crate::gpu::dxil::kernel::translate_compute(&raw_prog, ko, &cs32).unwrap();
        crate::gpu::dxil::validate::validate(&k32.dxil).expect("raw direct DXIL validate");
        if super::super::dxc::location().is_ok() {
            let dis = crate::gpu::dxil::validate::disassemble(&k32.dxil).unwrap();
            let (plain, coh) = heap_raw_counts(&dis);
            assert!(plain >= 5, "raw direct DXIL must keep plain loads/stores non-coherent (plain={plain}, coh={coh})");
            assert!((3..=6).contains(&coh), "raw direct DXIL must keep only the 3 GLC stores on coherent heap UAV handle(s) (1-2 per store with wave-hoist; plain={plain}, coh={coh})");
        }

        let t32 = translate(&raw_prog, &opt32).unwrap();
        assert!(t32.complete(), "{:?}", t32.unsupported_why);
        assert!(t32.hlsl.contains("ucl_mLoad(") && t32.hlsl.contains("ucl_mcStore("), "raw HLSL32 must split plain load and coherent store");
        let t64 = translate(&raw_prog, &opt64).unwrap();
        assert!(t64.complete(), "{:?}", t64.unsupported_why);
        assert!(t64.hlsl.contains("ucl_mLoad(") && t64.hlsl.contains("ucl_mcStore("), "raw HLSL64 must split plain load and coherent store");

        let h32 = super::super::dxc::location().ok().map(|_| super::super::dxc::compile(&t32.hlsl, "main", "cs_6_6", &[]).unwrap());
        let h64 = super::super::dxc::location().ok().map(|_| super::super::dxc::compile(&t64.hlsl, "main", "cs_6_6", &[]).unwrap());
        (k32.dxil, h32, h64)
    };

    if !gpu_ready() {
        return;
    }

    let out_direct32 = runner::dispatch(&direct32_on, [GROUPS as u32, 1, 1], &io, &mem).unwrap();
    check_out("direct-dxil-32", &out_direct32, 32);

    if let Some(h32) = hlsl32_on {
        let out_h32 = runner::dispatch(&h32, [GROUPS as u32, 1, 1], &io, &mem).unwrap();
        check_out("hlsl-32", &out_h32, 32);
    }
    if let Some(h64) = hlsl64_on {
        let out_h64 = runner::dispatch(&h64, [GROUPS as u32, 1, 1], &io, &mem).unwrap();
        check_out("hlsl-64-cross-wave", &out_h64, 64);
    }
}

#[cfg(windows)]
fn adapter_supports_native_16bit() -> bool {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE_D3D12_OPTIONS4, D3D12_FEATURE_DATA_D3D12_OPTIONS4};
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, IDXGIAdapter1, IDXGIFactory6, DXGI_CREATE_FACTORY_FLAGS};
    unsafe {
        let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) else { return false };
        let sel = crate::gpu::adapter::Selector::from_env_or("auto");
        let a: Option<IDXGIAdapter1> = if sel == crate::gpu::adapter::Selector::Warp {
            factory.EnumWarpAdapter().ok()
        } else {
            crate::gpu::adapter::candidates(&factory, &sel).into_iter().next().map(|(a, _)| a)
        };
        let Some(a) = a else { return false };
        let Ok(dev) = crate::gpu::agility::create_device(&a, D3D_FEATURE_LEVEL_12_0) else { return false };
        let mut o4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
        dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &mut o4 as *mut _ as _, std::mem::size_of_val(&o4) as u32).is_ok()
            && o4.Native16BitShaderOpsSupported.as_bool()
    }
}

/// `UCL_NATIVE_16BIT_STORE=1` lowers 2-byte-aligned 16-bit buffer/global stores to SM 6.2
/// `rawBufferStore.i16` (mask 1, alignment 2), keeps odd-aligned 16-bit stores and 8-bit stores
/// on the atomic RMW path, and keeps non-GLC `st_part` RMWs on plain (non-`globallycoherent`)
/// handles under `UCL_PER_ACCESS_COHERENT`.
#[test]
fn gpu_native_16bit_raw_store_handles_even_odd_and_8bit() {
    use crate::gpu::recomp::runner;
    const V: u64 = 256;

    // 32 lanes, user_sgprs=2 (base address in s[0:1]):
    //   lane 0: GLOBAL_STORE_SHORT 0x1234 at base + 0  (even low half of dword 0)
    //   lane 1: GLOBAL_STORE_SHORT 0x5678 at base + 2  (even high half of dword 0, concurrent!)
    //   lane 2: GLOBAL_STORE_SHORT 0x9876 at base + 5  (odd a&3 == 1, single-dword RMW)
    //   lane 3: GLOBAL_STORE_SHORT 0xFEDC at base + 11 (odd a&3 == 3, cross-dword RMW spill!)
    //   lane 4: GLOBAL_STORE_BYTE  0xAB   at base + 13 (byte 1 of base+12, concurrent with lane 3 spill!)
    //   lane 5: GLOBAL_STORE_BYTE  0xEF   at base + 17 (8-bit store -> RMW path)
    //   lane 0: GLOBAL_ATOMIC_ADD  1      at base + 20 (triggers coherent_mem so per-access is active)
    let code = prog(&[
        // Save EXEC_LO in s6 (wave32)
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 6), ("SSRC0", 126)], None),
        // Lanes 0, 1, 2, 3: GLOBAL_STORE_SHORT (plain, non-GLC)
        // offset: lane 0 -> 0, lane 1 -> 2, lane 2 -> 5, lane 3 -> 11
        // value:  lane 0 -> 0x1234, lane 1 -> 0x5678, lane 2 -> 0x9876, lane 3 -> 0xFEDC
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)], None), // v1 = offset = 0
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 255)], Some(0x1234)), // v2 = val
        ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 129), ("VSRC1", 0)], None), // lane == 1
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 130)], None), // 2
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", V + 1), ("VSRC1", 3)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 255)], Some(0x5678)),
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", V + 2), ("VSRC1", 3)], None),
        ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 130), ("VSRC1", 0)], None), // lane == 2
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 133)], None), // 5
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", V + 1), ("VSRC1", 3)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 255)], Some(0x9876)),
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", V + 2), ("VSRC1", 3)], None),
        ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 131), ("VSRC1", 0)], None), // lane == 3
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 139)], None), // 11
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", V + 1), ("VSRC1", 3)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 255)], Some(0xFEDC)),
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", V + 2), ("VSRC1", 3)], None),
        ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 132), ("VSRC1", 0)], None), // 4 > lane -> lanes 0..3
        ("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 7), ("SSRC0", 106)], None),
        ("GLOBAL_STORE_SHORT", "ENC_FLAT_GLBL", &[("ADDR", 1), ("DATA", 2), ("SADDR", 0), ("OFFSET", 0)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 6)], None),
        // Lanes 4, 5: GLOBAL_STORE_BYTE (plain, non-GLC): lane 4 -> (13, 0xAB), lane 5 -> (17, 0xEF)
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 141)], None), // 13
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 255)], Some(0xAB)),
        ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 133), ("VSRC1", 0)], None), // lane == 5
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 145)], None), // 17
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", V + 1), ("VSRC1", 3)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 255)], Some(0xEF)),
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", V + 2), ("VSRC1", 3)], None),
        ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 132), ("VSRC1", 0)], None), // lane == 4
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 129)], None),
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", V + 4), ("VSRC1", 3)], None),
        ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 133), ("VSRC1", 0)], None), // lane == 5
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", V + 4), ("VSRC1", 3)], None),
        ("V_CMP_NE_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 4)], None), // lanes 4, 5
        ("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 7), ("SSRC0", 106)], None),
        ("GLOBAL_STORE_BYTE", "ENC_FLAT_GLBL", &[("ADDR", 1), ("DATA", 2), ("SADDR", 0), ("OFFSET", 0)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 6)], None),
        // Lane 0: GLOBAL_ATOMIC_ADD +1 at base + 20 (marks shader coherent_mem so per-access is tested)
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 148)], None), // 20
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 129)], None), // 1
        ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 0)], None), // lane == 0
        ("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 7), ("SSRC0", 106)], None),
        ("GLOBAL_ATOMIC_ADD", "ENC_FLAT_GLBL", &[("ADDR", 1), ("DATA", 2), ("SADDR", 0), ("OFFSET", 0)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 6)], None),
    ]);

    let cs = super::super::CsInterface { threads: [32, 1, 1], user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
    let ko = crate::gpu::dxil::kernel::KernelOptions {
        wave64: false,
        split: false,
        mem_windows: super::super::HEAP_WINDOWS | 2,
        sampler_base: 0,
    };

    let heap_raw_counts = |dis: &str| -> (usize, Vec<String>) {
        let mut plain = 0usize;
        let mut coh_handles = Vec::new();
        for line in dis.lines() {
            if line.contains("dx.op.annotateHandle") {
                if line.contains("{ i32 4107, i32 0 }") {
                    plain += 1;
                } else if line.contains("{ i32 20491, i32 0 }") {
                    if let Some((lhs, _)) = line.trim().split_once(" = ") {
                        coh_handles.push(lhs.to_string());
                    }
                }
            }
        }
        (plain, coh_handles)
    };
    let assert_coherent_handles_only_atomic_add = |dis: &str, coh_handles: &[String], ctx: &str| {
        // Uniform-handle hoisting may split the single GLOBAL_ATOMIC_ADD into a uniform fast handle
        // and a non-uniform slow handle (1..=2 handles); every coherent handle must feed ONLY
        // `dx.op.atomicBinOp` Add (op 0), never plain stores or `st_part` And/Or RMWs.
        assert!(
            (1..=2).contains(&coh_handles.len()),
            "{ctx}: only GLOBAL_ATOMIC_ADD must use globallycoherent handle (coh={coh_handles:?})\n{dis}"
        );
        let mut atomic_add_uses = 0usize;
        for h in coh_handles {
            let needle = format!("%dx.types.Handle {h},");
            let add_needle = format!("@dx.op.atomicBinOp.i32(i32 78, %dx.types.Handle {h}, i32 0,");
            for line in dis.lines() {
                if line.contains(&needle) {
                    assert!(
                        line.contains(&add_needle),
                        "{ctx}: coherent handle {h} used by non-Add op: {line}\n{dis}"
                    );
                    atomic_add_uses += 1;
                }
            }
        }
        assert_eq!(
            atomic_add_uses,
            coh_handles.len(),
            "{ctx}: every coherent handle must be consumed by GLOBAL_ATOMIC_ADD (uses={atomic_add_uses}, coh={coh_handles:?})\n{dis}"
        );
    };

    let (dxil_on, dxil_off) = {
        let _pa = super::super::emit::set_per_access_coherent_for_test(true);
        let k_on = {
            let _n16 = super::super::emit::set_native_16bit_store_for_test(true);
            crate::gpu::dxil::kernel::translate_compute(&code, ko, &cs).unwrap()
        };
        crate::gpu::dxil::validate::validate(&k_on.dxil).expect("native 16-bit DXIL validate");
        let k_off = {
            let _n16 = super::super::emit::set_native_16bit_store_for_test(false);
            crate::gpu::dxil::kernel::translate_compute(&code, ko, &cs).unwrap()
        };
        crate::gpu::dxil::validate::validate(&k_off.dxil).expect("RMW 16-bit DXIL validate");

        if super::super::dxc::location().is_ok() {
            let dis_on = crate::gpu::dxil::validate::disassemble(&k_on.dxil).unwrap();
            assert!(
                dis_on.contains("dx.op.rawBufferStore.i16"),
                "UCL_NATIVE_16BIT_STORE=1 must emit rawBufferStore.i16:\n{dis_on}"
            );
            let (plain_on, coh_on) = heap_raw_counts(&dis_on);
            assert!(plain_on >= 4, "native 16-bit + plain st_part RMWs must use plain handles (plain={plain_on}, coh={})", coh_on.len());
            assert_coherent_handles_only_atomic_add(&dis_on, &coh_on, "native 16-bit on");

            let dis_off = crate::gpu::dxil::validate::disassemble(&k_off.dxil).unwrap();
            assert!(
                !dis_off.contains("dx.op.rawBufferStore.i16"),
                "opt-out (off) must not emit rawBufferStore.i16"
            );
            let (_, coh_off) = heap_raw_counts(&dis_off);
            assert_coherent_handles_only_atomic_add(&dis_off, &coh_off, "native 16-bit off");
        }
        (k_on.dxil, k_off.dxil)
    };

    #[cfg(windows)]
    {
        if !gpu_ready() || !adapter_supports_native_16bit() {
            return;
        }
        let mut io = vec![0u32; 40];
        io[0] = 0x0000_0000; // base lo = 0
        io[1] = 0x0000_0000; // base hi = 0
        let init_mem = vec![
            0xDEAD_BEEFu32, // [0] +0: lanes 0+1 overwrite low+high halves -> 0x5678_1234
            0xDDCC_BBAAu32, // [1] +4: lane 2 writes +5 (bytes 1..2 = 0x76,0x98) -> 0xDD98_76AA
            0x4433_2211u32, // [2] +8: lane 3 writes +11 (byte 3 = 0xDC) -> 0xDC33_2211
            0x8877_6655u32, // [3] +12: lane 3 spills byte 0 = 0xFE, lane 4 writes byte 1 = 0xAB -> 0x8877_ABFE
            0xA0B0_C0D0u32, // [4] +16: lane 5 writes byte 1 = 0xEF -> 0xA0B0_EFD0
            0x0000_0041u32, // [5] +20: lane 0 atomic add 1 -> 0x0000_0042
        ];
        let expected = [
            0x5678_1234u32,
            0xDD98_76AAu32,
            0xDC33_2211u32,
            0x8877_ABFEu32,
            0xA0B0_EFD0u32,
            0x0000_0042u32,
        ];
        for (label, dxil) in [("native16-on", &dxil_on), ("native16-off", &dxil_off)] {
            let out = runner::dispatch(dxil, [1, 1, 1], &io, &init_mem).unwrap();
            for (idx, &want) in expected.iter().enumerate() {
                assert_eq!(out[idx], want, "{label} dword[{idx}]: got {:#010X}, want {want:#010X}", out[idx]);
            }
        }
    }
}

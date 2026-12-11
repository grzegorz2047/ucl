//! Dumps of HLSL, the direct sweep, and the surveys of a corpus.
use super::*;

/// `UCL_DUMP_HLSL=<folder>` (`--recomp`): every `UCL_DUMP_EVERY`-th complete translation (by a
/// hash of its name, default 100) is written there – samples for timing DXC on its own.
pub(super) fn dump_hlsl(name: &str, label: &str, profile: &str, hlsl: &str) {
    let Some(dir) = std::env::var_os("UCL_DUMP_HLSL") else { return };
    let every: u64 = std::env::var("UCL_DUMP_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(100).max(1);
    let h = name_hash(name);
    if h % every != 0 {
        return;
    }
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{h:016x}_{label}_{profile}.hlsl")), hlsl);
}

/// FNV-1a of a program's name (`UCL_DUMP_HLSL` file names, `UCL_RECOMP_ONLY`).
pub(super) fn name_hash(name: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in name.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// `--direct [--sample N] [--seed S] [--validate] [--compare] [--split 0|1] [--windows W]`:
/// every program of a seeded sample of N records (default 200 programs' worth; `--sample 0` =
/// all) through the direct DXIL translator; per-stage outcomes, a ranked histogram of what it
/// cannot translate, translation times and (`--compare`) DXIL size vs HLSL + DXC.
pub(super) fn direct_sweep(input: &Input, opts: &ShadersOptions, t0: std::time::Instant) -> i32 {
    use crate::gpu::dxil::coverage::{self, Report, Sample};
    let top = opts.top;
    let json = opts.json;
    let want = if opts.sample == 0 { usize::MAX } else { opts.sample };
    let seed = opts.seed;
    let validate = opts.validate;
    let compare = opts.compare;
    let windows = opts.windows.unwrap_or(4);
    let split = opts.split.unwrap_or(true);
    // records hold one or more programs: sample records, stop at `want` programs
    let order = coverage::sample_indices(input.len(), want, seed);
    let next = AtomicUsize::new(0);
    let taken = AtomicUsize::new(0);
    let threads = opts
        .threads
        .map(|v| v.max(1))
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8));
    let trace = opts.trace;
    // big programs translate slowly (SSA over every guarded access): skip above the cap,
    // give up on one after the timeout (its thread is left to finish; the process ends soon)
    let max_bytes = opts.max_bytes;
    let timeout = std::time::Duration::from_secs(opts.timeout);
    let skipped = AtomicUsize::new(0);
    // `--lanes`: compute programs through the per-lane form too (`recomp::lower_dxil`); where it
    // translates, its DXIL size against the per-instruction form's, and the refusals ranked
    let lanes = opts.lanes;
    let lanes_tried = AtomicUsize::new(0);
    let lanes_ok = AtomicUsize::new(0);
    let lanes_bytes = AtomicUsize::new(0);
    let lanes_vs = AtomicUsize::new(0);
    let lanes_why: Mutex<HashMap<String, usize>> = Mutex::new(HashMap::new());
    // `--hash H`: only the container whose `[SHADER]` hash (FNV-64 of the container) is H, every
    // record searched; `--dump DIR`: write each program's direct DXIL (and with `--compare` the
    // HLSL path's source and DXIL) to DIR, for diffing the two (`dxc -dumpbin`)
    let only_hash = opts.hash;
    let dump_dir = opts.dump.as_ref();
    if let Some(d) = dump_dir {
        let _ = std::fs::create_dir_all(d);
    }
    let (order, want, max_bytes) = if only_hash.is_some() { ((0..input.len()).collect(), usize::MAX, 0) } else { (order, want, max_bytes) };
    // translator panics are counted, not printed (`--trace` keeps the messages)
    if !trace {
        std::panic::set_hook(Box::new(|_| {}));
    }
    let results: Mutex<Vec<(String, Sample)>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&ri) = order.get(i) else { break };
                if taken.load(Ordering::Relaxed) >= want {
                    break;
                }
                let (name, Some(blob)) = input.get(ri) else { continue };
                let blob_hash = crate::gpu::shader::fnv64(&blob);
                if only_hash.is_some_and(|h| h != blob_hash) {
                    continue;
                }
                let Some(sh) = xbox::parse(&blob) else { continue };
                for (fi, f) in sh.fssm.iter().enumerate() {
                    let Some(mode) = recomp::interface(&blob, &sh, f) else { continue };
                    for p in &f.programs {
                        if taken.fetch_add(1, Ordering::Relaxed) >= want {
                            return;
                        }
                        let code = &f.data[p.offset..p.offset + p.len];
                        if max_bytes > 0 && code.len() > max_bytes {
                            skipped.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        let wave64 = recomp::fssm_wave64(f, code);
                        let o = crate::gpu::dxil::kernel::KernelOptions { wave64, split: wave64 && split, mem_windows: windows, sampler_base: 0 };
                        if trace {
                            eprintln!("direct: {name} FSSM#{fi} ({} B, {})", code.len(), coverage::stage_name(&mode));
                        }
                        let t = std::time::Instant::now();
                        let r = {
                            let (tx, rx) = std::sync::mpsc::channel();
                            let (c, m, rodata) = (code.to_vec(), mode.clone(), f.rodata(p));
                            std::thread::spawn(move || {
                                let _ = tx.send(coverage::translate_mode(&c, &m, o, validate, &rodata));
                            });
                            rx.recv_timeout(timeout).unwrap_or_else(|_| Err(format!("timeout: over {} s", timeout.as_secs())))
                        };
                        let time = t.elapsed();
                        if let (true, recomp::Mode::Compute(cs)) = (lanes, &mode) {
                            lanes_tried.fetch_add(1, Ordering::Relaxed);
                            // under the sweep's timeout too (the thread is left to finish)
                            let (tx, rx) = std::sync::mpsc::channel();
                            let (c, csc) = (code.to_vec(), cs.clone());
                            std::thread::spawn(move || {
                                let _ = tx.send(recomp::lower_dxil::compute_with(&c, &csc, o));
                            });
                            match rx.recv_timeout(timeout).unwrap_or_else(|_| Err(format!("timeout: over {} s", timeout.as_secs()))) {
                                Ok(k) => {
                                    lanes_ok.fetch_add(1, Ordering::Relaxed);
                                    lanes_bytes.fetch_add(k.dxil.len(), Ordering::Relaxed);
                                    lanes_vs.fetch_add(r.as_ref().map_or(0, |d| d.len()), Ordering::Relaxed);
                                    if trace {
                                        eprintln!("per-lane: {name} FSSM#{fi}: {} B, per-instruction {:?} B", k.dxil.len(), r.as_ref().map(|d| d.len()));
                                    }
                                }
                                Err(e) => *lanes_why.lock().unwrap().entry(survey_key(&e)).or_default() += 1,
                            }
                        }
                        let dump = |suffix: &str, bytes: &[u8]| {
                            if let Some(d) = &dump_dir {
                                let _ = std::fs::write(d.join(format!("{blob_hash:016x}_f{fi}_{:x}.{suffix}", p.offset)), bytes);
                            }
                        };
                        dump("guest.bin", code);
                        match &r {
                            Ok(dxil) => dump("direct.dxil", dxil),
                            Err(e) => dump("direct.err.txt", e.as_bytes()),
                        }
                        let hlsl_size = (compare && r.is_ok())
                            .then(|| {
                                let profile = match mode {
                                    recomp::Mode::Vertex(_) => "vs_6_6",
                                    recomp::Mode::Pixel(_) => "ps_6_6",
                                    _ => "cs_6_6",
                                };
                                let opt = recomp::Options { mode: mode.clone(), wave64, split_wave64: wave64 && split, mem_windows: windows, rodata: f.rodata(p), ..Default::default() };
                                let t = recomp::translate(code, &opt).ok().filter(|t| t.complete())?;
                                dump("hlsl", t.hlsl.as_bytes());
                                let d = recomp::dxc::compile(&t.hlsl, "main", profile, &[]).ok()?;
                                dump("hlsl.dxil", &d);
                                Some(d.len())
                            })
                            .flatten();
                        let sample = Sample { stage: coverage::stage_name(&mode), result: r.map(|d| d.len()), time, hlsl_size };
                        results.lock().unwrap().push((format!("{name} FSSM#{fi}"), sample));
                    }
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by(|a, b| a.0.cmp(&b.0));
    let mut rep = Report::default();
    for (name, s) in &results {
        rep.add(name, s);
    }
    if json {
        println!("{}", rep.json(top));
    } else {
        println!("{} programs from {} sampled records (seed {seed}; {} over {max_bytes} B skipped){}{}", results.len(), order.len().min(input.len()), skipped.load(Ordering::Relaxed), if validate { ", validated" } else { "" }, if compare { ", compared with HLSL+DXC" } else { "" });
        if lanes {
            let mut why: Vec<(String, usize)> = lanes_why.into_inner().unwrap().into_iter().collect();
            why.sort_by(|a, b| b.1.cmp(&a.1));
            why.truncate(top);
            println!("per-lane form: {} of {} compute programs; where it translates, {} B against {} B per instruction; refused for: {why:?}", lanes_ok.load(Ordering::Relaxed), lanes_tried.load(Ordering::Relaxed), lanes_bytes.load(Ordering::Relaxed), lanes_vs.load(Ordering::Relaxed));
        }
        print!("{}", rep.text(top));
        println!("time {:.1} s", t0.elapsed().as_secs_f64());
    }
    0
}

/// A survey reason without its program's numbers: registers as `sN`, other numbers as `N`
/// (an `s_setreg`'s hardware register is kept), at most eight words.
pub(super) fn survey_key(r: &str) -> String {
    let r = r.split(" (").next().unwrap_or(r);
    let words: Vec<&str> = r.split_whitespace().collect();
    let mut out: Vec<String> = Vec::new();
    for (i, raw) in words.iter().enumerate() {
        let w = raw.trim_end_matches([':', ',']);
        let digits = |x: &str| !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit());
        let w = if w.strip_prefix('s').is_some_and(digits) {
            "sN".to_string()
        } else if digits(w) && !(i > 0 && words[i - 1] == "hwreg") {
            "N".to_string()
        } else {
            w.to_string()
        };
        out.push(if raw.ends_with(':') { format!("{w}:") } else { w });
        if out.len() == 8 {
            break;
        }
    }
    out.join(" ")
}

/// A per-lane refusal no instruction lowering removes (the CFG, masks across joins, lanes
/// elsewhere, the group shape), as opposed to an instruction the per-lane form lacks.
pub(super) fn survey_structural(r: &str) -> bool {
    [
        "2-D / 3-D",
        "elsewhere",
        "read as a number",
        "read as a mask",
        "across two masks",
        "successors",
        "unsupported branch",
        "neither a number nor a mask",
        "empty program",
        "lane conditions",
        "indirect jump",
        "branch to the entry",
        "irreducible",
        "no fixpoint",
        "cannot decode",
    ]
    .iter()
    .any(|w| r.contains(w))
}

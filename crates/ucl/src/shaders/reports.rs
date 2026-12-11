//! Compiling samples with DXC, and the report of a corpus.
use super::*;

/// Compile the kept HLSL samples with DXC on all cores: (ok, failures with the first error line).
fn compile_samples(samples: &[(String, String, &'static str)]) -> (usize, Vec<String>) {
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let times: Mutex<Vec<(f64, usize, String)>> = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let parts: Vec<(usize, Vec<String>)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let (mut ok, mut bad) = (0usize, Vec::new());
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some((name, hlsl, profile)) = samples.get(i) else { break };
                        let t0 = std::time::Instant::now();
                        match recomp::dxc::compile(hlsl, "main", profile, &[]) {
                            Ok(_) => ok += 1,
                            Err(e) => bad.push(format!("{name}: {}", e.lines().find(|l| l.contains("error")).unwrap_or(e.as_str()))),
                        }
                        times.lock().unwrap().push((t0.elapsed().as_secs_f64(), hlsl.len(), name.clone()));
                        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if n % 100 == 0 {
                            eprintln!("DXC: {n}/{}", samples.len());
                        }
                    }
                    (ok, bad)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let ok = parts.iter().map(|p| p.0).sum();
    let mut t = times.into_inner().unwrap();
    t.sort_by(|a, b| a.0.total_cmp(&b.0));
    if !t.is_empty() {
        let q = |f: f64| t[((t.len() - 1) as f64 * f) as usize].0;
        let sum: f64 = t.iter().map(|x| x.0).sum();
        eprintln!(
            "DXC time per shader: median {:.2} s, p90 {:.2} s, max {:.2} s, sum {:.0} s (threads: in parallel)",
            q(0.5),
            q(0.9),
            q(1.0),
            sum
        );
        for (secs, len, name) in t.iter().rev().take(5) {
            eprintln!("  {secs:.1} s, HLSL {} KB: {name}", len / 1024);
        }
    }
    (ok, parts.into_iter().flat_map(|p| p.1).collect())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn print(path: &Path, what: &str, agg: Agg, top: usize, json: bool, t0: std::time::Instant, compile: usize) -> i32 {
    let rc = &agg.rc;
    let compiled = if compile > 0 && !rc.samples.is_empty() { Some(compile_samples(&rc.samples)) } else { None };
    let mut missing: Vec<(&String, &(usize, usize))> = rc.missing.iter().collect();
    missing.sort_by(|a, b| b.1 .1.cmp(&a.1 .1).then_with(|| a.0.cmp(b.0)));
    let ranked = agg.insts.sorted();
    let ks: Vec<usize> = [10, 25, 50, 75, 100, 150, 200, 300].into_iter().filter(|&k| k < ranked.len()).chain([ranked.len()]).collect();
    let order = by_shader_count(&agg, &ranked);
    let cov = coverage(&agg, &order, &ks);
    let n_xbox = agg.sets.len();
    let total_inst = agg.insts.instructions.max(1);

    if json {
        let mnemonics: Vec<serde_json::Value> = ranked
            .iter()
            .map(|(m, c)| serde_json::json!({ "mnemonic": m, "count": c, "shaders": agg.shader_count.get(m).copied().unwrap_or(0) }))
            .collect();
        let v = serde_json::json!({
            "path": path.display().to_string(),
            "source": what,
            "shaders": agg.total,
            "inflate_errors": agg.inflate_errors,
            "by_kind": agg.by_kind,
            "by_dxil_stage": agg.by_stage,
            "by_hw_stage": agg.by_hw,
            "fssm": agg.fssm,
            "programs": agg.programs,
            "embedded_data_blocks": agg.data_blocks,
            "fssm_without_code": agg.no_code,
            "parse_problems": agg.failed_count,
            "parse_problem_examples": agg.failed,
            "unusual": agg.odd_count,
            "unusual_examples": agg.odd,
            "instructions": agg.insts.instructions,
            "undecoded_dwords": agg.insts.undecoded,
            "distinct_mnemonics": ranked.len(),
            "implementation_order": order,
            "coverage_top_k": cov.iter().map(|(k, c)| serde_json::json!({ "k": k, "shaders": c })).collect::<Vec<_>>(),
            "mnemonics": mnemonics,
            "recomp": agg.recomp_on.then(|| serde_json::json!({
                "programs": rc.programs,
                "complete": rc.complete,
                "wave32_programs": rc.wave32,
                "translate_errors": rc.errors,
                "translate_error_examples": rc.error_examples,
                "hlsl_bytes": rc.hlsl_bytes,
                "missing": missing.iter().map(|(m, (n, p))| serde_json::json!({
                    "mnemonic": m, "instructions": n, "programs": p, "sole_blocker": rc.sole.get(*m).copied().unwrap_or(0)
                })).collect::<Vec<_>>(),
                "dxc_compiled": compiled.as_ref().map(|c| c.0),
                "dxc_failed": compiled.as_ref().map(|c| c.1.clone()),
            })),
            "seconds": t0.elapsed().as_secs_f64(),
        });
        println!("{}", serde_json::to_string_pretty(&v).unwrap());
        return 0;
    }

    println!("{} – {what}", path.display());
    println!("shaders: {}{}", agg.total, if agg.inflate_errors > 0 { format!(" (+{} records could not be unpacked)", agg.inflate_errors) } else { String::new() });
    println!("formats: {}", fmt_map(&agg.by_kind));
    if n_xbox == 0 {
        println!("no console containers (xbox-native)");
        return 0;
    }
    println!("stages (DXIL): {}", fmt_map(&agg.by_stage));
    println!("FSSM variants by hardware stage: {}", fmt_map(&agg.by_hw));
    println!("FSSM: {}, programs: {}, data blocks in code: {}, FSSM without code: {}", agg.fssm, agg.programs, agg.data_blocks, agg.no_code);
    println!(
        "RDNA2 instructions: {}, undecoded dwords: {} ({:.4}%), distinct mnemonics: {}",
        agg.insts.instructions,
        agg.insts.undecoded,
        agg.insts.undecoded as f64 * 100.0 / (agg.insts.instructions + agg.insts.undecoded).max(1) as f64,
        ranked.len()
    );
    if agg.failed_count > 0 {
        println!("parse problems: {} containers, e.g.:", agg.failed_count);
        for f in &agg.failed {
            println!("  {f}");
        }
    }
    if agg.odd_count > 0 {
        println!("unusual: {} containers (several programs in an FSSM or undecoded dwords), e.g.:", agg.odd_count);
        for o in agg.odd.iter().take(10) {
            println!("  {o}");
        }
    }
    println!("coverage: shaders made up only of the first K mnemonics (order: number of shaders it appears in):");
    for (k, c) in &cov {
        let last = order.get(k.saturating_sub(1)).map(String::as_str).unwrap_or("");
        println!("  K = {k:>4}: {c:>6} / {n_xbox} ({:>5.1}%)   K-th: {last}", *c as f64 * 100.0 / n_xbox as f64);
    }
    println!("top {} mnemonics (count, % of instructions, cumulative %, number of shaders):", top.min(ranked.len()));
    let mut cum = 0u64;
    for (i, (m, c)) in ranked.iter().take(top).enumerate() {
        cum += c;
        let sc = agg.shader_count.get(m).copied().unwrap_or(0);
        println!(
            "  {:>4}. {m:<34} {c:>10} {:>6.2}% {:>6.2}%  {sc:>6} ({:.0}%)",
            i + 1,
            *c as f64 * 100.0 / total_inst as f64,
            cum as f64 * 100.0 / total_inst as f64,
            sc as f64 * 100.0 / n_xbox as f64
        );
    }
    if agg.iface_on {
        let i = &agg.iface;
        println!("interface (hypotheses):");
        println!(
            "  PS: {} programs with v_interp; attributes ⊆ ISG1 registers: {}, = ISG1 registers: {}, attribute < number of non-SV elements (rank): {}",
            i.ps, i.ps_in_regs, i.ps_eq_regs, i.ps_rank
        );
        for e in &i.ps_examples {
            println!("    {e}");
        }
        println!(
            "  PS: SPI_PS_INPUT_ENA from FSSM+0x248 explains the v_interp I/J: {} / {}, all VGPRs read before write fit the layout: {} / {}",
            i.ps_ena_ij, i.ps, i.ps_ena_reads, i.ps
        );
        for e in &i.ps_ena_examples {
            println!("    {e}");
        }
        println!(
            "  VS: {} programs; exp param ⊆ OSG1 registers: {}, = OSG1 registers: {}, param < number of non-SV elements (rank): {}",
            i.vs, i.vs_param_in_regs, i.vs_param_eq, i.vs_rank
        );
        for e in &i.vs_param_examples {
            println!("    {e}");
        }
        println!(
            "  VS inputs (VGPRs ≥ v4 read before write): {} programs; matching v4+4·register: {}, with consecutive attributes packed: {}",
            i.vs_inputs, i.vs_in_vec4, i.vs_in_packed
        );
        for e in &i.vs_input_examples {
            println!("    {e}");
        }
        println!("  inputs by stage (API hardware stage: register read before write → number of programs; exports; s_sendmsg):");
        let sreg = |r: u64| match r {
            106 => "vcc_lo".to_string(),
            107 => "vcc_hi".to_string(),
            124 => "m0".to_string(),
            126 => "exec_lo".to_string(),
            127 => "exec_hi".to_string(),
            r => format!("s{r}"),
        };
        let tgt = |t: u64| match t {
            0..=7 => format!("mrt{t}"),
            8 => "mrtz".into(),
            9 => "null".into(),
            12..=15 => format!("pos{}", t - 12),
            20 => "prim".into(),
            32..=63 => format!("param{}", t - 32),
            t => format!("tgt{t}"),
        };
        for (k, e) in &i.inputs {
            let pct = |n: usize| n * 100 / e.programs.max(1);
            let list = |m: &BTreeMap<u64, usize>, f: &dyn Fn(u64) -> String| {
                m.iter().filter(|(_, &n)| pct(n) >= 1).map(|(r, &n)| format!("{} {}%", f(*r), pct(n))).collect::<Vec<_>>().join(", ")
            };
            println!("    {k}: {} programs", e.programs);
            println!("      VGPR: {}", list(&e.vgpr, &|r| format!("v{r}")));
            println!("      SGPR: {}", list(&e.sgpr, &sreg));
            println!("      exp: {}", list(&e.exports, &tgt));
            println!("      sendmsg: {}", list(&e.sendmsg, &|m| m.to_string()));
            let mut ps: Vec<_> = e.psv.iter().collect();
            ps.sort_by(|a, b| b.1.cmp(a.1));
            println!("      PSV0: {}", ps.iter().take(6).map(|(k, n)| format!("{k}: {n}")).collect::<Vec<_>>().join("; "));
            let mut fu: Vec<_> = e.first_use.iter().collect();
            fu.sort_by(|a, b| a.0.split(':').next().cmp(&b.0.split(':').next()).then(b.1.cmp(a.1)));
            let mut shown: BTreeMap<String, usize> = BTreeMap::new();
            for (k, n) in fu {
                let reg = k.split(':').next().unwrap_or("").to_string();
                let c = shown.entry(reg).or_default();
                if *c < 4 && *n * 100 >= e.programs {
                    println!("      first use {k}  ({n})");
                }
                *c += 1;
            }
        }
        println!("  VS input layout (smallest base B: inputs ⊆ B + 4·register + component): {}", fmt_map(&i.vs_base));
    }
    if agg.recomp_on {
        println!(
            "recompiler (kernel mode): programs {}, fully translated {} ({:.1}%), translation errors {}, wave32: {}, HLSL: {:.1} MB",
            rc.programs,
            rc.complete,
            rc.complete as f64 * 100.0 / rc.programs.max(1) as f64,
            rc.errors,
            rc.wave32,
            rc.hlsl_bytes as f64 / 1048576.0
        );
        for e in &rc.error_examples {
            println!("  error: {e}");
        }
        for (m, (n, c)) in &rc.by_mode {
            println!("  mode {m}: {n} programs, complete {c} ({:.1}%)", *c as f64 * 100.0 / (*n).max(1) as f64);
        }
        println!("missing instructions (number of programs; programs it blocks as the only missing one; occurrences):");
        for (m, (n, p)) in missing.iter().take(top) {
            println!("  {m:<34} {p:>6} {:>6} {n:>9}", rc.sole.get(*m).copied().unwrap_or(0));
        }
        let mut why: Vec<(&String, &usize)> = rc.why.iter().collect();
        why.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        println!("reasons (instruction: reason → number of programs):");
        for (k, v) in why.iter().take(top) {
            println!("  {k:<60} {v:>6}");
        }
        println!(
            "VS/PS and the wave size (the driver picks it): wave32 {} (handled – the halves of a 64-wide wave run separately), wave64 {}; hazards in 32-thread waves: {:?}; reads of lanes ≥ 32 resolved (32-lane GPUs): {:?}",
            rc.graphics_wave32, rc.graphics_wave64, rc.wave_hazards, rc.wave_resolved
        );
        let c = &rc.cs_forms;
        let mut why: Vec<_> = rc.cs_lane_why.iter().collect();
        why.sort_by(|a, b| b.1.cmp(a.1));
        println!(
            "compute programs, direct DXIL: {} tried; per-lane form {} ok, per-instruction form (#1426) {} ok; where both are ok ({}): per-lane {} KB, per-instruction {} KB of DXIL; per-lane refused for: {:?}",
            c[0], c[1], c[2], c[3], c[4] / 1024, c[5] / 1024, &why[..why.len().min(15)]
        );
        for (st, f) in &rc.forms {
            println!(
                "{st} programs, every refusal: {} tried ({} wave64); per-lane ok {}, per-instruction ok {}, both {}; per-lane refused for instructions only {} (per-instruction ok on {} of them); lane-mask analysis refused {}",
                f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]
            );
        }
        for (title, m) in [
            ("per-lane reasons (stage | reason → programs; [S] structural)", &rc.lane_every),
            ("the only structural reason of a program (stage | reason → programs)", &rc.lane_sole),
            ("per-instruction form (#1426) refused (stage | first line → programs)", &rc.inst_why),
        ] {
            let mut v: Vec<_> = m.iter().collect();
            v.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
            println!("{title}:");
            for (k, n) in v.iter().take(top.max(40)) {
                let tag = if survey_structural(k.split(" | ").nth(1).unwrap_or("")) { "[S] " } else { "" };
                println!("  {n:>6}  {tag}{k}");
            }
        }
        let l = &rc.lanes;
        println!(
            "lane masks (direct DXIL, no EXEC emulation): analysed {} of {} programs, {} with no guard left; vector instructions {}, still guarded {} ({:.1}%); branches per lane {}, uniform {}; not analysed: {:?}",
            l[0],
            rc.programs,
            l[1],
            l[2],
            l[3],
            l[3] as f64 * 100.0 / l[2].max(1) as f64,
            l[4],
            l[5],
            rc.lanes_failed
        );
        if let Some((x, hlsl, profile)) = &rc.example {
            println!("example:
{x}");
            match recomp::dxc::compile(hlsl, "main", profile, &[]) {
                Ok(b) => println!("DXC ({profile}): OK, {} B DXIL", b.len()),
                Err(e) => println!("DXC ({profile}): {}", e.split("--- HLSL ---").next().unwrap_or("").trim()),
            }
            if let Ok(path) = std::env::var("UCL_EXAMPLE_HLSL") {
                let _ = std::fs::write(&path, hlsl);
                println!("HLSL saved: {path}");
            }
        }
        if let Some((ok, bad)) = &compiled {
            println!("DXC (vs/ps/cs_6_6) on a sample of complete translations: {ok} OK, {} errors", bad.len());
            for b in bad.iter().take(10) {
                println!("  {b}");
            }
        }
    }
    println!("time: {:.1} s", t0.elapsed().as_secs_f64());
    0
}

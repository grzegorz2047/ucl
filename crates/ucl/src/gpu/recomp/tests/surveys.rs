use super::*;

/// `UCL_BLOB=<console CS container>`: HLSL size and shape of its translation.
#[test]
#[ignore]
fn blob_hlsl_shape() {
    let Some(p) = std::env::var_os("UCL_BLOB") else { return };
    let blob = std::fs::read(p).unwrap();
    let (h, _) = super::super::pso::console_to_hlsl(&blob, super::super::pso::Stage::Compute).unwrap();
    println!("HLSL {} KB, pc-dispatch: {}, if: {}, for(;;): {}", h.len() / 1024, h.matches("pc ==").count(), h.matches("if (!(").count(), h.matches("for (;;)").count());
    if let Some(out) = std::env::var_os("UCL_HLSL_OUT") {
        std::fs::write(out, &h).unwrap();
    }
}

/// `UCL_BLOB=<console CS>` `UCL_DXC_ARGS="-O3"`: DXC time and DXIL size for its HLSL (this
/// process is capped at 8 GB of commit).
#[test]
#[ignore]
fn blob_dxc_cost() {
    let Some(p) = std::env::var_os("UCL_BLOB") else { return };
    unsafe {
        use windows_sys::Win32::System::JobObjects::*;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        info.ProcessMemoryLimit = 8 << 30;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info as *const _ as *const _, std::mem::size_of_val(&info) as u32);
        AssignProcessToJobObject(job, GetCurrentProcess());
    }
    let blob = std::fs::read(p).unwrap();
    let (h, profile) = super::super::pso::console_to_hlsl(&blob, super::super::pso::Stage::Compute).unwrap();
    let args = std::env::var("UCL_DXC_ARGS").unwrap_or_default();
    let extra: Vec<&str> = args.split_whitespace().collect();
    let t0 = std::time::Instant::now();
    let r = super::super::dxc::compile(&h, "main", profile, &extra);
    println!("HLSL {} KB, DXC {args}: {:.1} s → {}", h.len() / 1024, t0.elapsed().as_secs_f32(), match r {
        Ok(b) => format!("DXIL {} KB", b.len() / 1024),
        Err(e) => format!("error: {}", e.chars().take(200).collect::<String>()),
    });
}

/// `UCL_RAW=<file of raw RDNA2 code>`: its disassembly (reverse-engineering helper).
#[test]
#[ignore]
fn raw_rdna2_listing() {
    let Some(p) = std::env::var_os("UCL_RAW") else { return };
    let code = std::fs::read(p).unwrap();
    for l in crate::gpu::rdna2::disassemble(&code, 0, false) {
        println!("  {:06x}: {}", l.pc, l.text);
    }
}

/// Every FSSM variant of the pack through the translator (no GPU): how many translate
/// completely, per stage, and which instructions are missing (weighted by shaders).
/// `UCL_SAMPLE_RPF=…\shaders.rpf`, `UCL_SURVEY_EVERY=N` (every N-th record, default 1),
/// `UCL_SURVEY_FIND=text` (only records whose name contains it), `UCL_SURVEY_SKIP=a|b` (leave out
/// records whose name contains one of these), `UCL_SURVEY_TRACE=1` (start / time / result per program);
/// `UCL_SURVEY_DXC=1` also compiles each one with DXC (4 threads, process capped at 8 GB):
/// failures and compile times.
#[test]
#[ignore]
fn retail_translation_survey() {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let Ok(path) = std::env::var("UCL_SAMPLE_RPF") else { return };
    let every: usize = std::env::var("UCL_SURVEY_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let data = std::fs::read(path).unwrap();
    // UCL_SURVEY_SEED=<n> or "random": a random 1/every of the records (splitmix64), else every N-th
    let seed = std::env::var("UCL_SURVEY_SEED").ok().map(|v| {
        v.parse::<u64>().unwrap_or_else(|_| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64))
    });
    let mix = |mut z: u64| {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut all = crate::gpu::pack::scan(&data, 0x40);
    if let Ok(find) = std::env::var("UCL_SURVEY_FIND") {
        all.retain(|r| r.name.contains(&find));
        println!("{} records whose name contains {find:?}", all.len());
    }
    if let Ok(skip) = std::env::var("UCL_SURVEY_SKIP") {
        all.retain(|r| !skip.split('|').any(|s| !s.is_empty() && r.name.contains(s)));
        println!("{} records after skipping {skip:?}", all.len());
    }
    let records: Vec<_> = match seed {
        Some(sd) => {
            println!("random sample: seed {sd}");
            all.into_iter().enumerate().filter(|(i, _)| mix(sd ^ (*i as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)) % every as u64 == 0).map(|(_, r)| r).collect()
        }
        None => all.into_iter().step_by(every).collect(),
    };
    #[derive(Default)]
    struct Acc {
        // stage → (variants, complete)
        stages: BTreeMap<String, (usize, usize)>,
        // "mnemonic: reason" → shaders
        missing: BTreeMap<String, usize>,
        // error / no interface → shaders (with one example name)
        errors: BTreeMap<String, (usize, String)>,
        instructions: usize,
        // DXC: seconds per variant, failures "stage: first line" → (count, example)
        dxc_times: Vec<(f64, String)>,
        // DXC seconds / variants: fully structured, with `pc` guards
        dxc_structured: (f64, usize),
        dxc_hybrid: (f64, usize),
        hybrid: usize,
        hybrid_names: Vec<(usize, String)>,
        dxc_errors: BTreeMap<String, (usize, String)>,
    }
    let with_dxc = std::env::var_os("UCL_SURVEY_DXC").is_some() && super::super::dxc::location().is_ok();
    if with_dxc {
        unsafe {
            use windows_sys::Win32::System::JobObjects::*;
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
            info.ProcessMemoryLimit = 8 << 30;
            SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info as *const _ as *const _, std::mem::size_of_val(&info) as u32);
            AssignProcessToJobObject(job, GetCurrentProcess());
        }
    }
    let workers = if with_dxc { 4 } else { std::thread::available_parallelism().map_or(4, |n| n.get()) };
    let acc = Mutex::new(Acc::default());
    let next = AtomicUsize::new(0);
    let t0 = std::time::Instant::now();
    std::panic::set_hook(Box::new(|_| {}));
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(r) = records.get(i) else { break };
                let Some(blob) = crate::gpu::pack::inflate(&data, r) else { continue };
                let Some(sh) = crate::gpu::xbox::parse(&blob) else { continue };
                for f in &sh.fssm {
                    let hw = f.stages.first().map_or(0, |s| s.hw);
                    let stage = format!("{} ({})", sh.stage, crate::gpu::xbox::hw_stage_name(hw));
                    let res = std::panic::catch_unwind(|| -> Result<(super::super::Translation, &'static str), String> {
                        let mode = super::super::interface(&blob, &sh, f).ok_or("no interface")?;
                        let profile = match &mode {
                            Mode::Vertex(_) => "vs_6_6",
                            Mode::Pixel(_) => "ps_6_6",
                            // MS (NGG) and GS run as compute shaders feeding a pass-through mesh shader
                            Mode::Compute(_) | Mode::Mesh(_) | Mode::Geometry(_) | Mode::Kernel => "cs_6_6",
                        };
                        let p = f.programs.first().ok_or("FSSM without a program")?;
                        let code = &f.data[p.offset..p.offset + p.len];
                        // UCL_SURVEY_WINDOWS=N: translate for N memory windows (above 4 GiB)
                        let mem_windows = std::env::var("UCL_SURVEY_WINDOWS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
                        let trace = std::env::var_os("UCL_SURVEY_TRACE").is_some();
                        if trace {
                            eprintln!("translate start {} ({} B)", r.name, code.len());
                        }
                        let t1 = std::time::Instant::now();
                        let t = super::super::translate(code, &Options { mode, wave64: super::super::detect_wave64(code), mem_windows, ..Default::default() });
                        if trace {
                            let state = match &t {
                                Ok(t) if t.complete() => "complete".to_string(),
                                Ok(t) => format!("partial {:?}", t.unsupported_why.keys().collect::<Vec<_>>()),
                                Err(e) => format!("error {e}"),
                            };
                            eprintln!("translate done {} {:.2} s {state}", r.name, t1.elapsed().as_secs_f64());
                        }
                        Ok((t?, profile))
                    });
                    // DXC outside the lock
                    let guarded = matches!(&res, Ok(Ok((t, _))) if t.hlsl.contains("pc =="));
                    // UCL_SURVEY_ONLY=a|b: DXC only for programs whose HLSL contains one of these
                    let only = std::env::var("UCL_SURVEY_ONLY").ok();
                    let wanted = |h: &str| only.as_ref().is_none_or(|o| o.split('|').any(|x| h.contains(x)));
                    let dxc = match (&res, with_dxc) {
                        (Ok(Ok((t, profile))), true) if wanted(&t.hlsl) => {
                            if std::env::var_os("UCL_SURVEY_TRACE").is_some() {
                                eprintln!("dxc start {} ({} KB)", r.name, t.hlsl.len() / 1024);
                            }
                            let t1 = std::time::Instant::now();
                            // UCL_DXC_ARGS="-O1 …": extra DXC arguments (comparing optimisation levels)
                            let args = std::env::var("UCL_DXC_ARGS").unwrap_or_default();
                            let args: Vec<&str> = args.split_whitespace().collect();
                            let r = super::super::dxc::compile(&t.hlsl, "main", profile, &args);
                            // the specific message (validation failures list it after "validation errors")
                            let first = |e: &str| {
                                e.lines().find(|l| l.contains("error") && !l.contains("validation errors")).or_else(|| e.lines().find(|l| l.contains("error"))).unwrap_or(e.lines().next().unwrap_or("")).to_string()
                            };
                            Some((t1.elapsed().as_secs_f64(), r.err().map(|e| first(&e))))
                        }
                        _ => None,
                    };
                    let mut a = acc.lock().unwrap();
                    let e = a.stages.entry(stage.clone()).or_default();
                    e.0 += 1;
                    let error = |a: &mut Acc, msg: String| {
                        let x = a.errors.entry(format!("{stage}: {msg}")).or_insert((0, r.name.clone()));
                        x.0 += 1;
                    };
                    a.hybrid += guarded as usize;
                    if let (true, Ok(Ok((t, _)))) = (guarded, &res) {
                        a.hybrid_names.push((t.instructions, r.name.clone()));
                    }
                    if let Some((secs, err)) = dxc {
                        a.dxc_times.push((secs, r.name.clone()));
                        let b = if guarded { &mut a.dxc_hybrid } else { &mut a.dxc_structured };
                        b.0 += secs;
                        b.1 += 1;
                        if let Some(e) = err {
                            // drop the file:line:col prefix so equal errors group
                            let e = e.split("error:").nth(1).unwrap_or(&e).trim().to_string();
                            let x = a.dxc_errors.entry(format!("{stage}: {e}")).or_insert((0, r.name.clone()));
                            x.0 += 1;
                        }
                    }
                    match res {
                        Ok(Ok((t, _))) => {
                            a.instructions += t.instructions;
                            if t.complete() {
                                a.stages.get_mut(&stage).unwrap().1 += 1;
                            }
                            for k in t.unsupported_why.keys() {
                                *a.missing.entry(k.clone()).or_default() += 1;
                            }
                        }
                        Ok(Err(m)) => error(&mut a, m),
                        Err(_) => error(&mut a, "translator panic".into()),
                    }
                }
            });
        }
    });
    let _ = std::panic::take_hook();
    let a = acc.into_inner().unwrap();
    let (all, done): (usize, usize) = a.stages.values().fold((0, 0), |s, v| (s.0 + v.0, s.1 + v.1));
    println!("records: {} (1 in {every}), FSSM variants: {all}, fully translated: {done} ({:.1}%), instructions: {}, time {:.1} s", records.len(), 100.0 * done as f64 / all.max(1) as f64, a.instructions, t0.elapsed().as_secs_f64());
    println!("with pc blocks (not fully structured): {} / {all}", a.hybrid);
    let mut hn = a.hybrid_names;
    hn.sort();
    println!("  smallest: {:?}", hn.iter().take(6).collect::<Vec<_>>());
    for (st, (n, ok)) in &a.stages {
        println!("  {st:<14} {ok:>6} / {n:<6} ({:.1}%)", 100.0 * *ok as f64 / (*n).max(1) as f64);
    }
    let mut missing: Vec<_> = a.missing.into_iter().collect();
    missing.sort_by(|x, y| y.1.cmp(&x.1));
    println!("missing instructions (in how many variants):");
    for (k, n) in missing.iter().take(40) {
        println!("  {n:>6}  {k}");
    }
    let mut errors: Vec<_> = a.errors.into_iter().collect();
    errors.sort_by(|x, y| y.1 .0.cmp(&x.1 .0));
    println!("errors:");
    for (k, (n, ex)) in errors.iter().take(20) {
        println!("  {n:>6}  {k}   (e.g. {ex})");
    }
    if with_dxc {
        let mut t = a.dxc_times;
        t.sort_by(|x, y| x.0.total_cmp(&y.0));
        let q = |f: f64| t.get(((t.len() as f64 * f) as usize).min(t.len().saturating_sub(1))).map_or(0.0, |x| x.0);
        let failed: usize = a.dxc_errors.values().map(|v| v.0).sum();
        println!(
            "DXC structured: {} variants, {:.0} s (mean {:.2} s); with pc blocks: {} variants, {:.0} s (mean {:.2} s)",
            a.dxc_structured.1,
            a.dxc_structured.0,
            a.dxc_structured.0 / a.dxc_structured.1.max(1) as f64,
            a.dxc_hybrid.1,
            a.dxc_hybrid.0,
            a.dxc_hybrid.0 / a.dxc_hybrid.1.max(1) as f64
        );
        println!("DXC: {} compiled, {failed} errors; time median {:.2} s, p90 {:.2} s, max {:.1} s ({}), total {:.0} s", t.len(), q(0.5), q(0.9), t.last().map_or(0.0, |x| x.0), t.last().map_or("", |x| x.1.as_str()), t.iter().map(|x| x.0).sum::<f64>());
        for (secs, name) in t.iter().rev().take(10) {
            println!("  {secs:>6.2} s  {name}");
        }
        let mut errs: Vec<_> = a.dxc_errors.into_iter().collect();
        errs.sort_by(|x, y| y.1 .0.cmp(&x.1 .0));
        for (k, (n, ex)) in errs.iter().take(20) {
            println!("  {n:>6}  {k}   (e.g. {ex})");
        }
    }
}

/// Shape of the HLSL and DXC cost of named retail shaders (reverse engineering of compile
/// times): `UCL_SAMPLE_RPF`, `UCL_NAMES=a,b` (substring of the record name), `UCL_DXC_ARGS`,
/// `UCL_HLSL_OUT=<folder>` (writes the HLSL). The process is capped at 8 GB.
#[test]
#[ignore]
fn retail_shader_cost() {
    let (Ok(path), Ok(names)) = (std::env::var("UCL_SAMPLE_RPF"), std::env::var("UCL_NAMES")) else { return };
    unsafe {
        use windows_sys::Win32::System::JobObjects::*;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        info.ProcessMemoryLimit = 8 << 30;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info as *const _ as *const _, std::mem::size_of_val(&info) as u32);
        AssignProcessToJobObject(job, GetCurrentProcess());
    }
    let args = std::env::var("UCL_DXC_ARGS").unwrap_or_default();
    let extra: Vec<&str> = args.split_whitespace().collect();
    let data = std::fs::read(path).unwrap();
    for r in crate::gpu::pack::scan(&data, 0x40) {
        if !names.split(',').any(|n| !n.is_empty() && r.name.contains(n)) {
            continue;
        }
        let Some(blob) = crate::gpu::pack::inflate(&data, &r) else { continue };
        let Some(sh) = crate::gpu::xbox::parse(&blob) else { continue };
        // effect-qualified names (`effect:CS_…`) are not file names (`:` opens an NTFS stream)
        let stem = r.name.replace(['/', '\\', ':'], "_");
        for f in &sh.fssm {
            let Some(mode) = super::super::interface(&blob, &sh, f) else { continue };
            let profile = match &mode {
                Mode::Vertex(_) => "vs_6_6",
                Mode::Pixel(_) => "ps_6_6",
                _ => "cs_6_6",
            };
            let p = f.programs[0];
            let code = &f.data[p.offset..p.offset + p.len];
            let t = super::super::translate(code, &Options { mode, wave64: super::super::detect_wave64(code), ..Default::default() }).unwrap();
            let owned = t.hlsl.clone();
            let h = &owned;
            if let Ok(dir) = std::env::var("UCL_HLSL_OUT") {
                let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{stem}.hlsl")), h);
                eprintln!("HLSL written: {} ({} KB)", r.name, h.len() / 1024);
            }
            let t0 = std::time::Instant::now();
            let r2 = super::super::dxc::compile(h, "main", profile, &extra);
            let secs = t0.elapsed().as_secs_f64();
            if let (Err(_), Ok(dir)) = (&r2, std::env::var("UCL_HLSL_OUT")) {
                let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{stem}.failed.hlsl")), h);
            }
            println!(
                "{} [{profile}] instructions {}, HLSL {} KB, lines {}, pc-dispatch {}, if {}, for(;;) {}, select {} → DXC {:.2} s, {}",
                r.name,
                t.instructions,
                h.len() / 1024,
                h.lines().count(),
                h.matches("pc ==").count(),
                h.matches("if (").count(),
                h.matches("for (;;)").count(),
                h.matches("select(").count(),
                secs,
                r2.as_ref().map(|b| format!("DXIL {} KB", b.len() / 1024)).unwrap_or_else(|e| e.lines().next().unwrap_or("").to_string())
            );
            if let Ok(dir) = std::env::var("UCL_HLSL_OUT") {
                let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{stem}.hlsl")), h);
            }
        }
    }
}

/// ISA coverage: every instruction the decoder knows (RDNA2 spec + console extensions), one
/// at a time with zero operands, through the translator (compute kernel mode, then pixel
/// mode for graphics-only ones). Per encoding: translated / all, and the missing ones.
#[test]
#[ignore]
fn isa_coverage() {
    use crate::gpu::rdna2::{all_instructions, encode};
    use crate::gpu::rdna2_spec::ENCODINGS;
    use std::collections::BTreeMap;
    let mut per_enc: BTreeMap<&str, (usize, usize, Vec<&str>)> = BTreeMap::new();
    let try_mode = |code: &[u8], mode: Mode| match translate(code, &Options { mode, ..Default::default() }) {
        Ok(t) => t.complete(),
        Err(_) => false,
    };
    std::panic::set_hook(Box::new(|_| {}));
    for inst in all_instructions() {
        // the first plain encoding (not an SDWA / DPP / literal variant)
        let Some(ie) = inst.encs.iter().find(|e| ENCODINGS[e.encoding as usize].primary) else { continue };
        let enc = ENCODINGS[ie.encoding as usize].name;
        let lit = inst.always_literal.then_some(0);
        // operands that must not be 0: MIMG channel mask, VOP3 SDST (VCC), VGPR-only sources
        let fields: &[(&str, u64)] = match enc {
            "ENC_MIMG" => &[("DMASK", 1)],
            "VOP3_SDST_ENC" => &[("SDST", 106)],
            _ if inst.name == "V_SWAPREL_B32" => &[("SRC0", V)],
            _ if inst.name == "V_MQSAD_U32_U8" => &[("SRC2", V)],
            _ => &[],
        };
        let Ok(mut code) = encode(inst.name, enc, fields, lit) else { continue };
        code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let ok = std::panic::catch_unwind(|| {
            try_mode(&code, Mode::Kernel) || try_mode(&code, Mode::Pixel(super::super::PsInterface { inputs: vec![], outputs: vec![], input_ena: 0x7F, attrs: None }))
        })
        .unwrap_or(false);
        let e = per_enc.entry(enc.trim_start_matches("ENC_")).or_default();
        e.1 += 1;
        if ok {
            e.0 += 1;
        } else {
            e.2.push(inst.name);
        }
    }
    let _ = std::panic::take_hook();
    let (ok, all) = per_enc.values().fold((0, 0), |s, v| (s.0 + v.0, s.1 + v.1));
    println!("RDNA2 instructions (spec + console): {all}, translated: {ok} ({:.1}%)", 100.0 * ok as f64 / all.max(1) as f64);
    for (enc, (ok, all, missing)) in &per_enc {
        let m: Vec<String> = missing.iter().map(|n| n.to_lowercase()).collect();
        let full = std::env::var_os("UCL_ISA_FULL").is_some();
        println!("  {enc:<12} {ok:>4} / {all:<4} missing: {}", if m.len() > 14 && !full { format!("{} … (+{})", m[..14].join(", "), m.len() - 14) } else { m.join(", ") });
    }
}

/// Census of the cross-lane / control-flow forms the translator special-cases: every
/// `ds_swizzle_b32` offset in the pack, and the instructions around each `s_setpc_b64` /
/// `s_swappc_b64` of the records whose name contains one of `UCL_NAMES` (`a,b`).
#[test]
#[ignore]
fn retail_swizzle_and_setpc_census() {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let Ok(path) = std::env::var("UCL_SAMPLE_RPF") else { return };
    let names = std::env::var("UCL_NAMES").unwrap_or_default();
    let data = std::fs::read(path).unwrap();
    let records = crate::gpu::pack::scan(&data, 0x40);
    let swz: Mutex<BTreeMap<u64, (usize, String)>> = Mutex::new(BTreeMap::new());
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(r) = records.get(i) else { break };
                let Some(blob) = crate::gpu::pack::inflate(&data, r) else { continue };
                let Some(sh) = crate::gpu::xbox::parse(&blob) else { continue };
                let show = names.split(',').any(|n| !n.is_empty() && r.name.contains(n));
                for f in &sh.fssm {
                    for p in &f.programs {
                        let code = &f.data[p.offset..p.offset + p.len];
                        if let (true, Ok(dir)) = (show, std::env::var("UCL_RAW_OUT")) {
                            let stem = r.name.replace(['/', '\\', ':'], "_");
                            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{stem}.{:x}.bin", p.offset)), code);
                        }
                        let mut off = 0usize;
                        let mut recent: Vec<usize> = Vec::new();
                        while off + 4 <= code.len() {
                            let Ok(d) = crate::gpu::rdna2::decode(&code[off..], off as u64) else { off += 4; continue };
                            let name = d.inst.name;
                            if name.eq_ignore_ascii_case("ds_swizzle_b32") {
                                let v = |n: &str| crate::gpu::rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
                                let mut m = swz.lock().unwrap();
                                m.entry(v("OFFSET0") | v("OFFSET1") << 8).or_insert((0, r.name.clone())).0 += 1;
                            }
                            if show && (name.eq_ignore_ascii_case("s_setpc_b64") || name.eq_ignore_ascii_case("s_swappc_b64")) {
                                let from = recent.get(recent.len().saturating_sub(12)).copied().unwrap_or(off);
                                let to = (off + 24).min(code.len());
                                let text: Vec<String> = crate::gpu::rdna2::disassemble(&code[from..to], from as u64, false)
                                    .iter()
                                    .map(|l| format!("  {:06x}: {}", l.pc, l.text))
                                    .collect();
                                println!("{} @{off:#x}:
{}", r.name, text.join("
"));
                            }
                            recent.push(off);
                            off += d.len;
                        }
                    }
                }
            });
        }
    });
    println!("ds_swizzle_b32 offsets (uses, example):");
    for (o, (n, ex)) in swz.into_inner().unwrap() {
        println!("  {o:#06x} {n:>6}  {ex}");
    }
}

/// Every cross-lane read `upper_lanes` resolves (or not) in the pack's wave64 VS / PS
/// programs, with the instructions around it: `UCL_SAMPLE_RPF`, `UCL_CENSUS_OUT=<file>` (the
/// listing; marks `>>` unresolved, `C ` constant, `S ` shadow, `N ` native), `UCL_CENSUS_FULL=1`
/// (whole programs), `UCL_CENSUS_UNKNOWN=1` (only programs with an unresolved read). Prints
/// sites and programs (all, and distinct code) per resolution.
#[test]
#[ignore]
fn retail_wave64_graphics_lane_census() {
    use super::super::upper_lanes::Read;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let (Ok(path), Ok(out)) = (std::env::var("UCL_SAMPLE_RPF"), std::env::var("UCL_CENSUS_OUT")) else { return };
    let full = std::env::var_os("UCL_CENSUS_FULL").is_some();
    let only_unknown = std::env::var_os("UCL_CENSUS_UNKNOWN").is_some();
    let data = std::fs::read(path).unwrap();
    let records = crate::gpu::pack::scan(&data, 0x40);
    let text: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());
    // resolution → (sites, programs, distinct programs by code hash)
    let stats: Mutex<BTreeMap<&'static str, (usize, usize, BTreeSet<u64>)>> = Mutex::new(BTreeMap::new());
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(r) = records.get(i) else { break };
                let Some(blob) = crate::gpu::pack::inflate(&data, r) else { continue };
                let Some(sh) = crate::gpu::xbox::parse(&blob) else { continue };
                for (fi, f) in sh.fssm.iter().enumerate() {
                    let mode = match super::super::interface(&blob, &sh, f) {
                        Some(Mode::Vertex(_)) => "VS",
                        Some(Mode::Pixel(_)) => "PS",
                        _ => continue,
                    };
                    for p in &f.programs {
                        let code = &f.data[p.offset..p.offset + p.len];
                        if !super::super::detect_wave64(code) {
                            continue;
                        }
                        let mut insts = Vec::new();
                        let mut off = 0;
                        while off + 4 <= code.len() {
                            let Ok(d) = crate::gpu::rdna2::decode(&code[off..], off as u64) else { break };
                            off += d.len;
                            insts.push(d);
                        }
                        crate::gpu::rdna2::resolve_far_jumps(&mut insts);
                        let a = super::super::upper_lanes::analyze(&insts);
                        if a.reads.is_empty() || (only_unknown && !a.reads.values().any(|r| *r == Read::Unknown)) {
                            continue;
                        }
                        let hash = crate::gpu::shader::fnv64(code);
                        {
                            let mut st = stats.lock().unwrap();
                            let mut kinds = BTreeSet::new();
                            for r in a.reads.values() {
                                let k = match r {
                                    Read::Native => "native (lanes >= 32 unwritten / inactive)",
                                    Read::Const(_) => "constant (whole-wave identity)",
                                    Read::Shadow => "spill slot shadow",
                                    Read::Unknown => "unresolved",
                                };
                                st.entry(k).or_default().0 += 1;
                                kinds.insert(k);
                            }
                            for k in kinds {
                                let e = st.entry(k).or_default();
                                e.1 += 1;
                                e.2.insert(hash);
                            }
                        }
                        let lines = crate::gpu::rdna2::disassemble(code, 0, false);
                        let mut s = format!("=== {} FSSM#{fi} {mode} {} B {hash:016x}
", r.name, code.len());
                        if a.reads.values().any(|r| *r == Read::Unknown) {
                            // where EXEC's upper word and the VGPRs' lanes ≥ 32 stopped being known
                            super::super::upper_lanes::TRACE.with(|t| *t.borrow_mut() = Some(Vec::new()));
                            super::super::upper_lanes::analyze(&insts);
                            for l in super::super::upper_lanes::TRACE.with(|t| t.borrow_mut().take()).unwrap_or_default() {
                                s.push_str(&format!("   trace {l}
"));
                            }
                        }
                        let mark = |pc: u64| match a.reads.get(&pc) {
                            Some(Read::Unknown) => ">>",
                            Some(Read::Const(_)) => "C ",
                            Some(Read::Shadow) => "S ",
                            Some(Read::Native) => "N ",
                            None => "  ",
                        };
                        let sites: Vec<usize> = lines.iter().enumerate().filter(|(_, l)| a.reads.contains_key(&l.pc)).map(|(k, _)| k).collect();
                        let mut shown = 0usize;
                        for &k in &sites {
                            let (from, to) = if full { (0, lines.len()) } else { (k.saturating_sub(40), (k + 8).min(lines.len())) };
                            let from = from.max(shown);
                            if from > shown || shown == 0 {
                                s.push_str("  ...
");
                            }
                            for l in &lines[from..to.max(from)] {
                                s.push_str(&format!("{} {:05x}: {}
", mark(l.pc), l.pc, l.text));
                            }
                            shown = shown.max(to);
                        }
                        text.lock().unwrap().push((r.name.clone(), s));
                    }
                }
            });
        }
    });
    let mut v = text.into_inner().unwrap();
    v.sort();
    println!("{} programs listed", v.len());
    for (k, (sites, progs, distinct)) in stats.into_inner().unwrap() {
        println!("  {k:<45} {sites:>6} sites {progs:>6} programs {:>6} distinct", distinct.len());
    }
    std::fs::write(out, v.into_iter().map(|(_, s)| s).collect::<String>()).unwrap();
}

/// The 32-lane form of the pack's wave64 VS / PS (`upper_lanes`): every program whose
/// translation it changes is compiled with DXC. Digests of every program's translation in the
/// native form (`split_wave64` off – the form a GPU with 64-lane waves gets) and of the other
/// modes' 32-lane form are printed, to compare with another build: `UCL_SAMPLE_RPF`;
/// `UCL_FORMS_NO_DXC=1` skips the compiles.
#[test]
#[ignore]
fn retail_wave64_graphics_lane_forms() {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::Mutex;
    let Ok(path) = std::env::var("UCL_SAMPLE_RPF") else { return };
    let dxc = std::env::var_os("UCL_FORMS_NO_DXC").is_none();
    let data = std::fs::read(path).unwrap();
    let records = crate::gpu::pack::scan(&data, 0x40);
    let (digest, programs, changed, compiled) = (AtomicU64::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let split_digest = AtomicU64::new(0);
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(r) = records.get(i) else { break };
                let Some(blob) = crate::gpu::pack::inflate(&data, r) else { continue };
                let Some(sh) = crate::gpu::xbox::parse(&blob) else { continue };
                for (fi, f) in sh.fssm.iter().enumerate() {
                    let mode = super::super::interface(&blob, &sh, f).unwrap_or(Mode::Kernel);
                    for p in &f.programs {
                        let code = &f.data[p.offset..p.offset + p.len];
                        let wave64 = super::super::detect_wave64(code);
                        let opt = Options { mode: mode.clone(), wave64, ..Default::default() };
                        let Ok(native) = translate(code, &opt) else { continue };
                        programs.fetch_add(1, Ordering::Relaxed);
                        let key = format!("{} FSSM#{fi} {:x}", r.name, p.offset);
                        let h = crate::gpu::shader::fnv64(format!("{key}
{}", native.hlsl).as_bytes());
                        digest.fetch_add(h, Ordering::Relaxed);
                        let profile = match &mode {
                            Mode::Vertex(_) => "vs_6_6",
                            Mode::Pixel(_) => "ps_6_6",
                            _ => {
                                // the other modes' 32-lane form: unchanged by `upper_lanes`
                                if let Ok(t) = translate(code, &Options { split_wave64: true, ..opt }) {
                                    split_digest.fetch_add(crate::gpu::shader::fnv64(format!("{key}\\n{}", t.hlsl).as_bytes()), Ordering::Relaxed);
                                }
                                continue;
                            }
                        };
                        if !wave64 {
                            continue;
                        }
                        let t = translate(code, &Options { split_wave64: true, ..opt }).unwrap();
                        if t.hlsl == native.hlsl {
                            continue;
                        }
                        changed.fetch_add(1, Ordering::Relaxed);
                        if dxc {
                            match super::super::dxc::compile(&t.hlsl, "main", profile, &[]) {
                                Ok(_) => {
                                    compiled.fetch_add(1, Ordering::Relaxed);
                                }
                                Err(e) => errors.lock().unwrap().push(format!("{key}: {}", e.lines().take(4).collect::<Vec<_>>().join(" | "))),
                            }
                        }
                    }
                }
            });
        }
    });
    let errors = errors.into_inner().unwrap();
    println!(
        "{} programs, native-form digest {:016x}, 32-lane-form digest of the other modes {:016x}; 32-lane form differs for {} wave64 VS / PS, {} compiled, {} DXC errors",
        programs.into_inner(),
        digest.into_inner(),
        split_digest.into_inner(),
        changed.into_inner(),
        compiled.into_inner(),
        errors.len()
    );
    for e in errors.iter().take(10) {
        println!("  {e}");
    }
    assert!(errors.is_empty());
}

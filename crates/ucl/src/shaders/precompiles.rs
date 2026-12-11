//! Precompiling the pipelines of a corpus (`--precompile`).
use super::*;

pub(super) fn precompile_slice(startup_owner: bool, value: Option<&str>) -> Option<(usize, usize)> {
    if startup_owner { return None; }
    let (i, n) = value?.split_once('/')?;
    Some((i.trim().parse().ok()?, n.trim().parse::<usize>().ok().filter(|n| *n > 0)?))
}

pub(super) fn used_indirect_split(blob: &[u8], used: &std::collections::HashSet<u64>) -> bool {
    used.contains(&crate::gpu::shader::fnv64(blob))
}

/// Standalone graphics variants whose runtime cache keys can be known without a pipeline pairing.
/// Runtime selection also uses the first hardware stage of the first matching FSSM (4: VS, 5: PS).
pub(super) fn standalone_graphics_variants(blob: &[u8], sh: &xbox::XboxShader, split: bool, windows: u32) -> Vec<(recomp::pso::Stage, u32, bool, u32)> {
    [(recomp::pso::Stage::Vertex, 4), (recomp::pso::Stage::Pixel, 5)]
        .into_iter()
        .filter(|&(stage, hw)| {
            let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == hw)) else { return false };
            matches!((recomp::interface(blob, sh, f), stage), (Some(recomp::Mode::Vertex(_)), recomp::pso::Stage::Vertex) | (Some(recomp::Mode::Pixel(_)), recomp::pso::Stage::Pixel))
        })
        .map(|(stage, _)| (stage, 0, split, windows))
        .collect()
}

pub(super) fn precompile(input: &Input, limit: usize, windows: u32, split: Option<bool>, only: Option<&str>, pipelines: bool,
    selected: Option<&std::collections::HashSet<u64>>, indirect: Option<&std::collections::HashSet<u64>>,
    pipeline_threads: Option<usize>, t0: std::time::Instant, startup: Option<&LaunchPreparation>,
    coverage: Option<&ComputeCoverage>) -> Result<(), String> {
    if startup.is_none() { end_with_parent(); }
    let mandatory = startup.is_some() || std::env::var_os("UCL_PRECOMPILE_PARENT").is_some();
    let pipelines = if pipelines {
        let mut p = Pipelines::for_adapter(startup.map_or("auto", |p| p.adapter.as_str()))
            .map_err(|e| format!("No pipeline device: {e}"))?;
        if let Some(threads) = pipeline_threads {
            p.most = threads.max(1);
        }
        if mandatory { p.warm_blobs = warm_blobs::Verified::for_device(&p.dev); }
        if mandatory && std::env::var_os("UCL_PIPELINE_MAX_KB").is_none() {
            p.max_dxil = 0;
        }
        Some(p)
    } else {
        None
    };
    let pipelines = pipelines.as_ref();
    let n = input.len().min(limit);
    // `UCL_PRECOMPILE_SLICE=i/n` (experiment): this process takes only every n-th shader, from the
    // i-th, so n processes share the work and each has its own driver compiler
    let slice = precompile_slice(startup.is_some(), std::env::var("UCL_PRECOMPILE_SLICE").ok().as_deref());
    // a progress line every 200 records; every record for a title waiting on this builder
    // (`pipelines_in_workers` shows the count)
    let every = if std::env::var_os("UCL_PRECOMPILE_PARENT").is_some() { 1 } else { 200 };
    let next = AtomicUsize::new(0);
    let (done, compiled, cached, failed, skipped) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let matched: Mutex<std::collections::HashSet<u64>> = Mutex::new(Default::default());
    let pipeline_jobs: Mutex<Vec<PipelineJob>> = Mutex::new(Vec::new());
    let used_earlier = if pipelines.is_some() && startup.is_none() {
        crate::hle::d3d12x::pso_async::earlier_used_keys()
    } else {
        Default::default()
    };
    // The (VS, GS) pairs of the GS pipelines earlier runs used, when the DXIL cache has their
    // records (`gfx_records`): their compute pass after the records, with the shaders found among
    // them. Not in a title's preparation, which builds those pipelines whole
    // (`graphics_in_workers`), nor in a slice or a stage filter.
    let geometry_pairs = if !mandatory && slice.is_none() && only.is_none() {
        recorded_geometry_pairs(&gfx_records::read(&gfx_records::path()), selected)
    } else {
        Vec::new()
    };
    let geometry_keys: HashSet<u64> = geometry_pairs.iter().flat_map(|&(vs, gs)| [vs, gs]).collect();
    let geometry_blobs: Mutex<HashMap<u64, Vec<u8>>> = Mutex::default();
    if let Some(selected) = selected {
        println!("selection: {} record hashes or pipeline keys requested", selected.len());
    }
    if let Some(i) = indirect {
        println!("--used-only: {} split programs earlier runs dispatched indirectly get direct and indirect pieces/whole", i.len());
    }
    // the compiles run on the DXC pool; these threads translate and keep it fed
    let threads = recomp::dxc::compile_threads() + 2;
    // no title runs: only a little commit is kept free besides the compiles
    if startup.is_none() { recomp::dxc::set_memory_reserve(2); }
    // VS / PS: the 32-lane form wherever the GPU can run 32-lane waves (`pso::graphics_wave32`);
    // `--split` sets both
    let startup_device = pipelines.filter(|_| startup.is_some());
    let graphics_split = split.unwrap_or_else(|| startup_device.map_or_else(recomp::runner::graphics_wave32, |p| recomp::pso::graphics_wave32_for_device(&p.dev)));
    let split = split.unwrap_or_else(|| startup_device.map_or_else(|| recomp::pso::split_wave64_forced() || recomp::runner::wave64_supported().is_ok_and(|w| !w), |p| recomp::pso::wave32_only_for_device(&p.dev)));
    // A graphics-stage proof skips translation only. Compute records still pass through
    // coverage and native preparation, including a changed or newly staged compute job.
    let pack_proof = startup.and_then(|owner| {
        let Input::Pack { data, .. } = input else { return None };
        if n != input.len() || only.is_some() || selected.is_some() || slice.is_some() { return None; }
        let extra_device;
        let device = match pipelines {
            Some(p) => &p.dev,
            None => {
                extra_device = Pipelines::for_adapter(&owner.adapter).ok()?;
                &extra_device.dev
            }
        };
        warm_pack::Stages::open(warm_replay::native_key(device)?, data, n, windows, split, graphics_split)
    });
    println!(
        "precompiling {n} shaders into {} ({} compile threads; {} memory windows{}{})",
        recomp::dxc::cache_dir().display(),
        recomp::dxc::compile_threads(),
        windows & !(recomp::HEAP_WINDOWS | recomp::HEAP_FLAT),
        if windows & recomp::HEAP_WINDOWS != 0 { " from the descriptor heap" } else { "" },
        if split { ", split wave64 for a GPU with 32-lane waves" } else { "" }
    );
    std::thread::scope(|s| {
        for k in 0..threads {
            // translation and `--pipelines`' driver builds run here: the stack of the runtime's
            // pipeline workers, not a default thread's
            worker_thread(format!("ucl-precompile-{k}")).spawn_scoped(s, || loop {
                // (a test checks that each of these threads has the workers' stack and its name)
                #[cfg(test)]
                worker_stack_tests::note_precompile_thread();
                if startup.is_some_and(|p| p.cancel.load(Ordering::Relaxed)) { break; }
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                if slice.is_some_and(|(part, count)| i % count != part) {
                    continue;
                }
                let record_done = || {
                    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if let Some(p) = startup { p.done.fetch_add(1, Ordering::Relaxed); }
                    if d % every == 0 { eprintln!("  {d}/{n} ({:.0} s)", t0.elapsed().as_secs_f64()); }
                };
                if pack_proof.as_ref().is_some_and(|p| p.covered(i)) {
                    record_done();
                    continue;
                }
                let (name, blob) = input.get(i);
                let Some(blob) = blob else {
                    if startup.is_some() { failed.fetch_add(1, Ordering::Relaxed); }
                    record_done();
                    continue;
                };
                if !geometry_keys.is_empty() {
                    let key = crate::hle::d3d12x::real::shader_key(&blob);
                    if geometry_keys.contains(&key) { geometry_blobs.lock().unwrap().insert(key, blob.clone()); }
                }
                if let Some(selected) = selected {
                    let keys = selected_keys(&blob, selected);
                    if keys.is_empty() {
                        record_done();
                        continue;
                    }
                    matched.lock().unwrap().extend(keys);
                }
                let Some(sh) = xbox::parse(&blob) else {
                    if startup.is_some() && !matches!(shader::classify(&blob).0, shader::Kind::Dxil | shader::Kind::Dxbc) {
                        failed.fetch_add(1, Ordering::Relaxed);
                    }
                    record_done();
                    continue;
                };
                if only.is_some_and(|o| !sh.stage.eq_ignore_ascii_case(o)) {
                    record_done();
                    continue;
                }
                if startup.and_then(|p| p.only.as_ref()).is_some_and(|used| !used.contains(&crate::hle::d3d12x::real::shader_key(&blob))) {
                    record_done();
                    continue;
                }
                // a compute program as a title's pipeline translates it (`pso::console_to_dxil_in`):
                // into the translation cache too, so the title does not translate it again
                if sh.fssm.iter().any(|f| matches!(recomp::interface(&blob, &sh, f), Some(recomp::Mode::Compute(_)))) {
                    if let Some(coverage) = coverage {
                        match coverage.covers(i, &blob) {
                            Ok(true) => { record_done(); continue; }
                            Err(e) => {
                                failed.fetch_add(1, Ordering::Relaxed);
                                let mut logs = errors.lock().unwrap();
                                if logs.len() < 10 { logs.push(format!("{name}: {e}")); }
                                record_done();
                                continue;
                            }
                            Ok(false) => {}
                        }
                    }
                    match recomp::pso::console_to_dxil_in(&blob, recomp::pso::Stage::Compute, 0, split, windows) {
                        Ok(c) => {
                            if let Some(p) = pipelines {
                                let prewarm_indirect = indirect.is_some_and(|i| used_indirect_split(&blob, i));
                                if mandatory {
                                    if let Err(e) = p.prepare_compiled_compute(&c, prewarm_indirect) {
                                        failed.fetch_add(1, Ordering::Relaxed);
                                        let mut logs = errors.lock().unwrap();
                                        if logs.len() < 10 { logs.push(format!("{name}: {e}")); }
                                        record_done();
                                        continue;
                                    }
                                } else {
                                    let used = used_earlier.contains(&pipeline_key(&blob));
                                    pipeline_jobs.lock().unwrap().push(PipelineJob { used, prewarm_indirect, compiled: c });
                                }
                            }
                            compiled.fetch_add(1, Ordering::Relaxed)
                        }
                        Err(e) => {
                            let mut g = errors.lock().unwrap();
                            if g.len() < 10 {
                                g.push(format!("{name}: {}", e.lines().find(|l| l.contains("error")).unwrap_or(e.lines().next().unwrap_or(""))));
                            }
                            failed.fetch_add(1, Ordering::Relaxed)
                        }
                    };
                    record_done();
                    continue;
                }
                // A console mesh shader's compute producer pass (`console_mesh_cs_in`) is independent
                // of the linked PS and fixed-function state: translate it directly into `translated/v2`
                // and (with `--pipelines`) precompile its driver compute PSO offline so `finish_two_pass`
                // hits the cache at runtime.
                if sh.fssm.iter().any(|f| {
                    f.stages.first().is_some_and(|s| s.hw == 7)
                        && matches!(recomp::interface(&blob, &sh, f), Some(recomp::Mode::Mesh(_)))
                }) {
                    match recomp::pso::console_mesh_cs_in(&blob, split, windows) {
                        Ok(c) => {
                            if let Some(p) = pipelines {
                                if mandatory {
                                    if let Err(e) = p.prepare_compiled_compute(&c, false) {
                                        failed.fetch_add(1, Ordering::Relaxed);
                                        let mut logs = errors.lock().unwrap();
                                        if logs.len() < 10 { logs.push(format!("{name}: {e}")); }
                                        record_done();
                                        continue;
                                    }
                                } else {
                                    let used = used_earlier.contains(&pipeline_key(&blob));
                                    pipeline_jobs.lock().unwrap().push(PipelineJob { used, prewarm_indirect: false, compiled: c });
                                }
                            }
                            compiled.fetch_add(1, Ordering::Relaxed)
                        }
                        Err(e) => {
                            let mut g = errors.lock().unwrap();
                            if g.len() < 10 {
                                g.push(format!("{name}: {}", e.lines().find(|l| l.contains("error")).unwrap_or(e.lines().next().unwrap_or(""))));
                            }
                            failed.fetch_add(1, Ordering::Relaxed)
                        }
                    };
                    record_done();
                    continue;
                }
                for (stage, sampler_base, split, windows) in standalone_graphics_variants(&blob, &sh, graphics_split, windows) {
                    match recomp::pso::console_to_dxil_in(&blob, stage, sampler_base, split, windows) {
                        Ok(_) => compiled.fetch_add(1, Ordering::Relaxed),
                        Err(e) => {
                            let mut g = errors.lock().unwrap();
                            if g.len() < 10 {
                                g.push(format!("{name}: {}", e.lines().find(|l| l.contains("error")).unwrap_or(e.lines().next().unwrap_or(""))));
                            }
                            failed.fetch_add(1, Ordering::Relaxed)
                        }
                    };
                }
                let mut stage_outputs = Vec::new();
                for f in &sh.fssm {
                    let Some(mode) = recomp::interface(&blob, &sh, f) else { continue };
                    let jobs: Vec<(&str, Option<String>)> = match &mode {
                        recomp::Mode::Vertex(_) | recomp::Mode::Pixel(_) => continue,
                        recomp::Mode::Compute(_) => vec![("cs_6_6", None)],
                        recomp::Mode::Mesh(ms) => vec![("cs_6_6", None), ("ms_6_6", Some(recomp::mesh_passthrough(ms)))],
                        _ => {
                            skipped.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    };
                    for p in &f.programs {
                        let code = &f.data[p.offset..p.offset + p.len];
                        // as `pso` translates: with the title's memory windows (`console_translation`,
                        // `translate_mesh`)
                        let split = if matches!(mode, recomp::Mode::Vertex(_) | recomp::Mode::Pixel(_)) { graphics_split } else { split };
                        let opt = recomp::Options { mode: mode.clone(), wave64: recomp::fssm_wave64(f, code), split_wave64: split, mem_windows: windows, rodata: f.rodata(p), ..Default::default() };
                        let t = match recomp::translate(code, &opt) {
                            Ok(t) if t.complete() => t,
                            Ok(_) => {
                                if startup.is_some() { skipped.fetch_add(1, Ordering::Relaxed); }
                                continue;
                            }
                            Err(e) => {
                                if startup.is_some() {
                                    failed.fetch_add(1, Ordering::Relaxed);
                                    let mut logs = errors.lock().unwrap();
                                    if logs.len() < 10 { logs.push(format!("{name}: {e}")); }
                                }
                                continue;
                            }
                        };
                        for (profile, src) in &jobs {
                            let src = src.as_deref().unwrap_or(&t.hlsl);
                            match recomp::dxc::compile_cached(src, "main", profile) {
                                Ok((bytes, hit)) => {
                                    if pack_proof.is_some() {
                                        stage_outputs.push((recomp::dxc::generated_cache_key(src, "main", profile), bytes.len() as u64));
                                    }
                                    if hit { &cached } else { &compiled }.fetch_add(1, Ordering::Relaxed)
                                }
                                Err(e) => {
                                    let mut g = errors.lock().unwrap();
                                    if g.len() < 10 {
                                        g.push(format!("{name}: {}", e.lines().find(|l| l.contains("error")).unwrap_or("")));
                                    }
                                    failed.fetch_add(1, Ordering::Relaxed)
                                }
                            };
                        }
                    }
                }
                if let Some(proof) = &pack_proof { proof.record(i, stage_outputs); }
                record_done();
            }).expect("a precompile thread");
        }
    });
    if !geometry_pairs.is_empty() {
        let blobs = geometry_blobs.into_inner().unwrap();
        let (mut made, mut absent) = (0, 0);
        for (vs, gs) in &geometry_pairs {
            let (Some(vs), Some(gs)) = (blobs.get(vs), blobs.get(gs)) else { absent += 1; continue };
            // as `real::translated_gs_pso` makes it: the compute split form (`wave32_only`)
            match recomp::pso::console_geometry_cs_in(vs, gs, split, windows) {
                Ok(c) => {
                    made += 1;
                    compiled.fetch_add(1, Ordering::Relaxed);
                    if pipelines.is_some() {
                        pipeline_jobs.lock().unwrap().push(PipelineJob { used: true, prewarm_indirect: false, compiled: c });
                    }
                }
                Err(e) => {
                    failed.fetch_add(1, Ordering::Relaxed);
                    let mut g = errors.lock().unwrap();
                    if g.len() < 10 { g.push(format!("GS pipeline {:016x} + {:016x}: {}", crate::hle::d3d12x::real::shader_key(vs), crate::hle::d3d12x::real::shader_key(gs), e.lines().next().unwrap_or(""))); }
                }
            }
        }
        println!("GS pipelines of earlier runs: {} (VS, GS) pairs, {made} compute passes translated, {absent} without their shaders here", geometry_pairs.len());
    }
    if let Some(selected) = selected {
        let matched = matched.into_inner().unwrap();
        let mut unmatched: Vec<_> = selected.difference(&matched).copied().collect();
        unmatched.sort_unstable();
        println!("selection: {} of {} keys matched shader-package records", matched.len(), selected.len());
        for key in unmatched {
            println!("  unmatched key {key:016x}");
        }
    }
    let failed = failed.into_inner();
    let skipped_reason = if startup.is_some() { "runtime pairing or unsupported translation" } else { "GS – paired at pipeline creation" };
    if let Some(ComputeCoverage::Published(_, selected, _)) = coverage {
        let count = selected.lock().unwrap().len();
        if count != 0 { crate::xlog_info!("Shader preparation: {count} byte-matched compute records will be built by the staged corpus"); }
    }
    println!(
        "compiled {}, already cached {}, errors {}, skipped ({skipped_reason}) {}, time {:.1} s",
        compiled.into_inner(),
        cached.into_inner(),
        failed,
        skipped.into_inner(),
        t0.elapsed().as_secs_f64()
    );
    if let Some(p) = pipelines {
        if startup.is_none() {
            make_pipelines(p, pipeline_jobs.into_inner().unwrap());
        }
        println!("pipelines made on the GPU {}, refused {}", p.made.load(Ordering::Relaxed), p.refused.load(Ordering::Relaxed));
        if let Some(book) = &p.warm_blobs {
            book.save();
            println!("previously verified native compute pipelines {}", p.verified.load(Ordering::Relaxed));
        }
        println!("pipelines loaded from the driver cache {}", p.reused.load(Ordering::Relaxed));
        let created = p.created.load(Ordering::Relaxed);
        let persistence = p.persistence.snapshot();
        println!(
            "fresh GPU pipeline creations {created}: driver blobs saved {}, unavailable {}, persistence disabled {}, cache writes failed {}",
            persistence.saved, persistence.blob_unavailable, persistence.disabled, persistence.write_failed,
        );
        debug_assert_eq!(persistence.total(), created);
        debug_assert_eq!(
            created + p.reused.load(Ordering::Relaxed),
            p.made.load(Ordering::Relaxed),
        );
        if persistence.write_failed != 0 {
            println!("pipeline driver-cache writes failed {}", persistence.write_failed);
        }
        let elsewhere = p.elsewhere.load(Ordering::Relaxed);
        if elsewhere != 0 {
            println!("pipelines left to another preparation process {elsewhere}");
        }
        let split_programs = p.split_programs.load(Ordering::Relaxed);
        if split_programs != 0 {
            println!("split compute programs: {} ({} pieces)", split_programs, p.split_pieces.load(Ordering::Relaxed));
        }
        let indirect_programs = p.indirect_programs.load(Ordering::Relaxed);
        if indirect_programs != 0 {
            println!("indirect split programs (direct and indirect pieces/whole): {indirect_programs}");
        }
        let capped = p.capped.load(Ordering::Relaxed);
        if capped != 0 {
            println!("pipelines over the {} MiB DXIL cap, left to the runtime: {} ({} MiB of DXIL; UCL_PIPELINE_MAX_KB)", p.max_dxil >> 20, capped, p.capped_bytes.load(Ordering::Relaxed) >> 20);
        }
    }
    let errors = errors.into_inner().unwrap();
    for e in &errors { println!("  {e}"); }
    if mandatory {
        if startup.is_some_and(|p| p.cancel.load(Ordering::Relaxed)) { return Err("Shader preparation cancelled".into()); }
        // (no pipelines here when worker processes build them: `pipelines_in_workers`)
        let refused = pipelines.map_or(0, |p| p.refused.load(Ordering::Relaxed));
        let capped = pipelines.map_or(0, |p| p.capped.load(Ordering::Relaxed));
        if failed + refused + capped > 0 {
            let cause = errors.first().map(String::as_str).unwrap_or(
                if capped > 0 { "Raise UCL_PIPELINE_MAX_KB or set it to 0 to prepare larger pipelines." }
                else { "Check the shader pack and driver diagnostics." });
            return Err(format!("Shader preparation stopped: {failed} record failures, {refused} refused pipelines, {capped} over the size cap. {cause}"));
        }
    }
    if let Some(proof) = pack_proof { proof.save(); }
    Ok(())
}

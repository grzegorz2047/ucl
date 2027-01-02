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

/// A driver compute container has no XDAT or FSSM. Use the same validated FSPX
/// decoder as the runtime, irrespective of how a record was named in the input.
enum PrecompileSource {
    Xdat(xbox::XboxShader),
    Fspx,
}

impl PrecompileSource {
    fn parse(blob: &[u8], allow_fspx: bool) -> Option<Self> {
        // A mixed input keeps its XDAT stage and existing graphics receipts.
        if let Some(sh) = xbox::parse(blob) { return Some(Self::Xdat(sh)); }
        (allow_fspx && recomp::pso::fspx(blob).is_some()).then_some(Self::Fspx)
    }

    fn matches_stage(&self, only: Option<&str>) -> bool {
        let stage = match self {
            Self::Xdat(sh) => sh.stage.as_str(),
            Self::Fspx => "CS",
        };
        only.is_none_or(|o| stage.eq_ignore_ascii_case(o))
    }

    /// The caller handles both compute forms in the same branch, including
    /// coverage checks, root planning, split programs and cache accounting.
    fn non_compute(self, blob: &[u8]) -> Option<xbox::XboxShader> {
        let Self::Xdat(sh) = self else { return None };
        let compute = sh.fssm.iter().any(|f| matches!(recomp::interface(blob, &sh, f), Some(recomp::Mode::Compute(_))));
        (!compute).then_some(sh)
    }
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

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct PhaseSummary {
    pub(super) compiled: usize,
    pub(super) reused: usize,
    pub(super) skipped: usize,
    pub(super) failed: usize,
    pub(super) first_error: Option<String>,
}

impl PhaseSummary {
    pub(super) fn merge(&mut self, other: &Self) {
        self.compiled += other.compiled;
        self.reused += other.reused;
        self.skipped += other.skipped;
        self.failed += other.failed;
        if self.first_error.is_none() {
            self.first_error = other.first_error.clone();
        }
    }

    pub(super) fn format_bracket(&self, name: &str) -> String {
        match (self.failed, self.first_error.as_deref()) {
            (n, Some(first)) if n > 0 => format!(
                "{name}[compiled={} reused={} skipped={} failed={n} (first: {})]",
                self.compiled,
                self.reused,
                self.skipped,
                sanitize_single_line(first),
            ),
            _ => format!(
                "{name}[compiled={} reused={} skipped={} failed={}]",
                self.compiled, self.reused, self.skipped, self.failed,
            ),
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct PrecompileSummary {
    pub(super) translate: PhaseSummary,
    pub(super) compute: PhaseSummary,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct PrecompileOutcome {
    pub(super) cancelled: bool,
    pub(super) fatal_io_errors: usize,
    pub(super) translation_failed: usize,
    pub(super) pipeline_failed: usize,
    pub(super) refused: usize,
    pub(super) capped: usize,
    pub(super) device_removed: Option<String>,
    pub(super) first_fatal: Option<String>,
    pub(super) first_translation_error: Option<String>,
}

pub(super) fn sanitize_single_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn first_error_line(e: &str) -> &str {
    e.lines()
        .find(|l| l.contains("error"))
        .or_else(|| e.lines().find(|l| !l.trim().is_empty()))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("translation or DXC error")
}

fn record_error(logs: &Mutex<Vec<String>>, msg: String) {
    let mut g = logs.lock().unwrap();
    if g.len() < 10 {
        g.push(msg);
    }
}

/// Whether launch shader preparation treats per-record translation failures as fatal.
/// Corpus mode, cache-only mode, and explicit `UCL_PREPARE_STRICT=1` stay strict fail-fast;
/// otherwise launch warm-up continues in best-effort mode past per-record translation errors
/// while still aborting on fatal I/O errors, refused pipelines, size caps, or device loss.
pub(super) fn prepare_strict(corpus: bool, cache_only: bool, strict_env: Option<&str>) -> bool {
    corpus || cache_only || strict_env.is_some_and(|v| v.trim() == "1")
}

/// Child compute workers inherit the parent's mode through `UCL_PREPARE_STRICT=0|1`.
/// Unset defaults to strict for standalone or legacy `UCL_PRECOMPILE_PARENT` invocations.
pub(super) fn worker_prepare_strict(strict_env: Option<&str>) -> bool {
    strict_env.map(str::trim) != Some("0")
}

pub(super) fn evaluate_precompile_outcome(strict: bool, outcome: &PrecompileOutcome) -> Result<(), String> {
    if outcome.cancelled {
        return Err("Shader preparation cancelled".into());
    }
    if let Some(reason) = outcome.device_removed.as_deref() {
        return Err(format!("Shader preparation stopped: D3D12 device removed ({reason})"));
    }
    if outcome.fatal_io_errors > 0 {
        let cause = outcome
            .first_fatal
            .as_deref()
            .unwrap_or("Check the shader pack and cache directory.");
        return Err(format!(
            "Shader preparation stopped: {} fatal I/O errors. {cause}",
            outcome.fatal_io_errors,
        ));
    }
    if outcome.refused > 0 || outcome.capped > 0 || outcome.pipeline_failed > 0 {
        let cause = outcome
            .first_fatal
            .as_deref()
            .or(outcome.first_translation_error.as_deref())
            .unwrap_or(if outcome.capped > 0 {
                "Raise UCL_PIPELINE_MAX_KB or set it to 0 to prepare larger pipelines."
            } else {
                "Check the shader pack and driver diagnostics."
            });
        return Err(format!(
            "Shader preparation stopped: {} record failures, {} refused pipelines, {} over the size cap. {cause}",
            outcome.translation_failed + outcome.pipeline_failed,
            outcome.refused,
            outcome.capped,
        ));
    }
    if strict && outcome.translation_failed > 0 {
        let cause = outcome
            .first_translation_error
            .as_deref()
            .unwrap_or("Check the shader pack and driver diagnostics.");
        return Err(format!(
            "Shader preparation stopped: {} record failures, 0 refused pipelines, 0 over the size cap. {cause}",
            outcome.translation_failed,
        ));
    }
    Ok(())
}

/// The counts of a compute worker's summary line
/// (`compute pipelines: 5 compiled, 12 reused, 0 skipped, 1 failed`):
/// compiled, reused, skipped, failed.
pub(super) fn compute_summary(line: &str) -> Option<[usize; 4]> {
    let rest = line.trim().strip_prefix("compute pipelines: ")?;
    let mut n = rest
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .map(str::parse::<usize>);
    let out = [n.next()?.ok()?, n.next()?.ok()?, n.next()?.ok()?, n.next()?.ok()?];
    n.next().is_none().then_some(out)
}

pub(super) fn compute_first_error(line: &str) -> Option<&str> {
    line.trim()
        .strip_prefix("compute pipelines first error: ")
        .filter(|s| !s.is_empty())
}

/// Deterministic LPT (largest-processing-time first) schedule over `0..sizes.len()`:
/// stage-matching records first (when a stage filter is active), then largest uncompressed
/// record size descending, with deterministic tie-break by original archive index ascending.
pub(super) fn lpt_record_order(sizes: &[(bool, usize)]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by(|&a, &b| {
        let (ma, sa) = sizes[a];
        let (mb, sb) = sizes[b];
        mb.cmp(&ma).then_with(|| sb.cmp(&sa)).then_with(|| a.cmp(&b))
    });
    order
}

pub(super) fn input_lpt_order(input: &Input, n: usize, only: Option<&str>) -> Vec<usize> {
    let sizes: Vec<(bool, usize)> = match input {
        Input::Pack { records, .. } => records[..n]
            .iter()
            .map(|r| {
                let stage_match = only.is_some_and(|o| {
                    pack::name_stage(&r.name).is_some_and(|s| s.eq_ignore_ascii_case(o))
                });
                (stage_match, r.usize)
            })
            .collect(),
        Input::Module { shaders, .. } => shaders[..n].iter()
            .map(|blob| (only.is_some_and(|o| o.eq_ignore_ascii_case("cs")), blob.len()))
            .collect(),
        Input::Files(files) => files[..n]
            .iter()
            .map(|path| {
                let stage_match = only.is_some_and(|o| {
                    path.file_stem()
                        .and_then(|s| s.to_str())
                        .and_then(pack::name_stage)
                        .is_some_and(|s| s.eq_ignore_ascii_case(o))
                });
                let size = std::fs::metadata(path).map_or(0, |m| m.len() as usize);
                (stage_match, size)
            })
            .collect(),
    };
    lpt_record_order(&sizes)
}

pub(super) fn precompile(input: &Input, limit: usize, windows: u32, split: Option<bool>, only: Option<&str>, pipelines: bool,
    selected: Option<&std::collections::HashSet<u64>>, indirect: Option<&std::collections::HashSet<u64>>,
    pipeline_threads: Option<usize>, t0: std::time::Instant, startup: Option<&LaunchPreparation>,
    coverage: Option<&ComputeCoverage>, strict: bool) -> Result<PrecompileSummary, String> {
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
    let tr_ok = AtomicUsize::new(0);
    let base_tr_hits = recomp::dxc::cache_stats().hits;
    if let Some(p) = startup {
        p.reset_phase_counts();
        p.waiting.store(n, Ordering::Relaxed);
    }
    let (pipeline_failed, fatal_io_errors) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let allow_fspx = matches!(input, Input::Module { .. }) || std::env::var("UCL_PREPARE_FSPX").is_ok_and(|v| v.trim() == "1");
    let (fspx_seen, fspx_selected) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let fatal_errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let matched: Mutex<std::collections::HashSet<u64>> = Mutex::new(Default::default());
    let pipeline_jobs: Mutex<Vec<PipelineJob>> = Mutex::new(Vec::new());
    let module_indirect = (matches!(input, Input::Module { .. }) && pipelines.is_some())
        .then(crate::hle::d3d12x::real::earlier_indirect_split_records);
    let indirect = indirect.or(module_indirect.as_ref());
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
        windows & !recomp::WINDOW_FLAGS,
        if windows & recomp::HEAP_WINDOWS != 0 { " from the descriptor heap" } else { "" },
        if split { ", split wave64 for a GPU with 32-lane waves" } else { "" }
    );
    let order = input_lpt_order(input, n, only);
    std::thread::scope(|s| {
        for k in 0..threads {
            // translation and `--pipelines`' driver builds run here: the stack of the runtime's
            // pipeline workers, not a default thread's
            worker_thread(format!("ucl-precompile-{k}")).spawn_scoped(s, || loop {
                // (a test checks that each of these threads has the workers' stack and its name)
                #[cfg(test)]
                worker_stack_tests::note_precompile_thread();
                if startup.is_some_and(|p| p.cancel.load(Ordering::Relaxed))
                    || pipelines.is_some_and(|p| p.device_lost.load(Ordering::Acquire))
                {
                    break;
                }
                let pos = next.fetch_add(1, Ordering::Relaxed);
                if pos >= n {
                    break;
                }
                if slice.is_some_and(|(part, count)| pos % count != part) {
                    continue;
                }
                let i = order[pos];
                let record_done = || {
                    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if let Some(p) = startup {
                        p.done.fetch_add(1, Ordering::Relaxed);
                        let ok = tr_ok.load(Ordering::Relaxed);
                        let hit_delta = (recomp::dxc::cache_stats().hits.saturating_sub(base_tr_hits) as usize).min(ok);
                        let proof_cached = cached.load(Ordering::Relaxed);
                        let total_compiled = compiled.load(Ordering::Relaxed);
                        p.cached.store(proof_cached.saturating_add(hit_delta), Ordering::Relaxed);
                        p.compiled.store(total_compiled.saturating_sub(hit_delta), Ordering::Relaxed);
                        p.waiting.store(n.saturating_sub(d), Ordering::Relaxed);
                    }
                    if d % every == 0 { eprintln!("  {d}/{n} ({:.0} s)", t0.elapsed().as_secs_f64()); }
                };
                if pack_proof.as_ref().is_some_and(|p| p.covered(i)) {
                    cached.fetch_add(1, Ordering::Relaxed);
                    record_done();
                    continue;
                }
                let (name, blob) = input.get(i);
                let Some(blob) = blob else {
                    if startup.is_some() {
                        if matches!(input, Input::Files(_)) {
                            fatal_io_errors.fetch_add(1, Ordering::Relaxed);
                            record_error(&fatal_errors, format!("{name}: failed to read shader file"));
                        } else {
                            failed.fetch_add(1, Ordering::Relaxed);
                            record_error(&errors, format!("{name}: failed to inflate shader record"));
                        }
                    }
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
                let Some(source) = PrecompileSource::parse(&blob, allow_fspx) else {
                    if startup.is_some() && !matches!(shader::classify(&blob).0, shader::Kind::Dxil | shader::Kind::Dxbc) {
                        failed.fetch_add(1, Ordering::Relaxed);
                        record_error(&errors, format!("{name}: unrecognized shader container"));
                    }
                    record_done();
                    continue;
                };
                let driver_compute = matches!(source, PrecompileSource::Fspx);
                if driver_compute {
                    fspx_seen.fetch_add(1, Ordering::Relaxed);
                }
                if !source.matches_stage(only) {
                    record_done();
                    continue;
                }
                if !matches!(input, Input::Module { .. }) && startup.and_then(|p| p.only.as_ref()).is_some_and(|used| !used.contains(&crate::hle::d3d12x::real::shader_key(&blob))) {
                    record_done();
                    continue;
                }
                // a compute program as a title's pipeline translates it (`pso::console_to_dxil_in`):
                // into the translation cache too, so the title does not translate it again
                if driver_compute {
                    fspx_selected.fetch_add(1, Ordering::Relaxed);
                }
                let Some(sh) = source.non_compute(&blob) else {
                    if let Some(coverage) = coverage {
                        match coverage.covers(i, &blob) {
                            Ok(true) => { record_done(); continue; }
                            Err(e) => {
                                fatal_io_errors.fetch_add(1, Ordering::Relaxed);
                                record_error(&fatal_errors, format!("{name}: {e}"));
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
                                        pipeline_failed.fetch_add(1, Ordering::Relaxed);
                                        record_error(&fatal_errors, format!("{name}: {e}"));
                                        record_done();
                                        continue;
                                    }
                                } else {
                                    let used = used_earlier.contains(&pipeline_key(&blob));
                                    pipeline_jobs.lock().unwrap().push(PipelineJob { used, prewarm_indirect, compiled: c });
                                }
                            }
                            tr_ok.fetch_add(1, Ordering::Relaxed);
                            compiled.fetch_add(1, Ordering::Relaxed)
                        }
                        Err(e) => {
                            record_error(&errors, format!("{name}: {}", first_error_line(&e)));
                            failed.fetch_add(1, Ordering::Relaxed)
                        }
                    };
                    record_done();
                    continue;
                };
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
                                        pipeline_failed.fetch_add(1, Ordering::Relaxed);
                                        record_error(&fatal_errors, format!("{name}: {e}"));
                                        record_done();
                                        continue;
                                    }
                                } else {
                                    let used = used_earlier.contains(&pipeline_key(&blob));
                                    pipeline_jobs.lock().unwrap().push(PipelineJob { used, prewarm_indirect: false, compiled: c });
                                }
                            }
                            tr_ok.fetch_add(1, Ordering::Relaxed);
                            compiled.fetch_add(1, Ordering::Relaxed)
                        }
                        Err(e) => {
                            record_error(&errors, format!("{name}: {}", first_error_line(&e)));
                            failed.fetch_add(1, Ordering::Relaxed)
                        }
                    };
                    record_done();
                    continue;
                }
                let mut record_failed = false;
                for (stage, sampler_base, split, windows) in standalone_graphics_variants(&blob, &sh, graphics_split, windows) {
                    match recomp::pso::console_to_dxil_in(&blob, stage, sampler_base, split, windows) {
                        Ok(_) => {
                            tr_ok.fetch_add(1, Ordering::Relaxed);
                            compiled.fetch_add(1, Ordering::Relaxed)
                        }
                        Err(e) => {
                            record_error(&errors, format!("{name}: {}", first_error_line(&e)));
                            record_failed = true;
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
                                    record_error(&errors, format!("{name}: {e}"));
                                    record_failed = true;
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
                                    record_error(&errors, format!("{name}: {}", first_error_line(&e)));
                                    record_failed = true;
                                    failed.fetch_add(1, Ordering::Relaxed)
                                }
                            };
                        }
                    }
                }
                if !record_failed {
                    if let Some(proof) = &pack_proof { proof.record(i, stage_outputs); }
                }
                record_done();
            }).expect("a precompile thread");
        }
    });
    if allow_fspx && startup.is_some() {
        crate::xlog_info!("Shader preparation: FSPX compute records in this pass: {} validated, {} selected", fspx_seen.into_inner(), fspx_selected.into_inner());
    }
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
    let translation_failed = failed.into_inner();
    let pipeline_failed = pipeline_failed.into_inner();
    let fatal_io_errors = fatal_io_errors.into_inner();
    let compiled_count = compiled.into_inner();
    let cached_count = cached.into_inner();
    let tr_ok_final = tr_ok.into_inner();
    let tr_hit_delta = (recomp::dxc::cache_stats().hits.saturating_sub(base_tr_hits) as usize).min(tr_ok_final);
    let (summary_compiled, summary_reused) = if crate::hle::d3d12x::pso_async::shader_prep_trace_enabled() {
        (compiled_count.saturating_sub(tr_hit_delta), cached_count.saturating_add(tr_hit_delta))
    } else {
        (compiled_count, cached_count)
    };
    let skipped_count = skipped.into_inner();
    let skipped_reason = if startup.is_some() { "runtime pairing or unsupported translation" } else { "GS – paired at pipeline creation" };
    if let Some(ComputeCoverage::Published(_, selected, _)) = coverage {
        let count = selected.lock().unwrap().len();
        if count != 0 { crate::xlog_info!("Shader preparation: {count} byte-matched compute records will be built by the staged corpus"); }
    }
    println!(
        "compiled {}, already cached {}, errors {}, skipped ({skipped_reason}) {}, time {:.1} s",
        compiled_count,
        cached_count,
        translation_failed + pipeline_failed + fatal_io_errors,
        skipped_count,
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
    let fatal_errors = fatal_errors.into_inner().unwrap();
    for e in &errors { println!("  {e}"); }
    for e in &fatal_errors { println!("  {e}"); }
    let first_translation_error = errors.first().cloned();
    let first_fatal = fatal_errors.first().cloned();
    let refused = pipelines.map_or(0, |p| p.refused.load(Ordering::Relaxed));
    let capped = pipelines.map_or(0, |p| p.capped.load(Ordering::Relaxed));
    let device_removed = pipelines.and_then(|p| unsafe { p.dev.GetDeviceRemovedReason() }.err().map(|e| e.to_string()));
    if mandatory {
        // (no pipelines here when worker processes build them: `pipelines_in_workers`)
        let outcome = PrecompileOutcome {
            cancelled: startup.is_some_and(|p| p.cancel.load(Ordering::Relaxed)),
            fatal_io_errors,
            translation_failed,
            pipeline_failed,
            refused,
            capped,
            device_removed,
            first_fatal,
            first_translation_error: first_translation_error.clone(),
        };
        evaluate_precompile_outcome(strict, &outcome)?;
        if translation_failed > 0 && startup.is_some() {
            let first = first_translation_error
                .as_deref()
                .unwrap_or("check shader translation diagnostics");
            crate::xlog_warn!(
                "Shader preparation: continuing in best-effort mode after {translation_failed} record translation failures (first: {}); set UCL_PREPARE_STRICT=1 to abort on translation failures",
                sanitize_single_line(first),
            );
            for e in &errors {
                crate::xlog_warn!("Shader preparation: translation failure: {}", sanitize_single_line(e));
            }
        }
    }
    if let Some(proof) = pack_proof { proof.save(); }
    let translate_phase = PhaseSummary {
        compiled: summary_compiled,
        reused: summary_reused,
        skipped: skipped_count,
        failed: translation_failed,
        first_error: if translation_failed > 0 { first_translation_error } else { None },
    };
    let compute_phase = match pipelines {
        Some(p) => PhaseSummary {
            compiled: p.created.load(Ordering::Relaxed),
            reused: p.reused.load(Ordering::Relaxed) + p.verified.load(Ordering::Relaxed),
            skipped: if startup.is_none() { skipped_count } else { 0 },
            failed: if startup.is_none() { translation_failed } else { 0 },
            first_error: if startup.is_none() && translation_failed > 0 {
                translate_phase.first_error.clone()
            } else {
                None
            },
        },
        None => PhaseSummary::default(),
    };
    if std::env::var_os("UCL_PRECOMPILE_PARENT").is_some() {
        if let Some(first) = compute_phase.first_error.as_deref() {
            eprintln!("compute pipelines first error: {}", sanitize_single_line(first));
        }
        eprintln!(
            "compute pipelines: {} compiled, {} reused, {} skipped, {} failed",
            compute_phase.compiled,
            compute_phase.reused,
            compute_phase.skipped,
            compute_phase.failed,
        );
    }
    Ok(PrecompileSummary {
        translate: translate_phase,
        compute: compute_phase,
    })
}

#[cfg(test)]
mod fspx_precompile_tests {
    use super::*;
    use crate::gpu::xbox::tests::{fssm, sample, CODE};

    // Synthetic DXBC with one ACCC part. Entry 0 carries the group size,
    // entry 6 holds a 36-byte prefix and a single s_endpgm instruction.
    fn driver_compute() -> Vec<u8> {
        fn word(bytes: &mut [u8], at: usize, n: u32) {
            bytes[at..at + 4].copy_from_slice(&n.to_le_bytes());
        }
        let mut bytes = vec![0u8; 44 + 0x74];
        bytes[..4].copy_from_slice(b"DXBC");
        word(&mut bytes, 20, 1);
        word(&mut bytes, 24, 44 + 0x74);
        word(&mut bytes, 28, 1);
        word(&mut bytes, 32, 36);
        bytes[36..40].copy_from_slice(b"ACCC");
        word(&mut bytes, 40, 0x74);
        let part = &mut bytes[44..];
        part[..4].copy_from_slice(b"FSPX");
        word(part, 4, 1);
        word(part, 8, 2);
        word(part, 12, 0x74);
        word(part, 0x14, 0x30);
        word(part, 0x18, 0x1c);
        word(part, 0x20, 6);
        word(part, 0x24, 0x4c);
        word(part, 0x28, 0x28);
        word(part, 0x3c, 8 | (4 << 16));
        word(part, 0x40, 1);
        word(part, 0x70, 0xbf81_0000);
        bytes
    }

    #[test]
    fn precompile_checks_staged_driver_compute_by_exact_bytes_without_a_device() {
        // Isolate both runs from parallel tests. An exact worker match needs no D3D12 device.
        let Ok(child) = std::env::var("UCL_TEST_PREPARE_FSPX_CHILD") else {
            let test = concat!(module_path!(), "::precompile_checks_staged_driver_compute_by_exact_bytes_without_a_device");
            let (_, test) = test.split_once("::").unwrap();
            for enabled in ["0", "1"] {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", test, "--nocapture"])
                    .env("UCL_TEST_PREPARE_FSPX_CHILD", enabled)
                    .env("UCL_PREPARE_FSPX", enabled)
                    .env_remove("UCL_PRECOMPILE_SLICE")
                    .env_remove("UCL_PRECOMPILE_PARENT")
                    .output().unwrap();
                assert!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                    "UCL_PREPARE_FSPX={enabled}: {output:?}");
            }
            return;
        };
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("ucl-fspx-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let base = root.join(".ucl/pso-corpus");
        let dir = base.join("compute");
        std::fs::create_dir_all(&dir).unwrap();
        let blob = driver_compute();
        let key = shader::fnv64(&blob);
        let file = dir.join(format!("{key:016x}.dxbc"));
        std::fs::write(&file, &blob).unwrap();
        std::fs::write(base.join("windows"), "4").unwrap();
        std::fs::write(base.join("complete"), "0 1").unwrap();
        let corpus = pso_corpus::discover(&root).unwrap().unwrap();
        let input = Input::Files(vec![file.clone()]);
        let module = Input::Module { path: root.join("unused.dll"), stamp: String::new(), shaders: vec![blob.clone()] };
        let module_coverage = ComputeCoverage::Published(&corpus, Mutex::default(), AtomicUsize::new(0));
        precompile(&module, 1, 4, Some(false), Some("cs"), false, None, None, None,
            std::time::Instant::now(), None, Some(&module_coverage), true).unwrap();
        let ComputeCoverage::Published(_, seen, _) = module_coverage else { unreachable!() };
        assert_eq!(seen.into_inner().unwrap().get(&0), Some(&key));
        let coverage = ComputeCoverage::Published(&corpus, Mutex::default(), AtomicUsize::new(0));
        // A matching staged source stops before translation, pipeline creation or any GPU call.
        let result = precompile(&input, 1, 4, Some(false), Some("cs"), false, None, None, None,
            std::time::Instant::now(), None, Some(&coverage), true);
        let ComputeCoverage::Published(_, selected, _) = coverage else { unreachable!() };
        let observed = selected.into_inner().unwrap();
        std::fs::remove_file(file).unwrap();
        std::fs::remove_file(base.join("windows")).unwrap();
        std::fs::remove_file(base.join("complete")).unwrap();
        for dir in [dir, base, root.join(".ucl"), root] { std::fs::remove_dir(dir).unwrap(); }
        result.unwrap();
        assert_eq!(observed.get(&0).copied(), (child == "1").then_some(key),
            "only opted-in FSPX records should reach compute coverage");
    }

    #[test]
    fn embedded_compute_needs_a_complete_container_and_skips_duplicate_copies() {
        let a = driver_compute();
        let mut b = a.clone();
        b[4] ^= 1;
        let mut bytes = vec![1, 2, 3];
        let mut bad = a.clone();
        bad[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        bytes.extend_from_slice(&bad);
        bytes.extend_from_slice(&a);
        bytes.extend_from_slice(&a);
        bytes.extend_from_slice(&b);
        bytes.extend_from_slice(&b[..b.len() - 1]);
        let records = embedded_compute::containers(&bytes).unwrap();
        assert_eq!(records, [a.clone(), b]);
        for i in 0..a.len() {
            assert!(embedded_compute::containers(&a[..i]).unwrap().is_empty());
        }
        let mut invalid = a.clone();
        invalid[44..48].copy_from_slice(b"XXXX");
        assert!(embedded_compute::containers(&invalid).unwrap().is_empty());
        let mut padded = a.clone();
        padded.extend_from_slice(&[0; 8]);
        let len = padded.len() as u32;
        padded[24..28].copy_from_slice(&len.to_le_bytes());
        assert!(embedded_compute::containers(&padded).unwrap().is_empty());
        assert!(embedded_compute::containers(&bad.repeat(4097)).is_none());
    }

    #[test]
    fn embedded_compute_worker_rechecks_the_module_before_using_coverage_indices() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("ucl-embedded-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let file = root.join("compute.DLL");
        let blob = driver_compute();
        let bytes = [b"prefix".as_slice(), &blob, b"suffix"].concat();
        std::fs::write(&file, &bytes).unwrap();
        std::fs::write(root.join("other.txt"), &bytes).unwrap();
        let mut inputs = Vec::new();
        assert!(embedded_compute::append(&root, &mut inputs, &AtomicBool::new(true), None).is_err());
        assert!(inputs.is_empty());
        embedded_compute::append(&root, &mut inputs, &AtomicBool::new(false), Some(&HashSet::new())).unwrap();
        assert!(inputs.is_empty());
        embedded_compute::append(&root, &mut inputs, &AtomicBool::new(false), None).unwrap();
        assert_eq!(inputs.len(), 1);
        let input = &inputs[0];
        let mut cmd = std::process::Command::new("unused");
        embedded_compute::mark(&mut cmd, input);
        let stamp = cmd.get_envs().find(|(k, _)| *k == "UCL_PRECOMPILE_FSPX_MODULE").unwrap().1.unwrap().to_str().unwrap();
        let worker = embedded_compute::reopen(&file, stamp).unwrap();
        for suffix in ["", "11", "0", "x"] {
            let bad = format!("{}/{suffix}", shader::fnv64(&bytes));
            assert!(embedded_compute::reopen(&file, &bad).is_none());
        }
        assert_eq!(input.len(), 1);
        assert_eq!(input_lpt_order(&worker, 1, Some("cs")), [0]);
        assert_eq!(worker.get(0), input.get(0));
        assert_eq!(worker.get(0).1.unwrap(), blob);
        let key = crate::hle::d3d12x::real::shader_key(&blob);
        assert_eq!(selected_keys(&blob, &HashSet::from([key])), [key]);
        assert!(selected_keys(&blob, &HashSet::from([key ^ 2])).is_empty());
        let mut changed = bytes.clone();
        changed[0] ^= 1;
        std::fs::write(&file, &changed).unwrap();
        assert!(embedded_compute::reopen(&file, stamp).is_none());
        embedded_compute::mark(&mut cmd, &Input::Files(vec![]));
        assert!(cmd.get_envs().all(|(_, v)| v.is_none()));
        std::fs::remove_file(file).unwrap();
        std::fs::remove_file(root.join("other.txt")).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn embedded_compute_selection_freezes_conflicting_histories_in_record_order() {
        let blobs: Vec<_> = (0..4).map(|i| {
            let mut blob = driver_compute();
            blob[4] = i;
            blob
        }).collect();
        let keys: Vec<_> = blobs.iter().map(|b| pipeline_key(b)).collect();
        let shaders = HashSet::from([keys[1]]);
        let pipelines = HashSet::from([keys[3]]);
        let used = embedded_compute::used(Some(&shaders), pipelines.clone());
        let (tag, selected) = embedded_compute::select(blobs.clone(), used.as_ref(), 9);
        assert_eq!(tag, "9/0101");
        assert_eq!(selected, [blobs[1].clone(), blobs[3].clone()]);
        let all = embedded_compute::used(None, pipelines);
        assert_eq!(embedded_compute::select(blobs.clone(), all.as_ref(), 9).1, blobs);
        let raw = HashSet::from([shader::fnv64(&blobs[2])]);
        assert!(embedded_compute::select(blobs, Some(&raw), 9).1.is_empty());
    }

    #[test]
    fn driver_compute_matches_runtime_and_goes_to_compute_worker_only() {
        let blob = driver_compute();
        assert!(xbox::parse(&blob).is_none());
        assert!(recomp::pso::is_console(&blob));
        assert_eq!(recomp::pso::compute_shape(&blob).unwrap().0, [8, 4, 1]);
        assert!(is_compute_container(&blob));
        assert!(PrecompileSource::parse(&blob, false).is_none());
        let source = PrecompileSource::parse(&blob, true).unwrap();
        assert!(source.matches_stage(None));
        assert!(source.matches_stage(Some("cs")));
        assert!(source.matches_stage(Some("CS")));
        assert!(!source.matches_stage(Some("ps")));
        assert!(!source.matches_stage(Some("ms")));
        assert!(source.non_compute(&blob).is_none());
    }

    #[test]
    fn invalid_driver_compute_never_enters_the_compute_worker() {
        let blob = driver_compute();
        for end in 0..blob.len() {
            assert!(PrecompileSource::parse(&blob[..end], true).is_none());
        }
        for at in [36, 44, 44 + 0x3c, 44 + 0x72] {
            let mut bad = blob.clone();
            bad[at] = 0;
            assert!(!recomp::pso::is_console(&bad));
            assert!(PrecompileSource::parse(&bad, true).is_none());
        }
    }

    #[test]
    fn xdat_route_is_unchanged() {
        let cs = super::super::tests::compute_sample();
        let source = PrecompileSource::parse(&cs, true).unwrap();
        assert!(source.matches_stage(Some("cs")));
        assert!(source.non_compute(&cs).is_none());
        let vs = sample(1, &[fssm(&CODE, &[(4, 0)])]);
        let source = PrecompileSource::parse(&vs, true).unwrap();
        assert!(!source.matches_stage(Some("cs")));
        assert!(source.matches_stage(Some("vs")));
        assert!(source.non_compute(&vs).is_some());
    }
}

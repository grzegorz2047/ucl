//! Preparing the shaders of a title before it is launched, and the state of its cache.
use super::*;

#[derive(Default)]
pub(crate) struct LaunchPreparation {
    pub adapter: String,
    pub done: AtomicUsize,
    pub total: AtomicUsize,
    pub cancel: std::sync::atomic::AtomicBool,
    /// The worker processes building compute pipelines (0: none; `done` and `total` then count
    /// the records translated here, with them the records the workers have passed).
    pub workers: AtomicUsize,
    /// The workers build graphics pipelines (`graphics_in_workers`): `done` and `total` count those.
    pub graphics: std::sync::atomic::AtomicBool,
    /// While replaying the discovered corpus, only verified native successes advance `done`.
    pub corpus: std::sync::atomic::AtomicBool,
    /// The shaders earlier runs used (`pso_async::earlier_used_shaders`), when there are any:
    /// only their records are translated before the title starts, and it translates another
    /// when it first uses it. `UCL_PREPARE_ALL=1`: every record, as without the list.
    pub only: Option<HashSet<u64>>,
    /// Live split progress counters for the current preparation phase (`UCL_TRACE_SHADER_PREP=1`).
    pub compiled: AtomicUsize,
    pub cached: AtomicUsize,
    pub waiting: AtomicUsize,
}

impl LaunchPreparation {
    pub(crate) fn reset_phase_counts(&self) {
        self.compiled.store(0, Ordering::Relaxed);
        self.cached.store(0, Ordering::Relaxed);
        self.waiting.store(0, Ordering::Relaxed);
    }

    pub(crate) fn phase_counts(&self) -> (usize, usize, usize) {
        (
            self.compiled.load(Ordering::Relaxed),
            self.cached.load(Ordering::Relaxed),
            self.waiting.load(Ordering::Relaxed),
        )
    }

    pub(crate) fn begin_corpus(&self, total: usize) {
        self.done.store(0, Ordering::Relaxed);
        self.total.store(total, Ordering::Relaxed);
        self.reset_phase_counts();
        self.waiting.store(total, Ordering::Relaxed);
        self.corpus.store(true, Ordering::Release);
    }

    pub(crate) fn complete_corpus(&self, count: usize) -> Result<(), String> {
        if self.cancel.load(Ordering::Relaxed) { return Err("Pipeline preparation cancelled".into()); }
        if !self.corpus.load(Ordering::Acquire) || count > self.total.load(Ordering::Relaxed) {
            return Err("Native completion count exceeds the discovered corpus".into());
        }
        self.done.fetch_max(count, Ordering::Release);
        Ok(())
    }

    pub(crate) fn check_corpus_complete(&self) -> Result<(), String> {
        if self.cancel.load(Ordering::Relaxed) { return Err("Pipeline preparation cancelled".into()); }
        let done = self.done.load(Ordering::Acquire);
        let total = self.total.load(Ordering::Relaxed);
        if !self.corpus.load(Ordering::Acquire) || total == 0 || done != total {
            return Err(format!("Native pipeline preparation incomplete: {done} of {total} recipes confirmed"));
        }
        Ok(())
    }
}

/// Unpacked shader containers in the title's shaders directory. Do not follow directory
/// junctions into another tree or back into the shader directory.
fn loose_inputs(dir: &Path, files: &mut Vec<PathBuf>) -> std::io::Result<()> {
    use std::os::windows::fs::MetadataExt;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let metadata = entry.metadata()?;
        if metadata.file_attributes() & windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT != 0 { continue; }
        let path = entry.path();
        if metadata.is_dir() {
            loose_inputs(&path, files)?;
        } else if path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("dxbc")) {
            files.push(path);
        }
    }
    Ok(())
}

pub(crate) fn prepare_for_launch(root: &Path, progress: &LaunchPreparation) -> Result<(), String> {
    let cache_only = std::env::var("UCL_PREPARE_CACHE_ONLY").is_ok_and(|v| v.trim() == "1");
    let summary = pso_corpus::summary(root)?;
    if let Some(corpus) = &summary {
        if warm_library::reuse(corpus, &progress.adapter, cache_only) {
            if embedded_compute::enabled() {
                crate::xlog_info!("Shader preparation: reusing the packaged library, skipping optional module search");
            }
            let (graphics, compute) = corpus.counts();
            let total = graphics.checked_add(compute).ok_or("Pipeline corpus count overflow")?;
            progress.begin_corpus(total);
            progress.complete_corpus(total)?;
            crate::xlog_info!("Pipeline preparation: reused the complete native pipeline libraries ({total} recipes)");
            return Ok(());
        }
        cache_only_miss(true, cache_only)?;
    } else {
        cache_only_miss(false, cache_only)?;
    }
    let corpus = pso_corpus::discover(root)?;
    let cutoff = std::env::var("UCL_PREPARE_HISTORY_PRESENT").ok();
    let seconds = std::env::var("UCL_PREPARE_HISTORY_SECONDS").ok();
    if let Some(options) = history_manifest::launch_options(cutoff.as_deref(), seconds.as_deref())? {
        let mut inputs = title_inputs(root)?;
        if embedded_compute::enabled() {
            embedded_compute::append(root, &mut inputs, &progress.cancel, None)?;
        }
        if inputs.is_empty() { return Err("No shader records are available for history preparation".into()) }
        let _ = open_preparation_device(&progress.adapter);
        let windows = recomp::pso::windows_for(crate::gpu::uma::configured_runtime_windows() as u32);
        let manifest = crate::gpu::recomp::dxc::cache_dir().join("pso-manifest.txt");
        let selected = history_manifest::launch_selection(&manifest, &options)?;
        progress.done.store(0, Ordering::Relaxed);
        progress.total.store(selected.compute.len() + selected.graphics.len(), Ordering::Relaxed);
        progress.workers.store(1, Ordering::Relaxed);
        let began = std::time::Instant::now();
        let mut timing = history_manifest::HistoryTiming::new(began, options.budget);
        history_manifest::prepare_launch(&mut inputs, selected.compute, &selected.graphics, &options,
            windows, &progress.adapter, progress, began, &mut timing)?;
        prepare_history_graphics(inputs, selected.graphics, windows, &progress.adapter, progress, began, options.budget, &mut timing)?;
        timing.finish();
        return Ok(());
    }
    let strict = prepare_strict(
        corpus.is_some(),
        cache_only,
        std::env::var("UCL_PREPARE_STRICT").ok().as_deref(),
    );
    prepare_title_inputs(root, progress, corpus.as_ref(), strict)?;
    if let Some(corpus) = corpus {
        corpus.prepare(progress)?;
        progress.check_corpus_complete()?;
    }
    Ok(())
}

pub(super) fn cache_only_miss(corpus_exists: bool, cache_only: bool) -> Result<(), String> {
    if !cache_only { return Ok(()) }
    Err(if corpus_exists {
        "UCL_PREPARE_CACHE_ONLY=1: the prepared native pipeline cache is not reusable"
    } else {
        "UCL_PREPARE_CACHE_ONLY=1: no complete prepared pipeline corpus exists"
    }.into())
}

pub fn cache_status(path: &Path) -> i32 {
    let root = if path.is_file() { path.parent().unwrap_or(path) } else { path };
    let corpus = match pso_corpus::summary(root) {
        Ok(Some(corpus)) => corpus,
        Ok(None) => { eprintln!("ucl cache status: no prepared pipeline corpus under {}", root.display()); return 1; }
        Err(e) => { eprintln!("ucl cache status: {e}"); return 1; }
    };
    match warm_library::status(&corpus, "auto") {
        Ok(lines) => { for line in lines { println!("{line}"); } 0 }
        Err(e) => { eprintln!("ucl cache status: {e}"); 1 }
    }
}

fn title_inputs(root: &Path) -> Result<Vec<Input>, String> {
    let mut inputs = Vec::new();
    let pack = root.join("shaders.rpf");
    if pack.try_exists().map_err(|e| e.to_string())? {
        let data = std::fs::read(&pack).map_err(|e| format!("Reading {}: {e}", pack.display()))?;
        if !data.starts_with(pack::RPF9_MAGIC) { return Err(format!("Unrecognized shader pack: {}", pack.display())); }
        let records = pack::scan(&data, 0x40);
        if records.is_empty() { return Err(format!("No readable shader records in {}", pack.display())); }
        inputs.push(Input::Pack { data, records });
    }
    let loose = root.join("shaders");
    if loose.is_dir() {
        let mut files = Vec::new();
        loose_inputs(&loose, &mut files).map_err(|e| format!("Reading {}: {e}", loose.display()))?;
        if !files.is_empty() { inputs.push(Input::Files(files)); }
    }
    Ok(inputs)
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct PreparationSummary {
    pub(super) strict: bool,
    pub(super) translate: PhaseSummary,
    pub(super) compute: PhaseSummary,
    pub(super) graphics: PhaseSummary,
}

impl PreparationSummary {
    /// Sum of independent per-phase failure counts across translate, compute, and graphics.
    /// Phase 1 (`translate`) and Phase 2 (`compute`) use different selection sets
    /// (earlier-used shaders vs. earlier-used pipeline keys), so each phase reports its own
    /// failure count without subtracting across phases.
    pub(super) fn total_failed(&self) -> usize {
        self.translate.failed + self.compute.failed + self.graphics.failed
    }

    pub(super) fn format_line(&self) -> String {
        let mode = if self.strict { "strict" } else { "best-effort" };
        format!(
            "Shader preparation summary (mode={mode}, failed={}): {} {} {}",
            self.total_failed(),
            self.translate.format_bracket("translate"),
            self.compute.format_bracket("compute"),
            self.graphics.format_bracket("graphics"),
        )
    }

    pub(super) fn format_split_line(&self) -> String {
        format!(
            "Shader preparation split: translate(compiled={} cached={}) compute(compiled={} cached={} waiting=0) graphics(compiled={} cached={} waiting=0)",
            self.translate.compiled,
            self.translate.reused,
            self.compute.compiled,
            self.compute.reused,
            self.graphics.compiled,
            self.graphics.reused,
        )
    }

    pub(super) fn log(&self) {
        let line = self.format_line();
        if self.total_failed() > 0 {
            crate::xlog_warn!("{line}");
        } else {
            crate::xlog_info!("{line}");
        }
        if crate::hle::d3d12x::pso_async::shader_prep_trace_enabled() {
            crate::xlog_info!("{}", self.format_split_line());
        }
    }
}

pub(super) fn run_pack_worker_phases(
    strict: bool,
    phase1: impl FnOnce(bool) -> Result<PrecompileSummary, String>,
    phase2: impl FnOnce(bool) -> Result<PhaseSummary, WorkerError>,
    in_process_fallback: impl FnOnce(bool) -> Result<PrecompileSummary, String>,
) -> Result<PrecompileSummary, String> {
    let mut p1 = phase1(strict)?;
    match phase2(strict) {
        Ok(compute) => {
            // Keep Phase 1 (`translate`) and Phase 2 (`compute`) failure counts and
            // `first_error` independent: Phase 1 selects via earlier-used shaders whereas
            // Phase 2 selects via earlier-used compute pipeline keys, so subtracting counts
            // across phases would risk silently dropping a distinct Phase 2 failure and its
            // diagnostic.
            p1.compute.merge(&compute);
            Ok(p1)
        }
        Err(WorkerError::Unsupported) => in_process_fallback(strict),
        Err(WorkerError::Failed(msg)) => Err(msg),
    }
}

pub(super) fn run_prepared_phases(
    strict: bool,
    run_inputs: impl FnOnce(&mut PreparationSummary) -> Result<(), String>,
    run_graphics: impl FnOnce() -> Result<PhaseSummary, String>,
) -> Result<PreparationSummary, String> {
    let mut summary = PreparationSummary { strict, ..Default::default() };
    run_inputs(&mut summary)?;
    summary.graphics = run_graphics()?;
    Ok(summary)
}

const fn should_open_preparation_device_eagerly(
    has_inputs: bool,
    strict: bool,
    has_corpus: bool,
    in_process_only: bool,
    library_enabled: bool,
) -> bool {
    has_inputs || strict || has_corpus || !in_process_only || library_enabled
}

fn prepare_title_inputs(root: &Path, progress: &LaunchPreparation, corpus: Option<&pso_corpus::Corpus>, strict: bool) -> Result<(), String> {
    let mut inputs = title_inputs(root)?;
    if embedded_compute::enabled() {
        let used = embedded_compute::used(progress.only.as_ref(), crate::hle::d3d12x::pso_async::earlier_used_keys());
        embedded_compute::append(root, &mut inputs, &progress.cancel, used.as_ref())?;
    }
    let pack = root.join("shaders.rpf");
    progress.total.store(inputs.iter().map(Input::len).sum(), Ordering::Relaxed);
    // Empty inputs can still have buildable graphics history with embedded shaders.
    // Probe before any real work, but avoid creating a throwaway device just to defer recipes.
    let pending_windows = std::cell::LazyCell::new(|| {
        let _ = open_preparation_device(&progress.adapter);
        recomp::pso::windows_for(crate::gpu::uma::configured_runtime_windows() as u32)
    });
    if should_open_preparation_device_eagerly(
        !inputs.is_empty(),
        strict,
        corpus.is_some(),
        in_process_only(),
        local_pipeline_library::enabled(),
    ) {
        std::cell::LazyCell::force(&pending_windows);
    }
    let workers = prepare_workers();
    let summary = run_prepared_phases(
        strict,
        |summary| {
            for input in &inputs {
                let windows = *pending_windows;
                let coverage = corpus.filter(|c| c.compute_directory().is_some())
                    .map(|corpus| ComputeCoverage::Published(corpus, Mutex::default(), AtomicUsize::new(0)));
                if progress.cancel.load(Ordering::Relaxed) { return Err("Shader preparation cancelled".into()); }
                // a pack: its stages here, its compute pipelines in worker processes (the driver builds
                // about two pipelines at a time for one process, whatever the processors); when worker
                // subprocesses are unavailable (--in-process or ERROR_NOT_SUPPORTED), build in-process.
                let phase = if workers > 1 && !in_process_only() && matches!(input, Input::Pack { .. } | Input::Module { .. }) {
                    let done_before = progress.done.load(Ordering::Relaxed);
                    run_pack_worker_phases(
                        strict,
                        |strict| precompile(input, usize::MAX, windows, None, None, false, None, None, None,
                            std::time::Instant::now(), Some(progress), coverage.as_ref(), strict),
                        |strict| {
                            if progress.cancel.load(Ordering::Relaxed) {
                                return Err(WorkerError::Failed("Shader preparation cancelled".into()));
                            }
                            if coverage.as_ref().is_some_and(ComputeCoverage::all_staged) {
                                return Ok(PhaseSummary::default());
                            }
                            pipelines_in_workers(&pack, windows, workers, input, progress, coverage.as_ref(), strict)
                        },
                        |strict| {
                            set_in_process_only(true);
                            progress.done.store(done_before, Ordering::Relaxed);
                            let coverage = corpus.filter(|c| c.compute_directory().is_some())
                                .map(|corpus| ComputeCoverage::Published(corpus, Mutex::default(), AtomicUsize::new(0)));
                            crate::xlog_info!("Shader preparation: child worker processes are unsupported on this host – building compute pipelines in-process");
                            precompile(input, usize::MAX, windows, None, None, true, None, None, None,
                                std::time::Instant::now(), Some(progress), coverage.as_ref(), strict)
                        },
                    )?
                } else {
                    precompile(input, usize::MAX, windows, None, None, true, None, None, None,
                        std::time::Instant::now(), Some(progress), coverage.as_ref(), strict)?
                };
                summary.translate.merge(&phase.translate);
                summary.compute.merge(&phase.compute);
            }
            if progress.cancel.load(Ordering::Relaxed) { return Err("Shader preparation cancelled".into()); }
            Ok(())
        },
        || {
            if std::env::var("UCL_PREPARE_GRAPHICS").is_ok_and(|v| v.trim() == "0") {
                return Ok(PhaseSummary::default());
            }
            graphics_in_workers(&inputs, || *pending_windows, workers, progress, corpus.and_then(|c| c.graphics_path()))
        },
    )?;
    summary.log();
    if corpus.is_none()
        && local_pipeline_library::enabled()
        && !progress.cancel.load(Ordering::Relaxed)
    {
        local_pipeline_library::consolidate_best_effort(
            &inputs,
            progress,
            summary.compute.compiled > 0,
            summary.graphics.compiled > 0,
        );
    }
    Ok(())
}

#[cfg(test)]
mod defer_empty_tests {
    use super::should_open_preparation_device_eagerly;

    #[test]
    fn empty_in_process_best_effort_preparation_defers_device_probe() {
        assert!(!should_open_preparation_device_eagerly(false, false, false, true, false));
        assert!(should_open_preparation_device_eagerly(true, false, false, true, false));
        assert!(should_open_preparation_device_eagerly(false, true, false, true, false));
        assert!(should_open_preparation_device_eagerly(false, false, true, true, false));
        assert!(should_open_preparation_device_eagerly(false, false, false, false, false));
        assert!(should_open_preparation_device_eagerly(false, false, false, true, true));
    }
}

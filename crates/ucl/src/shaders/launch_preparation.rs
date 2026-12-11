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
}

impl LaunchPreparation {
    pub(crate) fn begin_corpus(&self, total: usize) {
        self.done.store(0, Ordering::Relaxed);
        self.total.store(total, Ordering::Relaxed);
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
    if let Some(options) = milestone::launch_options(cutoff.as_deref(), seconds.as_deref())? {
        let inputs = title_inputs(root)?;
        if inputs.is_empty() { return Err("No shader records are available for history preparation".into()) }
        let mut windows = crate::gpu::uma::configured_runtime_windows() as u32;
        if windows > 1 && recomp::pso::heap_windows() { windows |= recomp::HEAP_WINDOWS; }
        let manifest = crate::gpu::recomp::dxc::cache_dir().join("pso-manifest.txt");
        let selected = milestone::launch_selection(&manifest, &options)?;
        progress.done.store(0, Ordering::Relaxed);
        progress.total.store(selected.compute.len() + selected.graphics.len(), Ordering::Relaxed);
        progress.workers.store(1, Ordering::Relaxed);
        let began = std::time::Instant::now();
        let mut timing = milestone::HistoryTiming::new(began, options.budget);
        milestone::prepare_launch(&inputs, selected.compute, &options, windows, &progress.adapter, progress, began, &mut timing)?;
        prepare_history_graphics(&inputs, selected.graphics, windows, &progress.adapter, progress, began, options.budget, &mut timing)?;
        timing.finish();
        return Ok(());
    }
    prepare_title_inputs(root, progress, corpus.as_ref())?;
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

fn prepare_title_inputs(root: &Path, progress: &LaunchPreparation, corpus: Option<&pso_corpus::Corpus>) -> Result<(), String> {
    let inputs = title_inputs(root)?;
    let pack = root.join("shaders.rpf");
    progress.total.store(inputs.iter().map(Input::len).sum(), Ordering::Relaxed);
    let mut windows = crate::gpu::uma::configured_runtime_windows() as u32;
    if windows > 1 && recomp::pso::heap_windows() { windows |= recomp::HEAP_WINDOWS; }
    let workers = prepare_workers();
    for input in &inputs {
        let mut coverage = corpus.filter(|c| c.compute_directory().is_some())
            .map(|corpus| ComputeCoverage::Published(corpus, Mutex::default(), AtomicUsize::new(0)));
        if progress.cancel.load(Ordering::Relaxed) { return Err("Shader preparation cancelled".into()); }
        // a pack: its stages here, its compute pipelines in worker processes (the driver builds
        // about two pipelines at a time for one process, whatever the processors); when worker
        // subprocesses are unavailable (--in-process or ERROR_NOT_SUPPORTED), build in-process.
        if workers > 1 && !in_process_only() && matches!(input, Input::Pack { .. }) {
            let n = input.len();
            let done_before = progress.done.load(Ordering::Relaxed);
            precompile(input, usize::MAX, windows, None, None, false, None, None, None,
                std::time::Instant::now(), Some(progress), coverage.as_ref())?;
            if progress.cancel.load(Ordering::Relaxed) { return Err("Shader preparation cancelled".into()); }
            if coverage.as_ref().is_some_and(ComputeCoverage::all_staged) { continue; }
            match pipelines_in_workers(&pack, windows, workers, n, progress, coverage.as_ref()) {
                Ok(()) => continue,
                Err(WorkerError::Unsupported) => {
                    set_in_process_only(true);
                    progress.done.store(done_before, Ordering::Relaxed);
                    coverage = corpus.filter(|c| c.compute_directory().is_some())
                        .map(|corpus| ComputeCoverage::Published(corpus, Mutex::default(), AtomicUsize::new(0)));
                    crate::xlog_info!("Shader preparation: child worker processes are unsupported on this host – building compute pipelines in-process");
                }
                Err(WorkerError::Failed(msg)) => return Err(msg),
            }
        }
        precompile(input, usize::MAX, windows, None, None, true, None, None, None,
            std::time::Instant::now(), Some(progress), coverage.as_ref())?;
    }
    if progress.cancel.load(Ordering::Relaxed) { return Err("Shader preparation cancelled".into()); }
    if std::env::var("UCL_PREPARE_GRAPHICS").is_ok_and(|v| v.trim() == "0") { return Ok(()); }
    graphics_in_workers(&inputs, windows, workers, progress, corpus.and_then(|c| c.graphics_path()))
}

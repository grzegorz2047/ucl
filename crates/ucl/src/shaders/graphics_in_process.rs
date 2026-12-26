//! Graphics pipelines built in this process.
use super::*;

/// Build recorded graphics pipelines in the host process (without calling `uma::leave_out`) when
/// child worker processes are unsupported or disabled (`--in-process`).
pub(super) fn build_graphics_in_process(
    records: &[(Vec<u8>, GraphicsHistoryRecord)],
    buildable: &[usize],
    shaders: &HashMap<u64, Vec<u8>>,
    windows: u32,
    progress: &LaunchPreparation,
    t0: std::time::Instant,
) -> Result<PhaseSummary, String> {
    use crate::hle::d3d12x::real;
    let (done_before, total_before) = (progress.done.load(Ordering::Relaxed), progress.total.load(Ordering::Relaxed));
    let (compiled_before, cached_before, waiting_before) = progress.phase_counts();
    progress.done.store(0, Ordering::Relaxed);
    progress.total.store(buildable.len(), Ordering::Relaxed);
    progress.reset_phase_counts();
    progress.waiting.store(buildable.len(), Ordering::Relaxed);
    progress.workers.store(1, Ordering::Relaxed);
    progress.graphics.store(true, Ordering::Relaxed);
    let gfx_windows = windows;
    struct TitleWindowsGuard(u32);
    impl Drop for TitleWindowsGuard {
        fn drop(&mut self) {
            recomp::pso::set_title_windows(self.0);
        }
    }
    let _title_windows_guard = TitleWindowsGuard(recomp::pso::title_windows());
    recomp::pso::set_title_windows(gfx_windows);
    let cache_before = real::driver_cache_stats();
    let pipelines = Pipelines::for_adapter(&progress.adapter);
    let result = (|| -> Result<(usize, usize), String> {
        let pipelines = pipelines?;
        let recipe_keys: Vec<u64> = buildable.iter().map(|&idx| shader::fnv64(&records[idx].0)).collect();
        let cache = recomp::dxc::cache_dir();
        let book = warm_replay::graphics_native_key(&pipelines.dev).and_then(|key| {
            let known = warm_replay::driver_files(&cache.join("driver")).unwrap_or_default();
            warm_replay::Index::open(&cache, &known, key, gfx_windows)
        });
        let device = real::PreparedDevice::new(pipelines.dev);
        let device_raw = device.raw();
        let threads = corpus_threads(None, pipeline_threads()).min(buildable.len().max(1));
        crate::xlog_info!(
            "Shader preparation: building {} graphics pipelines in-process ({threads} threads)",
            buildable.len()
        );
        let next = AtomicUsize::new(0);
        let made = AtomicUsize::new(0);
        let refused = AtomicUsize::new(0);
        let verified = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| loop {
                    if progress.cancel.load(Ordering::Relaxed) { break; }
                    let pos = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&index) = buildable.get(pos) else { break };
                    let r = &records[index].1;
                    let key = recipe_keys[pos];
                    let code = |key| shaders.get(&key).map(Vec::as_slice);
                    let run = || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match r {
                        GraphicsHistoryRecord::Legacy(record) => {
                            let desc = record.desc(record.shaders.map(code));
                            unsafe { real::prepare_graphics(device_raw, &desc, record.depth_bounds) }
                        }
                        GraphicsHistoryRecord::Mesh(record) => {
                            unsafe { real::replay_mesh_record(device_raw, record, record.shaders.map(code)).is_ok() }
                        }
                        GraphicsHistoryRecord::GraphicsStream(record) => {
                            unsafe { real::replay_graphics_stream_record(device_raw, record, record.shaders.map(code)).is_ok() }
                        }
                    })).unwrap_or(false);
                    let ok = if let Some(book) = &book {
                        if book.can_defer(key) {
                            verified.fetch_add(1, Ordering::Relaxed);
                            true
                        } else {
                            let (ok, files) = warm_replay::capture(run);
                            if ok { book.add(key, files, matches!(r, GraphicsHistoryRecord::Mesh(_))); }
                            ok
                        }
                    } else {
                        run()
                    };
                    if ok {
                        let d = made.fetch_add(1, Ordering::Relaxed) + 1;
                        progress.done.store(d, Ordering::Relaxed);
                        let v = verified.load(Ordering::Relaxed);
                        let hits = real::driver_cache_stats().0.saturating_sub(cache_before.0) as usize;
                        let cached_now = v.saturating_add(hits).min(d);
                        progress.cached.store(cached_now, Ordering::Relaxed);
                        progress.compiled.store(d.saturating_sub(cached_now), Ordering::Relaxed);
                        progress.waiting.store(buildable.len().saturating_sub(d), Ordering::Relaxed);
                    } else {
                        refused.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        if let Some(book) = book { book.save(); }
        if progress.cancel.load(Ordering::Relaxed) {
            return Err("Shader preparation cancelled".into());
        }
        let made = made.into_inner();
        let refused = refused.into_inner();
        if refused != 0 || made != buildable.len() {
            return Err(format!("Graphics preparation incomplete: {made} of {} confirmed, {refused} refused", buildable.len()));
        }
        Ok((made, verified.into_inner()))
    })();
    progress.graphics.store(false, Ordering::Relaxed);
    progress.workers.store(0, Ordering::Relaxed);
    progress.total.store(total_before, Ordering::Relaxed);
    progress.done.store(done_before, Ordering::Relaxed);
    progress.compiled.store(compiled_before, Ordering::Relaxed);
    progress.cached.store(cached_before, Ordering::Relaxed);
    progress.waiting.store(waiting_before, Ordering::Relaxed);
    let (made, verified) = result?;
    let cache_after = real::driver_cache_stats();
    let from_disk = cache_after.0.saturating_sub(cache_before.0);
    let kept = cache_after.2.saturating_sub(cache_before.2);
    crate::xlog_info!(
        "Shader preparation: graphics pipelines done in-process in {:.0} s: {made} made ({verified} previously verified), 0 failed; driver blobs: {from_disk} from disk, {kept} kept",
        t0.elapsed().as_secs_f64(),
    );
    let (compiled, reused) = graphics_compiled_reused(made, verified, from_disk as usize, kept as usize);
    Ok(PhaseSummary { compiled, reused, skipped: 0, failed: 0, first_error: None })
}

/// Build a staged corpus graphics job file in-process (without calling `uma::leave_out`) when
/// spawning worker subprocesses is unsupported.
pub(in crate) fn run_graphics_job_in_process(
    job: &Path,
    count: usize,
    windows: u32,
    parallel: usize,
    progress: &LaunchPreparation,
) -> Result<(), String> {
    use crate::hle::d3d12x::real;
    struct PipelineLibraryGuard(bool);
    impl Drop for PipelineLibraryGuard {
        fn drop(&mut self) {
            if self.0 {
                pipeline_library::abort();
            }
        }
    }
    let mut shaders = HashMap::new();
    let mut records = Vec::new();
    let mut recipe_keys = Vec::new();
    for (key, entry) in gfx_records::read_job(job)? {
        match entry {
            gfx_records::Entry::Shader(key, code) => {
                if real::shader_key(&code) != key || shaders.get(&key).is_some_and(|prior| prior != &code) {
                    return Err(format!("Invalid or conflicting shader {key:016x} in {}", job.display()));
                }
                shaders.insert(key, code);
            }
            entry => if let Some(record) = GraphicsHistoryRecord::from_entry(entry) {
                records.push(record);
                recipe_keys.push(key);
            },
        }
    }
    let (ready, missing) = buildable(records.iter(), &shaders);
    if missing != 0 || ready.len() != count {
        return Err(format!("Graphics preparation incomplete: {missing} missing shaders ({} of {count} buildable)", ready.len()));
    }
    struct TitleWindowsGuard(u32);
    impl Drop for TitleWindowsGuard {
        fn drop(&mut self) {
            recomp::pso::set_title_windows(self.0);
        }
    }
    let _title_windows_guard = TitleWindowsGuard(recomp::pso::title_windows());
    recomp::pso::set_title_windows(windows);
    let pipelines = Pipelines::for_adapter(&progress.adapter)?;
    let library_path = job.with_file_name("graphics.plib.pending");
    let cache = recomp::dxc::cache_dir();
    let book = warm_replay::graphics_native_key(&pipelines.dev).and_then(|key| {
        let known = warm_replay::driver_files(&cache.join("driver")).unwrap_or_default();
        warm_replay::Index::open(&cache, &known, key, windows)
    });
    pipeline_library::begin(&pipelines.dev, Some(&library_path.with_extension("")))?;
    // Declare `device` before `lib_guard` so `lib_guard` drops first (releasing any `NativeLibrary`
    // references via `pipeline_library::abort`) before `PreparedDevice::drop` releases the device.
    let device = real::PreparedDevice::new(pipelines.dev);
    let mut lib_guard = PipelineLibraryGuard(true);
    let device_raw = device.raw();
    let cache_before = real::driver_cache_stats();
    let verified = AtomicUsize::new(0);
    let threads = parallel.clamp(1, 32).min(ready.len().max(1));
    let next = AtomicUsize::new(0);
    let made = Mutex::new(0usize);
    let failed = AtomicUsize::new(0);
    let error: Mutex<Option<String>> = Mutex::new(None);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                if progress.cancel.load(Ordering::Acquire) || error.lock().unwrap().is_some() { break; }
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&index) = ready.get(i) else { break };
                let r = &records[index];
                let code = |key| shaders.get(&key).map(Vec::as_slice);
                let key = recipe_keys[index];
                let run = || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match r {
                    GraphicsHistoryRecord::Legacy(record) => {
                        let desc = record.desc(record.shaders.map(code));
                        unsafe { real::prepare_graphics(device_raw, &desc, record.depth_bounds) }
                    }
                    GraphicsHistoryRecord::Mesh(record) => {
                        unsafe { real::replay_mesh_record(device_raw, record, record.shaders.map(code)).is_ok() }
                    }
                    GraphicsHistoryRecord::GraphicsStream(record) => {
                        unsafe { real::replay_graphics_stream_record(device_raw, record, record.shaders.map(code)).is_ok() }
                    }
                })).unwrap_or(false);
                let ok = if let Some(book) = &book {
                    if !pipeline_library::building() && book.can_defer(key) {
                        verified.fetch_add(1, Ordering::Relaxed);
                        true
                    } else {
                        let (ok, files) = warm_replay::capture(run);
                        if ok { book.add(key, files, matches!(r, GraphicsHistoryRecord::Mesh(_))); }
                        ok
                    }
                } else { run() };
                if ok {
                    let mut m = made.lock().unwrap();
                    *m += 1;
                    let d = *m;
                    let v = verified.load(Ordering::Relaxed);
                    let hits = real::driver_cache_stats().0.saturating_sub(cache_before.0) as usize;
                    let cached_now = v.saturating_add(hits).min(d);
                    progress.cached.store(cached_now, Ordering::Relaxed);
                    progress.compiled.store(d.saturating_sub(cached_now), Ordering::Relaxed);
                    progress.waiting.store(count.saturating_sub(d), Ordering::Relaxed);
                    if let Err(e) = progress.complete_corpus(d) {
                        error.lock().unwrap().get_or_insert(e);
                        break;
                    }
                } else {
                    failed.fetch_add(1, Ordering::Relaxed);
                    error.lock().unwrap().get_or_insert_with(|| format!("Graphics preparation failed on recipe {}", index + 1));
                    break;
                }
            });
        }
    });
    if let Some(book) = book { book.save(); }
    if progress.cancel.load(Ordering::Acquire) {
        return Err("Pipeline preparation cancelled".into());
    }
    if let Some(e) = error.into_inner().unwrap() {
        return Err(e);
    }
    let failed = failed.into_inner();
    let made = made.into_inner().unwrap();
    if failed != 0 || made != count {
        return Err(format!("Graphics preparation incomplete: {made} of {count} confirmed, {failed} refused"));
    }
    if pipeline_library::building() {
        lib_guard.0 = false;
        pipeline_library::finish(&library_path)?;
    } else {
        lib_guard.0 = false;
    }
    drop(lib_guard);
    drop(device);
    progress.complete_corpus(count)
}

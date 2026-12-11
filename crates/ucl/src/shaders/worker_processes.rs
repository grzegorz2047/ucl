//! Worker processes for builds: how many, their command lines, their progress.
use super::*;

/// Set by `launcher::run_host_here` (`--in-process`) or after `Command::spawn` fails with
/// `ERROR_NOT_SUPPORTED` (`os error 50`, e.g. single-process Wine runtimes).
static IN_PROCESS_ONLY: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_in_process_only(value: bool) {
    IN_PROCESS_ONLY.store(value, Ordering::Release);
}

pub(in crate) fn in_process_only() -> bool {
    IN_PROCESS_ONLY.load(Ordering::Acquire)
}

pub(in crate) fn spawn_unsupported(err: &std::io::Error) -> bool {
    err.kind() == std::io::ErrorKind::Unsupported || err.raw_os_error() == Some(50)
}

pub(super) enum WorkerError {
    Unsupported,
    Failed(String),
}

/// `UCL_PREPARE_WORKERS`: the processes that build a pack's compute pipelines before a title
/// starts (1: in this process, as before). Unset: the logical processors less four, and no
/// more than 3 GB of the commit the system has left for each.
pub(super) fn prepare_workers() -> usize {
    if let Some(n) = std::env::var("UCL_PREPARE_WORKERS").ok().and_then(|v| v.parse::<usize>().ok()) {
        return n.clamp(1, 32);
    }
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let (used, limit) = crate::host::system_commit();
    workers_for_commit(cores, used, limit)
}

/// The workers for `cores` logical processors and the system's commit charge `used` and its
/// `limit`, both in bytes as `host::system_commit` gives them.
pub(super) fn workers_for_commit(cores: usize, used: u64, limit: u64) -> usize {
    workers_for(cores, limit.saturating_sub(used) >> 20)
}

/// The workers for `cores` logical processors (threads, not cores) and `free_mb` of commit left.
pub(super) fn workers_for(cores: usize, free_mb: u64) -> usize {
    cores.saturating_sub(4).min(32).min((free_mb / 3072) as usize).max(1)
}

/// The record count of a builder's progress line (`  400/26503 (12 s)`).
pub(super) fn progress_count(line: &str) -> Option<usize> {
    let (d, rest) = line.trim().split_once('/')?;
    let (n, rest) = rest.split_once(' ')?;
    n.parse::<usize>().ok()?;
    if !rest.starts_with('(') { return None; }
    d.parse().ok()
}

#[derive(Default)]
pub(super) struct WorkerOutput {
    pub(super) summary: String,
    pub(super) first_error: Option<String>,
    pub(super) verified: usize,
}

/// The compute pipelines of `pack` built by `workers` processes of this program, each on its own
/// slice of the records (`UCL_PRECOMPILE_SLICE`). A failed worker prevents guest entry.
pub(super) fn pipelines_in_workers(pack: &Path, windows: u32, workers: usize, records: usize, progress: &LaunchPreparation,
                        coverage: Option<&ComputeCoverage>, strict: bool) -> Result<PhaseSummary, WorkerError> {
    let me = std::env::current_exe().map_err(|e| WorkerError::Failed(e.to_string()))?;
    let series_s = crate::hle::d3d12x::pso_async::profile_is_series_s();
    let map = coverage.map(|c| c.slice_file()).transpose().map_err(WorkerError::Failed)?.flatten();
    // only the pipelines an earlier run of the title used, when that list exists and the title's
    // shaders are limited to those an earlier run used (`LaunchPreparation::only`; the title
    // builds another when it first uses it)
    let used_only = progress.only.is_some() && !crate::hle::d3d12x::pso_async::earlier_used_keys().is_empty();
    let t0 = std::time::Instant::now();
    crate::xlog_info!("Shader preparation: compute pipelines in {workers} worker processes{}", if used_only { ", those an earlier run used" } else { "" });
    let (cancelled, failed, all_unsupported, outputs) = in_workers(workers, records, progress, |i| {
        let mut c = pipeline_worker_command(&me, pack, windows, used_only, &format!("{i}/{workers}"), series_s, strict);
        if let Some((file, dir)) = &map { c.env(COVERAGE_MAP, &file.0).env(COVERAGE_DIR, dir); }
        if std::env::var_os("UCL_ADAPTER").is_none() && !progress.adapter.is_empty() { c.env("UCL_ADAPTER", &progress.adapter); }
        c
    });
    if cancelled { return Err(WorkerError::Failed("Shader preparation cancelled".into())); }
    if all_unsupported { return Err(WorkerError::Unsupported); }
    if failed != 0 { return Err(WorkerError::Failed(format!("{failed} of {workers} compute pipeline workers failed"))); }
    let mut summary = PhaseSummary::default();
    for out in outputs {
        if let Some([compiled, reused, skipped, failed_records]) = compute_summary(&out.summary) {
            summary.compiled += compiled;
            summary.reused += reused;
            summary.skipped += skipped;
            summary.failed += failed_records;
        }
        if summary.first_error.is_none() {
            summary.first_error = out.first_error;
        }
    }
    if strict && summary.failed > 0 {
        let first = summary.first_error.as_deref().unwrap_or("see compute worker diagnostics");
        return Err(WorkerError::Failed(format!(
            "Compute pipeline preparation stopped: {} record failures. {first}",
            summary.failed,
        )));
    }
    if summary.failed > 0 {
        let first = summary.first_error.as_deref().unwrap_or("see compute worker diagnostics");
        crate::xlog_warn!(
            "Shader preparation: compute pipelines continued in best-effort mode with {} translation failures (first: {first})",
            summary.failed,
        );
    }
    crate::xlog_info!(
        "Shader preparation: compute pipelines done in {:.0} s: {} compiled, {} reused, {} skipped, {} failed ({failed} of {workers} workers failed)",
        t0.elapsed().as_secs_f64(), summary.compiled, summary.reused, summary.skipped, summary.failed
    );
    Ok(summary)
}

/// Compute pipeline worker `slice` (`i/n`) of `pack`, with the console profile: the worker reads
/// that profile's used-pipeline list (`used_pipelines_name`).
pub(super) fn pipeline_worker_command(me: &Path, pack: &Path, windows: u32, used_only: bool, slice: &str, series_s: bool, strict: bool) -> std::process::Command {
    let mut c = worker_command(me);
    c.arg("shaders").arg(pack).args(["--precompile", "--only", "cs", "--pipelines", "--windows"]).arg((windows & !recomp::HEAP_WINDOWS).to_string());
    if used_only { c.arg("--used-only"); }
    c.env("UCL_PRECOMPILE_SLICE", slice);
    c.env("UCL_DEVICE_TYPE", if series_s { "lockhart" } else { "anaconda" });
    c.env("UCL_PREPARE_STRICT", if strict { "1" } else { "0" });
    c
}

/// A preparation worker: this program, not a host and not a launcher's child, a builder that
/// ends when this process does.
pub(super) fn worker_command(me: &Path) -> std::process::Command {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let mut c = std::process::Command::new(me);
    for gone in ["UCL_HOST", "UCL_PREPARATION_PARENT", "UCL_PREPARATION_MENU", "UCL_RUN_SECONDS", COVERAGE_MAP, COVERAGE_DIR] { c.env_remove(gone); }
    c.env("UCL_PRECOMPILE_PARENT", std::process::id().to_string());
    if std::env::var_os("UCL_DXC_THREADS").is_none() { c.env("UCL_DXC_THREADS", "2"); }
    if std::env::var_os("UCL_PIPELINE_THREADS").is_none() { c.env("UCL_PIPELINE_THREADS", "1"); }
    c.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::piped()).creation_flags(CREATE_NO_WINDOW);
    c
}

/// `workers` worker processes (`command(i)`), their progress lines (`progress_count`, each of its
/// own part) the count of `records` in all on the screen while they run: whether preparation was
/// cancelled (they are ended then), how many failed, and the summary/diagnostic lines each wrote
/// (`graphics_summary` / `compute_summary`).
pub(super) fn in_workers(workers: usize, records: usize, progress: &LaunchPreparation, mut command: impl FnMut(usize) -> std::process::Command) -> (bool, usize, bool, Vec<WorkerOutput>) {
    use std::io::BufRead;
    // the workers' pass has its own count on the screen: the records they have passed
    let (done_before, total_before) = (progress.done.load(Ordering::Relaxed), progress.total.load(Ordering::Relaxed));
    progress.done.store(0, Ordering::Relaxed);
    progress.total.store(records, Ordering::Relaxed);
    progress.workers.store(workers, Ordering::Relaxed);
    let counts: Vec<AtomicUsize> = (0..workers).map(|_| AtomicUsize::new(0)).collect();
    let outputs: Vec<Mutex<WorkerOutput>> = (0..workers).map(|_| Mutex::new(WorkerOutput::default())).collect();
    let mut children = Vec::new();
    let mut unsupported_spawns = 0usize;
    for i in 0..workers {
        match command(i).spawn() {
            Ok(child) => children.push((i, child)),
            Err(e) => {
                if spawn_unsupported(&e) {
                    unsupported_spawns += 1;
                }
                crate::xlog_warn!("Shader preparation: worker {i} did not start: {e}");
            }
        }
    }
    let all_unsupported = children.is_empty() && workers > 0 && unsupported_spawns == workers;
    let cancelled = std::thread::scope(|s| {
        for (i, child) in children.iter_mut() {
            let Some(err) = child.stderr.take() else { continue };
            let (count, output) = (&counts[*i], &outputs[*i]);
            s.spawn(move || {
                // (a builder ends its progress lines with a line feed; others pass by)
                let mut r = std::io::BufReader::new(err);
                let mut buf = Vec::new();
                while r.read_until(b'\n', &mut buf).is_ok_and(|n| n > 0) {
                    for part in String::from_utf8_lossy(&buf).split(['\r', '\n']) {
                        if let Some(d) = progress_count(part) { count.store(d, Ordering::Relaxed); }
                        if graphics_summary(part).is_some() || compute_summary(part).is_some() {
                            output.lock().unwrap().summary = part.to_string();
                        } else if let Some(first) = compute_first_error(part) {
                            let mut guard = output.lock().unwrap();
                            if guard.first_error.is_none() {
                                guard.first_error = Some(first.to_string());
                            }
                        } else if let Some(verified) = graphics_verified_count(part) {
                            output.lock().unwrap().verified = verified;
                        }
                    }
                    buf.clear();
                }
            });
        }
        loop {
            // (a worker counts the records of its own slice)
            let d: usize = counts.iter().map(|c| c.load(Ordering::Relaxed)).sum();
            progress.done.store(d.min(records), Ordering::Relaxed);
            if progress.cancel.load(Ordering::Relaxed) {
                for (_, child) in children.iter_mut() { let _ = child.kill(); }
                return true;
            }
            if children.iter_mut().all(|(_, child)| !matches!(child.try_wait(), Ok(None))) { return false; }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    });
    let mut failed = workers - children.len();
    for (i, child) in children.iter_mut() {
        match child.wait() {
            Ok(st) if st.success() => {}
            Ok(st) => { failed += 1; crate::xlog_warn!("Shader preparation: worker {i} ended with {st}"); }
            Err(e) => { failed += 1; crate::xlog_warn!("Shader preparation: worker {i}: {e}"); }
        }
    }
    progress.workers.store(0, Ordering::Relaxed);
    progress.total.store(total_before, Ordering::Relaxed);
    progress.done.store(done_before, Ordering::Relaxed);
    (cancelled, failed, all_unsupported, outputs.into_iter().map(|s| s.into_inner().unwrap()).collect())
}

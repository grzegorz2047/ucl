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

/// Number of dynamic work-stealing slices (`UCL_PRECOMPILE_SLICE=i/N`) for Phase 2 compute
/// pipeline preparation (`UCL_PREPARE_COMPUTE_CHUNKS`).
/// - `0`: legacy 1 static slice per worker.
/// - `N > 0`: `N` clamped to `[workers, 64]` (and `<= records`).
/// - Unset: `(workers * 4).min(32)` when `workers > 1 && records >= 256` so each worker exits
///   and returns driver compiler memory to the OS between chunks while dynamically balancing load.
pub(super) fn compute_chunk_count(env_val: Option<&str>, records: usize, workers: usize) -> usize {
    let workers = workers.max(1);
    if records == 0 {
        return 0;
    }
    let max_chunks = records.min(64).max(1);
    let min_chunks = workers.min(max_chunks);
    if let Some(raw) = env_val.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(n) = raw.parse::<usize>() {
            return if n == 0 {
                workers.min(records)
            } else {
                n.clamp(min_chunks, max_chunks)
            };
        }
    }
    if workers > 1 && records >= 256 {
        workers.saturating_mul(4).min(32).max(workers).min(records)
    } else {
        workers.min(records)
    }
}

/// Exact number of records visited by each slice `i/total_chunks` (`pos % total_chunks == i`
/// for `pos in 0..records`). The sum of all counts always equals `records`.
pub(super) fn compute_slice_counts(records: usize, total_chunks: usize) -> Vec<usize> {
    if total_chunks == 0 {
        return Vec::new();
    }
    (0..total_chunks)
        .map(|i| if i < records { (records - 1 - i) / total_chunks + 1 } else { 0 })
        .collect()
}

/// The compute pipelines of `pack` built by `workers` processes of this program, dynamically
/// stealing smaller slices (`UCL_PRECOMPILE_SLICE`) so driver compiler memory is recycled between
/// chunks. A failed chunk prevents guest entry.
pub(super) fn pipelines_in_workers(pack: &Path, windows: u32, workers: usize, input: &Input, progress: &LaunchPreparation,
                        coverage: Option<&ComputeCoverage>, strict: bool) -> Result<PhaseSummary, WorkerError> {
    let records = input.len();
    let pack = match input {
        Input::Pack { .. } => pack,
        Input::Module { path, .. } => path.as_path(),
        Input::Files(_) => return Err(WorkerError::Unsupported),
    };
    let me = std::env::current_exe().map_err(|e| WorkerError::Failed(e.to_string()))?;
    let series_s = crate::hle::d3d12x::pso_async::profile_is_series_s();
    let map = coverage.map(|c| c.slice_file()).transpose().map_err(WorkerError::Failed)?.flatten();
    // only the pipelines an earlier run of the title used, when that list exists and the title's
    // shaders are limited to those an earlier run used (`LaunchPreparation::only`; the title
    // builds another when it first uses it)
    // Module records were filtered once by the parent. Do not select again
    // from a different history or recycle a process for each small slice.
    let module = matches!(input, Input::Module { .. });
    let used_only = !module && progress.only.is_some() && !crate::hle::d3d12x::pso_async::earlier_used_keys().is_empty();
    let total_chunks = if module { workers.min(records).max(1) } else { compute_chunk_count(
        std::env::var("UCL_PREPARE_COMPUTE_CHUNKS").ok().as_deref(),
        records,
        workers,
    ) };
    let chunk_counts = compute_slice_counts(records, total_chunks);
    let child_pipeline_threads = effective_worker_pipeline_threads(
        std::env::var("UCL_PIPELINE_THREADS").ok().as_deref(),
    );
    let t0 = std::time::Instant::now();
    crate::xlog_info!(
        "Shader preparation: compute pipelines in {workers} worker processes ({total_chunks} chunks, pipeline_threads={child_pipeline_threads}/worker){}",
        if used_only { ", those an earlier run used" } else { "" },
    );
    let (cancelled, failed, all_unsupported, outputs) = in_worker_pool(workers, &chunk_counts, progress, |chunk_idx| {
        let mut c = pipeline_worker_command(&me, pack, windows, used_only, &format!("{chunk_idx}/{total_chunks}"), series_s, strict);
        embedded_compute::mark(&mut c, input);
        c.env("UCL_PREPARE_OUTER_WORKERS", workers.max(1).to_string());
        if let Some((file, dir)) = &map { c.env(COVERAGE_MAP, &file.0).env(COVERAGE_DIR, dir); }
        if std::env::var_os("UCL_ADAPTER").is_none() && !progress.adapter.is_empty() { c.env("UCL_ADAPTER", &progress.adapter); }
        c
    });
    if cancelled { return Err(WorkerError::Failed("Shader preparation cancelled".into())); }
    if all_unsupported { return Err(WorkerError::Unsupported); }
    if failed != 0 { return Err(WorkerError::Failed(format!("{failed} of {total_chunks} compute pipeline chunks failed"))); }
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

/// Parse a positive worker thread override (trimming surrounding whitespace and clamping `0` to
/// `1`), falling back to `default` when unset or non-numeric. Writing the normalized integer
/// string into child worker commands ensures child parsers without `.trim()` still honor padded
/// user overrides.
pub(super) fn normalized_worker_threads(env_val: Option<&str>, default: usize) -> usize {
    env_val
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(default.max(1), |n| n.max(1))
}

/// Effective per-worker `UCL_PIPELINE_THREADS` for multi-worker preparation children: defaults to
/// `1` (so `workers` processes bound cross-process driver compiles to `workers` total) unless the
/// user explicitly sets a numeric `UCL_PIPELINE_THREADS`.
pub(super) fn effective_worker_pipeline_threads(env_val: Option<&str>) -> usize {
    normalized_worker_threads(env_val, 1)
}

/// Compute pipeline worker `slice` (`i/n`) of `pack`, with the console profile: the worker reads
/// that profile's used-pipeline list (`used_pipelines_name`).
pub(super) fn pipeline_worker_command(me: &Path, pack: &Path, windows: u32, used_only: bool, slice: &str, series_s: bool, strict: bool) -> std::process::Command {
    let outer_workers = precompile_slice(false, Some(slice)).map_or(1, |(_, total)| total.max(1));
    let mut c = worker_command_for_workers(me, outer_workers);
    c.arg("shaders").arg(pack).args(["--precompile", "--only", "cs", "--pipelines", "--windows"]).arg((windows & !recomp::WINDOW_FLAGS).to_string());
    if used_only { c.arg("--used-only"); }
    c.env("UCL_PRECOMPILE_SLICE", slice);
    c.env("UCL_DEVICE_TYPE", if series_s { "lockhart" } else { "anaconda" });
    c.env("UCL_PREPARE_STRICT", if strict { "1" } else { "0" });
    c
}

/// Build a preparation worker command with explicit normalized thread-override env inputs.
pub(super) fn worker_command_with_thread_envs(
    me: &Path,
    outer_workers: usize,
    dxc_env: Option<&str>,
    pipeline_env: Option<&str>,
) -> std::process::Command {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let mut c = std::process::Command::new(me);
    for gone in ["UCL_HOST", "UCL_PREPARATION_PARENT", "UCL_PREPARATION_MENU", "UCL_RUN_SECONDS", COVERAGE_MAP, COVERAGE_DIR] { c.env_remove(gone); }
    c.env("UCL_PRECOMPILE_PARENT", std::process::id().to_string());
    c.env("UCL_PREPARE_OUTER_WORKERS", outer_workers.max(1).to_string());
    c.env("UCL_DXC_THREADS", normalized_worker_threads(dxc_env, 2).to_string());
    c.env("UCL_PIPELINE_THREADS", normalized_worker_threads(pipeline_env, 1).to_string());
    c.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::piped()).creation_flags(CREATE_NO_WINDOW);
    c
}

/// A preparation worker: this program, not a host and not a launcher's child, a builder that
/// ends when this process does. Injects `UCL_PREPARE_OUTER_WORKERS` and normalized positive
/// values for `UCL_DXC_THREADS` (default `2`) and `UCL_PIPELINE_THREADS` (default `1`).
pub(super) fn worker_command_for_workers(me: &Path, outer_workers: usize) -> std::process::Command {
    worker_command_with_thread_envs(
        me,
        outer_workers,
        std::env::var("UCL_DXC_THREADS").ok().as_deref(),
        std::env::var("UCL_PIPELINE_THREADS").ok().as_deref(),
    )
}

/// A preparation worker with single-worker defaults (callers spawning a pool should prefer
/// `worker_command_for_workers` so `UCL_PREPARE_OUTER_WORKERS` reflects actual concurrency).
pub(super) fn worker_command(me: &Path) -> std::process::Command {
    worker_command_for_workers(me, 1)
}

/// Tracks monotonic record progress across dynamically recycled worker pool slots.
/// Each active slot holds the in-flight count of its current chunk; on completion the slot
/// counter is cleared before adding the chunk's record count to `completed`, and `advance`
/// applies a monotonic high-water floor clamped to `total`.
pub(super) struct PoolProgress {
    total: usize,
    completed: AtomicUsize,
    high_water: AtomicUsize,
    slots: Vec<AtomicUsize>,
}

impl PoolProgress {
    pub(super) fn new(slots: usize, total: usize) -> Self {
        Self {
            total,
            completed: AtomicUsize::new(0),
            high_water: AtomicUsize::new(0),
            slots: (0..slots).map(|_| AtomicUsize::new(0)).collect(),
        }
    }

    pub(super) fn record_slot_progress(&self, slot: usize, count: usize, chunk_records: usize) {
        self.slots[slot].store(count.min(chunk_records), Ordering::Release);
    }

    pub(super) fn finish_chunk(&self, slot: usize, chunk_records: usize) {
        self.slots[slot].store(0, Ordering::Release);
        self.completed.fetch_add(chunk_records, Ordering::AcqRel);
    }

    pub(super) fn advance(&self) -> usize {
        let active: usize = self.slots.iter().map(|c| c.load(Ordering::Acquire)).sum();
        let raw = self.completed.load(Ordering::Acquire).saturating_add(active).min(self.total);
        self.high_water.fetch_max(raw, Ordering::AcqRel).max(raw)
    }
}

/// Pure chunk-dispatch state machine for `in_worker_pool`: stops launching new queued chunks
/// once a fatal worker failure or cancellation occurs while allowing already-running children
/// to drain cleanly.
pub(super) struct PoolSchedule {
    total_chunks: usize,
    next_chunk: usize,
    failed: usize,
    started_any: bool,
    initial_attempts: usize,
    unsupported_spawns: usize,
}

impl PoolSchedule {
    pub(super) fn new(total_chunks: usize) -> Self {
        Self {
            total_chunks,
            next_chunk: 0,
            failed: 0,
            started_any: false,
            initial_attempts: 0,
            unsupported_spawns: 0,
        }
    }

    pub(super) fn next_initial_chunk(&mut self, cancelled: bool) -> Option<usize> {
        if cancelled || self.next_chunk >= self.total_chunks {
            return None;
        }
        let idx = self.next_chunk;
        self.next_chunk += 1;
        self.initial_attempts += 1;
        Some(idx)
    }

    pub(super) fn note_initial_spawn(&mut self, started: bool, unsupported: bool) {
        if started {
            self.started_any = true;
        } else {
            self.failed += 1;
            if unsupported {
                self.unsupported_spawns += 1;
            }
        }
    }

    /// Outcome after the initial wave if zero workers started: `Some((cancelled, all_unsupported))`.
    /// Cancellation takes precedence over `all_unsupported` so a cancelled run never flips
    /// `IN_PROCESS_ONLY` or falls back to in-process D3D12 preparation.
    pub(super) fn initial_wave_stop(&self, cancelled: bool) -> Option<(bool, bool)> {
        if self.started_any {
            return None;
        }
        if cancelled {
            return Some((true, false));
        }
        let all_unsupported =
            self.initial_attempts > 0 && self.unsupported_spawns == self.initial_attempts;
        Some((false, all_unsupported))
    }

    pub(super) fn note_chunk_failed(&mut self) {
        self.failed += 1;
    }

    pub(super) fn next_refill_chunk(&mut self, cancelled: bool) -> Option<usize> {
        if cancelled || self.failed > 0 || self.next_chunk >= self.total_chunks {
            return None;
        }
        let idx = self.next_chunk;
        self.next_chunk += 1;
        Some(idx)
    }

    pub(super) fn is_done(&self, any_running: bool) -> bool {
        !any_running && (self.failed > 0 || self.next_chunk >= self.total_chunks)
    }

    pub(super) fn failed(&self) -> usize {
        self.failed
    }
}

struct ActiveSlot<'scope> {
    chunk_idx: usize,
    child: std::process::Child,
    reader: Option<std::thread::ScopedJoinHandle<'scope, WorkerOutput>>,
}

fn spawn_stderr_reader<'scope, 'env: 'scope>(
    s: &'scope std::thread::Scope<'scope, 'env>,
    err: std::process::ChildStderr,
    pool_progress: &'scope PoolProgress,
    slot: usize,
    chunk_len: usize,
) -> std::thread::ScopedJoinHandle<'scope, WorkerOutput> {
    use std::io::BufRead;
    s.spawn(move || {
        let mut output = WorkerOutput::default();
        // (a builder ends its progress lines with a line feed; others pass by)
        let mut r = std::io::BufReader::new(err);
        let mut buf = Vec::new();
        while r.read_until(b'\n', &mut buf).is_ok_and(|n| n > 0) {
            for part in String::from_utf8_lossy(&buf).split(['\r', '\n']) {
                if let Some(d) = progress_count(part) {
                    pool_progress.record_slot_progress(slot, d, chunk_len);
                }
                if graphics_summary(part).is_some() || compute_summary(part).is_some() {
                    output.summary = part.to_string();
                } else if let Some(first) = compute_first_error(part) {
                    if output.first_error.is_none() {
                        output.first_error = Some(first.to_string());
                    }
                } else if let Some(verified) = graphics_verified_count(part) {
                    output.verified = verified;
                }
            }
            buf.clear();
        }
        output
    })
}

/// Run `chunk_records.len()` worker chunks across at most `workers` concurrent child processes
/// (`spawn_chunk(chunk_idx)`). Whenever a child exits, its stderr reader is joined, its chunk's
/// record count is folded monotonically into `progress.done`, and the next queued chunk is
/// launched immediately into the freed slot — recycling driver compiler memory on every chunk
/// exit while dynamically balancing straggler chunks.
pub(super) fn in_worker_pool<F>(
    workers: usize,
    chunk_records: &[usize],
    progress: &LaunchPreparation,
    mut spawn_chunk: F,
) -> (bool, usize, bool, Vec<WorkerOutput>)
where
    F: FnMut(usize) -> std::process::Command,
{
    let total_chunks = chunk_records.len();
    if total_chunks == 0 {
        return (false, 0, false, Vec::new());
    }
    let concurrency = workers.clamp(1, total_chunks);
    let total_records: usize = chunk_records.iter().sum();

    struct ProgressRestore<'a> {
        progress: &'a LaunchPreparation,
        done_before: usize,
        total_before: usize,
    }
    impl Drop for ProgressRestore<'_> {
        fn drop(&mut self) {
            self.progress.workers.store(0, Ordering::Relaxed);
            self.progress.total.store(self.total_before, Ordering::Relaxed);
            self.progress.done.store(self.done_before, Ordering::Relaxed);
        }
    }

    let _restore = ProgressRestore {
        progress,
        done_before: progress.done.load(Ordering::Relaxed),
        total_before: progress.total.load(Ordering::Relaxed),
    };
    progress.done.store(0, Ordering::Relaxed);
    progress.total.store(total_records, Ordering::Relaxed);
    progress.workers.store(concurrency, Ordering::Relaxed);

    let pool_progress = PoolProgress::new(concurrency, total_records);
    std::thread::scope(|s| {
        let mut outputs: Vec<WorkerOutput> = (0..total_chunks).map(|_| WorkerOutput::default()).collect();
        if progress.cancel.load(Ordering::Relaxed) {
            return (true, 0, false, outputs);
        }
        let job = crate::child_job::KillOnCloseJob::new();
        let mut active: Vec<Option<ActiveSlot<'_>>> = (0..concurrency).map(|_| None).collect();
        let mut schedule = PoolSchedule::new(total_chunks);

        for slot in 0..concurrency {
            let Some(chunk_idx) = schedule.next_initial_chunk(progress.cancel.load(Ordering::Relaxed)) else {
                break;
            };
            match spawn_chunk(chunk_idx).spawn() {
                Ok(mut child) => {
                    if let Some(ref job) = job {
                        let _ = job.assign_child(&child);
                    }
                    crate::ram_telemetry::workers::on_spawn(child.id(), "compute");
                    schedule.note_initial_spawn(true, false);
                    let reader = child.stderr.take().map(|err| {
                        spawn_stderr_reader(s, err, &pool_progress, slot, chunk_records[chunk_idx])
                    });
                    active[slot] = Some(ActiveSlot { chunk_idx, child, reader });
                }
                Err(e) => {
                    schedule.note_initial_spawn(false, spawn_unsupported(&e));
                    pool_progress.finish_chunk(slot, chunk_records[chunk_idx]);
                    crate::xlog_warn!("Shader preparation: worker chunk {chunk_idx} did not start: {e}");
                }
            }
        }

        if let Some((cancelled, all_unsupported)) = schedule.initial_wave_stop(progress.cancel.load(Ordering::Relaxed)) {
            return (cancelled, schedule.failed(), all_unsupported, outputs);
        }

        let cancelled = loop {
            progress.done.fetch_max(pool_progress.advance(), Ordering::Relaxed);
            if progress.cancel.load(Ordering::Relaxed) {
                for slot_opt in active.iter_mut() {
                    if let Some(mut running) = slot_opt.take() {
                        let pid = running.child.id();
                        crate::ram_telemetry::workers::on_exit(pid);
                        let _ = running.child.kill();
                        let _ = running.child.wait();
                        if let Some(reader) = running.reader {
                            outputs[running.chunk_idx] = reader.join().unwrap_or_default();
                        }
                    }
                }
                break true;
            }

            crate::ram_telemetry::workers::poll_active();
            let mut any_running = false;
            let mut progress_made = false;
            for slot in 0..concurrency {
                let finished_status = match active[slot].as_mut() {
                    Some(running) => match running.child.try_wait() {
                        Ok(None) => {
                            any_running = true;
                            None
                        }
                        Ok(Some(status)) => Some(Ok(status)),
                        Err(e) => Some(Err(e)),
                    },
                    None => None,
                };

                if let Some(wait_result) = finished_status {
                    let mut running = active[slot].take().unwrap();
                    let chunk_idx = running.chunk_idx;
                    crate::ram_telemetry::workers::on_exit(running.child.id());
                    match wait_result {
                        Ok(st) if st.success() => {}
                        Ok(st) => {
                            schedule.note_chunk_failed();
                            crate::xlog_warn!("Shader preparation: worker chunk {chunk_idx} ended with {st}");
                        }
                        Err(e) => {
                            let _ = running.child.kill();
                            let _ = running.child.wait();
                            schedule.note_chunk_failed();
                            crate::xlog_warn!("Shader preparation: worker chunk {chunk_idx}: {e}");
                        }
                    }
                    if let Some(reader) = running.reader {
                        outputs[chunk_idx] = reader.join().unwrap_or_default();
                    }
                    pool_progress.finish_chunk(slot, chunk_records[chunk_idx]);
                    progress.done.fetch_max(pool_progress.advance(), Ordering::Relaxed);
                    progress_made = true;
                }

                if active[slot].is_none() {
                    if let Some(chunk_idx) = schedule.next_refill_chunk(progress.cancel.load(Ordering::Relaxed)) {
                        match spawn_chunk(chunk_idx).spawn() {
                            Ok(mut child) => {
                                if let Some(ref job) = job {
                                    let _ = job.assign_child(&child);
                                }
                                crate::ram_telemetry::workers::on_spawn(child.id(), "compute");
                                let reader = child.stderr.take().map(|err| {
                                    spawn_stderr_reader(s, err, &pool_progress, slot, chunk_records[chunk_idx])
                                });
                                active[slot] = Some(ActiveSlot { chunk_idx, child, reader });
                                any_running = true;
                            }
                            Err(e) => {
                                schedule.note_chunk_failed();
                                pool_progress.finish_chunk(slot, chunk_records[chunk_idx]);
                                progress.done.fetch_max(pool_progress.advance(), Ordering::Relaxed);
                                crate::xlog_warn!("Shader preparation: worker chunk {chunk_idx} did not start: {e}");
                                progress_made = true;
                            }
                        }
                    }
                }
            }

            if schedule.is_done(any_running) {
                progress.done.fetch_max(pool_progress.advance(), Ordering::Relaxed);
                break false;
            }
            if !progress_made {
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        };

        (cancelled, schedule.failed(), false, outputs)
    })
}

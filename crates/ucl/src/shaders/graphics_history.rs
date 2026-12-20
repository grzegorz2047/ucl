//! Graphics pipelines from the history of earlier runs, built in workers.
use super::*;

/// The graphics pipelines earlier runs used (`gfx_records`), built before the title starts by
/// `workers` processes of this program (`graphics_worker`) the way the title builds them, so the
/// title finds their translations and driver blobs on disk and builds each in milliseconds. In
/// worker processes as the compute pipelines: the driver builds about two pipelines at a time for
/// one process, and a driver that ends a worker ends no title. Their shaders come from the title's
/// shader files (`inputs`) by key, as those of `used-shaders.txt`; each worker gets a file of its
/// part (`gfx_records`' format, with the shaders it needs). A worker must confirm every recipe.
pub(super) fn exact_graphics_records(
    recipe_ids: &[u64], payloads: impl IntoIterator<Item = Vec<u8>>,
) -> Result<Vec<GraphicsHistoryRecord>, String> {
    let wanted: HashSet<_> = recipe_ids.iter().copied().collect();
    let mut found = HashMap::new();
    for payload in payloads {
        let id = gfx_records::payload_key(&payload);
        if !wanted.contains(&id) || found.contains_key(&id) { continue; }
        let entry = gfx_records::decode(&payload).ok_or_else(|| format!("Unrecognized graphics history recipe {id:016x}"))?;
        if let Some(record) = GraphicsHistoryRecord::from_entry(entry) { found.insert(id, record); }
    }
    let missing: Vec<_> = recipe_ids.iter().filter(|id| !found.contains_key(id)).map(|id| format!("{id:016x}")).collect();
    if !missing.is_empty() {
        return Err(format!("Missing exact graphics history recipes ({}): {}", missing.len(), missing.join(", ")));
    }
    Ok(recipe_ids.iter().map(|id| found.remove(id).unwrap()).collect())
}

// Only the selected bytecode and the decoded descriptors are needed during
// driver work. Finish the scoped readers and drop the archive before then.
fn resolve_history_shaders(
    inputs: Vec<Input>, shader_keys: HashSet<u64>, progress: &LaunchPreparation,
) -> HashMap<u64, Vec<u8>> {
    shaders_by_key(&inputs, shader_keys, progress)
}

#[cfg(all(test, feature = "t-core-host"))]
#[test]
fn history_tail_owned_graphics_sources_keep_only_selected_bytes() {
    let raw = b"selected graphics source";
    let key = crate::hle::d3d12x::real::shader_key(raw);
    let input = || {
        let data = miniz_oxide::deflate::compress_to_vec(raw, 1);
        let rec = pack::Record {
            name: "test".into(), offset: 0, flag: 0, data: 0, csize: data.len(), usize: raw.len(),
        };
        Input::Pack { data, records: vec![rec] }
    };
    let progress = LaunchPreparation::default();
    let load = || resolve_history_shaders(vec![input()], HashSet::from([key, key ^ 1]), &progress);
    assert_eq!(load(), HashMap::from([(key, raw.to_vec())]));
    progress.cancel.store(true, Ordering::Relaxed);
    assert!(load().is_empty());
}

pub(super) fn prepare_history_graphics(
    inputs: Vec<Input>, recipe_ids: Vec<u64>, windows: u32, adapter: &str,
    progress: &LaunchPreparation, began: std::time::Instant, budget: std::time::Duration,
    timing: &mut history_manifest::HistoryTiming,
) -> Result<(), String> {
    if recipe_ids.is_empty() || began.elapsed() >= budget { return Ok(()) }
    let mut payloads = Vec::new();
    for path in [gfx_records::path(), gfx_records::shared_history_path()] {
        if !path.try_exists().map_err(|e| e.to_string())? { continue; }
        payloads.extend(gfx_records::read_history_payloads(&path)?);
    }
    let records = exact_graphics_records(&recipe_ids, payloads)?;
    let shader_keys: HashSet<_> = records.iter().flat_map(|record| record.identity().1.iter().copied())
        .filter(|key| *key != 0).collect();
    let shaders = resolve_history_shaders(inputs, shader_keys, progress);
    let (ready, missing) = buildable(records.iter(), &shaders);
    if missing != 0 || ready.len() != records.len() {
        return Err(format!("{missing} exact graphics history recipes have missing or mismatched shaders"));
    }
    recomp::pso::set_title_windows(windows);
    recomp::dxc::set_memory_reserve(2);
    let cache_before = crate::hle::d3d12x::real::driver_cache_stats();
    // This code runs in the title process. Only graphics_worker is allowed
    // to retain its raw device and preparation cache policy until exit.
    let dev = Pipelines::for_adapter(adapter)?.dev;
    let prepared = crate::hle::d3d12x::real::PreparedDevice::new(dev);
    let device = prepared.raw();
    let mut confirmed = 0usize;
    for (recipe_id, record) in recipe_ids.iter().copied().zip(&records) {
        if progress.cancel.load(Ordering::Relaxed) { return Err("Pipeline preparation cancelled".into()) }
        if began.elapsed() >= budget { break }
        let code = |key| shaders.get(&key).map(Vec::as_slice);
        let kind = if matches!(record, GraphicsHistoryRecord::Mesh(_)) { "mesh" } else { "graphics" };
        let started = std::time::Instant::now();
        let ok = unsafe { match record {
            GraphicsHistoryRecord::Legacy(record) => {
                let desc = record.desc(record.shaders.map(code));
                crate::hle::d3d12x::real::prepare_graphics(device, &desc, record.depth_bounds)
            }
            GraphicsHistoryRecord::Mesh(record) =>
                crate::hle::d3d12x::real::replay_mesh_record(device, record, record.shaders.map(code)).is_ok(),
            GraphicsHistoryRecord::GraphicsStream(record) =>
                crate::hle::d3d12x::real::replay_graphics_stream_record(device, record, record.shaders.map(code)).is_ok(),
        }};
        timing.record(kind, recipe_id, started.elapsed());
        if !ok { return Err(format!("Graphics history recipe {:016x} failed", record.identity().0)) }
        confirmed += 1;
        progress.done.fetch_add(1, Ordering::Relaxed);
    }
    crate::xlog_info!(
        "History preparation: {confirmed} of {} exact graphics pipelines confirmed through the launch milestone in {:.1} s",
        records.len(), began.elapsed().as_secs_f64()
    );
    let cache_after = crate::hle::d3d12x::real::driver_cache_stats();
    crate::xlog_info!(
        "History preparation graphics cache outcomes: {} driver-blob hits, {} rejected blobs, {} new blobs",
        cache_after.0.saturating_sub(cache_before.0), cache_after.1.saturating_sub(cache_before.1),
        cache_after.2.saturating_sub(cache_before.2)
    );
    let release = std::time::Instant::now();
    drop(prepared);
    crate::xlog_info!("History preparation: graphics device cleanup took {} ms", release.elapsed().as_millis());
    Ok(())
}

/// Deterministic LPT (largest-processing-time first) ordering over `buildable` graphics record
/// indices: largest total referenced shader byte length descending, with deterministic tie-break
/// by ascending original record index.
pub(super) fn graphics_lpt_order(
    buildable: &[usize],
    records: &[(Vec<u8>, GraphicsHistoryRecord)],
    shaders: &HashMap<u64, Vec<u8>>,
) -> Vec<usize> {
    let mut keyed: Vec<(usize, usize)> = buildable
        .iter()
        .copied()
        .map(|idx| {
            let bytes: usize = records[idx]
                .1
                .identity()
                .1
                .iter()
                .filter(|&&k| k != 0)
                .map(|k| shaders.get(k).map_or(0, Vec::len))
                .sum();
            (idx, bytes)
        })
        .collect();
    keyed.sort_by(|&(ia, ba), &(ib, bb)| bb.cmp(&ba).then_with(|| ia.cmp(&ib)));
    keyed.into_iter().map(|(idx, _)| idx).collect()
}

/// Chunk size for Phase 3 graphics worker recycling (`UCL_PREPARE_GFX_CHUNK`).
/// - `total == 0`: `0`.
/// - `0`: legacy 1 static job per worker (`total.div_ceil(workers).max(1)`).
/// - `N > 0`: `N.clamp(1, total)`.
/// - Unset: `96` capped at `total.div_ceil(workers).max(1)` so small runs still parallelize
///   across all `workers` while large runs recycle worker heaps every 96 graphics pipelines.
pub(super) fn graphics_chunk_size(env_val: Option<&str>, total: usize, workers: usize) -> usize {
    const DEFAULT_GFX_CHUNK: usize = 96;
    if total == 0 {
        return 0;
    }
    let legacy = total.div_ceil(workers.max(1)).max(1);
    if let Some(raw) = env_val.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(n) = raw.parse::<usize>() {
            return if n == 0 { legacy } else { n.clamp(1, total) };
        }
    }
    DEFAULT_GFX_CHUNK.min(legacy).max(1)
}

/// Distribute LPT-ordered graphics record indices round-robin across `total_chunks` chunks
/// (`total_chunks = ordered.len().div_ceil(chunk_size)`), so the heaviest pipelines spread
/// evenly across every chunk and worker instead of concentrating in chunk 0.
pub(super) fn graphics_lpt_chunks(ordered: &[usize], chunk_size: usize) -> Vec<Vec<usize>> {
    if ordered.is_empty() || chunk_size == 0 {
        return Vec::new();
    }
    let total_chunks = ordered.len().div_ceil(chunk_size);
    (0..total_chunks)
        .map(|c| ordered.iter().copied().skip(c).step_by(total_chunks).collect())
        .collect()
}

/// Build the child command for one Phase 3 graphics worker chunk, propagating
/// `UCL_PREPARE_OUTER_WORKERS` and bounded `UCL_PIPELINE_THREADS=1` (unless overridden by user).
pub(super) fn graphics_worker_command(
    me: &Path,
    job: &Path,
    windows: u32,
    workers: usize,
    adapter: &str,
) -> std::process::Command {
    let mut c = worker_command_for_workers(me, workers);
    c.arg("shaders")
        .arg(job)
        .args(["--graphics-records", "--windows"])
        .arg((windows & !(recomp::HEAP_WINDOWS | recomp::HEAP_FLAT)).to_string());
    // (the title's adapter: its blobs are the ones it takes)
    if std::env::var_os("UCL_ADAPTER").is_none() && !adapter.is_empty() {
        c.env("UCL_ADAPTER", adapter);
    }
    c
}

pub(super) fn graphics_in_workers(inputs: &[Input], prepare_windows: impl FnOnce() -> u32, workers: usize, progress: &LaunchPreparation, staged_graphics: Option<&Path>) -> Result<PhaseSummary, String> {
    let t0 = std::time::Instant::now();
    let path = gfx_records::path();
    let local = if path.try_exists().map_err(|e| e.to_string())? { gfx_records::read_history_payloads(&path)? } else { Vec::new() };
    let mut records = Vec::new();
    let mut embedded = std::collections::HashMap::new();
    for payload in local {
        match gfx_records::decode(&payload).ok_or("Unrecognized graphics history entry")? {
            gfx_records::Entry::Shader(key, code) => {
                if crate::hle::d3d12x::real::shader_key(&code) != key {
                    return Err(format!("Graphics history shader {key:016x} failed its identity check"));
                }
                embedded.insert(key, code);
            }
            entry => if let Some(record) = GraphicsHistoryRecord::from_entry(entry) { records.push((payload, record)); },
        }
    }
    let mut local_count = records.len();
    let legacy = gfx_records::shared_history_path();
    if !inputs.is_empty() && legacy != path {
        let scoped: HashSet<_> = records.iter().map(|(bytes, _)| bytes.as_slice()).collect();
        let candidates: Vec<_> = gfx_records::read(&legacy).into_iter().filter(|bytes| !scoped.contains(bytes.as_slice()))
            .filter_map(|payload| Some((GraphicsHistoryRecord::from_entry(gfx_records::decode(&payload)?)?, payload))).collect();
        records.extend(candidates.into_iter().map(|(record, payload)| (payload, record)));
    }
    if records.is_empty() {
        crate::xlog_info!("Shader preparation: no graphics pipelines of an earlier run to build");
        return Ok(PhaseSummary::default());
    }
    if let Some(staged) = staged_graphics {
        let before = records.len();
        local_count = merge_staged_history(staged, &mut records, local_count, &mut embedded)?;
        if before != records.len() {
            crate::xlog_info!("Shader preparation: the mandatory staged job covers {} exact graphics history recipes", before - records.len());
        }
        if records.is_empty() { return Ok(PhaseSummary::default()); }
    }
    let wanted: HashSet<_> = records.iter().flat_map(|(_, record)| record.identity().1.iter().copied())
        .filter(|&key| key != 0 && !embedded.contains_key(&key)).collect();
    let mut shaders = if wanted.is_empty() { HashMap::new() } else { shaders_by_key(inputs, wanted, progress) };
    shaders.extend(embedded);
    if progress.cancel.load(Ordering::Relaxed) { return Err("Shader preparation cancelled".into()); }
    let (buildable, missing) = buildable(records.iter().map(|(_, r)| r), &shaders);
    let local_missing = local_count - buildable.iter().take_while(|&&i| i < local_count).count();
    if local_missing != 0 {
        crate::xlog_info!("Shader preparation: deferring {local_missing} of {local_count} recorded title graphics recipes until their shader sources are available");
    }
    let shared_missing = missing - local_missing;
    if shared_missing != 0 { crate::xlog_info!("Shader preparation: {shared_missing} shared graphics recipes have no matching shaders in this title"); }
    if buildable.is_empty() {
        return Ok(PhaseSummary { skipped: missing, ..Default::default() });
    }
    let windows = prepare_windows();
    let ordered = graphics_lpt_order(&buildable, &records, &shaders);
    if in_process_only() {
        let mut summary = build_graphics_in_process(&records, &ordered, &shaders, windows, progress, t0)?;
        summary.skipped += missing;
        return Ok(summary);
    }
    let workers = workers.clamp(1, ordered.len());
    let chunk_size = graphics_chunk_size(
        std::env::var("UCL_PREPARE_GFX_CHUNK").ok().as_deref(),
        ordered.len(),
        workers,
    );
    struct TempFilesGuard(Vec<PathBuf>);
    impl Drop for TempFilesGuard {
        fn drop(&mut self) {
            for path in &self.0 {
                let _ = std::fs::remove_file(path);
            }
        }
    }
    // each chunk's job file, with the shaders it needs (cleaned up unconditionally on Drop)
    let mut temp_files = TempFilesGuard(Vec::new());
    let mut chunk_counts = Vec::new();
    let pid = std::process::id();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let chunks = graphics_lpt_chunks(&ordered, chunk_size);
    for (chunk_idx, part) in chunks.iter().enumerate() {
        let path = std::env::temp_dir().join(format!("ucl-prepare-{pid}-{nonce}-{chunk_idx}.bin"));
        let _ = std::fs::remove_file(&path);
        temp_files.0.push(path.clone());
        let mut w = gfx_records::Writer::open(&path, u64::MAX).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut keys = HashSet::new();
        for &k in part {
            w.add(&records[k].0).map_err(|e| format!("{}: {e}", path.display()))?;
            keys.extend(records[k].1.identity().1.iter().copied().filter(|&key| key != 0));
        }
        for key in keys {
            w.add(&gfx_records::shader_entry(key, &shaders[&key])).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        chunk_counts.push(part.len());
    }
    let total_chunks = chunk_counts.len();
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let child_pipeline_threads = effective_worker_pipeline_threads(
        std::env::var("UCL_PIPELINE_THREADS").ok().as_deref(),
    );
    crate::xlog_info!(
        "Shader preparation: the {} graphics pipelines earlier runs used, in {workers} worker processes ({total_chunks} chunks of up to {chunk_size}, pipeline_threads={child_pipeline_threads}/worker)",
        ordered.len(),
    );
    progress.graphics.store(true, Ordering::Relaxed);
    let (cancelled, failed, all_unsupported, outputs) = in_worker_pool(workers, &chunk_counts, progress, |chunk_idx| {
        graphics_worker_command(&me, &temp_files.0[chunk_idx], windows, workers, &progress.adapter)
    });
    progress.graphics.store(false, Ordering::Relaxed);
    drop(temp_files);
    if cancelled { return Err("Shader preparation cancelled".into()); }
    if all_unsupported {
        set_in_process_only(true);
        crate::xlog_info!("Shader preparation: child worker processes are unsupported on this host – building graphics pipelines in-process");
        let mut summary = build_graphics_in_process(&records, &ordered, &shaders, windows, progress, t0)?;
        summary.skipped += missing;
        return Ok(summary);
    }
    let sum = outputs.iter().filter_map(|o| graphics_summary(&o.summary)).fold([0usize; 4], |a, b| std::array::from_fn(|k| a[k] + b[k]));
    let verified: usize = outputs.iter().map(|o| o.verified).sum();
    if failed != 0 || sum[1] != 0 || sum[0] != ordered.len() {
        return Err(format!("Graphics preparation incomplete: {} of {} confirmed, {} refused, {failed} worker chunk(s) failed",
            sum[0], ordered.len(), sum[1]));
    }
    let (compiled, reused) = graphics_compiled_reused(sum[0], verified, sum[2], sum[3]);
    crate::xlog_info!(
        "Shader preparation: graphics pipelines done in {:.0} s: {} made, {} failed; driver blobs: {} from disk, {} kept ({failed} of {workers} workers failed)",
        t0.elapsed().as_secs_f64(), sum[0], sum[1], sum[2], sum[3]
    );
    Ok(PhaseSummary { compiled, reused, skipped: missing, failed: 0, first_error: None })
}

// Run alone with UCL_ADAPTER=warp and a new, empty UCL_DXIL_CACHE.
// Cancel inside the real graphics loop before submitting any shader.
#[cfg(all(test, feature = "t-core-host"))]
#[test]
#[ignore = "isolated D3D12 WARP device and empty shader cache"]
fn history_graphics_scope_cancel() {
    use crate::hle::d3d12x::real;
    use std::time::{Duration, Instant};
    assert_eq!(std::env::var("UCL_ADAPTER").as_deref(), Ok("warp"));
    let dir = std::path::PathBuf::from(std::env::var_os("UCL_DXIL_CACHE").unwrap());
    assert!(dir.is_absolute() && std::fs::read_dir(&dir).unwrap().next().is_none());
    let path = gfx_records::path();
    assert_eq!(path, gfx_records::shared_history_path());
    assert_eq!(path.parent(), Some(dir.as_path()));
    let key = real::shader_set_key(std::iter::empty::<&[u8]>());
    let payload = unsafe { gfx_records::encode(key, [0; 5], &Default::default()) };
    gfx_records::Writer::open(&path, u64::MAX).unwrap().add(&payload).unwrap();
    let progress = LaunchPreparation::default();
    progress.cancel.store(true, Ordering::Relaxed);
    let began = Instant::now();
    let mut timing = history_manifest::HistoryTiming::new(began, Duration::MAX);
    assert!(!real::PreparedDevice::preparing_for_test());
    let result = prepare_history_graphics(
        vec![], vec![gfx_records::payload_key(&payload)], 4, "warp",
        &progress, began, Duration::MAX, &mut timing,
    );
    assert_eq!(result.unwrap_err(), "Pipeline preparation cancelled");
    assert!(!real::PreparedDevice::preparing_for_test());
    assert_eq!(progress.done.load(Ordering::Relaxed), 0);
}

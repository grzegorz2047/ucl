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

pub(super) fn prepare_history_graphics(
    inputs: &[Input], recipe_ids: Vec<u64>, windows: u32, adapter: &str,
    progress: &LaunchPreparation, began: std::time::Instant, budget: std::time::Duration,
    timing: &mut milestone::HistoryTiming,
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
    let shaders = shaders_by_key(inputs, shader_keys, progress);
    let (ready, missing) = buildable(records.iter(), &shaders);
    if missing != 0 || ready.len() != records.len() {
        return Err(format!("{missing} exact graphics history recipes have missing or mismatched shaders"));
    }
    recomp::pso::set_title_windows(windows);
    recomp::dxc::set_memory_reserve(2);
    let cache_before = crate::hle::d3d12x::real::driver_cache_stats();
    let pipelines = Pipelines::for_adapter(adapter)?;
    let device = crate::hle::d3d12x::real::prepare_device(pipelines.dev.clone());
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
    Ok(())
}

pub(super) fn graphics_in_workers(inputs: &[Input], windows: u32, workers: usize, progress: &LaunchPreparation, staged_graphics: Option<&Path>) -> Result<PhaseSummary, String> {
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
    if in_process_only() {
        let mut summary = build_graphics_in_process(&records, &buildable, &shaders, windows, progress, t0)?;
        summary.skipped += missing;
        return Ok(summary);
    }
    let workers = workers.clamp(1, buildable.len());
    // each worker's part, with the shaders it needs (removed when they are done)
    let mut jobs = Vec::new();
    for i in 0..workers {
        let path = std::env::temp_dir().join(format!("ucl-prepare-{}-{i}.bin", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut w = gfx_records::Writer::open(&path, u64::MAX).map_err(|e| format!("{}: {e}", path.display()))?;
        let part: Vec<usize> = buildable.iter().copied().skip(i).step_by(workers).collect();
        let mut keys = HashSet::new();
        for &k in &part {
            w.add(&records[k].0).map_err(|e| format!("{}: {e}", path.display()))?;
            keys.extend(records[k].1.identity().1.iter().copied().filter(|&key| key != 0));
        }
        for key in keys {
            w.add(&gfx_records::shader_entry(key, &shaders[&key])).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        jobs.push((path, part.len()));
    }
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    crate::xlog_info!("Shader preparation: the {} graphics pipelines earlier runs used, in {workers} worker processes", buildable.len());
    progress.graphics.store(true, Ordering::Relaxed);
    let (cancelled, failed, all_unsupported, outputs) = in_workers(workers, buildable.len(), progress, |i| {
        let mut c = worker_command(&me);
        c.arg("shaders").arg(&jobs[i].0).args(["--graphics-records", "--windows"]).arg((windows & !recomp::HEAP_WINDOWS).to_string());
        // (the title's adapter: its blobs are the ones it takes)
        if std::env::var_os("UCL_ADAPTER").is_none() && !progress.adapter.is_empty() { c.env("UCL_ADAPTER", &progress.adapter); }
        c
    });
    progress.graphics.store(false, Ordering::Relaxed);
    for (path, _) in &jobs { let _ = std::fs::remove_file(path); }
    if cancelled { return Err("Shader preparation cancelled".into()); }
    if all_unsupported {
        set_in_process_only(true);
        crate::xlog_info!("Shader preparation: child worker processes are unsupported on this host – building graphics pipelines in-process");
        let mut summary = build_graphics_in_process(&records, &buildable, &shaders, windows, progress, t0)?;
        summary.skipped += missing;
        return Ok(summary);
    }
    let sum = outputs.iter().filter_map(|o| graphics_summary(&o.summary)).fold([0usize; 4], |a, b| std::array::from_fn(|k| a[k] + b[k]));
    let verified: usize = outputs.iter().map(|o| o.verified).sum();
    if failed != 0 || sum[1] != 0 || sum[0] != buildable.len() {
        return Err(format!("Graphics preparation incomplete: {} of {} confirmed, {} refused, {failed} workers failed",
            sum[0], buildable.len(), sum[1]));
    }
    let (compiled, reused) = graphics_compiled_reused(sum[0], verified, sum[2], sum[3]);
    crate::xlog_info!(
        "Shader preparation: graphics pipelines done in {:.0} s: {} made, {} failed; driver blobs: {} from disk, {} kept ({failed} of {workers} workers failed)",
        t0.elapsed().as_secs_f64(), sum[0], sum[1], sum[2], sum[3]
    );
    Ok(PhaseSummary { compiled, reused, skipped: missing, failed: 0, first_error: None })
}

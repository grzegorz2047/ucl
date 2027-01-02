//! A round of uploads before the title's submit, and retrying the ones that failed.
use super::*;

/// Upload queue timing and batch counters (`rev#4204`).
static TITLE_QUEUE_BATCHES: AtomicU64 = AtomicU64::new(0);
static TITLE_QUEUE_US: AtomicU64 = AtomicU64::new(0);
static OWN_QUEUE_BATCHES: AtomicU64 = AtomicU64::new(0);
static OWN_QUEUE_US: AtomicU64 = AtomicU64::new(0);
static OWED_INIT_BATCHES: AtomicU64 = AtomicU64::new(0);
static OWED_INIT_US: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
static TEST_TITLE_QUEUE_UPLOADS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static TEST_OWN_QUEUE_UPLOADS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static FORCE_OWED_INIT_STAGING_FAIL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
static SKIP_OWED_INIT_FOR_TEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Outer serialization lock for owed-init flushes (`rev#4207` #3): held from reading `OWED_INIT`
/// through batch submission, clearing paid debt, and recording the max fence value in `OWN_UPLOADS`.
/// Never nested inside `TEXTURES`, `DEFERRED`, `PAGES`, or `OWN_WAITED`; dropped before
/// `wait_for_own_uploads`.
static OWED_INIT_FLUSH_LOCK: Mutex<()> = Mutex::new(());

const RESIDUAL_BACKOFF_MIN_MS: u64 = 1_000;
const RESIDUAL_BACKOFF_MAX_MS: u64 = 16_000;

struct ResidualBackoff {
    next_try: Option<std::time::Instant>,
    step_ms: u64,
}

impl ResidualBackoff {
    const fn new() -> Self {
        Self {
            next_try: None,
            step_ms: RESIDUAL_BACKOFF_MIN_MS,
        }
    }
}

static OWED_RESIDUAL_BACKOFF: Mutex<ResidualBackoff> = Mutex::new(ResidualBackoff::new());

#[cfg(test)]
pub(in crate::hle::d3d12x) fn reset_owed_residual_backoff_for_test() {
    *OWED_RESIDUAL_BACKOFF.lock().unwrap_or_else(|e| e.into_inner()) = ResidualBackoff::new();
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_force_owed_init_staging_fail_for_test(v: bool) {
    FORCE_OWED_INIT_STAGING_FAIL.store(v, Ordering::Release);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_skip_owed_init_for_test(v: bool) {
    SKIP_OWED_INIT_FOR_TEST.store(v, Ordering::Release);
}

fn is_memory_upload_err(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("memory")
        || lower.contains("staging")
        || lower.contains("alloc")
        || lower.contains("0x8007000e")
}

/// Record `(fence, value)` in `OWN_UPLOADS` preserving the maximum value per fence (`rev#4207` #3).
pub(super) fn record_own_uploads_fence(fence: &ID3D12Fence, value: u64) {
    let mut g = OWN_UPLOADS.lock().unwrap();
    match g.as_mut() {
        Some((existing, existing_v)) if existing.as_raw() == fence.as_raw() => {
            if value > *existing_v {
                *existing_v = value;
            }
        }
        _ => {
            // Protected by OWN_UPLOADS. A replacement can restart at a lower value.
            OWN_UPLOAD_EPOCH.fetch_add(1, Ordering::Relaxed);
            *g = Some((fence.clone(), value));
        }
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn upload_queue_counts_for_test() -> (u64, u64) {
    (
        TEST_TITLE_QUEUE_UPLOADS.load(Ordering::Relaxed),
        TEST_OWN_QUEUE_UPLOADS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn reset_upload_queue_counts_for_test() {
    TEST_TITLE_QUEUE_UPLOADS.store(0, Ordering::Relaxed);
    TEST_OWN_QUEUE_UPLOADS.store(0, Ordering::Relaxed);
}

pub fn upload_queue_timing_summary() -> String {
    format!(
        "upload-q: title {} ({} ms), own {} ({} ms), owed-init {} ({} ms)",
        TITLE_QUEUE_BATCHES.load(Ordering::Relaxed),
        TITLE_QUEUE_US.load(Ordering::Relaxed) / 1000,
        OWN_QUEUE_BATCHES.load(Ordering::Relaxed),
        OWN_QUEUE_US.load(Ordering::Relaxed) / 1000,
        OWED_INIT_BATCHES.load(Ordering::Relaxed),
        OWED_INIT_US.load(Ordering::Relaxed) / 1000,
    )
}

/// Submit-time initialization of `OWED_INIT` subresources for every texture written by `lists`
/// in this submission (`rev#4204` §2–§5).
///
/// Strictly executes on `OWN_UPLOADS` (`upload_queue`), never on an unrelated title queue, and
/// bypasses `gpu_written` suppression ONLY for the owed subresources.
/// Returns `NoMemory` on the first failure when `allow_no_memory` is true so the submit can retry
/// after reclaiming memory; if it still fails, logs, counts, keeps debt, and returns `Ready` so
/// the title is never stopped.
pub(in crate::hle::d3d12x) unsafe fn flush_owed_inits_for_submission(
    queue: *mut c_void,
    texture_writes: &[GpuWrite],
    allow_no_memory: bool,
) -> super::super::sparse::PreparationOutcome {
    if texture_writes.is_empty() && !super::super::vram::any_owed_init() {
        return super::super::sparse::PreparationOutcome::Ready;
    }
    #[cfg(test)]
    if SKIP_OWED_INIT_FOR_TEST.load(Ordering::Acquire) {
        if let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) {
            wait_for_own_uploads(q);
        }
        return super::super::sparse::PreparationOutcome::Ready;
    }
    let mut written_failed = false;
    let mut written_mem_failed = false;
    let mut residual_paid_any = false;
    let mut residual_failed_or_skipped = false;
    {
        // Hold `OWED_INIT_FLUSH_LOCK` from reading `OWED_INIT` through clearing paid debt and
        // recording the max fence value in `OWN_UPLOADS` (`rev#4207` #3).
        let _flush_guard = OWED_INIT_FLUSH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if super::super::vram::any_owed_init() {
            // Group owed subresources per `(res, generation)` in submission order, skipping any
            // subresource whose FIRST write in this submission overwrites it completely.
            let mut seen_res = std::collections::BTreeSet::new();
            let mut written_res = std::collections::BTreeSet::new();
            let mut first_whole: std::collections::BTreeMap<usize, (bool, std::collections::BTreeSet<u32>)> =
                std::collections::BTreeMap::new();
            let mut first_partial: std::collections::BTreeMap<usize, (bool, std::collections::BTreeSet<u32>)> =
                std::collections::BTreeMap::new();
            let mut ordered_res = Vec::new();
            // Filter to writes whose generation matches current `by_res` or `shadowed` entry so
            // stale writes neither suppress nor prematurely clear a newer resource's debt.
            let mut gen_ok: std::collections::BTreeSet<(usize, u64)> = std::collections::BTreeSet::new();
            if !texture_writes.is_empty() {
                let t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
                for w in texture_writes {
                    let matches = t.by_res.get(&w.res).is_some_and(|e| e.generation == w.generation)
                        || t.shadowed.get(&w.res).is_some_and(|e| e.generation == w.generation);
                    if matches {
                        gen_ok.insert((w.res, w.generation));
                    }
                }
            }
            for w in texture_writes {
                if !gen_ok.contains(&(w.res, w.generation)) || !super::super::vram::has_owed_init(w.res) {
                    continue;
                }
                written_res.insert(w.res);
                if seen_res.insert(w.res) {
                    ordered_res.push(w.res);
                }
                let pw = first_partial.entry(w.res).or_default();
                let fw = first_whole.entry(w.res).or_default();
                if w.subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
                    if w.overwrites_whole && !pw.0 && pw.1.is_empty() {
                        fw.0 = true;
                    } else if !w.overwrites_whole {
                        pw.0 = true;
                    }
                } else if w.overwrites_whole && !pw.0 && !pw.1.contains(&w.subresource) {
                    fw.1.insert(w.subresource);
                } else if !w.overwrites_whole {
                    pw.1.insert(w.subresource);
                }
            }
            // Leftovers (b) & (c) with `rev#4232` backoff: also flush residual owed subresources
            // not written by this submission unless backed off after a prior failure/skip.
            let extra_residuals: Vec<usize> = super::super::vram::owed_init_keys()
                .into_iter()
                .filter(|r| !seen_res.contains(r))
                .collect();
            if !extra_residuals.is_empty() {
                let now = std::time::Instant::now();
                let backed_off = OWED_RESIDUAL_BACKOFF
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .next_try
                    .is_some_and(|until| now < until);
                if backed_off {
                    super::super::vram::note_owed_residual_put_off();
                } else {
                    for res in extra_residuals {
                        if seen_res.insert(res) {
                            ordered_res.push(res);
                        }
                    }
                }
            }

            struct OwedJob {
                title_key: usize,
                upload_res: ID3D12Resource,
                _placeholder: Option<ID3D12Resource>,
                device: usize,
                src: usize,
                tex: Arc<xg::Texture>,
                states: Vec<D3D12_RESOURCE_STATES>,
                paged: bool,
                va: usize,
                est_bytes: usize,
                needed: Vec<u32>,
                pin: super::super::vram::UploadPinGuard,
                is_residual: bool,
            }

            let mut jobs: Vec<OwedJob> = Vec::new();
            for res in ordered_res {
                let is_residual = !written_res.contains(&res);
                let owed = super::super::vram::owed_subresources(res);
                if owed.is_empty() {
                    continue;
                }
                let (all_w, subs_w) = first_whole.get(&res).map_or((false, None), |x| (x.0, Some(&x.1)));
                let needed: Vec<u32> = if all_w {
                    Vec::new()
                } else {
                    owed.into_iter()
                        .filter(|s| !subs_w.is_some_and(|m| m.contains(s)))
                        .collect()
                };
                if needed.is_empty() {
                    continue;
                }
                let meta = {
                    let t = TEXTURES.lock().unwrap();
                    if let Some(e) = t.by_res.get(&res) {
                        Some((
                            e.cpu_backed,
                            e.unmapped,
                            false,
                            e.device,
                            e.src,
                            Arc::clone(&e.tex),
                            e.states.clone(),
                            e.paged,
                            e.va,
                        ))
                    } else if let Some(e) = t.shadowed.get(&res) {
                        let end = e.va.saturating_add(e.tex.size() as usize);
                        let shares = t.shares_tiles_with_active(res, e.va, end, e.placed);
                        Some((
                            e.cpu_backed,
                            e.unmapped,
                            shares,
                            e.device,
                            e.src,
                            Arc::clone(&e.tex),
                            e.states.clone(),
                            e.paged,
                            e.va,
                        ))
                    } else {
                        None
                    }
                };
                let Some((cpu_backed, unmapped, shadowed_shared, device, src, tex, states, paged, va)) = meta else {
                    super::super::vram::note_owed_skip_non_cpu_backed();
                    super::super::vram::clear_owed_subresources(res, &needed);
                    continue;
                };
                if !cpu_backed {
                    super::super::vram::note_owed_skip_non_cpu_backed();
                    super::super::vram::clear_owed_subresources(res, &needed);
                    continue;
                }
                if unmapped {
                    super::super::vram::note_owed_skip_unmapped();
                    if is_residual {
                        residual_failed_or_skipped = true;
                    }
                    continue;
                }
                if shadowed_shared {
                    super::super::vram::note_owed_skip_shadowed_shared();
                    if is_residual {
                        residual_failed_or_skipped = true;
                    }
                    continue;
                }
                let p = res as *mut c_void;
                let Some(title_res) = ID3D12Resource::from_raw_borrowed(&p).cloned() else {
                    if is_residual {
                        residual_failed_or_skipped = true;
                    }
                    continue;
                };
                let (upload_res, placeholder) = if super::super::vram::is_deferred(res) {
                    match super::super::vram::materialized_resource(res) {
                        Some(real) => (real, Some(title_res)),
                        None => {
                            if is_residual {
                                residual_failed_or_skipped = true;
                            }
                            continue;
                        }
                    }
                } else {
                    (title_res, None)
                };
                let real_key = upload_res.as_raw() as usize;
                let Some(pin) = super::super::vram::pin_upload_if_mapped(real_key) else {
                    super::super::vram::note_owed_skip_unmapped();
                    if is_residual {
                        residual_failed_or_skipped = true;
                    }
                    continue;
                };
                let est_bytes = tex.size() as usize;
                jobs.push(OwedJob {
                    title_key: res,
                    upload_res,
                    _placeholder: placeholder,
                    device,
                    src,
                    tex,
                    states,
                    paged,
                    va,
                    est_bytes,
                    needed,
                    pin,
                    is_residual,
                });
            }
            if !jobs.is_empty() {
                let t0 = std::time::Instant::now();
                let batch_pressure = effective_batch_pressure(
                    crate::util::under_wine(),
                    super::super::vram::host_phys_low(),
                    super::super::governor::level(),
                );
                let mut queue_jobs = std::collections::VecDeque::from(jobs);
                let mut ran_any_batch = false;
                while !queue_jobs.is_empty() {
                    let mut batch: Vec<OwedJob> = Vec::new();
                    let mut batch_bytes = 0usize;
                    let mut batch_dev = 0usize;
                    let mut batch_is_residual: Option<bool> = None;
                    while queue_jobs.front().is_some_and(|j| {
                        batch_is_residual.is_none_or(|r| r == j.is_residual)
                            && batch_fits_at(batch.len(), batch_bytes, batch_dev, j.device, j.est_bytes, batch_pressure)
                    }) {
                        let Some(j) = queue_jobs.pop_front() else { break };
                        batch_is_residual = Some(j.is_residual);
                        batch_dev = j.device;
                        batch_bytes = batch_bytes.saturating_add(j.est_bytes);
                        batch.push(j);
                    }
                    if batch.is_empty() {
                        break;
                    }
                    ran_any_batch = true;
                    let p = batch_dev as *mut c_void;
                    let Some(dev) = ID3D12Device::from_raw_borrowed(&p) else {
                        for job in batch {
                            if job.is_residual {
                                super::super::vram::note_owed_residual_failed();
                                residual_failed_or_skipped = true;
                            } else {
                                written_failed = true;
                            }
                            drop(job.pin);
                        }
                        continue;
                    };
                    let mut items = Vec::with_capacity(batch.len());
                    for job in &batch {
                        let pages = if job.paged {
                            page_map(job.va, job.tex.size() as usize, true)
                        } else {
                            None
                        };
                        items.push(texture_upload::Item {
                            res: job.upload_res.clone(),
                            src: job.src,
                            tex: Arc::clone(&job.tex),
                            states: job.states.clone(),
                            changed: None,
                            known: None,
                            pages,
                            mapped_levels: None,
                            subresource_filter: Some(job.needed.clone()),
                        });
                    }
                    let submit_res: Result<_, String> = own_work(|| {
                        #[cfg(test)]
                        if FORCE_OWED_INIT_STAGING_FAIL.load(Ordering::Acquire) {
                            return Err("forced owed-init staging failure".to_string());
                        }
                        let own_q = upload_queue(dev, batch_dev)?;
                        let r = submit_on_owed(dev, &own_q, &items)?;
                        if let Some(s) = &r.2 {
                            record_own_uploads_fence(&s.fence, s.value);
                        }
                        #[cfg(test)]
                        TEST_OWN_QUEUE_UPLOADS.fetch_add(items.len() as u64, Ordering::Relaxed);
                        Ok(r)
                    });
                    match submit_res {
                        Ok((failed, _bytes, to)) => {
                            for (idx, job) in batch.into_iter().enumerate() {
                                if let Some((_, err)) = failed.iter().find(|(k, _)| *k == idx) {
                                    if job.is_residual {
                                        super::super::vram::note_owed_residual_failed();
                                        residual_failed_or_skipped = true;
                                    } else {
                                        written_failed = true;
                                        if is_memory_upload_err(err) {
                                            written_mem_failed = true;
                                        }
                                    }
                                    drop(job.pin);
                                    static LOG_FAIL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                                    if LOG_FAIL.fetch_add(1, Ordering::Relaxed) < 8 {
                                        crate::xlog_warn!(
                                            "D3D12.X: owed-init upload failed for {:#x} (residual={} subs={:?}): {err}",
                                            job.title_key,
                                            job.is_residual,
                                            job.needed
                                        );
                                    }
                                } else {
                                    if let Some(ref receipt) = to {
                                        job.pin.finish_with_fence(receipt.queue, &receipt.fence, receipt.value);
                                    }
                                    super::super::vram::clear_owed_subresources(job.title_key, &job.needed);
                                    if !super::super::vram::has_owed_init(job.title_key) {
                                        super::super::vram::deferred_uploaded_whole(job.title_key);
                                    }
                                    if job.is_residual {
                                        super::super::vram::note_owed_residual_ok();
                                        residual_paid_any = true;
                                    } else {
                                        super::super::vram::note_owed_init_ok();
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            let is_mem = is_memory_upload_err(&err);
                            for job in batch {
                                if job.is_residual {
                                    super::super::vram::note_owed_residual_failed();
                                    residual_failed_or_skipped = true;
                                } else {
                                    written_failed = true;
                                    if is_mem {
                                        written_mem_failed = true;
                                    }
                                }
                                drop(job.pin);
                            }
                            static LOG_ERR: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                            if LOG_ERR.fetch_add(1, Ordering::Relaxed) < 8 {
                                crate::xlog_warn!("D3D12.X: owed-init batch failed: {err}");
                            }
                        }
                    }
                }
                if ran_any_batch {
                    OWED_INIT_BATCHES.fetch_add(1, Ordering::Relaxed);
                    OWED_INIT_US.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
            }
            if residual_paid_any || residual_failed_or_skipped {
                let now = std::time::Instant::now();
                let mut bo = OWED_RESIDUAL_BACKOFF.lock().unwrap_or_else(|e| e.into_inner());
                if residual_paid_any {
                    bo.step_ms = RESIDUAL_BACKOFF_MIN_MS;
                    bo.next_try = residual_failed_or_skipped
                        .then(|| now + std::time::Duration::from_millis(RESIDUAL_BACKOFF_MIN_MS));
                } else {
                    let delay = bo.step_ms.clamp(RESIDUAL_BACKOFF_MIN_MS, RESIDUAL_BACKOFF_MAX_MS);
                    bo.next_try = Some(now + std::time::Duration::from_millis(delay));
                    bo.step_ms = delay.saturating_mul(2).min(RESIDUAL_BACKOFF_MAX_MS);
                }
            }
            // Leftover (a) (`rev#4215`): clear subresources this submission will overwrite while
            // still holding `OWED_INIT_FLUSH_LOCK` so a concurrent queue cannot initialize stale
            // CPU bytes over the GPU result between flush and `publish_submission_effects`.
            // Also clear failed partial-write target subresources (counting unpaid once) while
            // leaving any other unwritten subresources of `w.res` owed for retry.
            let proceeding_to_submit = !(allow_no_memory && written_mem_failed);
            if proceeding_to_submit && !texture_writes.is_empty() && super::super::vram::any_owed_init() {
                for (res, (all_w, subs_w)) in &first_whole {
                    if *all_w {
                        super::super::vram::clear_owed_all_for_submitted_write(*res, true);
                    } else if !subs_w.is_empty() {
                        let subs_vec: Vec<u32> = subs_w.iter().copied().collect();
                        super::super::vram::clear_owed_subresources_for_submitted_write(*res, &subs_vec, true);
                    }
                }
                for w in texture_writes {
                    if w.overwrites_whole || !gen_ok.contains(&(w.res, w.generation)) {
                        continue;
                    }
                    if w.subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
                        super::super::vram::clear_owed_all_for_submitted_write(w.res, false);
                    } else {
                        super::super::vram::clear_owed_subresources_for_submitted_write(w.res, &[w.subresource], false);
                    }
                }
            }
        }
    }
    // Always wait on `OWN_UPLOADS` when this submission writes textures — even on early returns
    // where another thread just finished uploading and clearing the debt (`rev#4207` #3).
    if let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) {
        wait_for_own_uploads(q);
    }
    if written_failed {
        if allow_no_memory && written_mem_failed {
            return super::super::sparse::PreparationOutcome::NoMemory;
        }
        super::super::vram::note_owed_init_failed();
    }
    super::super::sparse::PreparationOutcome::Ready
}

/// The uploads on UCL's own queue (its fence, the last value): each of the title's queues waits for
/// them before its next lists (on the GPU; that queue waits for nothing of the title's).
pub(super) static OWN_UPLOADS: Mutex<Option<(ID3D12Fence, u64)>> = Mutex::new(None);
static OWN_UPLOAD_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Title queue to (upload fence generation, last completed or successfully queued value).
pub(super) static OWN_WAITED: Mutex<BTreeMap<usize, (u64, u64)>> = Mutex::new(BTreeMap::new());

#[derive(Debug, PartialEq, Eq)]
enum UploadWaitError {
    InvalidCompletion,
    Rejected(i32),
}

fn order_upload(
    waited: &mut BTreeMap<usize, (u64, u64)>,
    queue: usize,
    epoch: u64,
    value: u64,
    completed: impl FnOnce() -> u64,
    wait: impl FnOnce() -> Result<(), i32>,
) -> Result<(), UploadWaitError> {
    if waited.get(&queue).is_some_and(|&(e, v)| e == epoch && v >= value) {
        return Ok(());
    }
    let done = completed();
    if done == u64::MAX {
        return Err(UploadWaitError::InvalidCompletion);
    }
    if done < value {
        wait().map_err(UploadWaitError::Rejected)?;
    }
    // An older snapshot may arrive after a newer fence was recorded. Order that
    // work too, without discarding the newer queue coverage.
    if !waited.get(&queue).is_some_and(|&(current, _)| current > epoch) {
        waited.insert(queue, (epoch, value));
    }
    Ok(())
}

/// True for a completed upload or an accepted wait (which can itself be deferred).
pub(super) unsafe fn wait_for_own_uploads(queue: &ID3D12CommandQueue) -> bool {
    let (fence, v, epoch) = {
        let uploads = OWN_UPLOADS.lock().unwrap();
        let Some((fence, v)) = uploads.as_ref() else { return true };
        (fence.clone(), *v, OWN_UPLOAD_EPOCH.load(Ordering::Relaxed))
    };
    let key = queue.as_raw() as usize;
    let result = order_upload(
        &mut OWN_WAITED.lock().unwrap(), key, epoch, v,
        || super::super::real::fence_completed(&fence),
        || {
            // A title queue can use the console layout. Wait through the native slot.
            super::super::real::native_queue_wait(queue, &fence, v).map_err(|e| e.code().0)?;
            super::super::list_x::note_internal_wait(key, "texture uploads", &fence, v);
            Ok(())
        },
    );
    if let Err(error) = result {
        static FAILURES: AtomicU64 = AtomicU64::new(0);
        let n = FAILURES.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            crate::xlog_warn!("D3D12.X: upload queue ordering unconfirmed #{n} ({error:?})");
        }
        return false;
    }
    true
}

#[cfg(all(test, feature = "t-d3d12x-sparse"))]
#[test]
fn upload_wait_failure_leaves_the_same_value_retryable() {
    let mut seen = BTreeMap::from([(1, (4, 6))]);
    let bad = order_upload(&mut seen, 1, 4, 7, || u64::MAX, || unreachable!());
    assert_eq!(bad, Err(UploadWaitError::InvalidCompletion));
    assert_eq!(seen[&1], (4, 6));
    let failed = order_upload(&mut seen, 1, 4, 7, || 6, || Err(-1));
    assert_eq!(failed, Err(UploadWaitError::Rejected(-1)));
    assert_eq!(seen[&1], (4, 6));
    order_upload(&mut seen, 1, 4, 7, || 6, || Ok(())).unwrap();
    assert_eq!(seen[&1], (4, 7));
    order_upload(&mut seen, 1, 4, 7, || unreachable!(), || unreachable!()).unwrap();
    order_upload(&mut seen, 1, 4, 8, || 8, || unreachable!()).unwrap();
    assert_eq!(seen[&1], (4, 8));
}

#[cfg(all(test, feature = "t-d3d12x-sparse"))]
#[test]
fn upload_wait_coverage_is_local_to_a_queue_and_fence() {
    let mut seen = BTreeMap::from([(1, (4, 80))]);
    let failed = order_upload(&mut seen, 1, 5, 1, || 0, || Err(-2));
    assert_eq!(failed, Err(UploadWaitError::Rejected(-2)));
    assert_eq!(seen[&1], (4, 80));
    order_upload(&mut seen, 1, 5, 1, || 0, || Ok(())).unwrap();
    order_upload(&mut seen, 2, 5, 1, || 1, || unreachable!()).unwrap();
    let mut ordered = false;
    order_upload(&mut seen, 1, 4, 82, || 80, || { ordered = true; Ok(()) }).unwrap();
    assert!(ordered);
    assert_eq!(seen, BTreeMap::from([(1, (5, 1)), (2, (5, 1))]));
    // Queue retirement erases the key. A reused address must order the same value again.
    seen.remove(&1);
    assert_eq!(order_upload(&mut seen, 1, 5, 1, || 0, || Err(-3)), Err(UploadWaitError::Rejected(-3)));
    assert!(!seen.contains_key(&1));
    assert_eq!(seen[&2], (5, 1));
}

/// The pages `[src, src + size)` lies on that were written since the look that took them last; they
/// stay reported. None for memory that is not watched.
pub(super) unsafe fn written_pages(src: usize, size: usize) -> Vec<usize> {
    const PAGE: usize = 0x1000;
    let (mut at, end) = (src / PAGE * PAGE, (src + size).next_multiple_of(PAGE));
    let mut out = Vec::new();
    let mut buf = [std::ptr::null_mut::<c_void>(); 512];
    // (the walk stays out of the way, as in a look)
    let was = LOOKING.swap(true, Ordering::AcqRel);
    while at < end {
        let (mut n, mut page) = (buf.len(), PAGE as u32);
        if GetWriteWatch(0, at as *const c_void, end - at, buf.as_mut_ptr(), &mut n, &mut page) != 0 {
            break;
        }
        out.extend(buf[..n].iter().map(|&p| p as usize));
        if n < buf.len() {
            break;
        }
        at = buf[n - 1] as usize + PAGE;
    }
    LOOKING.store(was, Ordering::Release);
    out
}

/// The pages of `[at, at + len)` in the write watch; they stay in it. None: it cannot be read.
pub(crate) unsafe fn written_still(at: usize, len: usize) -> Option<Vec<usize>> {
    written_pages_checked(at, len).map(|w| w.0)
}

/// Like [`written_pages`], returning `Some((pages, page_size))` iff every `GetWriteWatch(0)`
/// call succeeded and `None` if any call failed (so post-`fill` ABA validation fails closed).
unsafe fn written_pages_checked(src: usize, size: usize) -> Option<(Vec<usize>, usize)> {
    const PAGE: usize = 0x1000;
    let (mut at, end) = (src / PAGE * PAGE, src.checked_add(size)?.next_multiple_of(PAGE));
    let mut out = Vec::new();
    let mut buf = [std::ptr::null_mut::<c_void>(); 512];
    let mut page_size = PAGE;
    let was = LOOKING.swap(true, Ordering::AcqRel);
    let mut ok = true;
    while at < end {
        let (mut n, mut page) = (buf.len(), PAGE as u32);
        if GetWriteWatch(0, at as *const c_void, end - at, buf.as_mut_ptr(), &mut n, &mut page) != 0 {
            ok = false;
            break;
        }
        if page != 0 {
            page_size = page as usize;
        }
        out.extend(buf[..n].iter().map(|&p| p as usize));
        if n < buf.len() {
            break;
        }
        let Some(next) = (buf[n - 1] as usize).checked_add(page_size) else {
            ok = false;
            break;
        };
        at = next;
    }
    LOOKING.store(was, Ordering::Release);
    ok.then_some((out, page_size))
}

fn dirty_pages_to_rel_ranges(src: usize, size: usize, page_size: usize, pages: &[usize]) -> Vec<(usize, usize)> {
    let end = src.saturating_add(size);
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for &p in pages {
        let lo = p.max(src);
        let hi = p.saturating_add(page_size).min(end);
        if lo < hi {
            let (from, to) = (lo - src, hi - src);
            match out.last_mut() {
                Some(last) if last.1 >= from => last.1 = last.1.max(to),
                _ => out.push((from, to)),
            }
        }
    }
    out
}

const ABA_COALESCE_PAGE: usize = 0x1000;
const ABA_COALESCE_MAX_GAP: usize = 64 << 10;
const ABA_COALESCE_MAX_SPAN: usize = 4 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AbaWatchItem {
    item_idx: usize,
    watch_base: usize,
    watch_len: usize,
    page_lo: usize,
    page_hi: usize,
}

#[derive(Debug, PartialEq, Eq)]
struct CoalescedAbaGroup {
    lo: usize,
    hi: usize,
    items: Vec<AbaWatchItem>,
}

fn coalesce_aba_watch_items(
    mut items: Vec<AbaWatchItem>,
    max_gap: usize,
    max_span: usize,
) -> Vec<CoalescedAbaGroup> {
    if items.is_empty() {
        return Vec::new();
    }
    items.sort_unstable_by_key(|it| (it.page_lo, it.page_hi, it.item_idx));
    let mut groups: Vec<CoalescedAbaGroup> = Vec::with_capacity(items.len());
    for it in items {
        if let Some(cur) = groups.last_mut() {
            let new_hi = cur.hi.max(it.page_hi);
            if it.page_lo <= cur.hi.saturating_add(max_gap)
                && new_hi.saturating_sub(cur.lo) <= max_span
            {
                cur.hi = new_hi;
                cur.items.push(it);
                continue;
            }
        }
        groups.push(CoalescedAbaGroup { lo: it.page_lo, hi: it.page_hi, items: vec![it] });
    }
    groups
}

fn filter_sorted_pages_for_span(
    sorted_pages: &[usize],
    page_lo: usize,
    page_hi: usize,
    page_size: usize,
) -> &[usize] {
    let start = sorted_pages.partition_point(|&p| p.saturating_add(page_size) <= page_lo);
    let end = sorted_pages.partition_point(|&p| p < page_hi);
    if start < end { &sorted_pages[start..end] } else { &[] }
}

fn run_coalesced_aba_checks<Q, F>(
    items: Vec<AbaWatchItem>,
    max_gap: usize,
    max_span: usize,
    mut query: Q,
    mut on_result: F,
) where
    Q: FnMut(usize, usize) -> Option<(Vec<usize>, usize)>,
    F: FnMut(usize, Option<(&[usize], usize)>),
{
    for group in coalesce_aba_watch_items(items, max_gap, max_span) {
        match query(group.lo, group.hi - group.lo) {
            Some((mut dirtied, page_size)) => {
                if dirtied.is_empty() {
                    for it in &group.items {
                        on_result(it.item_idx, Some((&[], page_size)));
                    }
                } else {
                    dirtied.sort_unstable();
                    for it in &group.items {
                        let sub = filter_sorted_pages_for_span(
                            &dirtied,
                            it.page_lo,
                            it.page_hi,
                            page_size,
                        );
                        on_result(it.item_idx, Some((sub, page_size)));
                    }
                }
            }
            None => {
                if group.items.len() == 1 {
                    on_result(group.items[0].item_idx, None);
                } else {
                    for it in &group.items {
                        match query(it.watch_base, it.watch_len) {
                            Some((dirtied, page_size)) => {
                                on_result(it.item_idx, Some((&dirtied, page_size)));
                            }
                            None => on_result(it.item_idx, None),
                        }
                    }
                }
            }
        }
    }
}

/// Compute the exact 4 KiB page-aligned bounding span `(watch_base, watch_len)` covering EVERY
/// source byte read/copied by `texture_upload::fill_hashed` for `(src, size, tex, changed,
/// mapped_levels)`.
///
/// Preserves 100% neighbor-ABA soundness (every dirty page AND every committed 64 KiB tiled-block
/// neighbor read alongside it falls inside `[watch_base, watch_base + watch_len)`), while skipping
/// untouched mips, blocks, and array slices outside the copied span. Returns `None` when zero
/// source bytes were copied, and fails closed to the full texture extent `[src, src + size)` for
/// whole uploads (`changed.is_none()`), 3D volumes (`depth > 0`), or missing texel metadata.
pub(super) fn aba_watch_span(
    src: usize,
    size: usize,
    tex: &xg::Texture,
    changed: Option<&[(usize, usize)]>,
    mapped_levels: Option<u64>,
) -> Option<(usize, usize)> {
    const PAGE: usize = 0x1000;
    if size == 0 {
        return None;
    }
    let full = || {
        let lo = src & !(PAGE - 1);
        let hi = src.checked_add(size)?.checked_next_multiple_of(PAGE)?;
        (lo < hi).then_some((lo, hi - lo))
    };
    let Some(changed_ranges) = changed else {
        return full();
    };
    if changed_ranges.is_empty() || mapped_levels == Some(0) {
        return None;
    }
    let Some(s) = tex.texels() else {
        return full();
    };
    if s.depth > 0 {
        return full();
    }
    let c = &s.chain;
    let array = s.array as usize;
    let total_chain = c.slice_bytes.saturating_mul(array);
    if c.slice_bytes == 0 || total_chain == 0 {
        return full();
    }
    let mut min_off = usize::MAX;
    let mut max_off = 0usize;
    let mut slice_ranges: Vec<(usize, usize)> = Vec::new();
    let mut part_spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut part_rects: Vec<(usize, crate::gpu::tiling::Rect)> = Vec::new();

    let mut record_slice = |slice: usize,
                            slice_ranges: &[(usize, usize)],
                            part_spans: &mut Vec<(usize, usize, usize)>,
                            part_rects: &mut Vec<(usize, crate::gpu::tiling::Rect)>| {
        c.parts_with_scratch(slice_ranges, part_spans, part_rects);
        let slice_base = slice.saturating_mul(c.slice_bytes);
        for &(level, rect) in part_rects.iter() {
            if let Some(mask) = mapped_levels {
                if level >= 64 || (mask & (1u64 << level)) == 0 {
                    continue;
                }
            }
            let l = &c.levels[level];
            let (lo, hi) = if l.tail.is_some() {
                (slice_base, slice_base.saturating_add(c.layout.block_bytes))
            } else if c.layout.mode == 0 && c.layout.base_xor == 0 && l.origin == (0, 0) {
                let stride = l.pitch << c.layout.elem_log2;
                let x_off = rect.x0 << c.layout.elem_log2;
                let lo = slice_base
                    .saturating_add(l.offset)
                    .saturating_add(rect.y0.saturating_mul(stride))
                    .saturating_add(x_off);
                let hi = slice_base
                    .saturating_add(l.offset)
                    .saturating_add(rect.y1.saturating_mul(stride));
                (lo, hi)
            } else {
                let (rows, cols) = c.blocks_of(level, rect);
                if rows.is_empty() || cols.is_empty() {
                    continue;
                }
                let first_off = c.block_at(level, cols.start, rows.start);
                let last_off = c.block_at(level, cols.end - 1, rows.end - 1);
                (
                    slice_base.saturating_add(first_off),
                    slice_base
                        .saturating_add(last_off)
                        .saturating_add(c.layout.block_bytes),
                )
            };
            let lo = lo.min(size);
            let hi = hi.min(size);
            if lo < hi {
                min_off = min_off.min(lo);
                max_off = max_off.max(hi);
            }
        }
    };

    let mut slice = 0usize;
    for &(from, to) in changed_ranges {
        let (mut from, to) = (from, to.min(total_chain));
        while from < to {
            let of = from / c.slice_bytes;
            if of != slice && !slice_ranges.is_empty() {
                record_slice(slice, &slice_ranges, &mut part_spans, &mut part_rects);
                slice_ranges.clear();
            }
            slice = of;
            let end = to.min((of + 1) * c.slice_bytes);
            slice_ranges.push((from - of * c.slice_bytes, end - of * c.slice_bytes));
            from = end;
        }
    }
    if !slice_ranges.is_empty() {
        record_slice(slice, &slice_ranges, &mut part_spans, &mut part_rects);
    }
    if min_off >= max_off {
        return None;
    }
    let Some(abs_lo) = src.checked_add(min_off) else {
        return full();
    };
    let Some(abs_hi_raw) = src.checked_add(max_off) else {
        return full();
    };
    let watch_lo = abs_lo & !(PAGE - 1);
    let Some(watch_hi) = abs_hi_raw
        .min(src.saturating_add(size))
        .checked_next_multiple_of(PAGE)
    else {
        return full();
    };
    (watch_lo < watch_hi).then_some((watch_lo, watch_hi - watch_lo))
}

/// Collect any sub-spans of `[start, end)` not covered by sorted, disjoint `scanned` `(base, size)`
/// runs so `upload_all_with_scanned` never queries `written_pages` for spans just scanned & reset
/// atomically in this look pass. Returns empty with zero heap allocation when fully covered.
pub(super) fn uncovered_cold_spans(start: usize, end: usize, scanned: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut gaps = Vec::new();
    visit_uncovered_spans(start, end, scanned, |lo, hi| gaps.push((lo, hi)));
    gaps
}

#[inline]
pub(super) fn visit_uncovered_spans(
    start: usize,
    end: usize,
    scanned: &[(usize, usize)],
    mut emit: impl FnMut(usize, usize),
) {
    if start >= end {
        return;
    }
    if scanned.is_empty() {
        emit(start, end);
        return;
    }
    let idx = scanned.partition_point(|&(b, s)| b.saturating_add(s) <= start);
    if let Some(&(b, s)) = scanned.get(idx) {
        if b <= start && end <= b.saturating_add(s) {
            return;
        }
    }
    let mut cur = start;
    for &(b, s) in &scanned[idx..] {
        if b >= end {
            break;
        }
        if b > cur {
            emit(cur, b);
        }
        cur = cur.max(b.saturating_add(s)).min(end);
        if cur >= end {
            break;
        }
    }
    if cur < end {
        emit(cur, end);
    }
}

/// Deferred SRV unclamps whose `Levels::refused_min_mip` was already lowered by
/// `vram::map_levels_checked` before an upload batch or per-item upload failed. Keyed by
/// `title_key -> (registration_generation, placement_key)` so retries carry the SRV unclamp
/// forward until upload succeeds (or the texture transitions to GPU-written) while stale entries
/// from destroyed/reused addresses are safely discarded by generation check.
pub(super) struct PendingRefusedUnclamps {
    entries: BTreeMap<usize, (u64, usize)>,
}

impl PendingRefusedUnclamps {
    pub(super) const fn new() -> Self {
        Self { entries: BTreeMap::new() }
    }

    pub(super) fn retain(&mut self, title_key: usize, generation: u64, placement_key: usize) {
        self.entries.insert(title_key, (generation, placement_key));
    }

    /// Take a pending unclamp matching `(title_key, generation)`; if a stale generation is stored
    /// under `title_key`, discard it and return `None`.
    pub(super) fn take_matching(&mut self, title_key: usize, generation: u64) -> Option<usize> {
        let (stored_gen, placement_key) = self.entries.get(&title_key).copied()?;
        self.entries.remove(&title_key);
        (stored_gen == generation).then_some(placement_key)
    }

    /// Discard any pending unclamp stored for `(title_key, generation)`.
    pub(super) fn discard_matching(&mut self, title_key: usize, generation: u64) {
        if self
            .entries
            .get(&title_key)
            .is_some_and(|&(stored_gen, _)| stored_gen == generation)
        {
            self.entries.remove(&title_key);
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Settle deferred `refused_unclamp_keys` after `submit_on_planned` (either `Ok` with per-item
/// `failed_indices` or `Err` whole-batch failure):
/// - Items whose upload succeeded (`!batch_failed && !item_failed && mapped_levels != Some(0)`) or
///   that became `suppressed_gpu_written` (GPU now owns texels) emit their `placement_key` for
///   immediate `vram::enqueue_pending_deferred_rewrite`.
/// - Failed or all-zero-mapped items retain `(title_key, generation, placement_key)` in `pending`
///   so the retry pass carries the SRV unclamp forward instead of stranding the SRV permanently
///   clamped after `Levels::refused_min_mip` was already lowered.
#[allow(clippy::too_many_arguments)]
pub(super) fn settle_batch_refused_unclamps(
    pending: &mut PendingRefusedUnclamps,
    refused_unclamp_keys: &[(usize, usize)],
    planned: &[PlannedUploadItem],
    title_keys: &[usize],
    generations: &[u64],
    mapped_levels: &[Option<u64>],
    batch_failed: bool,
    failed_indices: &[usize],
) -> Vec<usize> {
    let mut enqueue_now = Vec::new();
    for &(idx, placement_key) in refused_unclamp_keys {
        if planned[idx].suppressed_gpu_written {
            enqueue_now.push(placement_key);
            continue;
        }
        let item_failed = batch_failed
            || failed_indices.contains(&idx)
            || mapped_levels[idx] == Some(0);
        if item_failed {
            pending.retain(title_keys[idx], generations[idx], placement_key);
        } else {
            enqueue_now.push(placement_key);
        }
    }
    enqueue_now
}

/// Leaf lock preserving deferred refused-unclamp placement keys across failed upload batches and
/// per-item failures. Never nested with `TEXTURES`, `RETRY`, or `vram` locks.
static PENDING_REFUSED_UNCLAMPS: Mutex<PendingRefusedUnclamps> =
    Mutex::new(PendingRefusedUnclamps::new());
static PENDING_REFUSED_UNCLAMPS_LEN: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn take_pending_refused_unclamp(title_key: usize, generation: u64) -> Option<usize> {
    if PENDING_REFUSED_UNCLAMPS_LEN.load(Ordering::Acquire) == 0 {
        return None;
    }
    let mut g = PENDING_REFUSED_UNCLAMPS.lock().unwrap();
    let key = g.take_matching(title_key, generation);
    PENDING_REFUSED_UNCLAMPS_LEN.store(g.len(), Ordering::Release);
    key
}

fn settle_global_refused_unclamps(
    refused_unclamp_keys: &[(usize, usize)],
    planned: &[PlannedUploadItem],
    title_keys: &[usize],
    generations: &[u64],
    items: &[texture_upload::Item],
    batch_failed: bool,
    failed_indices: &[usize],
) {
    if refused_unclamp_keys.is_empty() {
        return;
    }
    let mapped_levels: Vec<Option<u64>> = items.iter().map(|it| it.mapped_levels).collect();
    let enqueue_now = {
        let mut g = PENDING_REFUSED_UNCLAMPS.lock().unwrap();
        let enqueue = settle_batch_refused_unclamps(
            &mut g,
            refused_unclamp_keys,
            planned,
            title_keys,
            generations,
            &mapped_levels,
            batch_failed,
            failed_indices,
        );
        PENDING_REFUSED_UNCLAMPS_LEN.store(g.len(), Ordering::Release);
        enqueue
    };
    for key in enqueue_now {
        super::super::vram::enqueue_pending_deferred_rewrite(key);
    }
}

/// The textures of failed batches whose time came (`retry_failed`), as (texture, registration
/// generation): one still at that generation, CPU-backed, not written by the GPU and not pending is
/// made pending again (a whole upload); a replacement, removal, GPU writer or non-CPU-backed entry
/// owns its own state and is left alone. Returns the textures made pending.
pub(super) fn requeue_generations(table: &mut Table, keys: &[(usize, u64)]) -> Vec<usize> {
    let mut added = Vec::new();
    let mut revived_added = false;
    for &(resource, generation) in keys {
        if let Some(entry) = table.by_res.get_mut(&resource) {
            if entry.generation == generation && entry.cpu_backed && !entry.gpu_written && !entry.pending {
                entry.pending = true;
                added.push(resource);
            }
        } else if let Some((va, end, placed, eligible)) = table.shadowed.get(&resource).map(|e| {
            (
                e.va,
                e.va.saturating_add(e.tex.size() as usize),
                e.placed,
                e.generation == generation
                    && e.cpu_backed
                    && !e.gpu_written
                    && !e.unmapped
                    && e.revived_while_shadowed,
            )
        }) {
            if eligible && !table.shares_tiles_with_active(resource, va, end, placed) {
                if let Some(entry) = table.shadowed.get_mut(&resource) {
                    entry.pending = true;
                }
                table.revived_shadowed_res.insert(resource);
                revived_added = true;
            }
        }
    }
    for &resource in &added {
        table.pending_res.insert(resource);
    }
    if revived_added {
        SHADOWED_REVIVED.store(table.revived_shadowed_res.len(), Ordering::Release);
    }
    added
}

/// What changed of the textures `todo` (written pages: `dirty`, sorted) goes up, in batches of up to
/// `BATCH_BYTES` and `BATCH_ITEMS` (one list each).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) unsafe fn upload_all(todo: Vec<Due>, dirty: &[usize], page: usize, title: Option<&ID3D12CommandQueue>) {
    upload_all_with_scanned(todo, dirty, page, title, false, &[]);
}

/// Re-check deferred `unmap_levels` entries whose upload pins and fences have cleared: unmap only
/// levels that are still all-zero in live title memory. One with texels again keeps its pages, and
/// the next upload of its texture fills them (`map_levels_found_checked`).
unsafe fn drain_pending_level_unmaps() {
    let ready = super::super::vram::take_ready_pending_level_unmaps();
    if ready.is_empty() {
        return;
    }
    for item in ready {
        let info = {
            let t = TEXTURES.lock().unwrap();
            t.by_res
                .get(&item.title_key)
                .filter(|e| e.cpu_backed && !e.gpu_written && !e.unmapped)
                .map(|e| (e.va, e.src, e.paged, Arc::clone(&e.tex)))
        };
        let Some((va, src, paged, tex)) = info else {
            continue;
        };
        let size = tex.size() as usize;
        let pages = if paged { page_map(va, size, false) } else { None };
        let (still_zero, again): (Vec<u32>, Vec<u32>) = (0..64u32)
            .filter(|&l| (item.zero_mask & (1u64 << l)) != 0)
            .partition(|&l| {
                let (from, to) = level_part(&tex, l);
                if from >= to || to > size {
                    return false;
                }
                texture_upload::range_all_zero(
                    pages.as_deref(),
                    src.saturating_add(from),
                    to - from,
                )
            });
        super::super::vram::restore_owed_levels(item.real_key, &again);
        if !still_zero.is_empty() {
            super::super::vram::unmap_levels_for(item.title_key, &item.res, &still_zero, 0);
        }
    }
}

/// Same as `upload_all`, given whether the current submit executed a write-watch `look` and the
/// exact sorted disjoint spans (`scanned_runs`) it atomically scanned and reset.
pub(super) unsafe fn upload_all_with_scanned(
    todo: Vec<Due>,
    dirty: &[usize],
    page: usize,
    title: Option<&ID3D12CommandQueue>,
    looked: bool,
    scanned_runs: &[(usize, usize)],
) {
    static N: AtomicU64 = AtomicU64::new(0);
    drain_pending_level_unmaps();
    if todo.is_empty() {
        return;
    }
    let warn = |e: &str| {
        if N.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::xlog_warn!("title texture: upload failed: {e}");
        }
    };
    // The written pages that hold what they held at their texture's last upload are nothing to do:
    // the write watch is per page and a title writes next to its textures (and rewrites what it
    // wrote).
    let t = std::time::Instant::now();
    // What nobody wrote may be something else all the same, where the title mapped or decommitted
    // memory. (First: what is known of those pages goes.)
    let memory_now = crate::hle::kernelx::memory_changes::now();
    let has_partial = todo.iter().any(|d| !d.whole);
    let mut moved: std::collections::VecDeque<texture_upload::Change> = if has_partial {
        let _moved = super::super::texture_cost::part(super::super::texture_cost::Part::Moved);
        todo.iter().filter(|d| !d.whole).map(|d| texture_upload::moved(&d.known, d.src, d.tex.size() as usize, &d.pages, memory_now)).collect()
    } else {
        std::collections::VecDeque::new()
    };
    let mut fully_resets: std::collections::VecDeque<bool> = std::collections::VecDeque::new();
    let mut changes: std::collections::VecDeque<texture_upload::Change> = if has_partial {
        let _compare = super::super::texture_cost::part(super::super::texture_cost::Part::Compare);
        let mut cold_to_warm: Vec<usize> = Vec::new();
        let hot_flags: Option<Vec<bool>> = if !looked && hot_looks() {
            let need = todo.iter().filter(|d| !d.whole).any(|d| {
                if d.pages.is_some() {
                    return false;
                }
                let size = d.tex.size() as usize;
                let (from, to) = (dirty.partition_point(|&p| p + page <= d.src), dirty.partition_point(|&p| p < d.src + size));
                to > from
            });
            need.then(|| {
                let g = HOT.lock().unwrap();
                todo.iter()
                    .filter(|d| !d.whole)
                    .map(|d| {
                        if d.pages.is_some() {
                            return false;
                        }
                        let size = d.tex.size() as usize;
                        let (from, to) = (dirty.partition_point(|&p| p + page <= d.src), dirty.partition_point(|&p| p < d.src + size));
                        to > from
                            && g.as_ref().is_some_and(|h| {
                                (d.src & !(HOT_BLOCK - 1)..d.src + size)
                                    .step_by(HOT_BLOCK)
                                    .all(|b| h.hot.contains_key(&b))
                            })
                    })
                    .collect()
            })
        } else {
            None
        };
        let pages: Vec<std::borrow::Cow<[usize]>> = todo
            .iter()
            .filter(|d| !d.whole)
            .enumerate()
            .map(|(pi, d)| {
                let size = d.tex.size() as usize;
                let (from, to) = (dirty.partition_point(|&p| p + page <= d.src), dirty.partition_point(|&p| p < d.src + size));
                let mine = &dirty[from..to.max(from)];
                // (a look takes the blocks written lately: only the uncovered cold sub-spans of this
                // texture need a non-reset `written_pages` peek so a texture spanning cold blocks does
                // not miss dirty neighbors or re-scan already-reset hot spans; any cold dirty pages
                // discovered are warmed into `HOT` below so the next submit resets them cleanly)
                let (also, is_fully_reset) = if mine.is_empty() || d.pages.is_some() {
                    (Vec::new(), false)
                } else if looked {
                    let lo = d.src & !(page - 1);
                    let hi = d.src.saturating_add(size).next_multiple_of(page);
                    let gaps = uncovered_cold_spans(lo, hi, scanned_runs);
                    if gaps.is_empty() {
                        (Vec::new(), true)
                    } else {
                        let found = super::super::texture_cost::within(super::super::texture_cost::Part::Watch, || {
                            let mut found = Vec::new();
                            for (gs, ge) in gaps {
                                found.extend(written_pages(gs, ge - gs));
                            }
                            found
                        });
                        (found, false)
                    }
                } else if !hot_looks() || hot_flags.as_ref().is_some_and(|f| f[pi]) {
                    (Vec::new(), false)
                } else {
                    let found = super::super::texture_cost::within(super::super::texture_cost::Part::Watch, || {
                        written_pages(d.src, size)
                    });
                    (found, false)
                };
                fully_resets.push_back(is_fully_reset);
                if also.iter().all(|p| mine.binary_search(p).is_ok()) {
                    return mine.into();
                }
                for &p in &also {
                    if mine.binary_search(&p).is_err() {
                        cold_to_warm.push(p);
                    }
                }
                let mut all = [mine, &also].concat();
                all.sort_unstable();
                all.dedup();
                all.into()
            })
            .collect();
        let written: Vec<texture_upload::Written> = todo
            .iter()
            .filter(|d| !d.whole)
            .zip(&pages)
            .map(|(d, pages)| texture_upload::Written { src: d.src, size: d.tex.size() as usize, dirty: pages, known: &d.known, pages: d.pages.as_deref() })
            .collect();
        let (changes, compared) = texture_upload::changed(&written, unchanged_skip());
        if !cold_to_warm.is_empty() && hot_looks() {
            cold_to_warm.sort_unstable();
            seed_hot_blocks_at(&cold_to_warm, std::time::Instant::now(), super::super::present::frames());
        }
        let same = changes.iter().filter(|c| **c == texture_upload::Change::None).count() as u64;
        let before = UNCHANGED.fetch_add(same, Ordering::Relaxed);
        if same > 0 && (before == 0 || (before >= 512 && before.ilog2() != (before + same).ilog2())) {
            crate::xlog_info!("title textures: {} uploads left out so far – the texture's memory held what it held at its last upload", before + same);
        }
        super::super::submit_cost::textures_compared(written.len(), same as usize, compared, t.elapsed());
        changes.into()
    } else {
        std::collections::VecDeque::new()
    };
    /// A texture that goes up: what of it, in how many bytes, and what was found of its levels.
    struct Going {
        d: Due,
        changed: Option<Vec<(usize, usize)>>,
        /// what changed since its last look, also where all of it goes up for another reason
        written: Option<Vec<(usize, usize)>>,
        bytes: usize,
        /// every write to its memory shows in the looks (`writes_reported`)
        reported: bool,
        /// `moved()` returned `Change::None` (no unhashed remapped pages)
        moved_was_none: bool,
        /// this submit atomically reset write-watch across the texture's entire range before `changed()`
        fully_reset: bool,
        /// None: not looked for yet
        levels: Option<Option<texture_upload::Levels>>,
    }
    let watched = last_watch_ranges().map(|w| w.0).unwrap_or_default();
    let by_shaders = super::super::sparse::shaders_write_pages();
    let mut todo: std::collections::VecDeque<Going> = todo.into_iter().filter_map(|d| {
        let (change, moved_was_none, fully_reset) = if d.whole {
            (texture_upload::Change::All, false, false)
        } else {
            let ch = changes.pop_front()?;
            let mv = moved.pop_front()?;
            let fr = fully_resets.pop_front().unwrap_or(false);
            let mv_none = mv == texture_upload::Change::None;
            (texture_upload::join(ch, mv), mv_none, fr)
        };
        let written = match texture_upload::join(change, d.again.clone()) {
            texture_upload::Change::None => return None,
            texture_upload::Change::All => None,
            texture_upload::Change::Parts(p) => Some(p),
        };
        let changed = written.clone().filter(|_| !d.target && upload_parts());
        // A deferred texture with no real resource yet, or one that got it from a view, a barrier
        // or a copy, goes up whole (its pages were known as zeros only while it was on its
        // placeholder: `texture_upload::all_zero`), and is counted so in the batch.
        let changed = changed.filter(|_| !super::super::vram::deferred_upload_whole(d.res.as_raw() as usize));
        let bytes = upload_bytes(changed.as_deref(), &d.tex);
        // (of one whose writes are not all seen anything may have changed)
        let reported = writes_reported(d.src, d.tex.size() as usize, d.pages.as_deref(), &watched, by_shaders);
        Some(Going { d, changed, written: written.filter(|_| reported), bytes, reported, moved_was_none, fully_reset, levels: None })
    }).collect();
    // Its levels are looked for in the title's memory: one on its placeholder, or with lazy levels.
    let by_levels = |key: usize| {
        let real = if super::super::vram::is_deferred(key) {
            match super::super::vram::materialized_resource(key) {
                Some(real) => real.as_raw() as usize,
                None => return true,
            }
        } else {
            key
        };
        super::super::vram::level_pages() && super::super::vram::has_lazy_levels(real)
    };
    let look = |going: &[&Going]| {
        let _zeros = super::super::texture_cost::part(super::super::texture_cost::Part::Zeros);
        let of: Vec<texture_upload::Looked> =
            going.iter().map(|g| texture_upload::Looked { src: g.d.src, tex: &g.d.tex, pages: g.d.pages.as_deref(), known: &g.d.known, changed: g.written.as_deref() }).collect();
        texture_upload::present_levels(&of)
    };
    // (about a batch of them together, so the workers share the look: the first ones of `todo`, and
    // how many that was)
    let look_ahead = |todo: &mut std::collections::VecDeque<Going>| {
        let n = todo.len().min(BATCH_ITEMS);
        let due: Vec<usize> = (0..n).filter(|&k| by_levels(todo[k].d.res.as_raw() as usize)).collect();
        if !due.is_empty() {
            let found = look(&due.iter().map(|&k| &todo[k]).collect::<Vec<_>>());
            for (k, f) in due.into_iter().zip(found) {
                todo[k].levels = Some(f);
            }
        }
        n
    };
    let mut seen = 0usize;
    let mut cached_title_q: Option<(usize, Option<ID3D12CommandQueue>)> = None;
    let mut cached_waited_q: Option<(usize, usize)> = None;
    let batch_pressure = effective_batch_pressure(
        crate::util::under_wine(),
        super::super::vram::host_phys_low(),
        super::super::governor::level(),
    );
    while !todo.is_empty() {
        // Keep deferred placeholders alive through `map_levels_found`, `levels_for_upload`, and
        // `submit_on` (`ExecuteCommandLists`), dropping them after `items` at the end of this
        // iteration. That guarantees `res_release` -> `vram::forget_deferred_with_bytes` ->
        // `forget_pages` cannot run before the upload list is queued on the GPU.
        let batch_rebind_gen = super::super::vram::current_rebind_gen();
        let mut placeholders: Vec<ID3D12Resource> = Vec::new();
        let (mut items, mut known): (Vec<texture_upload::Item>, Vec<texture_upload::Known>) = (Vec::new(), Vec::new());
        let mut hashes_fresh: Vec<bool> = Vec::new();
        let mut planned: Vec<PlannedUploadItem> = Vec::new();
        let mut title_keys: Vec<usize> = Vec::new();
        let mut generations: Vec<u64> = Vec::new();
        let mut batch_pins: Vec<super::super::vram::UploadPinGuard> = Vec::new();
        // (item index, raw res, generation, uploaded bytes, source had any non-zero byte)
        let mut fallback_meta: Vec<(usize, usize, u64, u64, bool)> = Vec::new();
        // (item index, title placeholder key) whose `whole_upload_due` flag clears only after `submit_on` succeeds
        let mut whole_deferred_keys: Vec<(usize, usize)> = Vec::new();
        // (item index, placement key) whose `refused_min_mip` SRV unclamp queues only after `submit_on` succeeds
        let mut refused_unclamp_keys: Vec<(usize, usize)> = Vec::new();
        let (mut bytes, mut device) = (0usize, 0usize);
        let mut batch_force_own: Option<bool> = None;
        while todo.front().is_some_and(|g| {
            let f_own = super::super::vram::deferred_needs_own_queue_upload(g.d.res.as_raw() as usize);
            batch_force_own.is_none_or(|b| b == f_own)
                && batch_fits_at(items.len(), bytes, device, g.d.device, g.bytes, batch_pressure)
        }) {
            if seen == 0 {
                seen = look_ahead(&mut todo);
            }
            let Some(mut g) = todo.pop_front() else { break };
            seen -= 1;
            let title_key = g.d.res.as_raw() as usize;
            let f_own = super::super::vram::deferred_needs_own_queue_upload(title_key);
            if batch_force_own.is_none() {
                batch_force_own = Some(f_own);
            }
            if is_entry_gpu_written(title_key) {
                if let Some(key) = take_pending_refused_unclamp(title_key, g.d.generation) {
                    super::super::vram::enqueue_pending_deferred_rewrite(key);
                }
                continue;
            }
            // (what it is may have changed since: it is looked at now then)
            let levels = match g.levels.take() {
                Some(f) => f,
                None if by_levels(title_key) => look(&[&g]).pop().flatten(),
                None => None,
            };
            let Going { d, mut changed, reported, moved_was_none, fully_reset, .. } = g;
            let size = d.tex.size() as usize;
            let mut upload_res = d.res;
            let mut clear_whole_deferred = false;
            if super::super::vram::is_deferred(title_key) {
                match super::super::vram::materialized_resource(title_key) {
                    Some(real_res) => {
                        placeholders.push(std::mem::replace(&mut upload_res, real_res));
                        // (a view or a barrier may have made it real since it was chosen)
                        if super::super::vram::deferred_upload_whole(title_key) {
                            changed = None;
                        }
                        if changed.is_none() {
                            clear_whole_deferred = true;
                        }
                    }
                    None => {
                        if levels.as_ref().is_some_and(|f| f.present.is_empty()) {
                            // All mip levels are currently zero: keep this texture on its shared
                            // 4x4 placeholder (0 RADV VA, 0 CPU page tables) and skip upload. Its
                            // pages are known as zeros from here on, so later writes elsewhere on
                            // it are compared page by page instead of scanning all of it again
                            // (a streaming title's looks spent seconds re-scanning thousands of
                            // such textures region by region).
                            super::super::texture_cost::within(super::super::texture_cost::Part::ZeroHashes, || texture_upload::all_zero(&d.known, d.src, size));
                            continue;
                        }
                        let Some(real_res) = super::super::vram::materialize_deferred(title_key, false, super::super::vram::MaterializeWhy::Upload) else {
                            texture_upload::unknown(&d.known);
                            let at = std::time::Instant::now() + RETRY_AFTER;
                            RETRY.lock().unwrap().push((at, title_key, d.generation));
                            continue;
                        };
                        placeholders.push(std::mem::replace(&mut upload_res, real_res));
                        changed = None;
                    }
                }
            }
            let real_key = upload_res.as_raw() as usize;
            // Atomically check `target.mapped` AND pin `real_key` under `PAGES` (lock order
            // `PAGES -> PINS`). If unmapped, mark `known` unknown and skip without pushing to
            // `RETRY` — `vram::remap_if_unmapped_inner` re-queues a whole upload on remap.
            let Some(item_pin) = super::super::vram::pin_upload_if_mapped(real_key) else {
                texture_upload::unknown(&d.known);
                continue;
            };
            #[cfg(test)]
            if let Some(hook) = TEST_AFTER_DEFERRED_RESOLVE.with(|c| c.borrow_mut().take()) {
                hook(title_key, real_key);
            }
            let mut mapped_levels = None;
            let mut deferred_unclamp_key = None;
            let mut item_rebind_gen = batch_rebind_gen;
            let mut consumed_owed_levels = Vec::new();
            if super::super::vram::level_pages() && super::super::vram::has_lazy_levels(real_key) {
                if let Some(f) = &levels {
                    // (the queue waits for these mappings before the copies: `vram::before_execute`
                    // below; what a level's fresh pages held is another texture's, so all of that
                    // level goes up)
                    let retry = level_pages_retry_enabled();
                    let epoch_before = if retry {
                        super::super::vram::local_budget_reclaim_open_epoch()
                    } else {
                        0
                    };
                    let mapped = map_levels_found_checked(title_key, &upload_res, f);
                    if retry && mapped.refused_budget {
                        note_level_map_refused_with_priority(
                            title_key,
                            d.generation,
                            size,
                            epoch_before,
                            mapped.unmapped_coarse,
                            mapped.coarsest_tiles,
                        );
                    }
                    deferred_unclamp_key = mapped.refused_unclamp_key;
                    changed = with_fresh_levels(changed, &mapped.fresh, &d.tex);
                    consumed_owed_levels.extend(mapped.fresh);
                }
                if let Some((mask, fill, rebind_gen)) = super::super::vram::levels_for_upload_with_gen(real_key) {
                    // (pages a GPU write was given hold what another texture left there, too, until
                    // the GPU or an upload writes them)
                    changed = with_fresh_levels(changed, &fill, &d.tex);
                    mapped_levels = Some(mask);
                    item_rebind_gen = rebind_gen;
                    consumed_owed_levels.extend(fill);
                }
                if consumed_owed_levels.len() > 1 {
                    consumed_owed_levels.sort_unstable();
                    consumed_owed_levels.dedup();
                }
            }
            let n = upload_bytes(changed.as_deref(), &d.tex);
            device = d.device;
            bytes += n;
            if changed.is_none() {
                // (before its bytes are read: what is written from here on is compared)
                texture_upload::all_sent(&d.known, d.src, size);
            }
            if let Some(mask) = mapped_levels {
                // A level left without pages goes up with none of the rest (`Item::mapped_levels`).
                // What was found to be zeros stays known as that, also when the level held texels
                // before: the title may write the same ones again, and they have to go up then. One
                // with texels that got no pages is not known at all.
                let count = d.tex.texels().map_or(0, |s| s.chain.levels.len() as u32);
                let mut without = (0..count).filter(|&l| l >= 64 || mask & (1 << l) == 0).peekable();
                texture_upload::looked_at(&d.known, memory_now, &d.pages, without.peek().is_some());
                if !reported && without.peek().is_some() {
                    // (a write nobody saw would make that wrong for good: its next one sends all)
                    super::super::texture_cost::within(super::super::texture_cost::Part::Unseen, || texture_upload::unknown(&d.known));
                }
                for l in without {
                    let zeros = levels.as_ref().is_some_and(|f| f.zero.contains(&l));
                    texture_upload::left_out(&d.known, d.src, size, level_part(&d.tex, l), zeros);
                }
            }
            if super::super::present::trace_frame() {
                note_content(d.src, &upload_res, &subresources_in(d.src, &d.tex, d.pages.as_deref()));
            }
            if let Some(check_nonzero) = d.fallback_upload_diag {
                if super::super::memory_report::enabled() {
                    let nonzero = if check_nonzero {
                        !texture_upload::range_all_zero(d.pages.as_deref(), d.src, d.tex.size() as usize)
                    } else {
                        true
                    };
                    fallback_meta.push((items.len(), title_key, d.generation, n as u64, nonzero));
                }
            }
            if clear_whole_deferred {
                whole_deferred_keys.push((items.len(), title_key));
            }
            let carried_unclamp_key = take_pending_refused_unclamp(title_key, d.generation);
            if let Some(key) = deferred_unclamp_key.or(carried_unclamp_key) {
                refused_unclamp_keys.push((items.len(), key));
            }
            const PAGE: usize = 0x1000;
            let fresh_levels_none = consumed_owed_levels.is_empty();
            let item_hashes_fresh = reported
                && unchanged_skip()
                && changed.is_some()
                && !d.whole
                && matches!(d.again, texture_upload::Change::None)
                && moved_was_none
                && fresh_levels_none
                && d.pages.is_none()
                && fully_reset
                && super::look_ahead().is_none()
                && n >= 4 * PAGE;
            title_keys.push(title_key);
            generations.push(d.generation);
            batch_pins.push(item_pin);
            planned.push(PlannedUploadItem {
                title_key,
                real_key,
                planned_rebind_gen: item_rebind_gen,
                consumed_owed_levels,
                suppressed_gpu_written: false,
            });
            hashes_fresh.push(item_hashes_fresh);
            items.push(texture_upload::Item { res: upload_res, src: d.src, tex: d.tex, states: d.states, changed, known: Some(Arc::clone(&d.known)), pages: d.pages, mapped_levels, subresource_filter: None });
            known.push(d.known);
        }
        if items.is_empty() {
            continue;
        }
        let p = device as *mut c_void;
        let Some(dev) = ID3D12Device::from_raw_borrowed(&p) else { continue };
        let t_submit = std::time::Instant::now();
        let _send = super::super::texture_cost::part(super::super::texture_cost::Part::Send);
        // (`submit_on` waits for the tile mappings made before it: the level pages mapped above too)
        let force_own_batch = batch_force_own == Some(true);
        let resolved_title_q = if force_own_batch {
            None
        } else {
            match &cached_title_q {
                Some((d, q)) if *d == device => q.as_ref(),
                _ => cached_title_q.insert((device, title_queue_for(dev, title))).1.as_ref(),
            }
        };
        let t_q = std::time::Instant::now();
        let done = own_work(|| match resolved_title_q {
            Some(q) => {
                // what went up on UCL's own queue first: these may be newer bytes of the same texture
                let title_time = super::super::texture_cost::send_part(super::super::texture_cost::Part::SendTitle);
                if !wait_for_own_uploads(q) {
                    // Enter the existing failed-batch retry path. Do not mark the
                    // texture sent on a queue which failed to wait for its producer.
                    return Err("could not order the previous texture upload".to_string());
                }
                drop(title_time);
                let r = submit_on_planned(dev, q, &mut items, &mut planned, &mut hashes_fresh, batch_rebind_gen);
                if r.is_ok() {
                    TITLE_QUEUE_BATCHES.fetch_add(1, Ordering::Relaxed);
                    TITLE_QUEUE_US.fetch_add(t_q.elapsed().as_micros() as u64, Ordering::Relaxed);
                    #[cfg(test)]
                    TEST_TITLE_QUEUE_UPLOADS.fetch_add(items.len() as u64, Ordering::Relaxed);
                }
                r
            }
            // not from a compute or copy queue, or already-materialized owed/whole init: on UCL's own,
            // which the title's queues wait for
            None => {
                let own_time = super::super::texture_cost::send_part(super::super::texture_cost::Part::SendOwn);
                let queue = upload_queue(dev, device)?;
                drop(own_time);
                let r = submit_on_planned(dev, &queue, &mut items, &mut planned, &mut hashes_fresh, batch_rebind_gen)?;
                if let Some(s) = &r.2 {
                    record_own_uploads_fence(&s.fence, s.value);
                }
                OWN_QUEUE_BATCHES.fetch_add(1, Ordering::Relaxed);
                OWN_QUEUE_US.fetch_add(t_q.elapsed().as_micros() as u64, Ordering::Relaxed);
                #[cfg(test)]
                TEST_OWN_QUEUE_UPLOADS.fetch_add(items.len() as u64, Ordering::Relaxed);
                Ok(r)
            }
        });
        // (what did not go up is not what the PC texture holds: as a whole at its next write)
        match done {
            Ok((failed, bytes, to)) => {
                #[cfg(test)]
                if bytes > 0 {
                    TEST_UPLOADED_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
                }
                // Post-fill ABA guard: for any `hashes_fresh` item whose copied pages (dirty and
                // clean 64 KiB block neighbors alike) skipped re-hashing inside `fill`, run one
                // non-reset `GetWriteWatch(0)` over the exact bounding span `[watch_base,
                // watch_base + watch_len)` covering ALL pages actually read/copied for this upload
                // (skipping untouched mips/blocks/slices outside the copied span) so any page
                // concurrently dirtied during `changed() -> fill()` is invalidated in `known`
                // (and fail closed if `GetWriteWatch(0)` fails).
                let aba_time = super::super::texture_cost::send_part(super::super::texture_cost::Part::SendAba);
                let mut aba_items = Vec::new();
                for (k, it) in items.iter().enumerate() {
                    if hashes_fresh[k]
                        && !planned[k].suppressed_gpu_written
                        && !failed.iter().any(|f| f.0 == k)
                    {
                        let size = it.tex.size() as usize;
                        if let Some((watch_base, watch_len)) = aba_watch_span(
                            it.src,
                            size,
                            &it.tex,
                            it.changed.as_deref(),
                            it.mapped_levels,
                        ) {
                            let page_lo = watch_base & !(ABA_COALESCE_PAGE - 1);
                            let page_hi = watch_base
                                .checked_add(watch_len)
                                .and_then(|end| end.checked_next_multiple_of(ABA_COALESCE_PAGE));
                            match page_hi {
                                Some(page_hi) if page_lo < page_hi => aba_items.push(AbaWatchItem {
                                    item_idx: k,
                                    watch_base,
                                    watch_len,
                                    page_lo,
                                    page_hi,
                                }),
                                _ => {
                                    texture_upload::not_known(&known[k], it.src, None);
                                }
                            }
                        }
                    }
                }
                if !aba_items.is_empty() {
                    run_coalesced_aba_checks(
                        aba_items,
                        ABA_COALESCE_MAX_GAP,
                        ABA_COALESCE_MAX_SPAN,
                        |base, len| written_pages_checked(base, len),
                        |k, res| {
                            let it = &items[k];
                            match res {
                                Some((dirtied, page_size)) if !dirtied.is_empty() => {
                                    let ranges = dirty_pages_to_rel_ranges(
                                        it.src,
                                        it.tex.size() as usize,
                                        page_size,
                                        dirtied,
                                    );
                                    if !ranges.is_empty() {
                                        texture_upload::not_known(&known[k], it.src, Some(&ranges));
                                    }
                                }
                                Some(_) => {}
                                None => {
                                    texture_upload::not_known(&known[k], it.src, None);
                                }
                            }
                        },
                    );
                }
                drop(aba_time);
                if !failed.is_empty() {
                    let at = std::time::Instant::now() + RETRY_AFTER;
                    let mut retry_items = Vec::with_capacity(failed.len());
                    for (k, e) in &failed {
                        if planned[*k].suppressed_gpu_written {
                            continue;
                        }
                        warn(e);
                        texture_upload::forget(&known[*k]);
                        super::super::vram::restore_owed_levels(
                            planned[*k].real_key,
                            &planned[*k].consumed_owed_levels,
                        );
                        retry_items.push((at, title_keys[*k], generations[*k]));
                    }
                    if !retry_items.is_empty() {
                        RETRY.lock().unwrap().extend(retry_items);
                    }
                }
                for (idx, key) in whole_deferred_keys {
                    if !planned[idx].suppressed_gpu_written
                        && !failed.iter().any(|f| f.0 == idx)
                        && items[idx].mapped_levels != Some(0)
                    {
                        // `rev#4207` #8: clear only subresources covered by `mapped_levels`, so
                        // levels mapped after the plan keep their OWED_INIT debt.
                        let mips = (items[idx].tex.mips as u32).max(1);
                        let subs = subresource_count(&items[idx].tex) as u32;
                        match items[idx].mapped_levels {
                            None => {
                                super::super::vram::clear_owed_all(key);
                                super::super::vram::deferred_uploaded_whole(key);
                            }
                            Some(mask) => {
                                let sent: Vec<u32> = (0..subs)
                                    .filter(|s| {
                                        let m = s % mips;
                                        m < 64 && (mask & (1u64 << m)) != 0
                                    })
                                    .collect();
                                super::super::vram::clear_owed_subresources(key, &sent);
                                if !super::super::vram::has_owed_init(key) {
                                    super::super::vram::deferred_uploaded_whole(key);
                                }
                            }
                        }
                    }
                }
                if !refused_unclamp_keys.is_empty() {
                    let failed_indices: Vec<usize> = failed.iter().map(|&(idx, _)| idx).collect();
                    settle_global_refused_unclamps(
                        &refused_unclamp_keys,
                        &planned,
                        &title_keys,
                        &generations,
                        &items,
                        false,
                        &failed_indices,
                    );
                }
                if let Some(to) = to {
                    let waited = match cached_waited_q {
                        Some((d, w)) if d == device => w,
                        _ => {
                            let w = QUEUES.lock().unwrap().get(&device).map_or(0, |q| q.as_raw() as usize);
                            cached_waited_q = Some((device, w));
                            w
                        }
                    };
                    for (k, (it, pin)) in items
                        .iter()
                        .zip(batch_pins.into_iter())
                        .enumerate()
                    {
                        if planned[k].suppressed_gpu_written || failed.iter().any(|f| f.0 == k) {
                            drop(pin);
                            continue;
                        }
                        pin.finish_with_fence(to.queue, &to.fence, to.value);
                        // (UCL's own queue waits for none of the title's)
                        if texture_upload::sent(&known[k], it.changed.as_deref(), &to, if to.queue == waited { 0 } else { waited }) {
                            AGAIN.lock().unwrap().insert(title_keys[k]);
                        }
                        if maybe_revived_fast(title_keys[k]) {
                            note_revived_refresh_upload(title_keys[k]);
                        }
                    }
                    // Batches returning `to == None` submitted no GPU copies (`pieces.is_empty()`),
                    // so only submissions with a real fence receipt update fallback upload counters
                    // or small_tex coverer-written diagnostics.
                    let track_coverers = HAS_TRACKED_COVERERS.load(Ordering::Relaxed);
                    if !fallback_meta.is_empty() || track_coverers {
                        let mut t = TEXTURES.lock().unwrap();
                        for (idx, res_raw, generation, sent_bytes, nonzero) in fallback_meta {
                            if !planned[idx].suppressed_gpu_written && !failed.iter().any(|f| f.0 == idx) {
                                t.record_fallback_upload(res_raw, generation, sent_bytes, nonzero);
                            }
                        }
                        if track_coverers {
                            for (k, (&res_raw, &gen)) in title_keys.iter().zip(&generations).enumerate() {
                                if !planned[k].suppressed_gpu_written && !failed.iter().any(|f| f.0 == k) {
                                    t.note_entry_written(res_raw, gen);
                                }
                            }
                        }
                    }
                }
                let suppressed = planned.iter().filter(|m| m.suppressed_gpu_written).count();
                let uploaded = items.len().saturating_sub(failed.len() + suppressed);
                UPLOADS.fetch_add(uploaded as u64, Ordering::Relaxed);
                super::super::submit_cost::textures_uploaded(uploaded, bytes as usize, t_submit.elapsed());
                #[cfg(test)]
                SENT_BYTES.with(|n| n.set(n.get() + bytes));
            }
            Err(e) => {
                warn(&e);
                let at = std::time::Instant::now() + RETRY_AFTER;
                let mut retry_items = Vec::new();
                for (k, meta) in planned.iter().enumerate() {
                    if meta.suppressed_gpu_written {
                        continue;
                    }
                    texture_upload::forget(&known[k]);
                    super::super::vram::restore_owed_levels(meta.real_key, &meta.consumed_owed_levels);
                    retry_items.push((at, title_keys[k], generations[k]));
                }
                // (no memory for a buffer or rebind churn: again in a moment)
                if !retry_items.is_empty() {
                    RETRY.lock().unwrap().extend(retry_items);
                }
                // Preserve `refused_unclamp_keys` across failed batches so retries carry the SRV
                // unclamp forward (and unclamp immediately for items that became GPU-written).
                settle_global_refused_unclamps(
                    &refused_unclamp_keys,
                    &planned,
                    &title_keys,
                    &generations,
                    &items,
                    true,
                    &[],
                );
            }
        }
        drain_pending_level_unmaps();
    }
}

/// The address of a texture whose memory counts as watched (`writes_reported`), whichever test's
/// submit sends it.
#[cfg(test)]
pub(super) static REPORTED_FOR_TEST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
thread_local! {
    /// bytes this thread's batches took in their upload buffers (tests)
    pub(super) static SENT_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// One-shot test hook invoked in `upload_all` right after resolving a deferred texture to its
    /// materialized backing resource and before `has_lazy_levels`/`map_levels_found`/`submit_on`.
    pub(super) static TEST_AFTER_DEFERRED_RESOLVE: std::cell::RefCell<Option<Box<dyn FnOnce(usize, usize)>>> = const { std::cell::RefCell::new(None) };
}

/// Snapshot of resource keys currently waiting in `RETRY` (for read-only SRV census).
pub(super) fn retry_res_set() -> std::collections::HashSet<usize> {
    RETRY.lock().unwrap().iter().map(|&(_, res, _)| res).collect()
}

/// textures of batches that could not be uploaded, with their registration generation, and when
/// they are tried again
static RETRY: Mutex<Vec<(std::time::Instant, usize, u64)>> = Mutex::new(Vec::new());
#[cfg(test)]
static TEST_UPLOADED_BYTES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(super) fn retry_len_for_test() -> usize {
    RETRY.lock().unwrap().len()
}

#[cfg(test)]
pub(super) fn uploaded_bytes_for_test() -> u64 {
    TEST_UPLOADED_BYTES.load(Ordering::Relaxed)
}
const RETRY_AFTER: std::time::Duration = std::time::Duration::from_millis(100);

/// Those whose time has come are to be uploaded as a whole, like new ones: each still at the
/// generation it failed at (`requeue_generations`).
pub(super) fn retry_failed() {
    let mut g = RETRY.lock().unwrap();
    if g.is_empty() {
        return;
    }
    let now = std::time::Instant::now();
    let mut due = Vec::new();
    g.retain(|&(at, res, generation)| {
        if at > now {
            return true;
        }
        due.push((res, generation));
        false
    });
    let (added_len, gpu_owned_unclamps, discard_unclamps) = {
        let mut table = TEXTURES.lock().unwrap();
        let added = requeue_generations(&mut table, &due);
        let mut gpu_owned = Vec::new();
        let mut discard = Vec::new();
        if PENDING_REFUSED_UNCLAMPS_LEN.load(Ordering::Acquire) != 0 {
            for &(res, reg_gen) in &due {
                if let Some(e) = table.by_res.get(&res).filter(|e| e.generation == reg_gen) {
                    if e.gpu_written || !e.cpu_backed {
                        gpu_owned.push((res, reg_gen));
                    }
                } else if let Some(e) = table.shadowed.get(&res).filter(|e| e.generation == reg_gen) {
                    if e.gpu_written || !e.cpu_backed {
                        gpu_owned.push((res, reg_gen));
                    } else {
                        discard.push((res, reg_gen));
                    }
                } else {
                    discard.push((res, reg_gen));
                }
            }
        }
        (added.len(), gpu_owned, discard)
    };
    PENDING.fetch_add(added_len, Ordering::Relaxed);
    if !gpu_owned_unclamps.is_empty() || !discard_unclamps.is_empty() {
        let enqueue_now: Vec<usize> = {
            let mut g = PENDING_REFUSED_UNCLAMPS.lock().unwrap();
            let mut out = Vec::new();
            for (res, reg_gen) in gpu_owned_unclamps {
                if let Some(pk) = g.take_matching(res, reg_gen) {
                    out.push(pk);
                }
            }
            for (res, reg_gen) in discard_unclamps {
                g.discard_matching(res, reg_gen);
            }
            PENDING_REFUSED_UNCLAMPS_LEN.store(g.len(), Ordering::Release);
            out
        };
        for key in enqueue_now {
            super::super::vram::enqueue_pending_deferred_rewrite(key);
        }
    }
}

/// An upload of `changed` (None: all) of `res`, a texture of the console description `desc` with its
/// bytes in `mem`, on `queue`, waited for: for the test of its barriers under the debug layer.
#[doc(hidden)]
pub unsafe fn upload_and_wait(dev: &ID3D12Device, queue: &ID3D12CommandQueue, res: &ID3D12Resource, desc: &[u8; 0x38], mem: &[u8], states: Vec<D3D12_RESOURCE_STATES>, changed: Option<Vec<(usize, usize)>>) -> Result<(), String> {
    let tex = Arc::new(xg::Texture::new(desc).map_err(|hr| format!("layout {hr:#x}"))?);
    if mem.len() < tex.size() as usize {
        return Err(format!("{} bytes of {}", mem.len(), tex.size()));
    }
    let _pin = super::super::vram::pin_upload(res.as_raw() as usize);
    let item = texture_upload::Item { res: res.clone(), src: mem.as_ptr() as usize, tex, states, changed, known: None, pages: None, mapped_levels: None, subresource_filter: None };
    let (failed, job, _) = own_work(|| texture_upload::submit(dev, queue, &[item]))?;
    texture::wait(dev, queue)?;
    job.into_iter().for_each(texture_upload::give_back);
    failed.into_iter().next().map_or(Ok(()), |(_, e)| Err(e))
}

#[cfg(test)]
mod aba_span_tests {
    #![cfg(feature = "t-d3d12x-sparse")]
    use super::*;

    #[test]
    fn aba_watch_span_narrows_to_copied_blocks_while_covering_all_64k_neighbors_and_failing_closed() {
        const PAGE: usize = 0x1000;
        let src = 0x5_0000_0000usize;

        // 1. 256x256 R8G8B8A8_UNORM (format 28), 1 mip, 64 KiB tiled (layout 0x109): 4 blocks (256 KiB),
        //    matching `texture_upload/tests.rs`'s neighbor-ABA layout.
        //    Dirtying page 0 (`0..4 KiB`) copies the entire 64 KiB block 0 (`0..64 KiB`, covering
        //    neighbor page 1 at `4..8 KiB` for neighbor-ABA soundness) while skipping blocks 1..3!
        let desc_2d = super::super::tests::console_desc(3, 256, 256, 1, 1, 28, 0x109);
        let tex_2d = xg::Texture::new(&desc_2d).expect("2D tiled texture");
        let size_2d = tex_2d.size() as usize;
        assert_eq!(size_2d, 4 * 0x1_0000);
        assert_eq!(
            aba_watch_span(src, size_2d, &tex_2d, Some(&[(0, PAGE)]), None),
            Some((src, 0x1_0000)),
            "single dirty page must expand to full 64 KiB block covering neighbor page B while skipping blocks 1..3"
        );
        // Dirtying 1 page in block 2 (`0x2_0000..0x2_1000`) covers ONLY `[src + 0x2_0000, +64 KiB)`.
        assert_eq!(
            aba_watch_span(src, size_2d, &tex_2d, Some(&[(0x2_0000, 0x2_1000)]), None),
            Some((src + 0x2_0000, 0x1_0000))
        );
        // Whole upload (`changed == None`) fails closed to full texture extent.
        assert_eq!(
            aba_watch_span(src, size_2d, &tex_2d, None, None),
            Some((src, size_2d))
        );
        // Unmapped level mask (`Some(0)`) copies nothing -> skips `GetWriteWatch(0)` completely.
        assert_eq!(
            aba_watch_span(src, size_2d, &tex_2d, Some(&[(0, PAGE)]), Some(0)),
            None
        );

        // 2. Multi-mip 2048x1024 BC7 (format 98, 12 mips, 64 KiB tiled layout 0x11B): dirtying one
        //    page near the end of mip 0 covers only its 64 KiB block, excluding all fine mips/tail
        //    and earlier mip-0 blocks.
        let desc_mip = super::super::tests::console_desc(3, 2048, 1024, 1, 12, 98, 0x11B);
        let tex_mip = xg::Texture::new(&desc_mip).expect("multi-mip BC7 texture");
        let size_mip = tex_mip.size() as usize;
        assert!(size_mip >= 2 << 20);
        let mip0_tail_off = size_mip - 0x1_0000;
        let span_mip = aba_watch_span(
            src,
            size_mip,
            &tex_mip,
            Some(&[(mip0_tail_off, mip0_tail_off + PAGE)]),
            None,
        )
        .expect("single dirty mip-0 block span");
        assert!(span_mip.0 >= src + mip0_tail_off && span_mip.0 < src + size_mip);
        assert!(
            span_mip.1 <= 0x1_0000,
            "narrowed multi-mip ABA span ({:#x}) must cover only the touched 64 KiB block, not the whole {:#x} texture",
            span_mip.1,
            size_mip
        );
        // Filtering out mip 0 via `mapped_levels` excludes that dirty mip-0 block cleanly.
        assert_eq!(
            aba_watch_span(
                src,
                size_mip,
                &tex_mip,
                Some(&[(mip0_tail_off, mip0_tail_off + PAGE)]),
                Some(!1u64),
            ),
            None
        );

        // 3. 3D volume texture (`dim = 4`, `depth > 0`): always fails closed to full `[src, src + size)`.
        let desc_3d = super::super::tests::console_desc(4, 40, 24, 6, 3, 28, 0x105);
        let tex_3d = xg::Texture::new(&desc_3d).expect("3D volume texture");
        let size_3d = tex_3d.size() as usize;
        assert_eq!(
            aba_watch_span(src, size_3d, &tex_3d, Some(&[(0, PAGE)]), None),
            Some((src, size_3d.next_multiple_of(PAGE)))
        );
    }

    /// Helper: allocate a 256 KiB-aligned, isolated `MEM_WRITE_WATCH` buffer on Windows.
    struct IsolatedWatchBuf {
        alloc: *mut c_void,
        src: usize,
        size: usize,
    }

    impl IsolatedWatchBuf {
        unsafe fn new(size: usize, align: usize) -> Self {
            use windows_sys::Win32::System::Memory::{
                VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE,
            };
            const MEM_WRITE_WATCH: u32 = 0x0020_0000;
            let reserve = size + align;
            let alloc = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    reserve,
                    MEM_COMMIT | MEM_RESERVE | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
            };
            assert!(!alloc.is_null(), "VirtualAlloc(MEM_WRITE_WATCH) failed");
            let base = alloc as usize;
            let src = base.next_multiple_of(align);
            assert!(src + size <= base + reserve);
            Self { alloc, src, size }
        }

        /// Simulate a hot-only submit look over `h` (with NO background cold walker running):
        /// computes `hot_runs_in_allocs_framed`, calls resetting `GetWriteWatch(1)` ONLY on those
        /// hot runs, and refreshes `keep_hot_in_at` at `(now, frame)`.
        unsafe fn hot_only_look(
            &self,
            h: &mut HotBlocks,
            now: std::time::Instant,
            frame: u64,
        ) -> Vec<usize> {
            use windows_sys::Win32::System::Memory::GetWriteWatch;
            const WRITE_WATCH_FLAG_RESET: u32 = 0x01;
            let watched = Arc::new(vec![(self.src, self.size)]);
            let allocs = [(self.src, self.size)];
            let runs = hot_runs_in_allocs_framed(
                h,
                &watched,
                &allocs,
                now,
                frame,
                std::time::Duration::from_millis(DEFAULT_HOT_MS),
                DEFAULT_HOT_FRAMES,
                std::time::Duration::from_millis(MAX_HOT_MS),
                DEFAULT_HOT_GAP_MB << 20,
            )
            .0;
            let mut written = Vec::new();
            let mut buf = vec![std::ptr::null_mut::<c_void>(); 256];
            for (rbase, rlen) in runs {
                let mut count = buf.len();
                let mut page_size = 0u32;
                let rc = unsafe {
                    GetWriteWatch(
                        WRITE_WATCH_FLAG_RESET,
                        rbase as *const c_void,
                        rlen,
                        buf.as_mut_ptr(),
                        &mut count,
                        &mut page_size,
                    )
                };
                assert_eq!(rc, 0, "GetWriteWatch(RESET) failed on hot run");
                for &p in &buf[..count] {
                    written.push(p as usize);
                }
            }
            written.sort_unstable();
            written.dedup();
            keep_hot_in_at(h, &written, now, frame);
            written
        }
    }

    impl Drop for IsolatedWatchBuf {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
            unsafe {
                let _ = VirtualFree(self.alloc, 0, MEM_RELEASE);
            }
        }
    }

    /// Codex #2483 / Claude #2484 Test 1:
    /// With walker held (no cold walk) and an isolated 256 KiB aligned texture, a whole upload
    /// (`changed = None`, which bypasses `item_hashes_fresh` and post-fill peek) leaves the
    /// `HOT_BLOCK` hot (no clean-upload cooling). A write landing at `+192 KiB` after copy is
    /// therefore consumed on the very next hot-only submit and promotes the block to Tier 2
    /// (`write_frames >= 2`).
    #[test]
    fn whole_upload_concurrent_192k_write_is_consumed_next_submit_and_promotes_tier2() {
        const PAGE: usize = 0x1000;
        const OFF_192K: usize = 192 << 10;

        let desc = super::super::tests::console_desc(3, 256, 256, 1, 1, 28, 0x109);
        let tex = xg::Texture::new(&desc).expect("256x256 RGBA8 64 KiB tiled");
        let size = tex.size() as usize;
        assert_eq!(size, 256 << 10);

        unsafe {
            let buf = IsolatedWatchBuf::new(size, HOT_BLOCK);
            let t0 = std::time::Instant::now();
            let mut h = HotBlocks::default();
            let known: texture_upload::Known = Default::default();

            // Frame 1: title fills the 256 KiB texture; Submit 1 hot-only look consumes the
            // initial dirty pages (first hot observation: Tier 1, `write_frames == 1`) and
            // performs a whole upload (`changed = None` -> `all_sent`).
            std::ptr::write_bytes(buf.src as *mut u8, 0x11, size);
            let w1 = buf.hot_only_look(&mut h, t0, 1);
            assert!(w1.contains(&(buf.src + OFF_192K)), "initial whole write must be observed");
            assert_eq!(block_write_frames_in(&h, buf.src + OFF_192K), 1);

            // Simulate whole-upload copy reading CPU bytes and recording `all_sent` baseline.
            let _baseline = texture_upload::changed(
                &[texture_upload::Written { src: buf.src, size, dirty: &w1, known: &known, pages: None }],
                true,
            );
            texture_upload::all_sent(&known, buf.src, size);
            // Hash all pages into `known` as a clean whole upload baseline.
            let all_pages: Vec<usize> = (0..size / PAGE).map(|i| buf.src + i * PAGE).collect();
            let _ = texture_upload::changed(
                &[texture_upload::Written { src: buf.src, size, dirty: &all_pages, known: &known, pages: None }],
                true,
            );

            // Concurrent write lands at `+192 KiB` AFTER the whole-upload copy; the block stays
            // hot for the next submit look.
            *((buf.src + OFF_192K) as *mut u8) = 0x7A;
            assert!(
                h.hot.contains_key(&((buf.src + OFF_192K) & !(HOT_BLOCK - 1))),
                "+192 KiB block must stay hot for the next submit look after a whole upload"
            );

            // Frame 2: next submit runs ONLY a hot-only look (walker held, no cold walk).
            // Must consume `+192 KiB`, detect the changed page, and promote the block to Tier 2!
            let t1 = t0 + std::time::Duration::from_millis(16);
            let w2 = buf.hot_only_look(&mut h, t1, 2);
            assert!(
                w2.contains(&(buf.src + OFF_192K)),
                "next hot-only submit must consume the +192 KiB write without waiting for a cold walk"
            );
            let (mut changes, _) = texture_upload::changed(
                &[texture_upload::Written { src: buf.src, size, dirty: &w2, known: &known, pages: None }],
                true,
            );
            assert_eq!(
                changes.remove(0),
                texture_upload::Change::Parts(vec![(OFF_192K, OFF_192K + PAGE)]),
                "+192 KiB page delta must be uploaded on the very next submit"
            );
            assert!(
                block_write_frames_in(&h, buf.src + OFF_192K) >= 2,
                "+192 KiB block must promote to Tier 2 on its second observed write frame"
            );
        }
    }

    /// Codex #2483 / Claude #2484 Test 2:
    /// With walker held and an isolated 256 KiB aligned texture, a partial fill at offset 0
    /// narrows its post-fill ABA `GetWriteWatch(0)` peek to `[src, src + 64 KiB)` while a
    /// concurrent write lands at non-neighbor `+192 KiB`. That `+192 KiB` write must remain
    /// intact in OS write-watch bits, be consumed on the next hot-only submit without a cold
    /// walk, and promote the block to Tier 2.
    #[test]
    fn partial_fill_at_offset_0_with_concurrent_192k_write_is_consumed_next_submit_and_promotes_tier2() {
        const PAGE: usize = 0x1000;
        const OFF_192K: usize = 192 << 10;

        let desc = super::super::tests::console_desc(3, 256, 256, 1, 1, 28, 0x109);
        let tex = xg::Texture::new(&desc).expect("256x256 RGBA8 64 KiB tiled");
        let size = tex.size() as usize;
        assert_eq!(size, 256 << 10);

        unsafe {
            let buf = IsolatedWatchBuf::new(size, HOT_BLOCK);
            let t0 = std::time::Instant::now();
            let mut h = HotBlocks::default();
            let known: texture_upload::Known = Default::default();

            // Frame 1: initial full upload seeds the 256 KiB block hot (Tier 1, `write_frames == 1`)
            // and records per-page hashes in `known`.
            std::ptr::write_bytes(buf.src as *mut u8, 0x22, size);
            let w1 = buf.hot_only_look(&mut h, t0, 1);
            assert_eq!(w1.len(), size / PAGE);
            texture_upload::all_sent(&known, buf.src, size);
            let _ = texture_upload::changed(
                &[texture_upload::Written { src: buf.src, size, dirty: &w1, known: &known, pages: None }],
                true,
            );
            assert_eq!(block_write_frames_in(&h, buf.src + OFF_192K), 1);

            // Frame 2: title writes at offset 0; Submit 1 hot-only look consumes offset 0 and plans
            // a partial fill `changed = Some([(0, PAGE)])`.
            let t1 = t0 + std::time::Duration::from_millis(16);
            *(buf.src as *mut u8) = 0x33;
            let w2 = buf.hot_only_look(&mut h, t1, 2);
            assert_eq!(w2, vec![buf.src]);
            let (mut ch2, _) = texture_upload::changed(
                &[texture_upload::Written { src: buf.src, size, dirty: &w2, known: &known, pages: None }],
                true,
            );
            let texture_upload::Change::Parts(parts2) = ch2.remove(0) else {
                panic!("expected partial upload at offset 0");
            };
            assert_eq!(parts2, vec![(0, PAGE)]);

            // Concurrent write lands at non-neighbor `+192 KiB` during the offset-0 partial fill.
            *((buf.src + OFF_192K) as *mut u8) = 0x99;

            // Post-fill ABA guard checks ONLY the narrowed `aba_watch_span` `[src, src + 64 KiB)`
            // using non-resetting `GetWriteWatch(0)` — must NOT clear or lose `+192 KiB`.
            let (watch_base, watch_len) =
                aba_watch_span(buf.src, size, &tex, Some(&parts2), None).expect("narrow ABA span");
            assert_eq!((watch_base, watch_len), (buf.src, 0x1_0000));
            let (aba_dirty, _) =
                written_pages_checked(watch_base, watch_len).expect("GetWriteWatch(0) ok");
            assert!(aba_dirty.is_empty(), "offset-0 block itself was not re-dirtied during fill");

            // Frame 3: next submit runs ONLY a hot-only look (walker held, no cold walk).
            // Must consume `+192 KiB`, detect the page change against Frame 1's `known` hash,
            // and promote the block to Tier 2 (`write_frames >= 2`)!
            let t2 = t1 + std::time::Duration::from_millis(16);
            let w3 = buf.hot_only_look(&mut h, t2, 3);
            assert!(
                w3.contains(&(buf.src + OFF_192K)),
                "concurrent +192 KiB write during offset-0 partial fill must be consumed on the next submit"
            );
            let (mut ch3, _) = texture_upload::changed(
                &[texture_upload::Written { src: buf.src, size, dirty: &w3, known: &known, pages: None }],
                true,
            );
            assert_eq!(
                ch3.remove(0),
                texture_upload::Change::Parts(vec![(OFF_192K, OFF_192K + PAGE)]),
                "+192 KiB page delta must be uploaded on the next submit"
            );
            assert!(
                block_write_frames_in(&h, buf.src + OFF_192K) >= 2,
                "+192 KiB block must promote to Tier 2 on its second observed write frame"
            );
        }
    }

    #[test]
    fn coalesce_aba_watch_items_merges_within_gap_and_respects_max_span() {
        let base = 0x1000_0000usize;
        let mk = |item_idx, off, len| AbaWatchItem {
            item_idx,
            watch_base: base + off,
            watch_len: len,
            page_lo: base + off,
            page_hi: base + off + len,
        };
        let items = vec![
            // Out of order; overlapping + adjacent + exact 64 KiB gap merge into one group.
            mk(2, 0x2_0000, 0x1_0000),
            mk(0, 0x0_0000, 0x1_0000),
            mk(1, 0x0_8000, 0x0_8000),
            // Gap > 64 KiB splits into a new group.
            mk(3, 0x4_1000, 0x1_0000),
            // Span > max_span (128 KiB below) splits even when adjacent.
            mk(4, 0x5_1000, 0x1_0000),
            mk(5, 0x6_1000, 0x1_0000),
        ];
        let groups = coalesce_aba_watch_items(items, 0x1_0000, 0x3_0000);
        assert_eq!(groups.len(), 2);
        assert_eq!((groups[0].lo, groups[0].hi), (base, base + 0x3_0000));
        assert_eq!(groups[0].items.iter().map(|i| i.item_idx).collect::<Vec<_>>(), vec![0, 1, 2]);
        assert_eq!((groups[1].lo, groups[1].hi), (base + 0x4_1000, base + 0x7_1000));
        assert_eq!(groups[1].items.iter().map(|i| i.item_idx).collect::<Vec<_>>(), vec![3, 4, 5]);

        // Adjacent item pushing span past `max_span` starts a third group.
        let split = coalesce_aba_watch_items(
            vec![mk(0, 0, 0x2_0000), mk(1, 0x2_0000, 0x2_0000)],
            0x1_0000,
            0x3_0000,
        );
        assert_eq!(split.len(), 2);
    }

    #[test]
    fn run_coalesced_aba_checks_isolates_narrow_spans_and_falls_back_on_group_failure() {
        const PAGE: usize = 0x1000;
        let base = 0x2000_0000usize;
        let mk = |item_idx, off, len| AbaWatchItem {
            item_idx,
            watch_base: base + off,
            watch_len: len,
            page_lo: base + off,
            page_hi: base + off + len,
        };

        // 1) Coalesced hit isolates gap and neighbor dirty pages per item (even unsorted return).
        let items = vec![
            mk(0, 0x0_0000, 0x1_0000),
            mk(1, 0x2_0000, 0x1_0000), // 64 KiB gap [0x1_0000, 0x2_0000)
        ];
        let mut calls = Vec::new();
        let mut results = std::collections::BTreeMap::new();
        run_coalesced_aba_checks(
            items,
            0x1_0000,
            0x40_0000,
            |qbase, qlen| {
                calls.push((qbase, qlen));
                // Return dirty page in item 1 AND in the gap, unsorted.
                Some((vec![base + 0x2_4000, base + 0x1_2000], PAGE))
            },
            |idx, res| {
                results.insert(idx, res.map(|(p, ps)| (p.to_vec(), ps)));
            },
        );
        assert_eq!(calls, vec![(base, 0x3_0000)]);
        assert_eq!(results[&0], Some((vec![], PAGE)));
        assert_eq!(results[&1], Some((vec![base + 0x2_4000], PAGE)));

        // 2) Merged `None` falls back per item without invalidating valid items.
        let items2 = vec![mk(0, 0x0_0000, 0x1_0000), mk(1, 0x1_0000, 0x1_0000)];
        let mut calls2 = Vec::new();
        let mut results2 = std::collections::BTreeMap::new();
        run_coalesced_aba_checks(
            items2,
            0x1_0000,
            0x40_0000,
            |qbase, qlen| {
                calls2.push((qbase, qlen));
                if qlen == 0x2_0000 {
                    None
                } else if qbase == base {
                    Some((vec![], PAGE))
                } else {
                    None
                }
            },
            |idx, res| {
                results2.insert(idx, res.map(|(p, ps)| (p.to_vec(), ps)));
            },
        );
        assert_eq!(calls2, vec![(base, 0x2_0000), (base, 0x1_0000), (base + 0x1_0000, 0x1_0000)]);
        assert_eq!(results2[&0], Some((vec![], PAGE)));
        assert_eq!(results2[&1], None);

        // 3) Single-item group fails closed with no redundant retry.
        let mut calls3 = 0usize;
        let mut got_none = false;
        run_coalesced_aba_checks(
            vec![mk(7, 0, 0x1_0000)],
            0x1_0000,
            0x40_0000,
            |_, _| {
                calls3 += 1;
                None
            },
            |idx, res| {
                assert_eq!(idx, 7);
                got_none = res.is_none();
            },
        );
        assert_eq!(calls3, 1);
        assert!(got_none);
    }

    #[test]
    fn coalesced_aba_watch_real_mem_write_watch_single_and_split_allocs() {
        const PAGE: usize = 0x1000;
        const SPAN: usize = 0x1_0000;
        unsafe {
            // Single allocation: two textures separated by 64 KiB coalesce into 1 OS query.
            let buf = IsolatedWatchBuf::new(4 * SPAN, 4 * SPAN);
            // Reset write-watch state once so only our targeted write shows up.
            let _ = written_pages_checked(buf.src, 4 * SPAN).expect("initial peek");
            let mut reset_buf = [std::ptr::null_mut::<c_void>(); 64];
            let mut n = reset_buf.len();
            let mut ps = 0u32;
            let rc = GetWriteWatch(
                1,
                buf.src as *const c_void,
                4 * SPAN,
                reset_buf.as_mut_ptr(),
                &mut n,
                &mut ps,
            );
            assert_eq!(rc, 0);

            // Dirty only the second texture's second page.
            let dirty_addr = buf.src + 2 * SPAN + PAGE;
            *(dirty_addr as *mut u8) = 0x5A;

            let items = vec![
                AbaWatchItem {
                    item_idx: 0,
                    watch_base: buf.src,
                    watch_len: SPAN,
                    page_lo: buf.src,
                    page_hi: buf.src + SPAN,
                },
                AbaWatchItem {
                    item_idx: 1,
                    watch_base: buf.src + 2 * SPAN,
                    watch_len: SPAN,
                    page_lo: buf.src + 2 * SPAN,
                    page_hi: buf.src + 3 * SPAN,
                },
            ];
            let mut queries = 0usize;
            let mut results = std::collections::BTreeMap::new();
            run_coalesced_aba_checks(
                items,
                ABA_COALESCE_MAX_GAP,
                ABA_COALESCE_MAX_SPAN,
                |base, len| {
                    queries += 1;
                    written_pages_checked(base, len)
                },
                |idx, res| {
                    results.insert(idx, res.map(|(p, _)| p.to_vec()));
                },
            );
            assert_eq!(queries, 1, "two nearby textures in one allocation coalesce into 1 query");
            assert_eq!(results[&0], Some(vec![]));
            assert_eq!(results[&1], Some(vec![dirty_addr]));

            // Split allocations: force a merged query failure when spanning two separate allocs,
            // confirming per-item fallback succeeds for both real `MEM_WRITE_WATCH` buffers.
            let buf_a = IsolatedWatchBuf::new(SPAN, SPAN);
            let buf_b = IsolatedWatchBuf::new(SPAN, SPAN);
            let (lo, hi) = if buf_a.src < buf_b.src {
                (buf_a.src, buf_b.src)
            } else {
                (buf_b.src, buf_a.src)
            };
            let split_items = vec![
                AbaWatchItem { item_idx: 0, watch_base: lo, watch_len: SPAN, page_lo: lo, page_hi: lo + SPAN },
                AbaWatchItem { item_idx: 1, watch_base: hi, watch_len: SPAN, page_lo: hi, page_hi: hi + SPAN },
            ];
            let mut split_results = std::collections::BTreeMap::new();
            run_coalesced_aba_checks(
                split_items,
                usize::MAX,
                usize::MAX,
                |base, len| {
                    if len > SPAN {
                        // Simulate OS failure for a cross-allocation span.
                        None
                    } else {
                        written_pages_checked(base, len)
                    }
                },
                |idx, res| {
                    split_results.insert(idx, res.is_some());
                },
            );
            assert_eq!(split_results[&0], true);
            assert_eq!(split_results[&1], true);
        }
    }
}

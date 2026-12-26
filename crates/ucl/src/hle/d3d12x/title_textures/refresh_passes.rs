//! One refresh: the dirty regions, and the textures they make stale.
use super::*;

mod watch_phases;

/// Cached per-domain sorted, disjoint half-open `[start, end)` spans keyed independently by
/// `COARSE_GEN` and `mirrors::shown_gen()`.
#[derive(Default)]
struct DomainWatchCache {
    tex: Option<(u64, Arc<Vec<(usize, usize)>>)>,
    mirror_place: Option<(u64, Arc<Vec<(usize, usize)>>)>,
}

static DOMAIN_WATCH_CACHE: Mutex<DomainWatchCache> = Mutex::new(DomainWatchCache {
    tex: None,
    mirror_place: None,
});

/// Snapshot of sorted, disjoint half-open `[start, end)` 2 MiB coarse spans covering every active
/// CPU-backed texture's source (`Table::coarse ∪ Table::view_coarse ∪ Table::gpu_view_coarse`),
/// cached by `COARSE_GEN` so steady-state submits never acquire `TEXTURES.lock()`.
pub(super) fn cached_texture_spans() -> Arc<Vec<(usize, usize)>> {
    if CPU_TEXTURES_LEN.load(Ordering::Acquire) == 0 {
        static EMPTY: std::sync::OnceLock<Arc<Vec<(usize, usize)>>> = std::sync::OnceLock::new();
        return Arc::clone(EMPTY.get_or_init(|| Arc::new(Vec::new())));
    }
    let cur_gen = COARSE_GEN.load(Ordering::Acquire);
    if let Some(hit) = DOMAIN_WATCH_CACHE
        .lock()
        .unwrap()
        .tex
        .as_ref()
        .filter(|(g, _)| *g == cur_gen)
        .map(|(_, s)| Arc::clone(s))
    {
        return hit;
    }
    let (mut blocks, gen_under_lock) = {
        let t = TEXTURES.lock().unwrap();
        let g = COARSE_GEN.load(Ordering::Acquire);
        let mut blocks: Vec<usize> =
            Vec::with_capacity(t.coarse.len() + t.view_coarse.len() + t.gpu_view_coarse.len());
        blocks.extend(t.coarse.keys().copied());
        blocks.extend(t.view_coarse.keys().copied());
        blocks.extend(t.gpu_view_coarse.keys().copied());
        (blocks, g)
    };
    blocks.sort_unstable();
    blocks.dedup();
    let merged = Arc::new(merge_touching_spans(
        blocks
            .into_iter()
            .map(|b| (b << SRC_COARSE_SHIFT, (b + 1) << SRC_COARSE_SHIFT)),
    ));
    let mut cache = DOMAIN_WATCH_CACHE.lock().unwrap();
    if cache.tex.as_ref().is_none_or(|(g, _)| *g < gen_under_lock) {
        cache.tex = Some((gen_under_lock, Arc::clone(&merged)));
    }
    merged
}

/// Snapshot of sorted, disjoint half-open `[start, end)` 2 MiB mirror place spans
/// (`mirrors::shown_blocks()`), cached by `mirrors::shown_gen()`.
pub(super) fn cached_mirror_place_spans() -> Arc<Vec<(usize, usize)>> {
    if !crate::hle::kernelx::mirrors::any_mapped() {
        static EMPTY: std::sync::OnceLock<Arc<Vec<(usize, usize)>>> = std::sync::OnceLock::new();
        return Arc::clone(EMPTY.get_or_init(|| Arc::new(Vec::new())));
    }
    let cur_gen = crate::hle::kernelx::mirrors::shown_gen();
    if let Some(hit) = DOMAIN_WATCH_CACHE
        .lock()
        .unwrap()
        .mirror_place
        .as_ref()
        .filter(|(g, _)| *g == cur_gen)
        .map(|(_, s)| Arc::clone(s))
    {
        return hit;
    }
    let merged = Arc::new(merge_touching_spans(
        crate::hle::kernelx::mirrors::shown_blocks(),
    ));
    let mut cache = DOMAIN_WATCH_CACHE.lock().unwrap();
    if cache.mirror_place.as_ref().is_none_or(|(g, _)| *g < cur_gen) {
        cache.mirror_place = Some((cur_gen, Arc::clone(&merged)));
    }
    merged
}

thread_local! {
    /// Reusable candidate resource-handle buffer for `refresh_parts`, avoiding a per-submit
    /// `BTreeSet` heap allocation when scanning `TEXTURES`.
    static NAMES_BUF: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
pub(super) const fn should_note_dirty_regions(deep_stats: bool) -> bool {
    deep_stats
}

/// Diagnostic: where the written pages of the looks are, in 64 MiB pieces. The 12 with the most
/// pages are logged every 4096 looks, each with its UMA window and that window's kind.
fn note_dirty_regions(u: &crate::gpu::uma::Uma) {
    static COUNTS: Mutex<Option<std::collections::HashMap<usize, u64>>> = Mutex::new(None);
    static LOOKS: AtomicU64 = AtomicU64::new(0);
    const PIECE: usize = 64 << 20;
    DIRTY_BUF.with(|d| {
        let d = d.borrow();
        if d.is_empty() {
            return;
        }
        let mut g = COUNTS.lock().unwrap();
        let m = g.get_or_insert_with(Default::default);
        let (mut last, mut n) = (usize::MAX, 0u64);
        for &p in d.iter() {
            let b = p & !(PIECE - 1);
            if b != last {
                if n != 0 {
                    *m.entry(last).or_insert(0) += n;
                }
                last = b;
                n = 0;
            }
            n += 1;
        }
        if n != 0 {
            *m.entry(last).or_insert(0) += n;
        }
    });
    let looks = LOOKS.fetch_add(1, Ordering::Relaxed) + 1;
    if looks % 2048 == 0 {
        let mut g = COUNTS.lock().unwrap();
        if let Some(m) = g.as_mut() {
            let total: u64 = m.values().sum();
            let mut v: Vec<(usize, u64)> = m.iter().map(|(&a, &c)| (a, c)).collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            let top: Vec<String> = v
                .iter()
                .take(12)
                .map(|&(a, c)| {
                    let w = u.window_of(a);
                    let kind = match w {
                        Some(k) if u.is_committed_window(k) => "committed",
                        Some(k) if u.is_view_window(k) => "GPU view",
                        Some(_) => "sparse",
                        None => "outside",
                    };
                    format!("{a:#x} ({kind}{}): {} %", w.map_or(String::new(), |k| format!(" window {k}")), c * 100 / total.max(1))
                })
                .collect();
            crate::xlog_info!("D3D12.X: written pages of the last 2048 looks by 64 MiB piece ({total} pages in {} pieces): {}", v.len(), top.join(", "));
            m.clear();
        }
    }
}

/// `refresh_parts`, then the title's queue waits for UCL's own uploads it has not waited for.
/// `look`: take the pages written since the last look (not with `UCL_LOOK_SKIP`'s skipped ones);
/// `sample`: the look's counters (`memory_report`).
pub(super) unsafe fn refresh_once(
    queue: *mut c_void,
    look: bool,
    mut sample: Option<&mut super::super::sparse::LookSample>,
    tracked_writes: &[(usize, usize)],
    tracked_reads: &[(usize, usize)],
) -> (super::super::sparse::PreparationOutcome, Option<super::super::sparse::TrackedWriteGuard>) {
    let (outcome, tracked_guard) = refresh_parts(queue, look, sample.as_deref_mut(), tracked_writes, tracked_reads);
    if outcome == super::super::sparse::PreparationOutcome::Ready {
        if let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) {
            let t_wait = sample.is_some().then(std::time::Instant::now);
            wait_for_own_uploads(q);
            let _ = super::super::small_tex::wait_zero_copies(q);
            if let (Some(sample), Some(t_wait)) = (sample, t_wait) {
                super::super::sparse::note_look_own_uploads_wait(sample, t_wait.elapsed());
            }
        }
    }
    (outcome, tracked_guard)
}

unsafe fn refresh_parts(
    queue: *mut c_void,
    look: bool,
    mut sample: Option<&mut super::super::sparse::LookSample>,
    tracked_writes: &[(usize, usize)],
    tracked_reads: &[(usize, usize)],
) -> (super::super::sparse::PreparationOutcome, Option<super::super::sparse::TrackedWriteGuard>) {
    // Reclaim GPU-completed upload jobs before inspecting `TEXTURES`: drops retained destination
    // references outside `ON_QUEUE`/`FREE` so textures released by the title while an earlier
    // upload was in flight are forgotten/unshadowed before this pass selects `Due`.
    reclaim_completed_to_free();
    let Some(u) = crate::gpu::uma::get() else { return (super::super::sparse::PreparationOutcome::Ready, None) };
    let sparse = u.has_sparse();
    if !sparse
        && CPU_TEXTURES_LEN.load(Ordering::Relaxed) == 0
        && SHADOWED_REVIVED.load(Ordering::Acquire) == 0
    {
        return (super::super::sparse::PreparationOutcome::Ready, None);
    }
    let t_recheck = std::time::Instant::now();
    recheck_gpu_view_sources();
    retry_failed();
    super::super::file_reads::take_finished();
    let d_recheck = t_recheck.elapsed();
    super::super::submit_cost::recheck(d_recheck);
    let mut page = 0x1000u32;
    let t_ranges = std::time::Instant::now();
    LAST_SUBMIT.store(now_us(), Ordering::Relaxed);
    // (frame before `began`, and both before ranges: memory new after that is not in this look)
    let frame = super::super::present::activity().0;
    let began = now_us();
    let (ranges, call_ranges) = cached_watch_ranges(u, sample.is_some());
    // (also of a submit without a look: memory that is new is walked from now on)
    if hot_looks() {
        start_walk(&ranges);
    }
    let d_ranges = t_ranges.elapsed();
    super::super::submit_cost::ranges(d_ranges);
    if let Some(sample) = sample.as_deref_mut() {
        super::super::sparse::note_look_recheck_ranges(sample, d_recheck + d_ranges);
    }
    let watch_t0 = std::time::Instant::now();
    let mut ahead = 0usize;
    let mut measurement = sample.is_some().then(WatchMeasurement::default);
    let mut scanned_bytes = 0usize;
    let mut scanned_ranges = 0usize;
    let trace_watch = look && measurement.is_some() && watch_phases::enabled();
    let mut phases = None;
    let dirty_len = DIRTY_BUF.with(|dcell| {
        let mut dirty = dcell.borrow_mut();
        dirty.clear();
        // (with a look of its own: what the thread's piece in progress finds is there first)
        let _one = look.then(|| ONE_LOOK.lock().unwrap_or_else(|e| e.into_inner()));
        // (a submit without a look of its own takes these too: they are dirty by UCL's account)
        take_known(&mut dirty);
        {
            let mut found = AHEAD.lock().unwrap();
            ahead = found.len();
            dirty.append(&mut found);
        }
        if !look {
            dirty.sort_unstable();
            dirty.dedup();
            return dirty.len();
        }
        if super::super::write_watch_stats::deep() {
            // (the walk made a block hot since the look before began: written up to a walk pass
            // ago, and only this look takes it)
            let before = last_look().0;
            super::super::write_watch_stats::walk_stale(before != 0 && WALK_FOUND.load(Ordering::Acquire) >= before);
            super::super::sparse::note_look();
        }
        note_look_began(began, frame);
        SCANNED_RUNS_BUF.with(|scell| scell.borrow_mut().clear());
        WATCH_BUF.with(|wcell| {
            let mut buf = wcell.borrow_mut();
            if buf.len() < WATCH_BUF_LEN {
                buf.resize(WATCH_BUF_LEN, std::ptr::null_mut());
            }
            SCANNED_RUNS_BUF.with(|scell| {
                let mut scanned = scell.borrow_mut();
                if hot_looks() {
                    start_look_ahead();
                    let hot_start = trace_watch.then(|| (std::time::Instant::now(), dirty.len()));
                    (scanned_bytes, scanned_ranges) = take_hot(
                        &ranges,
                        &mut buf,
                        &mut dirty,
                        &mut page,
                        measurement.as_mut(),
                        &mut scanned,
                    );
                    let boundary = hot_start.map(|(t, before)| {
                        let hot = watch_phases::Lane::sample(
                            t.elapsed(), measurement.as_ref().unwrap(), scanned_ranges, scanned_bytes,
                            dirty.len() - before, watch_phases::Lane::default(),
                        );
                        (hot, std::time::Instant::now(), dirty.len())
                    });
                    let (cold_bytes, cold_runs) = scan_cold_consumer_reads(
                        u,
                        tracked_reads,
                        &ranges,
                        &mut buf,
                        &mut dirty,
                        &mut page,
                        measurement.as_mut(),
                        &mut scanned,
                    );
                    if let Some((hot, t, before)) = boundary {
                        let cold = watch_phases::Lane::sample(
                            t.elapsed(), measurement.as_ref().unwrap(), cold_runs, cold_bytes,
                            dirty.len() - before, hot,
                        );
                        phases = Some((hot, cold));
                    }
                    scanned_bytes = scanned_bytes.saturating_add(cold_bytes);
                    scanned_ranges = scanned_ranges.saturating_add(cold_runs);
                } else {
                    (scanned_bytes, scanned_ranges) = take_call_ranges(
                        &ranges,
                        &call_ranges,
                        &mut buf,
                        &mut dirty,
                        &mut page,
                        measurement.as_mut(),
                    );
                    scanned.extend_from_slice(&call_ranges);
                }
            });
        });
        dirty.sort_unstable();
        dirty.dedup();
        dirty.len()
    });
    if look {
        super::super::sparse::note_watch(watch_t0.elapsed(), dirty_len);
        if should_note_dirty_regions(super::super::write_watch_stats::deep()) {
            note_dirty_regions(u);
        }
        if write_watch::claim_trace::enabled() {
            DIRTY_BUF.with(|d| write_watch::claim_trace::record(u, &d.borrow(), page as usize, frame));
        }
        if dirty_len > 0 {
            if let Some(k) = (0..u.shader_windows()).find(|&k| u.is_committed_window(k)) {
                let (base, size) = u.window(k);
                DIRTY_BUF.with(|d| {
                    super::super::uma_driver::note_coherent_dirty_pages(k, base, size, &d.borrow());
                });
            }
        }
        DIRTY_BUF.with(|d| super::super::write_watch_stats::look(&d.borrow(), ahead, watch_t0.elapsed(), CLOSED_AGO.with(|c| c.take())));
        if let Some(measurement) = &measurement {
            note_watch_measurement(&call_ranges, measurement);
        }
    }
    if let Some(sample) = sample.as_deref_mut() {
        super::super::sparse::note_watch_sample(
            sample,
            watch_t0.elapsed(),
            dirty_len,
            scanned_bytes,
            scanned_ranges,
        );
    }
    if let Some((hot, cold)) = phases {
        watch_phases::record(frame, watch_t0.elapsed(), tracked_reads.len(), hot, cold);
    }
    if super::super::present::trace_frame() {
        // every 600th look: what the CPU's view of a few textures holds now (does the title's
        // data reach the address at all, and is the texture still kept in step?)
        static LOOKS: AtomicU64 = AtomicU64::new(0);
        if LOOKS.fetch_add(1, Ordering::Relaxed) % 600 == 599 {
            let t = TEXTURES.lock().unwrap();
            // 16 samples of 4 KiB over the whole texture (GFX10 keeps the small levels first,
            // level 0 last)
            let content = |e: &Entry| -> usize {
                let size = e.tex.size() as usize;
                // (a texture read through its pages: where they are kept)
                let pages = if e.paged { page_map(e.va, size, false) } else { None };
                let mut sample = [0u8; 4096];
                (0..16usize)
                    .map(|k| e.src + (size.saturating_sub(4096)) * k / 15)
                    .map(|a| match &pages {
                        Some(m) => {
                            m.copy(a, &mut sample);
                            sample.iter().filter(|&&b| b != 0).count()
                        }
                        None => with_title_bytes(a, 4096, |s| s.iter().filter(|&&b| b != 0).count()),
                    })
                    .sum()
            };
            let (mut with, mut without) = (0, 0);
            let mut shown = 0;
            for e in t.by_res.values().filter(|e| e.cpu_backed) {
                let c = content(e);
                if c > 0 { with += 1 } else { without += 1 }
                if c > 0 && shown < 4 {
                    shown += 1;
                    crate::xlog_info!("frame trace: title texture at {:#x} ({} bytes) has data in memory ({c} of 65536 sampled bytes); GPU-written {}", e.va, e.tex.size(), e.gpu_written);
                }
            }
            crate::xlog_info!("frame trace: title textures: {with} with data in memory, {without} all zero; {dirty_len} dirty pages this look");
        }
    }
    // the title's own memory: what the CPU wrote goes to its video memory first
    let mut tracked_guard = None;
    if let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) {
        let mut sparse_retries = 0usize;
        let (outcome, guard) = DIRTY_BUF.with(|dcell| {
            let dirty = dcell.borrow();
            super::super::bvh_tile_demand::written(&dirty, page as usize);
            let mut outcome = super::super::sparse::PreparationOutcome::RetryRequired;
            let mut guard = None;
            for attempt in 0..3 {
                let (o, g) = super::super::sparse::before_execute_with_writes(q, &dirty, page as usize, sample.as_deref_mut(), tracked_writes);
                outcome = o;
                guard = g;
                if outcome != super::super::sparse::PreparationOutcome::RetryRequired {
                    sparse_retries = attempt;
                    break;
                }
                super::super::real::stop_if_device_removed();
                std::thread::yield_now();
            }
            (outcome, guard)
        });
        if outcome != super::super::sparse::PreparationOutcome::Ready {
            // (`NoMemory` is no stop: the submit begins again)
            if outcome != super::super::sparse::PreparationOutcome::NoMemory {
                super::super::real::REFRESH_ORDER_COUNTERS.record_stop();
                super::super::real::REFRESH_ORDER_COUNTERS.maybe_log("refresh_order", now_us() / 1000 + 1, true);
            }
            // Retain collected dirty pages so a subsequent retry never drops CPU writes whose
            // OS write-watch bits were reset during this look.
            DIRTY_BUF.with(|dcell| {
                let mut dirty = dcell.borrow_mut();
                if !dirty.is_empty() {
                    AHEAD.lock().unwrap().append(&mut dirty);
                }
            });
            return (outcome, None);
        }
        let mut vram_ready = false;
        let mut vram_retries = 0usize;
        for attempt in 0..3 {
            if super::super::vram::before_execute(q) {
                vram_ready = true;
                vram_retries = attempt;
                break;
            }
            super::super::real::stop_if_device_removed();
            std::thread::yield_now();
        }
        if !vram_ready {
            super::super::real::REFRESH_ORDER_COUNTERS.record_stop();
            super::super::real::REFRESH_ORDER_COUNTERS.maybe_log("refresh_order", now_us() / 1000 + 1, true);
            // Preserve collected dirty pages before failing closed so retry work is never dropped
            // and zero native texture upload copies execute while VRAM tile sync is unordered.
            DIRTY_BUF.with(|dcell| {
                let mut dirty = dcell.borrow_mut();
                if !dirty.is_empty() {
                    AHEAD.lock().unwrap().append(&mut dirty);
                }
            });
            super::super::real::disarm_sparse_prepared_for_submit(queue as usize);
            crate::xlog_error!(
                "D3D12.X: refresh_parts aborting on queue {:#x}: VRAM tile mapping sync is unordered or covering queue Wait failed after bounded retries",
                queue as usize,
            );
            return (super::super::sparse::PreparationOutcome::RetryRequired, None);
        }
        super::super::real::REFRESH_ORDER_COUNTERS.record_ok(sparse_retries + vram_retries);
        super::super::real::REFRESH_ORDER_COUNTERS.maybe_log("refresh_order", now_us() / 1000 + 1, false);
        tracked_guard = guard;
    }
    // a write where a page the queue's page mappings show is kept is a write to the GPU-view pages
    // that show it: the textures read through their pages find it by their own range (sparse had
    // the real addresses above)
    let t_mirrors = sample.is_some().then(std::time::Instant::now);
    let dirty_len = if dirty_len > 0 && crate::hle::kernelx::mirrors::any_mapped() {
        DIRTY_BUF.with(|dcell| {
            let mut dirty = dcell.borrow_mut();
            let may_hit_mirror = if !crate::hle::kernelx::mirrors::any_pairs() {
                let place_spans = cached_mirror_place_spans();
                dirty_overlaps_spans(&dirty, page as usize, &place_spans)
            } else {
                let dirty_lo = dirty[0];
                let dirty_hi = dirty[dirty.len() - 1].saturating_add(page as usize);
                crate::hle::kernelx::mirrors::blocks_scoped_barrier(
                    dirty_lo,
                    dirty_hi.saturating_sub(dirty_lo),
                )
            };
            if may_hit_mirror {
                let added_twins = TWINS_BUF.with(|tcell| {
                    let mut twins = tcell.borrow_mut();
                    twins.clear();
                    crate::hle::kernelx::mirrors::views_of_written(&dirty, &mut twins);
                    if twins.is_empty() {
                        false
                    } else {
                        dirty.extend_from_slice(&twins);
                        true
                    }
                });
                if added_twins {
                    dirty.sort_unstable();
                    dirty.dedup();
                }
            }
            dirty.len()
        })
    } else {
        dirty_len
    };
    if let (Some(sample), Some(t_mirrors)) = (sample.as_deref_mut(), t_mirrors) {
        super::super::sparse::note_look_mirrors(sample, t_mirrors.elapsed());
    }
    let recheck_frame = {
        let (p, b) = super::super::present::counters();
        p.max(b)
    };
    let t_stream_recheck = sample.is_some().then(std::time::Instant::now);
    recheck_streamed_unwatched(&ranges, recheck_frame);
    if let (Some(sample), Some(t_sr)) = (sample.as_deref_mut(), t_stream_recheck) {
        super::super::sparse::note_look_recheck_ranges(sample, t_sr.elapsed());
    }
    let has_pending =
        PENDING.load(Ordering::Acquire) != 0 || SHADOWED_REVIVED.load(Ordering::Acquire) != 0;
    if !has_pending {
        let dirty_domains = if dirty_len > 0 {
            let tex_spans = cached_texture_spans();
            let hits_tex = DIRTY_BUF.with(|dcell| {
                dirty_overlaps_spans(&dcell.borrow(), page as usize, &tex_spans)
            });
            if hits_tex { WATCH_DOMAIN_TEXTURE } else { 0 }
        } else {
            0
        };
        if (dirty_domains & WATCH_DOMAIN_TEXTURE) == 0
            && should_skip_texture_selection(dirty_domains, false, !AGAIN.lock().unwrap().is_empty())
        {
            return (super::super::sparse::PreparationOutcome::Ready, tracked_guard);
        }
    }
    // Bounded 120 s stall-hold guard that only engages if this refresh/upload batch runs
    // >= 250 ms; clean frames exit above and short upload passes never pause title Sleep.
    let _refresh_stall_hold = super::super::present::stall_hold_after_250ms();
    let _cost = super::super::texture_cost::whole(super::super::texture_cost::Whole::Submit);
    let target = upload_target(ID3D12CommandQueue::from_raw_borrowed(&queue));
    // textures made since the last submit and those with a written page; a reference each
    // while they are uploaded
    let measure_selection = sample.is_some();
    let (todo, selection_measurement): (Vec<Due>, _) = DIRTY_BUF.with(|dcell| {
        let dirty = dcell.borrow();
        let _table = super::super::texture_cost::part(super::super::texture_cost::Part::Table);
        let wait_started = measure_selection.then(std::time::Instant::now);
        let mut t = super::super::texture_cost::within(super::super::texture_cost::Part::TableWait, || TEXTURES.lock().unwrap());
        let locked_at = wait_started.map(|_| std::time::Instant::now());
        let (mut visited, mut dirty_tests, mut matches, mut retained) = (0usize, 0usize, 0usize, 0usize);
        let waiting = {
            let mut ag = AGAIN.lock().unwrap();
            if ag.is_empty() {
                std::collections::BTreeSet::new()
            } else {
                std::mem::take(&mut *ag)
            }
        };
        let mut later = Vec::new();
        let mut todo = Vec::new();
        NAMES_BUF.with(|ncell| {
            let mut names = ncell.borrow_mut();
            names.clear();
            t.touched_by_into(&dirty, page as usize, &mut names);
            if !t.pending_res.is_empty() {
                names.extend(std::mem::take(&mut t.pending_res));
            }
            if !waiting.is_empty() {
                names.extend(waiting.iter().copied());
            }
            if names.len() > 1 {
                names.sort_unstable();
                names.dedup();
            }
            for &res in names.iter() {
                let Some(e) = t.by_res.get_mut(&res) else { continue };
                if e.unmapped {
                    // Tiles are still unmapped after a deferred budget refusal; clear `pending` now so
                    // the `PENDING == 0` early return stays intact while over budget (`retry_pending_remaps`
                    // re-marks `pending` and re-queues `pending_res` once tiles are mapped again).
                    if e.pending {
                        e.pending = false;
                        PENDING.fetch_sub(1, Ordering::Relaxed);
                    }
                    continue;
                }
                if measure_selection {
                    visited += 1;
                }
                let mut again = texture_upload::Change::None;
                if !waiting.is_empty() && waiting.contains(&res) && e.cpu_backed && !e.gpu_written {
                    let (queue, waited) = target.on(e.device);
                    match texture_upload::take_again(&e.known, queue, waited) {
                        texture_upload::Again::Now(c) => again = c,
                        texture_upload::Again::NotYet => later.push(res),
                        texture_upload::Again::Nothing => {}
                    }
                }
                if measure_selection && e.cpu_backed && !e.pending && !e.gpu_written {
                    dirty_tests += 1;
                }
                // (a GPU-owned texture is never uploaded: `texture_needs_upload`)
                let wanted = texture_needs_upload(
                    e.cpu_backed,
                    e.pending || again != texture_upload::Change::None,
                    e.gpu_written,
                    || {
                        let i = dirty.partition_point(|&p| p + page as usize <= e.src);
                        dirty.get(i).is_some_and(|&p| p < e.src + e.tex.size() as usize)
                    },
                );
                if !wanted {
                    continue;
                }
                if measure_selection {
                    matches += 1;
                }
                let whole = e.pending;
                if e.pending {
                    e.pending = false;
                    PENDING.fetch_sub(1, Ordering::Relaxed);
                }
                let p = res as *mut c_void;
                // (its pages resolved once, for all reads of this upload)
                let pages = if e.paged { super::super::texture_cost::within(super::super::texture_cost::Part::Pages, || page_map(e.va, e.tex.size() as usize, true)) } else { None };
                if let Some(r) = ID3D12Resource::from_raw_borrowed(&p) {
                    let is_fallback = !e.placed && e.committed_reason.fallback_log_slot().is_some();
                    let due_device = e.device;
                    let due_src = e.src;
                    let due_tex = Arc::clone(&e.tex);
                    let due_states = e.states.clone();
                    let due_known = Arc::clone(&e.known);
                    let due_target = e.target;
                    let due_generation = e.generation;
                    let fallback_upload_diag = is_fallback.then(|| {
                        !t.fallback_uploads.get(&res).is_some_and(|st| st.generation == due_generation && st.uploaded_nonzero)
                    });
                    todo.push(Due {
                        res: r.clone(),
                        device: due_device,
                        src: due_src,
                        tex: due_tex,
                        states: due_states,
                        known: due_known,
                        whole,
                        again,
                        target: due_target,
                        pages,
                        generation: due_generation,
                        fallback_upload_diag,
                    });
                    if measure_selection {
                        retained += 1;
                    }
                }
            }
            names.clear();
            if names.capacity() > 65536 {
                names.shrink_to(4096);
            }
        });
        if !t.revived_shadowed_res.is_empty() {
            let revived_shadowed = std::mem::take(&mut t.revived_shadowed_res);
            SHADOWED_REVIVED.store(0, Ordering::Release);
            for res in revived_shadowed {
                let Some((va, end, placed, eligible)) = t.shadowed.get(&res).map(|e| {
                    (
                        e.va,
                        e.va.saturating_add(e.tex.size() as usize),
                        e.placed,
                        e.cpu_backed && !e.gpu_written && !e.unmapped && e.revived_while_shadowed,
                    )
                }) else {
                    continue;
                };
                if !eligible || t.shares_tiles_with_active(res, va, end, placed) {
                    if let Some(e) = t.shadowed.get_mut(&res) {
                        e.revived_while_shadowed = false;
                    }
                    continue;
                }
                let Some(e) = t.shadowed.get_mut(&res) else { continue };
                e.pending = false;
                let p = res as *mut c_void;
                let pages = if e.paged {
                    super::super::texture_cost::within(super::super::texture_cost::Part::Pages, || {
                        page_map(e.va, e.tex.size() as usize, true)
                    })
                } else {
                    None
                };
                if let Some(r) = ID3D12Resource::from_raw_borrowed(&p) {
                    todo.push(Due {
                        res: r.clone(),
                        device: e.device,
                        src: e.src,
                        tex: Arc::clone(&e.tex),
                        states: e.states.clone(),
                        known: Arc::clone(&e.known),
                        whole: true,
                        again: texture_upload::Change::None,
                        target: e.target,
                        pages,
                        generation: e.generation,
                        fallback_upload_diag: None,
                    });
                    if measure_selection {
                        retained += 1;
                    }
                }
            }
        }
        if !later.is_empty() {
            AGAIN.lock().unwrap().extend(later);
        }
        drop(t);
        let finished_at = locked_at.map(|_| std::time::Instant::now());
        let measurement = wait_started.zip(locked_at).zip(finished_at).map(|((started, locked), finished)| {
            (locked.duration_since(started), finished.duration_since(locked), visited, dirty_tests, matches, retained)
        });
        (todo, measurement)
    });
    if let (Some(sample), Some((wait, hold, visited, dirty_tests, matches, retained))) = (sample.as_deref_mut(), selection_measurement) {
        super::super::sparse::note_texture_selection(sample, wait, hold, visited, dirty_tests, matches, retained);
    }
    if !todo.is_empty() {
        let t_tex = std::time::Instant::now();
        super::super::texture_cost::within(super::super::texture_cost::Part::Samples, || seed_stream_recheck(&todo, &ranges, recheck_frame));
        let t_upload = std::time::Instant::now();
        DIRTY_BUF.with(|dcell| {
            SCANNED_RUNS_BUF.with(|scell| {
                upload_all_with_scanned(
                    todo,
                    &dcell.borrow(),
                    page as usize,
                    ID3D12CommandQueue::from_raw_borrowed(&queue),
                    look,
                    &scell.borrow(),
                );
            });
        });
        super::super::submit_cost::textures(t_upload.elapsed());
        if let Some(sample) = sample.as_deref_mut() {
            super::super::sparse::note_look_texture_upload(sample, t_tex.elapsed());
        }
    }
    (super::super::sparse::PreparationOutcome::Ready, tracked_guard)
}

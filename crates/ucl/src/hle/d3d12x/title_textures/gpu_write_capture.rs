//! GPU writes and transitions of a submission, captured and applied in submission order.
use super::*;

/// Prepare a recorded GPU write and capture the current registration generation. Lazy level
/// mappings must exist before submission; provenance itself is published only after submission.
pub(in crate::hle::d3d12x) fn capture_gpu_write(res: usize, subresource: u32) -> Option<GpuWrite> {
    capture_gpu_write_with_whole(res, subresource, false)
}

pub(in crate::hle::d3d12x) fn capture_gpu_write_with_whole(
    res: usize,
    subresource: u32,
    overwrites_whole: bool,
) -> Option<GpuWrite> {
    let level_pages = super::super::vram::level_pages();
    if level_pages {
        // (a texture whose levels get their pages one by one: all of them before the GPU's write)
        let p = res as *mut c_void;
        unsafe {
            if let Some(r) = ID3D12Resource::from_raw_borrowed(&p) {
                super::super::vram::map_levels(r, None);
            }
        }
    }
    let mut t = TEXTURES.lock().unwrap();
    if let Some(e) = t.by_res.get(&res) {
        return Some(GpuWrite { res, generation: e.generation, subresource, level_pages_only: false, overwrites_whole });
    }
    if let Some(e) = t.shadowed.get(&res) {
        let generation = e.generation;
        t.note_shadowed_write_dropped(res);
        // Under `vram::level_pages()` or when `OWED_INIT` is still pending (even with level pages
        // off on PC, `rev#4207` #9), submission still needs the write so owed debt is flushed and
        // cleared accurately without recording a `GpuWriter` for coherent CPU readback.
        if level_pages || super::super::vram::has_owed_init(res) {
            return Some(GpuWrite { res, generation, subresource, level_pages_only: true, overwrites_whole });
        }
    }
    None
}

/// Publish writes from command-list segments that the native submission gate accepted. On the
/// console their memory now belongs to the GPU result, so its stale CPU view is not uploaded.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn publish_gpu_writes(queue: WriterQueueId, writes: &[GpuWrite]) {
    publish_submission_effects(Some(queue), writes, &[]);
}

/// Atomically publish a submitted chunk's GPU writers and ordered state transitions.
pub(in crate::hle::d3d12x) fn publish_submission_effects(queue: Option<WriterQueueId>, writes: &[GpuWrite], transitions: &[Transition]) {
    if writes.is_empty() && transitions.is_empty() {
        return;
    }
    let mut newly_written = Vec::new();
    let mut cleared_owed_all: Vec<(usize, bool)> = Vec::new();
    let mut cleared_owed_subs: Vec<(usize, u32, bool)> = Vec::new();
    let mut first_submit_stats: std::collections::BTreeMap<usize, (bool, std::collections::BTreeSet<u32>)> =
        std::collections::BTreeMap::new();
    {
        let mut t = TEXTURES.lock().unwrap();
        // (the stamp is for the queue's page mappings: with them off, a publish takes no call count)
        let call = crate::hle::kernelx::mirrors::page_mappings().then(crate::hle::kernelx::mirrors::calls);
        if let Some(queue) = queue {
            let level_pages = super::super::vram::level_pages();
            for &write in writes {
                // `rev#4207` #2 & #11: match generation BEFORE updating first-submit stats or
                // clearing debt; once a write has been submitted, EVERY written subresource leaves
                // OWED_INIT (paid or not) so later partial writes never overwrite GPU data.
                let gen_matches = t.by_res.get(&write.res).is_some_and(|e| e.generation == write.generation)
                    || t.shadowed.get(&write.res).is_some_and(|e| e.generation == write.generation);
                if gen_matches {
                    let fs = first_submit_stats.entry(write.res).or_default();
                    if write.subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
                        fs.0 = true;
                        cleared_owed_all.push((write.res, write.overwrites_whole));
                    } else {
                        fs.1.insert(write.subresource);
                        cleared_owed_subs.push((write.res, write.subresource, write.overwrites_whole));
                    }
                }
                if write.level_pages_only {
                    if t.get_mut(write.res).is_some_and(|e| e.generation == write.generation) {
                        t.note_entry_written(write.res, write.generation);
                        newly_written.push(write.res);
                    }
                    continue;
                }
                let Some(e) = t.by_res.get_mut(&write.res).filter(|e| e.generation == write.generation) else {
                    if t.shadowed.get(&write.res).is_some_and(|e| e.generation == write.generation) {
                        t.note_shadowed_write_dropped(write.res);
                        if level_pages {
                            newly_written.push(write.res);
                        }
                    }
                    continue;
                };
                let n = subresource_count(&e.tex);
                if write.subresource != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES && !(n <= 1 && write.subresource == 0) && write.subresource as usize >= n {
                    continue;
                }
                let epoch = NEXT_GPU_EPOCH.fetch_add(1, Ordering::Relaxed) + 1;
                let writer = GpuWriter { epoch, queue };
                apply_gpu_writer(&mut e.gpu_writers, n, write.subresource, writer);
                if let Some(call) = call {
                    // (`Entry::written_call`: a mapping changed by a later call is newer than this write)
                    e.written_call = call;
                }
                if !e.gpu_written {
                    e.gpu_written = true;
                    EXACT_TEX_GEN.fetch_add(1, Ordering::Release);
                    GPU_WRITTEN.fetch_add(1, Ordering::Relaxed);
                    texture_upload::gpu_writes(&e.known);
                    newly_written.push(write.res);
                }
                t.note_entry_written(write.res, write.generation);
            }
        }
        for &transition in transitions {
            let Some(e) = t.get_mut(transition.res).filter(|e| e.generation == transition.generation) else { continue };
            let n = subresource_count(&e.tex);
            if transition.subresource != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES
                && !(n <= 1 && transition.subresource == 0)
                && transition.subresource as usize >= n
            {
                continue;
            }
            apply_transition(&mut e.states, n, transition.subresource, transition.after);
        }
    }
    for (res, (written_all, subs)) in first_submit_stats {
        super::super::vram::note_gpu_write_first_submit(res, written_all, subs.len());
    }
    for (res, overwrites_whole) in cleared_owed_all {
        super::super::vram::clear_owed_all_for_submitted_write(res, overwrites_whole);
    }
    for (res, sub, overwrites_whole) in cleared_owed_subs {
        super::super::vram::clear_owed_subresources_for_submitted_write(res, &[sub], overwrites_whole);
    }
    if !newly_written.is_empty() {
        // (a later write finds pages under all levels: `vram::unmap_levels` leaves them from here on)
        newly_written.iter().for_each(|&res| super::super::vram::levels_written(res));
        let mut recheck = STREAM_RECHECK.lock().unwrap();
        for res in newly_written {
            recheck.remove(&res);
        }
    }
}

static GPU_WRITTEN: AtomicU64 = AtomicU64::new(0);
static NEXT_GPU_EPOCH: AtomicU64 = AtomicU64::new(0);

/// The textures kept in step whose memory `[va, va + len)` overlaps (PC texture, its address).
pub fn overlapping(va: usize, len: usize) -> Vec<(usize, usize)> {
    TEXTURES.lock().unwrap().overlapping(va, len)
}

/// A GPU-owned placement (render target / depth / UAV) now occupies `[va, va + len)`: retire
/// superseded sampled textures there so CPU dirty scans do not upload over the shared tiles and
/// any unshared extra tiles return to the pool.
pub(in crate::hle::d3d12x) unsafe fn retire_overlapping(va: usize, len: usize) {
    if !any() || len == 0 {
        return;
    }
    let src = mirror_source(va);
    let gpu_aliases: Vec<usize> = crate::hle::kernelx::mirrors::gpu_views_of(va)
        .into_iter()
        .filter(|&g| g != va && mirror_source(g) == va)
        .collect();
    let (retired, to_unmap) = {
        let mut t = TEXTURES.lock().unwrap();
        let (mut delta, mut retired, mut unmap_ptrs) = t.retire_range(va, va.saturating_add(len));
        if src != va {
            let (d2, r2, u2) = t.retire_range(src, src.saturating_add(len));
            delta += d2;
            retired += r2;
            unmap_ptrs.extend(u2);
        }
        for g in gpu_aliases {
            let (d3, r3, u3) = t.retire_range(g, g.saturating_add(len));
            delta += d3;
            retired += r3;
            unmap_ptrs.extend(u3);
        }
        adjust_pending(delta);
        update_lengths(&t);
        (retired, clone_resources(&unmap_ptrs))
    };
    for r in &to_unmap {
        super::super::vram::unmap_superseded(r);
    }
    if retired > 0 {
        TEXTURES_GEN.fetch_add(1, Ordering::Release);
    }
}

/// Dedicated leaf lock serializing `retry_pending_remaps` COM `AddRef`s against final
/// `res_release` (same unconditional lifetime-gate pattern as `vram::TRACKED_SRV_LIFETIMES`).
/// Maps `res -> generation` for active placed textures awaiting a deferred `UCL_LOCAL_BUDGET`
/// remap. Never nested with `TEXTURES`, `PAGES`, `STATE`, or COM `Release`.
static PENDING_REMAPS: Mutex<BTreeMap<usize, u64>> = Mutex::new(BTreeMap::new());

pub(in crate::hle::d3d12x) struct PendingRemapLifetimeGuard(
    std::sync::MutexGuard<'static, BTreeMap<usize, u64>>,
);

/// Maximum console texture byte size eligible for small-texture retry on `ucl-local-reclaim`
/// passes whenever free tiles already sit in `TilePool` (256 KiB = 4 tiles).
/// Covers small UI glyph atlases, icons, and 1D/2D LUTs that otherwise stay unmapped indefinitely
/// when local VRAM hovers above `UCL_LOCAL_BUDGET` even though `TilePool` has free tiles.
pub(super) const SMALL_LEVEL_RETRY_MAX_BYTES: usize = 256 << 10;

/// Maximum incremental tile count (`64 * 64 KiB = 4 MiB`) eligible for free-tile promotion of a
/// large (`> 256 KiB`) partial-mip texture (`!unmapped_coarse`) whose next-finer unmapped mip
/// group (`coarsest_tiles`) fits in cooled/free `TilePool` tiles while local VRAM hovers near or
/// above `UCL_LOCAL_BUDGET`.
pub(super) const PARTIAL_LEVEL_RETRY_MAX_FREE_TILES: usize = 64;

/// Maximum refused level-paged textures drained per retry wave so a budget-open edge never floods
/// the next frame's upload round with hundreds of simultaneous refusals or stalls.
pub(super) const LEVEL_RETRY_MAX_PER_WAVE: usize = 32;

/// Maximum total tile footprint (512 * 64 KiB = 32 MiB) drained per full budget-open retry wave
/// (always admitting at least one highest-priority entry so arbitrarily large textures still retry).
pub(super) const LEVEL_RETRY_MAX_TILES_PER_WAVE: usize = 512;

/// Entry in `PENDING_LEVEL_RETRIES`: resource registration generation, small-retry eligibility,
/// coarsest-unmapped priority (`finest_mapped_mip() == None`, solid black until coarse mips map),
/// total tile count (`ceil(size_bytes / 64 KiB)`, min 1), actual tile count of the coarsest
/// refused/skipped mip group needed to make forward progress (for `unmapped_coarse`, to recover
/// past `finest_mapped_mip() == None`; for large partial-mip entries, to promote the next-finer
/// unmapped mip group incrementally on free pool tiles), and monotonic insertion sequence for FIFO drain.
#[derive(Clone, Copy)]
struct PendingLevelRetry {
    generation: u64,
    small: bool,
    unmapped_coarse: bool,
    tiles: usize,
    coarsest_tiles: usize,
    seq: u64,
}

impl PendingLevelRetry {
    /// Exact minimum free-tile count needed to make forward progress under `free_tile_only = true`,
    /// or `None` if this entry waits for a full budget-open edge.
    fn free_tile_cost(&self) -> Option<usize> {
        if self.unmapped_coarse {
            Some(self.coarsest_tiles.max(1))
        } else if self.small {
            Some(self.tiles.max(1))
        } else if self.coarsest_tiles > 0 && self.coarsest_tiles <= PARTIAL_LEVEL_RETRY_MAX_FREE_TILES {
            Some(self.coarsest_tiles)
        } else {
            None
        }
    }
}

/// Leaf lock storing pending refused level-paged textures whose `vram::map_levels_checked` call
/// had one or more requested non-trimmed level groups refused by `UCL_LOCAL_BUDGET`. Never nested
/// with `TEXTURES`, `PAGES`, or `PENDING_REMAPS`, and never upgrades raw pointers to COM interfaces
/// — retry paths validate generations under `TEXTURES` via `requeue_generations`.
static PENDING_LEVEL_RETRIES: Mutex<BTreeMap<usize, PendingLevelRetry>> = Mutex::new(BTreeMap::new());
/// Minimum `free_tile_cost()` across currently queued `unmapped_coarse` / `small` entries
/// (`usize::MAX` when none are queued), letting `retry_small_pending_level_retries` short-circuit
/// lock-free when `free_tiles` cannot satisfy any pending entry.
static PENDING_FREE_TILE_MIN_COST: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);
static LEVEL_RETRY_SEQ: AtomicU64 = AtomicU64::new(0);
static LEVEL_RETRY_QUEUED: AtomicU64 = AtomicU64::new(0);
static LEVEL_RETRY_REQUEUED: AtomicU64 = AtomicU64::new(0);
static SMALL_LEVEL_RETRY_REQUEUED: AtomicU64 = AtomicU64::new(0);
static PENDING_UNMAPPED_LEVELS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Queue depth, including entries without a single resident mip. These are
/// gauges, unlike the cumulative numbers of refusal and retry events.
pub(in crate::hle::d3d12x) fn level_retry_depth() -> (usize, usize) {
    let pending = PENDING_LEVEL_RETRIES_LEN.load(Ordering::Acquire);
    (pending, PENDING_UNMAPPED_LEVELS.load(Ordering::Acquire).min(pending))
}

fn sync_pending_level_retry_lens(pl: &BTreeMap<usize, PendingLevelRetry>) {
    let mut priority_count = 0usize;
    let mut unmapped = 0usize;
    let mut min_cost = usize::MAX;
    for e in pl.values() {
        unmapped += e.unmapped_coarse as usize;
        if let Some(cost) = e.free_tile_cost() {
            priority_count += 1;
            min_cost = min_cost.min(cost);
        }
    }
    PENDING_UNMAPPED_LEVELS.store(unmapped, Ordering::Release);
    PENDING_FREE_TILE_MIN_COST.store(min_cost, Ordering::SeqCst);
    PENDING_SMALL_LEVEL_RETRIES_LEN.store(priority_count, Ordering::SeqCst);
    PENDING_LEVEL_RETRIES_LEN.store(pl.len(), Ordering::SeqCst);
}

/// Fast atomic check for whether any small (`<= 256 KiB`) or coarsest-unmapped (`finest_mapped_mip() == None`)
/// refused level-paged texture awaits free-tile retry.
pub(in crate::hle::d3d12x) fn has_small_pending_level_retries() -> bool {
    PENDING_SMALL_LEVEL_RETRIES_LEN.load(Ordering::Acquire) != 0
}

/// Lock-free check whether at least one queued `unmapped_coarse` or small (`<= 256 KiB`) refused
/// level-paged texture actually fits within `free_tiles` existing free pool tiles.
pub(super) fn has_small_pending_level_retries_fitting(free_tiles: usize) -> bool {
    free_tiles > 0
        && PENDING_SMALL_LEVEL_RETRIES_LEN.load(Ordering::Acquire) != 0
        && PENDING_FREE_TILE_MIN_COST.load(Ordering::Acquire) <= free_tiles
}

pub(super) fn level_pages_retry_on(val: Option<&str>) -> bool {
    match val.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        _ => true,
    }
}

#[cfg(test)]
thread_local! {
    static TEST_LEVEL_PAGES_RETRY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestLevelPagesRetryGuard(Option<bool>);

#[cfg(test)]
impl TestLevelPagesRetryGuard {
    pub(in crate::hle::d3d12x) fn set(on: bool) -> Self {
        Self(TEST_LEVEL_PAGES_RETRY.with(|c| c.replace(Some(on))))
    }

    pub(in crate::hle::d3d12x) fn enable() -> Self {
        Self::set(true)
    }

    pub(in crate::hle::d3d12x) fn disable() -> Self {
        Self::set(false)
    }
}

#[cfg(test)]
impl Drop for TestLevelPagesRetryGuard {
    fn drop(&mut self) {
        TEST_LEVEL_PAGES_RETRY.with(|c| c.set(self.0));
    }
}

/// Whether `level_pages` textures whose `vram::map_levels_checked` hits `BindOutcome::RefusedBudget`
/// are queued for bounded prioritized retry on `ucl-local-reclaim` open edges and free-tile passes
/// (`UCL_LEVEL_PAGES_RETRY`, default ON; set `=0`/`false`/`off` to opt out).
pub(super) fn level_pages_retry_enabled() -> bool {
    #[cfg(test)]
    if let Some(overridden) = TEST_LEVEL_PAGES_RETRY.with(|c| c.get()) {
        return overridden;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = level_pages_retry_on(std::env::var("UCL_LEVEL_PAGES_RETRY").ok().as_deref());
        if !on {
            crate::xlog_info!("D3D12.X: UCL_LEVEL_PAGES_RETRY=0 - refused level-pages retry disabled");
        }
        on
    })
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn level_retry_counts_for_test() -> (u64, u64) {
    (
        LEVEL_RETRY_QUEUED.load(Ordering::Relaxed),
        LEVEL_RETRY_REQUEUED.load(Ordering::Relaxed),
    )
}

/// Record a `level_pages` texture whose `map_levels_checked` hit `BindOutcome::RefusedBudget` so
/// the next `ucl-local-reclaim` budget-open edge (or any reclaim/poll pass with free pool tiles
/// for coarsest-unmapped `unmapped_coarse` or small `<= 256 KiB` textures) re-queues it for upload
/// instead of leaving those levels permanently unmapped (zeros). Dekker-paired with
/// `RECLAIM_OPEN_EPOCH` (`epoch_before` captured before `map_levels_checked`). No-op when
/// `UCL_LEVEL_PAGES_RETRY` is off.
pub(super) fn note_level_map_refused_with_priority(
    res: usize,
    generation: u64,
    size_bytes: usize,
    epoch_before: u64,
    unmapped_coarse: bool,
    coarsest_tiles: usize,
) {
    if !level_pages_retry_enabled() {
        return;
    }
    let small = size_bytes <= SMALL_LEVEL_RETRY_MAX_BYTES;
    let tiles = size_bytes.div_ceil(64 << 10).max(1);
    let coarsest_tiles = if unmapped_coarse {
        if coarsest_tiles > 0 { coarsest_tiles } else { tiles }
    } else {
        coarsest_tiles
    };
    let seq = LEVEL_RETRY_SEQ.fetch_add(1, Ordering::Relaxed);
    {
        let mut pl = PENDING_LEVEL_RETRIES.lock().unwrap();
        let next = PendingLevelRetry { generation, small, unmapped_coarse, tiles, coarsest_tiles, seq };
        let old = insert_level_retry(&mut pl, res, next);
        if let Some(prev) = old {
            if prev.unmapped_coarse != unmapped_coarse || prev.free_tile_cost() != next.free_tile_cost() {
                sync_pending_level_retry_lens(&pl);
            }
        } else {
            // No old minimum was removed. Avoid a full scan for each refusal
            // during a streaming burst. Writers are serialized by the map lock.
            if unmapped_coarse {
                PENDING_UNMAPPED_LEVELS.fetch_add(1, Ordering::Release);
            }
            if let Some(cost) = next.free_tile_cost() {
                PENDING_FREE_TILE_MIN_COST.fetch_min(cost, Ordering::SeqCst);
                PENDING_SMALL_LEVEL_RETRIES_LEN.fetch_add(1, Ordering::SeqCst);
            }
            PENDING_LEVEL_RETRIES_LEN.store(pl.len(), Ordering::SeqCst);
        }
    }
    LEVEL_RETRY_QUEUED.fetch_add(1, Ordering::Relaxed);
    if super::super::vram::local_budget_reclaim_open_epoch() != epoch_before {
        retry_pending_level_retries();
    }
}

/// A texture touched repeatedly under pressure must not move to the back
/// of its priority tier on every refusal. Keep the latest mapping cost.
fn insert_level_retry(
    pl: &mut BTreeMap<usize, PendingLevelRetry>,
    res: usize,
    mut next: PendingLevelRetry,
) -> Option<PendingLevelRetry> {
    if let Some(prev) = pl.get(&res).filter(|e| e.generation == next.generation) {
        next.seq = next.seq.min(prev.seq);
    }
    pl.insert(res, next)
}

#[cfg(test)]
pub(super) fn note_level_map_refused(res: usize, generation: u64, size_bytes: usize, epoch_before: u64) {
    note_level_map_refused_with_priority(res, generation, size_bytes, epoch_before, false, 0);
}

/// Drain a bounded, prioritized wave from `pl` without touching `TEXTURES`:
/// - When `free_tile_only` is `false` (budget-open edge): orders `unmapped_coarse` (solid black,
///   `finest_mapped_mip() == None`) first, then `small` (`<= 256 KiB`), then large partial-mip
///   refinements, FIFO within each tier; stops at `max_entries` or `tile_budget` (always admitting
///   at least one entry so oversized textures still make forward progress).
/// - When `free_tile_only` is `true` (over-budget free-tile recovery): considers only
///   `unmapped_coarse` (charged its exact `coarsest_tiles` count so multi-tile whole/1-mip
///   textures never spin-loop on too-few free tiles) and `small` textures, skipping oversized
///   entries without head-of-line blocking smaller ones that fit within `tile_budget`.
fn drain_level_retry_wave(
    pl: &mut BTreeMap<usize, PendingLevelRetry>,
    max_entries: usize,
    tile_budget: usize,
    free_tile_only: bool,
) -> Vec<(usize, u64)> {
    if pl.is_empty() || max_entries == 0 || (free_tile_only && tile_budget == 0) {
        return Vec::new();
    }
    let mut candidates: Vec<(bool, bool, u64, usize, u64, usize)> = pl
        .iter()
        .filter_map(|(&r, e)| {
            let cost = if free_tile_only {
                e.free_tile_cost()?
            } else {
                e.tiles.max(1)
            };
            Some((!e.unmapped_coarse, !e.small, e.seq, r, e.generation, cost))
        })
        .collect();
    candidates.sort_unstable_by_key(|&(not_coarse, not_small, seq, ..)| (not_coarse, not_small, seq));
    let mut used_tiles = 0usize;
    let mut drained = Vec::new();
    for (_, _, _, r, g, cost) in candidates {
        if drained.len() >= max_entries {
            break;
        }
        let exceeds = used_tiles.saturating_add(cost) > tile_budget;
        if free_tile_only && exceeds {
            if used_tiles == tile_budget {
                break;
            }
            // Keep oversized entry (with its original `seq`) queued for a later wave so it
            // cannot head-of-line block smaller entries that fit in remaining free tiles.
            continue;
        }
        if exceeds && !drained.is_empty() {
            break;
        }
        used_tiles = used_tiles.saturating_add(cost);
        pl.remove(&r);
        drained.push((r, g));
    }
    drained
}

/// Re-queue a bounded, prioritized wave of live CPU-backed `level_pages` textures whose earlier
/// `map_levels_checked` was refused by `UCL_LOCAL_BUDGET` (coarsest-unmapped `finest_mapped_mip()
/// == None` first, then small textures, then large partial-mip refinements). Remaining entries stay
/// queued so `ucl-local-reclaim`'s poll loop drains subsequent waves only while budget stays open.
/// Called on `ucl-local-reclaim`'s `retry_pages` open edge (holding zero UCL locks); never nests
/// `PENDING_LEVEL_RETRIES` and `TEXTURES`.
pub(super) fn retry_pending_level_retries() {
    if PENDING_LEVEL_RETRIES_LEN.load(Ordering::SeqCst) == 0 {
        return;
    }
    let due: Vec<(usize, u64)> = {
        let mut pl = PENDING_LEVEL_RETRIES.lock().unwrap();
        if pl.is_empty() {
            sync_pending_level_retry_lens(&pl);
            return;
        }
        let drained = drain_level_retry_wave(&mut pl, LEVEL_RETRY_MAX_PER_WAVE, LEVEL_RETRY_MAX_TILES_PER_WAVE, false);
        sync_pending_level_retry_lens(&pl);
        drained
    };
    if due.is_empty() {
        return;
    }
    let added = requeue_generations(&mut TEXTURES.lock().unwrap(), &due);
    if !added.is_empty() {
        let n = added.len();
        PENDING.fetch_add(n, Ordering::Relaxed);
        let prev = LEVEL_RETRY_REQUEUED.fetch_add(n as u64, Ordering::Relaxed);
        let total = prev + n as u64;
        if prev == 0 || total <= 8 || prev.ilog2() != total.ilog2() {
            let queued = LEVEL_RETRY_QUEUED.load(Ordering::Relaxed);
            crate::xlog_info!(
                "D3D12.X: level pages retry: requeued {n} textures ({total} total requeued, {queued} refusals queued)"
            );
        }
    }
}

/// Re-queue coarsest-unmapped (`finest_mapped_mip() == None`) and small (`<= 256 KiB`) live
/// CPU-backed `level_pages` textures in priority + oldest-first order until their estimated tile
/// needs reach `tile_budget` (and at most `LEVEL_RETRY_MAX_PER_WAVE` entries), without waiting for
/// local VRAM usage to drop below `UCL_LOCAL_BUDGET`. Remaining entries and all large partial-mip
/// textures stay queued until free tiles or a full `reclaim-open` edge arrives. Never nests
/// `PENDING_LEVEL_RETRIES` and `TEXTURES`.
pub(in crate::hle::d3d12x) fn retry_small_pending_level_retries(tile_budget: usize) -> usize {
    if !has_small_pending_level_retries_fitting(tile_budget) {
        return 0;
    }
    let due: Vec<(usize, u64)> = {
        let mut pl = PENDING_LEVEL_RETRIES.lock().unwrap();
        let drained = drain_level_retry_wave(&mut pl, LEVEL_RETRY_MAX_PER_WAVE, tile_budget, true);
        sync_pending_level_retry_lens(&pl);
        drained
    };
    if due.is_empty() {
        return 0;
    }
    let added = requeue_generations(&mut TEXTURES.lock().unwrap(), &due);
    if !added.is_empty() {
        let n = added.len();
        PENDING.fetch_add(n, Ordering::Relaxed);
        let prev_small = SMALL_LEVEL_RETRY_REQUEUED.fetch_add(n as u64, Ordering::Relaxed);
        let prev = LEVEL_RETRY_REQUEUED.fetch_add(n as u64, Ordering::Relaxed);
        let total = prev + n as u64;
        let small_total = prev_small + n as u64;
        if prev_small == 0 || small_total <= 8 || prev_small.ilog2() != small_total.ilog2() {
            let queued = LEVEL_RETRY_QUEUED.load(Ordering::Relaxed);
            crate::xlog_info!(
                "D3D12.X: level pages retry: requeued {n} priority/small textures ({small_total} priority / {total} total requeued, {queued} refusals queued)"
            );
        }
    }
    added.len()
}

fn prune_stale_pending_level_retries() {
    if PENDING_LEVEL_RETRIES_LEN.load(Ordering::Acquire) == 0 {
        return;
    }
    let snap: Vec<(usize, u64)> = {
        let pl = PENDING_LEVEL_RETRIES.lock().unwrap();
        pl.iter().map(|(&r, e)| (r, e.generation)).collect()
    };
    if snap.is_empty() {
        return;
    }
    let stale: Vec<(usize, u64)> = {
        let t = TEXTURES.lock().unwrap();
        snap.into_iter()
            .filter(|&(raw, gen)| {
                !t.by_res.get(&raw).is_some_and(|e| e.generation == gen && e.cpu_backed && !e.gpu_written)
            })
            .collect()
    };
    if stale.is_empty() {
        return;
    }
    let mut pl = PENDING_LEVEL_RETRIES.lock().unwrap();
    let mut removed = false;
    for (raw, gen) in stale {
        if pl.get(&raw).map(|e| e.generation) == Some(gen) {
            pl.remove(&raw);
            removed = true;
        }
    }
    if removed {
        sync_pending_level_retry_lens(&pl);
    }
}

/// Whether any uncovered sampled texture or refused lazy-level texture currently awaits a
/// deferred budget remap/retry.
pub(in crate::hle::d3d12x) fn has_pending_remaps() -> bool {
    PENDING_REMAPS_LEN.load(Ordering::Acquire) != 0
        || PENDING_LEVEL_RETRIES_LEN.load(Ordering::Acquire) != 0
}

/// Serialize final `res_release` (including racing `!last && n == 0` releases) against
/// `PENDING_REMAPS` insertions and `retry_pending_remaps` COM `AddRef`s. Zero cost when
/// `UCL_LOCAL_BUDGET` is inactive.
pub(in crate::hle::d3d12x) fn lock_pending_remap_lifetime() -> Option<PendingRemapLifetimeGuard> {
    super::super::vram::local_budget_any_active()
        .then(|| PendingRemapLifetimeGuard(PENDING_REMAPS.lock().unwrap()))
}

/// Remove `res` from `PENDING_REMAPS` while `res_release` holds the lifetime guard at logical zero.
pub(in crate::hle::d3d12x) fn forget_pending_remap_locked(
    res: usize,
    guard: Option<&mut PendingRemapLifetimeGuard>,
) {
    if let Some(g) = guard {
        if g.0.remove(&res).is_some() {
            PENDING_REMAPS_LEN.store(g.0.len(), Ordering::SeqCst);
        }
    }
}

/// Insert pending remap entries into `PENDING_REMAPS` while the caller still holds strong COM
/// handles, then validate each `(raw, pgen)` under `TEXTURES` (never nesting the two locks) and
/// remove any that a concurrent `forget()`/`retire_overlapping()`/`insert()` already invalidated
/// in `TEXTURES`. Paired with `forget()` removing from `TEXTURES` BEFORE removing from
/// `PENDING_REMAPS`, this guarantees a `late_release`-held texture can never remain in
/// `PENDING_REMAPS` after `forget()`.
pub(super) fn queue_pending_remaps_and_validate(entries: &[(usize, u64)]) {
    if entries.is_empty() {
        return;
    }
    {
        let mut pm = PENDING_REMAPS.lock().unwrap();
        for &(raw, pgen) in entries {
            pm.insert(raw, pgen);
        }
        PENDING_REMAPS_LEN.store(pm.len(), Ordering::SeqCst);
    }
    let gone: Vec<(usize, u64)> = {
        let t = TEXTURES.lock().unwrap();
        entries
            .iter()
            .copied()
            .filter(|&(raw, pgen)| !t.is_active_pending_remap(raw, pgen))
            .collect()
    };
    if !gone.is_empty() {
        let mut pm = PENDING_REMAPS.lock().unwrap();
        let mut removed = false;
        for (raw, pgen) in gone {
            if pm.get(&raw).copied() == Some(pgen) {
                pm.remove(&raw);
                removed = true;
            }
        }
        if removed {
            PENDING_REMAPS_LEN.store(pm.len(), Ordering::SeqCst);
        }
    }
}

/// Drop only the `(res, pending_remap_gen)` entries invalidated by retirement, overwrite, or
/// shadowing since the last poll, without taking an O(pending) snapshot of `PENDING_REMAPS`.
/// Fast atomic no-op (zero locks) when no pending-remap entry became stale; never nests
/// `TEXTURES` and `PENDING_REMAPS`.
pub(in crate::hle::d3d12x) fn prune_stale_pending_remaps() {
    prune_stale_pending_level_retries();
    if STALE_PENDING_REMAPS_LEN.load(Ordering::Acquire) == 0 {
        return;
    }
    let stale: Vec<(usize, u64)> = {
        let mut t = TEXTURES.lock().unwrap();
        let drained = std::mem::take(&mut t.stale_pending_remaps);
        STALE_PENDING_REMAPS_LEN.store(0, Ordering::SeqCst);
        drained
    };
    if stale.is_empty() || PENDING_REMAPS_LEN.load(Ordering::SeqCst) == 0 {
        return;
    }
    let mut pm = PENDING_REMAPS.lock().unwrap();
    let mut removed = false;
    for (raw, pgen) in stale {
        if pm.get(&raw).copied() == Some(pgen) {
            pm.remove(&raw);
            removed = true;
        }
    }
    if removed {
        PENDING_REMAPS_LEN.store(pm.len(), Ordering::SeqCst);
    }
}

#[cfg(test)]
thread_local! {
    /// One-shot test hook run inside `retry_pending_remaps` right after `vram::remap_if_unmapped`
    /// returns `Mapped` (outside `TEXTURES`), to deterministically exercise the race where
    /// `retire_overlapping` or `insert` retires/shadows the texture while remap is in flight.
    static TEST_AFTER_PENDING_REMAP: std::cell::RefCell<Option<Box<dyn FnOnce(usize)>>> =
        const { std::cell::RefCell::new(None) };
    /// One-shot test hook run inside `forget()` right BEFORE `vram::remap_if_unmapped` (outside
    /// `TEXTURES`), exercising the race where `retire_overlapping` retires the texture before
    /// `forget()` maps it so only `forget()`'s post-remap generation recheck unmaps it back out.
    static TEST_BEFORE_FORGET_REMAP: std::cell::RefCell<Option<Box<dyn FnOnce(usize)>>> =
        const { std::cell::RefCell::new(None) };
    /// One-shot test hook run inside `forget()` immediately BEFORE acquiring `TEXTURES`,
    /// verifying that `forget()` removes from `PENDING_REMAPS` strictly AFTER `TEXTURES`.
    static TEST_BEFORE_FORGET_TEXTURES_LOCK: std::cell::RefCell<Option<Box<dyn FnOnce(usize)>>> =
        const { std::cell::RefCell::new(None) };
    /// One-shot test hook run inside `forget()` immediately BEFORE `queue_pending_remaps_and_validate`,
    /// verifying that post-insert validation drops entries concurrently removed from `TEXTURES`.
    static TEST_BEFORE_QUEUE_PENDING_REMAPS: std::cell::RefCell<Option<Box<dyn FnOnce(&[(usize, u64)])>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_after_pending_remap(hook: impl FnOnce(usize) + 'static) {
    TEST_AFTER_PENDING_REMAP.with(|c| *c.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_before_forget_remap(hook: impl FnOnce(usize) + 'static) {
    TEST_BEFORE_FORGET_REMAP.with(|c| *c.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_before_forget_textures_lock(hook: impl FnOnce(usize) + 'static) {
    TEST_BEFORE_FORGET_TEXTURES_LOCK.with(|c| *c.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_before_queue_pending_remaps(
    hook: impl FnOnce(&[(usize, u64)]) + 'static,
) {
    TEST_BEFORE_QUEUE_PENDING_REMAPS.with(|c| *c.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn lock_pending_remaps_for_test() -> PendingRemapLifetimeGuard {
    PendingRemapLifetimeGuard(PENDING_REMAPS.lock().unwrap())
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn insert_pending_remap_locked_for_test(
    guard: &mut PendingRemapLifetimeGuard,
    res: usize,
    pgen: u64,
) {
    guard.0.insert(res, pgen);
    PENDING_REMAPS_LEN.store(guard.0.len(), Ordering::SeqCst);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn remove_pending_remap_for_test(res: usize) {
    let mut pm = PENDING_REMAPS.lock().unwrap();
    if pm.remove(&res).is_some() {
        PENDING_REMAPS_LEN.store(pm.len(), Ordering::SeqCst);
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn pending_remap_gen_for_test(res: usize) -> Option<u64> {
    let t = TEXTURES.lock().unwrap();
    t.pending_remap_gens.get(&res).copied()
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn is_unmapped_for_test(res: usize) -> Option<bool> {
    let t = TEXTURES.lock().unwrap();
    t.by_res.get(&res).map(|e| e.unmapped)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn queue_pending_remaps_and_validate_for_test(entries: &[(usize, u64)]) {
    queue_pending_remaps_and_validate(entries);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn stale_pending_remaps_len_for_test() -> usize {
    STALE_PENDING_REMAPS_LEN.load(Ordering::Acquire)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn lock_stream_recheck_for_test() -> impl Drop {
    STREAM_RECHECK.lock().unwrap()
}

/// The PC texture was released for good. Returns its last tracked uniform D3D12 resource state
/// when all subresources shared a single state (used by `vram` to recycle reserved textures safely).
pub fn forget(res: usize) -> Option<D3D12_RESOURCE_STATES> {
    super::super::vram::clear_owed_all(res);
    STREAM_RECHECK.lock().unwrap().remove(&res);
    NOT_KEPT_IN_STEP.lock().unwrap().remove(&res);
    #[cfg(test)]
    if let Some(hook) = TEST_BEFORE_FORGET_TEXTURES_LOCK.with(|c| c.borrow_mut().take()) {
        hook(res);
    }
    let (removed, was_pending_remap, to_remap, state) = {
        let mut t = TEXTURES.lock().unwrap();
        let (removed, was_pending_remap, delta, remap_ptrs, state) = t.remove_with_pending(res);
        adjust_pending(delta);
        update_lengths(&t);
        let cloned: Vec<(usize, u64, ID3D12Resource)> = remap_ptrs
            .into_iter()
            .filter_map(|raw| {
                let gen = t.by_res.get(&raw)?.generation;
                let p = raw as *mut c_void;
                let r = unsafe { ID3D12Resource::from_raw_borrowed(&p).cloned() }?;
                Some((raw, gen, r))
            })
            .collect();
        (removed, was_pending_remap, cloned, state)
    };
    // Remove `res` from `PENDING_REMAPS` strictly AFTER removing it from `TEXTURES` so the
    // insert-then-validate protocol in `queue_pending_remaps_and_validate` closes the race with a
    // concurrent `forget()` uncovering `res` on a `late_release`-held path. Textures never marked
    // pending remap (`!was_pending_remap`) skip the lock entirely.
    if was_pending_remap && PENDING_REMAPS_LEN.load(Ordering::SeqCst) != 0 {
        let mut pm = PENDING_REMAPS.lock().unwrap();
        if pm.remove(&res).is_some() {
            PENDING_REMAPS_LEN.store(pm.len(), Ordering::SeqCst);
        }
    }
    if PENDING_LEVEL_RETRIES_LEN.load(Ordering::SeqCst) != 0 {
        let mut pl = PENDING_LEVEL_RETRIES.lock().unwrap();
        if pl.remove(&res).is_some() {
            sync_pending_level_retry_lens(&pl);
        }
    }
    let epoch_before = if !to_remap.is_empty() {
        super::super::vram::local_budget_reclaim_open_epoch()
    } else {
        0
    };
    let mut mapped: Vec<(usize, u64, usize)> = Vec::new();
    let mut refused: Vec<(usize, u64)> = Vec::new();
    for (idx, &(raw, gen, ref r)) in to_remap.iter().enumerate() {
        #[cfg(test)]
        if let Some(hook) = TEST_BEFORE_FORGET_REMAP.with(|c| c.borrow_mut().take()) {
            hook(raw);
        }
        unsafe {
            match super::super::vram::remap_if_unmapped(r) {
                super::super::vram::RemapOutcome::RefusedBudget => refused.push((raw, gen)),
                super::super::vram::RemapOutcome::Mapped => mapped.push((raw, gen, idx)),
                super::super::vram::RemapOutcome::NotTracked | super::super::vram::RemapOutcome::Failed => {}
            }
        }
    }
    let mut stale_to_unmap: Vec<usize> = Vec::new();
    let mut gpu_written_mapped: Vec<usize> = Vec::new();
    let mut to_queue: Vec<(usize, u64)> = Vec::new();
    let mut new_targets = 0usize;
    if !mapped.is_empty() || !refused.is_empty() {
        let mut t = TEXTURES.lock().unwrap();
        for (raw, gen, idx) in mapped {
            if let Some(e) = t.by_res.get(&raw).filter(|e| e.generation == gen) {
                if e.gpu_written {
                    gpu_written_mapped.push(idx);
                }
            } else {
                if let Some(e) = t.shadowed.get_mut(&raw).filter(|e| e.generation == gen && e.placed) {
                    e.unmapped = true;
                }
                stale_to_unmap.push(idx);
            }
        }
        for (raw, gen) in refused {
            if let Some((pgen, first)) = t.mark_pending_remap(raw, Some(gen)) {
                to_queue.push((raw, pgen));
                if first {
                    new_targets += 1;
                }
            }
        }
    }
    for idx in stale_to_unmap {
        unsafe {
            super::super::vram::unmap_superseded(&to_remap[idx].2);
        }
    }
    if super::super::vram::level_pages() && !gpu_written_mapped.is_empty() {
        for idx in gpu_written_mapped {
            unsafe {
                super::super::vram::map_levels(&to_remap[idx].2, None);
            }
        }
    }
    if !to_queue.is_empty() {
        #[cfg(test)]
        if let Some(hook) = TEST_BEFORE_QUEUE_PENDING_REMAPS.with(|c| c.borrow_mut().take()) {
            hook(&to_queue);
        }
        // Insert-then-validate while `to_remap` holds strong COM references so a concurrent
        // `res_release` + `forget()` on a `late_release`-held texture cannot leave a dangling entry.
        queue_pending_remaps_and_validate(&to_queue);
        for _ in 0..new_targets {
            super::super::vram::note_local_budget_remap_refused_target();
        }
        if super::super::vram::local_budget_reclaim_open_epoch() != epoch_before {
            retry_pending_remaps();
        }
    }
    drop(to_remap);
    if removed {
        TEXTURES_GEN.fetch_add(1, Ordering::Release);
    }
    state
}

/// Retry any uncovered active placed textures whose earlier `remap_if_unmapped` in `forget` was
/// refused by `UCL_LOCAL_BUDGET`. Called from `ucl-local-reclaim` on its usage-dropped edge
/// holding zero UCL locks (`PENDING_REMAPS` and `TEXTURES` are never nested, and neither is held
/// across `remap_if_unmapped` / `PAGES` / COM `Release`).
pub(in crate::hle::d3d12x) fn retry_pending_remaps() {
    retry_pending_level_retries();
    if PENDING_REMAPS_LEN.load(Ordering::SeqCst) == 0 {
        return;
    }
    // 1. Snapshot `PENDING_REMAPS` and upgrade raw pointers to strong COM handles BEFORE clearing
    //    `PENDING_REMAPS_LEN` while holding ONLY `PENDING_REMAPS`.
    let entries: Vec<(usize, u64, ID3D12Resource)> = {
        let mut pm = PENDING_REMAPS.lock().unwrap();
        if pm.is_empty() {
            PENDING_REMAPS_LEN.store(0, Ordering::SeqCst);
            return;
        }
        let cloned: Vec<(usize, u64, ID3D12Resource)> = pm
            .iter()
            .filter_map(|(&raw, &pgen)| {
                let p = raw as *mut c_void;
                let r = unsafe { ID3D12Resource::from_raw_borrowed(&p).cloned() }?;
                Some((raw, pgen, r))
            })
            .collect();
        pm.clear();
        PENDING_REMAPS_LEN.store(0, Ordering::SeqCst);
        cloned
    };
    if entries.is_empty() {
        return;
    }

    // 2. Filter out entries already retired or shadowed (never drop `ID3D12Resource` under `TEXTURES`).
    let resolved_gens: Vec<Option<u64>> = {
        let t = TEXTURES.lock().unwrap();
        entries
            .iter()
            .map(|&(raw, pgen, _)| {
                t.is_active_pending_remap(raw, pgen)
                    .then(|| t.by_res.get(&raw).map(|e| e.generation))
                    .flatten()
            })
            .collect()
    };
    let active: Vec<(usize, u64, u64, ID3D12Resource)> = entries
        .into_iter()
        .zip(resolved_gens)
        .filter_map(|((raw, pgen, r), gen)| gen.map(|g| (raw, g, pgen, r)))
        .collect();
    if active.is_empty() {
        return;
    }

    // 3. Remap outside `TEXTURES` and `PENDING_REMAPS`.
    let mut mapped: Vec<(usize, u64, u64, usize)> = Vec::new();
    let mut still_refused: Vec<(usize, u64)> = Vec::new();
    for (idx, &(raw, gen, pgen, ref r)) in active.iter().enumerate() {
        match unsafe { super::super::vram::remap_if_unmapped(r) } {
            super::super::vram::RemapOutcome::Mapped => {
                #[cfg(test)]
                if let Some(hook) = TEST_AFTER_PENDING_REMAP.with(|c| c.borrow_mut().take()) {
                    hook(raw);
                }
                mapped.push((raw, gen, pgen, idx));
            }
            super::super::vram::RemapOutcome::RefusedBudget => still_refused.push((raw, gen)),
            super::super::vram::RemapOutcome::NotTracked | super::super::vram::RemapOutcome::Failed => {}
        }
    }

    // 4. Re-check generation under `TEXTURES`: if a concurrent `retire_overlapping` or `insert`
    //    retired/shadowed an entry while our remap was in flight, unmap it back out instead of
    //    leaving a retired/shadowed texture mapped.
    let mut gpu_written_mapped: Vec<usize> = Vec::new();
    let mut stale_to_unmap: Vec<usize> = Vec::new();
    let mut requeue: Vec<(usize, u64)> = Vec::new();
    if !mapped.is_empty() || !still_refused.is_empty() {
        let mut t = TEXTURES.lock().unwrap();
        let mut delta = 0isize;
        for (raw, gen, pgen, idx) in mapped {
            if t.by_res.get(&raw).is_some_and(|e| e.generation == gen) {
                if t.pending_remap_gens.get(&raw).copied() == Some(pgen) {
                    t.pending_remap_gens.remove(&raw);
                }
                let e = t.by_res.get_mut(&raw).unwrap();
                e.unmapped = false;
                let is_gpu_written = e.gpu_written;
                let needs_upload = e.cpu_backed && !e.gpu_written;
                if needs_upload {
                    if !e.pending {
                        e.pending = true;
                        delta += 1;
                    }
                    t.pending_res.insert(raw);
                }
                if is_gpu_written {
                    gpu_written_mapped.push(idx);
                }
            } else {
                if let Some(e) = t.shadowed.get_mut(&raw).filter(|e| e.generation == gen && e.placed) {
                    e.unmapped = true;
                }
                stale_to_unmap.push(idx);
            }
        }
        for (raw, gen) in still_refused {
            if let Some((pgen2, _)) = t.mark_pending_remap(raw, Some(gen)) {
                requeue.push((raw, pgen2));
            }
        }
        adjust_pending(delta);
    }

    // 5. Re-queue still-refused entries (insert-then-validate) while `active` holds strong handles.
    if !requeue.is_empty() {
        queue_pending_remaps_and_validate(&requeue);
    }

    // 6. Unmap any texture retired/shadowed during step 3 and map lazy levels outside all locks.
    for idx in stale_to_unmap {
        unsafe {
            super::super::vram::unmap_superseded(&active[idx].3);
        }
    }
    if super::super::vram::level_pages() && !gpu_written_mapped.is_empty() {
        for idx in gpu_written_mapped {
            unsafe {
                super::super::vram::map_levels(&active[idx].3, None);
            }
        }
    }
    drop(active);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn is_remap_pending_for_test(res: usize) -> bool {
    PENDING_REMAPS.lock().unwrap().contains_key(&res)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn is_level_retry_pending_for_test(res: usize) -> bool {
    PENDING_LEVEL_RETRIES.lock().unwrap().contains_key(&res)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn pending_level_retries_len_for_test() -> usize {
    PENDING_LEVEL_RETRIES_LEN.load(Ordering::Acquire)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn clear_pending_level_retries_for_test() {
    let mut pl = PENDING_LEVEL_RETRIES.lock().unwrap();
    pl.clear();
    sync_pending_level_retry_lens(&pl);
}

/// The title-memory address of a texture kept in step with it.
pub fn address(res: usize) -> Option<usize> {
    let t = TEXTURES.lock().unwrap();
    t.by_res.get(&res).or_else(|| t.shadowed.get(&res)).map(|e| e.va)
}

/// CPU-backing `(src, bytes)` range of a tracked texture (for `Unmap` hot-block seeding).
pub(in crate::hle::d3d12x) fn source_range(res: usize) -> Option<(usize, usize)> {
    let t = TEXTURES.lock().unwrap();
    t.by_res
        .get(&res)
        .or_else(|| t.shadowed.get(&res))
        .map(|e| (e.src, e.tex.size() as usize))
}

/// A recorded transition of a tracked texture. The registration generation keeps a captured
/// command-list effect from applying to a new resource at a reused COM address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct Transition {
    pub(in crate::hle::d3d12x) res: usize,
    pub(in crate::hle::d3d12x) generation: u64,
    pub(in crate::hle::d3d12x) subresource: u32,
    pub(in crate::hle::d3d12x) after: D3D12_RESOURCE_STATES,
}

/// Whether any texture is kept in step (callers skip collecting transitions otherwise).
pub fn any() -> bool {
    TEXTURES_LEN.load(Ordering::Relaxed) != 0
}

/// Capture the transitions of textures currently kept in step while a physical segment records.
pub(in crate::hle::d3d12x) fn capture_transitions(transitions: &[(usize, u32, D3D12_RESOURCE_STATES)]) -> Vec<Transition> {
    if !any() || transitions.is_empty() {
        return Vec::new();
    }
    let t = TEXTURES.lock().unwrap();
    transitions
        .iter()
        .filter_map(|&(res, subresource, after)| {
            let e = t.by_res.get(&res).or_else(|| t.shadowed.get(&res))?;
            Some(Transition { res, generation: e.generation, subresource, after })
        })
        .collect()
}

/// Subresources of a texture kept in step (as `subresources` makes them).
pub(super) fn subresource_count(tex: &xg::Texture) -> usize {
    tex.texels().map_or(1, |s| s.array as usize * s.chain.levels.len())
}

/// Apply one writer to all subresources or one known subresource. The representation mirrors
/// `states`: one value while uniform, one per subresource while they differ.
fn apply_gpu_writer(writers: &mut Vec<Option<GpuWriter>>, n: usize, sub: u32, writer: GpuWriter) {
    if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES || (n <= 1 && sub == 0) {
        *writers = vec![Some(writer)];
        return;
    }
    let k = sub as usize;
    if writers.is_empty() {
        *writers = vec![None; n];
    } else if writers.len() != n {
        *writers = vec![writers[0]; n];
    }
    writers[k] = Some(writer);
    if writers.iter().all(|&w| w == Some(writer)) {
        writers.truncate(1);
    }
}

/// `states` (one for all `n` subresources, or one each) after a transition of subresource `sub`
/// (or all of them) to `after`; a subresource the texture does not have is ignored.
pub(in crate::hle::d3d12x) fn apply_transition(states: &mut Vec<D3D12_RESOURCE_STATES>, n: usize, sub: u32, after: D3D12_RESOURCE_STATES) {
    if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES || (n <= 1 && sub == 0) {
        *states = vec![after];
        return;
    }
    let k = sub as usize;
    if k >= n {
        return;
    }
    if states.len() != n {
        *states = vec![states[0]; n];
    }
    states[k] = after;
    if states.iter().all(|&s| s == after) {
        states.truncate(1);
    }
}

#[cfg(test)]
mod level_retry_wave_tests {
    #![cfg(feature = "t-d3d12x-sparse")]
    use super::*;

    fn mk(
        generation: u64,
        small: bool,
        unmapped_coarse: bool,
        tiles: usize,
        coarsest_tiles: usize,
        seq: u64,
    ) -> PendingLevelRetry {
        PendingLevelRetry { generation, small, unmapped_coarse, tiles, coarsest_tiles, seq }
    }

    #[test]
    fn repeated_refusal_keeps_fifo_age_but_updates_cost_and_resets_on_reuse() {
        let mut pl = BTreeMap::new();
        insert_level_retry(&mut pl, 2, mk(1, false, true, 64, 6, 1));
        insert_level_retry(&mut pl, 1, mk(2, false, true, 32, 1, 2));
        insert_level_retry(&mut pl, 2, mk(1, false, true, 64, 1, 3));
        assert_eq!(drain_level_retry_wave(&mut pl, 1, 1, true), vec![(2, 1)]);
        insert_level_retry(&mut pl, 2, mk(3, false, true, 64, 1, 4));
        insert_level_retry(&mut pl, 1, mk(4, false, true, 32, 1, 5));
        assert_eq!(drain_level_retry_wave(&mut pl, 1, 1, true), vec![(2, 3)]);
    }

    #[test]
    fn drain_wave_prioritizes_unmapped_coarse_then_small_then_large_fifo() {
        let mut pl = BTreeMap::new();
        // Insert in ascending key order with older large partials before newer unmapped_coarse
        // entries so priority tiering is proven independent of BTreeMap key and seq order.
        pl.insert(0x1000, mk(1, false, false, 16, 0, 1)); // large partial (oldest seq)
        pl.insert(0x2000, mk(2, true, false, 2, 0, 2)); // small partial
        pl.insert(0x3000, mk(3, false, true, 64, 1, 5)); // large unmapped_coarse (newer)
        pl.insert(0x4000, mk(4, true, true, 4, 1, 4)); // small unmapped_coarse (older coarse)
        pl.insert(0x5000, mk(5, false, true, 32, 1, 3)); // large unmapped_coarse (oldest coarse)

        // Key ordering tuple is (!unmapped_coarse, !small, seq):
        // 1. unmapped_coarse && small: 0x4000 (seq 4)
        // 2. unmapped_coarse && !small: 0x5000 (seq 3), 0x3000 (seq 5)
        // 3. !unmapped_coarse && small: 0x2000 (seq 2)
        // 4. !unmapped_coarse && !small: 0x1000 (seq 1)
        let wave1 = drain_level_retry_wave(&mut pl, 3, 512, false);
        assert_eq!(wave1, vec![(0x4000, 4), (0x5000, 5), (0x3000, 3)]);
        assert_eq!(pl.len(), 2);

        let wave2 = drain_level_retry_wave(&mut pl, 3, 512, false);
        assert_eq!(wave2, vec![(0x2000, 2), (0x1000, 1)]);
        assert!(pl.is_empty());
    }

    #[test]
    fn drain_wave_rate_limits_entries_and_tiles_with_oversized_progress() {
        let mut pl = BTreeMap::new();
        // First candidate exceeds tile_budget (600 > 512): full budget-open wave must still
        // admit 1 entry for forward progress and stop before admitting a second entry.
        pl.insert(0xA000, mk(10, false, true, 600, 1, 1));
        pl.insert(0xB000, mk(11, true, false, 1, 0, 2));
        let wave = drain_level_retry_wave(&mut pl, LEVEL_RETRY_MAX_PER_WAVE, LEVEL_RETRY_MAX_TILES_PER_WAVE, false);
        assert_eq!(wave, vec![(0xA000, 10)]);
        assert_eq!(pl.len(), 1);

        // Enforce LEVEL_RETRY_MAX_PER_WAVE cap across many 1-tile entries.
        pl.clear();
        for i in 0..(LEVEL_RETRY_MAX_PER_WAVE + 10) {
            pl.insert(0x1_0000 + i * 0x10, mk(i as u64 + 1, true, false, 1, 0, i as u64));
        }
        let capped = drain_level_retry_wave(&mut pl, LEVEL_RETRY_MAX_PER_WAVE, LEVEL_RETRY_MAX_TILES_PER_WAVE, false);
        assert_eq!(capped.len(), LEVEL_RETRY_MAX_PER_WAVE);
        assert_eq!(pl.len(), 10);
    }

    #[test]
    fn free_tile_wave_recovers_large_and_small_unmapped_coarse_before_small_partials() {
        let mut pl = BTreeMap::new();
        pl.insert(0x100, mk(1, false, false, 64, 0, 1)); // large partial: must NOT drain in free_tile_only
        pl.insert(0x200, mk(2, true, false, 2, 0, 2)); // small partial: 2 tiles
        pl.insert(0x300, mk(3, false, true, 128, 1, 3)); // large black texture: 1-tile packed tail
        pl.insert(0x400, mk(4, true, true, 4, 1, 4)); // small black texture: 1-tile packed tail

        // With 2 free tiles, both 1-tile black textures (small 0x400 + large 0x300) recover their
        // coarse tail immediately while the small partial and large partial wait.
        let drained = drain_level_retry_wave(&mut pl, LEVEL_RETRY_MAX_PER_WAVE, 2, true);
        assert_eq!(drained, vec![(0x400, 4), (0x300, 3)]);
        assert_eq!(pl.len(), 2);
        assert!(pl.contains_key(&0x100));
        assert!(pl.contains_key(&0x200));

        // With 1 free tile, the 2-tile small partial waits (strict free_tile_only tile budget).
        assert!(drain_level_retry_wave(&mut pl, LEVEL_RETRY_MAX_PER_WAVE, 1, true).is_empty());
        // With 2 free tiles, the 2-tile small partial drains; large partial remains queued.
        let drained2 = drain_level_retry_wave(&mut pl, LEVEL_RETRY_MAX_PER_WAVE, 2, true);
        assert_eq!(drained2, vec![(0x200, 2)]);
        assert_eq!(pl.len(), 1);
        assert!(pl.contains_key(&0x100));
    }

    #[test]
    fn free_tile_wave_respects_actual_coarsest_tiles_preventing_multitile_retry_loop() {
        let mut pl = BTreeMap::new();
        // 6-tile whole-resource cubemap (older seq=1) + 1-tile packed-tail mipmapped texture (seq=2).
        pl.insert(0xC001, mk(1, false, true, 6, 6, 1));
        pl.insert(0xC002, mk(2, false, true, 64, 1, 2));

        // With 1 free tile: 6-tile cubemap must NOT drain (prevents infinite retry/refusal loop),
        // while the 1-tile packed-tail texture behind it drains cleanly!
        let wave1 = drain_level_retry_wave(&mut pl, LEVEL_RETRY_MAX_PER_WAVE, 1, true);
        assert_eq!(wave1, vec![(0xC002, 2)]);
        assert_eq!(pl.len(), 1);
        assert_eq!(pl.get(&0xC001).map(|e| e.seq), Some(1));

        // Still 1..5 free tiles: 6-tile cubemap stays queued (zero futile drains).
        for budget in 1..=5 {
            assert!(
                drain_level_retry_wave(&mut pl, LEVEL_RETRY_MAX_PER_WAVE, budget, true).is_empty(),
                "6-tile unmapped_coarse texture must not drain with {budget} free tiles"
            );
        }
        assert_eq!(pl.len(), 1);

        // Once 6 free tiles are available, the 6-tile cubemap drains cleanly.
        let wave6 = drain_level_retry_wave(&mut pl, LEVEL_RETRY_MAX_PER_WAVE, 6, true);
        assert_eq!(wave6, vec![(0xC001, 1)]);
        assert!(pl.is_empty());
    }

    #[test]
    fn free_tile_wave_does_not_head_of_line_block_smaller_entries() {
        let mut pl = BTreeMap::new();
        // A: older (seq=1), 4 tiles; B: newer (seq=2), 2 tiles; both small partials.
        pl.insert(0xD001, mk(1, true, false, 4, 0, 1));
        pl.insert(0xD002, mk(2, true, false, 2, 0, 2));

        // With tile_budget = 2: A must not head-of-line block B; B drains and A keeps seq = 1.
        let wave1 = drain_level_retry_wave(&mut pl, LEVEL_RETRY_MAX_PER_WAVE, 2, true);
        assert_eq!(wave1, vec![(0xD002, 2)]);
        assert_eq!(pl.len(), 1);
        assert_eq!(pl.get(&0xD001).map(|e| e.seq), Some(1));

        // With tile_budget = 4: A now drains cleanly.
        let wave2 = drain_level_retry_wave(&mut pl, LEVEL_RETRY_MAX_PER_WAVE, 4, true);
        assert_eq!(wave2, vec![(0xD001, 1)]);
        assert!(pl.is_empty());
    }

    #[test]
    fn free_tile_wave_promotes_large_partial_mips_incrementally_after_coarse_and_small() {
        // 1. Bounded `free_tile_cost()` for > 256 KiB partial-mip entries (`!unmapped_coarse && !small`).
        let partial_4 = mk(1, false, false, 32, 4, 1);
        let partial_16 = mk(2, false, false, 64, 16, 2);
        let partial_cap = mk(3, false, false, 128, PARTIAL_LEVEL_RETRY_MAX_FREE_TILES, 3);
        let partial_over = mk(4, false, false, 256, PARTIAL_LEVEL_RETRY_MAX_FREE_TILES + 1, 4);
        let partial_zero = mk(5, false, false, 64, 0, 5);
        assert_eq!(partial_4.free_tile_cost(), Some(4));
        assert_eq!(partial_16.free_tile_cost(), Some(16));
        assert_eq!(partial_cap.free_tile_cost(), Some(PARTIAL_LEVEL_RETRY_MAX_FREE_TILES));
        assert_eq!(partial_over.free_tile_cost(), None);
        assert_eq!(partial_zero.free_tile_cost(), None);

        // 2. Priority ordering: unmapped_coarse first, then small, then bounded large partials
        //    (without head-of-line blocking smaller large-partial entries).
        let mut pl = BTreeMap::new();
        pl.insert(0xE001, mk(1, false, false, 64, 16, 1)); // large partial (oldest, 16-tile next mip)
        pl.insert(0xE002, mk(2, false, false, 32, 4, 2)); // large partial (newer, 4-tile next mip)
        pl.insert(0xE003, mk(3, true, false, 2, 0, 3)); // small partial (2 tiles)
        pl.insert(0xE004, mk(4, false, true, 64, 1, 4)); // unmapped_coarse (1 tile)
        pl.insert(0xE005, partial_over); // > 64-tile next mip: waits for budget-open edge

        // With 7 free tiles: drains 1-tile coarse + 2-tile small + 4-tile large partial (skipping
        // the 16-tile older partial instead of head-of-line blocking the 4-tile one).
        let wave1 = drain_level_retry_wave(&mut pl, LEVEL_RETRY_MAX_PER_WAVE, 7, true);
        assert_eq!(wave1, vec![(0xE004, 4), (0xE003, 3), (0xE002, 2)]);
        assert!(pl.contains_key(&0xE001));
        assert!(pl.contains_key(&0xE005));

        // With 16 free tiles: 16-tile large partial promotes cleanly; >64-tile entry still waits.
        let wave2 = drain_level_retry_wave(&mut pl, LEVEL_RETRY_MAX_PER_WAVE, 16, true);
        assert_eq!(wave2, vec![(0xE001, 1)]);
        assert_eq!(pl.len(), 1);
        assert!(pl.contains_key(&0xE005));

        // 3. Re-refusal on a large partial preserves its earlier `seq` while updating incremental
        //    `coarsest_tiles` to the next finer mip group (e.g. 4 tiles -> 16 tiles).
        let mut pl2 = BTreeMap::new();
        insert_level_retry(&mut pl2, 0xE100, mk(7, false, false, 64, 4, 10));
        insert_level_retry(&mut pl2, 0xE101, mk(8, false, false, 64, 4, 11));
        insert_level_retry(&mut pl2, 0xE100, mk(7, false, false, 64, 16, 12));
        assert_eq!(pl2[&0xE100].seq, 10);
        assert_eq!(pl2[&0xE100].free_tile_cost(), Some(16));
        assert_eq!(drain_level_retry_wave(&mut pl2, 1, 4, true), vec![(0xE101, 8)]);
        assert_eq!(drain_level_retry_wave(&mut pl2, 1, 16, true), vec![(0xE100, 7)]);
    }
}

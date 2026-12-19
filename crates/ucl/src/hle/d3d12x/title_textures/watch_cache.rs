//! The write-watched ranges of the textures, kept between submits.
use super::*;

mod reuse;
#[cfg(all(test, feature = "t-d3d12x-sparse"))]
mod reuse_tests;

/// What the watched ranges are made of, as independent generations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WatchKey {
    pub(super) sparse_gen: u64,
    pub(super) tex_gen: u64,
    pub(super) res_gen: u64,
    pub(super) mirror_gen: u64,
}

fn watch_key() -> WatchKey {
    WatchKey {
        sparse_gen: super::super::sparse::mapped_gen(),
        tex_gen: COARSE_GEN.load(Ordering::Acquire),
        res_gen: crate::hle::kernelx::graphics_reservations_gen(),
        mirror_gen: crate::hle::kernelx::mirrors::shown_gen(),
    }
}

/// Cached texture wanted spans + mirror GPU block indices, valid while `COARSE_GEN` is unchanged.
pub(super) struct TexWatchPart {
    pub(super) wanted: Vec<(usize, usize)>,
    pub(super) bytes: usize,
    pub(super) mirror_gpu_blocks: Vec<usize>,
    pub(super) view_block_count: usize,
}

/// Cached mirror place blocks, valid while `(COARSE_GEN, mirrors::shown_gen)` are unchanged.
pub(super) struct MirrorWatchPart {
    pub(super) wanted: Vec<(usize, usize)>,
    pub(super) bytes: usize,
    pub(super) all_bytes: usize,
}

/// Cached sparse wanted spans, valid while `sparse::mapped_gen` is unchanged.
pub(super) struct SparseWatchPart {
    pub(super) wanted: Vec<(usize, usize)>,
    pub(super) bytes: usize,
}

/// Cached watch ranges split by independent sub-generations so a sparse-only generation bump
/// reuses cached texture, mirror, and reservation snapshots without re-locking `TEXTURES`,
/// `mirrors::PAGES`, or `GRAPHICS_RESERVATIONS`.
pub(super) struct WatchCache {
    ranges: Option<(WatchKey, Arc<Vec<(usize, usize)>>, Arc<Vec<(usize, usize)>>, bool)>,
    tex: Option<(u64, Arc<TexWatchPart>)>,
    mirror: Option<((u64, u64), Arc<MirrorWatchPart>)>,
    // Published with mirror, not with the independently advanced tex slot.
    mirror_source: Option<Arc<TexWatchPart>>,
    sparse: Option<(u64, Arc<SparseWatchPart>)>,
    res: Option<(u64, Arc<Vec<(usize, usize)>>)>,
}

struct WatchCacheLookup {
    hit: Option<(Arc<Vec<(usize, usize)>>, Arc<Vec<(usize, usize)>>)>,
    tex: Option<Arc<TexWatchPart>>,
    mirror: Option<Arc<MirrorWatchPart>>,
    candidate: Option<reuse::Candidate>,
    sparse: Option<Arc<SparseWatchPart>>,
    res: Option<Arc<Vec<(usize, usize)>>>,
}

impl WatchCache {
    pub(super) const fn new() -> Self {
        Self {
            ranges: None,
            tex: None,
            mirror: None,
            mirror_source: None,
            sparse: None,
            res: None,
        }
    }

    fn lookup(&self, key: WatchKey, exact_diag: bool, active: bool) -> WatchCacheLookup {
        if let Some((k, ref ranges, ref call_ranges, exact_measured)) = self.ranges {
            if k == key && (!exact_diag || exact_measured) {
                return WatchCacheLookup {
                    hit: Some((Arc::clone(ranges), Arc::clone(call_ranges))),
                    tex: None,
                    mirror: None,
                    candidate: None,
                    sparse: None,
                    res: None,
                };
            }
        }
        WatchCacheLookup {
            hit: None,
            tex: self.tex.as_ref().filter(|(g, _)| *g == key.tex_gen).map(|(_, p)| Arc::clone(p)),
            mirror: self
                .mirror
                .as_ref()
                .filter(|(g, _)| *g == (key.tex_gen, key.mirror_gen))
                .map(|(_, p)| Arc::clone(p)),
            candidate: match (&self.mirror, &self.mirror_source) {
                (Some(((tg, mg), old)), Some(source))
                    if active && *tg < key.tex_gen && *mg == key.mirror_gen =>
                {
                    Some((Arc::clone(source), Arc::clone(old)))
                }
                _ => None,
            },
            sparse: self.sparse.as_ref().filter(|(g, _)| *g == key.sparse_gen).map(|(_, p)| Arc::clone(p)),
            res: self.res.as_ref().filter(|(g, _)| *g == key.res_gen).map(|(_, p)| Arc::clone(p)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn store(
        &mut self,
        key: WatchKey,
        tex: Arc<TexWatchPart>,
        mirror: Arc<MirrorWatchPart>,
        sparse: Arc<SparseWatchPart>,
        res: Arc<Vec<(usize, usize)>>,
        computed: Vec<(usize, usize)>,
        coalesced: Vec<(usize, usize)>,
        exact_measured: bool,
        active: bool,
    ) -> (Arc<Vec<(usize, usize)>>, Arc<Vec<(usize, usize)>>, bool) {
        let publish_mirror = self.mirror.as_ref().is_none_or(|(g, _)| {
            *g < (key.tex_gen, key.mirror_gen) && (!active || g.1 <= key.mirror_gen)
        });
        if publish_mirror {
            self.mirror_source = active.then(|| Arc::clone(&tex));
            self.mirror = Some(((key.tex_gen, key.mirror_gen), mirror));
        }
        if self.tex.as_ref().is_none_or(|(g, _)| *g < key.tex_gen) {
            self.tex = Some((key.tex_gen, tex));
        }
        if self.sparse.as_ref().is_none_or(|(g, _)| *g < key.sparse_gen) {
            self.sparse = Some((key.sparse_gen, sparse));
        }
        if self.res.as_ref().is_none_or(|(g, _)| *g < key.res_gen) {
            self.res = Some((key.res_gen, res));
        }
        // (ranges that came out the same stay the same object: `hot_runs` keeps its blocks by it)
        let keep_existing_key = self.ranges.as_ref().is_some_and(|(old_k, _, _, old_exact)| {
            old_k.sparse_gen > key.sparse_gen
                || old_k.tex_gen > key.tex_gen
                || old_k.res_gen > key.res_gen
                || old_k.mirror_gen > key.mirror_gen
                || (*old_k == key && *old_exact && !exact_measured)
        });
        if keep_existing_key {
            let arc = match self.ranges.as_ref() {
                Some((_, old, _, _)) if **old == computed => Arc::clone(old),
                _ => Arc::new(computed),
            };
            let call_arc = if *arc == coalesced {
                Arc::clone(&arc)
            } else {
                match self.ranges.as_ref() {
                    Some((_, _, old_call, _)) if **old_call == coalesced => Arc::clone(old_call),
                    _ => Arc::new(coalesced),
                }
            };
            return (arc, call_arc, false);
        }
        let prev = self.ranges.take();
        let arc = match prev.as_ref() {
            Some((_, old, _, _)) if **old == computed => Arc::clone(old),
            _ => Arc::new(computed),
        };
        let call_arc = if *arc == coalesced {
            Arc::clone(&arc)
        } else {
            match prev {
                Some((_, _, old_call, _)) if *old_call == coalesced => old_call,
                _ => Arc::new(coalesced),
            }
        };
        self.ranges = Some((key, Arc::clone(&arc), Arc::clone(&call_arc), exact_measured));
        (arc, call_arc, true)
    }
}

/// Merge adjacent/overlapping sorted `(start, end)` spans with zero gap: preserves the exact
/// covered point set for both `watch_ranges` and exact `plan_watch_ranges`, while shrinking
/// thousands of contiguous 2 MiB blocks into a handful of intervals.
pub(super) fn merge_touching_spans(spans: impl IntoIterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (a, b) in spans {
        if a >= b {
            continue;
        }
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    merged
}

fn span_bytes(spans: &[(usize, usize)]) -> usize {
    spans.iter().fold(0usize, |acc, &(a, b)| acc.saturating_add(b.saturating_sub(a)))
}

/// The ranges the last look used, and whether they are still all there is.
pub(super) fn last_watch_ranges() -> Option<(Arc<Vec<(usize, usize)>>, bool)> {
    let g = WATCH_CACHE.lock().unwrap();
    g.ranges.as_ref().map(|(k, ranges, _, _)| (Arc::clone(ranges), *k == watch_key()))
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn watched_texture_span(src: usize, bytes: u64) -> Option<(usize, usize)> {
    let bytes = usize::try_from(bytes).ok()?;
    if bytes == 0 {
        return None;
    }
    let end = src.checked_add(bytes)?.checked_add(0xFFF)? & !0xFFF;
    Some((src & !0xFFF, end))
}

#[inline(always)]
pub(super) fn texture_needs_upload(
    cpu_backed: bool,
    pending: bool,
    gpu_written: bool,
    dirty_overlap: impl FnOnce() -> bool,
) -> bool {
    if !cpu_backed {
        return false;
    }
    if pending {
        return true;
    }
    if gpu_written {
        return false;
    }
    dirty_overlap()
}

/// What the watch ranges last made cost, for the write-watch trace (`note_watch_measurement`):
/// `(wanted_bytes, excess_bytes, tex_coarse_bytes, sparse_bytes, mirror_watched_bytes, mirror_all_bytes)`.
pub(super) static WATCH_PLAN: Mutex<(usize, usize, usize, usize, usize, usize)> = Mutex::new((0, 0, 0, 0, 0, 0));

/// Plan metrics returned by a `resolve_watch_ranges` rebuild for `WATCH_PLAN`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WatchPlanUpdate {
    pub(super) scanned_bytes: usize,
    /// Exact `(wanted_bytes, excess_bytes)` when `exact_diag` ran `plan_watch_ranges`, or `None`
    /// on non-diagnostic cache misses so callers preserve the previous exact `excess_bytes`
    /// estimate instead of zeroing cumulative gap accounting.
    pub(super) exact: Option<(usize, usize)>,
    pub(super) tex_bytes: usize,
    pub(super) sparse_bytes: usize,
    pub(super) mirror_bytes: usize,
    pub(super) mirror_all_bytes: usize,
}

/// Apply a `WatchPlanUpdate` to `WATCH_PLAN`. Exact diagnostic ticks replace both `wanted_bytes`
/// and `excess_bytes`; non-diagnostic cache misses preserve the previous `excess_bytes` (clamped
/// to `scanned_bytes`) while refreshing `wanted_bytes` and per-source byte totals so cumulative
/// gap accounting is never zeroed between power-of-two diagnostic log ticks.
pub(super) fn apply_watch_plan_update(
    plan: &mut (usize, usize, usize, usize, usize, usize),
    update: WatchPlanUpdate,
) {
    let (wanted_bytes, excess_bytes) = match update.exact {
        Some((wanted, excess)) => (wanted, excess),
        None => {
            let excess = plan.1.min(update.scanned_bytes);
            (update.scanned_bytes.saturating_sub(excess), excess)
        }
    };
    *plan = (
        wanted_bytes,
        excess_bytes,
        update.tex_bytes,
        update.sparse_bytes,
        update.mirror_bytes,
        update.mirror_all_bytes,
    );
}

const _: () = assert!(SRC_COARSE_SHIFT == crate::hle::kernelx::mirrors::WATCH_BLOCK_SHIFT);

/// Resolve watched ranges and intra-allocation coalesced `GetWriteWatch` call spans against `cache`
/// by sub-generation, never holding `cache` while calling any fetch callback. Returns
/// `(exact_gap_ranges, call_ranges, Some(plan_update))` when the cache stores the rebuild, or
/// `(exact_gap_ranges, call_ranges, None)` on hit or stale rebuild.
#[allow(clippy::too_many_arguments)]
fn resolve_watch_ranges_with_coalesce(
    cache: &Mutex<WatchCache>,
    reuse_policy: reuse::Policy<'_>,
    key: WatchKey,
    exact_diag: bool,
    coalesce_gap: usize,
    uma_regions: impl FnOnce() -> Vec<(usize, usize)>,
    fetch_res: impl FnOnce() -> Vec<(usize, usize)>,
    fetch_tex: impl FnOnce() -> TexWatchPart,
    fetch_mirror: impl FnOnce(&[usize], usize) -> MirrorWatchPart,
    fetch_sparse: impl FnOnce() -> SparseWatchPart,
) -> (Arc<Vec<(usize, usize)>>, Arc<Vec<(usize, usize)>>, Option<WatchPlanUpdate>) {
    let begin = reuse_policy.meter.map(|_| std::time::Instant::now());
    let cached = cache.lock().unwrap().lookup(key, exact_diag, reuse_policy.active());
    if let Some((ranges, call_ranges)) = cached.hit {
        reuse_policy.finish(begin, true);
        return (ranges, call_ranges, None);
    }
    let res = cached.res.unwrap_or_else(|| Arc::new(fetch_res()));
    let tex = cached.tex.unwrap_or_else(|| Arc::new(fetch_tex()));
    let mirror = reuse_policy.resolve(key, &tex, cached.mirror, cached.candidate, fetch_mirror);
    let sparse = cached.sparse.unwrap_or_else(|| Arc::new(fetch_sparse()));

    let mut regions = uma_regions();
    regions.extend_from_slice(&res);
    let mut wanted = Vec::with_capacity(tex.wanted.len() + sparse.wanted.len() + mirror.wanted.len());
    wanted.extend_from_slice(&tex.wanted);
    wanted.extend_from_slice(&sparse.wanted);
    wanted.extend_from_slice(&mirror.wanted);

    let (computed, exact) = if exact_diag {
        let (ranges, exact) = watch_ranges_pair(&regions, wanted);
        (ranges, Some(exact))
    } else {
        (watch_ranges(&regions, wanted), None)
    };
    let coalesced = coalesce_ranges_in_allocs(&computed, &regions, coalesce_gap);
    let scanned_bytes = coalesced.iter().fold(0usize, |bytes, &(_, n)| bytes.saturating_add(n));
    let exact_split = exact.as_ref().map(|exact| {
        let wanted_bytes = exact.iter().fold(0usize, |bytes, &(_, n)| bytes.saturating_add(n));
        (wanted_bytes, scanned_bytes.saturating_sub(wanted_bytes))
    });
    let plan = WatchPlanUpdate {
        scanned_bytes,
        exact: exact_split,
        tex_bytes: tex.bytes,
        sparse_bytes: sparse.bytes,
        mirror_bytes: mirror.bytes,
        mirror_all_bytes: mirror.all_bytes,
    };
    let (arc, call_arc, stored) = cache.lock().unwrap().store(
        key, tex, mirror, sparse, res, computed, coalesced, exact_diag, reuse_policy.active(),
    );
    reuse_policy.finish(begin, false);
    (arc, call_arc, stored.then_some(plan))
}

/// Resolve watched ranges against `cache` by sub-generation (without extra intra-allocation
/// coalescing beyond `WATCH_GAP`), used by sub-generation cache unit tests.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_watch_ranges(
    cache: &Mutex<WatchCache>,
    key: WatchKey,
    exact_diag: bool,
    uma_regions: impl FnOnce() -> Vec<(usize, usize)>,
    fetch_res: impl FnOnce() -> Vec<(usize, usize)>,
    fetch_tex: impl FnOnce() -> TexWatchPart,
    fetch_mirror: impl FnOnce(&[usize], usize) -> MirrorWatchPart,
    fetch_sparse: impl FnOnce() -> SparseWatchPart,
) -> (Arc<Vec<(usize, usize)>>, Option<WatchPlanUpdate>) {
    let (ranges, _, plan) = resolve_watch_ranges_with_coalesce(
        cache,
        reuse::Policy::off(),
        key,
        exact_diag,
        0,
        uma_regions,
        fetch_res,
        fetch_tex,
        fetch_mirror,
        fetch_sparse,
    );
    (ranges, plan)
}

fn watch_coalesce_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| {
        watch_coalesce_gap_for(
            std::env::var("UCL_WATCH_COALESCE_GAP_MB").ok().as_deref(),
            crate::util::under_wine(),
        )
    })
}

/// Returns `(exact_gap_ranges, call_ranges)` where `call_ranges` coalesces adjacent watched spans
/// inside the same OS `MEM_WRITE_WATCH` allocation up to `watch_coalesce_gap()` while `ranges`
/// preserves the fine-grained `WATCH_GAP` spans for `scan_coalesced_or_fallback` and hot tracking.
pub(super) fn cached_watch_ranges(u: &crate::gpu::uma::Uma, measure: bool) -> (Arc<Vec<(usize, usize)>>, Arc<Vec<(usize, usize)>>) {
    let key = watch_key();
    let exact_diag = measure && next_watch_trace_logs();
    let (ranges, call_ranges, plan) = resolve_watch_ranges_with_coalesce(
        &WATCH_CACHE,
        reuse::configured(),
        key,
        exact_diag,
        watch_coalesce_gap(),
        || u.watch_regions(),
        crate::hle::kernelx::graphics_reservations,
        || {
            // (by 2 MiB blocks, not by texture: a title has tens of thousands, and their sources
            // change every submit while it loads; GPU-owned targets are excluded from `coarse`,
            // while paged view-window textures live in `view_coarse` so they stay out of
            // `tex_wanted` yet still keep their backing CPU mirror pool blocks watched)
            let (tex_wanted, mirror_gpu_blocks, view_block_count) = {
                let t = TEXTURES.lock().unwrap();
                let wanted = merge_touching_spans(
                    t.coarse.keys().map(|&b| (b << SRC_COARSE_SHIFT, (b + 1) << SRC_COARSE_SHIFT)),
                );
                let mirror_blocks = t.mirror_gpu_blocks();
                let view_blocks = mirror_blocks.len();
                (wanted, mirror_blocks, view_blocks)
            };
            let bytes = span_bytes(&tex_wanted);
            TexWatchPart {
                wanted: tex_wanted,
                bytes,
                mirror_gpu_blocks,
                view_block_count,
            }
        },
        |mirror_gpu_blocks, view_block_count| {
            // Only watch exact 64 KiB mirror CPU-backing spans whose GPU-view page overlaps a live
            // GPU-view / view-window texture block (`view_coarse` / `gpu_view_coarse`;
            // `sparse::mapped_ranges()` already watches the real CPU addresses backing mapped
            // sparse tiles over GPU views).
            let (mirror_raw, all_bytes) =
                crate::hle::kernelx::mirrors::shown_ranges_for_gpu_blocks(mirror_gpu_blocks);
            if all_bytes > 0 && view_block_count > 0 && mirror_raw.is_empty() {
                static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !WARNED.swap(true, Ordering::Relaxed) {
                    crate::xlog_warn!(
                        "write-watch guard: mirror watch filtered to 0 MB of {} MB all while {} view-window texture block(s) are live",
                        all_bytes >> 20,
                        view_block_count
                    );
                }
            }
            let wanted = merge_touching_spans(mirror_raw);
            let bytes = span_bytes(&wanted);
            MirrorWatchPart { wanted, bytes, all_bytes }
        },
        || {
            let wanted = super::super::sparse::mapped_ranges();
            let bytes = span_bytes(&wanted);
            SparseWatchPart { wanted, bytes }
        },
    );
    if measure {
        if let Some(plan) = plan {
            apply_watch_plan_update(&mut WATCH_PLAN.lock().unwrap(), plan);
        }
    }
    (ranges, call_ranges)
}

#[cfg(test)]
mod exact_mirror_watch_tests {
    #![cfg(feature = "t-d3d12x-sparse")]
    use super::*;
    use crate::hle::kernelx::mirrors;

    #[test]
    fn watch_cache_tracks_exact_64k_mirror_spans_merges_within_gap_and_invalidates_on_shown_gen() {
        const PAGE: usize = mirrors::PAGE;
        let gpu = 0x5_E000_0000usize;
        let pool = 0x6_0000_0000usize;
        let gpu_blk = gpu >> mirrors::WATCH_BLOCK_SHIFT;
        let uma_regions = vec![(pool, 64 << 20)];
        let cache = Mutex::new(WatchCache::new());

        let fetch_mirror = |blks: &[usize], _: usize| {
            let (raw, all_bytes) = mirrors::shown_ranges_for_gpu_blocks(blks);
            let wanted = merge_touching_spans(raw);
            let bytes = span_bytes(&wanted);
            MirrorWatchPart { wanted, bytes, all_bytes }
        };
        let empty_tex = || TexWatchPart {
            wanted: Vec::new(),
            bytes: 0,
            mirror_gpu_blocks: vec![gpu_blk],
            view_block_count: 1,
        };
        let empty_sparse = || SparseWatchPart { wanted: Vec::new(), bytes: 0 };

        mirrors::set_for_watch_test(gpu, 1, pool + PAGE);
        let key1 = WatchKey {
            sparse_gen: 1,
            tex_gen: 1,
            res_gen: 1,
            mirror_gen: mirrors::shown_gen(),
        };
        let (r1, _) = resolve_watch_ranges(
            &cache,
            key1,
            false,
            || uma_regions.clone(),
            Vec::new,
            empty_tex,
            fetch_mirror,
            empty_sparse,
        );
        assert_eq!(*r1, vec![(pool + PAGE, PAGE)]);

        // Nearby 64 KiB page within WATCH_GAP in the same 2 MiB block must bump shown_gen and merge.
        mirrors::set_for_watch_test(gpu + PAGE, 2, pool + 4 * PAGE);
        let g2 = mirrors::shown_gen();
        assert!(g2 > key1.mirror_gen);
        let key2 = WatchKey { mirror_gen: g2, ..key1 };
        let (r2, _) = resolve_watch_ranges(
            &cache,
            key2,
            false,
            || uma_regions.clone(),
            Vec::new,
            empty_tex,
            fetch_mirror,
            empty_sparse,
        );
        assert_eq!(*r2, vec![(pool + PAGE, 4 * PAGE)]);

        // Distant 64 KiB page (> WATCH_GAP away) stays a separate exact 64 KiB span.
        let far_place = pool + (16 << 20) + 2 * PAGE;
        mirrors::set_for_watch_test(gpu + 2 * PAGE, 3, far_place);
        let g3 = mirrors::shown_gen();
        assert!(g3 > g2);
        let key3 = WatchKey { mirror_gen: g3, ..key2 };
        let (r3, _) = resolve_watch_ranges(
            &cache,
            key3,
            false,
            || uma_regions.clone(),
            Vec::new,
            empty_tex,
            fetch_mirror,
            empty_sparse,
        );
        assert_eq!(*r3, vec![(pool + PAGE, 4 * PAGE), (far_place, PAGE)]);

        for off in [0, PAGE, 2 * PAGE] {
            mirrors::unset_for_watch_test(gpu + off);
        }
    }
}

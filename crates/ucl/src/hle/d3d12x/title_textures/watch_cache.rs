//! The write-watched ranges of the textures, kept between submits.
use super::*;

/// What the watched ranges are made of, as generations.
fn watch_key() -> (u64, u64, u64, u64) {
    (super::super::sparse::mapped_gen(), COARSE_GEN.load(Ordering::Acquire), crate::hle::kernelx::graphics_reservations_gen(), crate::hle::kernelx::mirrors::shown_gen())
}

/// The ranges the last look used, and whether they are still all there is.
pub(super) fn last_watch_ranges() -> Option<(Arc<Vec<(usize, usize)>>, bool)> {
    let g = WATCH_CACHE.lock().unwrap();
    g.as_ref().map(|(k, ranges)| (Arc::clone(ranges), *k == watch_key()))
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

const _: () = assert!(SRC_COARSE_SHIFT == crate::hle::kernelx::mirrors::WATCH_BLOCK_SHIFT);

pub(super) fn cached_watch_ranges(u: &crate::gpu::uma::Uma, measure: bool) -> Arc<Vec<(usize, usize)>> {
    let key = watch_key();
    {
        let g = WATCH_CACHE.lock().unwrap();
        if let Some((k, ref ranges)) = *g {
            if k == key {
                return Arc::clone(ranges);
            }
        }
    }
    // Recompute the watched ranges (CPU-backed textures kept in step + mapped sparse tiles clipped
    // to write-watched regions) only when the set of textures, tiles, or reservations changed.
    let mut regions = u.watch_regions();
    regions.extend(crate::hle::kernelx::graphics_reservations());
    // (by 2 MiB blocks, not by texture: a title has tens of thousands, and their sources change
    // every submit while it loads; GPU-owned targets are excluded from `coarse`, while paged
    // view-window textures live in `view_coarse` so they stay out of `tex_wanted` yet still keep
    // their backing CPU mirror pool blocks watched)
    let (tex_coarse_blocks, mirror_gpu_blocks, view_block_count) = {
        let t = TEXTURES.lock().unwrap();
        let coarse: Vec<usize> = t.coarse.keys().copied().collect();
        let mirror_blocks = t.mirror_gpu_blocks();
        let view_blocks = t.view_coarse.len();
        (coarse, mirror_blocks, view_blocks)
    };
    let tex_wanted: Vec<(usize, usize)> = tex_coarse_blocks
        .iter()
        .map(|&b| (b << SRC_COARSE_SHIFT, (b + 1) << SRC_COARSE_SHIFT))
        .collect();
    let sparse_wanted = super::super::sparse::mapped_ranges();
    // Only watch 2 MiB mirror CPU-backing blocks whose GPU-view page overlaps a live CPU-backed
    // texture block (both normal `coarse` and UMA view-window `view_coarse`; `sparse::mapped_ranges()`
    // already watches the real CPU addresses backing mapped sparse tiles over GPU views).
    let (mirror_wanted, mirror_all_bytes) =
        crate::hle::kernelx::mirrors::shown_blocks_for_gpu_blocks(&mirror_gpu_blocks);
    if mirror_all_bytes > 0 && view_block_count > 0 && mirror_wanted.is_empty() {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            crate::xlog_warn!(
                "write-watch guard: mirror watch filtered to 0 MB of {} MB all while {} view-window texture block(s) are live",
                mirror_all_bytes >> 20,
                view_block_count
            );
        }
    }
    let span_sum = |v: &[(usize, usize)]| v.iter().fold(0usize, |acc, &(a, b)| acc.saturating_add(b.saturating_sub(a)));
    let (tex_bytes, sparse_bytes, mirror_bytes) = if measure {
        (span_sum(&tex_wanted), span_sum(&sparse_wanted), span_sum(&mirror_wanted))
    } else {
        (0, 0, 0)
    };
    let mut wanted = Vec::with_capacity(tex_wanted.len() + sparse_wanted.len() + mirror_wanted.len());
    wanted.extend(tex_wanted);
    wanted.extend(sparse_wanted);
    wanted.extend(mirror_wanted);
    let exact = measure.then(|| plan_watch_ranges(&regions, wanted.clone(), usize::MAX));
    let computed = watch_ranges(&regions, wanted);
    let wanted_bytes = exact.as_ref().map_or(0, |exact| exact.iter().fold(0usize, |bytes, &(_, n)| bytes.saturating_add(n)));
    let scanned_bytes = computed.iter().fold(0usize, |bytes, &(_, n)| bytes.saturating_add(n));
    let mut g = WATCH_CACHE.lock().unwrap();
    *WATCH_PLAN.lock().unwrap() = (
        wanted_bytes,
        scanned_bytes.saturating_sub(wanted_bytes),
        tex_bytes,
        sparse_bytes,
        mirror_bytes,
        mirror_all_bytes,
    );
    // (ranges that came out the same stay the same object: `hot_runs` keeps its blocks by it)
    let computed = match g.take() {
        Some((_, old)) if *old == computed => old,
        _ => Arc::new(computed),
    };
    *g = Some((key, Arc::clone(&computed)));
    computed
}

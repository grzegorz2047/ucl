//! Shared 64 KiB page tables (`Pages`), per-heap tile pools (`TilePool`), zero/placeholder heaps, and diagnostics.

use super::*;

/// Optional GPU fence completion proof attached to a [`CoolingEntry`].
/// When present and completed, the tile's prior GPU readers and `NULL` unmap are proven finished,
/// allowing immediate reuse without waiting for the 2 s [`COOL`] wall-clock fallback.
#[derive(Clone)]
pub(super) enum CoolingFence {
    Native(Arc<(ID3D12Fence, u64)>),
    #[cfg(test)]
    Test(Arc<std::sync::atomic::AtomicU64>, u64),
}

impl CoolingFence {
    pub(super) fn from_pages_fence(fence: &ID3D12Fence, value: u64) -> Self {
        Self::Native(Arc::new((fence.clone(), value)))
    }

    #[cfg(test)]
    pub(super) fn from_test_atomic(completed: Arc<std::sync::atomic::AtomicU64>, value: u64) -> Self {
        Self::Test(completed, value)
    }

    fn cache_key(&self) -> (usize, u64) {
        match self {
            Self::Native(arc) => (Arc::as_ptr(arc) as usize, arc.1),
            #[cfg(test)]
            Self::Test(arc, value) => (Arc::as_ptr(arc) as usize, *value),
        }
    }

    pub(super) fn is_complete(&self) -> bool {
        match self {
            Self::Native(arc) => {
                let (fence, value) = arc.as_ref();
                let got = unsafe { super::super::real::native_fence_completed(fence) };
                got != u64::MAX && got >= *value
            }
            #[cfg(test)]
            Self::Test(completed, value) => {
                let got = completed.load(std::sync::atomic::Ordering::Acquire);
                got != u64::MAX && got >= *value
            }
        }
    }
}

/// One cooling pool tile: `(tile, pushed_at, optional_gpu_fence_proof)`.
#[derive(Clone)]
pub(super) struct CoolingEntry(
    pub(super) Tile,
    pub(super) std::time::Instant,
    pub(super) Option<CoolingFence>,
);

/// Per-heap free-tile allocator for `Pages`.
///
/// Keeping free tiles partitioned by pool heap (sorted descending so `.pop()` yields ascending
/// contiguous tile indices) prevents streaming churn across 100+ 64 MiB pools from scattering a
/// single texture across dozens of heaps — which otherwise explodes `Pages::map` into dozens of
/// `UpdateTileMappings` calls per texture.
pub(super) struct TilePool {
    /// Free tile indices for each pool heap (descending when `!dirty_sort[h]`).
    pub(super) free_by_heap: Vec<Vec<u32>>,
    /// Whether `free_by_heap[h]` must be sorted descending before popping.
    pub(super) dirty_sort: Vec<bool>,
    /// Fresh-allocation packing class for heap `h`. Shared address pages may give either class
    /// live owners here, so this is never proof that a heap is safe to evict.
    pub(super) heap_evictable: Vec<bool>,
    /// Total free tiles currently available across all heaps.
    pub(super) free_total: usize,
    /// Tiles given back, reusable once their stamped GPU fence completes or after `COOL` fallback.
    pub(super) cooling: std::collections::VecDeque<CoolingEntry>,
    /// Number of entries currently in `cooling` carrying a GPU fence proof (`Some(CoolingFence)`).
    pub(super) fenced_cooling: usize,
    /// Whether heap index h has a heap (false: reclaimed by `reclaim_empty_heaps`, its slot free
    /// for the next `add_heap_at`).
    pub(super) live: Vec<bool>,
}

impl TilePool {
    pub(super) fn new() -> Self {
        TilePool {
            free_by_heap: Vec::new(),
            dirty_sort: Vec::new(),
            heap_evictable: Vec::new(),
            free_total: 0,
            cooling: std::collections::VecDeque::new(),
            fenced_cooling: 0,
            live: Vec::new(),
        }
    }

    pub(super) fn add_heap_at(&mut self, slot: u32, pool_pages: u32, evictable: bool) {
        let idx = slot as usize;
        if idx >= self.free_by_heap.len() {
            self.free_by_heap.resize_with(idx + 1, Vec::new);
            self.dirty_sort.resize(idx + 1, false);
            self.live.resize(idx + 1, false);
            self.heap_evictable.resize(idx + 1, false);
        }
        debug_assert!(self.free_by_heap[idx].is_empty());
        self.free_by_heap[idx] = (0..pool_pages).rev().collect();
        self.dirty_sort[idx] = false;
        self.live[idx] = true;
        self.heap_evictable[idx] = evictable;
        self.free_total += pool_pages as usize;
    }

    /// Reclaim completely empty cooled heaps (`free_by_heap[h].len() == pool_pages`), keeping up
    /// to `keep_spare` empty heaps of each class warm so steady-state streaming never thrashes `CreateHeap`.
    /// Returns `(heap_slot, evictable)` for every reclaimed heap so callers can restore the exact
    /// pool class if retirement signalling fails.
    pub(super) fn reclaim_empty_heaps_with_class(&mut self, keep_spare: usize, pool_pages: u32) -> Vec<(u32, bool)> {
        let full = pool_pages as usize;
        let mut kept = [0usize; 2];
        let mut reclaimed = Vec::new();
        for h in 0..self.free_by_heap.len() {
            if !self.live[h] || self.free_by_heap[h].len() != full {
                continue;
            }
            let evictable = self.heap_evictable[h];
            let class = evictable as usize;
            if kept[class] < keep_spare {
                kept[class] += 1;
                continue;
            }
            self.free_by_heap[h].clear();
            self.free_by_heap[h].shrink_to_fit();
            self.dirty_sort[h] = false;
            self.live[h] = false;
            self.heap_evictable[h] = false;
            self.free_total -= full;
            reclaimed.push((h as u32, evictable));
        }
        reclaimed
    }

    #[cfg(test)]
    pub(super) fn reclaim_empty_heaps(&mut self, keep_spare: usize, pool_pages: u32) -> Vec<u32> {
        self.reclaim_empty_heaps_with_class(keep_spare, pool_pages).into_iter().map(|(h, _)| h).collect()
    }

    pub(super) fn push_cooling(&mut self, tile: Tile, now: std::time::Instant) {
        self.cooling.push_back(CoolingEntry(tile, now, None));
    }

    pub(super) fn push_cooling_fenced(&mut self, tile: Tile, now: std::time::Instant, fence: CoolingFence) {
        self.cooling.push_back(CoolingEntry(tile, now, Some(fence)));
        self.fenced_cooling += 1;
    }

    fn return_cooled_tile(&mut self, (h, t): Tile) {
        let idx = h as usize;
        if idx < self.free_by_heap.len() && self.live[idx] {
            self.free_by_heap[idx].push(t);
            self.dirty_sort[idx] = true;
            self.free_total += 1;
        }
    }

    /// Move every ready cooling tile into its pool heap's free list so best-fit allocation sees
    /// all ready tiles at once. Fenced entries (`Some(proof)`) require verified GPU fence
    /// completion (never expiring on wall clock alone if the GPU is slow or removed); un-fenced
    /// entries (`None`) retain the `2 s` `COOL` wall-clock fallback. Rotates in-place without
    /// allocating while `PAGES` is held.
    pub(super) fn drain_cooling(&mut self, now: std::time::Instant) {
        if self.fenced_cooling == 0 {
            while self.cooling.front().is_some_and(|e| now.duration_since(e.1) >= COOL) {
                let Some(CoolingEntry(tile, _, _)) = self.cooling.pop_front() else { break };
                self.return_cooled_tile(tile);
            }
            return;
        }
        let mut last_key = (0usize, 0u64);
        let mut last_done = false;
        let len = self.cooling.len();
        for _ in 0..len {
            let Some(entry) = self.cooling.pop_front() else { break };
            let ready = match entry.2 {
                Some(ref f) => {
                    let key = f.cache_key();
                    if key == last_key && key.0 != 0 {
                        last_done
                    } else {
                        let done = f.is_complete();
                        last_key = key;
                        last_done = done;
                        done
                    }
                }
                None => now.duration_since(entry.1) >= COOL,
            };
            if ready {
                if entry.2.is_some() {
                    self.fenced_cooling = self.fenced_cooling.saturating_sub(1);
                }
                self.return_cooled_tile(entry.0);
            } else {
                self.cooling.push_back(entry);
            }
        }
    }

    /// Move every cooling tile stamped `<= cutoff` (or whose stamped GPU fence proof has completed)
    /// back into its pool heap's free list. Caller must have already waited for all GPU work
    /// submitted before `cutoff` (including `pages.fence`) to complete. Rotates in-place without
    /// allocating while `PAGES` is held.
    pub(super) fn drain_cooling_before(&mut self, cutoff: std::time::Instant) {
        if self.fenced_cooling == 0 {
            while self.cooling.front().is_some_and(|e| e.1 <= cutoff) {
                let Some(CoolingEntry(tile, _, _)) = self.cooling.pop_front() else { break };
                self.return_cooled_tile(tile);
            }
            return;
        }
        let mut last_key = (0usize, 0u64);
        let mut last_done = false;
        let len = self.cooling.len();
        for _ in 0..len {
            let Some(entry) = self.cooling.pop_front() else { break };
            let cutoff_ready = entry.1 <= cutoff;
            let fence_ready = if cutoff_ready {
                false
            } else if let Some(ref f) = entry.2 {
                let key = f.cache_key();
                if key == last_key && key.0 != 0 {
                    last_done
                } else {
                    let done = f.is_complete();
                    last_key = key;
                    last_done = done;
                    done
                }
            } else {
                false
            };
            if cutoff_ready || fence_ready {
                if entry.2.is_some() {
                    self.fenced_cooling = self.fenced_cooling.saturating_sub(1);
                }
                self.return_cooled_tile(entry.0);
            } else {
                self.cooling.push_back(entry);
            }
        }
    }

    /// Free tiles currently available in live pool heaps matching `evictable` class (`true` for
    /// `UCL_RESIDENCY_PRIORITY=1` evictable sampled-texture pools, `false` for default-priority
    /// pools used when `UCL_RESIDENCY_PRIORITY=0`).
    pub(super) fn free_tiles_for_class(&self, evictable: bool) -> usize {
        self.free_by_heap
            .iter()
            .enumerate()
            .filter(|&(h, _)| {
                self.live.get(h).copied().unwrap_or(false)
                    && self.heap_evictable.get(h).copied().unwrap_or(false) == evictable
            })
            .map(|(_, tiles)| tiles.len())
            .sum()
    }

    /// A retry poll may be the only activity left on this pool. Make the same
    /// tiles visible here that take_batch would see at this instant.
    fn ready_for_retry(&mut self, evictable: bool, now: std::time::Instant) -> usize {
        self.drain_cooling(now);
        self.free_tiles_for_class(evictable)
    }

    /// Free tiles currently available in live evictable (sampled-texture) pool heaps.
    #[cfg(test)]
    pub(super) fn evictable_free_tiles(&self) -> usize {
        self.free_tiles_for_class(true)
    }

    pub(super) fn return_tiles(&mut self, tiles: &[Tile]) {
        for &(h, t) in tiles {
            let idx = h as usize;
            if idx < self.free_by_heap.len() && self.live[idx] {
                self.free_by_heap[idx].push(t);
                self.dirty_sort[idx] = true;
                self.free_total += 1;
            }
        }
    }

    /// Steady-state maximum fuller heaps combined by `pick_heap_for_pool` before touching a
    /// draining (`>= 3/4` free) or empty sealable heap.
    pub(super) const STEADY_PACK_HEAPS: usize = 4;
    /// Under local/hard VRAM pressure, combine up to 16 fuller heaps (or all fuller heaps covering
    /// `rem` when `UCL_VRAM_COMPACT=1`) so draining and empty heaps stay untouched and seal back to
    /// the OS instead of staying fragmented across hundreds of pools.
    pub(super) const PRESSURE_PACK_HEAPS: usize = 16;

    /// Pick a pool heap in the requested allocation class to take up to `rem` tiles from (legacy
    /// single-heap best-fit + compact-fallback helper preserved for direct unit tests).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn pick_heap(&self, rem: usize, preferred: Option<u32>, evictable: bool) -> Option<usize> {
        if self.free_total == 0 {
            return None;
        }
        if let Some(p) = preferred
            .map(|h| h as usize)
            .filter(|&h| {
                h < self.free_by_heap.len()
                    && self.live.get(h).copied() == Some(true)
                    && self.heap_evictable.get(h).copied() == Some(evictable)
            })
        {
            if self.free_by_heap[p].len() >= rem {
                return Some(p);
            }
        }
        let mut best_fit: Option<(usize, usize)> = None;
        let mut compact_fallback: Option<(usize, usize)> = None;
        for (h, tiles) in self.free_by_heap.iter().enumerate() {
            if self.live.get(h).copied() != Some(true)
                || self.heap_evictable.get(h).copied() != Some(evictable)
            {
                continue;
            }
            let len = tiles.len();
            if len == 0 {
                continue;
            }
            if len >= rem {
                if best_fit.is_none_or(|(_, blen)| len < blen) {
                    best_fit = Some((h, len));
                }
            } else if compact_fallback.is_none_or(|(_, flen)| len < flen) {
                compact_fallback = Some((h, len));
            }
        }
        best_fit.or(compact_fallback).map(|(h, _)| h)
    }

    /// Pool-aware heap picker that prevents medium/large allocations from contaminating nearly-empty
    /// draining heaps (`>= 3/4` free) or completely-empty sealable heaps (`pool_pages` free) when
    /// fuller heaps can pack the request within `max_pack_heaps` chunks:
    ///
    /// Note on live tile evacuation (`CopyTiles` + `UpdateTileMappings` compaction): deliberately
    /// NOT performed on background workers because:
    /// 1. `vram::before_execute` drops `PAGES` before calling native `ExecuteCommandLists`, so a
    ///    concurrent title submit can read live reserved tiles while `pages.queue` runs
    ///    `CopyTiles` + `UpdateTileMappings` unless every title queue's submit lease is held across
    ///    GPU work/waits (stalling frames and inverting lock order).
    /// 2. `Pages` does not own per-subresource D3D12 resource states (explicit
    ///    `PIXEL_SHADER_RESOURCE` does not decay to `COMMON`), so transitioning live title
    ///    resources into `COPY_SOURCE`/`COPY_DEST` on `pages.queue` violates D3D12 barrier rules,
    ///    and raw `CopyBufferRegion` placed-buffer aliasing corrupts hardware swizzle/DCC metadata.
    /// Instead, packing new allocations tightly into fuller heaps while leaving draining and empty
    /// heaps untouched lets natural texture lifetimes drain and seal heaps with zero GPU hazards.
    ///
    /// Selection tiers (all restricted to live heaps matching `evictable` with `len > 0`):
    /// 0. `preferred` if `rem <= len < pool_pages`, except when up to two fuller heaps can
    ///    protect a draining preferred heap at the start of a pressure allocation;
    /// 1. Best-fit among non-draining fuller heaps (`rem <= len < drain_threshold`, smallest `len`,
    ///    lowest `h`);
    /// 2. Bounded multi-heap pack into non-draining fuller heaps (`0 < len < drain_threshold`):
    ///    if the top `max_pack_heaps` largest non-draining heaps sum to `>= rem`, pick the largest
    ///    such heap (tie-break lowest `h`), topping fuller heaps to 100% full without touching any
    ///    draining (`>= 3/4` free) or completely-empty sealable heap;
    /// 3. Best-fit among non-empty draining heaps (`rem <= len < pool_pages`, smallest `len`,
    ///    lowest `h`, leaving the emptiest draining heaps and completely-empty heaps untouched);
    /// 4. If all non-empty partial heaps (`0 < len < pool_pages`) together hold `>= rem` free
    ///    tiles, pick the non-empty partial heap with the fewest free tiles (lowest `h`), keeping
    ///    completely-empty (`len == pool_pages`) heaps untouched so they seal;
    /// 5. Otherwise, if a completely-empty heap (`len == pool_pages`) fits `rem <= pool_pages`,
    ///    reuse the lowest-index empty heap in one contiguous chunk;
    /// 6. Otherwise compact fallback: fewest free tiles among all live non-empty class heaps.
    #[cfg(test)]
    pub(super) fn pick_heap_for_pool(
        &self,
        rem: usize,
        preferred: Option<u32>,
        evictable: bool,
        pool_pages: u32,
        max_pack_heaps: usize,
    ) -> Option<usize> {
        let pack_all_fuller = max_pack_heaps >= Self::PRESSURE_PACK_HEAPS && super::compact_enabled();
        self.pick_heap_for_pool_with_pack_all(rem, preferred, evictable, pool_pages, max_pack_heaps, pack_all_fuller)
    }

    fn pick_heap_for_pool_with_pack_all(
        &self,
        rem: usize,
        preferred: Option<u32>,
        evictable: bool,
        pool_pages: u32,
        max_pack_heaps: usize,
        pack_all_fuller: bool,
    ) -> Option<usize> {
        if self.free_total == 0 {
            return None;
        }
        let full_heap = pool_pages as usize;
        let drain_threshold = if full_heap >= 4 { (full_heap * 3) / 4 } else { full_heap };
        let mut draining_preferred = None;

        if let Some(p) = preferred
            .map(|h| h as usize)
            .filter(|&h| {
                h < self.free_by_heap.len()
                    && self.live.get(h).copied() == Some(true)
                    && self.heap_evictable.get(h).copied() == Some(evictable)
            })
        {
            let len = self.free_by_heap[p].len();
            if len >= rem && (full_heap == 0 || len < full_heap) {
                if max_pack_heaps < Self::PRESSURE_PACK_HEAPS || len < drain_threshold {
                    return Some(p);
                }
                draining_preferred = Some(p);
            }
        }

        let mut best_fuller: Option<(usize, usize)> = None;
        let mut largest_fuller: Option<(usize, usize)> = None;
        let mut best_draining: Option<(usize, usize)> = None;
        let mut fewest_partial: Option<(usize, usize)> = None;
        let mut first_empty: Option<usize> = None;
        let mut compact_any: Option<(usize, usize)> = None;
        let mut fuller_free_sum = 0usize;
        let mut partial_free_sum = 0usize;
        // Track the top `max_pack_heaps` largest non-draining heaps (`0 < len < drain_threshold`)
        // using a small stack/inline buffer (no heap allocation on hot path for <= 16).
        const MAX_TRACKED_PACK: usize = 16;
        let pack_cap = max_pack_heaps.min(MAX_TRACKED_PACK);
        let mut top_fuller: [(usize, usize); MAX_TRACKED_PACK] = [(0, 0); MAX_TRACKED_PACK];
        let mut top_fuller_len = 0usize;

        for (h, tiles) in self.free_by_heap.iter().enumerate() {
            if self.live.get(h).copied() != Some(true)
                || self.heap_evictable.get(h).copied() != Some(evictable)
            {
                continue;
            }
            let len = tiles.len();
            if len == 0 {
                continue;
            }
            if compact_any.is_none_or(|(_, flen)| len < flen) {
                compact_any = Some((h, len));
            }
            if full_heap > 0 && len >= full_heap {
                if first_empty.is_none() {
                    first_empty = Some(h);
                }
                continue;
            }
            partial_free_sum = partial_free_sum.saturating_add(len);
            if fewest_partial.is_none_or(|(_, flen)| len < flen) {
                fewest_partial = Some((h, len));
            }
            if len < drain_threshold {
                fuller_free_sum = fuller_free_sum.saturating_add(len);
                if largest_fuller.is_none_or(|(bh, blen)| len > blen || (len == blen && h < bh)) {
                    largest_fuller = Some((h, len));
                }
                if len >= rem {
                    if best_fuller.is_none_or(|(_, blen)| len < blen) {
                        best_fuller = Some((h, len));
                    }
                } else if pack_cap > 0 {
                    // Maintain `top_fuller[..top_fuller_len]` sorted descending by `len`,
                    // tie-breaking by lowest `h`.
                    let mut pos = top_fuller_len;
                    while pos > 0
                        && (len > top_fuller[pos - 1].1
                            || (len == top_fuller[pos - 1].1 && h < top_fuller[pos - 1].0))
                    {
                        if pos < pack_cap {
                            top_fuller[pos] = top_fuller[pos - 1];
                        }
                        pos -= 1;
                    }
                    if pos < pack_cap {
                        top_fuller[pos] = (h, len);
                        if top_fuller_len < pack_cap {
                            top_fuller_len += 1;
                        }
                    }
                }
            } else if len >= rem && best_draining.is_none_or(|(_, blen)| len < blen) {
                best_draining = Some((h, len));
            }
        }

        // Tier 1: best-fit non-draining fuller heap (`rem <= len < drain_threshold`).
        if let Some((h, _)) = best_fuller {
            return Some(h);
        }
        // Under pressure allow at most one extra chunk to protect an almost empty
        // preferred heap. Only reuse cooled tiles of the same class. No live remaps.
        if let Some(h) = draining_preferred {
            if top_fuller_len >= 2 && top_fuller[0].1.saturating_add(top_fuller[1].1) >= rem {
                return Some(top_fuller[0].0);
            }
            return Some(h);
        }
        // Tier 2: pack across <= `max_pack_heaps` non-draining fuller heaps if they cover `rem`
        // (or across all non-draining fuller heaps when pressure compaction is active so scattered
        // holes drain before touching nearly-empty `>= 3/4` free draining heaps).
        if pack_all_fuller && fuller_free_sum >= rem {
            if let Some((h, _)) = largest_fuller {
                return Some(h);
            }
        }
        if top_fuller_len > 0 {
            let fuller_sum: usize = top_fuller[..top_fuller_len]
                .iter()
                .fold(0usize, |acc, &(_, l)| acc.saturating_add(l));
            if fuller_sum >= rem {
                return Some(top_fuller[0].0);
            }
        }
        // Tier 3: best-fit non-empty draining heap (`rem <= len < pool_pages`).
        if let Some((h, _)) = best_draining {
            return Some(h);
        }
        // Tier 4: pack partial heaps (`0 < len < pool_pages`) if they together cover `rem`,
        // leaving completely-empty heaps untouched so they seal cleanly.
        if partial_free_sum >= rem {
            if let Some((h, _)) = fewest_partial {
                return Some(h);
            }
        }
        // Tier 5: reuse one completely-empty heap in a single contiguous chunk when `rem` fits.
        if let Some(h) = first_empty {
            if full_heap > 0 && rem <= full_heap {
                return Some(h);
            }
        }
        // Tier 6: compact fallback across any live non-empty class heap.
        compact_any.map(|(h, _)| h)
    }

    /// Allocate `count` tiles in one allocation class, preferring a single fuller heap and
    /// ascending contiguous offsets while keeping draining and empty heaps uncontaminated so they
    /// can seal. `make_heap` allocates a new backing pool heap when the class has no free tiles.
    /// On failure, any tiles already taken are returned untouched.
    pub(super) fn take_batch(
        &mut self,
        count: usize,
        preferred: Option<u32>,
        evictable: bool,
        now: std::time::Instant,
        pool_pages: u32,
        make_heap: impl FnMut() -> Option<u32>,
    ) -> Option<Vec<Tile>> {
        let max_pack_heaps =
            if local_budget::local_over_budget_active()
                || local_budget::hard_reclaim_active()
                || (super::compact_enabled() && local_budget::local_pressure_active())
                || super::super::governor::level() >= super::super::governor::Level::Soft
            {
                Self::PRESSURE_PACK_HEAPS
            } else {
                Self::STEADY_PACK_HEAPS
            };
        self.take_batch_with_pack_limit(count, preferred, evictable, now, pool_pages, max_pack_heaps, make_heap)
    }

    pub(super) fn take_batch_with_pack_limit(
        &mut self,
        count: usize,
        preferred: Option<u32>,
        evictable: bool,
        now: std::time::Instant,
        pool_pages: u32,
        max_pack_heaps: usize,
        mut make_heap: impl FnMut() -> Option<u32>,
    ) -> Option<Vec<Tile>> {
        if count == 0 {
            return Some(Vec::new());
        }
        self.drain_cooling(now);
        let mut out = Vec::with_capacity(count);
        let pack_all_fuller = max_pack_heaps >= Self::PRESSURE_PACK_HEAPS && super::compact_enabled();
        let mut chunks_used = 0usize;
        while out.len() < count {
            let rem = count - out.len();
            let pack_budget = max_pack_heaps.saturating_sub(chunks_used);
            // After deliberately bypassing a draining preferred heap do not prefer
            // it again for the tail of the same request.
            let hint = if chunks_used > 0 && max_pack_heaps >= Self::PRESSURE_PACK_HEAPS { None } else { preferred };
            let h = match self.pick_heap_for_pool_with_pack_all(rem, hint, evictable, pool_pages, pack_budget, pack_all_fuller) {
                Some(h) => h,
                None => {
                    let Some(new_h) = make_heap() else {
                        self.return_tiles(&out);
                        return None;
                    };
                    self.add_heap_at(new_h, pool_pages, evictable);
                    new_h as usize
                }
            };
            chunks_used = chunks_used.saturating_add(1);
            if self.dirty_sort[h] {
                self.free_by_heap[h].sort_unstable_by(|a, b| b.cmp(a));
                self.dirty_sort[h] = false;
            }
            let free = &mut self.free_by_heap[h];
            let take = rem.min(free.len());
            for _ in 0..take {
                let t = free.pop().unwrap();
                out.push((h as u32, t));
            }
            self.free_total -= take;
        }
        Some(out)
    }
}

pub(super) enum PoolHeapAlloc {
    Heap(ID3D12Heap),
    RefusedBudget,
    FailedOom,
}

pub(super) enum BindOutcome {
    Bound(Vec<usize>, Vec<(usize, usize)>),
    RefusedBudget,
    Failed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PoolBudgetPolicy {
    /// Normal budget gate: refuse when over soft local ceiling or total OS residency ceiling.
    Normal,
    /// Emergency 1-tile coarse-tail gate for a lazy-level texture with zero resident mips: allows
    /// up to `COARSE_TAIL_RESERVE_MAX_BYTES` (32 MiB) over soft local ceiling while strictly
    /// respecting OS hard local budget and total OS residency.
    CoarseTailEmergency,
    /// Non-refusable (hot GPU-owned RT/DS/UAV target remap): wake reclaim if over ceiling, then
    /// proceed and account via `note_default_alloc`.
    Bypass,
}

/// Allocate one default pool heap of `pool_pages` 64 KiB tiles for `Pages`.
pub(super) unsafe fn alloc_pool_heap_with_policy(
    dev: &ID3D12Device,
    pool_pages: u32,
    policy: PoolBudgetPolicy,
) -> PoolHeapAlloc {
    let allow_budget_refusal = policy != PoolBudgetPolicy::Bypass;
    #[cfg(test)]
    if allow_budget_refusal && TEST_FORCE_POOL_REFUSAL.with(|c| c.get()) {
        return PoolHeapAlloc::RefusedBudget;
    }
    let alloc_bytes = pool_pages as u64 * PAGE as u64;
    let reserve_res = match policy {
        PoolBudgetPolicy::CoarseTailEmergency => local_budget::reserve_coarse_tail(dev, alloc_bytes),
        PoolBudgetPolicy::Normal | PoolBudgetPolicy::Bypass => local_budget::reserve(dev, alloc_bytes),
    };
    let reservation = match reserve_res {
        Ok(r) => Some(r),
        Err(refusal) => {
            if allow_budget_refusal {
                if let Some(log) = refusal.log_refusal {
                    let suppressed = if log.suppressed > 0 {
                        format!(", {} suppressed", log.suppressed)
                    } else {
                        String::new()
                    };
                    crate::xlog_warn!(
                        "D3D12.X: no video memory for more pages of title textures ({}; refusal #{}{suppressed})",
                        refusal.reason.describe(alloc_bytes),
                        log.refusals,
                    );
                }
                return PoolHeapAlloc::RefusedBudget;
            }
            None
        }
    };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: alloc_bytes,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        // every kind of texture (resource heap tier 2: the only flags for both)
        Flags: D3D12_HEAP_FLAG_NONE,
    };
    let _driver = part(Part::Driver);
    let mut heap: Option<ID3D12Heap> = None;
    if let Err(e) = super::super::title_textures::own_work(|| dev.CreateHeap(&desc, &mut heap)) {
        crate::xlog_warn!("D3D12.X: no video memory for more pages of title textures ({e})");
        return PoolHeapAlloc::FailedOom;
    }
    match heap {
        Some(h) => {
            match reservation {
                Some(r) => r.commit(alloc_bytes),
                None => local_budget::note_default_alloc(dev, alloc_bytes),
            }
            PoolHeapAlloc::Heap(h)
        }
        None => PoolHeapAlloc::FailedOom,
    }
}

/// Allocate one default pool heap of `pool_pages` 64 KiB tiles for `Pages` (budget-refusable).
pub(super) unsafe fn alloc_pool_heap(dev: &ID3D12Device, pool_pages: u32) -> PoolHeapAlloc {
    alloc_pool_heap_with_policy(dev, pool_pages, PoolBudgetPolicy::Normal)
}

/// Backing 64 MiB default heaps for `Pages`, supporting slot reuse when completely empty heaps
/// are reclaimed back to local VRAM. `len()` reports the count of live heaps.
pub(super) struct PoolHeaps {
    pub(super) slots: Vec<Option<ID3D12Heap>>,
    pub(super) free_slots: Vec<u32>,
    pub(super) live: usize,
}

impl PoolHeaps {
    pub(super) fn new() -> Self {
        Self { slots: Vec::new(), free_slots: Vec::new(), live: 0 }
    }

    pub(super) fn len(&self) -> usize {
        self.live
    }

    pub(super) fn push_heap(&mut self, heap: ID3D12Heap) -> u32 {
        self.live += 1;
        if let Some(idx) = self.free_slots.pop() {
            debug_assert!(self.slots[idx as usize].is_none());
            self.slots[idx as usize] = Some(heap);
            idx
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(Some(heap));
            idx
        }
    }

    fn take_heap(&mut self, idx: u32) -> Option<ID3D12Heap> {
        let h = self.slots.get_mut(idx as usize)?.take()?;
        self.live -= 1;
        self.free_slots.push(idx);
        Some(h)
    }

    /// The live heap at `idx` (None: reclaimed or never made).
    pub(super) fn get(&self, idx: usize) -> Option<&ID3D12Heap> {
        self.slots.get(idx).and_then(Option::as_ref)
    }
}

impl std::ops::Index<usize> for PoolHeaps {
    type Output = ID3D12Heap;
    fn index(&self, idx: usize) -> &Self::Output {
        self.slots[idx].as_ref().expect("live VRAM pool heap")
    }
}

pub(super) fn keep_spare_pools() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("UCL_VRAM_KEEP_SPARE_POOLS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1)
    })
}

/// A superseded texture whose NULL mapping is held until work submitted before it has finished.
pub(super) struct HeldUnmap {
    pub(super) res: ID3D12Resource,
    pub(super) total: u32,
    pub(super) used: Vec<usize>,
    pub(super) used_extra: Vec<(usize, usize)>,
    pub(super) level_tiles: Vec<(Vec<usize>, Vec<(usize, usize)>)>,
    /// Completion marks for every relevant title or upload queue.
    pub(super) marks: Vec<(ID3D12Fence, u64)>,
    /// Its pages cool at once (`unmap_superseded`), or stay for `IDLE` with what they hold
    /// (`unmap_superseded_target`).
    pub(super) immediate_cool: bool,
}

/// Total `HeldUnmap` entries across all devices' `Pages::held_unmaps`. Keeps
/// `held_unmap_completions` lock-free when no superseded textures are awaiting fence completion.
pub(super) static HELD_UNMAPS_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(super) fn held_unmaps_count_for_test() -> usize {
    HELD_UNMAPS_COUNT.load(std::sync::atomic::Ordering::Acquire)
}

/// Monotonic generation bumped whenever `Pages` creation, a tile mapping/unmapping (`pages.value`),
/// a physical-page remap (`REMAP_SEQ`), a queued `HeldUnmap`, or a `mapped_dirty` insertion
/// introduces work that a queue must observe via `before_execute` before uploading into placed
/// textures. Starts at 1 so `0` means unsynchronized.
static SUBMIT_WORK_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[inline]
pub(super) fn bump_submit_work_gen() {
    SUBMIT_WORK_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
}

#[inline]
pub(super) fn current_submit_work_gen() -> u64 {
    SUBMIT_WORK_GEN.load(std::sync::atomic::Ordering::Acquire)
}

/// Thin `Vec<T>` wrapper for `Pages::held_unmaps` that keeps `HELD_UNMAPS_COUNT` strictly in sync
/// across every push, removal, clear, and drop, and bumps `SUBMIT_WORK_GEN` on every push so
/// `before_execute_for_upload`'s fast path cannot skip flushing newly queued held unmaps.
pub(super) struct HeldUnmapList<T = HeldUnmap>(Vec<T>);

impl<T> HeldUnmapList<T> {
    pub(super) fn new() -> Self {
        Self(Vec::new())
    }

    pub(super) fn push(&mut self, item: T) {
        self.0.push(item);
        HELD_UNMAPS_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
        bump_submit_work_gen();
    }

    pub(super) fn swap_remove(&mut self, index: usize) -> T {
        let item = self.0.swap_remove(index);
        HELD_UNMAPS_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Release);
        item
    }

    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        let n = self.0.len();
        if n > 0 {
            self.0.clear();
            HELD_UNMAPS_COUNT.fetch_sub(n, std::sync::atomic::Ordering::Release);
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    pub(super) fn iter(&self) -> std::slice::Iter<'_, T> {
        self.0.iter()
    }
}

impl<T> Drop for HeldUnmapList<T> {
    fn drop(&mut self) {
        let n = self.0.len();
        if n > 0 {
            HELD_UNMAPS_COUNT.fetch_sub(n, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Thin `HashSet<usize>` wrapper for `Pages::mapped_dirty` that bumps `SUBMIT_WORK_GEN` on every
/// insertion so `before_execute_for_upload`'s generation fast path can never skip retrying a
/// newly dirtied target (including when cancelling a `phys_dirty` `HeldUnmap`).
pub(super) struct MappedDirtySet(HashSet<usize>);

impl MappedDirtySet {
    pub(super) fn new() -> Self {
        Self(HashSet::new())
    }

    pub(super) fn insert(&mut self, key: usize) -> bool {
        let inserted = self.0.insert(key);
        bump_submit_work_gen();
        inserted
    }

    pub(super) fn remove(&mut self, key: &usize) -> bool {
        self.0.remove(key)
    }

    pub(super) fn contains(&self, key: &usize) -> bool {
        self.0.contains(key)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn iter(&self) -> std::collections::hash_set::Iter<'_, usize> {
        self.0.iter()
    }
}

impl<'a> IntoIterator for &'a MappedDirtySet {
    type Item = &'a usize;
    type IntoIter = std::collections::hash_set::Iter<'a, usize>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

pub(super) fn all_marks_complete<F>(marks: &[(F, u64)], mut completed: impl FnMut(&F) -> u64) -> bool {
    marks.iter().all(|(fence, value)| completed(fence) >= *value)
}

/// The title's pages of video memory for tiled textures (see the module's comment).
pub(super) struct Pages {
    pub(super) queue: ID3D12CommandQueue,
    /// signalled after each mapping; title queues wait for it before their next work
    pub(super) fence: ID3D12Fence,
    pub(super) value: u64,
    /// D3D12_TILED_RESOURCES_TIER supported by this device (`>= 1`)
    pub(super) tiled_tier: i32,
    /// Contiguous pre-zeroed heap (`(heap, tile_count)`, up to 4 MiB = 64 tiles) shared by
    /// unpopulated mip levels of read-only sampled textures on Tier-1 hosts that require explicit
    /// zero-tile binding (`!tier1_null_tiles_safe()`). `None` when unbound `NULL` ranges already
    /// map to a driver-managed 2 MiB zero block (preserving 2 MiB superpages).
    pub(super) zero_heap: Option<(ID3D12Heap, u32)>,
    /// True when Tier-1 lazy read-only sampled textures are enabled (either via intact NULL/zero-block
    /// superpages or via an explicit `zero_heap`).
    pub(super) tier1_lazy_enabled: bool,
    /// Shared pre-zeroed `DEFAULT` heap `(heap, bytes)` used to host 4x4 placed placeholder
    /// textures under `UCL_VRAM_DEFERRED_LAZY=1` (reuses `zero_heap` when present, else allocates
    /// a single 1 MiB..64 KiB zeroed heap once per device).
    pub(super) placeholder_heap: Option<(ID3D12Heap, u64)>,
    /// Cached `GetResourceAllocationInfo` byte sizes for 4x4 deferred placeholders keyed by
    /// `(DXGI_FORMAT, array_size)`.
    pub(super) placeholder_size_cache: std::collections::HashMap<(i32, u16), u64>,
    /// pages (64 KiB each) per backing pool heap
    pub(super) pool_pages: u32,
    /// idle/cooling target-pool slack cap (`UCL_TARGET_SLACK_CAP_MB`, bytes; `0` = unbounded)
    pub(super) target_slack_cap_bytes: usize,
    /// minimum sampled-texture bytes to use reserved pages unless aliasing an existing page
    pub(super) sampled_min_bytes: u64,
    /// per-device timestamp of the last periodic reclaim check
    pub(super) last_reclaim: std::time::Instant,
    /// pool heaps by `Tile` index (a reclaimed one's slot is empty, as `TilePool::live` has it)
    pub(super) pools: PoolHeaps,
    pub(super) pool: TilePool,
    /// title page address → its video memory
    pub(super) pages: std::collections::HashMap<usize, Page>,
    /// page keys in `pages` currently backed for a GPU-owned target (RT/DS/UAV): sampled textures
    /// aliasing these pages must bind eagerly rather than staying on lazy zero tiles.
    pub(super) gpu_pages: HashSet<usize>,
    /// extra / sub-64 KiB tiles keyed by `(va, tile_index)` so repeated placements at the same
    /// address share them without aliasing unrelated addresses
    pub(super) extra_pages: std::collections::HashMap<(usize, usize), Page>,
    /// pages of both maps whose last user went, oldest first, with when (`sweep_idle`)
    pub(super) idle: std::collections::VecDeque<(PageKey, std::time::Instant)>,
    /// resource → its mapping metadata and currently held pages / extra keys
    pub(super) targets: std::collections::HashMap<usize, Target>,
    /// 64 MiB VA bucket (`addr >> TARGET_VA_BUCKET_SHIFT`) -> target keys overlapping that bucket
    /// (for both `va` and `raw_va` spans) so `collect_remap_candidates` visits O(bucket) targets
    /// instead of scanning all 13k+ live targets on every physical remap.
    pub(super) target_va_buckets: std::collections::HashMap<usize, Vec<usize>>,
    /// resource → physical-aliasing metadata (`raw_va`, `placement_key`, `adopted`, `phys_dirty`)
    pub(super) alias_meta: std::collections::HashMap<usize, TargetAliasMeta>,
    /// mapped targets whose physical-remap rebind failed (e.g. budget refusal) and must be retried
    pub(super) mapped_dirty: MappedDirtySet,
    /// `local_budget::reclaim_open_epoch()` at which `mapped_dirty` last encountered a budget
    /// refusal; retries pause until a reclaim opens headroom (`cur_epoch != retry_epoch`),
    /// local headroom returns, or the bounded retry cooldown expires.
    pub(super) mapped_dirty_retry_epoch: Option<u64>,
    /// Timestamp when `mapped_dirty_retry_epoch` was latched (`None` before any pause).
    pub(super) mapped_dirty_retry_at: Option<std::time::Instant>,
    /// Whether local VRAM exceeded ceiling (`local_over_budget_active || hard_reclaim_active`)
    /// when `mapped_dirty_retry_epoch` was latched.
    pub(super) mapped_dirty_retry_was_over_ceiling: bool,
    /// last `REMAP_SEQ` processed for this device
    pub(super) last_remap_seq: u64,
    /// queue → the fence value it last waited for
    pub(super) waited: std::collections::HashMap<usize, u64>,
    /// Superseded mappings waiting for all pre-existing queue work to finish.
    pub(super) held_unmaps: HeldUnmapList,
    /// cached `reservable()` answers for `(DXGI_FORMAT, SampleCount)` on this device
    pub(super) reservable_cache: std::collections::HashMap<(i32, u32), bool>,
    /// idle reserved sampled textures kept for reuse by `(desc, state)` (#1268)
    pub(super) reserved_pool: ReservedPool,
    /// retired reserved textures held until the tile-mapping queue passes their unmap fence mark
    pub(super) pending_recycles: std::collections::VecDeque<PendingRecycle>,
    /// reusable scratch buffers for `map()`
    pub(super) scratch_heaps: Vec<u32>,
    pub(super) scratch_flags: Vec<D3D12_TILE_RANGE_FLAGS>,
    pub(super) scratch_offsets: Vec<u32>,
    pub(super) scratch_counts: Vec<u32>,
    /// Newly created pool heaps awaiting unlocked `SetResidencyPriority` after `PAGES` unlocks
    /// (`UCL_RESIDENCY_PRIORITY=1`).
    pub(super) pending_priorities: Vec<(ID3D12Heap, super::super::residency_priority::ResidencyTier)>,
}

// D3D12 objects are free-threaded
unsafe impl Send for Pages {}

/// device raw pointer → its pages (None inside: tiled resources unsupported or disabled on this device)
pub(super) static PAGES: Mutex<std::collections::BTreeMap<usize, Option<Pages>>> = Mutex::new(std::collections::BTreeMap::new());

/// `DEFERRED`, as `lock_pages`.
pub(super) fn lock_deferred() -> std::sync::MutexGuard<'static, Option<HashMap<usize, DeferredEntry>>> {
    within(Part::OtherWait, || DEFERRED.lock().unwrap())
}

/// `PAGES`, its wait counted (`texture_cost`): for what a title's texture needs of it.
pub(super) fn lock_pages() -> std::sync::MutexGuard<'static, std::collections::BTreeMap<usize, Option<Pages>>> {
    within(Part::PagesWait, || PAGES.lock().unwrap())
}

/// Preferred tile counts for the Tier-1 shared contiguous zero heap (4 MiB down to 64 KiB).
/// A 4 MiB (64-tile) heap covers up to a 2048x2048 BC7 mip 0 in a single contiguous range so
/// vkd3d-proton emits whole-subresource binds and the kernel coalesces adjacent tile mappings.
const ZERO_HEAP_TILES_CHOICES: [u32; 4] = [64, 32, 16, 1];
/// Preferred tile counts for the shared deferred-lazy placeholder zero heap (1 MiB down to 64 KiB).
const PLACEHOLDER_HEAP_TILES_CHOICES: [u32; 3] = [16, 4, 1];
/// Transient staging upload buffer cap used once at device init to clear the zero heap.
const ZERO_UPLOAD_BYTES: usize = 1 << 20;

/// Populate `flags`, `offsets`, and `counts` for mapping `n` unpopulated tiles onto a shared zero
/// heap containing `zero_tiles` contiguous zeroed 64 KiB tiles. When `zero_tiles > 1`, emits
/// contiguous `D3D12_TILE_RANGE_FLAG_NONE` chunks (offset 0, count <= `zero_tiles`) so the Vulkan
/// layer and kernel can coalesce each chunk into one VM map entry; when `zero_tiles <= 1`, falls
/// back to a single `REUSE_SINGLE_TILE` range.
pub(super) fn fill_zero_tile_ranges(
    n: u32,
    zero_tiles: u32,
    flags: &mut Vec<D3D12_TILE_RANGE_FLAGS>,
    offsets: &mut Vec<u32>,
    counts: &mut Vec<u32>,
) {
    flags.clear();
    offsets.clear();
    counts.clear();
    if n == 0 {
        return;
    }
    if zero_tiles <= 1 {
        flags.push(D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE);
        offsets.push(0);
        counts.push(n);
        return;
    }
    let mut rem = n;
    while rem > 0 {
        let take = rem.min(zero_tiles);
        flags.push(D3D12_TILE_RANGE_FLAG_NONE);
        offsets.push(0);
        counts.push(take);
        rem -= take;
    }
}

/// Allocate a contiguous default heap from `choices` (in 64 KiB tiles, falling back gracefully to
/// smaller sizes) and explicitly zero it on the GPU.
unsafe fn alloc_zero_tile_heap_with(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: &mut u64,
    choices: &[u32],
) -> Option<(ID3D12Heap, u32)> {
    if !tier2(dev) {
        return None;
    }
    let mut chosen: Option<(ID3D12Heap, u32)> = None;
    for &tiles in choices {
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: tiles as u64 * PAGE as u64,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut heap: Option<ID3D12Heap> = None;
        if super::super::title_textures::own_work(|| dev.CreateHeap(&heap_desc, &mut heap)).is_ok() {
            if let Some(h) = heap {
                chosen = Some((h, tiles));
                break;
            }
        }
    }
    let (heap, tiles) = chosen?;
    let total_bytes = tiles as u64 * PAGE as u64;
    let upload_bytes = (total_bytes as usize).min(ZERO_UPLOAD_BYTES);
    let dst_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: total_bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut dst: Option<ID3D12Resource> = None;
    super::super::title_textures::own_work(|| {
        dev.CreatePlacedResource(&heap, 0, &dst_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut dst)
    })
    .ok()?;
    let dst = dst?;
    let src_desc = D3D12_RESOURCE_DESC { Width: upload_bytes as u64, ..dst_desc };
    let mut src: Option<ID3D12Resource> = None;
    super::super::title_textures::own_work(|| {
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &src_desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut src,
        )
    })
    .ok()?;
    let src = src?;
    let mut mapped: *mut c_void = std::ptr::null_mut();
    src.Map(0, None, Some(&mut mapped)).ok()?;
    std::ptr::write_bytes(mapped as *mut u8, 0, upload_bytes);
    src.Unmap(0, None);
    let alloc: ID3D12CommandAllocator = super::super::title_textures::own_work(|| dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)).ok()?;
    let list: ID3D12GraphicsCommandList = super::super::title_textures::own_work(|| dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)).ok()?;
    let mut done = 0u64;
    while done < total_bytes {
        let chunk = (total_bytes - done).min(upload_bytes as u64);
        list.CopyBufferRegion(&dst, done, &src, 0, chunk);
        done += chunk;
    }
    list.Close().ok()?;
    let cmd: ID3D12CommandList = list.cast().ok()?;
    super::super::real::native_queue_execute(queue, &cmd);
    *value += 1;
    super::super::real::native_queue_signal(queue, fence, *value).ok()?;
    crate::gpu::fence::wait(fence, *value, dev, None, 5_000).ok()?;
    Some((heap, tiles))
}

/// Allocate a contiguous default heap (up to 4 MiB = 64 tiles, falling back gracefully to smaller
/// sizes down to 64 KiB) and explicitly zero it on the GPU so Tier-1 read-only sampled textures
/// can bind unpopulated mip-level tiles in contiguous coalescable runs.
unsafe fn alloc_zero_tile_heap(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: &mut u64,
) -> Option<(ID3D12Heap, u32)> {
    alloc_zero_tile_heap_with(dev, queue, fence, value, &ZERO_HEAP_TILES_CHOICES)
}

/// Lazily allocate the shared deferred placeholder zero heap outside `PAGES.lock()` when
/// `deferred_lazy_enabled()` is activated after `Pages::new` already ran (e.g. unit tests).
pub(super) unsafe fn ensure_placeholder_heap(dev: &ID3D12Device, dev_key: usize) -> Option<(ID3D12Heap, u64)> {
    let queue = {
        let g = lock_pages();
        let pages = g.get(&dev_key)?.as_ref()?;
        if let Some((ref h, bytes)) = pages.placeholder_heap {
            return Some((h.clone(), bytes));
        }
        if let Some((ref h, tiles)) = pages.zero_heap {
            return Some((h.clone(), tiles as u64 * PAGE as u64));
        }
        pages.queue.clone()
    };
    let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
    let mut val = 0u64;
    let (heap, tiles) = alloc_zero_tile_heap_with(dev, &queue, &fence, &mut val, &PLACEHOLDER_HEAP_TILES_CHOICES)?;
    let bytes = tiles as u64 * PAGE as u64;
    let mut g = lock_pages();
    if let Some(Some(pages)) = g.get_mut(&dev_key) {
        if let Some((ref existing, existing_bytes)) = pages.placeholder_heap {
            return Some((existing.clone(), existing_bytes));
        }
        pages.placeholder_heap = Some((heap.clone(), bytes));
    }
    Some((heap, bytes))
}

#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn create_mapping_queue_for_test(dev: &ID3D12Device) -> bool {
    let Some(pages) = Pages::new(dev) else {
        return false;
    };
    if pages.value > 0 {
        let _ = crate::gpu::fence::wait(&pages.fence, pages.value, dev, None, 5000);
    }
    drop(pages);
    true
}

impl Pages {
    pub(super) unsafe fn new(dev: &ID3D12Device) -> Option<Pages> {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut c_void, std::mem::size_of_val(&o) as u32).ok()?;
        let tiled_tier = o.TiledResourcesTier.0;
        let min_tier = if tier1_pages_enabled() {
            D3D12_TILED_RESOURCES_TIER_1.0
        } else {
            D3D12_TILED_RESOURCES_TIER_2.0
        };
        if tiled_tier < min_tier {
            crate::xlog_info!("D3D12.X: tiled resources tier {tiled_tier}: GPU-owned textures in arenas");
            return None;
        }
        let queue: ID3D12CommandQueue = super::super::title_textures::own_work(|| dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())).ok()?;
        let _ = queue.SetName(windows::core::w!("ucl vram tile-mapping queue"));
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        let mut value = 0u64;
        let under_wine = crate::util::under_wine();
        let null_safe = tiled_tier < D3D12_TILED_RESOURCES_TIER_2.0 && level_pages() && tier1_null_tiles_safe();
        let zero_heap = if tiled_tier < D3D12_TILED_RESOURCES_TIER_2.0 && level_pages() && !null_safe {
            alloc_zero_tile_heap(dev, &queue, &fence, &mut value)
        } else {
            None
        };
        let tier1_lazy_enabled = null_safe || zero_heap.is_some();
        let placeholder_heap = if deferred_lazy_enabled() {
            zero_heap
                .as_ref()
                .map(|(h, tiles)| (h.clone(), *tiles as u64 * PAGE as u64))
                .or_else(|| {
                    alloc_zero_tile_heap_with(dev, &queue, &fence, &mut value, &PLACEHOLDER_HEAP_TILES_CHOICES)
                        .map(|(h, tiles)| (h, tiles as u64 * PAGE as u64))
                })
        } else {
            None
        };
        let pool_pages = resolved_pool_pages_for(Some(dev));
        let target_slack_cap_bytes = resolved_target_slack_cap_bytes_for(Some(dev));
        if target_slack_cap_bytes > 0 {
            crate::xlog_info!(
                "D3D12.X: target-pool slack cap {} MiB (UCL_TARGET_SLACK_CAP_MB)",
                target_slack_cap_bytes >> 20,
            );
        }
        let sampled_min_bytes = sampled_pages_min_bytes_for(
            std::env::var("UCL_VRAM_SAMPLED_PAGES_MIN_KB").ok().as_deref(),
            tiled_tier,
            under_wine,
        );
        let pool_mb = (pool_pages as usize * PAGE) >> 20;
        if tiled_tier < D3D12_TILED_RESOURCES_TIER_2.0 {
            let (lazy_min, lazy_high) = resolved_tier1_lazy_min_bytes();
            let sampled_policy = if sampled_min_bytes == u64::MAX && null_safe {
                let cap = resolved_tier1_lazy_max_textures();
                format!(
                    "aliasing + >={} KiB 2D/array lazy (high >={} KiB, cap {}, intact 2 MiB zero-block superpages)",
                    lazy_min >> 10,
                    lazy_high >> 10,
                    cap,
                )
            } else if let (u64::MAX, Some((_, zero_tiles))) = (sampled_min_bytes, zero_heap.as_ref()) {
                let cap = resolved_tier1_lazy_max_textures();
                let zero_kb = (*zero_tiles as usize * PAGE) >> 10;
                format!(
                    "aliasing + >={} KiB 2D/array lazy (high >={} KiB, cap {}, shared {} KiB contiguous zero heap)",
                    lazy_min >> 10,
                    lazy_high >> 10,
                    cap,
                    zero_kb,
                )
            } else if sampled_min_bytes == u64::MAX {
                "aliasing only".to_string()
            } else {
                format!("min {} KiB unless aliasing", sampled_min_bytes >> 10)
            };
            crate::xlog_info!(
                "D3D12.X: textures in title memory: tiled resources tier {tiled_tier} on 64 KiB pages ({pool_mb} MiB pools; 2D color textures fully mapped, sampled {sampled_policy}, depth/3D in arenas)"
            );
        } else {
            crate::xlog_info!(
                "D3D12.X: textures in title memory: tiled resources on 64 KiB pages of video memory, one per page of the title's ({pool_mb} MiB pools)"
            );
        }
        bump_submit_work_gen();
        Some(Pages {
            queue,
            fence,
            value,
            tiled_tier,
            zero_heap,
            tier1_lazy_enabled,
            placeholder_heap,
            placeholder_size_cache: std::collections::HashMap::new(),
            pool_pages,
            target_slack_cap_bytes,
            sampled_min_bytes,
            last_reclaim: std::time::Instant::now(),
            pools: PoolHeaps::new(),
            pool: TilePool::new(),
            pages: std::collections::HashMap::new(),
            gpu_pages: HashSet::new(),
            extra_pages: std::collections::HashMap::new(),
            idle: std::collections::VecDeque::new(),
            targets: std::collections::HashMap::new(),
            target_va_buckets: std::collections::HashMap::new(),
            alias_meta: std::collections::HashMap::new(),
            mapped_dirty: MappedDirtySet::new(),
            mapped_dirty_retry_epoch: None,
            mapped_dirty_retry_at: None,
            mapped_dirty_retry_was_over_ceiling: false,
            last_remap_seq: current_remap_seq(),
            waited: std::collections::HashMap::new(),
            held_unmaps: HeldUnmapList::new(),
            reservable_cache: std::collections::HashMap::new(),
            reserved_pool: ReservedPool::new(reserved_pool_cap_for(under_wine)),
            pending_recycles: std::collections::VecDeque::new(),
            scratch_heaps: Vec::new(),
            scratch_flags: Vec::new(),
            scratch_offsets: Vec::new(),
            scratch_counts: Vec::new(),
            pending_priorities: Vec::new(),
        })
    }

    pub(super) fn take_pending_priorities(
        &mut self,
    ) -> Vec<(ID3D12Heap, super::super::residency_priority::ResidencyTier)> {
        if self.pending_priorities.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut self.pending_priorities)
        }
    }

    /// Current target-pool slack including cooling tiles (`pools - active_pages - empty_heaps`,
    /// matching `memory_report`'s `target slack incl cooling`).
    pub(super) fn target_slack_bytes(&self) -> usize {
        let pool_pages = self.pool_pages as usize;
        let pools = self.pools.len().saturating_mul(pool_pages).saturating_mul(PAGE);
        let active_pages = self.pages.len().saturating_add(self.extra_pages.len()).saturating_mul(PAGE);
        let empty = self
            .pool
            .free_by_heap
            .iter()
            .zip(&self.pool.live)
            .filter(|(tiles, live)| **live && tiles.len() == pool_pages)
            .count()
            .saturating_mul(pool_pages)
            .saturating_mul(PAGE);
        pools.saturating_sub(active_pages).saturating_sub(empty)
    }

    /// Bytes by which current target-pool slack (including cooling + idle pages) exceeds
    /// `target_slack_cap_bytes` (`0` when capped off or within cap).
    pub(super) fn target_slack_excess_bytes(&self) -> usize {
        if self.target_slack_cap_bytes == 0 {
            return 0;
        }
        let slack = self.target_slack_bytes();
        let idle = self.idle.len().saturating_mul(PAGE);
        slack.saturating_add(idle).saturating_sub(self.target_slack_cap_bytes)
    }

    #[inline]
    pub(super) fn target_slack_over_cap(&self) -> bool {
        self.target_slack_excess_bytes() > 0
    }

    /// Pages no resource used for `idle_age` go back to the pools.
    pub(super) fn sweep_with_idle(&mut self, now: std::time::Instant, idle_age: std::time::Duration) -> usize {
        let swept = sweep_idle_with_age(&mut self.idle, &mut self.pages, &mut self.extra_pages, &mut self.pool.cooling, now, idle_age);
        if swept > 0 && !self.gpu_pages.is_empty() {
            self.gpu_pages.retain(|k| self.pages.contains_key(k));
        }
        swept
    }

    /// Pages no resource used for `IDLE` go back to the pools.
    pub(super) fn sweep(&mut self, now: std::time::Instant) {
        let _ = self.sweep_with_idle(now, IDLE);
    }

    /// Sweep expired idle pages (past `idle_age`), drain cooled tiles, and reclaim any completely
    /// empty pool heaps (above `keep_spare`), preserving each heap's `evictable` class for rollback
    /// on signal failure.
    pub(super) fn sweep_and_reclaim_with_policy(
        &mut self,
        now: std::time::Instant,
        idle_age: std::time::Duration,
        keep_spare: usize,
    ) -> Vec<ReclaimedPoolHeap> {
        let _ = self.sweep_with_idle(now, idle_age);
        self.pool.drain_cooling(now);
        self.reclaim_empty_heaps_with_class(keep_spare)
    }

    /// Reclaim completely empty pool heaps above `keep_spare` without draining unexpired cooling
    /// tiles, preserving each heap's `evictable` class so failed retirement signalling can restore it.
    pub(super) fn reclaim_empty_heaps_with_class(&mut self, keep_spare: usize) -> Vec<ReclaimedPoolHeap> {
        let reclaimed_ids = self.pool.reclaim_empty_heaps_with_class(keep_spare, self.pool_pages);
        let pool_bytes = self.pool_pages as u64 * PAGE as u64;
        let mut dropped = Vec::with_capacity(reclaimed_ids.len());
        for (idx, evictable) in reclaimed_ids {
            if let Some(heap) = self.pools.take_heap(idx) {
                dropped.push(ReclaimedPoolHeap { heap, bytes: pool_bytes, evictable });
            }
        }
        dropped
    }

    /// Restore pool heaps detached for retirement after a queue signal failure, keeping each heap's
    /// exact `evictable` class and tile count intact.
    pub(super) fn restore_pool_heaps(&mut self, heaps: Vec<ReclaimedPoolHeap>) {
        for ReclaimedPoolHeap { heap, evictable, .. } in heaps {
            let slot = self.pools.push_heap(heap);
            self.pool.add_heap_at(slot, self.pool_pages, evictable);
        }
    }

    /// Pressure reclaim after all GPU work submitted before `cutoff` has completed: immediately
    /// sweeps idle pages stamped `<= cutoff`, drains cooling tiles stamped `<= cutoff`, and
    /// reclaims all completely empty pool heaps (`keep_spare = 0`), preserving each heap's class.
    pub(super) fn force_reclaim_before_class(&mut self, cutoff: std::time::Instant) -> Vec<ReclaimedPoolHeap> {
        sweep_idle_before(&mut self.idle, &mut self.pages, &mut self.extra_pages, &mut self.pool.cooling, cutoff);
        if !self.gpu_pages.is_empty() {
            self.gpu_pages.retain(|k| self.pages.contains_key(k));
        }
        self.pool.drain_cooling_before(cutoff);
        self.reclaim_empty_heaps_with_class(0)
    }

    /// Map every tile of `res` (`tiles[i]`: overall tile i) – one call per pool heap.
    /// `tiles` for the tiles of `res` from the first one of subresource `sub` on.
    pub(super) unsafe fn map(&mut self, res: &ID3D12Resource, sub: u32, tiles: &[Tile]) {
        if tiles.is_empty() {
            return;
        }
        let _tiles = part(Part::Tiles);
        self.scratch_heaps.clear();
        self.scratch_heaps.extend(tiles.iter().map(|t| t.0));
        self.scratch_heaps.sort_unstable();
        self.scratch_heaps.dedup();
        for i in 0..self.scratch_heaps.len() {
            let h = self.scratch_heaps[i];
            // (a tile is only ever of a heap the pool has: `TilePool::reclaim_empty_heaps`)
            let Some(heap) = self.pools.get(h as usize) else { continue };
            let ranges = heap_ranges_trimmed(h, tiles);
            if ranges.is_empty() {
                continue;
            }
            self.scratch_flags.clear();
            self.scratch_offsets.clear();
            self.scratch_counts.clear();
            let mut num_tiles = 0u32;
            for &(mapped, off, count) in &ranges {
                self.scratch_flags.push(if mapped { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_SKIP });
                self.scratch_offsets.push(off);
                self.scratch_counts.push(count);
                num_tiles += count;
            }
            let coord = D3D12_TILED_RESOURCE_COORDINATE { Subresource: sub, ..Default::default() };
            let region = D3D12_TILE_REGION_SIZE { NumTiles: num_tiles, UseBox: false.into(), ..Default::default() };
            let parts = ranges.len() as u64;
            {
                static TILE_MAP_STATS: [std::sync::atomic::AtomicU64; 2] = [
                    std::sync::atomic::AtomicU64::new(0),
                    std::sync::atomic::AtomicU64::new(0),
                ];
                let calls = TILE_MAP_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                let total_parts = TILE_MAP_STATS[1].fetch_add(parts, std::sync::atomic::Ordering::Relaxed) + parts;
                if calls >= 256 && calls.is_power_of_two() {
                    crate::xlog_info!(
                        "D3D12.X: tile mapping parts per call: {total_parts}/{calls} ({:.2} parts/call)",
                        total_parts as f64 / calls as f64,
                    );
                }
            }
            super::super::real::send_tile_mapping(&self.queue, || {
                self.queue.UpdateTileMappings(
                    res,
                    1,
                    Some(&coord),
                    Some(&region),
                    heap,
                    ranges.len() as u32,
                    Some(self.scratch_flags.as_ptr()),
                    Some(self.scratch_offsets.as_ptr()),
                    Some(self.scratch_counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            });
        }
        self.value += 1;
        bump_submit_work_gen();
        let _ = super::super::real::native_queue_signal(&self.queue, &self.fence, self.value);
    }

    /// Unmap every tile of `res` (`D3D12_TILE_RANGE_FLAG_NULL`) so its unshared tiles can return
    /// to the pool even while the title keeps the COM object alive. Returns `true` iff `total > 0`
    /// and the queue fence signal for `self.value` succeeded.
    pub(super) unsafe fn unmap(&mut self, res: &ID3D12Resource, total: u32) -> bool {
        self.unmap_range(res, 0, total)
    }

    /// `unmap` for the `n` tiles of `res` from the first one of subresource `sub` on.
    /// Returns `true` iff `n > 0` and the queue fence signal for `self.value` succeeded.
    pub(super) unsafe fn unmap_range(&mut self, res: &ID3D12Resource, sub: u32, n: u32) -> bool {
        let total = n;
        if total == 0 {
            return false;
        }
        let _tiles = part(Part::Tiles);
        let coord = D3D12_TILED_RESOURCE_COORDINATE { Subresource: sub, ..Default::default() };
        let region = D3D12_TILE_REGION_SIZE { NumTiles: total, UseBox: false.into(), ..Default::default() };
        let flag = D3D12_TILE_RANGE_FLAG_NULL;
        super::super::real::send_tile_mapping(&self.queue, || {
            self.queue.UpdateTileMappings(
                res,
                1,
                Some(&coord),
                Some(&region),
                None,
                1,
                Some(&flag),
                None,
                Some(&total),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        });
        self.value += 1;
        bump_submit_work_gen();
        super::super::real::native_queue_signal(&self.queue, &self.fence, self.value).is_ok()
    }

    /// Map `n` tiles of `res` starting at subresource `sub` to the shared read-only zero heap
    /// (contiguous `D3D12_TILE_RANGE_FLAG_NONE` chunks up to `zero_tiles`, or `REUSE_SINGLE_TILE`
    /// if the zero heap fell back to 1 tile), falling back to `unmap_range` on Tier 2+.
    /// Returns `true` iff `n > 0` and the queue fence signal for `self.value` succeeded.
    pub(super) unsafe fn map_zero_range(&mut self, res: &ID3D12Resource, sub: u32, n: u32) -> bool {
        if n == 0 {
            return false;
        }
        let Some((zero_heap, zero_tiles)) = self.zero_heap.as_ref().map(|(h, t)| (h.clone(), *t)) else {
            return self.unmap_range(res, sub, n);
        };
        let _tiles = part(Part::Tiles);
        let coord = D3D12_TILED_RESOURCE_COORDINATE { Subresource: sub, ..Default::default() };
        let region = D3D12_TILE_REGION_SIZE { NumTiles: n, UseBox: false.into(), ..Default::default() };
        fill_zero_tile_ranges(n, zero_tiles, &mut self.scratch_flags, &mut self.scratch_offsets, &mut self.scratch_counts);
        super::super::real::send_tile_mapping(&self.queue, || {
            self.queue.UpdateTileMappings(
                res,
                1,
                Some(&coord),
                Some(&region),
                &zero_heap,
                self.scratch_flags.len() as u32,
                Some(self.scratch_flags.as_ptr()),
                Some(self.scratch_offsets.as_ptr()),
                Some(self.scratch_counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        });
        self.value += 1;
        bump_submit_work_gen();
        super::super::real::native_queue_signal(&self.queue, &self.fence, self.value).is_ok()
    }

    /// Mark work submitted so far on every active queue with a fresh fence per queue (value `1`).
    /// Called with `PAGES` unlocked so `CreateFence` kernel allocations never block other threads
    /// on `PAGES`. Retirement marks cover queues which stopped accepting signals before this
    /// snapshot. Failure is closed: the mapping stays live.
    pub(super) unsafe fn mark_unmap_with(
        dev: &ID3D12Device,
        queues: &[ID3D12CommandQueue],
        retiring: &[(ID3D12Fence, u64)],
        blocked: bool,
        make_fence: impl FnMut() -> Option<ID3D12Fence>,
    ) -> Option<(Vec<(ID3D12Fence, u64)>, Vec<(usize, ID3D12Fence)>)> {
        if blocked {
            return None;
        }
        let mut marks = Vec::with_capacity(retiring.len() + queues.len());
        for (fence, value) in retiring {
            let mut fence_dev: Option<ID3D12Device> = None;
            fence.GetDevice(&mut fence_dev).ok()?;
            if fence_dev.as_ref().is_some_and(|owner| owner.as_raw() == dev.as_raw()) {
                marks.push((fence.clone(), *value));
            }
        }
        let prepared = super::super::console_heap::prepare_device_queue_fences_with(queues, dev.as_raw(), make_fence)?;
        marks.extend(prepared.iter().map(|(_, fence)| (fence.clone(), 1)));
        Some((marks, prepared))
    }

    /// Strong fence owners to poll without holding `PAGES`.
    fn held_unmap_fences(&self) -> Vec<ID3D12Fence> {
        self.held_unmaps.iter().flat_map(|held| held.marks.iter().map(|(fence, _)| fence.clone())).collect()
    }

    /// Submit completed NULL mappings and return their resource owners for release after unlock.
    pub(super) unsafe fn release_held_unmaps(
        &mut self,
        now: std::time::Instant,
        mut completed: impl FnMut(&ID3D12Fence) -> u64,
    ) -> Vec<ID3D12Resource> {
        if self.held_unmaps.is_empty() {
            return Vec::new();
        }
        let mut done = Vec::new();
        let mut i = 0;
        while i < self.held_unmaps.0.len() {
            if all_marks_complete(&self.held_unmaps.0[i].marks, &mut completed) {
                let held = self.held_unmaps.swap_remove(i);
                let key = held.res.as_raw() as usize;
                if let Some(levels) = self.targets.get_mut(&key).and_then(|target| target.levels.as_mut()) {
                    LEVEL_STATS[2].fetch_sub(levels.mapped_tiles(), std::sync::atomic::Ordering::Relaxed);
                    levels.groups.iter_mut().for_each(|group| group.3 = false);
                    levels.owed = 0;
                }
                if let Some(tm) = self.targets.get_mut(&key).and_then(|target| target.texels.as_mut()) {
                    if tm.resident_texels > 0 {
                        TEXEL_STATS[3].fetch_sub(tm.resident_texels, std::sync::atomic::Ordering::Relaxed);
                        tm.resident_texels = 0;
                    }
                }
                let signaled = self.unmap(&held.res, held.total);
                let proof = (held.immediate_cool && signaled)
                    .then(|| CoolingFence::from_pages_fence(&self.fence, self.value));
                self.release_tiles_with_fence(held.used, held.used_extra, now, held.immediate_cool, proof.as_ref());
                for (used, used_extra) in held.level_tiles {
                    self.release_tiles_with_fence(used, used_extra, now, held.immediate_cool, proof.as_ref());
                }
                done.push(held.res);
            } else {
                i += 1;
            }
        }
        done
    }

    pub(super) fn release_tiles(&mut self, used: Vec<usize>, used_extra: Vec<(usize, usize)>, now: std::time::Instant, immediate_cool: bool) {
        self.release_tiles_with_fence(used, used_extra, now, immediate_cool, None);
    }

    pub(super) fn release_tiles_with_fence(
        &mut self,
        used: Vec<usize>,
        used_extra: Vec<(usize, usize)>,
        now: std::time::Instant,
        immediate_cool: bool,
        fence: Option<&CoolingFence>,
    ) {
        for a in used {
            if let Some(p) = self.pages.get_mut(&a) {
                p.users = p.users.saturating_sub(1);
                if p.users == 0 {
                    if immediate_cool {
                        if let Some(p) = self.pages.remove(&a) {
                            self.gpu_pages.remove(&a);
                            match fence {
                                Some(f) => self.pool.push_cooling_fenced(p.tile, now, f.clone()),
                                None => self.pool.push_cooling(p.tile, now),
                            }
                        }
                    } else {
                        p.idle_since = Some(now);
                        self.idle.push_back((PageKey::Own(a), now));
                    }
                }
            }
        }
        for k in used_extra {
            if let Some(p) = self.extra_pages.get_mut(&k) {
                p.users = p.users.saturating_sub(1);
                if p.users == 0 {
                    if immediate_cool {
                        if let Some(p) = self.extra_pages.remove(&k) {
                            match fence {
                                Some(f) => self.pool.push_cooling_fenced(p.tile, now, f.clone()),
                                None => self.pool.push_cooling(p.tile, now),
                            }
                        }
                    } else {
                        p.idle_since = Some(now);
                        self.idle.push_back((PageKey::Extra(k.0, k.1), now));
                    }
                }
            }
        }
    }

    /// Acquire/share all `total` tiles for `res` at `va` and map them on the `Pages` queue.
    #[cfg(test)]
    pub(super) unsafe fn bind(
        &mut self,
        dev: &ID3D12Device,
        res: &ID3D12Resource,
        va: usize,
        console_bytes: Option<u64>,
        total: u32,
    ) -> BindOutcome {
        self.bind_with_raw(dev, res, va, va, console_bytes, total)
    }

    /// `bind` preserving the original un-canonicalized title address `raw_va` for GPU-view page mappings.
    #[cfg(test)]
    pub(super) unsafe fn bind_with_raw(
        &mut self,
        dev: &ID3D12Device,
        res: &ID3D12Resource,
        raw_va: usize,
        va: usize,
        console_bytes: Option<u64>,
        total: u32,
    ) -> BindOutcome {
        self.bind_with_raw_checked(dev, res, raw_va, va, console_bytes, total, true)
    }

    /// `bind` preserving `raw_va`, with explicit `allow_budget_refusal` control so hot `gpu_owned`
    /// RT/DS/UAV remaps never return `BindOutcome::RefusedBudget` under soft `UCL_LOCAL_BUDGET`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind_with_raw_checked(
        &mut self,
        dev: &ID3D12Device,
        res: &ID3D12Resource,
        raw_va: usize,
        va: usize,
        console_bytes: Option<u64>,
        total: u32,
        allow_budget_refusal: bool,
    ) -> BindOutcome {
        self.bind_range_with_raw_checked(
            dev,
            res,
            raw_va,
            va,
            console_bytes,
            total,
            0,
            0..total as usize,
            false,
            allow_budget_refusal,
        )
    }

    /// `bind_range` preserving the original un-canonicalized title address `raw_va` for GPU-view page mappings.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind_range_with_raw(
        &mut self, dev: &ID3D12Device, res: &ID3D12Resource, raw_va: usize, va: usize,
        console_bytes: Option<u64>, total: u32, sub: u32, range: std::ops::Range<usize>, evictable: bool,
    ) -> BindOutcome {
        self.bind_range_with_raw_checked(dev, res, raw_va, va, console_bytes, total, sub, range, evictable, true)
    }

    /// `bind_range` preserving `raw_va`, with explicit `allow_budget_refusal` control.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind_range_with_raw_checked(
        &mut self, dev: &ID3D12Device, res: &ID3D12Resource, raw_va: usize, va: usize,
        console_bytes: Option<u64>, total: u32, sub: u32, range: std::ops::Range<usize>, evictable: bool,
        allow_budget_refusal: bool,
    ) -> BindOutcome {
        let policy = if allow_budget_refusal { PoolBudgetPolicy::Normal } else { PoolBudgetPolicy::Bypass };
        self.bind_range_with_raw_policy(dev, res, raw_va, va, console_bytes, total, sub, range, evictable, policy)
    }

    /// `bind_range` preserving `raw_va`, with explicit [`PoolBudgetPolicy`] control.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind_range_with_raw_policy(
        &mut self, dev: &ID3D12Device, res: &ID3D12Resource, raw_va: usize, va: usize,
        console_bytes: Option<u64>, total: u32, sub: u32, range: std::ops::Range<usize>, evictable: bool,
        policy: PoolBudgetPolicy,
    ) -> BindOutcome {
        let Some((first, own)) = (total > 0).then(|| owned_pages(va, console_bytes, total as usize)).flatten() else {
            return BindOutcome::Failed;
        };
        let raw_first = if raw_va == va {
            first
        } else {
            owned_pages(raw_va, console_bytes, total as usize).map_or(first, |(rf, _)| rf)
        };
        let now = std::time::Instant::now();
        let slack_over_cap = self.target_slack_over_cap();
        let idle_age = if local_budget::hard_reclaim_active()
            || local_budget::local_pressure_active()
            || slack_over_cap
        {
            HARD_IDLE
        } else if local_budget::local_over_budget_active() {
            SOFT_OVER_BUDGET_IDLE
        } else {
            IDLE
        };
        within(Part::Sweep, || {
            let _ = self.sweep_with_idle(now, idle_age);
        });

        // Resolve `MapTitlePhysicalPages` aliases (`Away::title`) and `CopyPageMappingsBatchX`
        // GPU-view mappings to each physical page's immutable home address so transient
        // render-graph targets sharing physical pages at distinct virtual addresses share the same
        // 64 KiB VRAM tiles instead of duplicating video memory.
        let own_lo = range.start.min(own);
        let own_hi = range.end.min(own);
        let phys_keys = if own_lo < own_hi {
            within(Part::Homes, || {
                crate::hle::kernelx::resolve_title_page_homes_for(
                    raw_first + own_lo * PAGE,
                    first + own_lo * PAGE,
                    own_hi - own_lo,
                )
            })
        } else {
            Vec::new()
        };
        let any_phys_remapped = phys_keys
            .iter()
            .enumerate()
            .any(|(idx, &k)| k != first + (own_lo + idx) * PAGE);

        let mut missing = 0usize;
        let mut preferred: Option<u32> = None;
        let mut seen_missing: Option<HashSet<usize>> = any_phys_remapped.then(HashSet::new);
        let mut shared_via_phys = 0u64;
        for i in range.clone() {
            let existing = if i < own {
                let key = phys_keys[i - own_lo];
                let hit = self.pages.get(&key).map(|p| p.tile.0);
                if hit.is_some() && key != first + i * PAGE {
                    shared_via_phys += 1;
                }
                if hit.is_none() {
                    if let Some(seen) = seen_missing.as_mut() {
                        if !seen.insert(key) {
                            continue;
                        }
                    }
                }
                hit
            } else {
                self.extra_pages.get(&(va, i)).map(|p| p.tile.0)
            };
            match existing {
                Some(h) if preferred.is_none() => preferred = Some(h),
                Some(_) => {}
                None => missing += 1,
            }
        }

        let pool_pages = self.pool_pages;
        let pools = &mut self.pools;
        let pool = &mut self.pool;
        let pending_priorities = &mut self.pending_priorities;
        let track_priority = super::super::residency_priority::enabled();
        let priority_tier = if evictable {
            super::super::residency_priority::ResidencyTier::Low
        } else {
            super::super::residency_priority::ResidencyTier::High
        };
        let mut alloc_fail = BindOutcome::Failed;
        let max_pack_heaps = if slack_over_cap
            || local_budget::local_over_budget_active()
            || local_budget::hard_reclaim_active()
            || (super::compact_enabled() && local_budget::local_pressure_active())
            || super::super::governor::level() >= super::super::governor::Level::Soft
        {
            TilePool::PRESSURE_PACK_HEAPS
        } else {
            TilePool::STEADY_PACK_HEAPS
        };
        let Some(fresh) = pool.take_batch_with_pack_limit(
            missing,
            preferred,
            evictable,
            now,
            pool_pages,
            max_pack_heaps,
            || {
            match alloc_pool_heap_with_policy(dev, pool_pages, policy) {
                PoolHeapAlloc::Heap(heap) => {
                    if track_priority {
                        pending_priorities.push((heap.clone(), priority_tier));
                    }
                    Some(pools.push_heap(heap))
                }
                PoolHeapAlloc::RefusedBudget => {
                    alloc_fail = BindOutcome::RefusedBudget;
                    None
                }
                PoolHeapAlloc::FailedOom => {
                    alloc_fail = BindOutcome::Failed;
                    None
                }
            }
        }) else {
            return alloc_fail;
        };
        let mut fresh_iter = fresh.into_iter();

        let mut tiles = Vec::with_capacity(range.len());
        let mut used = Vec::with_capacity(own.min(range.len()));
        let mut used_extra = Vec::new();
        for i in range {
            let tile = if i < own {
                let a = phys_keys[i - own_lo];
                let t = match self.pages.get_mut(&a) {
                    Some(p) => {
                        p.users += 1;
                        p.idle_since = None;
                        p.tile
                    }
                    None => {
                        let t = fresh_iter.next().unwrap();
                        self.pages.insert(a, Page { tile: t, users: 1, idle_since: None });
                        t
                    }
                };
                used.push(a);
                t
            } else {
                let k = (va, i);
                let t = match self.extra_pages.get_mut(&k) {
                    Some(p) => {
                        p.users += 1;
                        p.idle_since = None;
                        p.tile
                    }
                    None => {
                        let t = fresh_iter.next().unwrap();
                        self.extra_pages.insert(k, Page { tile: t, users: 1, idle_since: None });
                        t
                    }
                };
                used_extra.push(k);
                t
            };
            tiles.push(tile);
        }
        for unused in fresh_iter {
            self.pool.push_cooling(unused, now);
        }
        if shared_via_phys > 0 {
            static PHYS_SHARED_TILES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            static PHYS_SHARED_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let tot = PHYS_SHARED_TILES.fetch_add(shared_via_phys, std::sync::atomic::Ordering::Relaxed) + shared_via_phys;
            let calls = PHYS_SHARED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if calls == 1 || (calls.is_power_of_two() && tot >= 16) {
                crate::xlog_info!(
                    "D3D12.X: physical-page VRAM aliasing: {} tiles ({} MB) shared across distinct virtual addresses ({} bindings)",
                    tot,
                    (tot * PAGE as u64) >> 20,
                    calls,
                );
            }
        }
        self.map(res, sub, &tiles);
        BindOutcome::Bound(used, used_extra)
    }
}

/// Poll a snapshot without `PAGES`; a held unmap added meanwhile has no observation and stays held.
pub(super) unsafe fn held_unmap_completions(dev_key: usize) -> Vec<(ID3D12Fence, u64)> {
    if HELD_UNMAPS_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mut fences = {
        let pages = lock_pages();
        pages.get(&dev_key).and_then(Option::as_ref).map(Pages::held_unmap_fences).unwrap_or_default()
    };
    fences.sort_unstable_by_key(|fence| fence.as_raw() as usize);
    fences.dedup_by_key(|fence| fence.as_raw() as usize);
    fences.into_iter().map(|fence| {
        // (UCL's own fences, without the title's hook)
        let value = super::super::real::fence_completed(&fence);
        (fence, value)
    }).collect()
}

#[cfg(test)]
pub(in crate::hle::d3d12x) static VRAM_TEST_LOCK: Mutex<()> = Mutex::new(());

/// A tile mapping on `dev`'s page queue, as `map` leaves it (the fence advanced and signalled
/// there): the value a queue must wait for before work that uses the pages. None: no pages on
/// this device (no tiled resources).
#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn note_mapping_for_test(dev: &ID3D12Device) -> Option<u64> {
    let mut g = PAGES.lock().unwrap();
    let pages = g.entry(dev.as_raw() as usize).or_insert_with(|| Pages::new(dev)).as_mut()?;
    pages.value += 1;
    bump_submit_work_gen();
    super::super::real::native_queue_signal(&pages.queue, &pages.fence, pages.value).ok()?;
    Some(pages.value)
}

/// The page mapping value of `dev` now: every mapping and unmapping on the device raises it.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn mapping_value_for_test(dev: usize) -> u64 {
    let g = PAGES.lock().unwrap();
    g.get(&dev).and_then(|p| p.as_ref()).map_or(0, |p| p.value)
}

/// Let the pages no resource on `dev` uses go now instead of after `IDLE` (their tiles still cool
/// before reuse): a test that frees the title memory under its textures leaves no idle pages at
/// addresses a later test's allocation may get (`aliases_existing_pages` would count them).
#[cfg(test)]
pub(in crate::hle::d3d12x) fn sweep_idle_pages_for_test(dev: usize) {
    let mut g = PAGES.lock().unwrap();
    if let Some(p) = g.get_mut(&dev).and_then(|p| p.as_mut()) {
        sweep_idle_before(&mut p.idle, &mut p.pages, &mut p.extra_pages, &mut p.pool.cooling, std::time::Instant::now());
    }
}

#[cfg(test)]
thread_local! {
    static TEST_FORCE_POOL_REFUSAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Thread-local RAII test guard forcing `alloc_pool_heap` to return `PoolHeapAlloc::RefusedBudget`
/// on the current thread without touching process-global `local_budget` tracker/worker state.
#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestForcePoolRefusalGuard(bool);

#[cfg(test)]
impl Drop for TestForcePoolRefusalGuard {
    fn drop(&mut self) {
        TEST_FORCE_POOL_REFUSAL.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_force_pool_refusal(on: bool) -> TestForcePoolRefusalGuard {
    TestForcePoolRefusalGuard(TEST_FORCE_POOL_REFUSAL.with(|c| c.replace(on)))
}

/// RAII test guard that sweeps idle pages and temporarily drains all free and cooling tiles from
/// `dev`'s `TilePool` so the next tile binding is guaranteed to enter `alloc_pool_heap` /
/// `UCL_LOCAL_BUDGET` without hitting stale idle pages or leftover free tiles, restoring those
/// tiles on `Drop`.
#[cfg(test)]
pub(in crate::hle::d3d12x) struct EmptyFreePoolGuard {
    dev: usize,
    saved_free: Vec<(usize, Vec<u32>)>,
    saved_cooling: std::collections::VecDeque<CoolingEntry>,
    saved_fenced_cooling: usize,
}

#[cfg(test)]
impl Drop for EmptyFreePoolGuard {
    fn drop(&mut self) {
        let mut g = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = g.get_mut(&self.dev).and_then(|p| p.as_mut()) {
            for (h, tiles) in self.saved_free.drain(..) {
                if h < p.pool.free_by_heap.len() && p.pool.live.get(h).copied().unwrap_or(false) {
                    p.pool.free_total += tiles.len();
                    p.pool.free_by_heap[h].extend(tiles);
                    p.pool.dirty_sort[h] = true;
                }
            }
            p.pool.cooling.extend(self.saved_cooling.drain(..));
            p.pool.fenced_cooling += self.saved_fenced_cooling;
        }
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn drain_empty_pools_for_test(dev: usize) -> EmptyFreePoolGuard {
    let mut saved_free = Vec::new();
    let mut saved_cooling = std::collections::VecDeque::new();
    let mut saved_fenced_cooling = 0usize;
    let mut g = PAGES.lock().unwrap();
    if let Some(p) = g.get_mut(&dev).and_then(|p| p.as_mut()) {
        sweep_idle_before(&mut p.idle, &mut p.pages, &mut p.extra_pages, &mut p.pool.cooling, std::time::Instant::now());
        for (h, list) in p.pool.free_by_heap.iter_mut().enumerate() {
            if !list.is_empty() {
                saved_free.push((h, std::mem::take(list)));
            }
        }
        p.pool.free_total = 0;
        saved_cooling = std::mem::take(&mut p.pool.cooling);
        saved_fenced_cooling = std::mem::take(&mut p.pool.fenced_cooling);
    }
    EmptyFreePoolGuard { dev, saved_free, saved_cooling, saved_fenced_cooling }
}

/// The page mapping value `queue` was last made to wait for on `dev` (`before_execute`).
#[cfg(test)]
pub(in crate::hle::d3d12x) fn waited_for_test(dev: usize, queue: usize) -> u64 {
    let g = PAGES.lock().unwrap();
    g.get(&dev).and_then(|p| p.as_ref()).and_then(|p| p.waited.get(&queue).copied()).unwrap_or(0)
}

/// Tile identities of one mapped resource: title pages, then extra pages.
/// A device-wide byte count also falls when unrelated idle pages are swept.
#[cfg(test)]
pub(super) fn target_page_keys(target: &Target) -> (Vec<usize>, Vec<(usize, usize)>) {
    let mut used = target.used.clone();
    let mut extra = target.used_extra.clone();
    if let Some(levels) = &target.levels {
        for (level_used, level_extra) in &levels.group_tiles {
            used.extend(level_used);
            extra.extend(level_extra);
        }
    }
    (used, extra)
}

#[cfg(test)]
fn target_tiles(pages: &Pages, target: &Target) -> Option<(Vec<Tile>, Vec<Tile>)> {
    let (used, extra) = target_page_keys(target);
    let used = used
        .iter()
        .map(|key| pages.pages.get(key).map(|page| page.tile))
        .collect::<Option<Vec<_>>>()?;
    let extra = extra
        .iter()
        .map(|key| pages.extra_pages.get(key).map(|page| page.tile))
        .collect::<Option<Vec<_>>>()?;
    (used.len() + extra.len() == target.total as usize).then_some((used, extra))
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn mapped_tiles_for(device: usize, resource: usize) -> Option<(Vec<(u32, u32)>, Vec<(u32, u32)>)> {
    let g = PAGES.lock().unwrap();
    let p = g.get(&device)?.as_ref()?;
    let target = p.targets.get(&resource)?;
    if !target.mapped {
        return None;
    }
    target_tiles(p, target)
}

/// Total free 64 KiB tiles currently ready across live `TilePool` heaps of the allocation class
/// used by sampled `level_pages` textures (`evictable = residency_priority::enabled()`).
/// Used by `ucl-local-reclaim` to retry coarsest-unmapped and small (`<= 256 KiB`) refused
/// level-paged textures directly out of existing free tiles without allocating a new pool heap.
pub(super) fn pages_evictable_free_tiles() -> usize {
    let want_evictable = super::super::residency_priority::enabled();
    let mut g = PAGES.lock().unwrap();
    let now = std::time::Instant::now();
    g.values_mut()
        .flatten()
        .map(|p| p.pool.ready_for_retry(want_evictable, now))
        .sum()
}

/// Map every tile of a standalone reserved texture (`res`) 1:1 onto a fresh dedicated `DEFAULT`
/// heap (`ALLOW_ONLY_NON_RT_DS_TEXTURES`), ordered on `dev`'s `vram` mapping queue so every
/// subsequent title submission automatically waits for the mapping via `vram::before_execute`.
/// Returns `(heap, bytes)` on success; `None` if `GetResourceTiling`, `CreateHeap`, or
/// `Pages` initialization fails.
pub(in crate::hle::d3d12x) unsafe fn map_dedicated_reserved_resource(
    dev: &ID3D12Device,
    res: &ID3D12Resource,
) -> Option<(ID3D12Heap, u64)> {
    let mut total_tiles = 0u32;
    dev.GetResourceTiling(res, Some(&mut total_tiles), None, None, None, 0, std::ptr::null_mut());
    if total_tiles == 0 {
        return None;
    }
    let bytes = (total_tiles as u64).checked_mul(PAGE as u64)?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: bytes,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    };
    let mut heap: Option<ID3D12Heap> = None;
    super::super::title_textures::own_work(|| dev.CreateHeap(&desc, &mut heap)).ok()?;
    let heap = heap?;
    {
        let mut g = lock_pages();
        let pages = g.entry(dev.as_raw() as usize).or_insert_with(|| Pages::new(dev)).as_mut()?;
        let _tiles = part(Part::Tiles);
        let coord = D3D12_TILED_RESOURCE_COORDINATE { Subresource: 0, ..Default::default() };
        let region = D3D12_TILE_REGION_SIZE { NumTiles: total_tiles, UseBox: false.into(), ..Default::default() };
        let flag = D3D12_TILE_RANGE_FLAG_NONE;
        let heap_off = 0u32;
        super::super::real::send_tile_mapping(&pages.queue, || {
            pages.queue.UpdateTileMappings(
                res,
                1,
                Some(&coord),
                Some(&region),
                &heap,
                1,
                Some(&flag),
                Some(&heap_off),
                Some(&total_tiles),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        });
        pages.value += 1;
        bump_submit_work_gen();
        if super::super::real::native_queue_signal(&pages.queue, &pages.fence, pages.value).is_err() {
            return None;
        }
    }
    if super::super::residency_priority::enabled() {
        super::super::residency_priority::set_heap(dev, &heap, super::super::residency_priority::ResidencyTier::High);
    }
    super::note_local_budget_default_alloc(dev, bytes);
    Some((heap, bytes))
}

/// Active page bytes, pool capacity and entirely empty cooled heaps in the same snapshot.
pub(in crate::hle::d3d12x) fn page_bytes_for(device: usize) -> (usize, usize, usize) {
    let g = PAGES.lock().unwrap();
    let Some(Some(p)) = g.get(&device) else { return (0, 0, 0) };
    let pages = p.pages.len().saturating_add(p.extra_pages.len()).saturating_mul(PAGE);
    let pools = p.pools.len().saturating_mul(p.pool_pages as usize).saturating_mul(PAGE);
    let empty = p.pool.free_by_heap.iter().zip(&p.pool.live)
        .filter(|(tiles, live)| **live && tiles.len() == p.pool_pages as usize).count();
    (pages, pools, empty.saturating_mul(p.pool_pages as usize).saturating_mul(PAGE))
}

#[cfg(test)]
pub(super) fn held_unmaps_for(device: usize) -> usize {
    let g = PAGES.lock().unwrap();
    g.get(&device).and_then(Option::as_ref).map_or(0, |pages| pages.held_unmaps.len())
}

/// Pool/tile identities used by one mapped resource: title pages, then extra pages.
/// Unlike device-wide byte counts, these cannot shrink when unrelated idle targets expire.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn tile_mappings_for(device: usize, resource: usize) -> Option<(Vec<(u32, u32)>, Vec<(u32, u32)>)> {
    let g = PAGES.lock().unwrap();
    let p = g.get(&device)?.as_ref()?;
    let target = p.targets.get(&resource)?;
    if !target.mapped { return None; }
    target_tiles(p, target)
}

/// Distinct backing `(pool_heap, tile)` slots currently held across `resources` on `device`
/// (including partially mapped lazy-level textures). Unlike device-wide `page_bytes_for`, this
/// measures only the named resources and cannot drift when unrelated idle pages are swept.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn unique_mapped_tiles_for(device: usize, resources: &[usize]) -> usize {
    let g = PAGES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(p)) = g.get(&device) else { return 0 };
    let mut tiles = HashSet::new();
    for &res in resources {
        let Some(target) = p.targets.get(&res).filter(|t| t.mapped) else { continue };
        let (used, extra) = target_page_keys(target);
        for key in used {
            if let Some(page) = p.pages.get(&key) {
                tiles.insert(page.tile);
            }
        }
        for key in extra {
            if let Some(page) = p.extra_pages.get(&key) {
                tiles.insert(page.tile);
            }
        }
    }
    tiles.len()
}

/// (bytes of pages in use by tiled textures, bytes of pool heaps) – `UCL_ACTIVITY`
/// Who holds the target pages, for the activity log: the textures on them by kind, the pages
/// they stand for (shared pages count once for each texture on them) and the pages no texture
/// uses any more that wait to go back to the pools (`sweep_idle`).
pub fn page_owners() -> String {
    let g = PAGES.lock().unwrap();
    // (with every page, with pages by level): textures, pages held
    let mut kinds = [(0usize, 0usize); 2];
    let (mut pages, mut idle) = (0usize, 0usize);
    for p in g.values().flatten() {
        pages += p.pages.len() + p.extra_pages.len();
        idle += p.idle.len();
        for t in p.targets.values() {
            let k = if t.levels.is_none() { 0 } else { 1 };
            kinds[k].0 += 1;
            kinds[k].1 += t.used.len() + t.used_extra.len() + t.levels.as_ref().map_or(0, |l| l.mapped_tiles() as usize);
        }
    }
    let mb = |n: usize| n * PAGE >> 20;
    format!(
        "target pages by owner: {} textures with all their pages hold {} MB, {} sampled textures with pages by level hold {} MB (a shared page counts for each); {} MB of pages in all, {} MB of them idle",
        kinds[0].0, mb(kinds[0].1), kinds[1].0, mb(kinds[1].1), mb(pages), mb(idle)
    )
}

/// Breakdown of live and destroyed lazy sampled textures (`UCL_ACTIVITY=1` telemetry).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct LazyBreakdown {
    pub(super) live_total: usize,
    pub(super) live_zero_pages: usize,
    pub(super) live_zero_blocks_2m: u64,
    pub(super) live_paged: usize,
    pub(super) live_paged_blocks_2m: u64,
    pub(super) zero_untouched: usize,
    pub(super) zero_srv_only: usize,
    pub(super) zero_barrier: usize,
    pub(super) zero_copy: usize,
    pub(super) zero_write: usize,
    pub(super) size_lt_512k: usize,
    pub(super) size_512k_1m: usize,
    pub(super) size_1m_2m: usize,
    pub(super) size_ge_2m: usize,
    pub(super) destroyed_total: u64,
    pub(super) destroyed_zero_pages: u64,
    pub(super) destroyed_zero_blocks_2m: u64,
    pub(super) destroyed_untouched: u64,
    pub(super) destroyed_srv_only: u64,
}

impl LazyBreakdown {
    pub(super) fn record_live(&mut self, total_tiles: u32, mapped_tiles: u64, touch_mask: u8) {
        self.live_total += 1;
        let blocks_2m = total_tiles.div_ceil(32) as u64;
        if mapped_tiles == 0 {
            self.live_zero_pages += 1;
            self.live_zero_blocks_2m += blocks_2m;
            if touch_mask == 0 {
                self.zero_untouched += 1;
            } else if touch_mask == TOUCH_SRV {
                self.zero_srv_only += 1;
            }
            if touch_mask & TOUCH_BARRIER != 0 {
                self.zero_barrier += 1;
            }
            if touch_mask & TOUCH_COPY != 0 {
                self.zero_copy += 1;
            }
            if touch_mask & TOUCH_WRITE != 0 {
                self.zero_write += 1;
            }
        } else {
            self.live_paged += 1;
            self.live_paged_blocks_2m += blocks_2m;
        }
        let bytes = total_tiles as u64 * PAGE as u64;
        if bytes < 512 << 10 {
            self.size_lt_512k += 1;
        } else if bytes < 1 << 20 {
            self.size_512k_1m += 1;
        } else if bytes < 2 << 20 {
            self.size_1m_2m += 1;
        } else {
            self.size_ge_2m += 1;
        }
    }

    pub(super) fn format_line(&self) -> String {
        format!(
            "lazy sampled breakdown: live {} (0-page {} ~{}x2M, paged {} ~{}x2M); 0-page touches: untouched {}, srv-only {}, barrier {}, copy {}, write {}; sizes: <512K={} 512K-1M={} 1-2M={} >=2M={}; destroyed {} (0-page {} ~{}x2M, untouched {}, srv-only {})",
            self.live_total,
            self.live_zero_pages,
            self.live_zero_blocks_2m,
            self.live_paged,
            self.live_paged_blocks_2m,
            self.zero_untouched,
            self.zero_srv_only,
            self.zero_barrier,
            self.zero_copy,
            self.zero_write,
            self.size_lt_512k,
            self.size_512k_1m,
            self.size_1m_2m,
            self.size_ge_2m,
            self.destroyed_total,
            self.destroyed_zero_pages,
            self.destroyed_zero_blocks_2m,
            self.destroyed_untouched,
            self.destroyed_srv_only,
        )
    }
}

/// Periodic `UCL_TILE_TELEMETRY=1` breakdown of live and destroyed lazy sampled textures.
pub fn lazy_texture_breakdown() -> Option<String> {
    if !super::super::memory_report::tile_telemetry_enabled() {
        return None;
    }
    let mut b = LazyBreakdown::default();
    {
        let g = PAGES.lock().unwrap();
        for p in g.values().flatten() {
            for t in p.targets.values() {
                if let Some(l) = &t.levels {
                    b.record_live(t.total, l.mapped_tiles(), t.touch_mask);
                }
            }
        }
    }
    let dl = |k: usize| DESTROYED_LAZY_STATS[k].load(std::sync::atomic::Ordering::Relaxed);
    b.destroyed_total = dl(0);
    b.destroyed_zero_pages = dl(1);
    b.destroyed_untouched = dl(2);
    b.destroyed_srv_only = dl(3);
    b.destroyed_zero_blocks_2m = dl(4);
    if b.live_total == 0 && b.destroyed_total == 0 {
        return None;
    }
    Some(b.format_line())
}

pub fn page_bytes() -> (usize, usize) {
    let g = PAGES.lock().unwrap();
    g.values().flatten().fold((0, 0), |(used, pools), p| {
        (used + (p.pages.len() + p.extra_pages.len()) * PAGE, pools + p.pools.len() * p.pool_pages as usize * PAGE)
    })
}

#[cfg(test)]
mod tile_pool_class_tests {
    use super::*;

    #[test]
    fn retry_poll_recovers_cooled_tiles_without_another_allocation() {
        let mut pool = TilePool::new();
        let now = std::time::Instant::now();
        pool.add_heap_at(0, 2, true);
        pool.add_heap_at(1, 2, false);
        let tiles = pool.take_batch_with_pack_limit(2, None, true, now, 2, 4, || None).unwrap();
        pool.push_cooling(tiles[0], now);
        pool.push_cooling(tiles[1], now + COOL);
        assert_eq!(pool.ready_for_retry(true, now + COOL / 2), 0);
        assert_eq!(pool.ready_for_retry(true, now + COOL), 1);
        assert_eq!(pool.ready_for_retry(true, now + COOL), 1);
        assert_eq!(pool.ready_for_retry(false, now + COOL), 2);
        assert_eq!(pool.free_total, 3);
        let got = pool.take_batch_with_pack_limit(1, None, true, now + COOL, 2, 4, || None).unwrap();
        assert_eq!(got, vec![tiles[0]]);
        assert_eq!(pool.ready_for_retry(true, now + COOL * 2), 1);
        assert_eq!(pool.free_total, 3);
    }

    #[test]
    fn free_tiles_for_class_tracks_default_and_evictable_pools_and_ignores_reclaimed_heaps() {
        let mut pool = TilePool::new();
        // Heap 0: default class (`evictable = false`, used when `UCL_RESIDENCY_PRIORITY=0`), 16 tiles.
        pool.add_heap_at(0, 16, false);
        // Heap 1: evictable class (`evictable = true`, used when `UCL_RESIDENCY_PRIORITY=1`), 8 tiles.
        pool.add_heap_at(1, 8, true);
        // Heap 2: another default-class empty heap, 16 tiles.
        pool.add_heap_at(2, 16, false);

        assert_eq!(pool.free_tiles_for_class(false), 32);
        assert_eq!(pool.free_tiles_for_class(true), 8);
        assert_eq!(pool.evictable_free_tiles(), 8);

        // Reclaim empty default heaps with keep_spare = 1 (reclaims heap 2, keeps heap 0 and heap 1).
        let reclaimed = pool.reclaim_empty_heaps(1, 16);
        assert_eq!(reclaimed, vec![2]);
        assert_eq!(pool.free_tiles_for_class(false), 16);
        assert_eq!(pool.free_tiles_for_class(true), 8);
        assert_eq!(pool.evictable_free_tiles(), 8);
    }
}

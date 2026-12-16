//! Video-memory pool heaps, tile mapping/unmapping, poisoning, materialization, and quarantine/parked retirement.

use super::*;

/// Free pool tiles partitioned by pool heap so `reuse_tile` packs the fullest live heap that
/// still has a free tile instead of scattering allocations across nearly-empty pools that are
/// draining towards `State::retire_free_pools`.
#[derive(Default)]
pub(super) struct FreePools {
    by_heap: Vec<Vec<u32>>,
    pub(super) total: usize,
}

impl FreePools {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn len(&self) -> usize {
        self.total
    }

    pub(super) fn is_empty(&self) -> bool {
        self.total == 0
    }

    pub(super) fn heap_len(&self, h: usize) -> usize {
        self.by_heap.get(h).map_or(0, Vec::len)
    }

    pub(super) fn has_empty_heap(&self) -> bool {
        self.by_heap.iter().any(|tiles| tiles.len() >= POOL_TILES as usize)
    }

    fn add_heap(&mut self, h: u32) {
        let idx = h as usize;
        if idx >= self.by_heap.len() {
            self.by_heap.resize_with(idx + 1, Vec::new);
        }
        debug_assert!(self.by_heap[idx].is_empty());
        self.by_heap[idx] = (1..POOL_TILES).rev().collect();
        self.total += (POOL_TILES - 1) as usize;
    }

    pub(super) fn push(&mut self, (h, t): (u32, u32)) {
        let idx = h as usize;
        if idx >= self.by_heap.len() {
            self.by_heap.resize_with(idx + 1, Vec::new);
        }
        self.by_heap[idx].push(t);
        self.total += 1;
    }

    fn clear_heap(&mut self, h: usize) {
        if let Some(tiles) = self.by_heap.get_mut(h) {
            self.total -= tiles.len();
            tiles.clear();
            tiles.shrink_to_fit();
        }
    }

    /// Move every cooled tile (`>= cool`) from `cooling` into its pool heap's free list.
    pub(super) fn drain_cooling_with(
        &mut self,
        cooling: &mut VecDeque<((u32, u32), std::time::Instant)>,
        now: std::time::Instant,
        cool: std::time::Duration,
    ) {
        while cooling.front().is_some_and(|&(_, at)| now.duration_since(at) >= cool) {
            if let Some((tile, _)) = cooling.pop_front() {
                self.push(tile);
            }
        }
    }

    /// Move every cooled tile (`>= COOL`) from `cooling` into its pool heap's free list.
    #[cfg(test)]
    pub(super) fn drain_cooling(&mut self, cooling: &mut VecDeque<((u32, u32), std::time::Instant)>, now: std::time::Instant) {
        self.drain_cooling_with(cooling, now, COOL);
    }

    /// Move every cooling tile stamped `<= cutoff` into its pool heap's free list.
    /// Caller MUST have already verified both all title queues and the sparse queue fence passed
    /// `cutoff`.
    pub(super) fn drain_cooling_before(
        &mut self,
        cooling: &mut VecDeque<((u32, u32), std::time::Instant)>,
        cutoff: std::time::Instant,
    ) -> usize {
        let mut drained = 0usize;
        while cooling.front().is_some_and(|&(_, at)| at <= cutoff) {
            if let Some((tile, _)) = cooling.pop_front() {
                self.push(tile);
                drained += 1;
            }
        }
        drained
    }

    /// Take a tile from the fullest partially-used heap (`0 < len < POOL_TILES`, lowest heap index
    /// on ties) so nearly-empty heaps stay untouched and retire; only take from an all-free heap
    /// when no partially-used heap has a free tile.
    fn pop_packed(&mut self) -> Option<(u32, u32)> {
        if self.total == 0 {
            return None;
        }
        let h = self
            .by_heap
            .iter()
            .enumerate()
            .filter(|(_, tiles)| !tiles.is_empty() && tiles.len() < POOL_TILES as usize)
            .min_by_key(|(_, tiles)| tiles.len())
            .or_else(|| self.by_heap.iter().enumerate().find(|(_, tiles)| tiles.len() >= POOL_TILES as usize))
            .map(|(h, _)| h)?;
        let t = self.by_heap[h].pop()?;
        self.total -= 1;
        Some((h as u32, t))
    }

    #[cfg(test)]
    pub(super) fn contains(&self, &(h, t): &(u32, u32)) -> bool {
        self.by_heap.get(h as usize).is_some_and(|tiles| tiles.contains(&t))
    }

    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        for tiles in &mut self.by_heap {
            tiles.clear();
        }
        self.total = 0;
    }

    #[cfg(test)]
    pub(super) fn has_pool(&self, h: u32) -> bool {
        self.heap_len(h as usize) > 0
    }
}

/// Whether the oldest tile of `cooling` was freed `cool` ago or more at `now`.
pub(super) fn cooled_with(
    cooling: &VecDeque<((u32, u32), std::time::Instant)>,
    now: std::time::Instant,
    cool: std::time::Duration,
) -> bool {
    cooling.front().is_some_and(|&(_, at)| now.duration_since(at) >= cool)
}

/// Whether the oldest tile of `cooling` was freed `COOL` ago or more at `now`
#[cfg(test)]
pub(super) fn cooled(cooling: &VecDeque<((u32, u32), std::time::Instant)>, now: std::time::Instant) -> bool {
    cooled_with(cooling, now, COOL)
}

/// The pool tile to use next (`State::take_tile`) using an explicit cooling window `cool`.
pub(super) fn reuse_tile_with(
    free: &mut FreePools,
    cooling: &mut VecDeque<((u32, u32), std::time::Instant)>,
    now: std::time::Instant,
    cool: std::time::Duration,
) -> Option<(u32, u32)> {
    free.drain_cooling_with(cooling, now, cool);
    free.pop_packed()
}

/// The pool tile to use next (`State::take_tile`): drain cooled tiles into their pool heaps and
/// take from the fullest partially-used heap (or an all-free heap if none is partially used).
/// None: neither, though tiles freed less than `COOL` ago may be cooling.
#[cfg(test)]
pub(super) fn reuse_tile(free: &mut FreePools, cooling: &mut VecDeque<((u32, u32), std::time::Instant)>, now: std::time::Instant) -> Option<(u32, u32)> {
    reuse_tile_with(free, cooling, now, COOL)
}

/// The pool heaps (`pools` of them) all of whose tiles are in `free` or cooled (`>= cool`) in
/// `cooling` at `now` (`State::retire_free_pools`): a tile still cooling keeps its heap.
pub(super) fn free_heaps_with(
    free: &FreePools,
    cooling: &VecDeque<((u32, u32), std::time::Instant)>,
    pools: usize,
    now: std::time::Instant,
    cool: std::time::Duration,
) -> Vec<usize> {
    let mut count = vec![0u32; pools];
    for (h, c) in count.iter_mut().enumerate() {
        *c = free.heap_len(h) as u32;
    }
    for &((h, _), _) in cooling.iter().take_while(|&&(_, at)| now.duration_since(at) >= cool) {
        if let Some(c) = count.get_mut(h as usize) {
            *c += 1;
        }
    }
    (0..pools).filter(|&h| count[h] == POOL_TILES).collect()
}

/// The pool heaps (`pools` of them) all of whose tiles are in `free` or cooled in `cooling` at
/// `now` (`State::retire_free_pools`): a tile still cooling keeps its heap.
#[cfg(test)]
pub(super) fn free_heaps(free: &FreePools, cooling: &VecDeque<((u32, u32), std::time::Instant)>, pools: usize, now: std::time::Instant) -> Vec<usize> {
    free_heaps_with(free, cooling, pools, now, COOL)
}

/// Whether a submit that freed no tile tries `State::retire_free_pools` at `now` using
/// `interval` between tries and cooling duration `cool`.
pub(super) fn retire_due_with_cool(
    cooling: &VecDeque<((u32, u32), std::time::Instant)>,
    waiting: bool,
    tried: std::time::Instant,
    now: std::time::Instant,
    interval: std::time::Duration,
    cool: std::time::Duration,
) -> bool {
    (waiting || cooled_with(cooling, now, cool)) && now.duration_since(tried) >= interval
}

/// Whether a submit that freed no tile tries `State::retire_free_pools` at `now` using
/// `interval` between tries.
#[cfg(test)]
pub(super) fn retire_due_with(
    cooling: &VecDeque<((u32, u32), std::time::Instant)>,
    waiting: bool,
    tried: std::time::Instant,
    now: std::time::Instant,
    interval: std::time::Duration,
) -> bool {
    retire_due_with_cool(cooling, waiting, tried, now, interval, COOL)
}

/// Whether a submit that freed no tile tries `State::retire_free_pools` at `now`: when a tile
/// of `cooling` cooled or a heap waits in `retired` (`waiting`), and `COOL` after the last try
/// (`tried`) at the earliest (a try counts the cooled tiles).
#[cfg(test)]
pub(super) fn retire_due(cooling: &VecDeque<((u32, u32), std::time::Instant)>, waiting: bool, tried: std::time::Instant, now: std::time::Instant) -> bool {
    retire_due_with(cooling, waiting, tried, now, COOL)
}

/// Minimum interval between sparse `retire_free_pools` checks on submits (`COOL` = 2 s normally;
/// `HARD_IDLE` = 250 ms when hard over-budget VRAM pressure is active).
pub(super) fn sparse_retire_interval(hard_pressure: bool) -> std::time::Duration {
    if hard_pressure {
        super::super::vram::HARD_IDLE
    } else {
        COOL
    }
}

/// Hysteresis hold time for GPU-completed `retired` sparse heaps (`2 s` normally to avoid
/// `CreateHeap` thrash; `0 s` under hard over-budget VRAM pressure so completed heaps return to
/// the driver immediately).
pub(super) fn sparse_retired_hold(hard_pressure: bool) -> std::time::Duration {
    if hard_pressure {
        std::time::Duration::ZERO
    } else {
        std::time::Duration::from_secs(2)
    }
}

/// Completion marks for work on `self.queue` and every active/retiring title queue, gathered
/// without blocking on queue leases or the queue registry and without releasing queue references
/// under `STATE`.
pub(super) struct Behind {
    /// Whether `present::try_queue_completion_snapshot` has returned `Ready`.
    pub(super) asked: bool,
    /// Queues still waiting for a non-blocking signal (`try_native_queue_signal`); dropped only
    /// via `present::drop_later`.
    pub(super) todo: Vec<ID3D12CommandQueue>,
    /// Fence marks already recorded for this batch.
    pub(super) marks: Vec<(ID3D12Fence, u64)>,
    /// True only on a permanent failure (`Failed` snapshot, fence creation error, or signal error).
    pub(super) failed: bool,
}

impl Behind {
    pub(super) fn new(initial: (ID3D12Fence, u64), extra: Option<ID3D12CommandQueue>) -> Self {
        let mut todo = Vec::new();
        if let Some(q) = extra {
            todo.push(q);
        }
        Self { asked: false, todo, marks: vec![initial], failed: false }
    }

    pub(super) fn ready_to_check(&self) -> bool {
        self.asked && self.todo.is_empty() && !self.failed
    }
}

impl Drop for Behind {
    fn drop(&mut self) {
        if !self.todo.is_empty() {
            super::super::present::drop_later(std::mem::take(&mut self.todo));
        }
    }
}

pub(super) struct RetiredTiles {
    pub(super) tiles: Vec<(u32, u32)>,
    /// Completion tracker covering `self.queue` and every active/retiring title queue.
    pub(super) behind: Behind,
    /// when they were unmapped: they cool (`State::cooling`) from then on once the marks are reached
    pub(super) at: std::time::Instant,
}

/// (bytes of video memory in pool heaps, of those mapped) – `UCL_ACTIVITY`
pub fn pool_bytes() -> (usize, usize) {
    let g = lock_state();
    let _held = holding(Holder::Other);
    let Some(s) = g.as_ref() else { return (0, 0) };
    let pools = s.pools.iter().filter(|p| p.is_some()).count() * POOL_TILES as usize * TILE;
    let quarantined: usize = s.quarantined.iter().map(|b| b.tiles.len()).sum();
    (pools, pools.saturating_sub((s.free.len() + s.cooling.len() + quarantined) * TILE))
}

/// Outcome of `sparse::reclaim_under_pressure`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct SparseReclaimStats {
    pub(in crate::hle::d3d12x) pools_freed_bytes: usize,
    pub(in crate::hle::d3d12x) readback_pool_freed_bytes: usize,
    pub(in crate::hle::d3d12x) cooling_drained_tiles: usize,
    pub(in crate::hle::d3d12x) lock_missed: bool,
}

fn try_lock_state_bounded(
    timeout: std::time::Duration,
) -> Option<std::sync::MutexGuard<'static, Option<State>>> {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match STATE.try_lock() {
            Ok(mut g) => {
                forget_released(&mut g);
                return Some(g);
            }
            Err(std::sync::TryLockError::Poisoned(e)) => {
                let mut g = e.into_inner();
                forget_released(&mut g);
                return Some(g);
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                if std::time::Instant::now() >= deadline {
                    return None;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }
}

unsafe fn wait_sparse_fence_brief(fence: &ID3D12Fence, target: u64, timeout: std::time::Duration) -> bool {
    if target == 0 || super::super::real::fence_completed(fence) >= target {
        return true;
    }
    let start = std::time::Instant::now();
    loop {
        if super::super::real::fence_completed(fence) >= target {
            return true;
        }
        if start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Pressure-time sparse pool reclaim called from `vram::reclaim_under_pressure` with zero locks
/// held, optionally bounded by an absolute caller `deadline`.
/// - When `hard` is `false` (`UCL_HARD_VRAM_RECLAIM=0`), performs the legacy single non-blocking
///   `STATE.try_lock()` and drops GPU-completed `retired` heaps outside `STATE`.
/// - When `hard` is `true`, uses a bounded `<= 10 ms` `STATE` acquisition (clamped to remaining
///   `deadline`, degrading to non-blocking `try_lock()` once expired), flushes `parked` tiles,
///   drains completed `quarantined` batches, drains GPU-proven `cooling` tiles stamped `<= cutoff`
///   (only when `cutoff` is `Some` and the sparse fence has passed its pre-flush mark), waits up
///   to `min(50 ms, remaining_deadline)` outside `STATE` if newly retired heaps wait only on
///   `s.fence` (skipping the wait entirely when `deadline` has already expired and deferring
///   unfenced heaps in `s.retired`), and drops every completed `ID3D12Heap` strictly outside `STATE`.
pub(in crate::hle::d3d12x) unsafe fn reclaim_under_pressure_deadline(
    cutoff: Option<std::time::Instant>,
    hard: bool,
    deadline: Option<std::time::Instant>,
) -> SparseReclaimStats {
    const LOCK_WAIT: std::time::Duration = std::time::Duration::from_millis(10);
    const FENCE_WAIT: std::time::Duration = std::time::Duration::from_millis(50);

    let rem_capped = |cap: std::time::Duration| -> std::time::Duration {
        match deadline {
            Some(dl) => dl.saturating_duration_since(std::time::Instant::now()).min(cap),
            None => cap,
        }
    };
    let acquire_state = |cap: std::time::Duration| {
        let wait = rem_capped(cap);
        if wait.is_zero() {
            STATE.try_lock().ok()
        } else {
            try_lock_state_bounded(wait)
        }
    };

    let mut stats = SparseReclaimStats::default();
    if hard || super::super::vram::host_phys_low() {
        stats.readback_pool_freed_bytes = drain_rb_pool();
    }
    if !hard {
        let dropped: Vec<ID3D12Heap> = {
            let Ok(mut g) = STATE.try_lock() else {
                stats.lock_missed = true;
                return stats;
            };
            let _held = holding(Holder::Other);
            let Some(s) = g.as_mut() else { return stats };
            let done = super::super::real::fence_completed(&s.fence);
            let mut gone = s.retire_free_pools_with_policy(
                done,
                std::time::Duration::ZERO,
                effective_cool(false),
            );
            let mut kept = Vec::with_capacity(s.retired.len());
            for (heap, v, at) in std::mem::take(&mut s.retired) {
                if done >= v {
                    gone.push(heap);
                } else {
                    kept.push((heap, v, at));
                }
            }
            s.retired = kept;
            gone
        };
        stats.pools_freed_bytes = dropped.len() * POOL_TILES as usize * TILE;
        drop(dropped);
        return stats;
    }

    let (dropped1, wait_info, sparse_val_at_cutoff): (Vec<ID3D12Heap>, Option<(ID3D12Fence, u64)>, u64) = {
        let Some(mut g) = acquire_state(LOCK_WAIT) else {
            stats.lock_missed = true;
            return stats;
        };
        let _held = holding(Holder::Other);
        let Some(s) = g.as_mut() else { return stats };
        let val_at_cutoff = s.value;
        let pre_done = super::super::real::fence_completed(&s.fence);
        let _ = s.evict_cold_mirrors_to_cap(pre_done);
        let _ = s.flush_parked_with(None);
        let _ = s.drain_quarantined();
        let done = super::super::real::fence_completed(&s.fence);
        if let Some(c) = cutoff {
            if done >= val_at_cutoff {
                stats.cooling_drained_tiles += s.free.drain_cooling_before(&mut s.cooling, c);
            }
        }
        let pressure_cool = effective_cool(true);
        let now = std::time::Instant::now();
        let mut gone = s.retire_free_pools_with_policy(done, std::time::Duration::ZERO, pressure_cool);
        let _ = s.retire_all_free_heaps_now(now);
        let mut kept = Vec::with_capacity(s.retired.len());
        let mut max_pending_retired = 0u64;
        for (heap, v, at) in std::mem::take(&mut s.retired) {
            if done >= v {
                gone.push(heap);
            } else {
                max_pending_retired = max_pending_retired.max(v);
                kept.push((heap, v, at));
            }
        }
        s.retired = kept;
        let need_cutoff_wait = cutoff.is_some() && done < val_at_cutoff && !s.cooling.is_empty();
        let wait_target = max_pending_retired.max(if need_cutoff_wait { val_at_cutoff } else { 0 });
        let wait = (wait_target > done).then(|| (s.fence.clone(), wait_target));
        (gone, wait, val_at_cutoff)
    };
    stats.pools_freed_bytes += dropped1.len() * POOL_TILES as usize * TILE;
    drop(dropped1);

    if let Some((wait_fence, wait_target)) = wait_info {
        let fence_wait = rem_capped(FENCE_WAIT);
        if !fence_wait.is_zero() {
            let _ = wait_sparse_fence_brief(&wait_fence, wait_target, fence_wait);
            let dropped2: Vec<ID3D12Heap> = {
                let Some(mut g) = acquire_state(LOCK_WAIT) else {
                    return stats;
                };
                let _held = holding(Holder::Other);
                let Some(s) = g.as_mut() else { return stats };
                let _ = s.drain_quarantined();
                let done = super::super::real::fence_completed(&s.fence);
                if let Some(c) = cutoff {
                    if done >= sparse_val_at_cutoff {
                        stats.cooling_drained_tiles += s.free.drain_cooling_before(&mut s.cooling, c);
                    }
                }
                let pressure_cool = effective_cool(true);
                let now = std::time::Instant::now();
                let mut gone = s.retire_free_pools_with_policy(done, std::time::Duration::ZERO, pressure_cool);
                let _ = s.retire_all_free_heaps_now(now);
                let mut kept = Vec::with_capacity(s.retired.len());
                for (heap, v, at) in std::mem::take(&mut s.retired) {
                    if done >= v {
                        gone.push(heap);
                    } else {
                        kept.push((heap, v, at));
                    }
                }
                s.retired = kept;
                gone
            };
            stats.pools_freed_bytes += dropped2.len() * POOL_TILES as usize * TILE;
            drop(dropped2);
        }
    }

    stats
}

/// Apply `ResidencyTier::Low` to newly allocated sparse pool heaps strictly outside `STATE`.
pub(super) unsafe fn apply_pending_priorities(pending: Option<(ID3D12Device, Vec<ID3D12Heap>)>) {
    if let Some((dev, heaps)) = pending {
        for heap in &heaps {
            super::super::residency_priority::set_heap(
                &dev,
                heap,
                super::super::residency_priority::ResidencyTier::Low,
            );
        }
    }
}

/// Active pool bytes, occupied tile bytes, retired pool bytes, committed CPU page bytes, and
/// non-local staging/readback buffer bytes, plus whole free heap bytes for `device`, from one state lock so a pool moving to
/// the retired list cannot be counted twice.
pub(in crate::hle::d3d12x) fn memory_bytes_for(device: usize) -> (usize, usize, usize, usize, usize, usize) {
    let g = lock_state();
    let _held = holding(Holder::Other);
    let Some(s) = g.as_ref() else { return (0, 0, 0, 0, 0, 0) };
    let (pools, occupied, retired, committed) = memory_byte_counts(
        device,
        s.dev.as_raw() as usize,
        s.pools.iter().filter(|p| p.is_some()).count(),
        s.free.len(),
        s.retired.len(),
        s.mapped.values().filter(|e| e.src == 0).map(|e| e.holes),
    );
    if device != s.dev.as_raw() as usize {
        return (0, 0, 0, 0, 0, 0);
    }
    let mut non_local = 0usize;
    if s.staging.is_some() {
        non_local = non_local.saturating_add(STAGING);
    }
    if s.zero_buf.is_some() {
        non_local = non_local.saturating_add(ZERO_BUF);
    }
    if s.readback.is_some() {
        non_local = non_local.saturating_add(READBACK_STAGING);
    }
    {
        let rq = s.readbacks.lock().unwrap();
        for j in rq.rb_pool.iter().chain(rq.rb_jobs.iter()) {
            non_local = non_local.saturating_add(j.cap);
        }
    }
    let empty = s.pools.iter().enumerate()
        .filter(|(h, pool)| pool.is_some() && s.free.heap_len(*h) == POOL_TILES as usize).count();
    (pools, occupied, retired, committed, non_local, empty.saturating_mul(POOL_TILES as usize).saturating_mul(TILE))
}

pub(super) fn memory_byte_counts(
    device: usize,
    owner: usize,
    active_pools: usize,
    free_tiles: usize,
    retired_pools: usize,
    mapped_holes: impl Iterator<Item = u16>,
) -> (usize, usize, usize, usize) {
    if device != owner {
        return (0, 0, 0, 0);
    }
    let pool_bytes = (POOL_TILES as usize).saturating_mul(TILE);
    let pools = active_pools.saturating_mul(pool_bytes);
    let occupied = pools.saturating_sub(free_tiles.saturating_mul(TILE));
    let retired = retired_pools.saturating_mul(pool_bytes);
    let committed = mapped_holes.fold(0usize, |bytes, holes| {
        let pages = PAGES_PER_TILE.saturating_sub(holes.count_ones() as usize);
        bytes.saturating_add(pages.saturating_mul(PAGE))
    });
    (pools, occupied, retired, committed)
}

static SPARSE_TILE_NONE: AtomicU64 = AtomicU64::new(0);

/// Number of times `State::take_tile` returned `None` (genuine `CreateHeap` OOM after sparse
/// reclaim + retry). Soft `UCL_LOCAL_BUDGET` pressure never causes `take_tile` to return `None`.
pub(in crate::hle::d3d12x) fn tile_none_count() -> u64 {
    SPARSE_TILE_NONE.load(Ordering::Relaxed)
}

impl State {
    /// Flush parked/pending sparse unmaps, optionally wait briefly on the sparse queue fence,
    /// drain quarantined/retired pools, and reclaim finished page views. Returns a newly freed
    /// tile immediately if one became ready without creating a new heap.
    unsafe fn reclaim_local_sparse_inner(&mut self, wait_fence: bool) -> Option<((u32, u32), bool)> {
        let _ = self.flush_parked_with(None);
        self.flush_pending();
        if wait_fence {
            let target = self.value;
            if target != 0 && super::super::real::fence_completed(&self.fence) < target {
                if self.fence.SetEventOnCompletion(target, self.event).is_ok() {
                    let _ = windows::Win32::System::Threading::WaitForSingleObject(self.event, 100);
                }
            }
        }
        self.drain_quarantined();
        let done = super::super::real::fence_completed(&self.fence);
        self.retire_free_pools_with(done);
        let mut kept = Vec::with_capacity(self.retired.len());
        for (h, v, at) in std::mem::take(&mut self.retired) {
            if done >= v {
                drop(h);
            } else {
                kept.push((h, v, at));
            }
        }
        self.retired = kept;
        if let Some(t) = reuse_tile_with(
            &mut self.free,
            &mut self.cooling,
            std::time::Instant::now(),
            effective_cool(super::super::vram::local_pressure_active()),
        ) {
            return Some((t, true));
        }
        if let Some((h_reuse, _, _)) = self.retired.pop() {
            let h = self.add_pool(h_reuse);
            return Some(((h, 0), true));
        }
        // Reclaim retired non-`again` page views directly under STATE without waiting for
        // title queues, so any already-marked finished batch drops before retrying CreateHeap.
        let _ = self.flush_views();
        let _ = self.views_pass();
        None
    }

    /// Flush parked/pending sparse unmaps, wait briefly on the sparse queue fence, drain
    /// quarantined/retired pools, and reclaim finished page views. Returns a newly freed tile
    /// immediately if one became ready without creating a new heap.
    unsafe fn reclaim_local_sparse(&mut self) -> Option<((u32, u32), bool)> {
        self.reclaim_local_sparse_inner(true)
    }

    /// A pool tile (true: used before, to be cleared). One freed less than `COOL` ago, or one
    /// still `quarantined`, is not taken: a retired pool is taken back or a heap made instead.
    /// (Parked tiles are not flushed for it: freed now, they would wait and cool all the same.)
    pub(super) unsafe fn take_tile(&mut self) -> Option<((u32, u32), bool)> {
        #[cfg(test)]
        if tests::NO_TILES.with(|c| c.get()) {
            return None;
        }
        self.drain_quarantined();
        if let Some(t) = reuse_tile_with(
            &mut self.free,
            &mut self.cooling,
            std::time::Instant::now(),
            effective_cool(super::super::vram::local_pressure_active()),
        ) {
            return Some((t, true));
        }
        // a pool retired a moment ago (its last tile came free) is taken back before a new
        // heap is made: freeing and allocating a tile in turn made a new pool each time,
        // up to 18 GB of retired heaps in 2 s (#913). Its tiles are reused as freed tiles are
        // (zeroed), and they all cooled before it was retired.
        if let Some((heap, _, _)) = self.retired.pop() {
            let h = self.add_pool(heap);
            return Some(((h, 0), true));
        }
        let alloc_bytes = POOL_TILES as u64 * TILE as u64;
        // Video-memory residency ceilings (`UCL_LOCAL_BUDGET` / `UCL_RESIDENCY_HEADROOM_MB`):
        // pre-reserve `alloc_bytes` when under ceiling. When over ceiling, `reserve_local_budget`
        // wakes `ucl-local-reclaim` asynchronously off the STATE thread — NEVER refuse a sparse
        // window tile to `None` solely due to soft local budget: sparse windows back title-visible
        // CPU/GPU unified memory and GPU-view mirrors, where NULL tiles silently drop GPU writes
        // and read zeros (causing title null-deref crashes). Try a non-blocking local sparse
        // reclaim first to reuse a freed tile without growing VRAM; if none is ready, proceed with
        // `CreateHeap` and account it via `note_local_budget_default_alloc`.
        let reservation = match super::super::vram::reserve_local_budget(&self.dev, alloc_bytes) {
            Ok(r) => Some(r),
            Err(_refusal) => {
                if let Some(reused) = self.reclaim_local_sparse_inner(false) {
                    return Some(reused);
                }
                None
            }
        };
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: alloc_bytes,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
        };
        // (a heap takes its time, with the state locked: what waits for its mapping goes first, a
        // CPU signal that asks meanwhile gives up after 2 ms)
        self.flush_pending();
        let mut heap: Option<ID3D12Heap> = None;
        unsafe fn create_pool_heap(dev: &ID3D12Device, desc: &D3D12_HEAP_DESC, heap: &mut Option<ID3D12Heap>) -> windows::core::Result<()> {
            #[cfg(test)]
            if tests::FAIL_HEAPS.with(|c| {
                let n = c.get();
                if n > 0 {
                    c.set(n - 1);
                    true
                } else {
                    false
                }
            }) {
                return Err(windows::core::Error::from(windows::Win32::Foundation::E_OUTOFMEMORY));
            }
            super::super::title_textures::own_work(|| dev.CreateHeap(desc, heap))
        }
        if let Err(e) = create_pool_heap(&self.dev, &desc, &mut heap) {
            // Pressure recovery within sparse state: flush parked unmaps, wait briefly on our
            // sparse queue fence, drain quarantined/retired heaps, reuse a freed tile if any
            // became ready, otherwise retry CreateHeap once before reporting OOM.
            if let Some(reused) = self.reclaim_local_sparse() {
                return Some(reused);
            }
            if let Err(e2) = create_pool_heap(&self.dev, &desc, &mut heap) {
                let n = SPARSE_TILE_NONE.fetch_add(1, Ordering::Relaxed) + 1;
                crate::xlog_error!("sparse windows: take_tile failed with OOM after sparse reclaim ({e2}); sparse_tile_none={n}");
                let _ = e;
                return None;
            }
        }
        let Some(heap) = heap else {
            let n = SPARSE_TILE_NONE.fetch_add(1, Ordering::Relaxed) + 1;
            crate::xlog_error!("sparse windows: take_tile got null heap from CreateHeap; sparse_tile_none={n}");
            return None;
        };
        match reservation {
            Some(r) => r.commit(alloc_bytes),
            None => super::super::vram::note_local_budget_default_alloc(&self.dev, alloc_bytes),
        }
        if super::super::residency_priority::enabled() {
            self.pending_priority_heaps.push(heap.clone());
        }
        let _ = heap.SetName(windows::core::w!("ucl sparse tile pool"));
        let h = self.add_pool(heap);
        Some(((h, 0), false))
    }

    /// Take newly allocated sparse tile pool heaps to tag with `ResidencyTier::Low` strictly
    /// after dropping `STATE`.
    pub(super) fn take_pending_priority_heaps(&mut self) -> Option<(ID3D12Device, Vec<ID3D12Heap>)> {
        if self.pending_priority_heaps.is_empty() {
            return None;
        }
        Some((self.dev.clone(), std::mem::take(&mut self.pending_priority_heaps)))
    }

    /// `heap` becomes a pool (in a given-back pool's index if there is one); its tiles but the
    /// first, which the caller takes, go to the free list.
    fn add_pool(&mut self, heap: ID3D12Heap) -> u32 {
        let h = match self.pools.iter().position(|p| p.is_none()) {
            Some(i) => {
                self.pools[i] = Some(heap);
                i as u32
            }
            None => {
                self.pools.push(Some(heap));
                self.pools.len() as u32 - 1
            }
        };
        self.free.add_heap(h);
        h
    }

    /// Move every live pool heap whose free list already holds all `POOL_TILES` tiles into
    /// `self.retired` stamped with `(self.value, now)`.
    pub(super) fn retire_all_free_heaps_now(&mut self, now: std::time::Instant) -> usize {
        let mut retired = 0usize;
        for h in 0..self.pools.len() {
            if self.pools[h].is_some() && self.free.heap_len(h) >= POOL_TILES as usize {
                self.free.clear_heap(h);
                if let Some(heap) = self.pools[h].take() {
                    self.retired.push((heap, self.value, now));
                    retired += 1;
                }
            }
        }
        retired
    }

    /// Pools whose every tile is free again (cooled, `COOL`) go (their video memory – and as much
    /// of the system's commit: a retail game's homes of physical pages left 0.75 GB of pools for
    /// 0.29 GB of tiles in use). Call after their tiles are unmapped and signalled. `done`: the
    /// value the sparse queue's fence has reached. Returns GPU-completed retired heaps whose hold
    /// age `>= retired_hold` so callers can drop them cleanly.
    pub(super) fn retire_free_pools_with_policy(
        &mut self,
        done: u64,
        retired_hold: std::time::Duration,
        cool: std::time::Duration,
    ) -> Vec<ID3D12Heap> {
        let now = std::time::Instant::now();
        self.retire_tried = now;
        let mut kept = Vec::with_capacity(self.retired.len());
        let mut released = Vec::new();
        for (heap, v, at) in std::mem::take(&mut self.retired) {
            if done >= v && now.duration_since(at) >= retired_hold {
                released.push(heap);
            } else {
                kept.push((heap, v, at));
            }
        }
        self.retired = kept;
        self.free.drain_cooling_with(&mut self.cooling, now, cool);
        let gone: Vec<usize> = free_heaps_with(&self.free, &self.cooling, self.pools.len(), now, cool)
            .into_iter()
            .filter(|&h| self.pools[h].is_some())
            .collect();
        for h in gone {
            self.free.clear_heap(h);
            if let Some(heap) = self.pools[h].take() {
                self.retired.push((heap, self.value, now));
            }
        }
        released
    }

    pub(super) fn retire_free_pools_with(&mut self, done: u64) {
        let pressure = super::super::vram::local_pressure_active();
        let hold = sparse_retired_hold(pressure);
        let cool = effective_cool(pressure);
        let released = self.retire_free_pools_with_policy(done, hold, cool);
        drop(released);
    }

    pub(super) fn retire_free_pools(&mut self) {
        self.retire_free_pools_with(unsafe { super::super::real::fence_completed(&self.fence) });
    }

    /// Map `tiles` (tile addresses) of `res` (starting at `res_base`) onto pool tiles,
    /// batched per pool heap with contiguous runs merged into single regions.
    pub(super) unsafe fn map_tiles(&self, res: &ID3D12Resource, res_base: usize, tiles: &[(usize, (u32, u32))]) {
        if tiles.is_empty() {
            return;
        }
        let mut by_heap: FxHashMap<u32, Vec<(u32, u32)>> = FxHashMap::default();
        debug_assert!(tiles.iter().all(|t| t.1 != LAZY), "a tile with no video memory is mapped nowhere");
        for &(a, (h, t)) in tiles {
            by_heap.entry(h).or_default().push((((a - res_base) / TILE) as u32, t));
        }
        count_tile_calls(res_base, false, by_heap.len(), tiles.len());
        if super::super::sparse_submit_ring::on() {
            // (done once the next value on the same queue is signalled)
            self.ring_remaps.borrow_mut().note(tiles.iter().map(|t| t.0), self.value + 1);
        }
        for (h, mut pairs) in by_heap {
            pairs.sort_unstable_by_key(|&(x, _)| x);
            let mut coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = Vec::with_capacity(pairs.len());
            let mut regions: Vec<D3D12_TILE_REGION_SIZE> = Vec::with_capacity(pairs.len());
            let mut flags: Vec<D3D12_TILE_RANGE_FLAGS> = Vec::with_capacity(pairs.len());
            let mut offsets: Vec<u32> = Vec::with_capacity(pairs.len());
            let mut counts: Vec<u32> = Vec::with_capacity(pairs.len());
            let mut i = 0;
            while i < pairs.len() {
                let (x0, t0) = pairs[i];
                let mut run = 1u32;
                while i + (run as usize) < pairs.len() {
                    let (nx, nt) = pairs[i + run as usize];
                    if nx == x0 + run && nt == t0 + run {
                        run += 1;
                    } else {
                        break;
                    }
                }
                coords.push(D3D12_TILED_RESOURCE_COORDINATE { X: x0, ..Default::default() });
                regions.push(D3D12_TILE_REGION_SIZE { NumTiles: run, UseBox: false.into(), ..Default::default() });
                flags.push(D3D12_TILE_RANGE_FLAG_NONE);
                offsets.push(t0);
                counts.push(run);
                i += run as usize;
            }
            super::super::real::send_tile_mapping(&self.queue, || {
                self.queue.UpdateTileMappings(
                    res,
                    coords.len() as u32,
                    Some(coords.as_ptr()),
                    Some(regions.as_ptr()),
                    self.pools[h as usize].as_ref().expect("a pool tile of a live pool"),
                    flags.len() as u32,
                    Some(flags.as_ptr()),
                    Some(offsets.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            });
        }
        #[cfg(test)]
        if self.page_views.is_some() {
            let res_va = res.GetGPUVirtualAddress();
            let mut sent = self.sent_tiles.borrow_mut();
            for &(a, _) in tiles {
                sent.push((res_va + (a - res_base) as u64, false));
            }
        }
    }

    pub(super) unsafe fn unmap_tiles(&self, res: &ID3D12Resource, res_base: usize, tiles: &[usize]) {
        if tiles.is_empty() {
            return;
        }
        let mut xs: Vec<u32> = tiles.iter().map(|&a| ((a - res_base) / TILE) as u32).collect();
        xs.sort_unstable();
        let mut coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = Vec::with_capacity(xs.len());
        let mut regions: Vec<D3D12_TILE_REGION_SIZE> = Vec::with_capacity(xs.len());
        let mut flags: Vec<D3D12_TILE_RANGE_FLAGS> = Vec::with_capacity(xs.len());
        let mut offsets: Vec<u32> = Vec::with_capacity(xs.len());
        let mut counts: Vec<u32> = Vec::with_capacity(xs.len());
        // (`UCL_VIEW_POISON`: onto the poison tile; otherwise on Tier-1 devices onto the shared
        // contiguous zero heap in `FLAG_NONE` chunks so adjacent tiles coalesce in the kernel VM map)
        let (fallback, zero_tiles, is_poison) = if let Some(p) = self.poison.as_ref() {
            (Some(&p.heap), 0u32, true)
        } else if let Some((h, t)) = self.zero_heap.as_ref() {
            (Some(h), *t, false)
        } else {
            (None, 0u32, false)
        };
        let mut i = 0;
        while i < xs.len() {
            let x0 = xs[i];
            let mut run = 1u32;
            while i + (run as usize) < xs.len() && xs[i + run as usize] == x0 + run {
                run += 1;
            }
            coords.push(D3D12_TILED_RESOURCE_COORDINATE { X: x0, ..Default::default() });
            regions.push(D3D12_TILE_REGION_SIZE { NumTiles: run, UseBox: false.into(), ..Default::default() });
            push_unmap_tile_ranges(run, zero_tiles, is_poison, &mut flags, &mut offsets, &mut counts);
            i += run as usize;
        }
        count_tile_calls(res_base, true, 1, tiles.len());
        if super::super::sparse_submit_ring::on() {
            self.ring_remaps.borrow_mut().note(tiles.iter().copied(), self.value + 1);
        }
        super::super::real::send_tile_mapping(&self.queue, || {
            self.queue.UpdateTileMappings(
                res,
                coords.len() as u32,
                Some(coords.as_ptr()),
                Some(regions.as_ptr()),
                fallback,
                flags.len() as u32,
                Some(flags.as_ptr()),
                fallback.map(|_| offsets.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        });
        #[cfg(test)]
        if self.page_views.is_some() {
            let res_va = res.GetGPUVirtualAddress();
            let mut sent = self.sent_tiles.borrow_mut();
            for &a in tiles {
                sent.push((res_va + (a - res_base) as u64, true));
            }
        }
    }

    /// `UCL_VIEW_POISON`: every tile of `res` (`tiles` of them) onto the poison tile, before the
    /// tiles with video memory are mapped over it.
    pub(super) unsafe fn poison_all(&self, res: &ID3D12Resource, tiles: u32) {
        let Some(p) = &self.poison else { return };
        if tiles == 0 {
            return;
        }
        if super::super::sparse_submit_ring::on() {
            // (whole windows: counted, not kept tile by tile)
            self.ring_remaps.borrow_mut().note_count(tiles as u64, self.value + 1);
        }
        let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
        let region = D3D12_TILE_REGION_SIZE { NumTiles: tiles, UseBox: false.into(), ..Default::default() };
        let (flag, off) = (D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE, 0u32);
        super::super::real::send_tile_mapping(&self.queue, || self.queue.UpdateTileMappings(res, 1, Some(&coord), Some(&region), &p.heap, 1, Some(&flag), Some(&off), Some(&tiles), D3D12_TILE_MAPPING_FLAG_NONE));
    }

    /// `UCL_VIEW_POISON`: a tile of video memory filled with `pattern`, and every tile of the
    /// windows mapped onto it (one call each, before any has video memory of its own); unmapped
    /// tiles go back to it from here on (`unmap_tiles`), and a buffer placed in a window starts
    /// on it (`place_buffer`). Many tiles of reserved buffers on one tile of a heap is what
    /// `REUSE_SINGLE_TILE` is for. Logged and left off when the tile cannot be made.
    pub(super) unsafe fn poison_windows(&mut self, pattern: u32) {
        let made = (|| -> windows::core::Result<Poison> {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: TILE as u64,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
            };
            let mut heap: Option<ID3D12Heap> = None;
            super::super::title_textures::own_work(|| self.dev.CreateHeap(&desc, &mut heap))?;
            let heap = heap.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?;
            let _ = heap.SetName(windows::core::w!("ucl poison tile"));
            let mut d = buffer_desc(TILE as u64);
            d.Flags = D3D12_RESOURCE_FLAG_NONE;
            let mut buf: Option<ID3D12Resource> = None;
            super::super::title_textures::own_work(|| {
                self.dev.CreatePlacedResource(&heap, 0, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut buf)
            })?;
            let Some(buf) = buf else { return Err(windows::Win32::Foundation::E_FAIL.into()) };
            let src = create_internal_committed_buffer(
                &self.dev,
                D3D12_HEAP_TYPE_UPLOAD,
                TILE as u64,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )?;
            let mut p = std::ptr::null_mut();
            src.Map(0, None, Some(&mut p))?;
            std::slice::from_raw_parts_mut(p as *mut u32, TILE / 4).fill(pattern);
            src.Unmap(0, None);
            Ok(Poison { heap, buf, src, at: std::time::Instant::now() })
        })();
        match made {
            Ok(p) => self.poison = Some(p),
            Err(e) => {
                crate::xlog_warn!("UCL_VIEW_POISON: no poison tile ({e}) – tiles without video memory read zeros");
                return;
            }
        }
        let windows: Vec<ID3D12Resource> = self.windows.iter().map(|w| w.1.clone()).collect();
        let mut tiles = 0u64;
        for r in &windows {
            let n = (r.GetDesc().Width as usize).div_ceil(TILE) as u32;
            self.poison_all(r, n);
            tiles += n as u64;
        }
        self.refresh_poison();
        crate::xlog_info!("UCL_VIEW_POISON: {tiles} tiles of {} window(s) show {pattern:#010x} where they have no video memory", windows.len());
    }

    /// The poison tile filled with its pattern again (at most once every 16 ms: at a submit),
    /// on the sparse queue the title's queues wait for.
    pub(super) unsafe fn refresh_poison(&mut self) {
        let Some((buf, src)) = self.poison.as_mut().map(|p| {
            p.at = std::time::Instant::now();
            (p.buf.clone(), p.src.clone())
        }) else {
            return;
        };
        // (no slot free without a wait, or none could be reset: the pattern goes back at a later submit)
        let BeginSlot::Ready(idx) = self.begin_slot() else { return };
        self.slots[idx].list.CopyBufferRegion(&buf, 0, &src, 0, TILE as u64);
        if super::super::sparse_submit_ring::on() {
            self.slots[idx].tally.copy_elsewhere(TILE);
        }
        let _ = self.submit_slot(idx, super::super::sparse_submit_ring::Kind::Other);
    }

    /// `ensure_mapped` for a commit with `lazy_commits`: the tiles of `[a, a + n)` are listed
    /// (watched, scanned, their holes kept) with no video memory (`LAZY`). A tile still mapped
    /// from before (parked, or kept for a buffer) is taken back as it is.
    pub(super) unsafe fn ensure_listed(&mut self, a: usize, n: usize) {
        let end = a.saturating_add(n);
        let mut t = a & !(TILE - 1);
        let mut new = false;
        while t < end {
            if !self.mapped.contains_key(&t) && !self.mirror_src.contains_key(&t) && self.window_index(t).is_some() {
                if self.parked.contains_key(&t) || self.kept.contains_key(&t) {
                    self.ensure_mapped(t, TILE, |_| (0xFFFF, 0));
                } else {
                    self.insert_tile(t, TileEntry::with_holes(LAZY, 0xFFFF));
                    early_add(&mut self.runs, t, t + TILE);
                    new = true;
                }
            }
            match t.checked_add(TILE) {
                Some(next) => t = next,
                None => break,
            }
        }
        if new {
            MAPPED_GEN.fetch_add(1, Ordering::Release);
        }
    }

    /// The `LAZY` tiles of `[a, a + n)` get their video memory now (their mapping is pending,
    /// as `ensure_mapped` leaves it): (the tiles that did, those left without). A tile used
    /// before goes to `reused` as the run to clear, which the caller sees to before anything is
    /// written there. A moment after no video memory was found (`no_memory`) only tiles at hand
    /// are taken, as in `new_mirror`, but with `force` (a placed buffer maps its tiles once).
    pub(super) unsafe fn materialize(&mut self, a: usize, n: usize, force: bool, reused: &mut Vec<(usize, usize)>) -> (usize, usize) {
        let end = a.saturating_add(n);
        let mut t = a & !(TILE - 1);
        let (mut got, mut left) = (0, 0);
        while t < end {
            if self.mapped.get(&t).is_some_and(|e| e.pool == LAZY) {
                let at_hand = !self.free.is_empty()
                    || cooled_with(
                        &self.cooling,
                        std::time::Instant::now(),
                        effective_cool(super::super::vram::local_pressure_active()),
                    )
                    || !self.retired.is_empty();
                let wait = left > 0 || (!force && self.short_of_memory() && !at_hand);
                match if wait { None } else { self.take_tile() } {
                    Some((tile, used)) => {
                        debug_assert!(
                            !self.is_view_live_or_leaving(t),
                            "LAZY tile {t:#x} must not coexist with a live or leaving page view"
                        );
                        let not_before = self.value + 1;
                        if let Some(e) = self.mapped.get_mut(&t) {
                            e.pool = tile;
                            e.not_before = not_before;
                        }
                        self.demoted_lazy = self.demoted_lazy.saturating_sub(1);
                        if used {
                            reused.push((t, TILE));
                        }
                        self.pending.push(t);
                        got += 1;
                    }
                    None => {
                        if !wait {
                            self.no_memory = Some(std::time::Instant::now());
                        }
                        left += 1;
                    }
                }
            }
            match t.checked_add(TILE) {
                Some(next) => t = next,
                None => break,
            }
        }
        (got, left)
    }

    /// The title's lists about to be submitted write `ranges` on the GPU (`will_write`): their
    /// tiles listed with no video memory get it, cleared at this submit before the lists run.
    pub(super) unsafe fn give_memory(&mut self, ranges: &[(usize, usize)]) {
        let mut reused = Vec::new();
        for &(a, n) in ranges {
            self.materialize(a, n, false, &mut reused);
        }
        self.to_zero.extend(reused);
    }

    /// tiles of `[a, a + n)` get video memory (mapped in their window); `initial_state` supplies
    /// the initial `(holes, untrusted protection)` masks for each newly mapped 64 KiB tile. Tiles
    /// over a CPU view (`mirror_src`) are left to `new_mirror`.
    pub(super) unsafe fn ensure_mapped(&mut self, a: usize, n: usize, mut initial_state: impl FnMut(usize) -> (u16, u16)) {
        if n == 0 {
            return;
        }
        let first = a & !(TILE - 1);
        let end = a.saturating_add(n);
        let mut new = false;
        let mut unparked = false;
        let mut detach_by_window: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        let mut t = first;
        while t < end {
            if !self.mapped.contains_key(&t) && !self.mirror_src.contains_key(&t) && self.window_index(t).is_some() {
                // still mapped there: no new mapping, what it held is cleared — unless another
                // live VA currently aliases this pool tile, in which case detaching `t` to a fresh
                // tile avoids zeroing or clobbering the other holder's data.
                let reuse_existing = self
                    .parked
                    .get(&t)
                    .or_else(|| self.kept.get(&t))
                    .copied()
                    .filter(|&tile| !alias_has_other_holder(&self.aliased_tiles, t, tile));
                if let Some(tile) = reuse_existing {
                    self.parked.remove(&t);
                    self.kept.remove(&t);
                    self.forget_tile_phys_home(tile);
                    let (holes, not_rw) = initial_state(t);
                    let mut entry = TileEntry::with_holes(tile, holes);
                    entry.not_rw = not_rw;
                    entry.not_before = self.value + 1;
                    self.insert_tile(t, entry);
                    early_add(&mut self.runs, t, t + TILE);
                    self.to_zero.insert((t, TILE));
                    unparked = true;
                } else {
                    let Some((tile, reused)) = self.take_tile() else {
                        if super::super::vram::local_budget_enabled() {
                            self.no_memory = Some(std::time::Instant::now());
                        }
                        // Detach any stale parked/kept aliased window mapping from `t..end` so
                        // the window cannot keep showing the previous page while another live VA
                        // and any placed buffer keep `old_tile`.
                        if !self.aliased_tiles.is_empty() {
                            while t < end {
                                if !self.mapped.contains_key(&t) && !self.mirror_src.contains_key(&t) {
                                    let stale = self
                                        .parked
                                        .get(&t)
                                        .or_else(|| self.kept.get(&t))
                                        .copied()
                                        .filter(|&old| alias_has_other_holder(&self.aliased_tiles, t, old));
                                    if let Some(old_tile) = stale {
                                        self.parked.remove(&t);
                                        self.kept.remove(&t);
                                        alias_remove_holder(&mut self.aliased_tiles, t, old_tile);
                                        if let Some(wi) = self.window_index(t) {
                                            detach_by_window.entry(wi).or_default().push(t);
                                        }
                                    }
                                }
                                match t.checked_add(TILE) {
                                    Some(next) => t = next,
                                    None => break,
                                }
                            }
                        }
                        break;
                    };
                    if let Some(old_tile) = self.parked.remove(&t).or_else(|| self.kept.remove(&t)) {
                        alias_remove_holder(&mut self.aliased_tiles, t, old_tile);
                    }
                    let (holes, not_rw) = initial_state(t);
                    let mut entry = TileEntry::with_holes(tile, holes);
                    entry.not_rw = not_rw;
                    entry.not_before = self.value + 1;
                    self.insert_tile(t, entry);
                    early_add(&mut self.runs, t, t + TILE);
                    if reused {
                        self.to_zero.insert((t, TILE));
                    }
                    self.pending.push(t);
                    new = true;
                }
            }
            match t.checked_add(TILE) {
                Some(next) => t = next,
                None => break,
            }
        }
        if !detach_by_window.is_empty() {
            let mut detached_ws: Vec<usize> = Vec::new();
            for (wi, ts) in detach_by_window {
                let (b, r) = (self.windows[wi].0, self.windows[wi].1.clone());
                TILE_WORK[2].fetch_add(ts.len() as u64, Ordering::Relaxed);
                self.unmap_tiles(&r, b, &ts);
                if self.page_views.is_some() {
                    detached_ws.extend(ts);
                }
            }
            self.mapping_epoch = self.mapping_epoch.wrapping_add(1);
            let _ = self.signal();
            let val = self.value;
            if let Some(pv) = self.page_views.as_mut() {
                pv.record_called(&detached_ws, val);
            }
            unparked = true;
        }
        if new || unparked {
            MAPPED_GEN.fetch_add(1, Ordering::Release);
        }
        if self.pending.len() >= PENDING_MAX {
            self.flush_pending();
        } else if !self.pending.is_empty() {
            pending_soon();
        }
    }

    /// The pending tiles (`pending`) mapped onto their pool tiles, one call per window, then the
    /// fence signalled (title queues wait for it in `before_execute`). An address decommitted
    /// since has no `mapped` entry and is skipped; one committed again maps its current tile. One
    /// decommitted and parked (or kept for a placed buffer) stays pending: its mapping was never
    /// sent, and a commit that takes it back from there sends none.
    pub(super) unsafe fn flush_pending(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let mut addrs = std::mem::take(&mut self.pending);
        addrs.sort_unstable();
        addrs.dedup();
        let mut by_window: FxHashMap<usize, Vec<(usize, (u32, u32))>> = FxHashMap::default();
        for t in addrs {
            if let (Some(e), Some(wi)) = (self.mapped.get(&t).filter(|e| e.pool != LAZY), self.window_index(t)) {
                by_window.entry(wi).or_default().push((t, e.pool));
            } else if self.parked.contains_key(&t) || self.kept.contains_key(&t) {
                self.pending.push(t);
            }
        }
        if by_window.is_empty() {
            return;
        }
        let mut sent_ws: Vec<usize> = Vec::new();
        for (wi, tiles) in by_window {
            let (b, r) = (self.windows[wi].0, self.windows[wi].1.clone());
            TILE_WORK[0].fetch_add(tiles.len() as u64, Ordering::Relaxed);
            TILE_WORK[1].fetch_add(1, Ordering::Relaxed);
            self.map_tiles(&r, b, &tiles);
            if self.page_views.is_some() {
                sent_ws.extend(tiles.iter().map(|&(w, _)| w));
            }
        }
        let _ = self.signal();
        let val = self.value;
        if let Some(pv) = self.page_views.as_mut() {
            pv.record_called(&sent_ws, val);
        }
    }
}

impl State {
    /// A pool tile a buffer used at `t` is freed (`cooling`), unless its window maps it, it
    /// is parked there, it waits in `quarantined`, or another buffer uses it. Kept mapped for
    /// the buffer: parked from here on.
    pub(super) fn release_if_unused(&mut self, t: usize, tile: (u32, u32)) {
        if self.pinned.contains_key(&tile) {
            return;
        }
        if let Some(holders) = self.aliased_tiles.get(&tile).cloned() {
            for &va in &holders {
                if self.kept.get(&va) == Some(&tile) {
                    self.kept.remove(&va);
                    self.parked.insert(va, tile);
                }
            }
            let still_live = holders.iter().any(|&va| {
                self.mapped.get(&va).is_some_and(|e| e.pool == tile) || self.parked.get(&va) == Some(&tile)
            });
            if still_live {
                return;
            }
            self.aliased_tiles.remove(&tile);
            self.forget_tile_phys_home(tile);
            if !self.quarantined.iter().any(|b| b.tiles.contains(&tile)) {
                self.cooling.push_back((tile, std::time::Instant::now()));
            }
            return;
        }
        if self.kept.get(&t) == Some(&tile) {
            self.kept.remove(&t);
            self.parked.insert(t, tile);
            return;
        }
        if self.mapped.get(&t).is_none_or(|e| e.pool != tile)
            && self.parked.get(&t) != Some(&tile)
            && !self.quarantined.iter().any(|b| b.tiles.contains(&tile))
        {
            self.cooling.push_back((tile, std::time::Instant::now()));
        }
    }

    /// Filter candidate title queues to those on `dev`, excluding `sparse_queue` and deduplicating
    /// by raw address. Kept queues go into `kept`; rejected and duplicate queues go into
    /// `rejected` so callers release them off-thread via `present::drop_later`.
    pub(super) unsafe fn choose_queues(
        dev: &ID3D12Device,
        sparse_queue: usize,
        candidates: impl IntoIterator<Item = ID3D12CommandQueue>,
        seen: &mut Vec<usize>,
        kept: &mut Vec<ID3D12CommandQueue>,
        rejected: &mut Vec<ID3D12CommandQueue>,
    ) {
        for q in candidates {
            let key = q.as_raw() as usize;
            if key == sparse_queue || seen.contains(&key) {
                rejected.push(q);
                continue;
            }
            let mut qdev: Option<ID3D12Device> = None;
            if q.GetDevice(&mut qdev).is_err() || qdev.as_ref().is_none_or(|d| d.as_raw() != dev.as_raw()) {
                rejected.push(q);
                continue;
            }
            seen.push(key);
            kept.push(q);
        }
    }

    pub(super) fn completion_snapshot_try() -> super::super::present::QueueCompletionTry {
        #[cfg(test)]
        if let Some(snap) = tests::take_test_completion_snapshot_try() {
            return snap;
        }
        super::super::present::try_queue_completion_snapshot()
    }

    /// The fence `advance_all_open_quarantined` and `views_pass` signal on title queue `q` after
    /// its work, made now (once per queue; a queue of another device, e.g. an isolated unit
    /// test's, is left out). Which queues get a mark is `present`'s registry
    /// (`try_queue_completion_snapshot`), so a queue is never kept alive here; `forget_queue` drops
    /// its entry when it goes. False: no fence could be made.
    pub(super) unsafe fn note_queue(&mut self, q: &ID3D12CommandQueue) -> bool {
        let key = q.as_raw() as usize;
        if key == self.queue.as_raw() as usize || self.queue_fences.contains_key(&key) {
            return true;
        }
        let mut qdev: Option<ID3D12Device> = None;
        if q.GetDevice(&mut qdev).is_err() || qdev.as_ref().is_none_or(|d| d.as_raw() != self.dev.as_raw()) {
            return true;
        }
        match self.dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) {
            Ok(fence) => {
                self.queue_fences.insert(key, (fence, 0));
                true
            }
            Err(_) => false,
        }
    }

    pub(super) unsafe fn quarantine_tiles_with(
        &mut self,
        tiles: Vec<(u32, u32)>,
        extra: Option<&ID3D12CommandQueue>,
        snapshot: impl FnOnce() -> super::super::present::QueueCompletionTry,
    ) {
        if tiles.is_empty() {
            return;
        }
        let extra_owned = extra
            .filter(|q| super::super::present::queue_accepts_internal_work(q.as_raw() as usize))
            .cloned();
        let behind = Behind::new((self.fence.clone(), self.value), extra_owned);
        self.quarantined.push_back(RetiredTiles { tiles, behind, at: std::time::Instant::now() });
        self.advance_all_open_quarantined(snapshot);
    }

    /// Advance every open (`!failed && !ready_to_check`) quarantined batch without blocking on the
    /// queue registry or any title queue's submit lease, and without dropping any
    /// `ID3D12CommandQueue` under `STATE`:
    /// 1. If any batch is unasked (`!failed && !asked`), query `snapshot()` once (leaving `Pending`
    ///    open for retry, failing closed on `Failed`, or filtering `todo + active` through
    ///    `choose_queues` on `Ready`).
    /// 2. For every asked batch with remaining `todo`, signal each distinct queue at most once via
    ///    `try_native_queue_signal`, sharing that `(fence, value)` mark across all open batches
    ///    that had the queue in `todo` (every batch was unmapped before this signal, so a later
    ///    mark covers a superset). Unasked batches are skipped so raw `extra` queues are never
    ///    signaled before `choose_queues` filters them. All dropped queue references go through
    ///    `present::drop_later`.
    unsafe fn advance_all_open_quarantined(&mut self, snapshot: impl FnOnce() -> super::super::present::QueueCompletionTry) {
        enum SignalOnce {
            Busy,
            Signaled(ID3D12Fence, u64),
            Failed,
        }

        let sparse_raw = self.queue.as_raw() as usize;
        let mut to_drop: Vec<ID3D12CommandQueue> = Vec::new();
        let any_unasked = self.quarantined.iter().any(|b| !b.behind.failed && !b.behind.asked);
        if any_unasked {
            match snapshot() {
                super::super::present::QueueCompletionTry::Pending => {}
                super::super::present::QueueCompletionTry::Failed => {
                    for b in &mut self.quarantined {
                        if !b.behind.failed && !b.behind.asked {
                            b.behind.failed = true;
                            to_drop.extend(b.behind.todo.drain(..));
                        }
                    }
                }
                super::super::present::QueueCompletionTry::Ready { active, retiring } => {
                    for b in &mut self.quarantined {
                        if b.behind.failed || b.behind.asked {
                            continue;
                        }
                        b.behind.marks.extend(retiring.iter().cloned());
                        let existing = std::mem::take(&mut b.behind.todo);
                        let mut seen = Vec::with_capacity(existing.len() + active.len());
                        let mut kept = Vec::with_capacity(existing.len() + active.len());
                        Self::choose_queues(
                            &self.dev,
                            sparse_raw,
                            existing.into_iter().chain(active.iter().cloned()),
                            &mut seen,
                            &mut kept,
                            &mut to_drop,
                        );
                        b.behind.todo = kept;
                        b.behind.asked = true;
                    }
                    to_drop.extend(active);
                }
            }
        }
        let mut signaled: FxHashMap<usize, SignalOnce> = FxHashMap::default();
        for b in &mut self.quarantined {
            if b.behind.failed || !b.behind.asked || b.behind.todo.is_empty() {
                continue;
            }
            let pending = std::mem::take(&mut b.behind.todo);
            let mut remaining = Vec::new();
            let mut iter = pending.into_iter();
            while let Some(q) = iter.next() {
                let key = q.as_raw() as usize;
                let res = signaled.entry(key).or_insert_with(|| {
                    let entry = match self.queue_fences.entry(key) {
                        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                        std::collections::hash_map::Entry::Vacant(entry) => match self.dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) {
                            Ok(fence) => entry.insert((fence, 0)),
                            Err(_) => return SignalOnce::Failed,
                        },
                    };
                    let next = entry.1 + 1;
                    match super::super::real::try_native_queue_signal(&q, &entry.0, next) {
                        None => SignalOnce::Busy,
                        Some(Ok(())) => {
                            entry.1 = next;
                            SignalOnce::Signaled(entry.0.clone(), next)
                        }
                        Some(Err(_)) => SignalOnce::Failed,
                    }
                });
                match res {
                    SignalOnce::Busy => remaining.push(q),
                    SignalOnce::Signaled(fence, value) => {
                        b.behind.marks.push((fence.clone(), *value));
                        to_drop.push(q);
                    }
                    SignalOnce::Failed => {
                        b.behind.failed = true;
                        to_drop.push(q);
                        to_drop.extend(iter);
                        break;
                    }
                }
            }
            if b.behind.failed {
                to_drop.extend(remaining);
            } else {
                b.behind.todo = remaining;
            }
        }
        super::super::present::drop_later(to_drop);
    }

    /// The `quarantined` tiles the GPU is past (`completed` answers for a fence) go to `cooling`
    /// (from when they were unmapped). Advances every open batch once per drain before popping
    /// completed batches in FIFO order.
    pub(super) unsafe fn drain_quarantined_with(&mut self, mut completed: impl FnMut(&ID3D12Fence) -> u64) -> bool {
        if self.quarantined.iter().any(|b| !b.behind.failed && !b.behind.ready_to_check()) {
            self.advance_all_open_quarantined(Self::completion_snapshot_try);
        }
        let mut freed = false;
        while let Some(front) = self.quarantined.front() {
            if !front.behind.ready_to_check() {
                break;
            }
            if !front.behind.marks.iter().all(|(f, v)| completed(f) >= *v) {
                break;
            }
            let batch = self.quarantined.pop_front().unwrap();
            let at = batch.at;
            for tile in batch.tiles {
                if !self.pinned.contains_key(&tile) {
                    self.cooling.push_back((tile, at));
                    freed = true;
                }
            }
        }
        freed
    }

    /// `drain_quarantined_with` UCL's own query of the fences: the title's `GetCompletedValue`
    /// hook takes the state's lock, which the caller holds.
    pub(super) unsafe fn drain_quarantined(&mut self) -> bool {
        self.drain_quarantined_with(|fence| super::super::real::fence_completed(fence))
    }

    /// The parked tiles unmapped from their windows (one call per window) and their pool tiles
    /// (but those of placed buffers) quarantined behind `self.queue` and every known title
    /// queue's completion fence, then freed to `cooling` (`drain_quarantined`). Pools left all
    /// free are not retired here: callers do that (`retire_free_pools`).
    pub(super) unsafe fn flush_parked(&mut self) -> bool {
        self.flush_parked_with(None)
    }

    pub(super) unsafe fn flush_parked_with(&mut self, extra: Option<&ID3D12CommandQueue>) -> bool {
        self.flush_parked_impl(extra, Self::completion_snapshot_try)
    }

    #[cfg(test)]
    pub(super) unsafe fn flush_parked_for(
        &mut self,
        queues: &[ID3D12CommandQueue],
        retiring: &[(ID3D12Fence, u64)],
        blocked: bool,
    ) -> bool {
        self.flush_parked_impl(None, || {
            if blocked {
                super::super::present::QueueCompletionTry::Failed
            } else {
                super::super::present::QueueCompletionTry::Ready {
                    active: queues.to_vec(),
                    retiring: retiring.to_vec(),
                }
            }
        })
    }

    pub(super) unsafe fn flush_parked_impl(
        &mut self,
        extra: Option<&ID3D12CommandQueue>,
        snapshot: impl FnOnce() -> super::super::present::QueueCompletionTry,
    ) -> bool {
        if self.parked.is_empty() {
            return false;
        }
        let mut by_window: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        let mut tiles: Vec<(u32, u32)> = Vec::new();
        for (t, tile) in std::mem::take(&mut self.parked) {
            // (a placed buffer uses it; for aliased tiles only keep VAs directly pinned by a buffer)
            let keep = if self.aliased_tiles.contains_key(&tile) {
                self.pinned_at.contains_key(&(t, tile))
            } else {
                self.pinned.contains_key(&tile)
            };
            if keep {
                self.kept.insert(t, tile);
                continue;
            }
            if let Some(wi) = self.window_index(t) {
                by_window.entry(wi).or_default().push(t);
            }
            if alias_remove_holder(&mut self.aliased_tiles, t, tile) && !self.pinned.contains_key(&tile) {
                self.forget_tile_phys_home(tile);
                tiles.push(tile);
            }
        }
        if by_window.is_empty() {
            // (nothing to unmap)
            self.quarantine_tiles_with(tiles, extra, snapshot);
            return false;
        }
        let mut unmapped_ws: Vec<usize> = Vec::new();
        for (wi, ts) in by_window {
            let (b, r) = (self.windows[wi].0, self.windows[wi].1.clone());
            TILE_WORK[2].fetch_add(ts.len() as u64, Ordering::Relaxed);
            self.unmap_tiles(&r, b, &ts);
            if self.page_views.is_some() {
                unmapped_ws.extend(ts);
            }
        }
        self.mapping_epoch = self.mapping_epoch.wrapping_add(1);
        let _ = self.signal();
        let val = self.value;
        if let Some(pv) = self.page_views.as_mut() {
            pv.record_called(&unmapped_ws, val);
        }
        self.quarantine_tiles_with(tiles, extra, snapshot);
        true
    }
}

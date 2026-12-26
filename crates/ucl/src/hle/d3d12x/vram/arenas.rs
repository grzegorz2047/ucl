//! Video-memory arenas for non-tiled textures and the reserved sampled-texture recycle pool.

use super::*;

/// A heap of video memory for placements at title addresses `[base, base + size)`.
pub(super) struct Arena<H> {
    pub(super) dev: usize,
    pub(super) base: usize,
    pub(super) size: usize,
    /// the heap's alignment (a placement that needs more does not go in)
    pub(super) align: usize,
    pub(super) heap: H,
    /// resources placed in it
    pub(super) users: u32,
    /// released resources from this arena still held in `late_release` awaiting GPU completion
    pub(super) retiring_users: u32,
    /// when the last of them went
    pub(super) idle_since: Option<std::time::Instant>,
    pub(super) id: u64,
}

/// Existing live arena whose title VA range overlaps a candidate placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ArenaOverlap {
    pub(super) id: u64,
    pub(super) base: usize,
    pub(super) size: usize,
    pub(super) align: usize,
}

/// The arenas, apart from D3D12 (`H`: the heap; numbers in the tests).
pub(super) struct Arenas<H> {
    pub(super) list: Vec<Arena<H>>,
    pub(super) next_id: u64,
}

impl<H: Clone> Arenas<H> {
    pub(super) const fn new() -> Self {
        Arenas { list: Vec::new(), next_id: 0 }
    }

    pub(super) fn has_expired_for(&self, dev: usize, now: std::time::Instant) -> bool {
        self.list
            .iter()
            .any(|a| a.dev == dev && a.users == 0 && a.idle_since.is_some_and(|t| now.duration_since(t) >= IDLE))
    }

    /// Return expired full `Arena` entries for `dev` older than `idle_age` (preserving insertion
    /// order) to retire outside `ARENAS.lock()`, keeping full metadata so a failed queue signal
    /// can roll them back cleanly.
    pub(super) fn sweep_dropped_arenas_with_idle_for(
        &mut self,
        dev: usize,
        now: std::time::Instant,
        idle_age: std::time::Duration,
    ) -> Vec<Arena<H>> {
        let is_expired = |a: &Arena<H>| a.dev == dev && a.users == 0 && a.idle_since.is_some_and(|t| now.duration_since(t) >= idle_age);
        if !self.list.iter().any(is_expired) {
            return Vec::new();
        }
        let mut dropped = Vec::new();
        let mut kept = Vec::with_capacity(self.list.len());
        for a in self.list.drain(..) {
            if is_expired(&a) {
                dropped.push(a);
            } else {
                kept.push(a);
            }
        }
        self.list = kept;
        dropped
    }

    /// Return expired full `Arena` entries for `dev` (preserving insertion order) to retire outside
    /// `ARENAS.lock()`, keeping full metadata so a failed queue signal can roll them back cleanly.
    pub(super) fn sweep_dropped_arenas_for(&mut self, dev: usize, now: std::time::Instant) -> Vec<Arena<H>> {
        self.sweep_dropped_arenas_with_idle_for(dev, now, IDLE)
    }

    #[cfg(test)]
    fn sweep_dropped_with_size_for(&mut self, dev: usize, now: std::time::Instant) -> Vec<(H, usize)> {
        self.sweep_dropped_arenas_for(dev, now).into_iter().map(|a| (a.heap, a.size)).collect()
    }

    #[cfg(test)]
    pub(super) fn sweep_dropped_for(&mut self, dev: usize, now: std::time::Instant) -> Vec<H> {
        self.sweep_dropped_with_size_for(dev, now).into_iter().map(|(h, _)| h).collect()
    }

    /// Return all unused (`users == 0`) full `Arena` entries for `dev` regardless of `IDLE` age for
    /// OOM recovery, preserving metadata for rollback if retirement signalling fails.
    pub(super) fn sweep_all_idle_arenas_for(&mut self, dev: usize) -> Vec<Arena<H>> {
        let is_idle = |a: &Arena<H>| a.dev == dev && a.users == 0;
        if !self.list.iter().any(is_idle) {
            return Vec::new();
        }
        let mut dropped = Vec::new();
        let mut kept = Vec::with_capacity(self.list.len());
        for a in self.list.drain(..) {
            if is_idle(&a) {
                dropped.push(a);
            } else {
                kept.push(a);
            }
        }
        self.list = kept;
        dropped
    }

    /// Restore arenas detached for retirement after a queue signal failure or stale snapshot,
    /// preserving original insertion order (`Arena::id` is monotonic) so `take_existing`'s
    /// newest-fitting `rposition` invariant never regresses.
    pub(super) fn restore(&mut self, arenas: Vec<Arena<H>>) {
        if arenas.is_empty() {
            return;
        }
        self.list.extend(arenas);
        self.list.sort_unstable_by_key(|a| a.id);
    }

    #[cfg(test)]
    fn sweep_all_idle_with_size_for(&mut self, dev: usize) -> Vec<(H, usize)> {
        self.sweep_all_idle_arenas_for(dev).into_iter().map(|a| (a.heap, a.size)).collect()
    }

    #[cfg(test)]
    pub(super) fn sweep_all_idle_for(&mut self, dev: usize) -> Vec<H> {
        self.sweep_all_idle_with_size_for(dev).into_iter().map(|(h, _)| h).collect()
    }

    /// Fast pre-check whether any live arena on `dev` covers `va` (or its physical home `phys_va`)
    /// so sampled-texture creation skips `GetResourceAllocationInfo` when no arena can match.
    pub(super) fn has_covering(&self, dev: usize, va: usize, phys_va: Option<usize>) -> bool {
        self.list.iter().any(|a| {
            a.dev == dev
                && ((a.base <= va && va < a.base.saturating_add(a.size))
                    || phys_va.is_some_and(|p| a.base <= p && p < a.base.saturating_add(a.size)))
        })
    }

    /// Return the newest live arena on `dev` whose title VA range overlaps `[va, va + size)`,
    /// used to diagnose overlapping disconnected heaps (e.g. misaligned offsets inside an arena).
    pub(super) fn overlapping_for(&self, dev: usize, va: usize, size: usize) -> Option<ArenaOverlap> {
        let end = va.saturating_add(size.max(1));
        self.list.iter().rev().find_map(|a| {
            if a.dev == dev && a.base < end && va < a.base.saturating_add(a.size) {
                Some(ArenaOverlap { id: a.id, base: a.base, size: a.size, align: a.align })
            } else {
                None
            }
        })
    }

    /// Reuse an existing arena fitting `(va, bytes, align)` on `dev` without detaching expired arenas.
    pub(super) fn take_existing(&mut self, dev: usize, va: usize, bytes: usize, align: usize) -> Option<(H, usize, u64)> {
        let fits = |a: &Arena<H>| a.dev == dev && a.align >= align && a.base <= va && va + bytes <= a.base + a.size && (va - a.base) % align == 0;
        let i = self.list.iter().rposition(fits)?;
        let a = &mut self.list[i];
        a.users += 1;
        a.idle_since = None;
        Some((a.heap.clone(), va - a.base, a.id))
    }

    /// Reuse an existing fitting arena on `dev` or insert a freshly created `heap` (created
    /// unlocked outside `ARENAS.lock()`). If another thread inserted a fitting arena in the
    /// meantime, returns `(winner, Some(unused_heap))` so the caller drops `unused_heap` unlocked.
    pub(super) fn insert_or_take_existing(
        &mut self,
        dev: usize,
        va: usize,
        bytes: usize,
        align: usize,
        size: usize,
        heap: H,
    ) -> ((H, usize, u64), Option<H>) {
        if let Some(hit) = self.take_existing(dev, va, bytes, align) {
            return (hit, Some(heap));
        }
        self.next_id += 1;
        let id = self.next_id;
        self.list.push(Arena { dev, base: va, size, align, heap: heap.clone(), users: 1, retiring_users: 0, idle_since: None, id });
        ((heap, 0, id), None)
    }

    /// Reuse an existing fitting arena on `dev` or allocate a new one via `make`, without detaching
    /// expired arenas (so an unavailable retirement snapshot never evicts reusable arenas).
    #[cfg(test)]
    pub(super) fn take_existing_or_make(&mut self, dev: usize, va: usize, bytes: usize, align: usize, make: impl FnOnce(usize, usize) -> Option<H>) -> Option<(H, usize, u64)> {
        if let Some(hit) = self.take_existing(dev, va, bytes, align) {
            return Some(hit);
        }
        let size = bytes.div_ceil(align) * align;
        let heap = make(size, align)?;
        self.next_id += 1;
        let id = self.next_id;
        self.list.push(Arena { dev, base: va, size, align, heap: heap.clone(), users: 1, retiring_users: 0, idle_since: None, id });
        Some((heap, 0, id))
    }

    /// Place `bytes` at `va` (`align`) on `dev`; returns `(placement, expired_heaps_with_size)` without dropping inside `ARENAS.lock()`.
    #[cfg(test)]
    pub(super) fn take_for_with_size(&mut self, dev: usize, va: usize, bytes: usize, align: usize, now: std::time::Instant, make: impl FnOnce(usize, usize) -> Option<H>) -> (Option<(H, usize, u64)>, Vec<(H, usize)>) {
        let expired = self.sweep_dropped_with_size_for(dev, now);
        let taken = self.take_existing_or_make(dev, va, bytes, align, make);
        (taken, expired)
    }

    #[cfg(test)]
    pub(super) fn take_for(&mut self, dev: usize, va: usize, bytes: usize, align: usize, now: std::time::Instant, make: impl FnOnce(usize, usize) -> Option<H>) -> (Option<(H, usize, u64)>, Vec<H>) {
        let (taken, expired) = self.take_for_with_size(dev, va, bytes, align, now, make);
        (taken, expired.into_iter().map(|(h, _)| h).collect())
    }

    /// A resource in arena `id` released.
    pub(super) fn release(&mut self, id: u64, now: std::time::Instant) {
        if let Some(a) = self.list.iter_mut().find(|a| a.id == id) {
            a.users = a.users.saturating_sub(1);
            if a.users == 0 {
                a.idle_since = Some(now);
            }
        }
    }

    /// A resource in arena `id` was released by the title while still held in `late_release`
    /// awaiting GPU completion: decrement active `users` but keep `retiring_users` non-zero until
    /// `finish_retire` runs at `late_release::dispose_resource_final`.
    pub(super) fn begin_retire(&mut self, id: u64, now: std::time::Instant) {
        if let Some(a) = self.list.iter_mut().find(|a| a.id == id) {
            a.users = a.users.saturating_sub(1);
            a.retiring_users = a.retiring_users.saturating_add(1);
            if a.users == 0 {
                a.idle_since = Some(now);
            }
        }
    }

    /// Final GPU disposal (`late_release::dispose_resource_final`) of a resource released earlier
    /// via `begin_retire`.
    pub(super) fn finish_retire(&mut self, id: u64) {
        if let Some(a) = self.list.iter_mut().find(|a| a.id == id) {
            a.retiring_users = a.retiring_users.saturating_sub(1);
        }
    }

    pub(super) fn bytes(&self) -> usize { self.list.iter().map(|a| a.size).sum() }
    #[cfg(test)]
    pub(super) fn bytes_for(&self, dev: usize) -> usize {
        self.list.iter().filter(|a| a.dev == dev).fold(0, |bytes, a| bytes.saturating_add(a.size))
    }
    fn active_and_idle_bytes_for(&self, dev: usize) -> (usize, usize) {
        let mut active = 0usize;
        let mut idle = 0usize;
        for a in self.list.iter().filter(|a| a.dev == dev) {
            if a.users > 0 {
                active = active.saturating_add(a.size);
            } else {
                idle = idle.saturating_add(a.size);
            }
        }
        (active, idle)
    }
}

// D3D12 heaps are free-threaded
unsafe impl Send for Arenas<ID3D12Heap> {}

pub(super) static ARENAS: Mutex<Arenas<ID3D12Heap>> = Mutex::new(Arenas::new());
/// resource → its arena's id
pub(super) static ARENA_OF: Mutex<Option<std::collections::HashMap<usize, u64>>> = Mutex::new(None);
/// released arena resources still held in `late_release` → their arena id
static ARENA_RETIRING: Mutex<Option<std::collections::HashMap<usize, u64>>> = Mutex::new(None);
static ARENA_RETIRING_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Non-blocking lookup of arena metadata `(arena_id, base, size, users, retiring_users)` for
/// `resource` or `backing_res`. Returns:
/// - `None` on lock contention (caller fails closed to `MayAliasBuffer`),
/// - `Some(None)` if neither handle is in `ARENA_OF`,
/// - `Some(Some(info))` if backed by an arena (with `info = None` inside if arena id is missing).
pub(super) fn try_lookup_arena_for_scope(
    resource: usize,
    backing_res: usize,
) -> Option<Option<Option<(u64, usize, usize, u32, u32)>>> {
    let of_g = ARENA_OF.try_lock().ok()?;
    let id = of_g.as_ref().and_then(|m| {
        m.get(&backing_res)
            .copied()
            .or_else(|| (resource != backing_res).then(|| m.get(&resource).copied()).flatten())
    });
    let Some(id) = id else {
        return Some(None);
    };
    drop(of_g);
    let arenas_g = ARENAS.try_lock().ok()?;
    let info = arenas_g
        .list
        .iter()
        .find(|a| a.id == id)
        .map(|a| (a.id, a.base, a.size, a.users, a.retiring_users));
    Some(Some(info))
}

/// Non-blocking check whether any arena still retained in `ARENAS` (other than `exclude_id`,
/// including idle `users == 0` arenas whose resources may still be awaiting `late_release`)
/// overlaps `[va, va + len)`. Returns `None` on lock contention so callers fail closed.
pub(super) fn try_any_other_live_arena_overlaps_va(
    va: usize,
    len: usize,
    exclude_id: Option<u64>,
) -> Option<bool> {
    if len == 0 {
        return Some(false);
    }
    let end = va.checked_add(len)?;
    let arenas_g = ARENAS.try_lock().ok()?;
    let overlaps = arenas_g.list.iter().any(|a| {
        exclude_id != Some(a.id) && a.size > 0 && a.base < end && va < a.base.saturating_add(a.size)
    });
    Some(overlaps)
}

#[cfg(test)]
#[allow(dead_code)]
pub(super) fn try_any_live_arena_overlaps_va(va: usize, len: usize) -> Option<bool> {
    try_any_other_live_arena_overlaps_va(va, len, None)
}
/// bytes of every arena made
pub(super) static MADE_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// (bytes of the arenas in use, bytes of all arenas made) – `UCL_ACTIVITY`
pub fn arena_bytes() -> (usize, usize) {
    (ARENAS.lock().unwrap().bytes(), MADE_BYTES.load(std::sync::atomic::Ordering::Relaxed))
}

/// Active arena bytes (`users > 0`) and arena slack bytes (idle `users == 0` arenas plus expired
/// arena heaps waiting on GPU retirement fences before `late_release`) for `device`.
pub(in crate::hle::d3d12x) fn arena_active_and_slack_bytes_for(device: usize) -> (u64, u64) {
    if device == 0 {
        return (0, 0);
    }
    let (active, idle) = ARENAS.lock().unwrap().active_and_idle_bytes_for(device);
    let retiring_arena = RETIRE_BYTES
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|m| m.get(&device).map(|&(a, _)| a))
        .unwrap_or(0);
    (active as u64, (idle as u64).saturating_add(retiring_arena))
}

/// Bytes of empty `Pages` pool heaps waiting on GPU retirement fences before `late_release`.
pub(in crate::hle::d3d12x) fn retiring_pool_bytes_for(device: usize) -> u64 {
    if device == 0 {
        return 0;
    }
    RETIRE_BYTES
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|m| m.get(&device).map(|&(_, p)| p))
        .unwrap_or(0)
}

/// Result of attempting to allocate a new `DEFAULT` arena heap (strictly unlocked).
pub(super) enum ArenaHeapOutcome {
    Created(ID3D12Heap),
    RefusedBudget,
    Failed,
}

/// A new arena's heap: `size` bytes of video memory for title addresses from `va`.
/// Must be called unlocked (never while holding `ARENAS.lock()`).
/// When `enforce_budget` is `true` (initial attempt before `reclaim_under_pressure`), returns
/// `RefusedBudget` so the caller trims/reclaims cold pools first; when `false` (post-reclaim retry
/// for GPU-owned RT/DS/UAV arenas), keeps the target on local `DEFAULT` VRAM and accounts it once
/// via `note_fallback_arena` rather than failing the target or placing an RT/DS/UAV on PCIe L0.
pub(super) unsafe fn arena_heap_with_budget(
    dev: &ID3D12Device,
    va: usize,
    size: usize,
    align: usize,
    enforce_budget: bool,
) -> ArenaHeapOutcome {
    let mut budget_reservation = None;
    let mut post_reclaim_over_budget = false;
    if local_budget::all_default_enabled() && local_budget::any_active() {
        match local_budget::reserve(dev, size as u64) {
            Ok(res) => budget_reservation = Some(res),
            Err(_) if enforce_budget => return ArenaHeapOutcome::RefusedBudget,
            Err(_) => {
                post_reclaim_over_budget = true;
            }
        }
    }
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size as u64,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        // 64 KiB, or 4 MiB for MSAA targets
        Alignment: align as u64,
        Flags: D3D12_HEAP_FLAG_NONE,
    };
    let mut heap: Option<ID3D12Heap> = None;
    if let Err(e) = within(Part::Driver, || super::super::title_textures::own_work(|| dev.CreateHeap(&desc, &mut heap))) {
        crate::xlog_warn!("D3D12.X: video-memory arena for {va:#x}: CreateHeap: {e}");
        return ArenaHeapOutcome::Failed;
    }
    let Some(heap) = heap else {
        return ArenaHeapOutcome::Failed;
    };
    if let Some(res) = budget_reservation {
        res.commit(size as u64);
    } else if post_reclaim_over_budget {
        local_budget::note_fallback_arena(size as u64);
    }
    let made = MADE_BYTES.fetch_add(size, std::sync::atomic::Ordering::Relaxed) + size;
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 16 || n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: video-memory arena #{n} for title addresses {va:#x}..{:#x} ({made} bytes of arenas made so far)", va + size);
    }
    ArenaHeapOutcome::Created(heap)
}

#[cfg(test)]
pub(super) unsafe fn arena_heap(dev: &ID3D12Device, va: usize, size: usize, align: usize) -> Option<ID3D12Heap> {
    match arena_heap_with_budget(dev, va, size, align, true) {
        ArenaHeapOutcome::Created(h) => Some(h),
        ArenaHeapOutcome::RefusedBudget | ArenaHeapOutcome::Failed => None,
    }
}

/// Maximum idle reserved sampled textures kept per device for reuse (#1268).
/// Reserved resources hold no backing memory of their own (tiles are unmapped when parked).
pub(super) const RESERVED_POOL_MAX: usize = 512;
/// Tighter recycle pool cap under Wine where each reserved resource can hold kernel VM map entries.
pub(super) const RESERVED_POOL_MAX_WINE: usize = 16;

pub(super) fn reserved_pool_cap_for(under_wine: bool) -> usize {
    if under_wine { RESERVED_POOL_MAX_WINE } else { RESERVED_POOL_MAX }
}

pub(super) fn reserved_pool_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_RESERVED_POOL").ok().as_deref() != Some("0"))
}

/// Exact description and uniform D3D12 resource state of a recyclable reserved sampled texture.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct ReservedKey {
    pub(super) dimension: i32,
    pub(super) alignment: u64,
    pub(super) width: u64,
    pub(super) height: u32,
    pub(super) depth_or_array: u16,
    pub(super) mip_levels: u16,
    pub(super) format: i32,
    pub(super) sample_count: u32,
    pub(super) sample_quality: u32,
    pub(super) flags: i32,
    pub(super) state: u32,
}

impl ReservedKey {
    pub(super) fn from_desc(desc: &D3D12_RESOURCE_DESC, state: u32) -> Self {
        Self {
            dimension: desc.Dimension.0,
            alignment: desc.Alignment,
            width: desc.Width,
            height: desc.Height,
            depth_or_array: desc.DepthOrArraySize,
            mip_levels: desc.MipLevels,
            format: desc.Format.0,
            sample_count: desc.SampleDesc.Count,
            sample_quality: desc.SampleDesc.Quality,
            flags: desc.Flags.0,
            state,
        }
    }
}

/// Bounded per-device pool of idle reserved sampled textures keyed by `(desc, state)`.
/// FIFO eviction caps the number of idle `ID3D12Resource` wrappers; evicted raw pointers are
/// returned to the caller so COM `Release` runs outside `PAGES.lock()`.
pub(super) struct ReservedPool {
    pub(super) by_key: std::collections::HashMap<ReservedKey, Vec<(usize, u32, u64)>>,
    pub(super) order: std::collections::VecDeque<(ReservedKey, usize, u64)>,
    pub(super) live_gen: std::collections::HashMap<usize, u64>,
    pub(super) next_gen: u64,
    pub(super) cap: usize,
}

impl ReservedPool {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            by_key: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
            live_gen: std::collections::HashMap::new(),
            next_gen: 0,
            cap,
        }
    }

    fn compact_order(&mut self) {
        if self.live_gen.is_empty() {
            self.order.clear();
            return;
        }
        while let Some(&(_, raw, gen)) = self.order.front() {
            if self.live_gen.get(&raw) == Some(&gen) {
                break;
            }
            self.order.pop_front();
        }
        if self.order.len() > self.live_gen.len().saturating_mul(2).max(16) {
            self.order.retain(|&(_, raw, gen)| self.live_gen.get(&raw) == Some(&gen));
        }
    }

    pub(super) fn take(&mut self, key: &ReservedKey) -> Option<(usize, u32)> {
        let bucket = self.by_key.get_mut(key)?;
        let (raw, total, _gen) = bucket.pop()?;
        if bucket.is_empty() {
            self.by_key.remove(key);
        }
        self.live_gen.remove(&raw);
        self.compact_order();
        Some((raw, total))
    }

    pub(super) fn push(&mut self, key: ReservedKey, raw: usize, total: u32) -> Option<usize> {
        if self.cap == 0 {
            return Some(raw);
        }
        let mut evicted = None;
        while self.live_gen.len() >= self.cap {
            let Some((old_key, old_raw, old_gen)) = self.order.pop_front() else { break };
            if self.live_gen.get(&old_raw) != Some(&old_gen) {
                continue;
            }
            self.live_gen.remove(&old_raw);
            if let Some(bucket) = self.by_key.get_mut(&old_key) {
                if let Some(pos) = bucket.iter().position(|&(r, _, g)| r == old_raw && g == old_gen) {
                    bucket.swap_remove(pos);
                    if bucket.is_empty() {
                        self.by_key.remove(&old_key);
                    }
                }
            }
            evicted = Some(old_raw);
            break;
        }
        let gen = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1);
        self.live_gen.insert(raw, gen);
        self.by_key.entry(key).or_default().push((raw, total, gen));
        self.order.push_back((key, raw, gen));
        self.compact_order();
        evicted
    }

    pub(super) fn drain_all(&mut self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.live_gen.len());
        for (_, bucket) in self.by_key.drain() {
            for (raw, _, _) in bucket {
                out.push(raw);
            }
        }
        self.order.clear();
        self.live_gen.clear();
        out
    }

    /// Drain the oldest idle reserved resources until at most `keep` remain, returning evicted raw
    /// pointers so COM `Release` runs outside `PAGES.lock()`. `keep == 0` delegates to `drain_all`.
    pub(super) fn drain_excess(&mut self, keep: usize) -> Vec<usize> {
        if keep == 0 {
            return self.drain_all();
        }
        if self.live_gen.len() <= keep {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.live_gen.len() - keep);
        while self.live_gen.len() > keep {
            let Some((old_key, old_raw, old_gen)) = self.order.pop_front() else { break };
            if self.live_gen.get(&old_raw) != Some(&old_gen) {
                continue;
            }
            self.live_gen.remove(&old_raw);
            if let Some(bucket) = self.by_key.get_mut(&old_key) {
                if let Some(pos) = bucket.iter().position(|&(r, _, g)| r == old_raw && g == old_gen) {
                    bucket.swap_remove(pos);
                    if bucket.is_empty() {
                        self.by_key.remove(&old_key);
                    }
                }
            }
            out.push(old_raw);
        }
        self.compact_order();
        out
    }
}

/// Owns a retired reserved texture until the tile-mapping queue passes its last update mark.
pub(super) struct PendingRecycle {
    pub(super) key: ReservedKey,
    pub(super) raw: usize,
    pub(super) total: u32,
    pub(super) mark: u64,
}

pub(super) fn promote_pending(
    pool: &mut ReservedPool,
    pending: &mut std::collections::VecDeque<PendingRecycle>,
    completed: u64,
) -> Vec<usize> {
    let mut evicted = Vec::new();
    while pending.front().is_some_and(|item| item.mark <= completed) {
        let item = pending.pop_front().unwrap();
        if let Some(old) = pool.push(item.key, item.raw, item.total) {
            evicted.push(old);
        }
    }
    evicted
}

/// Metadata for a released reserved sampled texture awaiting GPU completion in `late_release`.
#[derive(Clone, Copy)]
pub(in crate::hle::d3d12x) struct RecycleInfo {
    pub(super) dev_key: usize,
    pub(super) key: ReservedKey,
    pub(super) total: u32,
    pub(super) was_mapped: bool,
}

static PARKING: Mutex<Option<std::collections::HashMap<usize, RecycleInfo>>> = Mutex::new(None);
static PENDING_RECYCLES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(in crate::hle::d3d12x) fn pending_recycles() -> bool {
    PENDING_RECYCLES.load(std::sync::atomic::Ordering::Acquire) != 0
}

/// Promotes retired textures whose tile-mapping fence mark has completed into `ReservedPool`.
/// COM `Release` of any evicted pool entries runs outside `PAGES.lock()`.
pub(in crate::hle::d3d12x) unsafe fn drain_recycled() {
    if !pending_recycles() {
        return;
    }
    let mut evicted = Vec::new();
    {
        let mut g = PAGES.lock().unwrap();
        for pages in g.values_mut().flatten() {
            let before = pages.pending_recycles.len();
            evicted.extend(promote_pending(
                &mut pages.reserved_pool,
                &mut pages.pending_recycles,
                pages.fence.GetCompletedValue(),
            ));
            PENDING_RECYCLES.fetch_sub(before - pages.pending_recycles.len(), std::sync::atomic::Ordering::Release);
        }
    }
    for old in evicted {
        super::super::barrier_groups::forget(old);
        let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(super::super::real::orig_fn(old as *mut c_void, 2));
        f(old as *mut c_void);
    }
}

pub(in crate::hle::d3d12x) fn forget_for_recycle(resource: usize, held: bool) -> Option<RecycleInfo> {
    let placed = PLACED_TEXTURES.remove(resource).is_some();
    if !placed {
        return None;
    }
    let info = forget_pages(resource, held);
    if let Some(id) = ARENA_OF.lock().unwrap().as_mut().and_then(|m| m.remove(&resource)) {
        if held {
            let mut rg = ARENA_RETIRING.lock().unwrap();
            if rg.get_or_insert_with(std::collections::HashMap::new).insert(resource, id).is_none() {
                ARENA_RETIRING_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
            drop(rg);
            ARENAS.lock().unwrap().begin_retire(id, std::time::Instant::now());
        } else {
            ARENAS.lock().unwrap().release(id, std::time::Instant::now());
        }
    }
    super::super::placements::released(resource);
    info
}

/// Called by `late_release::dispose_resource_final` once GPU queues are past a held arena resource.
pub(in crate::hle::d3d12x) fn forget_retiring_arena_user(resource: usize) {
    if resource == 0 || ARENA_RETIRING_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let id = {
        let mut rg = ARENA_RETIRING.lock().unwrap();
        let removed = rg.as_mut().and_then(|m| m.remove(&resource));
        if removed.is_some() {
            ARENA_RETIRING_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Release);
        }
        removed
    };
    if let Some(id) = id {
        ARENAS.lock().unwrap().finish_retire(id);
    }
}

pub(in crate::hle::d3d12x) fn park_recyclable(resource: usize, mut info: RecycleInfo, final_state: u32) {
    info.key.state = final_state;
    PARKING.lock().unwrap().get_or_insert_with(std::collections::HashMap::new).insert(resource, info);
}

/// Called by `late_release` once every live GPU queue is past the batch containing `resource`.
/// Returns `true` when `resource` was retained for later reuse after its tile-mapping queue mark
/// completes (so `late_release` must not call `Release` on it).
pub(in crate::hle::d3d12x) unsafe fn recycle_ready(resource: usize) -> bool {
    let Some(info) = PARKING.lock().unwrap().as_mut().and_then(|m| m.remove(&resource)) else {
        return false;
    };
    if !reserved_pool_enabled() {
        return false;
    }
    {
        let mut g = PAGES.lock().unwrap();
        let Some(Some(pages)) = g.get_mut(&info.dev_key) else {
            return false;
        };
        if info.was_mapped {
            if let Some(res) = ID3D12Resource::from_raw_borrowed(&(resource as *mut c_void)) {
                pages.unmap(res, info.total);
            }
        }
        pages.pending_recycles.push_back(PendingRecycle {
            key: info.key,
            raw: resource,
            total: info.total,
            mark: pages.value,
        });
        PENDING_RECYCLES.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    true
}

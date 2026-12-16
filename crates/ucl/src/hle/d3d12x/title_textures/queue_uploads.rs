//! Uploads on UCL's queues: batches, the bytes in flight, reclaiming what has finished.
use super::*;

/// bytes and textures of one batch at most: a batch's upload buffer is kept at its size, and each GPU
/// copy list stays short enough for the 2 s a driver gives one, when thousands of small textures
/// stream at once
pub(super) const BATCH_BYTES: usize = 32 << 20;
pub(super) const BATCH_ITEMS: usize = 256;

/// Resolve effective pressure for texture upload batch sizing: keep full `BATCH_BYTES` (32 MiB)
/// on native Windows unless available host physical RAM is genuinely low (`< 512 MiB`,
/// `vram::host_phys_low()`), while honoring DXGI memory-governor pressure on Wine/PS5.
pub(super) fn effective_batch_pressure(
    under_wine: bool,
    host_phys_low: bool,
    governor_level: super::super::governor::Level,
) -> super::super::governor::Level {
    if !under_wine && !host_phys_low {
        super::super::governor::Level::Green
    } else {
        governor_level
    }
}

/// Whether another upload `(next_dev, next_bytes)` still fits in the current batch of
/// `picked_count` textures totalling `picked_bytes` on `batch_dev`. An empty batch always takes
/// its first upload (even if larger than `BATCH_BYTES`) so progress is guaranteed.
#[cfg(test)]
pub(super) fn batch_fits(picked_count: usize, picked_bytes: usize, batch_dev: usize, next_dev: usize, next_bytes: usize) -> bool {
    let pressure = effective_batch_pressure(
        crate::util::under_wine(),
        super::super::vram::host_phys_low(),
        super::super::governor::level(),
    );
    batch_fits_at(picked_count, picked_bytes, batch_dev, next_dev, next_bytes, pressure)
}

pub(super) fn batch_fits_at(
    picked_count: usize, picked_bytes: usize, batch_dev: usize, next_dev: usize,
    next_bytes: usize, pressure: super::super::governor::Level,
) -> bool {
    use super::super::governor::Level;
    let limit = match pressure {
        Level::Green => BATCH_BYTES,
        Level::Soft => 24 << 20,
        Level::Hard => 16 << 20,
        Level::Critical => 8 << 20,
    };
    picked_count == 0
        || (picked_count < BATCH_ITEMS
            && next_dev == batch_dev
            && picked_bytes.saturating_add(next_bytes) <= limit)
}

#[test]
fn dmem_batches_shrink_before_allocating_and_allow_single_oversize_upload() {
    use super::super::governor::Level::*;
    for (level, mb) in [(Green, 32), (Soft, 24), (Hard, 16), (Critical, 8)] {
        assert!(batch_fits_at(0, 0, 0, 1, 128 << 20, level));
        assert!(batch_fits_at(1, 1 << 20, 1, 1, (mb - 1) << 20, level));
        assert!(!batch_fits_at(1, 1 << 20, 1, 1, mb << 20, level));
        assert!(!batch_fits_at(1, 1, 1, 2, 1, level));
    }
    assert_eq!(effective_batch_pressure(false, false, Critical), Green);
    assert_eq!(effective_batch_pressure(false, true, Hard), Hard);
    assert_eq!(effective_batch_pressure(true, false, Critical), Critical);
}

pub(super) struct QueueUploads {
    pub(super) fence: ID3D12Fence,
    pub(super) value: u64,
    pub(super) in_flight: std::collections::VecDeque<(u64, texture_upload::Job)>,
    pub(super) bytes: u64,
}

unsafe impl Send for QueueUploads {}

impl Drop for QueueUploads {
    fn drop(&mut self) {
        let n = self.in_flight.len();
        if n > 0 {
            IN_FLIGHT_JOBS.fetch_sub(n, Ordering::Release);
        }
        if self.bytes > 0 {
            IN_FLIGHT_BYTES_LIVE.fetch_sub(self.bytes, Ordering::Release);
            self.bytes = 0;
        }
    }
}

/// Total number of upload `Job`s currently held across all queues in `ON_QUEUE`. Fast-paths
/// `reclaim_completed_to_free` with a single atomic load when idle.
static IN_FLIGHT_JOBS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Total `UPLOAD` buffer bytes currently held in flight across all queues in `ON_QUEUE`
/// (lock-free read for `memory_report`'s `"texture upload staging"` row).
static IN_FLIGHT_BYTES_LIVE: AtomicU64 = AtomicU64::new(0);

/// Total `UPLOAD` staging buffer bytes currently in flight across all tracked queues.
pub(in crate::hle::d3d12x) fn in_flight_upload_bytes() -> u64 {
    IN_FLIGHT_BYTES_LIVE.load(Ordering::Acquire)
}

#[cfg(test)]
pub(super) fn in_flight_jobs_for_test() -> usize {
    IN_FLIGHT_JOBS.load(Ordering::Acquire)
}

pub(super) type QueueUploadState = Arc<Mutex<Option<QueueUploads>>>;

/// Queue-local serialization for upload retirement. The registry is held only long enough to
/// acquire a strong state lease; driver calls and waits on one title queue do not block another.
pub(super) static ON_QUEUE: Mutex<BTreeMap<usize, QueueUploadState>> = Mutex::new(BTreeMap::new());

pub(super) fn queue_upload_state(key: usize) -> QueueUploadState {
    Arc::clone(
        ON_QUEUE
            .lock()
            .unwrap()
            .entry(key)
            .or_insert_with(|| Arc::new(Mutex::new(None))),
    )
}

/// Drop completed uploads cached for a retired title queue after releasing the cache and queue
/// locks, and what it waited for of UCL's own uploads (a queue made later at the same address has
/// waited for none of them).
pub(in crate::hle::d3d12x) fn forget_queue(id: super::super::present::QueueId) {
    let raw = id.raw();
    let gone = ON_QUEUE.lock().unwrap().remove(&raw);
    if let Some(state) = gone {
        let taken = state.lock().unwrap().take();
        drop(taken);
    }
    OWN_WAITED.lock().unwrap().remove(&raw);
    let known: Vec<texture_upload::Known> = {
        let t = TEXTURES.lock().unwrap();
        t.by_res.values().chain(t.shadowed.values()).map(|e| Arc::clone(&e.known)).collect()
    };
    for k in &known {
        texture_upload::forget_queue(k, raw);
    }
}

/// upload buffers the GPU has not read yet, before a submit waits for it: a moment past the first,
/// in earnest past the second (a title's queue can stand at a wait that another submit ends)
pub(super) const IN_FLIGHT_BYTES: u64 = 512 << 20;
pub(super) const IN_FLIGHT_MAX: u64 = 2 << 30;
/// Tighter in-flight upload caps under Wine so streaming bursts recycle completed UPLOAD buffers
/// promptly instead of piling up hundreds of MiB in unified memory.
pub(super) const WINE_IN_FLIGHT_BYTES: u64 = 64 << 20;
pub(super) const WINE_IN_FLIGHT_MAX: u64 = 256 << 20;

pub(super) fn in_flight_caps_for(under_wine: bool) -> (u64, u64) {
    if under_wine { (WINE_IN_FLIGHT_BYTES, WINE_IN_FLIGHT_MAX) } else { (IN_FLIGHT_BYTES, IN_FLIGHT_MAX) }
}

/// Return all GPU-completed in-flight upload jobs across tracked queues to `texture_upload::FREE`
/// without waiting, dropping their retained destination references outside `ON_QUEUE`, per-queue
/// `slot`, and `FREE`. Fast-paths on a single atomic load when no jobs are in flight.
pub(in crate::hle::d3d12x) unsafe fn reclaim_completed_to_free() {
    if IN_FLIGHT_JOBS.load(Ordering::Acquire) == 0 {
        return;
    }
    let states: Vec<QueueUploadState> = ON_QUEUE.lock().unwrap().values().cloned().collect();
    let mut retired = Vec::new();
    for state in states {
        let Ok(mut slot) = state.try_lock() else { continue };
        if let Some(q) = slot.as_mut() {
            retired.extend(reclaim(q, u64::MAX, 0));
        }
    }
    retired.into_iter().for_each(texture_upload::give_back);
}

/// Drop all GPU-completed in-flight upload jobs across every tracked queue without returning them
/// to `texture_upload::FREE`. Uses `try_lock()` per queue so callers already holding a queue slot
/// (such as `texture_upload::take` under OOM pressure) never deadlock.
pub(in crate::hle::d3d12x) unsafe fn reclaim_completed_uploads() -> u64 {
    let states: Vec<QueueUploadState> = ON_QUEUE.lock().unwrap().values().cloned().collect();
    let mut retired = Vec::new();
    for state in states {
        let Ok(mut slot) = state.try_lock() else { continue };
        if let Some(q) = slot.as_mut() {
            retired.extend(reclaim(q, u64::MAX, 0));
        }
    }
    let bytes = retired.iter().map(|j| j.bytes).sum();
    drop(retired);
    bytes
}

pub(super) unsafe fn title_queue_for(dev: &ID3D12Device, title: Option<&ID3D12CommandQueue>) -> Option<ID3D12CommandQueue> {
    let q = title?;
    if !super::super::present::queue_accepts_internal_work(q.as_raw() as usize) {
        return None;
    }
    if q.GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT {
        return None;
    }
    let mut qd: Option<ID3D12Device> = None;
    q.GetDevice(&mut qd).ok()?;
    (qd?.as_raw() == dev.as_raw()).then(|| q.clone())
}

/// The uploads of `q` the GPU is done with, oldest first, and, while more than `cap` bytes are in
/// flight, the older ones as it gets done with them, for up to `wait_ms`. The caller gives them
/// back (`texture_upload::give_back`) once it no longer holds the queue's state.
pub(super) unsafe fn reclaim(q: &mut QueueUploads, cap: u64, wait_ms: u64) -> Vec<texture_upload::Job> {
    let mut retired = Vec::new();
    let mut reclaimed_bytes = 0u64;
    let start = std::time::Instant::now();
    while let Some(&(v, _)) = q.in_flight.front() {
        if super::super::real::fence_completed(&q.fence) < v {
            if q.bytes <= cap || start.elapsed().as_millis() as u64 >= wait_ms {
                break;
            }
            // (no event: a wait that gives up would leave its registration behind)
            std::thread::sleep(std::time::Duration::from_micros(500));
            continue;
        }
        let Some((_, job)) = q.in_flight.pop_front() else { break };
        q.bytes -= job.bytes;
        reclaimed_bytes += job.bytes;
        retired.push(job);
    }
    if !retired.is_empty() {
        IN_FLIGHT_JOBS.fetch_sub(retired.len(), Ordering::Release);
        IN_FLIGHT_BYTES_LIVE.fetch_sub(reclaimed_bytes, Ordering::Release);
    }
    retired
}

/// The queue a submit's uploads go to, by device, and the one it waits for first.
pub(super) struct Target {
    /// the title's queue, when they go to it
    title: Option<(usize, usize)>,
}

impl Target {
    /// (the queue, the one it has waited for) of uploads for `device`; 0: none.
    pub(super) fn on(&self, device: usize) -> (usize, usize) {
        let own = QUEUES.lock().unwrap().get(&device).map_or(0, |q| q.as_raw() as usize);
        match self.title {
            Some((q, d)) if d == device => (q, own),
            _ => (own, 0),
        }
    }
}

pub(super) unsafe fn upload_target(title: Option<&ID3D12CommandQueue>) -> Target {
    let of = |q: &ID3D12CommandQueue| {
        if q.GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT {
            return None;
        }
        let mut dev: Option<ID3D12Device> = None;
        q.GetDevice(&mut dev).ok()?;
        Some((q.as_raw() as usize, dev?.as_raw() as usize))
    };
    Target { title: title.and_then(of) }
}

/// textures with something to send again (`texture_upload::sent`)
pub(super) static AGAIN: Mutex<std::collections::BTreeSet<usize>> = Mutex::new(std::collections::BTreeSet::new());

/// Per-item rebind & retry-debt state carried from upload planning (`upload_rounds.rs`) through
/// [`submit_on_planned`] so any `vram::rebind_target_phys` triggered inside
/// `vram::before_execute_for_upload` replans the affected item before `submit_prepared`, and any
/// failed submit restores consumed `Levels::owed` retry debt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct PlannedUploadItem {
    /// Registration key in `title_textures::TEXTURES` (placeholder raw pointer for deferred textures).
    pub(in crate::hle::d3d12x) title_key: usize,
    /// Backing resource key in `vram::Pages` (`upload_res.as_raw() as usize`).
    pub(in crate::hle::d3d12x) real_key: usize,
    /// Per-resource `vram` rebind generation observed at planning time.
    pub(in crate::hle::d3d12x) planned_rebind_gen: u64,
    /// `Levels::owed` / newly mapped mip levels consumed during planning (plus any consumed during
    /// post-rebind replanning) so a failed submit restores retry debt cleanly without losing them.
    pub(in crate::hle::d3d12x) consumed_owed_levels: Vec<u32>,
}

fn is_entry_gpu_written(title_key: usize) -> bool {
    let t = TEXTURES.lock().unwrap();
    t.by_res
        .get(&title_key)
        .or_else(|| t.shadowed.get(&title_key))
        .is_some_and(|e| !e.cpu_backed || e.gpu_written)
}

/// Pure per-item reconciliation core called by [`replan_items_after_rebind`]: applies a
/// post-planning [`super::super::vram::ReboundUploadDelta`] to one item's
/// `(changed, mapped_levels, meta)` without requiring a live `ID3D12Resource`.
/// Strictly skips items with `is_gpu_written == true` so newer GPU writes are never overwritten.
pub(in crate::hle::d3d12x) fn apply_rebound_delta_to_plan(
    changed: &mut Option<Vec<(usize, usize)>>,
    mapped_levels: &mut Option<u64>,
    meta: &mut PlannedUploadItem,
    is_gpu_written: bool,
    delta: super::super::vram::ReboundUploadDelta,
    merge_levels: impl FnOnce(Option<Vec<(usize, usize)>>, &[u32]) -> Option<Vec<(usize, usize)>>,
) -> bool {
    if is_gpu_written {
        return false;
    }
    match delta {
        super::super::vram::ReboundUploadDelta::Unchanged => false,
        super::super::vram::ReboundUploadDelta::Levels {
            mapped_mask,
            owed_levels,
            rebind_gen,
        } => {
            meta.planned_rebind_gen = rebind_gen;
            if !owed_levels.is_empty() {
                *changed = merge_levels(changed.take(), &owed_levels);
                meta.consumed_owed_levels.extend(owed_levels);
                meta.consumed_owed_levels.sort_unstable();
                meta.consumed_owed_levels.dedup();
            }
            *mapped_levels = Some(mapped_mask);
            true
        }
        super::super::vram::ReboundUploadDelta::Whole { rebind_gen } => {
            meta.planned_rebind_gen = rebind_gen;
            *changed = None;
            true
        }
    }
}

/// Reconcile planned upload items after `vram::before_execute_for_upload` when global
/// `vram::current_rebind_gen()` advanced between planning and submit (Codex #2304).
fn replan_items_after_rebind(
    items: &mut [texture_upload::Item],
    planned: &mut [PlannedUploadItem],
    is_gpu_written: impl Fn(usize) -> bool,
    mut take_delta: impl FnMut(usize, u64) -> super::super::vram::ReboundUploadDelta,
) -> bool {
    let mut any_replanned = false;
    for (it, meta) in items.iter_mut().zip(planned.iter_mut()) {
        let gpu_written = is_gpu_written(meta.title_key);
        let delta = if gpu_written {
            super::super::vram::ReboundUploadDelta::Unchanged
        } else {
            take_delta(meta.real_key, meta.planned_rebind_gen)
        };
        let tex = &it.tex;
        if apply_rebound_delta_to_plan(
            &mut it.changed,
            &mut it.mapped_levels,
            meta,
            gpu_written,
            delta,
            |cur, owed| with_fresh_levels(cur, owed, tex),
        ) {
            if it.changed.is_none() {
                if let Some(ref k) = it.known {
                    texture_upload::all_sent(k, it.src, it.tex.size() as usize);
                }
            }
            any_replanned = true;
        }
    }
    any_replanned
}

unsafe fn submit_prepared_on_queue(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    prepared: texture_upload::Prepared<'_>,
) -> Result<(Vec<(usize, String)>, u64, Option<texture_upload::Sent>), String> {
    let key = queue.as_raw() as usize;
    let state = queue_upload_state(key);
    let mut slot = state.lock().unwrap();
    if slot.is_none() {
        // (before anything runs that it would have to follow)
        let fence = dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
        *slot = Some(QueueUploads { fence, value: 0, in_flight: std::collections::VecDeque::new(), bytes: 0 });
    }
    let Some(q) = slot.as_mut() else { return Err("no fence for the queue".into()) };
    // (a piece that panicked on the way into the upload buffer: the batch fails before anything
    // is executed and is tried again, `RETRY`, rather than going up with what the buffer held)
    let submitted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| texture_upload::submit_prepared(queue, prepared)));
    let (failed, f, bytes) = submitted.map_err(|_| "texture upload: filling the upload buffer panicked".to_string())??;
    let Some(f) = f else { return Ok((failed, 0, None)) };
    // (through the PC queue slot: a title's queue may have the console's layout)
    if let Err(e) = super::super::real::native_queue_signal(queue, &q.fence, q.value + 1) {
        drop(slot);
        // the GPU may still run the list and read the buffer: they stay when it does not get there
        match texture::wait(dev, queue) {
            Ok(()) => drop(f),
            Err(_) => std::mem::forget(f),
        }
        return Err(e.to_string());
    }
    q.value += 1;
    q.bytes += f.bytes;
    let sent = texture_upload::Sent { queue: key, fence: q.fence.clone(), value: q.value };
    let job_bytes = f.bytes;
    q.in_flight.push_back((sent.value, f));
    IN_FLIGHT_JOBS.fetch_add(1, Ordering::Release);
    IN_FLIGHT_BYTES_LIVE.fetch_add(job_bytes, Ordering::Release);
    let (soft_cap, hard_cap) = in_flight_caps_for(crate::util::under_wine());
    let mut retired = reclaim(q, soft_cap, 20);
    retired.extend(reclaim(q, hard_cap, 10_000));
    drop(slot);
    retired.into_iter().for_each(texture_upload::give_back);
    Ok((failed, bytes, Some(sent)))
}

/// Upload `items` on `queue`, a DIRECT one: the ones that could not be, the bytes of the others and
/// where they went (None: there were none). Replans any `!gpu_written` item whose VRAM tiles were
/// rebound inside `before_execute_for_upload` between planning and `submit_prepared` (Codex #2304).
pub(super) unsafe fn submit_on_planned(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    items: &mut [texture_upload::Item],
    planned: &mut [PlannedUploadItem],
    batch_rebind_gen: u64,
) -> Result<(Vec<(usize, String)>, u64, Option<texture_upload::Sent>), String> {
    // Driver footprint queries and rectangle planning do not touch the live bytes.
    // Do those before the mapping wait and queue lock. Keep fill/record/execute ordered.
    let prepared = {
        let items_ref: &[texture_upload::Item] = &*items;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| texture_upload::prepare(dev, items_ref)))
            .map_err(|_| "texture upload: planning the upload buffer panicked".to_string())?
    };
    // The textures' tile mappings made since the queue last waited for them (a texture made on
    // another thread after `refresh_once`'s wait, or its levels mapped just now by
    // `map_levels_with_texels`): a copy into a tile still unmapped is a copy-engine page fault
    // on NVIDIA (`DmaPageFaultWrite`). Uses the `SUBMIT_WORK_GEN` fast path to skip re-locking
    // `PAGES` when no new mappings or physical remaps happened since this queue last synced.
    super::super::vram::before_execute_for_upload(queue);
    if !planned.is_empty() && super::super::vram::current_rebind_gen() != batch_rebind_gen {
        drop(prepared);
        let replanned = replan_items_after_rebind(
            items,
            planned,
            is_entry_gpu_written,
            super::super::vram::take_rebound_upload_since,
        );
        if replanned {
            super::super::vram::before_execute_for_upload(queue);
        }
        let items_ref: &[texture_upload::Item] = &*items;
        let prepared = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| texture_upload::prepare(dev, items_ref)))
            .map_err(|_| "texture upload: replanning the upload buffer panicked".to_string())?;
        submit_prepared_on_queue(dev, queue, prepared)
    } else {
        submit_prepared_on_queue(dev, queue, prepared)
    }
}

/// Test-only direct wrapper for unit tests that submit static `Item` slices without batch tracking.
#[cfg(test)]
pub(super) unsafe fn submit_on(dev: &ID3D12Device, queue: &ID3D12CommandQueue, items: &[texture_upload::Item]) -> Result<(Vec<(usize, String)>, u64, Option<texture_upload::Sent>), String> {
    let prepared = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| texture_upload::prepare(dev, items)))
        .map_err(|_| "texture upload: planning the upload buffer panicked".to_string())?;
    super::super::vram::before_execute_for_upload(queue);
    submit_prepared_on_queue(dev, queue, prepared)
}

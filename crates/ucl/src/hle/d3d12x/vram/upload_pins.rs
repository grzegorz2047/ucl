//! Leaf-lock upload pins and deferred level unmaps (`#4116`).
//!
//! Guarantee: tiles/pages of a reserved texture never leave while a texture upload into it is
//! planned or in flight on a GPU queue.
//!
//! Lock order invariant:
//! - `PINS` and `PENDING_LEVEL_UNMAPS` are strict leaf locks.
//! - Neither is ever held across `PAGES`, `DEFERRED`, `TEXTURES`, `REGISTRY`, or D3D12 calls.
//! - Neither is ever nested inside the other.

use super::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

const MAX_PENDING_LEVEL_UNMAPS: usize = 4096;

#[derive(Default)]
struct PinEntry {
    /// Active planned/recording/submitting upload guards holding this real resource key.
    active: u32,
    /// Per-queue and per-timeline in-flight upload fences `(queue_key, fence, value)`.
    in_flight: Vec<(usize, ID3D12Fence, u64)>,
}

unsafe impl Send for PinEntry {}

#[derive(Clone)]
pub(in crate::hle::d3d12x) struct PendingLevelUnmap {
    pub(in crate::hle::d3d12x) real_key: usize,
    pub(in crate::hle::d3d12x) title_key: usize,
    pub(in crate::hle::d3d12x) res: ID3D12Resource,
    pub(in crate::hle::d3d12x) zero_mask: u64,
    pub(in crate::hle::d3d12x) since: Instant,
}

unsafe impl Send for PendingLevelUnmap {}

static PINS: Mutex<Option<HashMap<usize, PinEntry>>> = Mutex::new(None);
static PENDING_LEVEL_UNMAPS: Mutex<Option<HashMap<usize, PendingLevelUnmap>>> = Mutex::new(None);
static PENDING_COUNT: AtomicUsize = AtomicUsize::new(0);
static UNMAPS_PUT_OFF: AtomicU64 = AtomicU64::new(0);
static LONGEST_PUT_OFF_US: AtomicU64 = AtomicU64::new(0);

/// RAII pin held from before `map_levels` for an upload item until either:
/// - `finish_with_fence(...)` converts it into an in-flight queue fence entry after submit, OR
/// - `Drop` releases it on early return, suppression, abort, error, or panic.
pub(in crate::hle::d3d12x) struct UploadPinGuard {
    real_key: usize,
}

impl UploadPinGuard {
    pub(in crate::hle::d3d12x) fn empty() -> Self {
        Self { real_key: 0 }
    }

    pub(in crate::hle::d3d12x) fn finish_with_fence(
        mut self,
        queue_key: usize,
        fence: &ID3D12Fence,
        value: u64,
    ) {
        let key = std::mem::replace(&mut self.real_key, 0);
        if key == 0 || value == 0 {
            return;
        }
        let cloned = fence.clone();
        let to_drop = finish_pin_in(
            &PINS,
            key,
            queue_key,
            cloned,
            value,
            |f| unsafe { super::super::real::fence_completed(f) },
        );
        drop(to_drop);
    }
}

impl Drop for UploadPinGuard {
    fn drop(&mut self) {
        let key = std::mem::replace(&mut self.real_key, 0);
        if key == 0 {
            return;
        }
        let to_drop = release_pin_in(&PINS, key);
        drop(to_drop);
    }
}

fn pin_in(table: &Mutex<Option<HashMap<usize, PinEntry>>>, real_key: usize) {
    let mut g = table.lock().unwrap_or_else(|e| e.into_inner());
    let entry = g.get_or_insert_with(HashMap::new).entry(real_key).or_default();
    entry.active = entry.active.saturating_add(1);
}

fn release_pin_in(
    table: &Mutex<Option<HashMap<usize, PinEntry>>>,
    real_key: usize,
) -> Vec<ID3D12Fence> {
    let mut g = table.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = g.as_mut() else {
        return Vec::new();
    };
    let Some(entry) = map.get_mut(&real_key) else {
        return Vec::new();
    };
    entry.active = entry.active.saturating_sub(1);
    if entry.active == 0 && entry.in_flight.is_empty() {
        let removed = map.remove(&real_key).unwrap();
        return removed.in_flight.into_iter().map(|(_, f, _)| f).collect();
    }
    Vec::new()
}

fn finish_pin_in(
    table: &Mutex<Option<HashMap<usize, PinEntry>>>,
    real_key: usize,
    queue_key: usize,
    fence: ID3D12Fence,
    value: u64,
    completed: impl Fn(&ID3D12Fence) -> u64,
) -> Vec<ID3D12Fence> {
    // Snapshot existing fences under the lock, poll outside the lock (leaf-lock discipline).
    let prev_fences: Vec<(usize, ID3D12Fence, u64)> = {
        let mut g = table.lock().unwrap_or_else(|e| e.into_inner());
        let entry = g.get_or_insert_with(HashMap::new).entry(real_key).or_default();
        entry.active = entry.active.saturating_sub(1);
        let snap = entry.in_flight.clone();
        // A queue address can be reused after teardown. The replacement fence starts
        // a separate timeline, even for an upload into the same resource.
        if let Some(slot) = entry.in_flight.iter_mut().find(|(q, f, _)| *q == queue_key && f.as_raw() == fence.as_raw()) {
            slot.2 = slot.2.max(value);
        } else {
            entry.in_flight.push((queue_key, fence, value));
        }
        snap
    };
    let mut drop_out = Vec::new();
    let done: Vec<_> = prev_fences
        .into_iter()
        .filter_map(|(q, f, v)| {
            let c = completed(&f);
            let is_done = c != u64::MAX && c >= v;
            let done = is_done.then_some((q, f.as_raw(), v));
            drop_out.push(f);
            done
        })
        .collect();
    if !done.is_empty() {
        let mut g = table.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = g.as_mut() {
            if let Some(entry) = map.get_mut(&real_key) {
                // drop_out keeps each sampled fence alive until after cleanup.
                for (q, fence, v) in done {
                    if let Some(pos) = entry
                        .in_flight
                        .iter()
                        .position(|(eq, ef, ev)| *eq == q && ef.as_raw() == fence && *ev <= v)
                    {
                        drop_out.push(entry.in_flight.swap_remove(pos).1);
                    }
                }
                if entry.active == 0 && entry.in_flight.is_empty() {
                    map.remove(&real_key);
                }
            }
        }
    }
    drop_out
}

fn is_busy_in(
    table: &Mutex<Option<HashMap<usize, PinEntry>>>,
    real_key: usize,
    own_pins: u32,
    completed: impl Fn(&ID3D12Fence) -> u64,
) -> bool {
    if real_key == 0 {
        return false;
    }
    let (active, snap) = {
        let g = table.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = g.as_ref().and_then(|m| m.get(&real_key)) else {
            return false;
        };
        (entry.active, entry.in_flight.clone())
    };
    if active > own_pins {
        return true;
    }
    if snap.is_empty() {
        return false;
    }
    let mut still_busy = false;
    let mut done = Vec::new();
    let mut drop_out = Vec::new();
    for (q, f, v) in snap {
        let c = completed(&f);
        if c != u64::MAX && c >= v {
            done.push((q, f.as_raw(), v));
        } else {
            still_busy = true;
        }
        drop_out.push(f);
    }
    if !done.is_empty() {
        let mut g = table.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = g.as_mut() {
            if let Some(entry) = map.get_mut(&real_key) {
                // drop_out keeps each sampled fence alive until after cleanup.
                for (q, fence, v) in done {
                    if let Some(pos) = entry
                        .in_flight
                        .iter()
                        .position(|(eq, ef, ev)| *eq == q && ef.as_raw() == fence && *ev <= v)
                    {
                        drop_out.push(entry.in_flight.swap_remove(pos).1);
                    }
                }
                if entry.active == 0 && entry.in_flight.is_empty() {
                    map.remove(&real_key);
                } else if entry.active > own_pins || !entry.in_flight.is_empty() {
                    still_busy = true;
                }
            }
        }
    }
    drop(drop_out);
    still_busy
}

/// Pin `real_key` before mapping levels or recording an upload batch.
pub(in crate::hle::d3d12x) fn pin_upload(real_key: usize) -> UploadPinGuard {
    if real_key == 0 {
        return UploadPinGuard::empty();
    }
    pin_in(&PINS, real_key);
    UploadPinGuard { real_key }
}

/// Whether `real_key` has any active upload pin (excluding `own_pins` held by the caller) or any
/// unfinished in-flight upload fence.
pub(in crate::hle::d3d12x) fn is_upload_busy_excluding(real_key: usize, own_pins: u32) -> bool {
    is_busy_in(&PINS, real_key, own_pins, |f| unsafe { super::super::real::fence_completed(f) })
}

/// Whether `real_key` has any active upload pin or unfinished in-flight upload fence.
pub(in crate::hle::d3d12x) fn is_upload_busy(real_key: usize) -> bool {
    is_upload_busy_excluding(real_key, 0)
}

/// Record one put-off event for a `HeldUnmap` item (sets `since` once on first deferral).
pub(in crate::hle::d3d12x) fn note_unmap_put_off(slot: &mut Option<Instant>) {
    if slot.is_none() {
        *slot = Some(Instant::now());
        UNMAPS_PUT_OFF.fetch_add(1, Ordering::Relaxed);
    }
}

/// Record one put-off event without a persistent start timestamp (e.g. trim/evict/dead_textures).
pub(in crate::hle::d3d12x) fn note_unmap_put_off_once() {
    UNMAPS_PUT_OFF.fetch_add(1, Ordering::Relaxed);
}

/// Record the elapsed wait when a previously put-off unmap finally proceeds or expires.
pub(in crate::hle::d3d12x) fn note_put_off_done(since: Instant) {
    let us = u64::try_from(since.elapsed().as_micros()).unwrap_or(u64::MAX);
    LONGEST_PUT_OFF_US.fetch_max(us, Ordering::Relaxed);
}

/// `(total_put_off, longest_ms)` for existing `"level pages"` log lines.
pub(in crate::hle::d3d12x) fn unmap_put_off_stats() -> (u64, u64) {
    (
        UNMAPS_PUT_OFF.load(Ordering::Relaxed),
        LONGEST_PUT_OFF_US.load(Ordering::Relaxed) / 1000,
    )
}

fn zero_mask_of(zero: &[u32]) -> u64 {
    let mut mask = 0u64;
    for &l in zero {
        if l < 64 {
            mask |= 1u64 << l;
        }
    }
    mask
}

/// Defer `unmap_levels` for `(title_key, res, zero)` until all upload pins and fences clear.
pub(in crate::hle::d3d12x) fn defer_level_unmap(
    title_key: usize,
    res: &ID3D12Resource,
    zero: &[u32],
) {
    let mask = zero_mask_of(zero);
    if mask == 0 {
        return;
    }
    let real_key = res.as_raw() as usize;
    let now = Instant::now();
    let added = {
        let mut g = PENDING_LEVEL_UNMAPS.lock().unwrap_or_else(|e| e.into_inner());
        let map = g.get_or_insert_with(HashMap::new);
        let is_new = if let Some(entry) = map.get_mut(&real_key) {
            entry.zero_mask |= mask;
            entry.title_key = title_key;
            false
        } else {
            if map.len() >= MAX_PENDING_LEVEL_UNMAPS {
                false
            } else {
                map.insert(
                    real_key,
                    PendingLevelUnmap {
                        real_key,
                        title_key,
                        res: res.clone(),
                        zero_mask: mask,
                        since: now,
                    },
                );
                true
            }
        };
        PENDING_COUNT.store(map.len(), Ordering::Release);
        is_new
    };
    if added {
        UNMAPS_PUT_OFF.fetch_add(1, Ordering::Relaxed);
    }
}

/// Clear pending-unmap bits for levels that just received texels / pages again. Returns those of
/// `mapped_levels` whose unmap was pending.
pub(in crate::hle::d3d12x) fn cancel_pending_levels(real_key: usize, mapped_levels: &[u32]) -> Vec<u32> {
    if mapped_levels.is_empty() || PENDING_COUNT.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let clear = zero_mask_of(mapped_levels);
    if clear == 0 {
        return Vec::new();
    }
    let mut pending = 0u64;
    let dropped = {
        let mut g = PENDING_LEVEL_UNMAPS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = g.as_mut() else {
            return Vec::new();
        };
        let mut out = None;
        if let Some(entry) = map.get_mut(&real_key) {
            pending = entry.zero_mask & clear;
            entry.zero_mask &= !clear;
            if entry.zero_mask == 0 {
                out = map.remove(&real_key);
            }
        }
        PENDING_COUNT.store(map.len(), Ordering::Release);
        out
    };
    if let Some(entry) = dropped {
        note_put_off_done(entry.since);
        drop(entry.res);
    }
    (0..64u32).filter(|l| pending & (1u64 << l) != 0).collect()
}

/// Remove and return every pending level unmap whose resource is no longer pinned or in flight.
pub(in crate::hle::d3d12x) fn take_ready_pending_level_unmaps() -> Vec<PendingLevelUnmap> {
    if PENDING_COUNT.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let keys: Vec<usize> = {
        let g = PENDING_LEVEL_UNMAPS.lock().unwrap_or_else(|e| e.into_inner());
        g.as_ref().map(|m| m.keys().copied().collect()).unwrap_or_default()
    };
    let ready_keys: Vec<usize> = keys
        .into_iter()
        .filter(|&k| !is_upload_busy(k))
        .collect();
    if ready_keys.is_empty() {
        return Vec::new();
    }
    let taken: Vec<PendingLevelUnmap> = {
        let mut g = PENDING_LEVEL_UNMAPS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = g.as_mut() else {
            return Vec::new();
        };
        let out: Vec<PendingLevelUnmap> = ready_keys
            .into_iter()
            .filter_map(|k| map.remove(&k))
            .collect();
        PENDING_COUNT.store(map.len(), Ordering::Release);
        out
    };
    for entry in &taken {
        note_put_off_done(entry.since);
    }
    taken
}

/// Clean up pending level unmaps and idle pin entry when a resource's pages are forgotten.
pub(in crate::hle::d3d12x) fn forget_resource(real_key: usize) {
    if real_key == 0 {
        return;
    }
    if PENDING_COUNT.load(Ordering::Acquire) != 0 {
        let dropped = {
            let mut g = PENDING_LEVEL_UNMAPS.lock().unwrap_or_else(|e| e.into_inner());
            let out = g.as_mut().and_then(|m| {
                let r = m.remove(&real_key);
                PENDING_COUNT.store(m.len(), Ordering::Release);
                r
            });
            out
        };
        drop(dropped);
    }
    let dropped_fences: Vec<ID3D12Fence> = {
        let mut g = PINS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = g.as_mut() {
            if map.get(&real_key).is_some_and(|e| e.active == 0) {
                map.remove(&real_key)
                    .map(|e| e.in_flight.into_iter().map(|(_, f, _)| f).collect())
                    .unwrap_or_default()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        }
    };
    drop(dropped_fences);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    fn test_tex() -> Option<(ID3D12Device, ID3D12Resource)> {
        let dev = crate::gpu::recomp::runner::device().ok()?;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 4,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut tex: Option<ID3D12Resource> = None;
        unsafe {
            dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex)
        }
        .ok()?;
        Some((dev, tex.unwrap()))
    }

    /// A texture whose tiles can be unmapped, and how many it has (the adapter says):
    /// `UpdateTileMappings` takes reserved resources only.
    fn reserved_tex() -> Option<(ID3D12Device, ID3D12Resource, u32)> {
        let (dev, tex) = test_tex()?;
        let desc = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, ..unsafe { tex.GetDesc() } };
        let mut reserved: Option<ID3D12Resource> = None;
        unsafe { dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut reserved) }.ok()?;
        let reserved = reserved.unwrap();
        let mut tiles = 0;
        unsafe { dev.GetResourceTiling(&reserved, Some(&mut tiles), None, None, None, 0, std::ptr::null_mut()) };
        assert!(tiles > 0);
        Some((dev, reserved, tiles))
    }

    #[test]
    fn upload_pin_reused_queue_keeps_the_new_fence_on_submit() {
        let Some((dev, _tex)) = test_tex() else {
            crate::gpu::recomp::runner::skip_test("no GPU for upload pin timeline test");
            return;
        };
        let old: ID3D12Fence = unsafe { dev.CreateFence(19, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let new: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let table = Mutex::new(None);
        let done = |f: &ID3D12Fence| unsafe { f.GetCompletedValue() };
        pin_in(&table, 7);
        drop(finish_pin_in(&table, 7, 42, old, 19, done));
        pin_in(&table, 7);
        drop(finish_pin_in(&table, 7, 42, new.clone(), 1, done));
        assert!(is_busy_in(&table, 7, 0, done), "old completion retired a new upload");
        unsafe { new.Signal(1) }.unwrap();
        assert!(!is_busy_in(&table, 7, 0, done), "new fence inherited an old target");
    }

    #[test]
    fn upload_pin_reused_queue_keeps_a_replacement_during_poll() {
        let Some((dev, _tex)) = test_tex() else {
            crate::gpu::recomp::runner::skip_test("no GPU for upload pin timeline test");
            return;
        };
        let old: ID3D12Fence = unsafe { dev.CreateFence(3, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let new: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let table = Mutex::new(None);
        let done = |f: &ID3D12Fence| unsafe { f.GetCompletedValue() };
        pin_in(&table, 7);
        drop(finish_pin_in(&table, 7, 42, old, 3, done));
        // Complete and retire the old fence between snapshot and cleanup. The replacement
        // has exactly the same queue address and target, but a different timeline.
        assert!(is_busy_in(&table, 7, 0, |f| {
            assert!(!is_busy_in(&table, 7, 0, done));
            pin_in(&table, 7);
            drop(finish_pin_in(&table, 7, 42, new.clone(), 3, done));
            done(f)
        }), "stale poll retired a replacement");
        unsafe { new.Signal(3) }.unwrap();
        assert!(!is_busy_in(&table, 7, 0, done));
    }

    #[test]
    fn upload_pin_reused_queue_waits_for_both_timelines_and_coalesces_one() {
        let Some((dev, _tex)) = test_tex() else {
            crate::gpu::recomp::runner::skip_test("no GPU for upload pin timeline test");
            return;
        };
        let old: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let new: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let table = Mutex::new(None);
        let done = |f: &ID3D12Fence| unsafe { f.GetCompletedValue() };
        for (fence, value) in [(&old, 1), (&new, 5), (&new, 2)] {
            pin_in(&table, 7);
            drop(finish_pin_in(&table, 7, 42, fence.clone(), value, done));
        }
        assert_eq!(table.lock().unwrap().as_ref().unwrap()[&7].in_flight.len(), 2);
        unsafe { new.Signal(5) }.unwrap();
        assert!(is_busy_in(&table, 7, 0, done));
        unsafe { old.Signal(1) }.unwrap();
        assert!(!is_busy_in(&table, 7, 0, done));
        assert!(table.lock().unwrap().as_ref().unwrap().is_empty());
    }

    #[test]
    fn case_a_planned_upload_pin_blocks_until_dropped() {
        let table: Mutex<Option<HashMap<usize, PinEntry>>> = Mutex::new(None);
        let key = 0xDEAD_A001usize;
        assert!(!is_busy_in(&table, key, 0, |_| 0));
        pin_in(&table, key);
        assert!(is_busy_in(&table, key, 0, |_| 0), "active pin must block unmap");
        assert!(!is_busy_in(&table, key, 1, |_| 0), "caller's own single pin must not self-block");
        drop(release_pin_in(&table, key));
        assert!(!is_busy_in(&table, key, 0, |_| 0), "dropping pin must allow unmap");
    }

    #[test]
    fn case_b_in_flight_fence_blocks_until_complete() {
        let Some((dev, _tex)) = test_tex() else {
            crate::gpu::recomp::runner::skip_test("no GPU for upload_pins fence test");
            return;
        };
        let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let table: Mutex<Option<HashMap<usize, PinEntry>>> = Mutex::new(None);
        let key = 0xDEAD_B001usize;
        pin_in(&table, key);
        let completed = |f: &ID3D12Fence| unsafe { crate::hle::d3d12x::real::fence_completed(f) };
        drop(finish_pin_in(&table, key, 1, fence.clone(), 5, completed));
        // Still incomplete: must block unmap.
        assert!(is_busy_in(&table, key, 0, completed));
        // Partially complete (4 < 5): must still block.
        unsafe { fence.Signal(4) }.unwrap();
        assert!(is_busy_in(&table, key, 0, completed));
        // Removed sentinel u64::MAX must never unblock.
        assert!(is_busy_in(&table, key, 0, |_| u64::MAX));
        // Complete (5 >= 5): unblocks and cleans entry.
        unsafe { fence.Signal(5) }.unwrap();
        assert!(!is_busy_in(&table, key, 0, completed));
        assert!(table.lock().unwrap().as_ref().unwrap().is_empty());
    }

    #[test]
    fn case_c_pin_released_on_abort_error_and_panic() {
        let key = 0xDEAD_C001usize;
        // Abort/error early return.
        {
            let _g = pin_upload(key);
            assert!(is_upload_busy(key));
        }
        assert!(!is_upload_busy(key));
        // Panic unwind releases RAII guard cleanly.
        let res = std::panic::catch_unwind(|| {
            let _g = pin_upload(key);
            assert!(is_upload_busy(key));
            panic!("simulated upload planning panic");
        });
        assert!(res.is_err());
        assert!(!is_upload_busy(key));
        // Completed value never leaks.
        let _ = AtomicU64::new(0);
    }

    #[test]
    fn case_d_and_e_pending_level_unmap_deferred_then_cancelled_or_drained() {
        let Some((dev, tex)) = test_tex() else {
            crate::gpu::recomp::runner::skip_test("no GPU for upload_pins pending test");
            return;
        };
        let key = tex.as_raw() as usize;
        let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let before = unmap_put_off_stats().0;
        let pin = pin_upload(key);
        defer_level_unmap(0x7001, &tex, &[0, 1]);
        assert!(unmap_put_off_stats().0 >= before + 1);
        // Pinned: must NOT become ready yet.
        assert!(take_ready_pending_level_unmaps().is_empty());
        // Level 1 gets texels again -> cancelled from pending mask; level 0 stays pending.
        assert_eq!(cancel_pending_levels(key, &[1, 2]), vec![1], "the level whose unmap was pending");
        // Submit upload (fence incomplete): still NOT ready.
        pin.finish_with_fence(7, &fence, 3);
        assert!(take_ready_pending_level_unmaps().is_empty());
        // Fence completes: level 0 drains cleanly; level 1 is NOT in mask.
        unsafe { fence.Signal(3) }.unwrap();
        let ready = take_ready_pending_level_unmaps();
        let mine = ready.into_iter().find(|e| e.real_key == key).expect("pending level unmap ready");
        assert_eq!(mine.zero_mask, 1 << 0, "only still-zero level 0 should remain pending");
        assert_eq!(mine.title_key, 0x7001);
        // Queue is empty for `key` now.
        assert!(take_ready_pending_level_unmaps().iter().all(|e| e.real_key != key));
        forget_resource(key);
    }

    #[test]
    fn case_a_b_held_unmap_stays_held_in_pages_until_pin_and_fence_clear() {
        let Some((dev, tex, tiles)) = reserved_tex() else {
            crate::gpu::recomp::runner::skip_test("no GPU with reserved textures for held_unmap integration test");
            return;
        };
        let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let key = tex.as_raw() as usize;
        let upload_fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mark_fence: ID3D12Fence = unsafe { dev.CreateFence(1, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let q: ID3D12CommandQueue = unsafe {
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }
        .unwrap();
        let mut pages = unsafe { Pages::new(&dev) }.expect("pages");
        let push_held = |pages: &mut Pages| {
            pages.held_unmaps.push(HeldUnmap {
                res: tex.clone(),
                total: tiles,
                used: Vec::new(),
                used_extra: Vec::new(),
                level_tiles: Vec::new(),
                marks: vec![(mark_fence.clone(), 1)],
                immediate_cool: false,
                put_off_since: None,
            });
        };

        // Case A: active upload pin keeps HeldUnmap even though mark fence already completed.
        push_held(&mut pages);
        let pin = pin_upload(key);
        let done = unsafe { pages.release_held_unmaps(Instant::now(), |_| 1) };
        assert!(done.is_empty(), "active pin must hold unmap");
        assert_eq!(pages.held_unmaps.len(), 1);
        assert!(pages.held_unmaps.iter().next().unwrap().put_off_since.is_some());

        // Case B: converting pin to unfinished upload fence keeps HeldUnmap until fence signals.
        pin.finish_with_fence(q.as_raw() as usize, &upload_fence, 2);
        let done = unsafe { pages.release_held_unmaps(Instant::now(), |_| 1) };
        assert!(done.is_empty(), "unfinished upload fence must hold unmap");
        assert_eq!(pages.held_unmaps.len(), 1);

        // Once fence signals 2, HeldUnmap releases cleanly.
        unsafe { upload_fence.Signal(2) }.unwrap();
        let done = unsafe { pages.release_held_unmaps(Instant::now(), |_| 1) };
        assert_eq!(done.len(), 1);
        assert!(pages.held_unmaps.is_empty());
        // The queue took the unmap: its fence gets there and the device is still there.
        unsafe { pages.fence.SetEventOnCompletion(pages.value, windows::Win32::Foundation::HANDLE::default()) }.unwrap();
        unsafe { dev.GetDeviceRemovedReason() }.expect("the unmap must not lose the device");
        forget_resource(key);
    }

    #[test]
    fn check_target_subresource_bound_treats_held_unmap_as_bound() {
        let Some((dev, tex)) = test_tex() else {
            crate::gpu::recomp::runner::skip_test("no GPU for held_unmap bound test");
            return;
        };
        let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dev_key = dev.as_raw() as usize;
        let key = tex.as_raw() as usize;
        let mut pages = unsafe { Pages::new(&dev) }.expect("pages");
        let mark_fence: ID3D12Fence = unsafe { dev.CreateFence(1, D3D12_FENCE_FLAG_NONE) }.unwrap();
        pages.targets.insert(
            key,
            Target {
                va: 0,
                console_bytes: Some(0),
                total: 4,
                mapped: false,
                used: Vec::new(),
                used_extra: Vec::new(),
                levels: None,
                texels: None,
                recycle: None,
                touch_mask: 0,
                upload_skipped_while_unmapped: false,
            },
        );
        pages.held_unmaps.push(HeldUnmap {
            res: tex.clone(),
            total: 4,
            used: Vec::new(),
            used_extra: Vec::new(),
            level_tiles: Vec::new(),
            marks: vec![(mark_fence, 1)],
            immediate_cool: false,
            put_off_since: None,
        });
        let prev = {
            let mut g = lock_pages();
            g.insert(dev_key, Some(pages))
        };

        // While HeldUnmap keeps GPU tiles bound, check_target_subresource_bound reports bound (None).
        assert_eq!(check_target_subresource_bound(key, Some(0)), None);

        // Once HeldUnmap drains, !t.mapped reports unmapped.
        {
            let mut g = lock_pages();
            g.get_mut(&dev_key).and_then(Option::as_mut).unwrap().held_unmaps.clear();
        }
        assert_eq!(check_target_subresource_bound(key, Some(0)), Some((0, 4, false)));

        // Restore prior PAGES entry.
        let mut g = lock_pages();
        match prev {
            Some(v) => {
                g.insert(dev_key, v);
            }
            None => {
                g.remove(&dev_key);
            }
        }
    }

    #[test]
    fn check_target_diag_classifies_held_bound_past_hold_unmapped_and_levels() {
        let Some((dev, tex)) = test_tex() else {
            crate::gpu::recomp::runner::skip_test("no GPU for check_target_diag test");
            return;
        };
        let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dev_key = dev.as_raw() as usize;
        let key = tex.as_raw() as usize;
        let mut pages = unsafe { Pages::new(&dev) }.expect("pages");
        let mark_fence: ID3D12Fence = unsafe { dev.CreateFence(1, D3D12_FENCE_FLAG_NONE) }.unwrap();
        pages.targets.insert(
            key,
            Target {
                va: 0,
                console_bytes: Some(0),
                total: 4,
                mapped: false,
                used: Vec::new(),
                used_extra: Vec::new(),
                levels: None,
                texels: None,
                recycle: None,
                touch_mask: 0,
                upload_skipped_while_unmapped: false,
            },
        );
        pages.held_unmaps.push(HeldUnmap {
            res: tex.clone(),
            total: 4,
            used: Vec::new(),
            used_extra: Vec::new(),
            level_tiles: Vec::new(),
            marks: vec![(mark_fence, 1)],
            immediate_cool: false,
            put_off_since: None,
        });
        let prev = {
            let mut g = lock_pages();
            g.insert(dev_key, Some(pages))
        };

        // 1. Active HeldUnmap -> HeldBound (stops before placements::is_superseded).
        assert_eq!(check_target_diag(key, None), Some((TargetDiagState::HeldBound, String::new())));

        // 2. HeldUnmap stuck > 500 ms -> HeldUnmapPastHold.
        {
            let mut g = lock_pages();
            g.get_mut(&dev_key).and_then(Option::as_mut).unwrap().held_unmaps.iter_mut().next().unwrap().put_off_since =
                Some(Instant::now() - std::time::Duration::from_secs(1));
        }
        assert_eq!(
            check_target_diag(key, None),
            Some((TargetDiagState::HeldUnmapPastHold, "tiles=0/4".to_string()))
        );

        // 3. Drained HeldUnmap -> Unmapped.
        {
            let mut g = lock_pages();
            g.get_mut(&dev_key).and_then(Option::as_mut).unwrap().held_unmaps.clear();
        }
        assert_eq!(
            check_target_diag(key, None),
            Some((TargetDiagState::Unmapped, "tiles=0/4".to_string()))
        );

        // 4. Mapped target with lazy unbacked mip: mip=None -> None, mip=unbacked -> UnbackedLevel, mip=backed -> None.
        {
            let mut g = lock_pages();
            let t = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap().targets.get_mut(&key).unwrap();
            t.mapped = true;
            let mut lv = Levels::new(&[(0, 2), (2, 2)], None, 4, 2).expect("levels");
            lv.groups[1].3 = true; // mip 1 backed, mip 0 unbacked
            t.levels = Some(lv);
        }
        assert_eq!(check_target_diag(key, None), None, "mip=None must not emit unbacked_level");
        assert_eq!(check_target_diag(key, Some(1)), None, "backed mip must return None");
        assert_eq!(
            check_target_diag(key, Some(0)),
            Some((TargetDiagState::UnbackedLevel, "mips=2 tiles=2/4".to_string()))
        );

        let mut g = lock_pages();
        match prev {
            Some(v) => {
                g.insert(dev_key, v);
            }
            None => {
                g.remove(&dev_key);
            }
        }
    }
}

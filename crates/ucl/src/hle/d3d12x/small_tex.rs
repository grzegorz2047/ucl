//! Small sampled textures of the title that get no shared pages (`vram::place_pages` refuses them:
//! a 1D texture cannot be a reserved resource) on 4 KiB placements in heaps of UCL's own
//! (`UCL_SMALL_TEXTURES=1`), instead of a committed resource each: a committed resource takes at
//! least 64 KiB of video memory, and a title's thousands of tiny lookup textures (a few hundred
//! bytes each) took ~300 MiB that way.
//!
//! Only what the PC itself allows: no render target, depth or UAV flags, one sample, and
//! `GetResourceAllocationInfo` giving `D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT` (4 KiB) for the
//! description asking for it (its most detailed level fits in 64 KiB). Anything else, and a
//! texture the heaps here cannot take, is made committed as before.
//!
//! A texture's units are free again once its last reference goes (`gone`, where `late_release`
//! lets it go: the queues are past the work submitted before; with `UCL_LATE_RELEASE=0` nothing
//! is placed here). The heaps stay (4 MiB each).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use crate::util::HRESULT;

/// a placement unit: the small-resource alignment
const UNIT: u64 = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT as u64;
/// one heap of UCL's own
const HEAP_BYTES: u64 = 4 << 20;
const UNITS: usize = (HEAP_BYTES / UNIT) as usize;

/// DXGI local budget / VRAM threshold below which 4 KiB small-texture packing defaults on (9 GiB).
const LOW_VRAM_BUDGET_BYTES: u64 = 9 << 30;

fn enabled_for_budget(env: Option<&str>, under_wine: bool, local_budget_bytes: Option<u64>) -> bool {
    match env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        Some(_) => true,
        None => under_wine || local_budget_bytes.is_some_and(|b| b > 0 && b < LOW_VRAM_BUDGET_BYTES),
    }
}

#[cfg(test)]
fn enabled_for(env: Option<&str>, under_wine: bool) -> bool {
    enabled_for_budget(env, under_wine, None)
}

/// Whether small sampled textures go on 4 KiB placements (`UCL_SMALL_TEXTURES=1`, or default on
/// under Wine and on native Windows adapters with < 9 GiB DXGI local budget where thousands of
/// tiny committed textures waste 64 KiB each; `UCL_SMALL_TEXTURES=0` disables).
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let env = std::env::var("UCL_SMALL_TEXTURES").ok();
        let under_wine = crate::util::under_wine();
        let budget = if env.as_deref().map(str::trim).is_some_and(|s| !s.is_empty()) || under_wine {
            None
        } else {
            super::memory_report::local_vram_budget_for(None)
        };
        enabled_for_budget(env.as_deref(), under_wine, budget)
    })
}

/// The units of one heap: first fit of a run of `n`.
struct Units {
    used: Vec<bool>,
    used_units: usize,
    /// no run of this many free units is left (`usize::MAX`: not known): a full heap is not walked
    /// again at every texture placed, and a title fills a hundred of them
    no_run: usize,
}

impl Units {
    fn new() -> Self {
        Units { used: vec![false; UNITS], used_units: 0, no_run: usize::MAX }
    }

    fn is_empty(&self) -> bool {
        self.used_units == 0
    }

    fn take(&mut self, n: usize) -> Option<usize> {
        if n >= self.no_run || self.used_units + n > self.used.len() {
            return None;
        }
        let mut run = 0;
        for i in 0..self.used.len() {
            run = if self.used[i] { 0 } else { run + 1 };
            if run == n {
                let first = i + 1 - n;
                self.used[first..=i].iter_mut().for_each(|u| *u = true);
                self.used_units += n;
                return Some(first);
            }
        }
        self.no_run = n;
        None
    }

    fn give(&mut self, first: usize, n: usize) {
        self.used[first..first + n].iter_mut().for_each(|u| *u = false);
        self.used_units = self.used_units.saturating_sub(n);
        self.no_run = usize::MAX;
    }
}

struct Pool {
    /// the device the heaps are of
    dev: usize,
    /// backing 4 MiB heaps by stable slot index (`None` when an empty heap has been detached for GPU retirement)
    heaps: Vec<Option<(ID3D12Heap, Units)>>,
    free_slots: Vec<usize>,
    /// live texture → (heap, first unit, units)
    live: HashMap<usize, (usize, usize, usize)>,
    units_live: usize,
}

impl Pool {
    fn push_heap(&mut self, heap: ID3D12Heap, units: Units) -> usize {
        if let Some(slot) = self.free_slots.pop() {
            debug_assert!(self.heaps[slot].is_none());
            self.heaps[slot] = Some((heap, units));
            slot
        } else {
            self.heaps.push(Some((heap, units)));
            self.heaps.len() - 1
        }
    }

    fn take(&mut self, n: usize) -> Option<(usize, usize, usize)> {
        if super::vram::compact_enabled() {
            // Pack fullest non-empty fitting heaps first so sparse/nearly-empty heaps drain cleanly
            // toward `used_units == 0` instead of being re-dirtied; use empty heaps only last.
            let mut partial: Vec<(usize, usize)> = Vec::new();
            let mut empty_slots: Vec<usize> = Vec::new();
            for (k, slot) in self.heaps.iter().enumerate() {
                let Some((_, u)) = slot else { continue };
                if n >= u.no_run || u.used_units + n > u.used.len() {
                    continue;
                }
                if u.used_units > 0 {
                    partial.push((u.used_units, k));
                } else {
                    empty_slots.push(k);
                }
            }
            partial.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (_, k) in partial.into_iter().chain(empty_slots.into_iter().map(|k| (0, k))) {
                let (h, u) = self.heaps[k].as_mut().unwrap();
                if let Some(first) = u.take(n) {
                    return Some((h.as_raw() as usize, k, first));
                }
            }
            None
        } else {
            self.heaps.iter_mut().enumerate().find_map(|(k, slot)| {
                let (h, u) = slot.as_mut()?;
                u.take(n).map(|first| (h.as_raw() as usize, k, first))
            })
        }
    }
}

pub(super) struct ReclaimedSmallTexHeap {
    pub(super) heap: ID3D12Heap,
    pub(super) bytes: u64,
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

fn take_units(
    dev: usize,
    n: usize,
    mut make_heap: impl FnMut() -> Option<ID3D12Heap>,
    reclaim: impl FnOnce(),
) -> Option<(usize, usize, usize)> {
    let take_existing = || {
        let mut g = POOL.lock().unwrap();
        let pool = g.get_or_insert_with(|| Pool {
            dev,
            heaps: Vec::new(),
            free_slots: Vec::new(),
            live: HashMap::new(),
            units_live: 0,
        });
        (pool.dev == dev).then(|| pool.take(n))
    };
    if let Some(placement) = take_existing()? {
        return Some(placement);
    }
    let mut heap = make_heap();
    if heap.is_none() {
        reclaim();
        if let Some(placement) = take_existing()? {
            return Some(placement);
        }
        heap = make_heap();
    }

    // Another placement or release may have made room. The candidate is owned outside this
    // guard's scope so returning an existing placement or rejecting the device releases it unlocked.
    let mut g = POOL.lock().unwrap();
    let pool = g.as_mut().filter(|pool| pool.dev == dev)?;
    if let Some(placement) = pool.take(n) {
        return Some(placement);
    }
    let raw = heap.as_ref()?.as_raw() as usize;
    let mut units = Units::new();
    let first = units.take(n)?;
    let heap_index = pool.push_heap(heap?, units);
    let live_heaps = pool.heaps.iter().filter(|h| h.is_some()).count();
    if live_heaps <= 4 || live_heaps.is_power_of_two() {
        let prio = if super::residency_priority::enabled() {
            "normal (UCL_RESIDENCY_PRIORITY)"
        } else {
            "default, no override (as for a committed texture)"
        };
        crate::xlog_info!("D3D12.X: small textures: heap {live_heaps} of 4 MiB made, residency priority: {prio}");
    }
    Some((raw, heap_index, first))
}

/// The units `desc` takes on a 4 KiB placement, or None when the PC does not place it so.
pub(super) unsafe fn units_for(dev: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<usize> {
    let shut = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER || desc.Dimension == D3D12_RESOURCE_DIMENSION_UNKNOWN || (desc.Flags & shut).0 != 0 || desc.SampleDesc.Count != 1 {
        return None;
    }
    let mut small = *desc;
    small.Alignment = UNIT;
    let info = dev.GetResourceAllocationInfo(0, &[small]);
    (info.Alignment == UNIT && info.SizeInBytes != u64::MAX && info.SizeInBytes > 0 && info.SizeInBytes <= D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64)
        .then(|| info.SizeInBytes.div_ceil(UNIT) as usize)
}

/// Whether `place` would put `desc` on 4 KiB units for device `this`: its gates, without taking
/// units (it can still fail to make a heap).
pub(super) unsafe fn would_place(this: *mut c_void, desc: &D3D12_RESOURCE_DESC) -> bool {
    if !enabled() || !super::late_release::enabled() {
        return false;
    }
    if POOL.lock().unwrap().as_ref().is_some_and(|pool| pool.dev != this as usize) {
        return false;
    }
    ID3D12Device::from_raw_borrowed(&this).is_some_and(|dev| units_for(dev, desc).is_some())
}

/// A sampled texture `desc` on a 4 KiB placement in a heap of UCL's own (device `this`), made as
/// `CreatePlacedResource` (adopted as any resource); None when it is not placed so (the caller makes
/// it committed).
pub(super) unsafe fn place(this: *mut c_void, desc: &D3D12_RESOURCE_DESC, state: u32, clear: *const c_void, riid: *const windows_sys::core::GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    // (with `UCL_LATE_RELEASE=0` a texture's units would be free at the title's release, while an
    // upload of UCL's into it can still be in flight: committed then)
    if !enabled() {
        return None;
    }
    if !super::late_release::enabled() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::xlog_warn!("D3D12.X: UCL_SMALL_TEXTURES=1 does nothing with UCL_LATE_RELEASE=0: small textures stay committed"));
        return None;
    }
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    let _driver = super::texture_cost::part(super::texture_cost::Part::Driver);
    let n = units_for(dev, desc)?;
    let mut small = *desc;
    small.Alignment = UNIT;
    let hd = D3D12_HEAP_DESC {
        SizeInBytes: HEAP_BYTES,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    };
    // Reserve the units first. The heap stays in the pool while the resource is made unlocked.
    // Track budget refusal locally across `take_units`'s reclaim retry so TLS is only marked if
    // placement actually falls through to `None` (never leaked onto a subsequent call on success),
    // and soft budget refusals route to the rate-limited reclaim path instead of full OOM recovery.
    let budget_refused = std::cell::Cell::new(false);
    let Some((heap_raw, heap_index, first)) = take_units(
        this as usize,
        n,
        || {
            budget_refused.set(false);
            let budget_reservation = if super::vram::local_budget_all_default_enabled() {
                match super::vram::reserve_local_budget(dev, HEAP_BYTES) {
                    Ok(res) => Some(res),
                    Err(_) => {
                        budget_refused.set(true);
                        return None;
                    }
                }
            } else {
                None
            };
            let mut heap: Option<ID3D12Heap> = None;
            dev.CreateHeap(&hd, &mut heap).ok()?;
            let heap = heap?;
            if let Some(res) = budget_reservation {
                res.commit(HEAP_BYTES);
            }
            super::residency_priority::set_heap(dev, &heap, super::residency_priority::ResidencyTier::Normal);
            Some(heap)
        },
        || {
            if budget_refused.get() {
                let _ = super::vram::reclaim_for_soft_budget_refusal_for(this, HEAP_BYTES);
            } else {
                super::vram::reclaim_under_pressure_for(this);
            }
        },
    ) else {
        if budget_refused.get() {
            super::vram::mark_local_budget_refused_place();
        }
        return None;
    };
    let hr = super::real::dev_create_placed_resource(this, heap_raw, first * UNIT as usize, &small as *const _ as usize, state as usize, clear as usize, riid, ppv);
    let mut g = POOL.lock().unwrap();
    let pool = g.as_mut().unwrap();
    if hr < 0 || (*ppv).is_null() {
        if let Some((_, units)) = pool.heaps[heap_index].as_mut() {
            units.give(first, n);
        }
        static FAILED: AtomicU64 = AtomicU64::new(0);
        if FAILED.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::xlog_warn!("D3D12.X: a small texture's 4 KiB placement failed ({hr:#x}); it is made committed");
        }
        return None;
    }
    pool.live.insert(*ppv as usize, (heap_index, first, n));
    pool.units_live += n;
    static PLACED: AtomicU64 = AtomicU64::new(0);
    let k = PLACED.fetch_add(1, Ordering::Relaxed) + 1;
    if k.is_power_of_two() && k >= 64 {
        let live_heaps = pool.heaps.iter().filter(|h| h.is_some()).count();
        crate::xlog_info!(
            "D3D12.X: {k} small textures on 4 KiB placements so far; {} live in {} KiB of {live_heaps} heaps of 4 MiB (committed: at least {} KiB)",
            pool.live.len(),
            pool.units_live * UNIT as usize >> 10,
            pool.live.len() * 64
        );
    }
    Some(hr)
}

/// Total video-memory bytes of 4 MiB small-texture heaps currently allocated for `device`.
pub(super) fn heap_bytes_for(device: usize) -> u64 {
    if !enabled() || device == 0 {
        return 0;
    }
    POOL.lock().unwrap().as_ref().map_or(0, |pool| {
        if pool.dev == device {
            (pool.heaps.iter().filter(|h| h.is_some()).count() as u64).saturating_mul(HEAP_BYTES)
        } else {
            0
        }
    })
}

/// Detach completely empty (`used_units == 0`) 4 MiB small-texture heaps above `keep_spare` for
/// multi-queue GPU retirement via `vram::retirement`. Safe against concurrent `small_tex::place`
/// because `take_units` reserves `used_units += n` under `POOL` before releasing it.
pub(super) fn reclaim_empty_heaps(dev_key: usize, keep_spare: usize) -> Vec<ReclaimedSmallTexHeap> {
    if !enabled() || !super::vram::compact_enabled() || dev_key == 0 {
        return Vec::new();
    }
    let mut g = POOL.lock().unwrap();
    let Some(pool) = g.as_mut().filter(|p| p.dev == dev_key) else {
        return Vec::new();
    };
    let mut kept = 0usize;
    let mut reclaimed = Vec::new();
    for k in 0..pool.heaps.len() {
        let is_empty = pool.heaps[k].as_ref().is_some_and(|(_, u)| u.is_empty());
        if !is_empty {
            continue;
        }
        if kept < keep_spare {
            kept += 1;
            continue;
        }
        if let Some((heap, _)) = pool.heaps[k].take() {
            pool.free_slots.push(k);
            reclaimed.push(ReclaimedSmallTexHeap { heap, bytes: HEAP_BYTES });
        }
    }
    reclaimed
}

/// Restore detached empty small-texture heaps back into `POOL` if GPU retirement signaling failed.
pub(super) fn restore_heaps(dev_key: usize, heaps: Vec<ReclaimedSmallTexHeap>) {
    if heaps.is_empty() || dev_key == 0 {
        return;
    }
    let mut leftover = Vec::new();
    {
        let mut g = POOL.lock().unwrap();
        let pool = g.get_or_insert_with(|| Pool {
            dev: dev_key,
            heaps: Vec::new(),
            free_slots: Vec::new(),
            live: HashMap::new(),
            units_live: 0,
        });
        if pool.dev == dev_key {
            for item in heaps {
                let _ = pool.push_heap(item.heap, Units::new());
            }
        } else {
            leftover = heaps;
        }
    }
    drop(leftover);
}

/// Whether `res` is currently placed in a `small_tex` 4 KiB heap (not a standalone committed resource).
pub(super) fn is_placed(res: usize) -> bool {
    if !enabled() {
        return false;
    }
    POOL.lock().unwrap().as_ref().is_some_and(|pool| pool.live.contains_key(&res))
}

/// Video-memory bytes reserved for `res` in a `small_tex` 4 KiB heap (`None` if not placed here).
pub(super) fn placed_bytes_of(res: usize) -> Option<u64> {
    if !enabled() || res == 0 {
        return None;
    }
    POOL.lock()
        .unwrap()
        .as_ref()
        .and_then(|pool| pool.live.get(&res).map(|&(_, _, units)| (units as u64).saturating_mul(UNIT)))
}

/// The texture `res` is destroyed next: its units are free.
pub(super) fn gone(res: usize) {
    if !enabled() {
        return;
    }
    let mut g = POOL.lock().unwrap();
    if let Some(pool) = g.as_mut() {
        if let Some((k, first, n)) = pool.live.remove(&res) {
            if let Some((_, units)) = pool.heaps[k].as_mut() {
                units.give(first, n);
            }
            pool.units_live -= n;
        }
    }
}

#[cfg(test)]
mod tests;

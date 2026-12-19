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
/// one heap of UCL's own (4 MiB on > 6 GiB GPUs, 2 MiB on <= 6 GiB GPUs)
const HEAP_BYTES: u64 = 4 << 20;
pub(in crate::hle::d3d12x) const TIGHT_VRAM_HEAP_BYTES: u64 = 2 << 20;
const UNITS: usize = (HEAP_BYTES / UNIT) as usize;

/// Choose `small_tex` heap granularity: 2 MiB (512 x 4 KiB units) on unified-memory Wine hosts
/// or `<= 6 GiB` GPUs to cut fragmentation and idle slack in half, and 4 MiB (1024 units)
/// otherwise.
pub(in crate::hle::d3d12x) const fn heap_bytes_for_host(
    adapter_vram_bytes: Option<u64>,
    under_wine: bool,
) -> u64 {
    if under_wine {
        return TIGHT_VRAM_HEAP_BYTES;
    }
    match adapter_vram_bytes {
        Some(b) if b > 0 && b <= SMALL_TEX_TIGHT_VRAM_BYTES => TIGHT_VRAM_HEAP_BYTES,
        _ => HEAP_BYTES,
    }
}

/// Choose `small_tex` heap granularity for native Windows by dedicated VRAM size.
pub(in crate::hle::d3d12x) const fn heap_bytes_for_vram(adapter_vram_bytes: Option<u64>) -> u64 {
    heap_bytes_for_host(adapter_vram_bytes, false)
}

/// DXGI local budget / VRAM threshold below which 4 KiB small-texture packing defaults on (9 GiB).
const LOW_VRAM_BUDGET_BYTES: u64 = 9 << 30;
/// Adapter VRAM threshold (`<= 6 GiB`) at or below which `UCL_SMALL_TEX_L0_SPILL=1` proactively
/// spills cold small textures into 4 MiB L0 heaps once local usage comes within
/// [`SMALL_TEX_PROACTIVE_L0_MARGIN_BYTES`] (`1024 MiB`) of local budget.
pub(in crate::hle::d3d12x) const SMALL_TEX_TIGHT_VRAM_BYTES: u64 = 6 << 30;
/// Proactive local-VRAM margin (`1024 MiB` below local budget) on `<= 6 GiB` GPUs when
/// `UCL_SMALL_TEX_L0_SPILL=1` is enabled.
pub(in crate::hle::d3d12x) const SMALL_TEX_PROACTIVE_L0_MARGIN_BYTES: u64 = 1024 << 20;
const LOCAL_SEG_CACHE_TTL: std::time::Duration = std::time::Duration::from_millis(100);

/// Opt-in L0 spill mode for `UCL_SMALL_TEX_L0_SPILL` (default OFF):
/// - `Off`: default OFF — never spills small textures to L0.
/// - `PressureOrProactive` (`"1"` / `"true"` / `"on"`): spills under local VRAM pressure, OR
///   proactively on `<= 6 GiB` GPUs once `local_usage >= local_budget.saturating_sub(1024 MiB)`.
/// - `AlwaysProactive` (`"2"` / `"proactive"` / `"always"`): spills cold small sampled textures
///   to L0 immediately from startup (while strictly enforcing all host RAM, commit, soft-L0 cap,
///   and non-local headroom guards).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum SmallTexL0SpillMode {
    Off,
    PressureOrProactive,
    AlwaysProactive,
}

impl SmallTexL0SpillMode {
    #[inline]
    pub(in crate::hle::d3d12x) const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

pub(in crate::hle::d3d12x) fn parse_l0_spill_mode(env: Option<&str>) -> SmallTexL0SpillMode {
    match env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => {
            SmallTexL0SpillMode::PressureOrProactive
        }
        Some(v)
            if v == "2"
                || v.eq_ignore_ascii_case("proactive")
                || v.eq_ignore_ascii_case("always") =>
        {
            SmallTexL0SpillMode::AlwaysProactive
        }
        _ => SmallTexL0SpillMode::Off,
    }
}

#[cfg(test)]
fn parse_l0_spill_enabled(env: Option<&str>) -> bool {
    parse_l0_spill_mode(env).is_enabled()
}

#[cfg(test)]
thread_local! {
    static TEST_L0_SPILL_OVERRIDE: std::cell::Cell<Option<SmallTexL0SpillMode>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
struct TestL0SpillGuard {
    prev: Option<SmallTexL0SpillMode>,
}

#[cfg(test)]
impl Drop for TestL0SpillGuard {
    fn drop(&mut self) {
        TEST_L0_SPILL_OVERRIDE.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
fn set_test_l0_spill_enabled(enabled: bool) -> TestL0SpillGuard {
    let mode = if enabled {
        SmallTexL0SpillMode::PressureOrProactive
    } else {
        SmallTexL0SpillMode::Off
    };
    let prev = TEST_L0_SPILL_OVERRIDE.with(|c| c.replace(Some(mode)));
    TestL0SpillGuard { prev }
}

/// Active `UCL_SMALL_TEX_L0_SPILL` mode (opt-in default OFF).
fn l0_spill_mode() -> SmallTexL0SpillMode {
    #[cfg(test)]
    if let Some(ov) = TEST_L0_SPILL_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static MODE: std::sync::OnceLock<SmallTexL0SpillMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let env = std::env::var("UCL_SMALL_TEX_L0_SPILL").ok();
        let mode = parse_l0_spill_mode(env.as_deref());
        match mode {
            SmallTexL0SpillMode::Off => {}
            SmallTexL0SpillMode::PressureOrProactive => crate::xlog_info!(
                "D3D12.X: UCL_SMALL_TEX_L0_SPILL=1 - cold small textures spill into L0 heaps under local pressure or proactively within 1024 MiB of local budget on <= 6 GiB GPUs"
            ),
            SmallTexL0SpillMode::AlwaysProactive => crate::xlog_info!(
                "D3D12.X: UCL_SMALL_TEX_L0_SPILL=2 - cold small textures spill proactively into L0 heaps from startup when host/L0 guards hold"
            ),
        }
        mode
    })
}

/// Whether cold read-only small sampled textures may spill into `CUSTOM(L0)` heaps.
#[cfg(test)]
fn l0_spill_enabled() -> bool {
    l0_spill_mode().is_enabled()
}

/// Whether `UCL_SMALL_TEX_L0_SPILL=2` (`AlwaysProactive`) is active for startup proactive L0
/// spilling (used by `vram::deferred` for `prefer_committed` cold sampled textures).
pub(super) fn is_always_proactive_l0_spill() -> bool {
    l0_spill_mode() == SmallTexL0SpillMode::AlwaysProactive
}

fn cached_adapter_vram_bytes(dev: &ID3D12Device) -> Option<u64> {
    static VRAM_BYTES: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *VRAM_BYTES.get_or_init(|| {
        super::memory_report::active_device_dedicated_vram_bytes()
            .or_else(|| super::memory_report::local_vram_budget_for(Some(dev)))
    })
}

fn cached_local_segment() -> Option<super::memory_report::Segment> {
    static CACHE: Mutex<Option<(std::time::Instant, Option<super::memory_report::Segment>)>> =
        Mutex::new(None);
    let now = std::time::Instant::now();
    if let Ok(g) = CACHE.lock() {
        if let Some((at, seg)) = *g {
            if now.saturating_duration_since(at) < LOCAL_SEG_CACHE_TTL {
                return seg;
            }
        }
    }
    let fresh = super::memory_report::local_segment();
    if let Ok(mut g) = CACHE.lock() {
        *g = Some((now, fresh));
    }
    fresh
}

/// Pure eligibility check: only single-sample, non-buffer, read-only sampled textures (no RT/DS/UAV)
/// qualify for 4 KiB placement and cold L0 heap spilling.
fn is_cold_sampled_small_tex_desc(desc: &D3D12_RESOURCE_DESC) -> bool {
    let shut = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
        | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        && desc.Dimension != D3D12_RESOURCE_DIMENSION_UNKNOWN
        && (desc.Flags & shut).0 == 0
        && desc.SampleDesc.Count == 1
}

/// Pure trigger predicate deciding whether local VRAM pressure or proactive headroom policy asks
/// `small_tex::place` to spill cold small sampled textures into 4 MiB `CUSTOM(L0)` heaps:
/// - `Off`: always `false`.
/// - `AlwaysProactive` (`UCL_SMALL_TEX_L0_SPILL=2` / `proactive`): `true` immediately from startup.
/// - `PressureOrProactive` (`UCL_SMALL_TEX_L0_SPILL=1`): `true` when `local_pressure` is active,
///   OR on `<= 6 GiB` GPUs once `local_usage >= local_budget.saturating_sub(1024 MiB)`.
pub(in crate::hle::d3d12x) fn small_tex_l0_trigger_active(
    mode: SmallTexL0SpillMode,
    local_pressure: bool,
    adapter_vram_bytes: Option<u64>,
    local_segment: Option<super::memory_report::Segment>,
) -> bool {
    match mode {
        SmallTexL0SpillMode::Off => false,
        SmallTexL0SpillMode::AlwaysProactive => true,
        SmallTexL0SpillMode::PressureOrProactive => {
            if local_pressure {
                return true;
            }
            let Some(seg) = local_segment else {
                return false;
            };
            if seg.budget == 0 {
                return false;
            }
            let tight_gpu = adapter_vram_bytes
                .filter(|&b| b > 0)
                .unwrap_or(seg.budget)
                <= SMALL_TEX_TIGHT_VRAM_BYTES;
            tight_gpu && seg.usage >= seg.budget.saturating_sub(SMALL_TEX_PROACTIVE_L0_MARGIN_BYTES)
        }
    }
}

/// Pure policy deciding whether `small_tex::place` should prefer a 4 MiB `CUSTOM(L0)` non-local
/// heap over an `L1` local VRAM heap (exact discrete-GPU, soft-L0 cap, host-RAM/commit floors,
/// and combined OS residency ceiling are enforced via `vram::fallback_heap_properties`, plus the
/// strict `1024 MiB / 92%` host headroom gate `l0_host_headroom_ok`).
fn should_prefer_l0_heap(
    desc: &D3D12_RESOURCE_DESC,
    spill_enabled: bool,
    local_pressure: bool,
    l0_host_headroom_ok: bool,
    host_phys_low: bool,
    hard_total_pressure: bool,
    non_local_low: bool,
) -> bool {
    spill_enabled
        && is_cold_sampled_small_tex_desc(desc)
        && local_pressure
        && l0_host_headroom_ok
        && !host_phys_low
        && !hard_total_pressure
        && !non_local_low
}

/// Pure combined policy incorporating `SmallTexL0SpillMode`, proactive `<= 6 GiB` headroom
/// triggering, and all host-RAM / commit / residency guards.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) fn should_prefer_l0_heap_proactive(
    desc: &D3D12_RESOURCE_DESC,
    mode: SmallTexL0SpillMode,
    local_pressure: bool,
    adapter_vram_bytes: Option<u64>,
    local_segment: Option<super::memory_report::Segment>,
    l0_host_headroom_ok: bool,
    host_phys_low: bool,
    hard_total_pressure: bool,
    non_local_low: bool,
) -> bool {
    let triggered = small_tex_l0_trigger_active(mode, local_pressure, adapter_vram_bytes, local_segment);
    should_prefer_l0_heap(
        desc,
        mode.is_enabled(),
        triggered,
        l0_host_headroom_ok,
        host_phys_low,
        hard_total_pressure,
        non_local_low,
    )
}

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
    fn new_with_bytes(heap_bytes: u64) -> Self {
        let count = (heap_bytes / UNIT).max(1) as usize;
        Units { used: vec![false; count], used_units: 0, no_run: usize::MAX }
    }

    #[cfg(test)]
    fn new() -> Self {
        Self::new_with_bytes(HEAP_BYTES)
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

struct PoolHeap {
    heap: ID3D12Heap,
    units: Units,
    bytes: u64,
    is_l0: bool,
}

struct Pool {
    /// the device the heaps are of
    dev: usize,
    /// backing 2/4 MiB heaps by stable slot index (`None` when an empty heap has been detached for GPU retirement)
    heaps: Vec<Option<PoolHeap>>,
    free_slots: Vec<usize>,
    /// live texture → (heap, first unit, units)
    live: HashMap<usize, (usize, usize, usize)>,
    units_live: usize,
}

impl Pool {
    fn push_heap(&mut self, heap: ID3D12Heap, units: Units, bytes: u64, is_l0: bool) -> usize {
        let entry = PoolHeap { heap, units, bytes, is_l0 };
        if let Some(slot) = self.free_slots.pop() {
            debug_assert!(self.heaps[slot].is_none());
            self.heaps[slot] = Some(entry);
            slot
        } else {
            self.heaps.push(Some(entry));
            self.heaps.len() - 1
        }
    }

    fn take_in_tier(&mut self, n: usize, want_l0: bool) -> Option<(usize, usize, usize)> {
        if super::vram::compact_enabled() {
            // Pack fullest non-empty fitting heaps first so sparse/nearly-empty heaps drain cleanly
            // toward `used_units == 0` instead of being re-dirtied; use empty heaps only last.
            let mut partial: Vec<(usize, usize)> = Vec::new();
            let mut empty_slots: Vec<usize> = Vec::new();
            for (k, slot) in self.heaps.iter().enumerate() {
                let Some(ph) = slot else { continue };
                if ph.is_l0 != want_l0 || n >= ph.units.no_run || ph.units.used_units + n > ph.units.used.len() {
                    continue;
                }
                if ph.units.used_units > 0 {
                    partial.push((ph.units.used_units, k));
                } else {
                    empty_slots.push(k);
                }
            }
            partial.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (_, k) in partial.into_iter().chain(empty_slots.into_iter().map(|k| (0, k))) {
                let ph = self.heaps[k].as_mut().unwrap();
                if let Some(first) = ph.units.take(n) {
                    return Some((ph.heap.as_raw() as usize, k, first));
                }
            }
            None
        } else {
            self.heaps.iter_mut().enumerate().find_map(|(k, slot)| {
                let ph = slot.as_mut().filter(|ph| ph.is_l0 == want_l0)?;
                ph.units.take(n).map(|first| (ph.heap.as_raw() as usize, k, first))
            })
        }
    }

    #[cfg(test)]
    fn take(&mut self, n: usize) -> Option<(usize, usize, usize)> {
        self.take_in_tier(n, false)
    }
}

pub(super) struct ReclaimedSmallTexHeap {
    pub(super) heap: ID3D12Heap,
    pub(super) bytes: u64,
    pub(super) alloc_bytes: u64,
    pub(super) is_l0: bool,
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// Reserve `n` 4 KiB placement units on `dev`, preferring L0 heaps when `prefer_l0` is true.
/// Returns `(heap_raw, heap_index, first_unit, newly_installed_l0_heap_raw)`.
/// Never holds `POOL` across `make_heap`, `reclaim`, or dropping an unused candidate heap.
fn take_units_with_tier_and_bytes(
    dev: usize,
    n: usize,
    heap_bytes: u64,
    prefer_l0: bool,
    mut make_heap: impl FnMut(bool) -> Option<(ID3D12Heap, bool)>,
    reclaim: impl FnOnce(),
) -> Option<(usize, usize, usize, Option<usize>)> {
    let take_existing = |want_l0: bool| -> Option<Option<(usize, usize, usize)>> {
        let mut g = POOL.lock().unwrap();
        let pool = g.get_or_insert_with(|| Pool {
            dev,
            heaps: Vec::new(),
            free_slots: Vec::new(),
            live: HashMap::new(),
            units_live: 0,
        });
        (pool.dev == dev).then(|| pool.take_in_tier(n, want_l0))
    };
    if let Some((raw, idx, first)) = take_existing(prefer_l0)? {
        return Some((raw, idx, first, None));
    }
    let mut candidate = make_heap(prefer_l0);
    if candidate.is_none() && prefer_l0 {
        // L0 heap creation was withheld (e.g. L0 cap, host RAM floor, or UMA): reuse any existing
        // L1 heap with room at zero new VRAM cost before triggering reclaim or a new L1 heap.
        if let Some((raw, idx, first)) = take_existing(false)? {
            return Some((raw, idx, first, None));
        }
        candidate = make_heap(false);
    }
    if candidate.is_none() {
        reclaim();
        if let Some((raw, idx, first)) = take_existing(prefer_l0)? {
            return Some((raw, idx, first, None));
        }
        if prefer_l0 {
            if let Some((raw, idx, first)) = take_existing(false)? {
                return Some((raw, idx, first, None));
            }
        }
        candidate = make_heap(false);
    }

    // Another placement or release may have made room. The candidate is owned outside this
    // guard's scope so returning an existing placement or rejecting the device releases it unlocked.
    let (heap, is_l0) = candidate?;
    let mut g = POOL.lock().unwrap();
    let Some(pool) = g.as_mut().filter(|pool| pool.dev == dev) else {
        drop(g);
        drop(heap);
        return None;
    };
    if let Some((raw, idx, first)) = pool.take_in_tier(n, is_l0) {
        drop(g);
        drop(heap);
        return Some((raw, idx, first, None));
    }
    let raw = heap.as_raw() as usize;
    let mut units = Units::new_with_bytes(heap_bytes);
    let first = units.take(n)?;
    let heap_index = pool.push_heap(heap, units, heap_bytes, is_l0);
    let live_tier_heaps = pool
        .heaps
        .iter()
        .filter(|h| h.as_ref().is_some_and(|ph| ph.is_l0 == is_l0))
        .count();
    let heap_mb = heap_bytes >> 20;
    if live_tier_heaps <= 4 || live_tier_heaps.is_power_of_two() {
        if is_l0 {
            crate::xlog_info!(
                "D3D12.X: small textures: L0 heap {live_tier_heaps} of {heap_mb} MiB made (cold non-local spill under dedicated L0 quota)"
            );
        } else {
            let prio = if super::residency_priority::enabled() {
                "normal (UCL_RESIDENCY_PRIORITY)"
            } else {
                "default, no override (as for a committed texture)"
            };
            crate::xlog_info!(
                "D3D12.X: small textures: heap {live_tier_heaps} of {heap_mb} MiB made, residency priority: {prio}"
            );
        }
    }
    Some((raw, heap_index, first, is_l0.then_some(raw)))
}

#[cfg(test)]
fn take_units_with_tier(
    dev: usize,
    n: usize,
    prefer_l0: bool,
    make_heap: impl FnMut(bool) -> Option<(ID3D12Heap, bool)>,
    reclaim: impl FnOnce(),
) -> Option<(usize, usize, usize, Option<usize>)> {
    take_units_with_tier_and_bytes(dev, n, HEAP_BYTES, prefer_l0, make_heap, reclaim)
}

#[cfg(test)]
fn take_units(
    dev: usize,
    n: usize,
    mut make_heap: impl FnMut() -> Option<ID3D12Heap>,
    reclaim: impl FnOnce(),
) -> Option<(usize, usize, usize)> {
    take_units_with_tier(dev, n, false, |_| make_heap().map(|h| (h, false)), reclaim)
        .map(|(raw, idx, first, _)| (raw, idx, first))
}

/// The units `desc` takes on a 4 KiB placement, or None when the PC does not place it so.
pub(super) unsafe fn units_for(dev: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<usize> {
    if !is_cold_sampled_small_tex_desc(desc) {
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
    let adapter_vram = cached_adapter_vram_bytes(dev);
    let heap_bytes = heap_bytes_for_host(adapter_vram, crate::util::under_wine());
    let l1_hd = D3D12_HEAP_DESC {
        SizeInBytes: heap_bytes,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    };
    let spill_mode = l0_spill_mode();
    let spill_on = spill_mode.is_enabled();
    let local_pressure = super::vram::local_over_budget_active()
        || super::vram::local_pressure_active()
        || super::vram::hard_reclaim_active();
    let local_seg =
        if spill_mode == SmallTexL0SpillMode::PressureOrProactive && !local_pressure {
            cached_local_segment()
        } else {
            None
        };
    let l0_host_ok = spill_on
        && crate::ram_telemetry::l0_spill_host_headroom_ok_with_avail(
            super::vram::cached_host_avail_phys(),
        );
    let prefer_l0 = should_prefer_l0_heap_proactive(
        desc,
        spill_mode,
        local_pressure,
        adapter_vram,
        local_seg,
        l0_host_ok,
        super::vram::host_phys_low(),
        super::vram::hard_total_pressure_active(),
        super::vram::non_local_headroom_low(),
    );
    let try_make_l0_heap = || -> Option<ID3D12Heap> {
        let props = super::vram::small_tex_l0_heap_properties(dev, desc.Flags, heap_bytes)?;
        let l0_hd = D3D12_HEAP_DESC {
            SizeInBytes: heap_bytes,
            Properties: props,
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        dev.CreateHeap(&l0_hd, &mut heap).ok()?;
        let heap = heap?;
        super::residency_priority::set_heap(dev, &heap, super::residency_priority::ResidencyTier::Low);
        Some(heap)
    };
    // Reserve the units first. The heap stays in the pool while the resource is made unlocked.
    // Track budget refusal locally across `take_units_with_tier_and_bytes`'s reclaim retry so TLS is only
    // marked if placement actually falls through to `None` (never leaked onto a subsequent call
    // on success), and soft budget refusals route to the rate-limited reclaim path instead of full
    // OOM recovery.
    let budget_refused = std::cell::Cell::new(false);
    let l0_attempted = std::cell::Cell::new(false);
    let Some((heap_raw, heap_index, first, new_l0_heap_raw)) = take_units_with_tier_and_bytes(
        this as usize,
        n,
        heap_bytes,
        prefer_l0,
        |want_l0| {
            budget_refused.set(false);
            if want_l0 {
                l0_attempted.set(true);
                return try_make_l0_heap().map(|h| (h, true));
            }
            let budget_reservation = if super::vram::local_budget_all_default_enabled() {
                match super::vram::reserve_local_budget(dev, heap_bytes) {
                    Ok(res) => Some(res),
                    Err(_) => {
                        // Local budget refused a new L1 heap: spill to a compact L0 heap under
                        // the dedicated small_tex L0 quota when host RAM/commit floors allow rather
                        // than falling through to 64 KiB-per-texture committed allocations.
                        if spill_on
                            && !l0_attempted.replace(true)
                            && crate::ram_telemetry::l0_spill_host_headroom_ok_with_avail(
                                super::vram::cached_host_avail_phys(),
                            )
                            && !super::vram::host_phys_low()
                            && !super::vram::hard_total_pressure_active()
                            && !super::vram::non_local_headroom_low()
                        {
                            if let Some(l0_heap) = try_make_l0_heap() {
                                return Some((l0_heap, true));
                            }
                        }
                        budget_refused.set(true);
                        return None;
                    }
                }
            } else {
                None
            };
            let mut heap: Option<ID3D12Heap> = None;
            dev.CreateHeap(&l1_hd, &mut heap).ok()?;
            let heap = heap?;
            if let Some(res) = budget_reservation {
                res.commit(heap_bytes);
            }
            super::residency_priority::set_heap(dev, &heap, super::residency_priority::ResidencyTier::Normal);
            Some((heap, false))
        },
        || {
            l0_attempted.set(false);
            if budget_refused.get() {
                let _ = super::vram::reclaim_for_soft_budget_refusal_for(this, heap_bytes);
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
    // Account newly installed small_tex L0 heap under its dedicated quota strictly outside `POOL`
    // lock (preserves lock ordering and avoids cannibalizing `deferred`'s soft-L0 cap).
    if let Some(l0_raw) = new_l0_heap_raw {
        crate::ram_telemetry::note_l0_spill_bytes(heap_bytes);
        super::vram::track_small_tex_l0_resource(l0_raw, heap_bytes);
    }
    let hr = super::real::dev_create_placed_resource(this, heap_raw, first * UNIT as usize, &small as *const _ as usize, state as usize, clear as usize, riid, ppv);
    let mut g = POOL.lock().unwrap();
    let pool = g.as_mut().unwrap();
    if hr < 0 || (*ppv).is_null() {
        if let Some(ph) = pool.heaps[heap_index].as_mut() {
            ph.units.give(first, n);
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
        let live_l1 = pool.heaps.iter().filter(|h| h.as_ref().is_some_and(|ph| !ph.is_l0)).count();
        let live_l0 = pool.heaps.iter().filter(|h| h.as_ref().is_some_and(|ph| ph.is_l0)).count();
        crate::xlog_info!(
            "D3D12.X: {k} small textures on 4 KiB placements so far; {} live in {} KiB of {live_l1} L1 + {live_l0} L0 heaps ({} MiB each; committed: at least {} KiB)",
            pool.live.len(),
            pool.units_live * UNIT as usize >> 10,
            heap_bytes >> 20,
            pool.live.len() * 64
        );
    }
    Some(hr)
}

/// Total local video-memory (L1) bytes of small-texture heaps currently allocated for `device`.
pub(super) fn heap_bytes_for(device: usize) -> u64 {
    if !enabled() || device == 0 {
        return 0;
    }
    POOL.lock().unwrap().as_ref().map_or(0, |pool| {
        if pool.dev == device {
            pool.heaps
                .iter()
                .filter_map(|h| h.as_ref().filter(|ph| !ph.is_l0).map(|ph| ph.bytes))
                .fold(0u64, u64::saturating_add)
        } else {
            0
        }
    })
}

/// Total non-local (`CUSTOM(L0)`) bytes of small-texture spill heaps currently allocated for `device`.
#[cfg(test)]
fn l0_heap_bytes_for(device: usize) -> u64 {
    if !enabled() || device == 0 {
        return 0;
    }
    POOL.lock().unwrap().as_ref().map_or(0, |pool| {
        if pool.dev == device {
            pool.heaps
                .iter()
                .filter_map(|h| h.as_ref().filter(|ph| ph.is_l0).map(|ph| ph.bytes))
                .fold(0u64, u64::saturating_add)
        } else {
            0
        }
    })
}

/// Detach completely empty (`used_units == 0`) small-texture heaps above `keep_spare` for
/// multi-queue GPU retirement via `vram::retirement`. Empty L0 spill heaps are always detached
/// first (never consuming `keep_spare` local spare slots) and untracked from the dedicated
/// `small_tex` L0 quota strictly outside `POOL`. Safe against concurrent `small_tex::place` because
/// `take_units_with_tier_and_bytes` reserves `used_units += n` under `POOL` before releasing it.
pub(super) fn reclaim_empty_heaps(dev_key: usize, keep_spare: usize) -> Vec<ReclaimedSmallTexHeap> {
    if !enabled() || !super::vram::compact_enabled() || dev_key == 0 {
        return Vec::new();
    }
    let (reclaimed, untracked_l0) = {
        let mut g = POOL.lock().unwrap();
        let Some(pool) = g.as_mut().filter(|p| p.dev == dev_key) else {
            return Vec::new();
        };
        let mut kept_l1 = 0usize;
        let mut reclaimed = Vec::new();
        let mut untracked_l0 = Vec::new();
        for k in 0..pool.heaps.len() {
            let Some((is_empty, is_l0)) = pool.heaps[k].as_ref().map(|ph| (ph.units.is_empty(), ph.is_l0)) else {
                continue;
            };
            if !is_empty {
                continue;
            }
            if !is_l0 {
                if kept_l1 < keep_spare {
                    kept_l1 += 1;
                    continue;
                }
            }
            if let Some(ph) = pool.heaps[k].take() {
                pool.free_slots.push(k);
                if ph.is_l0 {
                    untracked_l0.push(ph.heap.as_raw() as usize);
                }
                reclaimed.push(ReclaimedSmallTexHeap {
                    heap: ph.heap,
                    bytes: if ph.is_l0 { 0 } else { ph.bytes },
                    alloc_bytes: ph.bytes,
                    is_l0: ph.is_l0,
                });
            }
        }
        (reclaimed, untracked_l0)
    };
    for raw in untracked_l0 {
        super::vram::untrack_small_tex_l0_resource(raw);
    }
    reclaimed
}

/// Restore detached empty small-texture heaps back into `POOL` if GPU retirement signaling failed.
pub(super) fn restore_heaps(dev_key: usize, heaps: Vec<ReclaimedSmallTexHeap>) {
    if heaps.is_empty() || dev_key == 0 {
        return;
    }
    let mut leftover = Vec::new();
    let mut restored_l0 = Vec::new();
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
                let raw = item.heap.as_raw() as usize;
                let is_l0 = item.is_l0;
                let alloc_bytes = item.alloc_bytes;
                let _ = pool.push_heap(item.heap, Units::new_with_bytes(alloc_bytes), alloc_bytes, is_l0);
                if is_l0 {
                    restored_l0.push((raw, alloc_bytes));
                }
            }
        } else {
            leftover = heaps;
        }
    }
    for (raw, alloc_bytes) in restored_l0 {
        super::vram::track_small_tex_l0_resource(raw, alloc_bytes);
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
            if let Some(ph) = pool.heaps[k].as_mut() {
                ph.units.give(first, n);
            }
            pool.units_live -= n;
        }
    }
}

#[cfg(test)]
mod tests;

//! Opt-in 4-tier WDDM residency priority assignment (`UCL_RESIDENCY_PRIORITY=1`, default `0`).
//!
//! Under video-memory pressure WDDM's VidMm evicts allocations by `ID3D12Device1::SetResidencyPriority`
//! tier. Leaving every UCL heap at default priority lets Windows demote hot render targets, depth
//! twins, and UMA shader windows alongside cold streamed tiles. When enabled, this module tags
//! newly created D3D12 heaps and committed resources into four explicit tiers:
//!
//! - [`ResidencyTier::Maximum`] (`D3D12_RESIDENCY_PRIORITY_MAXIMUM`): explicit
//!   `UCL_UMA_UPLOAD_PRIORITY=1` BAR/`GPU_UPLOAD` UMA segments (preserved intact even when
//!   `UCL_RESIDENCY_PRIORITY=0`).
//! - [`ResidencyTier::High`] (`D3D12_RESIDENCY_PRIORITY_HIGH`): `vram` RT/DS/UAV page pools and
//!   arenas, `depth_uav` depth/stencil twins, and hot UMA driver/shadow heaps.
//! - [`ResidencyTier::Normal`] (`D3D12_RESIDENCY_PRIORITY_NORMAL`): `small_tex` 4 MiB pools and
//!   general committed placed textures.
//! - [`ResidencyTier::Low`] (`D3D12_RESIDENCY_PRIORITY_LOW`): cold/streamed `sparse` 4 MiB tile
//!   pools and evictable sampled-only `vram` level-page pools.
//!
//! # Lock discipline
//! `SetResidencyPriority` MUST ALWAYS be invoked strictly outside every UCL subsystem mutex
//! (`vram::PAGES`, `vram::ARENAS`, `sparse::STATE`, `small_tex::POOL`, `local_budget::TRACKER`,
//! `depth_uav::Cell::inner`, etc.). Callers that allocate heaps under a subsystem lock queue
//! cloned `ID3D12Heap` handles and flush them immediately after dropping the lock.

#[cfg(test)]
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12Device1, ID3D12Heap, ID3D12Pageable, ID3D12Resource,
    D3D12_RESIDENCY_PRIORITY, D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESIDENCY_PRIORITY_LOW,
    D3D12_RESIDENCY_PRIORITY_MAXIMUM, D3D12_RESIDENCY_PRIORITY_NORMAL,
};

/// Four-tier WDDM residency priority classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum ResidencyTier {
    /// Highest WDDM tier (`D3D12_RESIDENCY_PRIORITY_MAXIMUM`).
    Maximum,
    /// Frame-critical render targets, depth/stencil arenas and twins, and hot UMA heaps.
    High,
    /// Small-texture suballocator pools and general committed placed textures.
    Normal,
    /// Cold/streamed sparse tile pools and evictable sampled-only page pools.
    Low,
}

impl ResidencyTier {
    /// Convert this tier into the corresponding D3D12 WDDM residency priority value.
    #[inline]
    pub(in crate::hle::d3d12x) const fn to_d3d12(self) -> D3D12_RESIDENCY_PRIORITY {
        match self {
            Self::Maximum => D3D12_RESIDENCY_PRIORITY_MAXIMUM,
            Self::High => D3D12_RESIDENCY_PRIORITY_HIGH,
            Self::Normal => D3D12_RESIDENCY_PRIORITY_NORMAL,
            Self::Low => D3D12_RESIDENCY_PRIORITY_LOW,
        }
    }
}

/// Lock-free telemetry snapshot of residency priority assignments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct Stats {
    pub(in crate::hle::d3d12x) maximum: u64,
    pub(in crate::hle::d3d12x) high: u64,
    pub(in crate::hle::d3d12x) normal: u64,
    pub(in crate::hle::d3d12x) low: u64,
    pub(in crate::hle::d3d12x) errors: u64,
}

impl Stats {
    pub(in crate::hle::d3d12x) const fn total(self) -> u64 {
        self.maximum
            .saturating_add(self.high)
            .saturating_add(self.normal)
            .saturating_add(self.low)
            .saturating_add(self.errors)
    }
}

static MAX_COUNT: AtomicU64 = AtomicU64::new(0);
static HIGH_COUNT: AtomicU64 = AtomicU64::new(0);
static NORMAL_COUNT: AtomicU64 = AtomicU64::new(0);
static LOW_COUNT: AtomicU64 = AtomicU64::new(0);
static ERROR_COUNT: AtomicU64 = AtomicU64::new(0);
static LOGGED_ERROR: AtomicBool = AtomicBool::new(false);

fn parse_enabled(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
thread_local! {
    /// Scoped per-thread override so parallel unit tests never toggle residency priority calls on
    /// unrelated test threads.
    static TEST_THREAD_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether `UCL_RESIDENCY_PRIORITY=1` is enabled (default `false` for clean A/B comparison).
#[inline]
pub(in crate::hle::d3d12x) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_THREAD_OVERRIDE.with(Cell::get) {
        return v;
    }
    static ENV: OnceLock<bool> = OnceLock::new();
    *ENV.get_or_init(|| {
        let on = parse_enabled(std::env::var("UCL_RESIDENCY_PRIORITY").ok().as_deref());
        if on {
            crate::xlog_info!(
                "D3D12.X: UCL_RESIDENCY_PRIORITY=1 - assigning tiered WDDM residency priorities (high: RT/DS pools, arenas, depth twins, UMA heaps; normal: small_tex and general committed textures; low: sparse tile pools and evictable sampled page pools)"
            );
        }
        on
    })
}

fn log_error_once(err: &windows::core::Error) {
    if !LOGGED_ERROR.swap(true, Ordering::Relaxed) {
        crate::xlog_warn!(
            "D3D12.X: UCL_RESIDENCY_PRIORITY: ID3D12Device1::SetResidencyPriority unavailable or failed ({err}); continuing without failing allocations"
        );
    }
}

fn record_result(tier: ResidencyTier, result: windows::core::Result<()>) -> bool {
    match result {
        Ok(()) => {
            match tier {
                ResidencyTier::Maximum => MAX_COUNT.fetch_add(1, Ordering::Relaxed),
                ResidencyTier::High => HIGH_COUNT.fetch_add(1, Ordering::Relaxed),
                ResidencyTier::Normal => NORMAL_COUNT.fetch_add(1, Ordering::Relaxed),
                ResidencyTier::Low => LOW_COUNT.fetch_add(1, Ordering::Relaxed),
            };
            true
        }
        Err(e) => {
            ERROR_COUNT.fetch_add(1, Ordering::Relaxed);
            log_error_once(&e);
            false
        }
    }
}

fn apply_with(
    tier: ResidencyTier,
    call: impl FnOnce(D3D12_RESIDENCY_PRIORITY) -> windows::core::Result<()>,
) -> bool {
    if !enabled() {
        return false;
    }
    record_result(tier, call(tier.to_d3d12()))
}

/// Assign WDDM residency priority `tier` to `heap` when `UCL_RESIDENCY_PRIORITY=1`.
///
/// Must be called strictly outside any UCL subsystem mutex. Errors (including adapters without
/// `ID3D12Device1`) are logged once and never fail allocation.
pub(in crate::hle::d3d12x) unsafe fn set_heap(
    dev: &ID3D12Device,
    heap: &ID3D12Heap,
    tier: ResidencyTier,
) {
    let _ = apply_with(tier, |prio| {
        let dev1: ID3D12Device1 = dev.cast()?;
        let obj: ID3D12Pageable = heap.cast()?;
        dev1.SetResidencyPriority(1, &Some(obj), &prio)
    });
}

/// Assign WDDM residency priority `tier` to committed resource `res` when
/// `UCL_RESIDENCY_PRIORITY=1`. Never pass placed or reserved resources (tag their backing
/// `ID3D12Heap` instead).
///
/// Must be called strictly outside any UCL subsystem mutex.
pub(in crate::hle::d3d12x) unsafe fn set_resource(
    dev: &ID3D12Device,
    res: &ID3D12Resource,
    tier: ResidencyTier,
) {
    let _ = apply_with(tier, |prio| {
        let dev1: ID3D12Device1 = dev.cast()?;
        let obj: ID3D12Pageable = res.cast()?;
        dev1.SetResidencyPriority(1, &Some(obj), &prio)
    });
}

/// Assign queued `(heap, tier)` priorities in a single unlocked pass after dropping a subsystem
/// lock (`vram::PAGES`, etc.).
pub(in crate::hle::d3d12x) unsafe fn apply_heaps(
    dev: &ID3D12Device,
    heaps: &[(ID3D12Heap, ResidencyTier)],
) {
    if heaps.is_empty() || !enabled() {
        return;
    }
    let dev1 = match dev.cast::<ID3D12Device1>() {
        Ok(d) => d,
        Err(e) => {
            ERROR_COUNT.fetch_add(heaps.len() as u64, Ordering::Relaxed);
            log_error_once(&e);
            return;
        }
    };
    for (heap, tier) in heaps {
        let prio = tier.to_d3d12();
        let res = heap
            .cast::<ID3D12Pageable>()
            .and_then(|obj| dev1.SetResidencyPriority(1, &Some(obj), &prio));
        let _ = record_result(*tier, res);
    }
}

/// Current cumulative lock-free counter snapshot.
pub(in crate::hle::d3d12x) fn stats() -> Stats {
    Stats {
        maximum: MAX_COUNT.load(Ordering::Relaxed),
        high: HIGH_COUNT.load(Ordering::Relaxed),
        normal: NORMAL_COUNT.load(Ordering::Relaxed),
        low: LOW_COUNT.load(Ordering::Relaxed),
        errors: ERROR_COUNT.load(Ordering::Relaxed),
    }
}

/// Periodic status line while `UCL_RESIDENCY_PRIORITY=1` is active and at least one call ran.
/// Returns `None` when disabled or idle.
pub(crate) fn status_line() -> Option<String> {
    if !enabled() {
        return None;
    }
    let s = stats();
    if s.total() == 0 {
        return None;
    }
    if s.maximum > 0 {
        Some(format!(
            "residency priority: max {}, high {}, normal {}, low {}, errors {}",
            s.maximum, s.high, s.normal, s.low, s.errors,
        ))
    } else {
        Some(format!(
            "residency priority: high {}, normal {}, low {}, errors {}",
            s.high, s.normal, s.low, s.errors,
        ))
    }
}

#[cfg(test)]
pub(crate) struct ThreadEnableGuard(Option<bool>);

#[cfg(test)]
impl ThreadEnableGuard {
    pub(crate) fn enable() -> Self {
        Self(TEST_THREAD_OVERRIDE.with(|c| c.replace(Some(true))))
    }

    pub(crate) fn disable() -> Self {
        Self(TEST_THREAD_OVERRIDE.with(|c| c.replace(Some(false))))
    }
}

#[cfg(test)]
impl Drop for ThreadEnableGuard {
    fn drop(&mut self) {
        TEST_THREAD_OVERRIDE.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-misc")]
    use super::*;
    use std::sync::Mutex;

    fn test_stats_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn parse_enabled_defaults_off_and_accepts_only_one() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("false")));
        assert!(!parse_enabled(Some("true")));
        assert!(!parse_enabled(Some("2")));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some(" 1 \t")));
    }

    #[test]
    fn tier_maps_to_expected_d3d12_priorities_in_strict_order() {
        assert_eq!(ResidencyTier::Maximum.to_d3d12(), D3D12_RESIDENCY_PRIORITY_MAXIMUM);
        assert_eq!(ResidencyTier::High.to_d3d12(), D3D12_RESIDENCY_PRIORITY_HIGH);
        assert_eq!(ResidencyTier::Normal.to_d3d12(), D3D12_RESIDENCY_PRIORITY_NORMAL);
        assert_eq!(ResidencyTier::Low.to_d3d12(), D3D12_RESIDENCY_PRIORITY_LOW);
        assert!((ResidencyTier::Maximum.to_d3d12().0 as u32) > (ResidencyTier::High.to_d3d12().0 as u32));
        assert!((ResidencyTier::High.to_d3d12().0 as u32) > (ResidencyTier::Normal.to_d3d12().0 as u32));
        assert!((ResidencyTier::Normal.to_d3d12().0 as u32) > (ResidencyTier::Low.to_d3d12().0 as u32));
    }

    #[test]
    fn disabled_switch_skips_callback_and_leaves_counters_unchanged() {
        let _lock = test_stats_lock();
        let _off = ThreadEnableGuard::disable();
        assert!(!enabled());
        let before = stats();
        let mut called = 0u32;
        for tier in [ResidencyTier::Maximum, ResidencyTier::High, ResidencyTier::Normal, ResidencyTier::Low] {
            let applied = apply_with(tier, |_| {
                called += 1;
                Ok(())
            });
            assert!(!applied);
        }
        assert_eq!(called, 0, "disabled switch must perform zero SetResidencyPriority calls");
        assert_eq!(stats(), before);
        assert_eq!(status_line(), None);
    }

    #[test]
    fn enabled_switch_tracks_per_tier_success_and_graceful_errors() {
        let _lock = test_stats_lock();
        let _on = ThreadEnableGuard::enable();
        assert!(enabled());
        let before = stats();

        let mut seen = Vec::new();
        assert!(apply_with(ResidencyTier::High, |p| {
            seen.push(p);
            Ok(())
        }));
        assert!(apply_with(ResidencyTier::Normal, |p| {
            seen.push(p);
            Ok(())
        }));
        assert!(apply_with(ResidencyTier::Low, |p| {
            seen.push(p);
            Ok(())
        }));
        assert!(apply_with(ResidencyTier::Low, |p| {
            seen.push(p);
            Ok(())
        }));
        assert!(apply_with(ResidencyTier::Maximum, |p| {
            seen.push(p);
            Ok(())
        }));
        assert!(!apply_with(ResidencyTier::High, |p| {
            seen.push(p);
            Err(windows::core::Error::from(windows::Win32::Foundation::E_NOTIMPL))
        }));
        assert!(!apply_with(ResidencyTier::Low, |p| {
            seen.push(p);
            Err(windows::core::Error::from(windows::Win32::Foundation::E_NOINTERFACE))
        }));

        assert_eq!(
            seen,
            vec![
                D3D12_RESIDENCY_PRIORITY_HIGH,
                D3D12_RESIDENCY_PRIORITY_NORMAL,
                D3D12_RESIDENCY_PRIORITY_LOW,
                D3D12_RESIDENCY_PRIORITY_LOW,
                D3D12_RESIDENCY_PRIORITY_MAXIMUM,
                D3D12_RESIDENCY_PRIORITY_HIGH,
                D3D12_RESIDENCY_PRIORITY_LOW,
            ]
        );
        let after = stats();
        assert_eq!(after.maximum - before.maximum, 1);
        assert_eq!(after.high - before.high, 1);
        assert_eq!(after.normal - before.normal, 1);
        assert_eq!(after.low - before.low, 2);
        assert_eq!(after.errors - before.errors, 2);

        let line = status_line().expect("status line active when enabled with nonzero counts");
        assert!(line.starts_with("residency priority:"), "got: {line}");
        assert!(line.contains("high "), "got: {line}");
        assert!(line.contains("normal "), "got: {line}");
        assert!(line.contains("low "), "got: {line}");
        assert!(line.contains("errors "), "got: {line}");
    }

    #[test]
    fn thread_enable_guard_is_thread_isolated_and_restores_nested_state() {
        let _off = ThreadEnableGuard::disable();
        assert!(!enabled());
        {
            let _on = ThreadEnableGuard::enable();
            assert!(enabled());
            let other_thread_enabled = std::thread::spawn(|| {
                let _explicit_off = ThreadEnableGuard::disable();
                enabled()
            })
            .join()
            .unwrap();
            assert!(!other_thread_enabled);
            assert!(enabled());
        }
        assert!(!enabled(), "dropping inner ThreadEnableGuard must restore outer state");
    }

    #[test]
    fn set_heap_and_resource_on_real_or_warp_device_never_fail_allocation() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

        let Ok(dev) = crate::gpu::agility::create_device(
            None,
            windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
        ) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let _lock = test_stats_lock();
        let _on = ThreadEnableGuard::enable();
        let before = stats();

        unsafe {
            let heap_desc = D3D12_HEAP_DESC {
                SizeInBytes: 64 << 10,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_NONE,
            };
            let mut heap: Option<ID3D12Heap> = None;
            dev.CreateHeap(&heap_desc, &mut heap).expect("CreateHeap");
            let heap = heap.expect("heap");
            set_heap(&dev, &heap, ResidencyTier::High);
            apply_heaps(&dev, &[(heap.clone(), ResidencyTier::Low)]);

            let buf_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: 64 << 10,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
            };
            let mut res: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut res,
            )
            .expect("CreateCommittedResource");
            let res = res.expect("committed resource");
            set_resource(&dev, &res, ResidencyTier::Normal);
        }

        let after = stats();
        assert_eq!(
            after.total() - before.total(),
            3,
            "3 priority assignments must each record either success or graceful error"
        );
    }

    #[test]
    fn status_line_is_none_when_enabled_with_zero_counts() {
        let _lock = test_stats_lock();
        struct RestoreCounters([u64; 5]);
        impl Drop for RestoreCounters {
            fn drop(&mut self) {
                MAX_COUNT.store(self.0[0], Ordering::Relaxed);
                HIGH_COUNT.store(self.0[1], Ordering::Relaxed);
                NORMAL_COUNT.store(self.0[2], Ordering::Relaxed);
                LOW_COUNT.store(self.0[3], Ordering::Relaxed);
                ERROR_COUNT.store(self.0[4], Ordering::Relaxed);
            }
        }
        let _restore = RestoreCounters([
            MAX_COUNT.swap(0, Ordering::Relaxed),
            HIGH_COUNT.swap(0, Ordering::Relaxed),
            NORMAL_COUNT.swap(0, Ordering::Relaxed),
            LOW_COUNT.swap(0, Ordering::Relaxed),
            ERROR_COUNT.swap(0, Ordering::Relaxed),
        ]);
        let _on = ThreadEnableGuard::enable();
        assert_eq!(stats().total(), 0);
        assert_eq!(status_line(), None, "status_line must stay silent when total count is 0");
    }
}

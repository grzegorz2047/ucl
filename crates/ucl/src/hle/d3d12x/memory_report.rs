//! Process and adapter memory against their budgets, split into UCL-owned parts (#2697).

/// Parse `UCL_ACTIVITY`: absent, empty, or explicit off values (`0`, `off`, `false`, `no`)
/// disable activity diagnostics; any other non-empty value (such as `1`) enables them.
pub fn parse_activity_env(val: Option<&str>) -> bool {
    match val.map(str::trim) {
        None | Some("") => false,
        Some(v) => !matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"),
    }
}

pub fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| parse_activity_env(std::env::var("UCL_ACTIVITY").ok().as_deref()))
}

static TILE_TELEMETRY_CONFIG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Enable or disable tile telemetry from config (`ucl.toml` `tile_telemetry = true`), independent
/// of when `tile_telemetry_enabled()` is first queried.
pub fn set_tile_telemetry(enabled: bool) {
    TILE_TELEMETRY_CONFIG.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// Heavy per-operation sparse GPU-write and lazy-texture touch telemetry (`UCL_TILE_TELEMETRY=1`
/// or `ucl.toml` `tile_telemetry = true`). Kept separate from `UCL_ACTIVITY=1` so normal
/// diagnostic runs avoid extra per-barrier/view locks.
pub fn tile_telemetry_enabled() -> bool {
    if TILE_TELEMETRY_CONFIG.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    static ENV_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENV_ENABLED.get_or_init(|| std::env::var("UCL_TILE_TELEMETRY").is_ok_and(|v| v.trim() == "1"))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Video,
    NonLocal,
    Commit,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub owner: &'static str,
    pub kind: Kind,
    pub bytes: u64,
    pub count: Option<u64>,
}

impl Part {
    pub const fn new(owner: &'static str, kind: Kind, bytes: u64) -> Self {
        Self { owner, kind, bytes, count: None }
    }

    pub const fn counted(owner: &'static str, kind: Kind, bytes: u64, count: u64) -> Self {
        Self { owner, kind, bytes, count: Some(count) }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Segment {
    pub usage: u64,
    pub budget: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub commit: Option<u64>,
    pub local: Option<Segment>,
    pub non_local: Option<Segment>,
    pub parts: Vec<Part>,
    pub aside_allocators: Option<usize>,
    pub live_psos: Option<(usize, u64)>,
    /// Resident bytes owned by live view-by-address textures (sub-figure of existing video owners;
    /// deliberately kept out of `parts` so it is never double-counted in `counted()` / `other()`).
    pub view_at_textures: Option<u64>,
}

/// Which DXGI segment receives `UPLOAD`/`READBACK`/`CUSTOM` allocations and L0 spill rows.
/// On zero-budget UMA adapters (e.g. PS5 `non_local = 0/0`), `vkd3d-proton` reports all heaps in
/// `local.usage`, so charging staging/L0 rows to `Kind::Video` prevents negative `non-local other`
/// and hides them out of `Video other`.
pub(crate) fn staging_kind_for(non_local: Option<Segment>) -> Kind {
    if non_local.is_some_and(|s| s.budget == 0 && s.usage == 0) {
        Kind::Video
    } else {
        Kind::NonLocal
    }
}

impl Snapshot {
    pub fn counted(&self, kind: Kind) -> u64 {
        self.parts.iter().filter(|p| p.kind == kind).fold(0, |bytes, p| bytes.saturating_add(p.bytes))
    }

    /// A negative remainder exposes aliasing, a stale sample, or a part charged to the wrong side.
    pub fn other(&self, kind: Kind) -> Option<i64> {
        let total = match kind {
            Kind::Video => self.local?.usage,
            Kind::NonLocal => self.non_local?.usage,
            Kind::Commit => self.commit?,
        };
        let difference = i128::from(total) - i128::from(self.counted(kind));
        Some(difference.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64)
    }

    pub fn line(&self) -> String {
        let mb = |b: u64| b >> 20;
        let smb = |b: i64| b / (1 << 20);
        let parts = |kind: Kind| {
            let mut out: Vec<String> = self.parts.iter().filter(|p| p.kind == kind)
                .map(|p| match p.count {
                    Some(n) => format!("{} {} [n={n}]", p.owner, mb(p.bytes)),
                    None => format!("{} {}", p.owner, mb(p.bytes)),
                }).collect();
            if let Some(other) = self.other(kind) {
                out.push(format!("other (driver + unnamed) {}", smb(other)));
            }
            out.join(", ")
        };
        let segment = |name: &str, value: Option<Segment>, kind: Kind| match value {
            Some(s) => format!("{name} {} of a {} budget ({})", mb(s.usage), mb(s.budget), parts(kind)),
            None => format!("{name} unknown ({})", parts(kind)),
        };
        let commit = match self.commit {
            Some(bytes) => format!("commit {} ({})", mb(bytes), parts(Kind::Commit)),
            None => format!("commit unknown ({})", parts(Kind::Commit)),
        };
        let aside = match self.aside_allocators {
            Some(n) => format!("; put-aside PC allocators {n}"),
            None => String::new(),
        };
        let psos = match self.live_psos {
            Some((n, dxil_bytes)) => format!("; live PSOs {n} ({} MB DXIL)", mb(dxil_bytes)),
            None => String::new(),
        };
        let view_at = match self.view_at_textures {
            Some(bytes) => format!("; view-at textures {}", mb(bytes)),
            None => String::new(),
        };
        format!("memory by owner (MB): {commit}; {}; {}{aside}{psos}{view_at}",
            segment("video memory", self.local, Kind::Video),
            segment("non-local", self.non_local, Kind::NonLocal))
    }
}

/// Snapshot of this process's private commit, resident working set, and cumulative page faults
/// from a single `K32GetProcessMemoryInfo` call.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ProcessMemoryInfo {
    pub private_bytes: u64,
    pub working_set_bytes: u64,
    pub page_fault_count: u64,
}

pub fn process_memory_info() -> Option<ProcessMemoryInfo> {
    unsafe {
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
        let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        c.cb = std::mem::size_of_val(&c) as u32;
        (K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut c as *mut _ as *mut _, c.cb) != 0)
            .then(|| ProcessMemoryInfo {
                private_bytes: u64::try_from(c.PrivateUsage).unwrap_or(u64::MAX),
                working_set_bytes: u64::try_from(c.WorkingSetSize).unwrap_or(u64::MAX),
                page_fault_count: u64::from(c.PageFaultCount),
            })
    }
}

pub(super) fn process_commit() -> Option<u64> {
    process_memory_info().map(|m| m.private_bytes).filter(|&b| b > 0)
}

pub(super) fn video_memory(raw: *mut std::ffi::c_void) -> (Option<Segment>, Option<Segment>) {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::ID3D12Device;
    use windows::Win32::Graphics::Dxgi::*;
    let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw) }) else { return (None, None) };
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else { return (None, None) };
        let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter3>(dev.GetAdapterLuid()) else { return (None, None) };
        let query = |group| {
            let mut i = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            adapter.QueryVideoMemoryInfo(0, group, &mut i).ok()
                .map(|_| Segment { usage: i.CurrentUsage, budget: i.Budget })
        };
        (query(DXGI_MEMORY_SEGMENT_GROUP_LOCAL), query(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL))
    }
}

/// Adapter-local usage for the pressure sampler, without collecting owner diagnostics.
pub fn local_segment() -> Option<Segment> {
    video_memory(super::real::device_raw()).0
}

/// Adapter local and non-local segments for residency budget telemetry, without collecting owner
/// diagnostics.
pub fn video_segments() -> (Option<Segment>, Option<Segment>) {
    video_memory(super::real::device_raw())
}

/// Live DXGI local video-memory budget (bytes) for `dev` (or the active UCL device / first
/// non-software hardware adapter when `dev` is `None`), falling back to `DedicatedVideoMemory`
/// if `QueryVideoMemoryInfo` returns 0 or fails. Returns `None` on software/WARP-only systems
/// or if DXGI cannot report a positive value.
pub(in crate::hle::d3d12x) fn local_vram_budget_for(
    dev: Option<&windows::Win32::Graphics::Direct3D12::ID3D12Device>,
) -> Option<u64> {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::ID3D12Device;
    use windows::Win32::Graphics::Dxgi::*;
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
        let adapter: IDXGIAdapter3 = if let Some(d) = dev {
            factory.EnumAdapterByLuid(d.GetAdapterLuid()).ok()?
        } else {
            let raw = super::real::device_raw();
            if let Some(d) = ID3D12Device::from_raw_borrowed(&raw) {
                factory.EnumAdapterByLuid(d.GetAdapterLuid()).ok()?
            } else {
                let mut found = None;
                let mut idx = 0u32;
                while let Ok(a) = factory.EnumAdapters1(idx) {
                    idx += 1;
                    if let Ok(desc) = a.GetDesc1() {
                        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0
                            && desc.DedicatedVideoMemory > 0
                        {
                            found = a.cast::<IDXGIAdapter3>().ok();
                            break;
                        }
                    }
                }
                found?
            }
        };
        if let Ok(desc) = adapter.GetDesc1() {
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                return None;
            }
        }
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        if adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info).is_ok()
            && info.Budget > 0
        {
            return Some(info.Budget);
        }
        let desc = adapter.GetDesc1().ok()?;
        (desc.DedicatedVideoMemory > 0).then_some(desc.DedicatedVideoMemory as u64)
    }
}

/// Dedicated video memory (bytes) of the active UCL D3D12 device's hardware adapter.
///
/// Unlike [`local_vram_budget_for`], returns `None` immediately (without allocating a DXGI factory)
/// when no D3D12 device has been adopted yet—avoiding inspecting an arbitrary `EnumAdapters1(0)`
/// iGPU before device creation—and queries static `DedicatedVideoMemory` rather than dynamic
/// OS `QueryVideoMemoryInfo().Budget` so transient OS pressure cannot latch a tight-VRAM policy on
/// an 8+ GB GPU.
pub(in crate::hle::d3d12x) fn active_device_dedicated_vram_bytes() -> Option<u64> {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::ID3D12Device;
    use windows::Win32::Graphics::Dxgi::*;
    let raw = super::real::device_raw();
    let dev = unsafe { ID3D12Device::from_raw_borrowed(&raw) }?;
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
        let adapter: IDXGIAdapter3 = factory.EnumAdapterByLuid(dev.GetAdapterLuid()).ok()?;
        let desc = adapter.GetDesc1().ok()?;
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 || desc.DedicatedVideoMemory == 0 {
            return None;
        }
        Some(desc.DedicatedVideoMemory as u64)
    }
}

/// The commit Windows charges for the process's D3D12 heaps: each DXGI segment less the coherent
/// UMA bytes that the driver **actually counts** in that segment (measured once before/after UMA
/// import in `uma_windows.rs`). Per-segment saturating subtraction guarantees an over-count in one
/// segment can never borrow from the other segment. Returns 0 when either DXGI segment is unknown.
pub(crate) fn heap_charge(
    local: Option<Segment>,
    non_local: Option<Segment>,
    uma_non_local: u64,
    uma_local: u64,
) -> u64 {
    match (local, non_local) {
        (Some(l), Some(n)) => l
            .usage
            .saturating_sub(uma_local)
            .saturating_add(n.usage.saturating_sub(uma_non_local)),
        _ => 0,
    }
}

/// Pure classifier for empirically measured DXGI usage deltas before/after opening a coherent UMA
/// window of `window_bytes`. Returns `(counted_non_local, counted_local)`, or `(0, 0)` if any of
/// the four DXGI samples is missing (`None`).
pub(crate) fn classify_uma_dxgi_charge(
    window_bytes: u64,
    before_local: Option<u64>,
    before_non_local: Option<u64>,
    after_local: Option<u64>,
    after_non_local: Option<u64>,
) -> (u64, u64) {
    let (Some(bl), Some(bnl), Some(al), Some(anl)) =
        (before_local, before_non_local, after_local, after_non_local)
    else {
        return (0, 0);
    };
    let half = window_bytes / 2;
    let dl = al.saturating_sub(bl);
    let dnl = anl.saturating_sub(bnl);
    if half == 0 {
        (0, 0)
    } else if dl >= half {
        (0, window_bytes)
    } else if dnl >= half {
        (window_bytes, 0)
    } else {
        (0, 0)
    }
}

pub fn snapshot() -> Snapshot {
    snapshot_for_device(super::real::device_raw())
}

fn snapshot_for_device(raw: *mut std::ffi::c_void) -> Snapshot {
    let device = raw as usize;
    let (pages, page_pools, empty_targets) = super::vram::page_bytes_for(device);
    let (arenas, arena_slack) = super::vram::arena_active_and_slack_bytes_for(device);
    let target_pools_retired = super::vram::retiring_pool_bytes_for(device);
    let (pools, mapped, retired, sparse_commit, sparse_non_local, empty_sparse) = super::sparse::memory_bytes_for(device);
    let add_stats = |a: (u64, u64), b: (u64, u64)| (a.0.saturating_add(b.0), a.1.saturating_add(b.1));
    let committed_textures = add_stats(
        super::real::committed_default_stats_for(device, super::real::CommittedOwner::TrackedSampledTexture),
        super::vram::deferred_small_committed_stats_for(device),
    );
    let deferred_fallback = super::vram::deferred_fallback_committed_stats_for(device);
    let two_pass = super::real::committed_default_stats_for(device, super::real::CommittedOwner::TwoPass);
    let split_scratch = super::real::committed_default_stats_for(device, super::real::CommittedOwner::SplitScratch);
    let small_tex_l1 = super::small_tex::l1_heap_stats_for(device);
    let small_tex_l0 = super::small_tex::l0_heap_stats_for(device);
    let small_tex_zero_default = super::small_tex::zero_state_stats_for(device);
    let depth_twins = super::real::committed_default_bytes_for(device, super::real::CommittedOwner::DepthTwin)
        .saturating_add(super::depth_uav::lazy_backing_bytes_for(device));
    let late_release = super::late_release::held_bytes_for(device)
        .saturating_add(super::vram::retiring_deferred_fallback_bytes_for(device))
        .saturating_add(super::real::committed_default_bytes_for(device, super::real::CommittedOwner::LetGo));
    let (title_heaps_video, title_heaps_nl) = super::real::title_heap_stats_for(device);
    let mut helper_heaps = super::vram::helper_heap_stats_for(device);
    helper_heaps = add_stats(helper_heaps, super::vram::castable_placeholder_heap_stats_for(device));
    helper_heaps = add_stats(helper_heaps, super::sparse::helper_heap_stats_for(device));
    helper_heaps = add_stats(helper_heaps, super::present::last_frame_copy_stats_for(device));
    helper_heaps = add_stats(helper_heaps, small_tex_zero_default);
    let internal_default = super::real::committed_default_stats_for(device, super::real::CommittedOwner::InternalHelper);
    let other_committed_default = super::real::committed_default_stats_for(device, super::real::CommittedOwner::Other);
    let non_default_committed = super::real::committed_non_default_stats_for(device);
    let aligned_cbv = super::real::aligned_cbv_ring_stats_for(device);
    let l0_spilled_textures = super::vram::live_l0_bytes();
    let texture_upload_staging = super::texture_upload::free_bytes_for(device)
        .saturating_add(super::title_textures::in_flight_upload_bytes());
    let aside_allocators = Some(super::alloc_pool::aside_count());
    let live_psos = {
        let st = super::real::live_native_pso_stats();
        Some((st.total_count(), st.total_dxil_bytes()))
    };
    let view_at_textures = super::real::view_at_live_bytes_for(device);
    let (local, non_local) = video_memory(raw);
    let staging_kind = staging_kind_for(non_local);
    let uma = crate::gpu::uma::existing().map_or(0, |u| u64::try_from(u.size()).unwrap_or(u64::MAX));
    let (uma_non_local, uma_local) = super::real::uma_dxgi_bytes_for(device);
    let b = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
    let mut parts = vec![
        Part::new("UMA window", Kind::Commit, uma),
        Part::new("sparse CPU copy", Kind::Commit, b(sparse_commit)),
        Part::new("D3D12 heaps", Kind::Commit, heap_charge(local, non_local, uma_non_local, uma_local)),
        Part::new("target pages", Kind::Video, b(pages)),
        Part::new("target pools empty", Kind::Video, b(empty_targets)),
        Part::new("target slack incl cooling", Kind::Video, b(page_pools.saturating_sub(pages).saturating_sub(empty_targets))),
        Part::new("target pools retired", Kind::Video, target_pools_retired),
        Part::new("arenas", Kind::Video, arenas),
        Part::new("arena slack", Kind::Video, arena_slack),
        Part::new("sparse tiles", Kind::Video, b(mapped)),
        Part::new("sparse pools empty", Kind::Video, b(empty_sparse)),
        Part::new("sparse pool fragments", Kind::Video, b(pools.saturating_sub(mapped).saturating_sub(empty_sparse))),
        Part::new("sparse pools retired", Kind::Video, b(retired)),
        Part::counted("tracked committed sampled textures", Kind::Video, committed_textures.0, committed_textures.1),
        Part::counted("deferred fallback committed", Kind::Video, deferred_fallback.0, deferred_fallback.1),
        Part::counted("two-pass buffers", Kind::Video, two_pass.0, two_pass.1),
        Part::counted("split scratch", Kind::Video, split_scratch.0, split_scratch.1),
        Part::counted("small-texture heaps", Kind::Video, small_tex_l1.0, small_tex_l1.1),
        Part::new("depth twins", Kind::Video, depth_twins),
        Part::new("late_release", Kind::Video, late_release),
        Part::counted("title heaps", Kind::Video, title_heaps_video.0, title_heaps_video.1),
        Part::counted("internal helper heaps", Kind::Video, helper_heaps.0, helper_heaps.1),
        Part::counted("internal committed DEFAULT", Kind::Video, internal_default.0, internal_default.1),
        Part::counted("other committed DEFAULT", Kind::Video, other_committed_default.0, other_committed_default.1),
        Part::new("L0 spilled textures", staging_kind, l0_spilled_textures),
        Part::counted("small-texture L0 heaps", staging_kind, small_tex_l0.0, small_tex_l0.1),
        Part::new("texture upload staging", staging_kind, texture_upload_staging),
        Part::new("sparse staging/readback", staging_kind, b(sparse_non_local)),
        Part::counted("title non-DEFAULT heaps", staging_kind, title_heaps_nl.0, title_heaps_nl.1),
        Part::counted("non-DEFAULT committed", staging_kind, non_default_committed.0, non_default_committed.1),
        Part::counted("aligned CBV ring", staging_kind, aligned_cbv.0, aligned_cbv.1),
    ];
    if uma_non_local > 0 {
        parts.push(Part::new("UMA window", Kind::NonLocal, uma_non_local));
    }
    if uma_local > 0 {
        parts.push(Part::new("UMA window (local)", Kind::Video, uma_local));
    }
    Snapshot { commit: process_commit(), local, non_local, parts, aside_allocators, live_psos, view_at_textures }
}

pub mod va_sweep;

#[cfg(test)]
mod tests;

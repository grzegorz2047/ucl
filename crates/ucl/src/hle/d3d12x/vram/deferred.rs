//! Deferred lazy sampled textures (`UCL_VRAM_DEFERRED_LAZY=1`): placeholder creation, materialization, and SRV rewrites.

use super::*;

// ---------------------------------------------------------------------------------------
// Deferred lazy sampled textures (`UCL_VRAM_DEFERRED_LAZY=1`)
// ---------------------------------------------------------------------------------------

/// State for a sampled 2D texture whose `CreateReservedResource` is deferred behind a tiny
/// 4x4 placed placeholder on a shared pre-zeroed `DEFAULT` heap until first non-zero data
/// or non-SRV GPU operation.
///
/// Lock discipline: `DEFERRED` and `PENDING_DEFERRED_REWRITES` are strictly leaf locks (never
/// acquire `PAGES`, `TRACKED_SRV_WRITES`, `TRACKED_SRVS`, `SHARED_VIEW_EPOCHS`, `HEAPS`,
/// `GLOBAL`, or `SLOT_WRITES` while holding them).
pub(super) struct DeferredEntry {
    pub(super) dev_key: usize,
    pub(super) va: usize,
    pub(super) desc: D3D12_RESOURCE_DESC,
    pub(super) initial_state: u32,
    pub(super) console_bytes: Option<u64>,
    pub(super) placeholder_array: u16,
    /// True for small below-threshold textures (`UCL_VRAM_DEFERRED_SMALL_MIN_KB`) that skip
    /// `CreateReservedResource` and materialize directly as `CreateCommittedResource`.
    pub(super) prefer_committed: bool,
    /// True for 2D `small_tex`-eligible textures (`UCL_DEFER_SMALL_TEX=1`) that stay on the 4x4
    /// placeholder and materialize directly onto a 4 KiB `small_tex` heap (never falling back to
    /// 64 KiB committed under OOM).
    pub(super) prefer_small_tex: bool,
    /// True when this entry is a zero-VRAM single-resource castable alias whose `materialized`
    /// points directly at an adopted GPU-owned primary (`castable_alias`). Never touches
    /// `DEFERRED_STATS`, `placements`, or `forget_pages` on teardown.
    pub(super) is_castable_alias: bool,
    /// True once this placeholder has materialized at least once (separates `never_materialized`
    /// MB from `ended` MB after `dead_textures` unmaterializes it; Req (g)).
    pub(super) ever_materialized: bool,
    /// Bytes saved while currently in the `ended` state (for exact `ended` MB subtraction on comeback/destroy).
    pub(super) ended_saved_bytes: u64,
    /// Backoff gate after a failed `small_tex` materialization under OOM/no-slot (Req (e)):
    /// `(retry_after, reclaim_open_epoch, small_tex_free_epoch)`.
    pub(super) oom_retry_after: Option<(std::time::Instant, u64, u64)>,
    /// Estimated console bytes held off VRAM while unmaterialized (used for small→committed telemetry).
    pub(super) deferred_bytes: u64,
    /// PC committed bytes allocated on materialization (for `prefer_committed` telemetry).
    pub(super) committed_bytes: u64,
    /// Unadopted real reserved (or committed) `ID3D12Resource`, once materialized.
    pub(super) materialized: Option<ID3D12Resource>,
    /// True when `materialized` is registered in `PAGES::targets` (reserved resource) rather
    /// than a committed resource.
    pub(super) materialized_reserved: bool,
    /// True when `materialized` was placed in `CUSTOM(L0)` non-local RAM (counted in
    /// `local_budget::live_l0_bytes()` rather than `Kind::Video` committed sampled textures).
    pub(super) materialized_l0: bool,
    /// Texel metadata while still deferred; transferred to `PAGES::targets` on reserved
    /// materialization (or retained here for a committed resource).
    pub(super) texels: Option<TexelMeta>,
    /// `TOUCH_*` bitmask observed while still deferred.
    pub(super) touch_mask: u8,
    /// Smallest mip index readable by any SRV created while still deferred (transferred into
    /// `Target::levels::min_srv_mip` upon reserved materialization).
    pub(super) min_srv_mip: Option<u32>,
    /// Materialized by something other than an upload (a view, a barrier, a copy): its pages may
    /// hold another texture's bytes, so its next upload must be of all of it even when only a few
    /// of its pages were written (`deferred_upload_whole`).
    pub(super) whole_upload_due: bool,
    /// Why a large deferred texture fell back to committed/L0 instead of staying reserved.
    pub(super) fallback_reason: Option<DeferredFallbackReason>,
    /// True once a large deferred fallback received an upload (`Upload` materialize or `deferred_uploaded_whole`).
    pub(super) fallback_uploaded: bool,
    /// Bitmask of mip levels requested by SRVs on this entry (for fallback diagnostics; clamped to 0..32).
    pub(super) fallback_srv_mip_mask: std::sync::atomic::AtomicU32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum DeferredFallbackReason {
    ReservedCreateRefused(i32),
    BindFailed,
    BudgetRefusedBind,
    SoftL0Spill,
    Other,
}

impl DeferredFallbackReason {
    fn label(self) -> String {
        match self {
            Self::ReservedCreateRefused(hr) => format!("ReservedCreateRefused({:#x})", hr as u32),
            Self::BindFailed => "BindFailed".to_string(),
            Self::BudgetRefusedBind => "BudgetRefusedBind".to_string(),
            Self::SoftL0Spill => "SoftL0Spill".to_string(),
            Self::Other => "Other".to_string(),
        }
    }
}

/// Report-only tracker for retiring large deferred fallback textures handed to `late_release`.
/// Kept strictly separate from `late_release::held_bytes_for` so `let_go_with_bytes`'s 128 MiB cap
/// behavior stays identical to before even when the periodic report is off.
static DEFERRED_FALLBACK_RETIRING: Mutex<Option<std::collections::HashMap<usize, (usize, u64)>>> = Mutex::new(None);
static DEFERRED_FALLBACK_RETIRING_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(in crate::hle::d3d12x) fn forget_retiring_deferred_fallback(real_raw: usize) {
    if real_raw == 0 || !DEFERRED_FALLBACK_RETIRING_ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut g = DEFERRED_FALLBACK_RETIRING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = g.as_mut() {
        m.remove(&real_raw);
        if m.is_empty() {
            DEFERRED_FALLBACK_RETIRING_ACTIVE.store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

pub(in crate::hle::d3d12x) fn retiring_deferred_fallback_bytes_for(device: usize) -> u64 {
    if device == 0 || !DEFERRED_FALLBACK_RETIRING_ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        return 0;
    }
    DEFERRED_FALLBACK_RETIRING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |m| {
            m.values()
                .filter(|&&(d, _)| d == device)
                .fold(0u64, |acc, &(_, b)| acc.saturating_add(b))
        })
}

#[cfg(test)]
thread_local! {
    static TEST_FORCE_RESERVED_REFUSE_HR: std::cell::Cell<Option<i32>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct ForceReservedRefuseGuard(Option<i32>);

#[cfg(test)]
impl ForceReservedRefuseGuard {
    pub(in crate::hle::d3d12x) fn enter(hr: i32) -> Self {
        Self(TEST_FORCE_RESERVED_REFUSE_HR.with(|c| c.replace(Some(hr))))
    }
}

#[cfg(test)]
impl Drop for ForceReservedRefuseGuard {
    fn drop(&mut self) {
        TEST_FORCE_RESERVED_REFUSE_HR.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn srv_mip_mask_for_desc_for_test(
    tex_mips: u16,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
) -> u32 {
    srv_mip_mask_for_desc(tex_mips, desc)
}

fn srv_mip_mask_for_desc(tex_mips: u16, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> u32 {
    let total = (tex_mips.max(1) as u32).min(32);
    let full = if total >= 32 { u32::MAX } else { (1u32 << total) - 1 };
    let Some(v) = desc else { return full };
    let (first, count, min_lod_clamp) = unsafe {
        match v.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE2D => (
                v.Anonymous.Texture2D.MostDetailedMip,
                v.Anonymous.Texture2D.MipLevels,
                v.Anonymous.Texture2D.ResourceMinLODClamp,
            ),
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => (
                v.Anonymous.Texture2DArray.MostDetailedMip,
                v.Anonymous.Texture2DArray.MipLevels,
                v.Anonymous.Texture2DArray.ResourceMinLODClamp,
            ),
            D3D12_SRV_DIMENSION_TEXTURECUBE => (
                v.Anonymous.TextureCube.MostDetailedMip,
                v.Anonymous.TextureCube.MipLevels,
                v.Anonymous.TextureCube.ResourceMinLODClamp,
            ),
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => (
                v.Anonymous.TextureCubeArray.MostDetailedMip,
                v.Anonymous.TextureCubeArray.MipLevels,
                v.Anonymous.TextureCubeArray.ResourceMinLODClamp,
            ),
            _ => (0, total, 0.0),
        }
    };
    if first >= total {
        return 0;
    }
    let avail = total - first;
    let len = if count == u32::MAX || count == 0 { avail } else { count.min(avail) };
    let end = first.saturating_add(len).min(total);
    let clamp_mip = if min_lod_clamp.is_finite() && min_lod_clamp > 0.0 {
        min_lod_clamp.floor().min(total as f32) as u32
    } else {
        0
    };
    let eff_first = first.max(clamp_mip);
    if eff_first >= end {
        return 0;
    }
    let eff_len = end - eff_first;
    let bits = if eff_len >= 32 { u32::MAX } else { (1u32 << eff_len) - 1 };
    bits.checked_shl(eff_first).unwrap_or(0) & full
}

fn format_class(fmt: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> String {
    match fmt.0 {
        70..=72 => "BC1".to_string(),
        73..=75 => "BC2".to_string(),
        76..=78 => "BC3".to_string(),
        79..=81 => "BC4".to_string(),
        82..=84 => "BC5".to_string(),
        94..=96 => "BC6H".to_string(),
        97..=99 => "BC7".to_string(),
        27..=32 => "RGBA8".to_string(),
        87..=93 => "BGRA8".to_string(),
        10..=14 => "RGBA16".to_string(),
        26 => "R11G11B10F".to_string(),
        2..=5 => "RGBA32".to_string(),
        16..=18 => "RG32".to_string(),
        34..=38 => "RG16".to_string(),
        39..=43 => "R32".to_string(),
        48..=52 => "RG8".to_string(),
        53..=59 => "R16".to_string(),
        60..=65 => "R8".to_string(),
        19..=20 | 44..=47 => "DS".to_string(),
        other => format!("fmt({other})"),
    }
}

unsafe impl Send for DeferredEntry {}

pub(super) static DEFERRED: Mutex<Option<std::collections::HashMap<usize, DeferredEntry>>> = Mutex::new(None);
/// Live entry count in `DEFERRED` (both unmaterialized and materialized) for O(1) fast paths.
pub(super) static DEFERRED_LIVE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Large (reserved-target) deferred stats:
/// `[0]` live unmaterialized, `[1]` live materialized, `[2]` created total,
/// `[3]` materialized total, `[4]` SRV slots rewritten total (all deferred), `[5]` destroyed while deferred.
pub(super) static DEFERRED_STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
/// Small (committed-target, `UCL_VRAM_DEFERRED_SMALL_MIN_KB`) deferred stats:
/// `[0]` live never-materialized, `[1]` live committed, `[2]` created total,
/// `[3]` materialized (committed) total, `[4]` destroyed while deferred,
/// `[5]` live never-materialized console bytes saved, `[6]` live committed PC bytes.
pub(super) static DEFERRED_SMALL_STATS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];
/// Small committed textures currently in the `ended` state: `[0]` count, `[1]` saved bytes.
pub(super) static DEFERRED_SMALL_ENDED_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// Deferred `small_tex` stats (`UCL_DEFER_SMALL_TEX=1`):
/// `[0]` never-mat live count, `[1]` never-mat live bytes,
/// `[2]` ended live count, `[3]` ended live bytes,
/// `[4]` placed live count, `[5]` placed live bytes,
/// `[6]` created total, `[7]` placed total,
/// `[8]` destroyed while never-mat, `[9]` destroyed while ended,
/// `[10]` OOM/no-slot stayed placeholder.
pub(super) static DEFERRED_SMALL_TEX_STATS: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];
/// OOM retry backoff window when `small_tex::place_unadopted` fails under pressure (Req (e)).
const SMALL_TEX_OOM_BACKOFF: std::time::Duration = std::time::Duration::from_millis(250);

/// What made a deferred placeholder get its real resource (`materialize_deferred`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::hle::d3d12x) enum MaterializeWhy {
    /// non-zero texels found in title memory (`title_textures::upload_all`)
    Upload,
    /// a transition that writes, names one subresource, or is split; an aliasing barrier
    Barrier,
    /// a whole-resource, unsplit transition between read-only states (`barrier_why`): one the
    /// placeholder could take if the real resource's state were kept in step with it
    BarrierReadOnly,
    /// CopyTextureRegion / CopyResource / ResolveSubresource(Region)
    Copy,
    /// an SRV the placeholder cannot represent, an SRV in a slot without a shared-heap place,
    /// a view in a PC-only heap, an RTV / DSV / UAV
    View,
    /// a copy of a placeholder SRV into a console slot without a shared-heap place
    DescriptorCopy,
    /// WriteToSubresource
    CpuWrite,
    /// all levels mapped for a recorded GPU write (`map_levels(.., None)`)
    GpuWrite,
}

impl MaterializeWhy {
    pub(super) const NAMES: [&'static str; 8] = ["upload", "barrier", "barrier-read-only", "copy", "view", "descriptor-copy", "cpu-write", "gpu-write"];
}

/// Materializations by `MaterializeWhy` (only the call that created the real resource counts):
/// `[0]` large (reserved-target), `[1]` small->committed, `[2]` small->small_tex.
static MATERIALIZE_WHY: [[std::sync::atomic::AtomicU64; 8]; 3] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 8] }; 3];
/// GPU-write materializations split by whether the copy overwrote the whole subresource or only a
/// sub-box (partial copies requeue a whole CPU upload first so recycled tiles never leak into title
/// memory on readback).
static DEFERRED_GPU_WRITE_WHOLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DEFERRED_GPU_WRITE_PARTIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DEFERRED_GPU_WRITE_MULTI_SUB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DEFERRED_GPU_WRITE_MULTI_SUB_UNWRITTEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OWED_INIT_OK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OWED_INIT_FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OWED_RESIDUAL_OK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OWED_RESIDUAL_FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OWED_RESIDUAL_PUT_OFF: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OWED_DROPPED_UNPAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OWED_SKIP_NON_CPU_BACKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OWED_SKIP_SHADOWED_SHARED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OWED_SKIP_ALIASED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OWED_SKIP_UNMAPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Pending multi-subresource GPU-write materializations awaiting their first submitted write
/// (`res -> total_subresource_count`).
static GPU_WRITE_MULTI_PENDING: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);

/// Per-texture subresource initialization debt: subresources whose backing memory was allocated
/// without content (recycled pool tiles or committed heap) and must be initialized from title CPU
/// memory on `OWN_UPLOADS` before the next GPU write executes.
/// Leaf lock only (never acquire `PAGES`, `DEFERRED`, or `TEXTURES` while holding `OWED_INIT`).
#[derive(Clone, Debug, Default)]
struct OwedSubresources {
    mask_lo: u64,
    extra: Vec<u32>,
    subresource_count: u32,
}

impl OwedSubresources {
    fn new(subresource_count: u32) -> Self {
        Self { mask_lo: 0, extra: Vec::new(), subresource_count: subresource_count.max(1) }
    }

    fn insert(&mut self, sub: u32) {
        if sub < 64 {
            self.mask_lo |= 1u64 << sub;
        } else if !self.extra.contains(&sub) {
            self.extra.push(sub);
        }
    }

    fn add_all(&mut self, count: u32) {
        let n = count.max(1);
        self.subresource_count = self.subresource_count.max(n);
        if n >= 64 {
            self.mask_lo = u64::MAX;
            for s in 64..n {
                self.insert(s);
            }
        } else {
            self.mask_lo |= (1u64 << n) - 1;
        }
    }

    fn add_levels(&mut self, mips: u32, array: u32, levels: &[u32]) {
        let m = mips.max(1);
        let a = array.max(1);
        self.subresource_count = self.subresource_count.max(m.saturating_mul(a));
        for slice in 0..a {
            for &lv in levels {
                if lv < m {
                    self.insert(slice * m + lv);
                }
            }
        }
    }

    fn contains(&self, sub: u32) -> bool {
        if sub < 64 {
            (self.mask_lo & (1u64 << sub)) != 0
        } else {
            self.extra.contains(&sub)
        }
    }

    fn clear_sub(&mut self, sub: u32) {
        if sub < 64 {
            self.mask_lo &= !(1u64 << sub);
        } else {
            self.extra.retain(|&s| s != sub);
        }
    }

    fn is_empty(&self) -> bool {
        self.mask_lo == 0 && self.extra.is_empty()
    }

    fn to_vec(&self) -> Vec<u32> {
        let mut out = Vec::new();
        let mut m = self.mask_lo;
        while m != 0 {
            let bit = m.trailing_zeros();
            out.push(bit);
            m &= m - 1;
        }
        if !self.extra.is_empty() {
            out.extend_from_slice(&self.extra);
            out.sort_unstable();
            out.dedup();
        }
        out
    }
}

static OWED_INIT: Mutex<Option<HashMap<usize, OwedSubresources>>> = Mutex::new(None);
static OWED_INIT_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
pub(in crate::hle::d3d12x) fn desc_subresource_count(desc: &D3D12_RESOURCE_DESC) -> u32 {
    let mips = desc.MipLevels.max(1) as u32;
    let array = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        desc.DepthOrArraySize.max(1) as u32
    };
    mips.saturating_mul(array)
}

#[inline]
pub(in crate::hle::d3d12x) fn any_owed_init() -> bool {
    OWED_INIT_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0
}

#[inline]
pub(in crate::hle::d3d12x) fn has_owed_init(res: usize) -> bool {
    if res == 0 || !any_owed_init() {
        return false;
    }
    OWED_INIT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|m| m.contains_key(&res))
}

pub(in crate::hle::d3d12x) fn owed_subresources(res: usize) -> Vec<u32> {
    if res == 0 || !any_owed_init() {
        return Vec::new();
    }
    OWED_INIT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&res))
        .map_or_else(Vec::new, OwedSubresources::to_vec)
}

pub(in crate::hle::d3d12x) fn owed_init_keys() -> Vec<usize> {
    if !any_owed_init() {
        return Vec::new();
    }
    OWED_INIT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or_else(Vec::new, |m| m.keys().copied().collect())
}

pub(in crate::hle::d3d12x) fn mark_owed_all(res: usize, subresource_count: u32) {
    if res == 0 {
        return;
    }
    let mut g = OWED_INIT.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    let entry = map.entry(res).or_insert_with(|| OwedSubresources::new(subresource_count));
    entry.add_all(subresource_count);
    OWED_INIT_COUNT.store(map.len(), std::sync::atomic::Ordering::Release);
}

pub(in crate::hle::d3d12x) fn mark_owed_levels(res: usize, mips: u32, array: u32, levels: &[u32]) {
    if res == 0 || levels.is_empty() {
        return;
    }
    let mut g = OWED_INIT.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    let entry = map
        .entry(res)
        .or_insert_with(|| OwedSubresources::new(mips.max(1).saturating_mul(array.max(1))));
    entry.add_levels(mips, array, levels);
    OWED_INIT_COUNT.store(map.len(), std::sync::atomic::Ordering::Release);
}

pub(in crate::hle::d3d12x) fn clear_owed_subresources(res: usize, subs: &[u32]) {
    if res == 0 || subs.is_empty() || !any_owed_init() {
        return;
    }
    let mut g = OWED_INIT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = g.as_mut() else { return };
    if let Some(entry) = map.get_mut(&res) {
        for &s in subs {
            entry.clear_sub(s);
        }
        if entry.is_empty() {
            map.remove(&res);
        }
        OWED_INIT_COUNT.store(map.len(), std::sync::atomic::Ordering::Release);
    }
}

pub(in crate::hle::d3d12x) fn clear_owed_all(res: usize) {
    if res == 0 || !any_owed_init() {
        return;
    }
    let mut g = OWED_INIT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = g.as_mut() {
        if map.remove(&res).is_some() {
            OWED_INIT_COUNT.store(map.len(), std::sync::atomic::Ordering::Release);
        }
    }
}

/// Clear all owed subresources of `res` because a write covering all subresources was submitted;
/// when `!overwrites_whole`, count any still-owed subresources as dropped unpaid (`rev#4207` #2).
pub(in crate::hle::d3d12x) fn clear_owed_all_for_submitted_write(res: usize, overwrites_whole: bool) {
    if res == 0 || !any_owed_init() {
        return;
    }
    let mut g = OWED_INIT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = g.as_mut() {
        if let Some(entry) = map.remove(&res) {
            if !overwrites_whole && !entry.is_empty() {
                OWED_DROPPED_UNPAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            OWED_INIT_COUNT.store(map.len(), std::sync::atomic::Ordering::Release);
        }
    }
}

/// Clear `subs` of `res` because a write covering those subresources was submitted; when
/// `!overwrites_whole`, count any still-owed subresource removed here as dropped unpaid (`rev#4207` #2).
pub(in crate::hle::d3d12x) fn clear_owed_subresources_for_submitted_write(res: usize, subs: &[u32], overwrites_whole: bool) {
    if res == 0 || subs.is_empty() || !any_owed_init() {
        return;
    }
    let mut g = OWED_INIT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = g.as_mut() else { return };
    if let Some(entry) = map.get_mut(&res) {
        let mut unpaid = 0u64;
        for &s in subs {
            if entry.contains(s) && !overwrites_whole {
                unpaid += 1;
            }
            entry.clear_sub(s);
        }
        if unpaid > 0 {
            OWED_DROPPED_UNPAID.fetch_add(unpaid, std::sync::atomic::Ordering::Relaxed);
        }
        if entry.is_empty() {
            map.remove(&res);
        }
        OWED_INIT_COUNT.store(map.len(), std::sync::atomic::Ordering::Release);
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn owed_dropped_unpaid_for_test() -> u64 {
    OWED_DROPPED_UNPAID.load(std::sync::atomic::Ordering::Relaxed)
}

pub(in crate::hle::d3d12x) fn note_owed_init_ok() {
    OWED_INIT_OK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(in crate::hle::d3d12x) fn note_owed_init_failed() {
    OWED_INIT_FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(in crate::hle::d3d12x) fn note_owed_residual_ok() {
    OWED_RESIDUAL_OK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(in crate::hle::d3d12x) fn note_owed_residual_failed() {
    OWED_RESIDUAL_FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(in crate::hle::d3d12x) fn note_owed_residual_put_off() {
    OWED_RESIDUAL_PUT_OFF.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn owed_residual_stats_for_test() -> (u64, u64, u64) {
    (
        OWED_RESIDUAL_OK.load(std::sync::atomic::Ordering::Relaxed),
        OWED_RESIDUAL_FAILED.load(std::sync::atomic::Ordering::Relaxed),
        OWED_RESIDUAL_PUT_OFF.load(std::sync::atomic::Ordering::Relaxed),
    )
}

pub(in crate::hle::d3d12x) fn note_owed_skip_non_cpu_backed() {
    OWED_SKIP_NON_CPU_BACKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(in crate::hle::d3d12x) fn note_owed_skip_shadowed_shared() {
    OWED_SKIP_SHADOWED_SHARED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(in crate::hle::d3d12x) fn note_owed_skip_unmapped() {
    OWED_SKIP_UNMAPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn owed_init_stats() -> (u64, u64) {
    (
        OWED_INIT_OK.load(std::sync::atomic::Ordering::Relaxed),
        OWED_INIT_FAILED.load(std::sync::atomic::Ordering::Relaxed),
    )
}

pub(in crate::hle::d3d12x) fn note_gpu_write_first_submit(res: usize, written_all: bool, distinct_subs: usize) {
    if res == 0 {
        return;
    }
    let total = {
        let mut g = GPU_WRITE_MULTI_PENDING.lock().unwrap_or_else(|e| e.into_inner());
        g.as_mut().and_then(|m| m.remove(&res))
    };
    if let Some(sub_count) = total {
        if !written_all && distinct_subs < sub_count as usize {
            DEFERRED_GPU_WRITE_MULTI_SUB_UNWRITTEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// True ONLY when `resource` is ALREADY materialized with a pending `whole_upload_due` flag or
/// carries an `OWED_INIT` subresource debt. NEVER returns true for never-materialized streaming
/// textures (`entry.materialized.is_none()`), keeping normal first streaming uploads on the
/// title's DIRECT queue (`rev#4204` §1).
pub(in crate::hle::d3d12x) fn deferred_needs_own_queue_upload(resource: usize) -> bool {
    if resource == 0 {
        return false;
    }
    if has_owed_init(resource) {
        return true;
    }
    if !any_deferred() {
        return false;
    }
    lock_deferred()
        .as_ref()
        .and_then(|m| m.get(&resource))
        .is_some_and(|e| e.materialized.is_some() && e.whole_upload_due)
}

pub(in crate::hle::d3d12x) fn deferred_gpu_write_copy_stats() -> (u64, u64) {
    (
        DEFERRED_GPU_WRITE_WHOLE.load(std::sync::atomic::Ordering::Relaxed),
        DEFERRED_GPU_WRITE_PARTIAL.load(std::sync::atomic::Ordering::Relaxed),
    )
}
/// `flush_deferred_srv_rewrites` stats: `[0]` flushes that ran, `[1]` total check/wait in µs,
/// `[2]` longest check/wait in µs, `[3]` not quiet (re-queued for the next submission), `[4]` the
/// longest a texture waited for its rewrite, in ms.
pub(super) static REWRITE_WAITS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
/// `PresentX` deferred SRV rewrite drain telemetry counters (lock-free relaxed atomics):
/// `[0]` nonzero drain attempts, `[1]` nonzero drain successes, `[2]` nonzero drain timeouts,
/// `[3]` zero-wait probes, `[4]` 2 ms stale probes, `[5]` sync skips (`blocked_by_sync`),
/// `[6]` adaptive drain attempts, `[7]` adaptive drain successes, `[8]` cumulative wait time (µs).
static PRESENT_REWRITE_STATS: [std::sync::atomic::AtomicU64; 9] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 9];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PresentRewriteStatsSnapshot {
    nonzero_attempts: u64,
    nonzero_succeeded: u64,
    nonzero_timed_out: u64,
    zero_probes: u64,
    stale_probes: u64,
    sync_skips: u64,
    adaptive_attempts: u64,
    adaptive_succeeded: u64,
    total_wait_us: u64,
}

fn record_present_rewrite_outcome(
    stats: &[std::sync::atomic::AtomicU64; 9],
    blocked_by_sync: bool,
    limit: std::time::Duration,
    is_adaptive: bool,
    probe: std::time::Duration,
    waited: std::time::Duration,
    result: &Result<u64, QuiesceError>,
) {
    use std::sync::atomic::Ordering::Relaxed;
    if !waited.is_zero() {
        stats[8].fetch_add(waited.as_micros().min(u64::MAX as u128) as u64, Relaxed);
    }
    if blocked_by_sync {
        stats[5].fetch_add(1, Relaxed);
    } else if !limit.is_zero() {
        stats[0].fetch_add(1, Relaxed);
        if is_adaptive {
            stats[6].fetch_add(1, Relaxed);
        }
        match result {
            Ok(_) => {
                stats[1].fetch_add(1, Relaxed);
                if is_adaptive {
                    stats[7].fetch_add(1, Relaxed);
                }
            }
            Err(QuiesceError::TimedOut) => {
                stats[2].fetch_add(1, Relaxed);
            }
            Err(QuiesceError::Disabled | QuiesceError::Poisoned) => {}
        }
    } else if !probe.is_zero() {
        stats[4].fetch_add(1, Relaxed);
    } else {
        stats[3].fetch_add(1, Relaxed);
    }
}

fn present_rewrite_stats_snapshot(
    stats: &[std::sync::atomic::AtomicU64; 9],
) -> PresentRewriteStatsSnapshot {
    use std::sync::atomic::Ordering::Relaxed;
    PresentRewriteStatsSnapshot {
        nonzero_attempts: stats[0].load(Relaxed),
        nonzero_succeeded: stats[1].load(Relaxed),
        nonzero_timed_out: stats[2].load(Relaxed),
        zero_probes: stats[3].load(Relaxed),
        stale_probes: stats[4].load(Relaxed),
        sync_skips: stats[5].load(Relaxed),
        adaptive_attempts: stats[6].load(Relaxed),
        adaptive_succeeded: stats[7].load(Relaxed),
        total_wait_us: stats[8].load(Relaxed),
    }
}

fn format_present_drain_stats(
    p: PresentRewriteStatsSnapshot,
    wall_ms: u64,
    backlog_ms: u64,
) -> String {
    let wait_ms = p.total_wait_us / 1000;
    let wait_share_pct = if wall_ms > 0 {
        (p.total_wait_us as f64) / (wall_ms as f64 * 1000.0) * 100.0
    } else {
        0.0
    };
    format!(
        "present_drain(nonzero={} ok={} timeout={} adaptive={}/{} wait={}ms[{:.1}%] backlog={}ms zero_probes={} stale_probes={} sync_skips={})",
        p.nonzero_attempts,
        p.nonzero_succeeded,
        p.nonzero_timed_out,
        p.adaptive_succeeded,
        p.adaptive_attempts,
        wait_ms,
        wait_share_pct,
        backlog_ms,
        p.zero_probes,
        p.stale_probes,
        p.sync_skips,
    )
}

/// Full quiescence wait used only when `UCL_SRV_REWRITE_FULL_WAIT=1` is set for comparison.
pub(super) const FULL_REWRITE_WAIT: std::time::Duration = std::time::Duration::from_millis(200);
/// Default waiting-texture age before a starving SRV rewrite escalates from a zero-wait probe
/// to a bounded quiescent wait (`UCL_SRV_REWRITE_ESCALATE_MS`, 0 = off).
pub(super) const DEFAULT_REWRITE_ESCALATE_MS: u64 = 500;
/// Bounded quiescent wait used when an aged pending SRV rewrite escalates to break starvation.
pub(super) const ESCALATED_REWRITE_WAIT: std::time::Duration = std::time::Duration::from_millis(100);
/// Base minimum interval between escalated waits; doubles on consecutive escalated timeouts up to
/// `1 << MAX_ESCALATE_BACKOFF_SHIFT` (500 ms -> 1 s -> 2 s -> 4 s) and resets on any quiet flush.
pub(super) const ESCALATE_COOLDOWN: std::time::Duration = std::time::Duration::from_millis(500);
pub(super) const MAX_ESCALATE_BACKOFF_SHIFT: u32 = 3;
/// Legacy threshold retained for unit tests in `vram/tests/deferred.rs` that assert 500 ms stays
/// below `DEFAULT_PRESENT_REWRITE_ESCALATE_MS`; live `PresentX` drains use
/// [`PRESENT_FAST_REWRITE_ESCALATE_MS`] (200 ms) so newly streamed textures never sit on the 4x4
/// zero placeholder across rapid camera cuts.
#[cfg(test)]
pub(super) const DEFAULT_PRESENT_REWRITE_ESCALATE_MS: u64 = 1500;
/// Active age threshold (200 ms) before `flush_deferred_srv_rewrites_at_present` escalates from
/// a zero-wait probe to a bounded `PRESENT_REWRITE_WAIT` (`25 ms`) drain (overridden by explicit
/// `UCL_SRV_REWRITE_ESCALATE_MS`; `0` disables escalation).
const PRESENT_FAST_REWRITE_ESCALATE_MS: u64 = 200;
/// Bounded event-driven quiescent drain window at `PresentX` (`25 ms` default; overridden by
/// `UCL_SRV_REWRITE_WAIT_MS`, clamped to `1..=2000` ms) so rapid camera cuts rewrite newly
/// streamed textures promptly without introducing multi-hundred-millisecond stalls.
pub(super) const PRESENT_REWRITE_WAIT: std::time::Duration = std::time::Duration::from_millis(25);
const MIN_PRESENT_REWRITE_WAIT_MS: u64 = 1;
const MAX_PRESENT_REWRITE_WAIT_MS: u64 = 2000;
const ADAPTIVE_PRESENT_WAIT_MIN_AGE: std::time::Duration = ARMED_WAIT_OVERRIDE_AGE;
const MAX_ADAPTIVE_PRESENT_WAIT_MS: u64 = 1500;
const ADAPTIVE_PRESENT_COOLDOWN_MS: u64 = 5000;
const ADAPTIVE_CREDIT_REFILL_DIV: u64 = 10;
const MAX_FRAME_INTERVAL_SAMPLE_MS: u64 = 5000;
const MIN_FRAME_INTERVAL_SAMPLE_MS: u64 = 16;
/// Base minimum interval between fast `PresentX` quiescent drains (`200 ms -> 400 ms -> 800 ms`
/// default on consecutive timeouts, overridden by `UCL_SRV_REWRITE_COOLDOWN_MS`, clamped to
/// `50..=10000` ms, scaling `1x -> 2x -> 4x`, and resetting on any quiet flush).
const PRESENT_FAST_DRAIN_COOLDOWN: std::time::Duration = std::time::Duration::from_millis(200);
const MIN_PRESENT_DRAIN_COOLDOWN_MS: u64 = 50;
const MAX_PRESENT_DRAIN_COOLDOWN_MS: u64 = 10_000;
/// Legacy cooldown retained for `vram/tests/deferred.rs` backoff assertions.
#[cfg(test)]
pub(super) const PRESENT_DRAIN_COOLDOWN: std::time::Duration = std::time::Duration::from_millis(2000);
pub(super) const MAX_PRESENT_BACKOFF_SHIFT: u32 = 2;
/// Window during which a recent `PresentX` keeps mid-frame submits strictly zero-wait so aged
/// rewrites drain once per frame boundary instead of stalling mid-frame submits.
const PRESENT_ACTIVE_WINDOW_MS: u64 = 5000;
/// Grace age before pruning a pending rewrite target whose tracked SRVs have all been overwritten
/// or freed, guarding against a concurrent `CreateShaderResourceView` / `CopyDescriptors`.
const PRUNE_UNTRACKED_GRACE: std::time::Duration = std::time::Duration::from_millis(50);

/// `UCL_SRV_REWRITE_NO_DRAIN_GATE=1`: disable the writer-fair drain gate during bounded quiescent
/// SRV rewrite waits (opt-out switch for comparison/debugging).
fn srv_rewrite_drain_gate_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("UCL_SRV_REWRITE_NO_DRAIN_GATE").is_ok_and(|v| v.trim() == "1"))
}

/// `UCL_SRV_REWRITE_MIDFRAME_WAIT=1`: allow mid-frame submits to run bounded escalated quiescence
/// waits even when `PresentX` frame-boundary drains are active.
fn midframe_rewrite_wait_forced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_SRV_REWRITE_MIDFRAME_WAIT").is_ok_and(|v| v.trim() == "1"))
}

fn srv_rewrite_clock_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// Minimum age before `flush_deferred_srv_rewrites_at_present` allows a bounded (`<= 25 ms`)
/// quiescent drain despite genuinely armed cross-queue GPU waits (`rev#4219` b).
pub(super) const ARMED_WAIT_OVERRIDE_AGE: std::time::Duration = std::time::Duration::from_secs(2);

/// Count of active `PresentX` SRV rewrite drains temporarily allowed to hold the drain gate while
/// armed cross-queue GPU waits are present (bounded by `<= 25 ms` limit).
static ALLOW_DRAIN_GATE_WITH_ARMED_WAITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub(super) fn allow_drain_gate_with_armed_waits() -> bool {
    ALLOW_DRAIN_GATE_WITH_ARMED_WAITS.load(std::sync::atomic::Ordering::Acquire) > 0
}

struct ArmedWaitGateGuard {
    active: bool,
}

impl ArmedWaitGateGuard {
    fn enter(active: bool) -> Self {
        if active {
            ALLOW_DRAIN_GATE_WITH_ARMED_WAITS.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        Self { active }
    }
}

impl Drop for ArmedWaitGateGuard {
    fn drop(&mut self) {
        if self.active {
            ALLOW_DRAIN_GATE_WITH_ARMED_WAITS.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        }
    }
}

/// Timestamp (`srv_rewrite_clock_ms()`) of the most recent successful SRV rewrite drain (`0` = none yet).
static LAST_REWRITE_DRAIN_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Snapshot for frame dumps / `PICTURE-CHECK`: `(waiting_textures, oldest_waiting_ms, since_last_drain_s)`.
pub(in crate::hle::d3d12x) fn deferred_srv_rewrite_picture_stats() -> (usize, u64, Option<f64>) {
    let (waiting, oldest_ms) = pending_rewrite_snapshot();
    let last = LAST_REWRITE_DRAIN_MS.load(std::sync::atomic::Ordering::Acquire);
    let since_drain_s = (last != 0).then(|| srv_rewrite_clock_ms().saturating_sub(last) as f64 / 1000.0);
    (waiting, oldest_ms, since_drain_s)
}

/// Timestamp (`srv_rewrite_clock_ms()`) of the most recent `PresentX` flush (`0` = none yet).
static LAST_PRESENT_FLUSH_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn present_drain_active(now_ms: u64) -> bool {
    let last = LAST_PRESENT_FLUSH_MS.load(std::sync::atomic::Ordering::Acquire);
    last != 0 && now_ms.saturating_sub(last) < PRESENT_ACTIVE_WINDOW_MS
}

/// `UCL_SRV_REWRITE_FULL_WAIT=1`: wait up to `FULL_REWRITE_WAIT` for shared-view quiescence at
/// every flush (for comparison against the default zero-wait + age-escalated quiescence check).
fn full_rewrite_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_SRV_REWRITE_FULL_WAIT").is_ok_and(|v| v.trim() == "1"))
}

pub(super) fn parse_escalate_ms(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(DEFAULT_REWRITE_ESCALATE_MS)
}

/// `UCL_SRV_REWRITE_ESCALATE_MS`: age threshold in ms before a pending SRV rewrite escalates from
/// a zero-wait probe to `ESCALATED_REWRITE_WAIT` (default 500; 0 disables escalation).
fn rewrite_escalate_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| parse_escalate_ms(std::env::var("UCL_SRV_REWRITE_ESCALATE_MS").ok().as_deref()))
}

fn parse_present_escalate_ms(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(PRESENT_FAST_REWRITE_ESCALATE_MS)
}

/// `UCL_SRV_REWRITE_ESCALATE_MS` for `PresentX` drains (default 200 ms; explicit env value
/// overrides, `0` disables escalation).
fn present_rewrite_escalate_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        parse_present_escalate_ms(std::env::var("UCL_SRV_REWRITE_ESCALATE_MS").ok().as_deref())
    })
}

fn parse_present_rewrite_wait_ms(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse::<u64>().ok())
        .map(|ms| ms.clamp(MIN_PRESENT_REWRITE_WAIT_MS, MAX_PRESENT_REWRITE_WAIT_MS))
        .unwrap_or(PRESENT_REWRITE_WAIT.as_millis() as u64)
}

/// Explicit `UCL_SRV_REWRITE_WAIT_MS` override if set and non-empty (`None` enables adaptive waits).
fn explicit_present_rewrite_wait() -> Option<std::time::Duration> {
    static WAIT: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *WAIT.get_or_init(|| {
        let raw = std::env::var("UCL_SRV_REWRITE_WAIT_MS").ok();
        let trimmed = raw.as_deref().map(str::trim).filter(|s| !s.is_empty())?;
        let parsed = trimmed.parse::<u64>().ok()?;
        let ms = parsed.clamp(MIN_PRESENT_REWRITE_WAIT_MS, MAX_PRESENT_REWRITE_WAIT_MS);
        crate::xlog_info!("D3D12.X: UCL_SRV_REWRITE_WAIT_MS={ms} ms for PresentX SRV rewrite drain (overrides adaptive)");
        Some(std::time::Duration::from_millis(ms))
    })
}

/// `UCL_SRV_REWRITE_WAIT_MS`: bounded quiescent drain window at `PresentX` in ms
/// (default 25 ms, clamped to `1..=2000` ms).
#[cfg(test)]
fn present_rewrite_wait() -> std::time::Duration {
    explicit_present_rewrite_wait().unwrap_or(PRESENT_REWRITE_WAIT)
}

#[derive(Clone, Copy, Debug, Default)]
struct PresentAdaptiveState {
    first_present_at: Option<std::time::Instant>,
    last_present_end: Option<std::time::Instant>,
    frame_ema_ms: Option<u64>,
    last_backlog_ms: u64,
    last_ok_drain_ms: u64,
    credit_ms: u64,
    last_credit_at: Option<std::time::Instant>,
    last_adaptive_at: Option<std::time::Instant>,
    adaptive_consecutive_timeouts: u32,
    total_wait_us: u64,
}

impl PresentAdaptiveState {
    fn note_present_enter(&mut self, now: std::time::Instant) {
        self.first_present_at.get_or_insert(now);
        self.refill_credit(now);
        if let Some(prev_end) = self.last_present_end {
            let dt_ms = now.saturating_duration_since(prev_end).as_millis() as u64;
            if dt_ms <= MAX_FRAME_INTERVAL_SAMPLE_MS {
                let sample = dt_ms.clamp(MIN_FRAME_INTERVAL_SAMPLE_MS, 2000);
                self.frame_ema_ms = Some(match self.frame_ema_ms {
                    None => sample,
                    Some(old) => (old.saturating_mul(3) + sample) / 4,
                });
            }
        }
    }

    fn refill_credit(&mut self, now: std::time::Instant) {
        match self.last_credit_at {
            None => {
                self.last_credit_at = Some(now);
                self.credit_ms = 0;
            }
            Some(prev) => {
                let dt_ms = now.saturating_duration_since(prev).as_millis() as u64;
                let add = dt_ms / ADAPTIVE_CREDIT_REFILL_DIV;
                if add > 0 {
                    self.credit_ms = self
                        .credit_ms
                        .saturating_add(add)
                        .min(MAX_ADAPTIVE_PRESENT_WAIT_MS);
                    self.last_credit_at = Some(now);
                }
            }
        }
    }

    fn spend_credit(&mut self, waited: std::time::Duration) {
        self.credit_ms = self.credit_ms.saturating_sub(waited.as_millis() as u64);
    }

    fn note_present_exit(&mut self, end: std::time::Instant) {
        self.last_present_end = Some(end);
    }

    fn wall_ms(&self, now: std::time::Instant) -> u64 {
        self.first_present_at
            .map_or(0, |t0| now.saturating_duration_since(t0).as_millis() as u64)
    }

    fn record_wait(&mut self, elapsed: std::time::Duration) {
        self.total_wait_us = self
            .total_wait_us
            .saturating_add(elapsed.as_micros().min(u64::MAX as u128) as u64);
    }
}

/// Adaptive backlog & capped-credit tracker for `PresentX` drains (leaf lock).
static PRESENT_ADAPTIVE_STATE: Mutex<PresentAdaptiveState> = Mutex::new(PresentAdaptiveState {
    first_present_at: None,
    last_present_end: None,
    frame_ema_ms: None,
    last_backlog_ms: 0,
    last_ok_drain_ms: 0,
    credit_ms: 0,
    last_credit_at: None,
    last_adaptive_at: None,
    adaptive_consecutive_timeouts: 0,
    total_wait_us: 0,
});

/// Measure the current shared-view GPU backlog (ms): max of oldest in-flight receipt age and
/// smoothed completed receipt latency EMA (`rev#4223`).
fn shared_view_backlog_ms(now: std::time::Instant) -> u64 {
    let (oldest_ms, ema_ms, retired) = {
        let mut g = SHARED_VIEW_EPOCHS.lock().unwrap();
        let retired = g.sweep_extracting(super::super::alloc_pool::SubmissionReceipt::is_complete);
        let oldest = g.oldest_inflight_receipt_age_ms(now);
        let ema = g.latency_ema_ms.unwrap_or(0);
        (oldest, ema, retired)
    };
    drop(retired);
    oldest_ms.max(ema_ms)
}

fn effective_adaptive_present_cooldown(consecutive_timeouts: u32) -> std::time::Duration {
    let shift = consecutive_timeouts.min(1); // 6s -> 12s
    std::time::Duration::from_millis(ADAPTIVE_PRESENT_COOLDOWN_MS.saturating_mul(1u64 << shift))
}

struct PresentExitGuard;

impl Drop for PresentExitGuard {
    fn drop(&mut self) {
        PRESENT_ADAPTIVE_STATE
            .lock()
            .unwrap()
            .note_present_exit(std::time::Instant::now());
    }
}

/// Wait WITHOUT closing the drain gate for currently pending shared-view receipts (`rev#4226` #1).
/// New submissions and armed-wait signalers continue unimpeded during this wait.
fn wait_current_shared_view_receipts_ungated(limit: std::time::Duration) -> (std::time::Duration, bool) {
    if limit.is_zero() {
        return (std::time::Duration::ZERO, false);
    }
    let (receipts, retired) = {
        let mut g = SHARED_VIEW_EPOCHS.lock().unwrap();
        let retired = g.sweep_extracting(super::super::alloc_pool::SubmissionReceipt::is_complete);
        let mut pending = Vec::new();
        for (_, state) in &g.pending {
            if let EpochRetirement::Receipt(r, _) = state {
                pending.push(r.clone());
            }
        }
        (pending, retired)
    };
    drop(retired);
    if receipts.is_empty() {
        return (std::time::Duration::ZERO, true);
    }
    let started = std::time::Instant::now();
    let ok = super::super::alloc_pool::wait_all_receipts_until(&receipts, started + limit);
    (started.elapsed(), ok)
}

/// Pure selector for the optional UNGATED pre-wait before the `<= 25 ms` gated drain (`rev#4226` #1):
/// - Base from measured GPU backlog or last successful drain time, `x1.25`, `x2` after timeout,
///   clamped `25..=1500 ms`, ONLY when `oldest_age >= 2 s` and no explicit `UCL_SRV_REWRITE_WAIT_MS`.
/// - Capped credit bucket (at most `1500 ms`, no menu credit carryover) and `>= 5 s` spacing (`5->10 s`).
/// - When refused (`Duration::ZERO`), caller MUST still fall through to the `<= 25 ms` gated drain!
#[allow(clippy::too_many_arguments)]
fn select_adaptive_prewait_limit(
    now: std::time::Instant,
    oldest_age: Option<std::time::Duration>,
    full_wait: bool,
    present_escalate_ms: u64,
    explicit_present_wait: Option<std::time::Duration>,
    backlog_ms: u64,
    adaptive: &mut PresentAdaptiveState,
) -> std::time::Duration {
    adaptive.refill_credit(now);
    if full_wait || present_escalate_ms == 0 || explicit_present_wait.is_some() {
        return std::time::Duration::ZERO;
    }
    let Some(age) = oldest_age else {
        return std::time::Duration::ZERO;
    };
    if age < ADAPTIVE_PRESENT_WAIT_MIN_AGE {
        return std::time::Duration::ZERO;
    }
    let fast_ms = PRESENT_REWRITE_WAIT.as_millis() as u64;
    let base_ms = backlog_ms.max(adaptive.last_ok_drain_ms);
    let scaled_ms = (base_ms.saturating_mul(125) / 100)
        .saturating_mul(1u64 << adaptive.adaptive_consecutive_timeouts.min(2));
    let desired_ms = scaled_ms.clamp(fast_ms, MAX_ADAPTIVE_PRESENT_WAIT_MS);
    if desired_ms <= fast_ms {
        return std::time::Duration::ZERO;
    }
    let adaptive_cd = effective_adaptive_present_cooldown(adaptive.adaptive_consecutive_timeouts);
    if adaptive.last_adaptive_at.is_some_and(|prev| now.saturating_duration_since(prev) < adaptive_cd) {
        return std::time::Duration::ZERO;
    }
    if adaptive.credit_ms < desired_ms {
        return std::time::Duration::ZERO;
    }
    adaptive.last_adaptive_at = Some(now);
    std::time::Duration::from_millis(desired_ms)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn select_adaptive_present_wait_limit(
    now: std::time::Instant,
    oldest_age: Option<std::time::Duration>,
    full_wait: bool,
    present_escalate_ms: u64,
    explicit_present_wait: Option<std::time::Duration>,
    base_cooldown_ms: u64,
    backlog_ms: u64,
    adaptive: &mut PresentAdaptiveState,
    state: &mut EscalateBackoff,
) -> (std::time::Duration, bool) {
    let pre = select_adaptive_prewait_limit(
        now,
        oldest_age,
        full_wait,
        present_escalate_ms,
        explicit_present_wait,
        backlog_ms,
        adaptive,
    );
    if !pre.is_zero() {
        return (pre, true);
    }
    // Always fall through to the bounded <= 25 ms gated drain on its own independent cooldown.
    let gate = select_present_flush_wait_limit_with_config(
        now,
        oldest_age,
        full_wait,
        present_escalate_ms,
        explicit_present_wait.unwrap_or(PRESENT_REWRITE_WAIT),
        base_cooldown_ms,
        state,
    );
    (gate, false)
}

fn parse_present_drain_cooldown_ms(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse::<u64>().ok())
        .map(|ms| ms.clamp(MIN_PRESENT_DRAIN_COOLDOWN_MS, MAX_PRESENT_DRAIN_COOLDOWN_MS))
        .unwrap_or(PRESENT_FAST_DRAIN_COOLDOWN.as_millis() as u64)
}

/// `UCL_SRV_REWRITE_COOLDOWN_MS`: base minimum interval in ms between escalated `PresentX`
/// quiescent drains (default 200 ms, clamped to `50..=10000` ms; scales `1x -> 2x -> 4x` on
/// consecutive timeouts and resets on any quiet flush).
fn present_drain_cooldown_base_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let raw = std::env::var("UCL_SRV_REWRITE_COOLDOWN_MS").ok();
        let ms = parse_present_drain_cooldown_ms(raw.as_deref());
        if raw.as_deref().is_some_and(|s| !s.trim().is_empty()) {
            crate::xlog_info!(
                "D3D12.X: UCL_SRV_REWRITE_COOLDOWN_MS={ms} ms (backoff {} -> {} -> {} ms) for PresentX SRV rewrite drain",
                ms,
                ms.saturating_mul(2),
                ms.saturating_mul(4),
            );
        }
        ms
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct EscalateBackoff {
    pub(super) last_escalated: Option<std::time::Instant>,
    pub(super) consecutive_timeouts: u32,
}

/// Adaptive cooldown for mid-frame escalated SRV rewrite waits: `500ms -> 1s -> 2s -> 4s`.
pub(super) fn effective_escalate_cooldown(consecutive_timeouts: u32) -> std::time::Duration {
    let shift = consecutive_timeouts.min(MAX_ESCALATE_BACKOFF_SHIFT);
    std::time::Duration::from_millis((ESCALATE_COOLDOWN.as_millis() as u64).saturating_mul(1u64 << shift))
}

/// Last timestamp and consecutive-timeout backoff state for escalated quiescence waits (strictly leaf lock).
static ESCALATE_STATE: Mutex<EscalateBackoff> = Mutex::new(EscalateBackoff {
    last_escalated: None,
    consecutive_timeouts: 0,
});

/// Adaptive cooldown for `PresentX` drains (`base -> 2*base -> 4*base`).
fn effective_present_fast_drain_cooldown_with_base(
    base_ms: u64,
    consecutive_timeouts: u32,
) -> std::time::Duration {
    let shift = consecutive_timeouts.min(MAX_PRESENT_BACKOFF_SHIFT);
    std::time::Duration::from_millis(base_ms.saturating_mul(1u64 << shift))
}

/// Adaptive cooldown for escalated `PresentX` drains (`2 s -> 4 s -> 8 s`).
#[cfg(test)]
pub(super) fn effective_present_drain_cooldown(consecutive_timeouts: u32) -> std::time::Duration {
    let shift = consecutive_timeouts.min(MAX_PRESENT_BACKOFF_SHIFT);
    std::time::Duration::from_millis((PRESENT_DRAIN_COOLDOWN.as_millis() as u64).saturating_mul(1u64 << shift))
}

/// Last timestamp and consecutive-timeout backoff state for escalated `PresentX` drains (leaf lock).
static PRESENT_ESCALATE_STATE: Mutex<EscalateBackoff> = Mutex::new(EscalateBackoff {
    last_escalated: None,
    consecutive_timeouts: 0,
});

// Between long drains a perpetually busy queue can starve a writer for many
// seconds. Briefly gate new readers at Present only. Never reset or postpone
// the normal retry deadline on a failed short probe.
static LAST_STALE_PROBE: Mutex<Option<std::time::Instant>> = Mutex::new(None);

fn stale_probe_limit(
    now: std::time::Instant, age: std::time::Duration, escalate_ms: u64,
    last: &mut Option<std::time::Instant>,
) -> std::time::Duration {
    use std::time::Duration;
    if escalate_ms == 0 || age < Duration::from_millis(escalate_ms.max(5000))
        || last.is_some_and(|t| now.saturating_duration_since(t) < Duration::from_millis(500))
    {
        return Duration::ZERO;
    }
    *last = Some(now);
    Duration::from_millis(2)
}

#[test]
fn stale_srv_probes_are_throttled_and_do_not_postpone_the_long_drain() {
    use std::time::{Duration, Instant};
    let now = Instant::now();
    let ms = Duration::from_millis;
    let mut last = None;
    assert_eq!(stale_probe_limit(now, ms(4999), 500, &mut last), ms(0));
    assert_eq!(stale_probe_limit(now, ms(8000), 0, &mut last), ms(0));
    assert_eq!(stale_probe_limit(now, ms(8000), 9000, &mut last), ms(0));
    assert_eq!(stale_probe_limit(now, ms(8000), 500, &mut last), ms(2));
    assert_eq!(stale_probe_limit(now + ms(499), ms(9000), 500, &mut last), ms(0));
    assert_eq!(stale_probe_limit(now + ms(500), ms(9000), 500, &mut last), ms(2));
    let mut state = EscalateBackoff { last_escalated: Some(now), consecutive_timeouts: 2 };
    assert_eq!(select_present_rewrite_wait_limit_with_backoff(
        now + ms(8000), Some(ms(16000)), false, 500, &mut state,
    ), PRESENT_REWRITE_WAIT);
}

#[test]
fn deferred_srv_census_env_defaults_off_and_parses_seconds() {
    assert_eq!(deferred_srv_census_secs_from(None), 0);
    assert_eq!(deferred_srv_census_secs_from(Some("")), 0);
    assert_eq!(deferred_srv_census_secs_from(Some("0")), 0);
    assert_eq!(deferred_srv_census_secs_from(Some("bad")), 0);
    assert_eq!(deferred_srv_census_secs_from(Some("450")), 450);
    // Unreadable / null / zero-length scans must return `Unreadable`, never `AllZero`.
    assert_eq!(unsafe { readable_range_scan(0, 0, 4096, false) }, ScanResult::Unreadable);
    assert_eq!(unsafe { readable_range_scan(0x1000, 0x1000, 0, false) }, ScanResult::Unreadable);
    // `clear_points_at_placeholder` clears tracked placeholder flag on matching generation only.
    let prev = SRV_TRACKING_FOR_TEST.swap(true, std::sync::atomic::Ordering::Relaxed);
    let slot = SrvSlot { heap_generation: 0xCE05_0001, slot: 7 };
    let words = [0x11u32; 8];
    let generation = {
        let mut guard = TRACKED_SRVS.lock().unwrap();
        let tracked = guard.get_or_insert_with(Default::default);
        tracked.write(
            slot,
            Some(TrackedSrv {
                generation: 0,
                device: 1,
                resource: 0xCE05_1234,
                pc_srv: 0x100,
                shared_srv: 0x200,
                index: 1,
                desc: None,
                words,
                created_ms: 10,
                points_at_placeholder: true,
            }),
        );
        tracked.by_slot[&slot].generation
    };
    let mut done = HashSet::new();
    done.insert((slot, generation));
    clear_points_at_placeholder(&done);
    let still_ph = {
        let mut guard = TRACKED_SRVS.lock().unwrap();
        let tracked = guard.as_mut().unwrap();
        let ph = tracked.by_slot[&slot].points_at_placeholder;
        // `read_only_tracked_srvs` must not remove or mutate entries in `TRACKED_SRVS`.
        let ro_present_before = tracked.by_slot.contains_key(&slot);
        drop(guard);
        let _ = read_only_tracked_srvs();
        let mut guard = TRACKED_SRVS.lock().unwrap();
        let tracked = guard.as_mut().unwrap();
        assert!(ro_present_before && tracked.by_slot.contains_key(&slot));
        tracked.write(slot, None);
        ph
    };
    SRV_TRACKING_FOR_TEST.store(prev, std::sync::atomic::Ordering::Relaxed);
    assert!(!still_ph, "clear_points_at_placeholder must clear flag for matching generation");
}

#[test]
fn present_fast_drain_escalates_at_200ms_with_bounded_wait_and_env_override() {
    use std::time::{Duration, Instant};
    assert_eq!(parse_present_escalate_ms(None), 200);
    assert_eq!(parse_present_escalate_ms(Some("")), 200);
    assert_eq!(parse_present_escalate_ms(Some("0")), 0);
    assert_eq!(parse_present_escalate_ms(Some("750")), 750);
    assert!(PRESENT_REWRITE_WAIT <= Duration::from_millis(25));

    let t0 = Instant::now();
    let ms = Duration::from_millis;
    let mut state = EscalateBackoff::default();
    assert_eq!(
        select_present_flush_wait_limit_with_backoff(t0, Some(ms(199)), false, 200, &mut state),
        Duration::ZERO
    );
    assert_eq!(
        select_present_flush_wait_limit_with_backoff(t0, Some(ms(200)), false, 200, &mut state),
        PRESENT_REWRITE_WAIT
    );
    state.consecutive_timeouts = 1;
    assert_eq!(
        select_present_flush_wait_limit_with_backoff(t0 + ms(200), Some(ms(400)), false, 200, &mut state),
        Duration::ZERO
    );
    assert_eq!(
        select_present_flush_wait_limit_with_backoff(t0 + ms(400), Some(ms(600)), false, 200, &mut state),
        PRESENT_REWRITE_WAIT
    );
    assert_eq!(
        select_present_flush_wait_limit_with_backoff(t0 + ms(5000), Some(ms(5000)), false, 0, &mut state),
        Duration::ZERO
    );
    assert_eq!(
        select_present_flush_wait_limit_with_backoff(t0 + ms(5000), None, true, 200, &mut state),
        FULL_REWRITE_WAIT
    );
}

#[test]
fn present_rewrite_wait_and_cooldown_env_overrides_clamp_and_scale_backoff() {
    use std::time::{Duration, Instant};

    assert_eq!(parse_present_rewrite_wait_ms(None), 25);
    assert_eq!(parse_present_rewrite_wait_ms(Some("")), 25);
    assert_eq!(parse_present_rewrite_wait_ms(Some("bogus")), 25);
    assert_eq!(parse_present_rewrite_wait_ms(Some("0")), 1);
    assert_eq!(parse_present_rewrite_wait_ms(Some("1")), 1);
    assert_eq!(parse_present_rewrite_wait_ms(Some(" 250 ")), 250);
    assert_eq!(parse_present_rewrite_wait_ms(Some("2000")), 2000);
    assert_eq!(parse_present_rewrite_wait_ms(Some("9999")), 2000);

    assert_eq!(parse_present_drain_cooldown_ms(None), 200);
    assert_eq!(parse_present_drain_cooldown_ms(Some("")), 200);
    assert_eq!(parse_present_drain_cooldown_ms(Some("bogus")), 200);
    assert_eq!(parse_present_drain_cooldown_ms(Some("0")), 50);
    assert_eq!(parse_present_drain_cooldown_ms(Some("49")), 50);
    assert_eq!(parse_present_drain_cooldown_ms(Some("50")), 50);
    assert_eq!(parse_present_drain_cooldown_ms(Some(" 2000 ")), 2000);
    assert_eq!(parse_present_drain_cooldown_ms(Some("10000")), 10_000);
    assert_eq!(parse_present_drain_cooldown_ms(Some("50000")), 10_000);

    let ms = Duration::from_millis;
    assert_eq!(effective_present_fast_drain_cooldown_with_base(200, 0), ms(200));
    assert_eq!(effective_present_fast_drain_cooldown_with_base(200, 1), ms(400));
    assert_eq!(effective_present_fast_drain_cooldown_with_base(200, 2), ms(800));
    assert_eq!(effective_present_fast_drain_cooldown_with_base(200, 5), ms(800));
    assert_eq!(effective_present_fast_drain_cooldown_with_base(2000, 0), ms(2000));
    assert_eq!(effective_present_fast_drain_cooldown_with_base(2000, 1), ms(4000));
    assert_eq!(effective_present_fast_drain_cooldown_with_base(2000, 2), ms(8000));
    assert_eq!(effective_present_fast_drain_cooldown_with_base(2000, 5), ms(8000));

    let t0 = Instant::now();
    let mut state = EscalateBackoff::default();
    assert_eq!(
        select_present_flush_wait_limit_with_config(t0, Some(ms(200)), false, 200, ms(250), 2000, &mut state),
        ms(250)
    );
    state.consecutive_timeouts = 1;
    assert_eq!(
        select_present_flush_wait_limit_with_config(t0 + ms(3999), Some(ms(4200)), false, 200, ms(250), 2000, &mut state),
        Duration::ZERO
    );
    assert_eq!(
        select_present_flush_wait_limit_with_config(t0 + ms(4000), Some(ms(4200)), false, 200, ms(250), 2000, &mut state),
        ms(250)
    );
    state.consecutive_timeouts = 2;
    assert_eq!(
        select_present_flush_wait_limit_with_config(t0 + ms(11_999), Some(ms(12_200)), false, 200, ms(250), 2000, &mut state),
        Duration::ZERO
    );
    assert_eq!(
        select_present_flush_wait_limit_with_config(t0 + ms(12_000), Some(ms(12_200)), false, 200, ms(250), 2000, &mut state),
        ms(250)
    );
}

#[test]
fn present_rewrite_split_counters_classify_and_format_all_outcomes() {
    use std::sync::atomic::AtomicU64;
    use std::time::Duration;

    let stats = [const { AtomicU64::new(0) }; 9];
    let ms = Duration::from_millis;

    record_present_rewrite_outcome(&stats, true, Duration::ZERO, false, Duration::ZERO, Duration::ZERO, &Err(QuiesceError::TimedOut));
    record_present_rewrite_outcome(&stats, true, Duration::ZERO, false, Duration::ZERO, Duration::ZERO, &Ok(0));
    record_present_rewrite_outcome(&stats, false, ms(25), false, Duration::ZERO, ms(12), &Ok(4));
    record_present_rewrite_outcome(&stats, false, ms(750), true, Duration::ZERO, ms(750), &Err(QuiesceError::TimedOut));
    record_present_rewrite_outcome(&stats, false, ms(750), true, Duration::ZERO, ms(238), &Ok(2));
    record_present_rewrite_outcome(&stats, false, ms(25), false, Duration::ZERO, Duration::ZERO, &Err(QuiesceError::Disabled));
    record_present_rewrite_outcome(&stats, false, Duration::ZERO, false, ms(2), ms(2), &Err(QuiesceError::TimedOut));
    record_present_rewrite_outcome(&stats, false, Duration::ZERO, false, Duration::ZERO, Duration::ZERO, &Err(QuiesceError::TimedOut));
    record_present_rewrite_outcome(&stats, false, Duration::ZERO, false, Duration::ZERO, Duration::ZERO, &Ok(1));

    let snap = present_rewrite_stats_snapshot(&stats);
    assert_eq!(
        snap,
        PresentRewriteStatsSnapshot {
            nonzero_attempts: 4,
            nonzero_succeeded: 2,
            nonzero_timed_out: 1,
            zero_probes: 2,
            stale_probes: 1,
            sync_skips: 2,
            adaptive_attempts: 2,
            adaptive_succeeded: 1,
            total_wait_us: 1_002_000,
        }
    );
    assert_eq!(
        format_present_drain_stats(snap, 20_000, 1200),
        "present_drain(nonzero=4 ok=2 timeout=1 adaptive=1/2 wait=1002ms[5.0%] backlog=1200ms zero_probes=2 stale_probes=1 sync_skips=2)"
    );
}

#[test]
fn adaptive_present_wait_rev4224_backlog_timeout_cap_credit_and_cooldown() {
    use std::time::{Duration, Instant};
    let t0 = Instant::now();
    let ms = Duration::from_millis;

    // 1. No credit saved up from a 250 s menu (capped at MAX_ADAPTIVE_PRESENT_WAIT_MS = 1500 ms).
    let mut adaptive = PresentAdaptiveState::default();
    adaptive.note_present_enter(t0);
    let t_menu = t0 + ms(250_000);
    adaptive.refill_credit(t_menu);
    assert_eq!(adaptive.credit_ms, MAX_ADAPTIVE_PRESENT_WAIT_MS);

    // 2. backlog 1000 ms -> prewait 1250 ms; < 2 s stays 25 ms gated.
    let mut backoff = EscalateBackoff::default();
    assert_eq!(
        select_adaptive_present_wait_limit(t_menu, Some(ms(1999)), false, 200, None, 200, 1000, &mut adaptive, &mut backoff),
        (ms(25), false)
    );
    backoff = EscalateBackoff::default();
    assert_eq!(
        select_adaptive_present_wait_limit(t_menu, Some(ms(2000)), false, 200, None, 200, 1000, &mut adaptive, &mut backoff),
        (ms(1250), true)
    );

    // 3. Long pre-wait refused after 1 s (cooldown >= 5 s), MUST fall through to 25 ms gated drain!
    assert_eq!(
        select_adaptive_prewait_limit(t_menu + ms(1000), Some(ms(3000)), false, 200, None, 1000, &mut adaptive),
        Duration::ZERO
    );
    assert_eq!(
        select_adaptive_present_wait_limit(t_menu + ms(1000), Some(ms(3000)), false, 200, None, 200, 1000, &mut adaptive, &mut backoff),
        (ms(25), false)
    );

    // 4. After a timeout -> x2 capped at 1500 ms.
    adaptive.adaptive_consecutive_timeouts = 1;
    let t_retry1 = t_menu + ms(10_000);
    assert_eq!(
        select_adaptive_prewait_limit(t_retry1, Some(ms(5000)), false, 200, None, 1000, &mut adaptive),
        ms(MAX_ADAPTIVE_PRESENT_WAIT_MS)
    );

    // 5. Spending one full 1500 ms wait exhausts credit; 10 s later only 1000 ms refilled, so a
    //    second 1500 ms pre-wait is refused (no 250 s menu credit carried over) and falls through to 25 ms!
    adaptive.spend_credit(ms(1500));
    assert_eq!(adaptive.credit_ms, 0);
    assert_eq!(
        select_adaptive_prewait_limit(t_retry1 + ms(10_000), Some(ms(7000)), false, 200, None, 1000, &mut adaptive),
        Duration::ZERO
    );
    assert_eq!(
        select_adaptive_present_wait_limit(t_retry1 + ms(10_000), Some(ms(7000)), false, 200, None, 200, 1000, &mut adaptive, &mut backoff),
        (ms(25), false)
    );

    // 6. When backlog_ms is 0, `last_ok_drain_ms` drives the limit.
    let mut ok_state = PresentAdaptiveState {
        last_ok_drain_ms: 800,
        credit_ms: MAX_ADAPTIVE_PRESENT_WAIT_MS,
        last_credit_at: Some(t0),
        ..Default::default()
    };
    assert_eq!(
        select_adaptive_prewait_limit(t0 + ms(1000), Some(ms(2500)), false, 200, None, 0, &mut ok_state),
        ms(1000) // 800 * 125 / 100 = 1000 ms
    );

    // 7. Explicit UCL_SRV_REWRITE_WAIT_MS disables adaptive pre-wait and overrides gated limit verbatim.
    backoff = EscalateBackoff::default();
    assert_eq!(
        select_adaptive_present_wait_limit(t0 + ms(2000), Some(ms(3000)), false, 200, Some(ms(120)), 200, 5000, &mut ok_state, &mut backoff),
        (ms(120), false)
    );
}

/// Choose the quiescence wait limit for `flush_deferred_srv_rewrites_at_present` with configurable
/// escalation threshold (`UCL_SRV_REWRITE_ESCALATE_MS`, default 200 ms), bounded drain window
/// (`UCL_SRV_REWRITE_WAIT_MS`, default 25 ms), and adaptive exponential backoff
/// (`UCL_SRV_REWRITE_COOLDOWN_MS`, default 200 ms scaling `1x -> 2x -> 4x`).
fn select_present_flush_wait_limit_with_config(
    now: std::time::Instant,
    oldest_age: Option<std::time::Duration>,
    full_wait: bool,
    present_escalate_ms: u64,
    present_wait: std::time::Duration,
    base_cooldown_ms: u64,
    state: &mut EscalateBackoff,
) -> std::time::Duration {
    if full_wait {
        return FULL_REWRITE_WAIT;
    }
    if present_escalate_ms == 0 {
        return std::time::Duration::ZERO;
    }
    let threshold = std::time::Duration::from_millis(present_escalate_ms);
    if !oldest_age.is_some_and(|age| age >= threshold) {
        return std::time::Duration::ZERO;
    }
    let cooldown = effective_present_fast_drain_cooldown_with_base(base_cooldown_ms, state.consecutive_timeouts);
    if state.last_escalated.is_some_and(|prev| now.saturating_duration_since(prev) < cooldown) {
        return std::time::Duration::ZERO;
    }
    state.last_escalated = Some(now);
    present_wait
}

#[cfg(test)]
fn select_present_flush_wait_limit_with_backoff(
    now: std::time::Instant,
    oldest_age: Option<std::time::Duration>,
    full_wait: bool,
    present_escalate_ms: u64,
    state: &mut EscalateBackoff,
) -> std::time::Duration {
    select_present_flush_wait_limit_with_config(
        now,
        oldest_age,
        full_wait,
        present_escalate_ms,
        PRESENT_REWRITE_WAIT,
        PRESENT_FAST_DRAIN_COOLDOWN.as_millis() as u64,
        state,
    )
}

/// Choose the quiescence wait limit for a `PresentX` deferred SRV rewrite drain with adaptive
/// exponential backoff after consecutive timeouts.
#[cfg(test)]
pub(super) fn select_present_rewrite_wait_limit_with_backoff(
    now: std::time::Instant,
    oldest_age: Option<std::time::Duration>,
    full_wait: bool,
    escalate_ms: u64,
    state: &mut EscalateBackoff,
) -> std::time::Duration {
    if full_wait {
        return FULL_REWRITE_WAIT;
    }
    if escalate_ms == 0 {
        return std::time::Duration::ZERO;
    }
    let threshold = std::time::Duration::from_millis(DEFAULT_PRESENT_REWRITE_ESCALATE_MS.max(escalate_ms));
    if !oldest_age.is_some_and(|age| age >= threshold) {
        return std::time::Duration::ZERO;
    }
    let cooldown = effective_present_drain_cooldown(state.consecutive_timeouts);
    if state.last_escalated.is_some_and(|prev| now.saturating_duration_since(prev) < cooldown) {
        return std::time::Duration::ZERO;
    }
    state.last_escalated = Some(now);
    PRESENT_REWRITE_WAIT
}

/// Choose the quiescence wait limit for a mid-frame deferred SRV rewrite flush with adaptive
/// exponential backoff after consecutive escalated timeouts.
pub(super) fn select_rewrite_wait_limit_with_backoff(
    now: std::time::Instant,
    oldest_age: Option<std::time::Duration>,
    full_wait: bool,
    escalate_ms: u64,
    state: &mut EscalateBackoff,
) -> std::time::Duration {
    if full_wait {
        return FULL_REWRITE_WAIT;
    }
    if escalate_ms == 0 {
        return std::time::Duration::ZERO;
    }
    let Some(age) = oldest_age else {
        return std::time::Duration::ZERO;
    };
    if age < std::time::Duration::from_millis(escalate_ms) {
        return std::time::Duration::ZERO;
    }
    let cooldown = effective_escalate_cooldown(state.consecutive_timeouts);
    if state.last_escalated.is_some_and(|prev| now.saturating_duration_since(prev) < cooldown) {
        return std::time::Duration::ZERO;
    }
    state.last_escalated = Some(now);
    ESCALATED_REWRITE_WAIT
}

/// Choose the quiescence wait limit for a deferred SRV rewrite flush (zero-backoff helper).
#[cfg(test)]
pub(super) fn select_rewrite_wait_limit(
    now: std::time::Instant,
    oldest_age: Option<std::time::Duration>,
    full_wait: bool,
    escalate_ms: u64,
    last_escalated: &mut Option<std::time::Instant>,
) -> std::time::Duration {
    let mut state = EscalateBackoff { last_escalated: *last_escalated, consecutive_timeouts: 0 };
    let limit = select_rewrite_wait_limit_with_backoff(now, oldest_age, full_wait, escalate_ms, &mut state);
    *last_escalated = state.last_escalated;
    limit
}

/// Choose the quiescence wait limit for the once-per-frame `PresentX` deferred SRV rewrite drain.
#[cfg(test)]
pub(super) fn select_present_rewrite_wait_limit(
    oldest_age: Option<std::time::Duration>,
    full_wait: bool,
    escalate_ms: u64,
) -> std::time::Duration {
    if full_wait {
        return FULL_REWRITE_WAIT;
    }
    if escalate_ms == 0 {
        return std::time::Duration::ZERO;
    }
    let threshold = std::time::Duration::from_millis(DEFAULT_PRESENT_REWRITE_ESCALATE_MS.max(escalate_ms));
    if oldest_age.is_some_and(|age| age >= threshold) {
        PRESENT_REWRITE_WAIT
    } else {
        std::time::Duration::ZERO
    }
}

/// Snapshot `(waiting_textures, oldest_age_ms)` currently queued in `PENDING_DEFERRED_REWRITES`.
pub(super) fn pending_rewrite_snapshot() -> (usize, u64) {
    if !PENDING_DEFERRED_REWRITES_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return (0, 0);
    }
    PENDING_DEFERRED_REWRITES
        .lock()
        .unwrap()
        .as_ref()
        .map_or((0, 0), |m| {
            let oldest = m.values().min().map_or(0, |t| t.elapsed().as_millis() as u64);
            (m.len(), oldest)
        })
}

/// Placeholder raw keys that materialized and may still have un-rewritten tracked SRVs, and since
/// when.
pub(super) static PENDING_DEFERRED_REWRITES: Mutex<Option<HashMap<usize, std::time::Instant>>> = Mutex::new(None);
pub(super) static PENDING_DEFERRED_REWRITES_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// O(1) check whether any deferred lazy texture currently exists (fast-path guard for hot hooks).
#[inline]
pub(in crate::hle::d3d12x) fn any_deferred() -> bool {
    DEFERRED_LIVE_COUNT.load(std::sync::atomic::Ordering::Relaxed) != 0
}

#[inline]
pub(in crate::hle::d3d12x) fn is_deferred(resource: usize) -> bool {
    if resource == 0 || !any_deferred() {
        return false;
    }
    lock_deferred().as_ref().is_some_and(|m| m.contains_key(&resource))
}

/// Human-readable state of a deferred placeholder key in `DEFERRED` (leaf lock only).
pub(in crate::hle::d3d12x) fn deferred_state_name(resource: usize) -> &'static str {
    if resource == 0 || !any_deferred() {
        return "none";
    }
    lock_deferred()
        .as_ref()
        .and_then(|m| m.get(&resource))
        .map_or("none", |e| {
            if e.materialized.is_some() {
                "materialized"
            } else if e.ever_materialized {
                "ended"
            } else {
                "never"
            }
        })
}

/// Default-off diagnostic switch (`UCL_CHECK_DEFERRED_PLACEHOLDER=1`): right before PC runtime
/// copy / resolve / barrier calls, verify no resource pointer is still a deferred placeholder key
/// in `DEFERRED` (log first 8 per site / 32 total with state, real/native PC descs, and backtrace).
#[inline]
pub(in crate::hle::d3d12x) fn check_deferred_placeholder_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_CHECK_DEFERRED_PLACEHOLDER").is_ok_and(|v| v.trim() == "1"))
}

static CHECK_PLACEHOLDER_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CHECK_PLACEHOLDER_SITES: Mutex<Option<HashMap<&'static str, u64>>> = Mutex::new(None);

/// Diagnostic check for `UCL_CHECK_DEFERRED_PLACEHOLDER=1`: if `ptr` is a key in `DEFERRED`,
/// count the hit per `site` and log the first 8 per site (up to 32 total) with state, kind,
/// real/native PC descs, and a captured backtrace. Drops all locks before calling COM or capturing.
pub(in crate::hle::d3d12x) unsafe fn check_pc_resource_not_placeholder(
    site: &'static str,
    list_type: i32,
    role: &'static str,
    ptr: usize,
) {
    if !check_deferred_placeholder_enabled() || ptr == 0 || !any_deferred() {
        return;
    }
    let info = {
        let g = lock_deferred();
        let Some(e) = g.as_ref().and_then(|m| m.get(&ptr)) else {
            return;
        };
        let state = if e.materialized.is_some() {
            "materialized"
        } else if e.ever_materialized {
            "ended"
        } else {
            "never"
        };
        let kind = if e.is_castable_alias {
            "castable_alias"
        } else if e.prefer_small_tex {
            "small_tex"
        } else if e.prefer_committed {
            "small_committed"
        } else {
            "large_reserved"
        };
        let mat_ptr = e.materialized.as_ref().map_or(0usize, |r| r.as_raw() as usize);
        (state, kind, e.desc, mat_ptr)
    };
    let (state, kind, real_desc, mat_ptr) = info;
    let total_n = CHECK_PLACEHOLDER_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let site_n = {
        let mut g = CHECK_PLACEHOLDER_SITES.lock().unwrap();
        let c = g.get_or_insert_with(HashMap::new).entry(site).or_insert(0);
        *c += 1;
        *c
    };
    if site_n <= 8 && total_n <= 32 {
        // Call native `ID3D12Resource::GetDesc` (slot 10) via `orig_fn` so hooked `res_get_desc`
        // cannot mask the true underlying PC placeholder dimensions (e.g. 4x4 vs 1x1).
        let pc_desc = {
            let native_fn = super::super::real::orig_fn(ptr as *mut c_void, 10);
            if native_fn != 0 {
                let f: unsafe extern "system" fn(*mut c_void, *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC =
                    std::mem::transmute(native_fn);
                let mut d = D3D12_RESOURCE_DESC::default();
                f(ptr as *mut c_void, &mut d);
                Some((d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0))
            } else {
                None
            }
        };
        let bt = std::backtrace::Backtrace::force_capture();
        crate::xlog_warn!(
            "CHECK_DEFERRED_PLACEHOLDER hit #{site_n} (total #{total_n}) tid={:?} site={site} list_type={list_type} role={role} ptr={ptr:#x} mat={mat_ptr:#x} kind={kind} state={state} real={}x{}x{} mips={} fmt={} pc={pc_desc:?}\n{bt}",
            std::thread::current().id(),
            real_desc.Width,
            real_desc.Height,
            real_desc.DepthOrArraySize,
            real_desc.MipLevels,
            real_desc.Format.0,
        );
    }
}

pub(in crate::hle::d3d12x) fn check_deferred_placeholder_summary() -> Option<String> {
    let total = CHECK_PLACEHOLDER_TOTAL.load(std::sync::atomic::Ordering::Relaxed);
    if total == 0 {
        return None;
    }
    let mut parts: Vec<String> = CHECK_PLACEHOLDER_SITES
        .lock()
        .unwrap()
        .as_ref()
        .map(|m| {
            let mut kv: Vec<_> = m.iter().map(|(&k, &v)| (k, v)).collect();
            kv.sort_by_key(|&(k, _)| k);
            kv.into_iter().map(|(k, v)| format!("{k}={v}")).collect()
        })
        .unwrap_or_default();
    if parts.is_empty() {
        parts.push(format!("total={total}"));
    }
    Some(format!("placeholder_check_hits={total} [{}]", parts.join(", ")))
}

/// Non-blocking deferred lookup for `texture_is_known_unaliased`:
/// - `None`: lock contention, unmaterialized placeholder, castable-alias placeholder, or
///   non-reserved (committed / L0) materialized entry -> caller MUST fail closed (`false`).
/// - `Some(None)`: `resource` is not in `DEFERRED` (use `resource` directly for `ARENA_OF`/`PAGES`).
/// - `Some(Some(real_raw))`: `resource` is a materialized reserved deferred entry whose backing
///   `ID3D12Resource*` in `PAGES::targets` is `real_raw`.
pub(super) fn try_resolve_deferred_for_unaliased(resource: usize) -> Option<Option<usize>> {
    if resource == 0 || !any_deferred() {
        return Some(None);
    }
    let g = DEFERRED.try_lock().ok()?;
    let Some(m) = g.as_ref() else {
        return Some(None);
    };
    let Some(e) = m.get(&resource) else {
        return Some(None);
    };
    if e.is_castable_alias || !e.materialized_reserved {
        return None;
    }
    let real_raw = e.materialized.as_ref()?.as_raw() as usize;
    if real_raw == 0 {
        return None;
    }
    Some(Some(real_raw))
}

pub(super) fn is_unmaterialized_deferred(resource: usize) -> bool {
    if resource == 0 || !any_deferred() {
        return false;
    }
    DEFERRED.lock().unwrap().as_ref().is_some_and(|m| m.get(&resource).is_some_and(|e| e.materialized.is_none()))
}

/// Whether `resource` is a small deferred texture (`UCL_VRAM_DEFERRED_SMALL_MIN_KB`), deferred or
/// already committed. Its memory is never the title's shared pages: it is not in
/// `PLACED_TEXTURES`, and `title_textures` keeps it like a committed texture of no size of its
/// own while deferred (its committed bytes are `deferred_small_committed_bytes_for`'s).
pub(in crate::hle::d3d12x) fn is_small_deferred(resource: usize) -> bool {
    if resource == 0 || !any_deferred() {
        return false;
    }
    lock_deferred().as_ref().is_some_and(|m| m.get(&resource).is_some_and(|e| e.prefer_committed || e.prefer_small_tex))
}

/// Whether `resource` is a deferred `small_tex` entry (`UCL_DEFER_SMALL_TEX=1`).
pub(in crate::hle::d3d12x) fn is_small_tex_deferred(resource: usize) -> bool {
    if resource == 0 || !any_deferred() {
        return false;
    }
    lock_deferred().as_ref().is_some_and(|m| m.get(&resource).is_some_and(|e| e.prefer_small_tex))
}

pub(super) fn target_mapped_bytes(t: &Target) -> u64 {
    if !t.mapped {
        return 0;
    }
    let tiles = (t.used.len() + t.used_extra.len()) as u64
        + t.levels.as_ref().map_or(0, |l| l.mapped_tiles());
    tiles.saturating_mul(PAGE as u64)
}

fn target_mapped_bytes_in_pages(resource: usize) -> Option<u64> {
    let g = PAGES.lock().unwrap();
    for pages in g.values().flatten() {
        if let Some(t) = pages.targets.get(&resource) {
            return Some(target_mapped_bytes(t));
        }
    }
    None
}

/// Pure core for `pages_exclusive_and_unique_bytes`: given target tile lists and page user counts,
/// returns `(exclusive_bytes, unique_mapped_bytes)` where:
/// - `unique_mapped_bytes` counts each distinct page mapped by at least one target in the set once
///   (never double-counting a shared page across `SAME_VA` entries),
/// - `exclusive_bytes` counts only distinct pages whose total `Page.users` are completely accounted
///   for by the queried target set (so releasing the set drops `users` to 0 and parks them idle).
pub(super) fn count_pages_exclusive_and_unique<'a, I>(
    targets: I,
    page_users: impl Fn(usize) -> Option<u32>,
    extra_users: impl Fn((usize, usize)) -> Option<u32>,
) -> (u64, u64)
where
    I: IntoIterator<Item = (&'a [usize], &'a [(usize, usize)])>,
{
    let mut page_refs: HashMap<usize, u32> = HashMap::new();
    let mut extra_refs: HashMap<(usize, usize), u32> = HashMap::new();
    for (used, used_extra) in targets {
        for &a in used {
            *page_refs.entry(a).or_insert(0) += 1;
        }
        for &k in used_extra {
            *extra_refs.entry(k).or_insert(0) += 1;
        }
    }
    let mut unique_tiles = 0u64;
    let mut exclusive_tiles = 0u64;
    for (a, refs) in page_refs {
        unique_tiles += 1;
        if page_users(a).is_some_and(|users| users <= refs) {
            exclusive_tiles += 1;
        }
    }
    for (k, refs) in extra_refs {
        unique_tiles += 1;
        if extra_users(k).is_some_and(|users| users <= refs) {
            exclusive_tiles += 1;
        }
    }
    (
        exclusive_tiles.saturating_mul(PAGE as u64),
        unique_tiles.saturating_mul(PAGE as u64),
    )
}

/// Exact `(exclusive_bytes, unique_mapped_bytes)` across the deduplicated set of `target_keys`
/// currently live in `PAGES`. Called strictly outside `MADE`.
pub(in crate::hle::d3d12x) fn pages_exclusive_and_unique_bytes(target_keys: &[usize]) -> (u64, u64) {
    if target_keys.is_empty() {
        return (0, 0);
    }
    let unique_keys: HashSet<usize> = target_keys.iter().copied().filter(|&k| k != 0).collect();
    if unique_keys.is_empty() {
        return (0, 0);
    }
    let g = PAGES.lock().unwrap();
    let mut total_excl = 0u64;
    let mut total_unique = 0u64;
    for pages in g.values().flatten() {
        let mut slices: Vec<(&[usize], &[(usize, usize)])> = Vec::new();
        for &key in &unique_keys {
            let Some(t) = pages.targets.get(&key).filter(|t| t.mapped) else { continue };
            if !t.used.is_empty() || !t.used_extra.is_empty() {
                slices.push((&t.used, &t.used_extra));
            }
            if let Some(lv) = &t.levels {
                for (k, grp) in lv.groups.iter().enumerate() {
                    if grp.3 {
                        let (ref u, ref ue) = lv.group_tiles[k];
                        if !u.is_empty() || !ue.is_empty() {
                            slices.push((u, ue));
                        }
                    }
                }
            }
        }
        if !slices.is_empty() {
            let (excl, uniq) = count_pages_exclusive_and_unique(
                slices,
                |a| pages.pages.get(&a).map(|p| p.users),
                |k| pages.extra_pages.get(&k).map(|p| p.users),
            );
            total_excl = total_excl.saturating_add(excl);
            total_unique = total_unique.saturating_add(uniq);
        }
    }
    (total_excl, total_unique)
}

/// Backing kind (`true` = committed, `false` = paged reserved) and currently mapped/resident bytes
/// of a materialized deferred texture (`None` while unmaterialized or not deferred).
pub(in crate::hle::d3d12x) fn deferred_materialized_backing_of(resource: usize) -> Option<(bool, u64)> {
    if resource == 0 || !any_deferred() {
        return None;
    }
    let resolved = {
        let d = DEFERRED.lock().unwrap();
        let entry = d.as_ref()?.get(&resource)?;
        if entry.is_castable_alias {
            return None;
        }
        let mat = entry.materialized.as_ref()?;
        if entry.prefer_small_tex && !entry.materialized_reserved {
            let bytes = super::super::small_tex::placed_bytes_of(mat.as_raw() as usize)
                .unwrap_or(entry.committed_bytes);
            return Some((false, bytes));
        }
        let committed = entry.prefer_committed || !entry.materialized_reserved;
        if committed {
            let bytes = if entry.committed_bytes != 0 { entry.committed_bytes } else { entry.deferred_bytes };
            return Some((true, bytes));
        }
        mat.as_raw() as usize
    };
    Some((false, target_mapped_bytes_in_pages(resolved).unwrap_or(0)))
}

/// Currently mapped page-pool bytes of a non-deferred placed `vram` texture (counts actually
/// mapped pages / level groups rather than full virtual resource size).
pub(in crate::hle::d3d12x) fn target_pages_bytes_of(resource: usize) -> Option<u64> {
    if resource == 0 || !is_placed_texture(resource) {
        return None;
    }
    target_mapped_bytes_in_pages(resource)
}

/// Committed bytes and count of the live small deferred textures of `device` that got their real
/// resource (for `memory_report`'s "tracked committed sampled textures").
pub(in crate::hle::d3d12x) fn deferred_small_committed_stats_for(device: usize) -> (u64, u64) {
    if !any_deferred() {
        return (0, 0);
    }
    DEFERRED.lock().unwrap().as_ref().map_or((0, 0), |m| {
        m.values()
            .filter(|e| e.dev_key == device && e.prefer_committed && !e.prefer_small_tex && e.materialized.is_some() && !e.materialized_reserved && !e.materialized_l0)
            .fold((0u64, 0u64), |(bytes, count), e| (bytes.saturating_add(e.committed_bytes), count.saturating_add(1)))
    })
}

/// Committed bytes of the live small deferred textures of `device` that got their real resource
/// (for `memory_report`'s "tracked committed sampled textures").
pub(in crate::hle::d3d12x) fn deferred_small_committed_bytes_for(device: usize) -> u64 {
    deferred_small_committed_stats_for(device).0
}

/// Committed bytes and count of live large deferred fallback textures on `device` (materialized
/// as non-L0 committed DEFAULT resources instead of reserved tiled resources).
pub(in crate::hle::d3d12x) fn deferred_fallback_committed_stats_for(device: usize) -> (u64, u64) {
    if !any_deferred() {
        return (0, 0);
    }
    DEFERRED.lock().unwrap().as_ref().map_or((0, 0), |m| {
        m.values()
            .filter(|e| {
                e.dev_key == device
                    && !e.prefer_committed
                    && !e.prefer_small_tex
                    && !e.is_castable_alias
                    && e.materialized.is_some()
                    && !e.materialized_reserved
                    && !e.materialized_l0
            })
            .fold((0u64, 0u64), |(bytes, count), e| (bytes.saturating_add(e.committed_bytes), count.saturating_add(1)))
    })
}

/// Live materialized non-L0 `prefer_committed` entries `(placeholder, committed_bytes)` on `device`.
pub(in crate::hle::d3d12x) fn deferred_small_committed_entries_for(device: usize) -> Vec<(usize, u64)> {
    if device == 0 || !any_deferred() {
        return Vec::new();
    }
    DEFERRED.lock().unwrap().as_ref().map_or(Vec::new(), |m| {
        m.iter()
            .filter(|(_, e)| {
                e.dev_key == device
                    && e.prefer_committed
                    && !e.prefer_small_tex
                    && e.materialized.is_some()
                    && !e.materialized_l0
            })
            .map(|(&placeholder, e)| (placeholder, e.committed_bytes))
            .collect()
    })
}

/// Transition states that write the texture: all its levels get pages when it materializes.
pub(in crate::hle::d3d12x) const DEFERRED_WRITE_STATES: u32 = (D3D12_RESOURCE_STATE_RENDER_TARGET.0
    | D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0
    | D3D12_RESOURCE_STATE_DEPTH_WRITE.0
    | D3D12_RESOURCE_STATE_STREAM_OUT.0
    | D3D12_RESOURCE_STATE_COPY_DEST.0
    | D3D12_RESOURCE_STATE_RESOLVE_DEST.0) as u32;

/// How a transition barrier (`flags`, `subresource`, `before` → `after`) that materializes a
/// deferred texture is counted. Every transition materializes it: the real resource then sees
/// all of the title's transitions, so its state stays the one `title_textures` uploads from.
pub(in crate::hle::d3d12x) fn barrier_why(flags: u32, subresource: u32, before: u32, after: u32) -> MaterializeWhy {
    if flags == 0 && subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES && (before | after) & DEFERRED_WRITE_STATES == 0 {
        MaterializeWhy::BarrierReadOnly
    } else {
        MaterializeWhy::Barrier
    }
}

/// True `D3D12_RESOURCE_DESC` of a deferred placeholder (both before and after materialization)
/// for hooked `ID3D12Resource::GetDesc` / `GetDesc1`.
pub(in crate::hle::d3d12x) fn deferred_desc(resource: usize) -> Option<D3D12_RESOURCE_DESC> {
    if resource == 0 || !any_deferred() {
        return None;
    }
    DEFERRED.lock().unwrap().as_ref()?.get(&resource).map(|e| e.desc)
}

/// Real materialized `ID3D12Resource` behind `resource`, or `None` if not deferred or still on its
/// 4x4 placeholder.
/// Whether the next upload of deferred texture `resource` must be of all of it whatever pages were
/// written: it has no real resource yet (getting one sends all of it), or it got one other than by
/// an upload (`DeferredEntry::whole_upload_due`).
pub(in crate::hle::d3d12x) fn deferred_upload_whole(resource: usize) -> bool {
    if resource == 0 || !any_deferred() {
        return false;
    }
    lock_deferred().as_ref().and_then(|m| m.get(&resource)).is_some_and(|e| e.materialized.is_none() || e.whole_upload_due)
}

/// All of deferred texture `resource` is going up (`deferred_upload_whole` is answered).
pub(in crate::hle::d3d12x) fn deferred_uploaded_whole(resource: usize) {
    if resource == 0 || !any_deferred() {
        return;
    }
    if let Some(e) = lock_deferred().as_mut().and_then(|m| m.get_mut(&resource)) {
        e.whole_upload_due = false;
        e.fallback_uploaded = true;
    }
}

pub(in crate::hle::d3d12x) fn materialized_resource(resource: usize) -> Option<ID3D12Resource> {
    if resource == 0 || !any_deferred() {
        return None;
    }
    lock_deferred().as_ref()?.get(&resource)?.materialized.clone()
}

/// Whether a deferred entry has materialized as a reserved resource (`Some(true)`), as a committed
/// resource (`Some(false)`), or is not yet materialized / not deferred (`None`): for tests.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn materialized_is_reserved(resource: usize) -> Option<bool> {
    if resource == 0 || !any_deferred() {
        return None;
    }
    DEFERRED
        .lock()
        .unwrap()
        .as_ref()?
        .get(&resource)
        .filter(|e| e.materialized.is_some())
        .map(|e| e.materialized_reserved)
}

/// Current live lazy-level reserved texture count (`LEVEL_STATS[0]`): for tests.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn lazy_level_live_count() -> u64 {
    LEVEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a below-threshold sampled texture is eligible for the opt-in small deferred→committed
/// path (`UCL_VRAM_DEFERRED_SMALL_MIN_KB`): only read-only single-sampled 2D textures without
/// target flags, clear value, or page aliasing whose console size is at least `small_min`, and
/// not one `small_tex` would put on 4 KiB units (`fits_small_tex`, asked last: it asks the
/// driver): committed on its own it would take 64 KiB or more.
#[allow(clippy::too_many_arguments)]
pub(super) fn deferred_small_eligible(
    reason: super::super::title_textures::CommittedReason,
    small_min: Option<u64>,
    desc: &D3D12_RESOURCE_DESC,
    console_bytes: Option<u64>,
    effective_lazy: bool,
    has_clear: bool,
    aliases: bool,
    fits_small_tex: impl FnOnce() -> bool,
) -> bool {
    if reason != super::super::title_textures::CommittedReason::BelowThreshold {
        return false;
    }
    let Some(min_bytes) = small_min.filter(|&m| m > 0) else {
        return false;
    };
    effective_lazy
        && !has_clear
        && !aliases
        && console_bytes.is_some_and(|b| b >= min_bytes)
        && deferred_placeholder_desc(desc).is_some()
        && !fits_small_tex()
}

/// Build the 4x4 1-mip placeholder `D3D12_RESOURCE_DESC` for a read-only single-sampled 2D texture
/// (`array = 6` when the real texture has >= 6 slices so cube/cube-array SRVs stay valid, else `1`).
///
/// Intentionally stays `4x4` even for `1x1..3x3` non-BCn textures so any accidental copy to/from an
/// unresolved placeholder fails loudly with D3D12 Error #858 on PC instead of silently copying zeros.
pub(super) fn deferred_placeholder_desc(real_desc: &D3D12_RESOURCE_DESC) -> Option<D3D12_RESOURCE_DESC> {
    if real_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || real_desc.SampleDesc.Count != 1
        || real_desc.Flags != D3D12_RESOURCE_FLAG_NONE
        || real_desc.DepthOrArraySize == 0
    {
        return None;
    }
    let array_size = if real_desc.DepthOrArraySize >= 6 { 6 } else { 1 };
    Some(D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 4,
        Height: 4,
        DepthOrArraySize: array_size,
        MipLevels: 1,
        Format: real_desc.Format,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    })
}

/// Clamp an SRV description to the geometry of a 4x4 1-mip placeholder texture (`placeholder_array`
/// slices: 1 or 6), preserving format, component mapping, and plane slice. Returns `None` if the
/// view dimension cannot be safely represented on the placeholder (caller materializes on demand).
pub(super) fn clamp_deferred_srv_desc(
    real_desc: &D3D12_RESOURCE_DESC,
    placeholder_array: u16,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    match desc {
        None => {
            if real_desc.DepthOrArraySize > 1 {
                Some(D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: real_desc.Format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                            MostDetailedMip: 0,
                            MipLevels: 1,
                            FirstArraySlice: 0,
                            ArraySize: 1,
                            PlaneSlice: 0,
                            ResourceMinLODClamp: 0.0,
                        },
                    },
                })
            } else {
                Some(D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: real_desc.Format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV {
                            MostDetailedMip: 0,
                            MipLevels: 1,
                            PlaneSlice: 0,
                            ResourceMinLODClamp: 0.0,
                        },
                    },
                })
            }
        }
        Some(v) => {
            let mut out = *v;
            if out.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN {
                out.Format = real_desc.Format;
            }
            match out.ViewDimension {
                D3D12_SRV_DIMENSION_TEXTURE2D => {
                    let plane = unsafe { v.Anonymous.Texture2D.PlaneSlice };
                    out.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        PlaneSlice: plane,
                        ResourceMinLODClamp: 0.0,
                    };
                    Some(out)
                }
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                    let plane = unsafe { v.Anonymous.Texture2DArray.PlaneSlice };
                    out.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        FirstArraySlice: 0,
                        ArraySize: 1,
                        PlaneSlice: plane,
                        ResourceMinLODClamp: 0.0,
                    };
                    Some(out)
                }
                D3D12_SRV_DIMENSION_TEXTURECUBE => {
                    if placeholder_array < 6 {
                        return None;
                    }
                    out.Anonymous.TextureCube = D3D12_TEXCUBE_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        ResourceMinLODClamp: 0.0,
                    };
                    Some(out)
                }
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                    if placeholder_array < 6 {
                        return None;
                    }
                    out.Anonymous.TextureCubeArray = D3D12_TEXCUBE_ARRAY_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        First2DArrayFace: 0,
                        NumCubes: 1,
                        ResourceMinLODClamp: 0.0,
                    };
                    Some(out)
                }
                _ => None,
            }
        }
    }
}

/// How `dev_create_srv_inner` should handle `res` while holding `TRACKED_SRV_WRITES`.
pub(in crate::hle::d3d12x) enum DeferredSrvAction {
    NotDeferred,
    Materialized(ID3D12Resource),
    Deferred(D3D12_SHADER_RESOURCE_VIEW_DESC),
    NeedMaterialize,
}

/// Count of new SRVs created on an already-ended deferred placeholder (`rev#4223`).
static SRV_ON_ENDED_PLACEHOLDER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Total new SRVs created on an already-ended deferred placeholder.
pub(in crate::hle::d3d12x) fn srv_on_ended_placeholder_count() -> u64 {
    SRV_ON_ENDED_PLACEHOLDER.load(std::sync::atomic::Ordering::Relaxed)
}

/// True iff `resource` is a deferred entry that previously materialized and was later ended
/// (`materialized.is_none() && ever_materialized`).
pub(in crate::hle::d3d12x) fn is_deferred_ended(resource: usize) -> bool {
    if resource == 0 || !any_deferred() {
        return false;
    }
    lock_deferred()
        .as_ref()
        .and_then(|m| m.get(&resource))
        .is_some_and(|e| e.materialized.is_none() && e.ever_materialized)
}

/// Inspect `resource` under `TRACKED_SRV_WRITES` so `CreateShaderResourceView` is serialized with
/// concurrent materialization (`materialize_deferred` sets `materialized` under the same lock).
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::hle::d3d12x) fn resolve_deferred_for_srv(
    resource: usize,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
) -> DeferredSrvAction {
    resolve_deferred_for_srv_counting(resource, desc, true)
}

/// Like [`resolve_deferred_for_srv`], optionally skipping incrementing `SRV_ON_ENDED_PLACEHOLDER`
/// on post-materialization retry checks.
pub(in crate::hle::d3d12x) fn resolve_deferred_for_srv_counting(
    resource: usize,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    count_ended: bool,
) -> DeferredSrvAction {
    if resource == 0 || !any_deferred() {
        return DeferredSrvAction::NotDeferred;
    }
    let g = DEFERRED.lock().unwrap();
    let Some(entry) = g.as_ref().and_then(|m| m.get(&resource)) else {
        return DeferredSrvAction::NotDeferred;
    };
    let mip_mask = srv_mip_mask_for_desc(entry.desc.MipLevels, desc);
    if mip_mask != 0 {
        entry.fallback_srv_mip_mask.fetch_or(mip_mask, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some(real_res) = &entry.materialized {
        return DeferredSrvAction::Materialized(real_res.clone());
    }
    if entry.ever_materialized {
        if count_ended {
            SRV_ON_ENDED_PLACEHOLDER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        return DeferredSrvAction::NeedMaterialize;
    }
    match clamp_deferred_srv_desc(&entry.desc, entry.placeholder_array, desc) {
        Some(clamped) => DeferredSrvAction::Deferred(clamped),
        None => DeferredSrvAction::NeedMaterialize,
    }
}

/// Collect unmaterialized deferred placeholder keys on `dev_key` whose title-memory pages overlap
/// `target_keys` (physical page homes and/or canonical page-aligned VAs). Preserves `DEFERRED` as
/// a strict leaf lock by copying only small metadata inside the lock and resolving physical homes
/// after releasing it.
pub(super) fn overlapping_deferred_placeholders(dev_key: usize, target_keys: &HashSet<usize>) -> Vec<usize> {
    if !any_deferred() || target_keys.is_empty() {
        return Vec::new();
    }
    let candidates: Vec<(usize, usize, Option<u64>)> = {
        let g = lock_deferred();
        match g.as_ref() {
            Some(m) => m
                .iter()
                .filter(|(_, e)| e.dev_key == dev_key && e.materialized.is_none() && !e.prefer_small_tex)
                .map(|(&k, e)| (k, e.va, e.console_bytes))
                .collect(),
            None => Vec::new(),
        }
    };
    let mut hits = Vec::new();
    let mut home_scratch = crate::hle::kernelx::PageHomeScratch::default();
    for (key, va, console_bytes) in candidates {
        let raw_va = deferred_raw_va(key).unwrap_or(va);
        let first = va & !(PAGE - 1);
        let raw_first = if raw_va == va { first } else { raw_va & !(PAGE - 1) };
        let bytes = console_bytes
            .and_then(|b| usize::try_from(b).ok())
            .filter(|&b| b > 0)
            .unwrap_or(PAGE);
        let end = va.saturating_add(bytes);
        let count = end.saturating_sub(first).div_ceil(PAGE);
        if count == 0 {
            continue;
        }
        let overlaps = home_scratch.with_homes(raw_first, first, count, |keys| {
            keys.iter().enumerate().any(|(i, &k)| {
                let a = first.saturating_add(i.saturating_mul(PAGE));
                target_keys.contains(&k) || (k != a && target_keys.contains(&a))
            })
        });
        if overlaps {
            hits.push(key);
        }
    }
    hits
}

/// Estimate 2 MiB sparse VA blocks saved by keeping one texture on the shared placeholder heap.
fn estimated_2m_blocks(desc: &D3D12_RESOURCE_DESC, console_bytes: Option<u64>) -> u64 {
    let bytes = console_bytes
        .or_else(|| least_texture_bytes(desc))
        .unwrap_or(PAGE as u64)
        .max(PAGE as u64);
    bytes.div_ceil(2 << 20)
}

/// Materialize the real reserved (or fallback committed) `ID3D12Resource` behind deferred
/// placeholder `placeholder_raw`. Safe to call concurrently from multiple threads; never holds
/// locks across D3D12 resource creation or OOM reclamation. When `map_all` is true (e.g. GPU
/// writes / non-SRV operations), all mip levels are immediately backed with pages. `why` is
/// counted only by the call that creates the real resource.
pub(in crate::hle::d3d12x) unsafe fn materialize_deferred(placeholder_raw: usize, map_all: bool, why: MaterializeWhy) -> Option<ID3D12Resource> {
    materialize_deferred_inner(placeholder_raw, map_all, why, false).map(|(r, _)| r)
}

/// Materialize a deferred texture for a GPU copy/resolve destination, recording whether the copy
/// was partial or whole. Partial copies into non-aliased backing request a whole CPU upload before
/// the list executes so recycled pool tiles cannot leak outside the written box on readback.
pub(in crate::hle::d3d12x) unsafe fn materialize_deferred_gpu_write(
    placeholder_raw: usize,
    partial: bool,
) -> Option<ID3D12Resource> {
    let (res, won) = materialize_deferred_inner(placeholder_raw, true, MaterializeWhy::GpuWrite, partial)?;
    if won {
        if partial {
            DEFERRED_GPU_WRITE_PARTIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            DEFERRED_GPU_WRITE_WHOLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    Some(res)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn force_small_tex_oom_backoff_for_test(placeholder_raw: usize) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let rec_ep = local_budget::reclaim_open_epoch();
    let free_ep = super::super::small_tex::free_epoch();
    if let Some(entry) = lock_deferred().as_mut().and_then(|m| m.get_mut(&placeholder_raw)) {
        entry.oom_retry_after = Some((until, rec_ep, free_ep));
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn register_deferred_for_test(
    placeholder_raw: usize,
    dev_key: usize,
    va: usize,
    desc: D3D12_RESOURCE_DESC,
    initial_state: u32,
    deferred_bytes: u64,
) {
    let mut d = DEFERRED.lock().unwrap();
    d.get_or_insert_with(HashMap::new).insert(
        placeholder_raw,
        DeferredEntry {
            dev_key,
            va,
            desc,
            initial_state,
            console_bytes: Some(deferred_bytes),
            placeholder_array: if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { desc.DepthOrArraySize.max(1) },
            prefer_committed: false,
            prefer_small_tex: false,
            is_castable_alias: false,
            ever_materialized: false,
            ended_saved_bytes: 0,
            oom_retry_after: None,
            deferred_bytes,
            committed_bytes: 0,
            materialized: None,
            materialized_reserved: false,
            materialized_l0: false,
            texels: None,
            touch_mask: 0,
            min_srv_mip: None,
            whole_upload_due: false,
            fallback_reason: None,
            fallback_uploaded: false,
            fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
        },
    );
    DEFERRED_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    DEFERRED_LIVE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn clear_small_tex_oom_backoff_for_test(placeholder_raw: usize) {
    if let Some(entry) = lock_deferred().as_mut().and_then(|m| m.get_mut(&placeholder_raw)) {
        entry.oom_retry_after = None;
    }
}

unsafe fn materialize_deferred_inner(
    placeholder_raw: usize,
    map_all: bool,
    why: MaterializeWhy,
    _partial_gpu_write: bool,
) -> Option<(ID3D12Resource, bool)> {
    if placeholder_raw == 0 || !any_deferred() {
        return None;
    }
    let (dev_key, va, desc, initial_state, console_bytes, prefer_committed, prefer_small_tex, deferred_bytes, initial_min_srv_mip) = {
        let g = lock_deferred();
        let entry = g.as_ref()?.get(&placeholder_raw)?;
        if let Some(real_res) = &entry.materialized {
            let cloned = real_res.clone();
            let was_reserved = entry.materialized_reserved;
            let mips = entry.desc.MipLevels.max(1) as u32;
            let array = if entry.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                1
            } else {
                entry.desc.DepthOrArraySize.max(1) as u32
            };
            drop(g);
            if map_all && was_reserved {
                let fresh = map_levels(&cloned, None);
                if !fresh.is_empty() {
                    mark_owed_levels(placeholder_raw, mips, array, &fresh);
                }
            }
            // `rev#4207` #6: reads before the first write trigger an ordinary upload so owed
            // subresources are initialized before a read-only view/copy samples recycled tiles.
            if !matches!(why, MaterializeWhy::GpuWrite | MaterializeWhy::Upload | MaterializeWhy::CpuWrite)
                && has_owed_init(placeholder_raw)
            {
                super::super::title_textures::requeue_materialized(placeholder_raw);
            }
            return Some((cloned, false));
        }
        if entry.prefer_small_tex {
            if let Some((until, rec_ep, free_ep)) = entry.oom_retry_after {
                if std::time::Instant::now() < until
                    && local_budget::reclaim_open_epoch() == rec_ep
                    && super::super::small_tex::free_epoch() == free_ep
                {
                    return None;
                }
            }
        }
        (
            entry.dev_key,
            entry.va,
            entry.desc,
            entry.initial_state,
            entry.console_bytes,
            entry.prefer_committed,
            entry.prefer_small_tex,
            entry.deferred_bytes,
            entry.min_srv_mip,
        )
    };
    let _deferred = part(Part::Deferred);
    let d_ptr = dev_key as *mut c_void;
    let dev = ID3D12Device::from_raw_borrowed(&d_ptr)?;

    // 1. For large deferred textures (`!prefer_committed`), or any deferred texture that now
    //    aliases live shared `Pages` (e.g. a GPU-owned target placed on overlapping pages after
    //    this sampled texture was deferred), try unadopted `CreateReservedResource` + `Pages`
    //    registration. Small non-aliasing below-threshold textures skip reserved creation and
    //    materialize directly as `CreateCommittedResource` so they stay buddy-packed and never
    //    consume a 2 MiB VA block or increment `LEVEL_STATS[0]`.
    let raw_va = deferred_raw_va(placeholder_raw).unwrap_or(va);
    let aliases_existing = {
        let g = lock_pages();
        g.get(&dev_key)
            .and_then(Option::as_ref)
            .is_some_and(|pages| aliases_gpu_pages_for(raw_va, va, console_bytes, &pages.pages, &pages.gpu_pages))
    };
    let mut created_reserved: Option<ID3D12Resource> = None;
    let mut reserved_lazy_levels = false;
    let mut materialized_ranges: Option<Vec<(usize, usize)>> = None;
    let mut budget_refused_bind = false;
    let est = deferred_bytes.max(64 << 10);
    let force_proactive_small_l0 =
        prefer_committed && super::super::small_tex::is_always_proactive_l0_spill();
    let soft_l0_spill = !aliases_existing
        && local_budget::all_default_enabled()
        && local_budget::any_active()
        && local_budget::prefer_soft_l0_for_cold_texture_with_proactive(
            dev,
            desc.Flags,
            est,
            force_proactive_small_l0,
        );
    if soft_l0_spill && local_budget::local_pressure_active() {
        local_budget::request_async_reclaim(dev, est, false);
    }
    let mut fallback_reason: Option<DeferredFallbackReason> = if soft_l0_spill {
        Some(DeferredFallbackReason::SoftL0Spill)
    } else {
        None
    };
    if !soft_l0_spill && ((!prefer_committed && !prefer_small_tex) || aliases_existing) {
        let tiled = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, ..desc };
        let try_create_reserved = || -> Result<ID3D12Resource, i32> {
            #[cfg(test)]
            if let Some(hr) = TEST_FORCE_RESERVED_REFUSE_HR.with(|c| c.get()) {
                return Err(hr);
            }
            super::super::real::native_create_reserved_resource(dev, &tiled, initial_state)
        };
        let mut res_attempt = within(Part::Driver, try_create_reserved);
        if res_attempt == Err(windows::Win32::Foundation::E_OUTOFMEMORY.0) {
            let again = || within(Part::Driver, try_create_reserved);
            if let Some(r) = reclaim_and_retry_as(dev, dev_key, OomClass::Deferred, OomCaller::Deferred, again, |r| r.is_ok()) {
                res_attempt = r;
            }
        }
        if let Err(hr) = &res_attempt {
            fallback_reason = Some(DeferredFallbackReason::ReservedCreateRefused(*hr));
        }
        if let Ok(real_res) = res_attempt {
            let mips = if desc.MipLevels > 0 { desc.MipLevels as u32 } else { real_res.GetDesc().MipLevels.max(1) as u32 };
            let mut total = 0u32;
            let mut levels = if map_all || aliases_existing {
                within(Part::Driver, || dev.GetResourceTiling(&real_res, Some(&mut total), None, None, None, 0, std::ptr::null_mut()));
                None
            } else if desc.DepthOrArraySize > 1 {
                within(Part::Driver, || dev.GetResourceTiling(&real_res, Some(&mut total), None, None, None, 0, std::ptr::null_mut()));
                Levels::whole(total, mips).filter(|_| owned_pages(va, console_bytes, total as usize).is_some())
            } else {
                let (lv, n) = level_tiling(dev, &real_res, &desc, mips);
                total = n;
                lv.filter(|_| total > 0 && owned_pages(va, console_bytes, total as usize).is_some())
            };
            if let Some(lv) = levels.as_mut() {
                lv.min_srv_mip = initial_min_srv_mip;
            }
            let real_raw = real_res.as_raw() as usize;
            let evictable = super::super::residency_priority::enabled();
            let try_bind = |levels: Option<Levels>| -> (BindOutcome, Option<Vec<(usize, usize)>>) {
                let (outcome, ranges, pending_prio) = {
                    let _levels = part(Part::Levels);
                    let mut g = lock_pages();
                    let Some(Some(pages)) = g.get_mut(&dev_key) else {
                        return (BindOutcome::Failed, None);
                    };
                    if levels.is_some() {
                        if pages.zero_heap.is_some() {
                            pages.map_zero_range(&real_res, 0, total);
                        }
                        LEVEL_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        LEVEL_STATS[1].fetch_add(total as u64, std::sync::atomic::Ordering::Relaxed);
                        pages.insert_target(
                            real_raw,
                            TargetAliasMeta { raw_va, placement_key: placeholder_raw, adopted: false, phys_dirty: false, rebind_gen: 0 },
                            Target {
                                va,
                                console_bytes,
                                total,
                                mapped: true,
                                used: Vec::new(),
                                used_extra: Vec::new(),
                                levels,
                                texels: None,
                                recycle: None,
                                touch_mask: 0,
                                upload_skipped_while_unmapped: false,
                            },
                        );
                        let ranges = if alias_invalidate_enabled() {
                            resolve_target_physical_ranges(raw_va, va, console_bytes, total)
                        } else {
                            None
                        };
                        (BindOutcome::Bound(Vec::new(), Vec::new()), ranges, Vec::new())
                    } else {
                        let (outcome, ranges) = match pages.bind_range_with_raw(dev, &real_res, raw_va, va, console_bytes, total, 0, 0..total as usize, evictable) {
                            BindOutcome::Bound(used, used_extra) => {
                                let ranges = remapped_ranges_for_keys(alias_invalidate_enabled(), placeholder_raw, &used)
                                    .map(|(_, ranges)| ranges);
                                pages.insert_target(
                                    real_raw,
                                    TargetAliasMeta { raw_va, placement_key: placeholder_raw, adopted: false, phys_dirty: false, rebind_gen: 0 },
                                    Target {
                                        va,
                                        console_bytes,
                                        total,
                                        mapped: true,
                                        used,
                                        used_extra,
                                        levels: None,
                                        texels: None,
                                        recycle: None,
                                        touch_mask: 0,
                                        upload_skipped_while_unmapped: false,
                                    },
                                );
                                (BindOutcome::Bound(Vec::new(), Vec::new()), ranges)
                            }
                            other => (other, None),
                        };
                        (outcome, ranges, pages.take_pending_priorities())
                    }
                };
                if !pending_prio.is_empty() {
                    super::super::residency_priority::apply_heaps(dev, &pending_prio);
                }
                (outcome, ranges)
            };
            let has_levels = levels.is_some();
            let (mut outcome, mut ranges) = try_bind(levels);
            let mut bound_lazy = has_levels && matches!(outcome, BindOutcome::Bound(_, _));
            if matches!(outcome, BindOutcome::Failed) {
                if let Some(r) = reclaim_and_retry_as(dev, dev_key, OomClass::Deferred, OomCaller::Deferred, || try_bind(None), |r| !matches!(r.0, BindOutcome::Failed)) {
                    (outcome, ranges) = r;
                }
                bound_lazy = false;
            }
            if matches!(outcome, BindOutcome::RefusedBudget) {
                budget_refused_bind = true;
                super::super::late_release::drain_known(false);
            }
            if matches!(outcome, BindOutcome::Bound(_, _)) {
                created_reserved = Some(real_res);
                reserved_lazy_levels = bound_lazy;
                materialized_ranges = ranges;
            } else if budget_refused_bind {
                fallback_reason = Some(DeferredFallbackReason::BudgetRefusedBind);
            } else {
                fallback_reason = Some(DeferredFallbackReason::BindFailed);
            }
        }
    }

    // 2. For `prefer_small_tex`: place directly onto a 4 KiB `small_tex` heap (NEVER fall back to
    //    64 KiB committed under pressure; stay placeholder with backoff on failure, Req (e)).
    //    Otherwise: direct committed materialization (`prefer_committed`), proactive soft `CUSTOM(L0)`
    //    spill for cold sampled textures near the local ceiling, or fallback when reserved failed.
    let mut small_tex_zero_submitted = false;
    let mut small_tex_placed_bytes = 0u64;
    let (candidate_res, is_reserved, fallback_committed_bytes, live_l0_bytes) = match created_reserved {
        Some(r) => (r, true, None, 0),
        None if prefer_small_tex => {
            match super::super::small_tex::place_unadopted(dev, &desc, initial_state, placeholder_raw) {
                Some((r, placed_bytes, _is_l0, zero_submitted)) => {
                    small_tex_zero_submitted = zero_submitted;
                    small_tex_placed_bytes = placed_bytes;
                    // `small_tex` L0 heaps are already tracked under `small_tex`'s own dedicated L0
                    // quota inside `reserve_small_tex_units`; keep `live_l0_bytes = 0` here so
                    // `deferred`'s soft-L0 quota never double-counts them.
                    (r, false, None, 0)
                }
                None => {
                    DEFERRED_SMALL_TEX_STATS[10].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let until = std::time::Instant::now() + SMALL_TEX_OOM_BACKOFF;
                    let rec_ep = local_budget::reclaim_open_epoch();
                    let free_ep = super::super::small_tex::free_epoch();
                    if let Some(entry) = lock_deferred().as_mut().and_then(|m| m.get_mut(&placeholder_raw)) {
                        entry.oom_retry_after = Some((until, rec_ep, free_ep));
                    }
                    return None;
                }
            }
        }
        None => {
            let mut local_res = None;
            let (heap_props, mut used_l0) = if soft_l0_spill {
                (local_budget::l0_heap_properties(), true)
            } else {
                if !budget_refused_bind && local_budget::all_default_enabled() && local_budget::any_active() {
                    match local_budget::reserve(dev, est) {
                        Ok(res) => local_res = Some(res),
                        Err(_) => budget_refused_bind = true,
                    }
                }
                let (mut heap_props, mut used_l0, total_over) =
                    local_budget::fallback_heap_properties(dev, budget_refused_bind, false, desc.Flags, est);
                if budget_refused_bind && (total_over || !used_l0) {
                    // Soft budget refusal (not driver E_OUTOFMEMORY): run at most one rate-limited,
                    // segment-scoped reclaim pass per burst/cooldown window so a batch of deferred
                    // textures under tight VRAM cannot storm synchronous reclaims when zero bytes
                    // are reclaimable. Real E_OUTOFMEMORY below still always runs full recovery.
                    if matches!(
                        reclaim_for_soft_budget_refusal(dev, dev_key, est),
                        SoftReclaimOutcome::Ran { .. }
                    ) {
                        if local_budget::all_default_enabled() {
                            if let Ok(res) = local_budget::reserve(dev, est) {
                                local_res = Some(res);
                                budget_refused_bind = false;
                            }
                        }
                        let (p, l0, _) =
                            local_budget::fallback_heap_properties(dev, budget_refused_bind, false, desc.Flags, est);
                        heap_props = p;
                        used_l0 = l0;
                    }
                }
                (heap_props, used_l0)
            };
            let default_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut hr = within(Part::Driver, || {
                super::super::real::native_create_committed_resource_in(dev, &heap_props, &desc, initial_state)
            });
            if used_l0 && hr.is_err() {
                used_l0 = false;
                hr = within(Part::Driver, || {
                    super::super::real::native_create_committed_resource_in(dev, &default_heap, &desc, initial_state)
                });
            }
            if hr == Err(windows::Win32::Foundation::E_OUTOFMEMORY.0) {
                used_l0 = false;
                let again = || {
                    within(Part::Driver, || {
                        super::super::real::native_create_committed_resource_in(dev, &default_heap, &desc, initial_state)
                    })
                };
                if let Some(r) = reclaim_and_retry_as(dev, dev_key, OomClass::Deferred, OomCaller::Deferred, again, |r| r.is_ok()) {
                    hr = r;
                }
            }
            match hr {
                Ok(r) => {
                    let tier = if used_l0 {
                        super::super::residency_priority::ResidencyTier::Low
                    } else {
                        super::super::residency_priority::ResidencyTier::Normal
                    };
                    super::super::residency_priority::set_resource(dev, &r, tier);
                    let (fb_bytes, l0_bytes) = if used_l0 || budget_refused_bind || local_res.is_some() {
                        let mut actual_desc = r.GetDesc();
                        actual_desc.Alignment = desc.Alignment;
                        let info = within(Part::Driver, || dev.GetResourceAllocationInfo(0, &[actual_desc])).SizeInBytes;
                        let bytes = if info != 0 && info != u64::MAX {
                            info
                        } else if deferred_bytes > 0 {
                            deferred_bytes
                        } else {
                            est
                        };
                        if used_l0 {
                            (Some(bytes), bytes)
                        } else if budget_refused_bind {
                            local_budget::note_fallback_committed(bytes);
                            (Some(bytes), 0)
                        } else {
                            if let Some(res) = local_res {
                                res.commit(bytes);
                            }
                            (None, 0)
                        }
                    } else {
                        (None, 0)
                    };
                    (r, false, fb_bytes, l0_bytes)
                }
                Err(code) => {
                    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                        crate::xlog_warn!(
                            "D3D12.X: deferred lazy texture materialization failed ({code:#x}) for {}x{}x{} fmt {} at {va:#x}",
                            desc.Width, desc.Height, desc.DepthOrArraySize, desc.Format.0
                        );
                    }
                    return None;
                }
            }
        }
    };

    let candidate_raw = candidate_res.as_raw() as usize;
    let pc_committed_bytes = if !is_reserved && !prefer_small_tex {
        if let Some(fb) = fallback_committed_bytes {
            fb
        } else {
            let info = within(Part::Driver, || dev.GetResourceAllocationInfo(0, &[desc])).SizeInBytes;
            if info != 0 && info != u64::MAX { info } else { deferred_bytes }
        }
    } else {
        0
    };

    let sub_count = desc_subresource_count(&desc);
    let arr_count = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        desc.DepthOrArraySize.max(1) as u32
    };
    let should_owe_all = !aliases_existing
        && (!is_reserved || !reserved_lazy_levels || map_all)
        && (why == MaterializeWhy::GpuWrite
            || should_requeue_materialized(why, is_reserved, reserved_lazy_levels, map_all, aliases_existing));
    let needs_whole_upload =
        should_requeue_materialized(why, is_reserved, reserved_lazy_levels, map_all, aliases_existing);

    // 3. Publish `materialized` under `TRACKED_SRV_WRITES` so concurrent `CreateShaderResourceView`
    //    calls either observe `Materialized` directly or are recorded in `TRACKED_SRVS` before we
    //    check whether any SRVs need rewriting.
    let (winner, won, transferred_meta, has_tracked_srvs) = {
        let _write = within(Part::OtherWait, lock_tracked_srv_write);
        let mut d = lock_deferred();
        let Some(entry) = d.as_mut().and_then(|m| m.get_mut(&placeholder_raw)) else {
            // Released concurrently while we were constructing `candidate_res`.
            drop(d);
            drop(_write);
            if is_reserved {
                let _ = forget_pages(candidate_raw, false);
                drop(candidate_res);
            } else if prefer_small_tex {
                if small_tex_zero_submitted {
                    super::super::late_release::hold_owned_resource(candidate_res);
                } else {
                    super::super::small_tex::gone(candidate_raw);
                    drop(candidate_res);
                }
            } else {
                drop(candidate_res);
            }
            return None;
        };
        if let Some(existing) = &entry.materialized {
            (existing.clone(), false, None, false)
        } else {
            entry.materialized = Some(candidate_res.clone());
            entry.materialized_reserved = is_reserved;
            entry.materialized_l0 = live_l0_bytes > 0;
            entry.whole_upload_due = needs_whole_upload;
            entry.oom_retry_after = None;
            let meta = if is_reserved {
                Some((entry.texels.take(), entry.touch_mask, entry.min_srv_mip))
            } else {
                // Committed resource: mark resident texels immediately if telemetry is active.
                if let Some(tm) = entry.texels.as_mut() {
                    let delta = tm.total_texels.saturating_sub(tm.resident_texels);
                    if delta > 0 {
                        tm.resident_texels = tm.total_texels;
                        TEXEL_STATS[3].fetch_add(delta, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                None
            };
            if entry.prefer_small_tex {
                let placed = if is_reserved { 0 } else { small_tex_placed_bytes };
                entry.committed_bytes = placed;
                if !entry.ever_materialized {
                    entry.ever_materialized = true;
                    DEFERRED_SMALL_TEX_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    DEFERRED_SMALL_TEX_STATS[1].fetch_sub(entry.deferred_bytes, std::sync::atomic::Ordering::Relaxed);
                } else {
                    let saved = std::mem::take(&mut entry.ended_saved_bytes);
                    DEFERRED_SMALL_TEX_STATS[2].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    DEFERRED_SMALL_TEX_STATS[3].fetch_sub(saved, std::sync::atomic::Ordering::Relaxed);
                }
                DEFERRED_SMALL_TEX_STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_SMALL_TEX_STATS[5].fetch_add(placed, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_SMALL_TEX_STATS[7].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                MATERIALIZE_WHY[2][why as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else if entry.prefer_committed {
                entry.committed_bytes = pc_committed_bytes;
                if !entry.ever_materialized {
                    entry.ever_materialized = true;
                    DEFERRED_SMALL_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    DEFERRED_SMALL_STATS[5].fetch_sub(entry.deferred_bytes, std::sync::atomic::Ordering::Relaxed);
                } else {
                    let saved = std::mem::take(&mut entry.ended_saved_bytes);
                    DEFERRED_SMALL_ENDED_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    DEFERRED_SMALL_ENDED_STATS[1].fetch_sub(saved, std::sync::atomic::Ordering::Relaxed);
                }
                DEFERRED_SMALL_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_SMALL_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_SMALL_STATS[6].fetch_add(pc_committed_bytes, std::sync::atomic::Ordering::Relaxed);
                MATERIALIZE_WHY[1][why as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                entry.committed_bytes = if is_reserved { 0 } else { pc_committed_bytes };
                if is_reserved {
                    entry.fallback_reason = None;
                } else {
                    entry.fallback_reason = Some(fallback_reason.unwrap_or(DeferredFallbackReason::Other));
                    if why == MaterializeWhy::Upload {
                        entry.fallback_uploaded = true;
                    }
                }
                DEFERRED_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                MATERIALIZE_WHY[0][why as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let has_srvs = TRACKED_SRVS
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|t| t.has_resource(placeholder_raw));
            (candidate_res.clone(), true, meta, has_srvs)
        }
    };

    if !won {
        // Another thread materialized this placeholder first; discard our private duplicate.
        if is_reserved {
            let _ = forget_pages(candidate_raw, false);
            drop(candidate_res);
        } else if prefer_small_tex {
            if small_tex_zero_submitted {
                super::super::late_release::hold_owned_resource(candidate_res);
            } else {
                super::super::small_tex::gone(candidate_raw);
                drop(candidate_res);
            }
        } else {
            drop(candidate_res);
        }
        if map_all {
            let fresh = map_levels(&winner, None);
            if !fresh.is_empty() {
                mark_owed_levels(placeholder_raw, desc.MipLevels.max(1) as u32, arr_count, &fresh);
            }
        }
        return Some((winner, false));
    }

    dead_textures::materialized(placeholder_raw);

    if live_l0_bytes > 0 {
        local_budget::note_fallback_l0(live_l0_bytes);
        local_budget::note_live_l0(placeholder_raw, live_l0_bytes);
    }

    if super::super::real::view_at_release_active() && !is_reserved {
        let materialized_bytes = if prefer_committed {
            pc_committed_bytes
        } else if let Some(fb) = fallback_committed_bytes {
            fb
        } else {
            let info = within(Part::Driver, || dev.GetResourceAllocationInfo(0, &[desc])).SizeInBytes;
            if info != 0 && info != u64::MAX { info } else { deferred_bytes }
        };
        super::super::real::note_view_at_materialized(
            placeholder_raw,
            winner.as_raw() as usize,
            true,
            materialized_bytes,
        );
    }

    if let Some((texels, touch_mask, min_srv_mip)) = transferred_meta {
        let mut g = lock_pages();
        if let Some(Some(pages)) = g.get_mut(&dev_key) {
            if let Some(target) = pages.targets.get_mut(&candidate_raw) {
                if target.levels.is_none() {
                    if let Some(mut tm) = texels {
                        let delta = tm.total_texels.saturating_sub(tm.resident_texels);
                        if delta > 0 {
                            tm.resident_texels = tm.total_texels;
                            TEXEL_STATS[3].fetch_add(delta, std::sync::atomic::Ordering::Relaxed);
                        }
                        target.texels = Some(tm);
                    }
                } else {
                    target.texels = texels;
                    if let (Some(lv), Some(m)) = (target.levels.as_mut(), min_srv_mip) {
                        lv.min_srv_mip = Some(lv.min_srv_mip.map_or(m, |cur| cur.min(m)));
                    }
                }
                target.touch_mask |= touch_mask;
                if super::super::real::view_at_release_active() {
                    // Register `by_backing_res` + live mapped bytes under `PAGES -> MADE` so any
                    // concurrent `map_levels` / `unmap_levels` strictly serializes against this.
                    super::super::real::note_view_at_materialized(
                        placeholder_raw,
                        candidate_raw,
                        false,
                        target_mapped_bytes(target),
                    );
                }
            }
        }
    }

    // (`placements` knows the texture by its placeholder, registered when it was placed: a
    // registration now would make it newer than textures placed over its pages since; refresh
    // its physical-home ranges in place in case a physical remap occurred before materialization.)
    publish_materialized_physical_ranges(is_reserved, placeholder_raw, materialized_ranges);

    if has_tracked_srvs {
        PENDING_DEFERRED_REWRITES
            .lock()
            .unwrap()
            .get_or_insert_with(HashMap::new)
            .entry(placeholder_raw)
            .or_insert_with(std::time::Instant::now);
        PENDING_DEFERRED_REWRITES_ANY.store(true, std::sync::atomic::Ordering::Release);
    }

    if map_all && is_reserved {
        map_levels(&winner, None);
    }
    if why == MaterializeWhy::GpuWrite && aliases_existing {
        let n = OWED_SKIP_ALIASED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 16 {
            crate::xlog_info!(
                "D3D12.X: owed-init skip aliased #{}: {}x{}x{} mips={} fmt={} reserved={} small_tex={} small_comm={}",
                n + 1,
                desc.Width,
                desc.Height,
                desc.DepthOrArraySize,
                desc.MipLevels,
                desc.Format.0,
                is_reserved,
                prefer_small_tex,
                prefer_committed,
            );
        }
    }
    if why == MaterializeWhy::GpuWrite && sub_count > 1 {
        DEFERRED_GPU_WRITE_MULTI_SUB.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        GPU_WRITE_MULTI_PENDING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(placeholder_raw, sub_count);
    }
    if should_owe_all {
        mark_owed_all(placeholder_raw, sub_count);
    }
    if needs_whole_upload {
        super::super::title_textures::requeue_materialized(placeholder_raw);
    }
    Some((winner, true))
}

/// Whether a newly materialized deferred texture starts with uninitialized/recycled backing pages
/// that need a whole upload from console CPU memory (`entry.whole_upload_due` + `requeue_materialized`).
///
/// Strictly restricted to read/view/copy/barrier/descriptor-copy materializations on non-aliased
/// backing with immediately populated pages (`!is_reserved || !reserved_lazy_levels || map_all`):
/// NEVER triggers for `Upload` (already uploading), `CpuWrite` (`WriteToSubresource`, where a
/// subsequent title-memory upload would overwrite the written texels), `GpuWrite`, `aliases_existing`
/// (shared tiles may already belong to a live GPU-written alias), or lazy zero-mapped reserved
/// resources (whose unmapped tiles read as zero and whose levels upload in full when mapped via `fresh`).
pub(in crate::hle::d3d12x) fn should_requeue_materialized(
    why: MaterializeWhy,
    is_reserved: bool,
    reserved_lazy_levels: bool,
    map_all: bool,
    aliases_existing: bool,
) -> bool {
    matches!(
        why,
        MaterializeWhy::View
            | MaterializeWhy::Copy
            | MaterializeWhy::Barrier
            | MaterializeWhy::BarrierReadOnly
            | MaterializeWhy::DescriptorCopy
    ) && !aliases_existing
        && (!is_reserved || !reserved_lazy_levels || map_all)
}

/// Resolve `resource` for a PC GPU command or non-SRV view: returns `resource` unchanged when it
/// is not deferred, or materializes and returns the backing `ID3D12Resource` raw pointer.
pub(in crate::hle::d3d12x) unsafe fn materialize_deferred_raw_or_self(resource: usize, map_all: bool, why: MaterializeWhy) -> usize {
    if resource == 0 || !any_deferred() {
        return resource;
    }
    match materialize_deferred(resource, map_all, why) {
        Some(real_res) => real_res.as_raw() as usize,
        None => resource,
    }
}

/// Count how long the oldest of these textures has waited for its rewrite (`REWRITE_WAITS[4]`).
fn note_rewrite_age<'a>(since: impl Iterator<Item = &'a std::time::Instant>) {
    if let Some(oldest) = since.min() {
        REWRITE_WAITS[4].fetch_max(oldest.elapsed().as_millis() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

const REWRITE_LAT_CAP: usize = 65_536;
struct RewriteLatRing {
    buf: Vec<u32>,
    next: usize,
}
impl RewriteLatRing {
    const fn new() -> Self {
        Self { buf: Vec::new(), next: 0 }
    }
    fn push(&mut self, ms: u32) {
        if self.buf.len() < REWRITE_LAT_CAP {
            self.buf.push(ms);
        } else {
            self.buf[self.next] = ms;
            self.next = (self.next + 1) % REWRITE_LAT_CAP;
        }
    }
}
static REWRITE_LAT_MS: Mutex<RewriteLatRing> = Mutex::new(RewriteLatRing::new());
static CENSUS_STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Record actual completion latency only when the census is enabled (`rev#4207` c).
fn record_rewrite_latencies(samples: &[u32]) {
    if deferred_srv_census_secs() == 0 || samples.is_empty() {
        return;
    }
    let mut g = REWRITE_LAT_MS.lock().unwrap_or_else(|e| e.into_inner());
    for &ms in samples {
        g.push(ms);
    }
}

fn rewrite_latency_summary() -> Option<String> {
    if deferred_srv_census_secs() == 0 {
        return None;
    }
    let mut snap = REWRITE_LAT_MS.lock().unwrap_or_else(|e| e.into_inner()).buf.clone();
    if snap.is_empty() {
        return None;
    }
    snap.sort_unstable();
    let n = snap.len();
    let p50 = snap[n / 2];
    let p95 = snap[((n - 1) * 95) / 100];
    let max = snap[n - 1];
    Some(format!("rewrite-lat: n={n} p50={p50}ms p95={p95}ms max={max}ms"))
}

fn deferred_srv_census_secs_from(val: Option<&str>) -> u64 {
    val.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(0)
}

fn deferred_srv_census_secs() -> u64 {
    static SECS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SECS.get_or_init(|| deferred_srv_census_secs_from(std::env::var("UCL_DEFERRED_SRV_CENSUS_SECS").ok().as_deref()))
}

fn maybe_spawn_deferred_srv_census() {
    let secs = deferred_srv_census_secs();
    if secs == 0 || CENSUS_STARTED.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    if tracked_srv_process_elapsed_ms() < secs.saturating_mul(1000) {
        return;
    }
    if CENSUS_STARTED
        .compare_exchange(
            false,
            true,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        )
        .is_err()
    {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("ucl-srv-census".to_string())
        .spawn(run_deferred_srv_census);
}

fn avail_phys_bytes() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut st: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    st.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 {
        st.ullAvailPhys
    } else {
        u64::MAX
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScanResult {
    NonZero,
    AllZero,
    Unreadable,
}

/// Read-only scan of `[src, src + len)` (or through `page_map_for_census` for `paged` textures),
/// distinguishing `Unreadable` from `AllZero` so unmapped/unreadable ranges never skew census
/// results (`rev#4207` b).
unsafe fn readable_range_scan(va: usize, src: usize, len: usize, paged: bool) -> ScanResult {
    use windows_sys::Win32::System::Memory::{
        VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READ,
        PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_READONLY,
        PAGE_READWRITE, PAGE_WRITECOPY,
    };
    if len == 0 {
        return ScanResult::Unreadable;
    }
    if paged {
        let Some(pm) = super::super::title_textures::page_map_for_census(va, len) else {
            return ScanResult::Unreadable;
        };
        if !pm.has_any_mapped() {
            return ScanResult::Unreadable;
        }
        return if super::super::texture_upload::range_all_zero(Some(&pm), src, len) {
            ScanResult::AllZero
        } else {
            ScanResult::NonZero
        };
    }
    if src == 0 {
        return ScanResult::Unreadable;
    }
    let end = src.saturating_add(len);
    let mut p = src;
    let mut saw_readable = false;
    while p < end {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(p as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0 {
            break;
        }
        let next = (m.BaseAddress as usize).saturating_add(m.RegionSize).min(end);
        if next <= p {
            break;
        }
        let prot = m.Protect;
        let readable = m.State == MEM_COMMIT
            && (prot & PAGE_GUARD) == 0
            && matches!(
                prot & 0xFF,
                PAGE_READONLY
                    | PAGE_READWRITE
                    | PAGE_WRITECOPY
                    | PAGE_EXECUTE_READ
                    | PAGE_EXECUTE_READWRITE
                    | PAGE_EXECUTE_WRITECOPY
            );
        if readable {
            saw_readable = true;
            if !super::super::texture_upload::range_all_zero(None, p, next - p) {
                return ScanResult::NonZero;
            }
        }
        p = next;
    }
    if !saw_readable {
        ScanResult::Unreadable
    } else {
        ScanResult::AllZero
    }
}

/// One-shot read-only deferred SRV census (`rev#4202` §2 + `rev#4204` §6 + `rev#4207` a–d):
///   1. Test `a`: read-only live tracked SRVs (never mutates/removes/pins `TRACKED_SRVS`).
///   2. Snapshot `DEFERRED` and drop its lock.
///   3. Test `c`: classify via `title_textures::census_classify_deferred` (drop all locks).
///   4. Test `b`: read title memory (using `page_map_for_census` for paged textures) with ZERO
///      locks held, stopping below 500 MB free RAM; separate `unreadable` and `shadowed-overlap`.
fn run_deferred_srv_census() {
    let now_ms = tracked_srv_process_elapsed_ms();
    // 1. Test `a` first: truly read-only live SRVs per resource key.
    let srvs = read_only_tracked_srvs();
    let mut srv_map: HashMap<usize, (u32, u64, bool, u64)> = HashMap::new(); // res -> (count, min_created_ms, any_placeholder, oldest_placeholder_ms)
    for (_, entry) in srvs {
        let e = srv_map.entry(entry.resource).or_insert((0, entry.created_ms, false, u64::MAX));
        e.0 += 1;
        e.1 = e.1.min(entry.created_ms);
        if entry.points_at_placeholder {
            e.2 = true;
            e.3 = e.3.min(entry.created_ms);
        }
    }

    // 2. Snapshot `DEFERRED` and immediately release lock.
    struct DefSnap {
        key: usize,
        va: usize,
        console_bytes: u64,
        mat: bool,
        small_tex: bool,
        small_comm: bool,
        desc: D3D12_RESOURCE_DESC,
    }
    let defs: Vec<DefSnap> = {
        let g = DEFERRED.lock().unwrap();
        match g.as_ref() {
            Some(m) => m
                .iter()
                .map(|(&key, e)| DefSnap {
                    key,
                    va: e.va,
                    console_bytes: e.console_bytes.unwrap_or(e.deferred_bytes),
                    mat: e.materialized.is_some(),
                    small_tex: e.prefer_small_tex,
                    small_comm: e.prefer_committed,
                    desc: e.desc,
                })
                .collect(),
            None => Vec::new(),
        }
    };

    // Flag `real-exists-srv-on-placeholder` before filtering to unmaterialized entries.
    let mut real_srv_ph_count = 0u64;
    let mut real_srv_ph_bytes = 0u64;
    let mut real_srv_ph_max_age = 0u64;
    let mut unmat: Vec<DefSnap> = Vec::new();
    for d in defs {
        let srv_info = srv_map.get(&d.key).copied();
        if d.mat {
            if let Some((_, _, true, oldest_ph)) = srv_info {
                real_srv_ph_count += 1;
                real_srv_ph_bytes += d.console_bytes;
                real_srv_ph_max_age = real_srv_ph_max_age.max(now_ms.saturating_sub(oldest_ph));
            }
        } else if srv_info.is_some() {
            unmat.push(d);
        }
    }

    // 3. Test `c` second: classify `unmat` against `RETRY` and `TEXTURES` (all locks dropped before return).
    let query: Vec<(usize, usize, u64)> = unmat.iter().map(|d| (d.key, d.va, d.console_bytes)).collect();
    let table_info = super::super::title_textures::census_classify_deferred(&query);

    // 4. Test `b` last: zero locks held; stop below 500 MB free physical RAM.
    const MIN_FREE_BYTES: u64 = 500 << 20;
    let mut candidates = 0u64;
    let mut candidate_bytes = 0u64;
    let mut active_overlap_skipped = 0u64;
    let mut active_overlap_bytes = 0u64;
    let mut shadowed_overlap_skipped = 0u64;
    let mut shadowed_overlap_bytes = 0u64;
    let mut all_zero_count = 0u64;
    let mut all_zero_bytes = 0u64;
    let mut unreadable_count = 0u64;
    let mut unreadable_bytes = 0u64;
    let mut non_cpu_count = 0u64;
    let mut non_cpu_bytes = 0u64;
    let mut unscanned = 0u64;
    let mut unscanned_bytes = 0u64;
    let mut by_why: HashMap<&'static str, (u64, u64, u64)> = HashMap::new(); // why -> (count, bytes, max_age_ms)
    let mut first20: Vec<String> = Vec::new();

    for (d, info) in unmat.iter().zip(table_info.iter()) {
        let (srv_cnt, min_created, _, _) = srv_map.get(&d.key).copied().unwrap_or((0, now_ms, false, now_ms));
        let age_ms = now_ms.saturating_sub(min_created);
        let bytes = d.console_bytes;
        if info.has_active_overlap {
            active_overlap_skipped += 1;
            active_overlap_bytes += bytes;
            continue;
        }
        if info.has_shadowed_overlap {
            shadowed_overlap_skipped += 1;
            shadowed_overlap_bytes += bytes;
            continue;
        }
        if !info.cpu_backed && info.why_not_up != "missing_from_table" {
            non_cpu_count += 1;
            non_cpu_bytes += bytes;
            continue;
        }
        if avail_phys_bytes() < MIN_FREE_BYTES {
            unscanned += 1;
            unscanned_bytes += bytes;
            continue;
        }
        let scan_len = if info.size > 0 { info.size } else { usize::try_from(bytes).unwrap_or(0) };
        match unsafe { readable_range_scan(info.va, info.src, scan_len, info.paged) } {
            ScanResult::AllZero => {
                all_zero_count += 1;
                all_zero_bytes += bytes;
                continue;
            }
            ScanResult::Unreadable => {
                unreadable_count += 1;
                unreadable_bytes += bytes;
                continue;
            }
            ScanResult::NonZero => {}
        }
        candidates += 1;
        candidate_bytes += bytes;
        let w = by_why.entry(info.why_not_up).or_insert((0, 0, 0));
        w.0 += 1;
        w.1 += bytes;
        w.2 = w.2.max(age_ms);
        if first20.len() < 20 {
            let kind = if d.small_tex { "stx" } else if d.small_comm { "scm" } else { "res" };
            first20.push(format!(
                "{kind} va={:#x} {}x{} fmt={} mips={} B={} srvs={srv_cnt} age={}ms why={}",
                d.va, d.desc.Width, d.desc.Height, d.desc.Format.0, d.desc.MipLevels, bytes, age_ms, info.why_not_up
            ));
        }
    }

    let mut why_parts: Vec<_> = by_why
        .into_iter()
        .map(|(k, (c, b, ma))| format!("{k}={c} ({} MB, max-age {ma}ms)", b >> 20))
        .collect();
    why_parts.sort();
    crate::xlog_info!(
        "D3D12.X: deferred-srv-census at {}s: live-srv-unmat={} | candidates={} ({} MB) | active-overlap={} ({} MB) | shadowed-overlap={} ({} MB) | all-zero={} ({} MB) | unreadable={} ({} MB) | non-cpu={} ({} MB) | unscanned={} ({} MB) | real-exists-srv-on-placeholder={} ({} MB, max-age {}ms) | why_not_up: [{}]",
        now_ms / 1000,
        unmat.len(),
        candidates,
        candidate_bytes >> 20,
        active_overlap_skipped,
        active_overlap_bytes >> 20,
        shadowed_overlap_skipped,
        shadowed_overlap_bytes >> 20,
        all_zero_count,
        all_zero_bytes >> 20,
        unreadable_count,
        unreadable_bytes >> 20,
        non_cpu_count,
        non_cpu_bytes >> 20,
        unscanned,
        unscanned_bytes >> 20,
        real_srv_ph_count,
        real_srv_ph_bytes >> 20,
        real_srv_ph_max_age,
        why_parts.join(", "),
    );
    for (i, line) in first20.iter().enumerate() {
        crate::xlog_info!("D3D12.X: deferred-srv-census[{i}]: {line}");
    }
}

/// Prune entries in `PENDING_DEFERRED_REWRITES` that are either no longer live in `DEFERRED` or
/// past `PRUNE_UNTRACKED_GRACE` with zero remaining tracked SRVs in `TRACKED_SRVS.by_resource`,
/// returning the oldest remaining pending texture age (or `None` when empty). Never nests locks.
pub(super) fn prune_pending_deferred_rewrites_and_oldest(now: std::time::Instant) -> Option<std::time::Duration> {
    let snapshot: Vec<(usize, std::time::Instant)> = {
        let pending = PENDING_DEFERRED_REWRITES.lock().unwrap();
        let Some(map) = pending.as_ref() else {
            PENDING_DEFERRED_REWRITES_ANY.store(false, std::sync::atomic::Ordering::Release);
            return None;
        };
        if map.is_empty() {
            PENDING_DEFERRED_REWRITES_ANY.store(false, std::sync::atomic::Ordering::Release);
            return None;
        }
        map.iter().map(|(&r, &t)| (r, t)).collect()
    };
    let mut dead: Vec<(usize, std::time::Instant)> = Vec::new();
    let mut not_deferred: Vec<(usize, std::time::Instant)> = Vec::new();
    {
        let d = DEFERRED.lock().unwrap();
        for &(res, since) in &snapshot {
            if !d.as_ref().is_some_and(|m| m.contains_key(&res)) {
                not_deferred.push((res, since));
            }
        }
    }
    for (res, since) in not_deferred {
        if !is_placed_texture(res) {
            dead.push((res, since));
        }
    }
    {
        let tracked = TRACKED_SRVS.lock().unwrap();
        if let Some(tracked) = tracked.as_ref() {
            for &(res, since) in &snapshot {
                if now.saturating_duration_since(since) >= PRUNE_UNTRACKED_GRACE
                    && !tracked.has_resource(res)
                    && !dead.iter().any(|&(r, _)| r == res)
                {
                    dead.push((res, since));
                }
            }
        }
    }
    if dead.is_empty() {
        return snapshot.iter().map(|&(_, since)| now.saturating_duration_since(since)).max();
    }
    let mut pending = PENDING_DEFERRED_REWRITES.lock().unwrap();
    let Some(map) = pending.as_mut() else {
        PENDING_DEFERRED_REWRITES_ANY.store(false, std::sync::atomic::Ordering::Release);
        return None;
    };
    for (res, snap_since) in dead {
        if map.get(&res).is_some_and(|&cur| cur <= snap_since) {
            map.remove(&res);
        }
    }
    if map.is_empty() {
        PENDING_DEFERRED_REWRITES_ANY.store(false, std::sync::atomic::Ordering::Release);
        None
    } else {
        map.values().min().map(|&since| now.saturating_duration_since(since))
    }
}

/// Rewrite all tracked SRV slots belonging to recently materialized deferred textures once all
/// in-flight GPU submissions touching the shared view heap have retired. While `PresentX`
/// frame-boundary drains are active (or while a queue is held in `deferred_queue` / an armed
/// cross-queue GPU wait is pending), mid-frame submits perform only a non-blocking zero-wait
/// probe; before the first `PresentX` (or with `UCL_SRV_REWRITE_MIDFRAME_WAIT=1`), aged pending
/// textures escalate with exponential backoff (`UCL_SRV_REWRITE_FULL_WAIT=1` waits up to 200 ms).
/// Called once per title submission (`prepare_title_submission`, after its texture uploads).
pub(in crate::hle::d3d12x) unsafe fn flush_deferred_srv_rewrites() {
    if !PENDING_DEFERRED_REWRITES_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let now = std::time::Instant::now();
    let Some(oldest_age) = prune_pending_deferred_rewrites_and_oldest(now) else {
        return;
    };
    let (remaining_armed, _) = super::super::list_x::prune_and_count_armed_gpu_waits();
    let blocked_by_sync = super::super::deferred_queue::has_held_queues() || remaining_armed > 0;
    let limit = if blocked_by_sync {
        std::time::Duration::ZERO
    } else if full_rewrite_waits() {
        FULL_REWRITE_WAIT
    } else if present_drain_active(srv_rewrite_clock_ms()) && !midframe_rewrite_wait_forced() {
        std::time::Duration::ZERO
    } else {
        let escalate_ms = rewrite_escalate_ms();
        if escalate_ms == 0 {
            std::time::Duration::ZERO
        } else {
            let mut state = ESCALATE_STATE.lock().unwrap();
            select_rewrite_wait_limit_with_backoff(now, Some(oldest_age), false, escalate_ms, &mut state)
        }
    };
    let gate = !limit.is_zero() && !blocked_by_sync && srv_rewrite_drain_gate_enabled();
    let res = flush_deferred_srv_rewrites_with_limit(limit, gate);
    match res {
        Ok(_) => {
            ESCALATE_STATE.lock().unwrap().consecutive_timeouts = 0;
            PRESENT_ESCALATE_STATE.lock().unwrap().consecutive_timeouts = 0;
        }
        Err(QuiesceError::TimedOut) if !limit.is_zero() => {
            let mut state = ESCALATE_STATE.lock().unwrap();
            state.consecutive_timeouts = state.consecutive_timeouts.saturating_add(1).min(MAX_ESCALATE_BACKOFF_SHIFT);
        }
        _ => {}
    }
}

/// Frame-end deferred SRV rewrite drain called once per `PresentX`: probes with zero wait while
/// pending textures are fresh, and uses an event-driven writer-fair bounded `PRESENT_REWRITE_WAIT`
/// (`<= 25 ms`) drain (with backoff on timeout) once the oldest pending texture exceeds
/// `PRESENT_FAST_REWRITE_ESCALATE_MS` (`200 ms`, overridden by `UCL_SRV_REWRITE_ESCALATE_MS`) so
/// rapid camera cuts never leave newly streamed textures on the 4x4 zero placeholder for seconds.
pub(in crate::hle::d3d12x) unsafe fn flush_deferred_srv_rewrites_at_present() {
    let now = std::time::Instant::now();
    {
        PRESENT_ADAPTIVE_STATE.lock().unwrap().note_present_enter(now);
    }
    let _exit_guard = PresentExitGuard;
    LAST_PRESENT_FLUSH_MS.store(srv_rewrite_clock_ms(), std::sync::atomic::Ordering::Release);
    super::levels::run_present_drain_live_mip_evict();
    if !PENDING_DEFERRED_REWRITES_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let Some(oldest_age) = prune_pending_deferred_rewrites_and_oldest(now) else {
        return;
    };
    let backlog_ms = shared_view_backlog_ms(now);
    {
        PRESENT_ADAPTIVE_STATE.lock().unwrap().last_backlog_ms = backlog_ms;
    }
    let (remaining_armed, _stale_pruned) = super::super::list_x::prune_and_count_armed_gpu_waits();
    let held_queues = super::super::deferred_queue::has_held_queues();
    let armed_gpu_waits = remaining_armed > 0;
    let override_armed_wait =
        armed_gpu_waits && !held_queues && oldest_age >= ARMED_WAIT_OVERRIDE_AGE;
    let blocked_by_sync = held_queues || (armed_gpu_waits && !override_armed_wait);
    let present_escalate_ms = present_rewrite_escalate_ms();
    if override_armed_wait && present_escalate_ms > 0 {
        static ARMED_OVERRIDES: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let n = ARMED_OVERRIDES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            crate::xlog_info!(
                "D3D12.X: PresentX SRV rewrite allowing bounded wait despite {remaining_armed} armed GPU wait(s) #{n} age_ms={} backlog_ms={backlog_ms}",
                oldest_age.as_millis(),
            );
        }
    }
    // Phase A (rev#4226 #1): optional UNGATED pre-wait (<= 1500 ms) so submissions and armed-wait
    // signalers NEVER block on the drain gate longer than PRESENT_REWRITE_WAIT (25 ms).
    let (prewait_limit, pre_waited) = if blocked_by_sync {
        (std::time::Duration::ZERO, std::time::Duration::ZERO)
    } else {
        let full_wait = full_rewrite_waits();
        let explicit_wait = explicit_present_rewrite_wait();
        let mut adaptive_copy = *PRESENT_ADAPTIVE_STATE.lock().unwrap();
        let pre_lim = select_adaptive_prewait_limit(
            now,
            Some(oldest_age),
            full_wait,
            present_escalate_ms,
            explicit_wait,
            backlog_ms,
            &mut adaptive_copy,
        );
        {
            let mut a = PRESENT_ADAPTIVE_STATE.lock().unwrap();
            a.last_adaptive_at = adaptive_copy.last_adaptive_at;
            a.credit_ms = adaptive_copy.credit_ms;
            a.last_credit_at = adaptive_copy.last_credit_at;
        }
        let pw = if !pre_lim.is_zero() {
            wait_current_shared_view_receipts_ungated(pre_lim).0
        } else {
            std::time::Duration::ZERO
        };
        (pre_lim, pw)
    };
    let is_adaptive = !prewait_limit.is_zero();
    // Phase B: bounded <= 25 ms gated drain (ALWAYS reachable even when Phase A is refused).
    let limit = if blocked_by_sync {
        if present_escalate_ms > 0
            && oldest_age >= std::time::Duration::from_millis(present_escalate_ms)
        {
            static SYNC_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SYNC_SKIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n == 1 || n.is_power_of_two() {
                crate::xlog_info!(
                    "D3D12.X: PresentX SRV rewrite drain skipped by sync #{n} age_ms={} held_queues={} armed_gpu_waits={}",
                    oldest_age.as_millis(),
                    held_queues,
                    armed_gpu_waits,
                );
            }
        }
        std::time::Duration::ZERO
    } else if is_adaptive {
        PRESENT_ESCALATE_STATE.lock().unwrap().last_escalated = Some(now);
        PRESENT_REWRITE_WAIT
    } else {
        let full_wait = full_rewrite_waits();
        let explicit_wait = explicit_present_rewrite_wait();
        let present_cooldown_ms = present_drain_cooldown_base_ms();
        let mut state = PRESENT_ESCALATE_STATE.lock().unwrap();
        select_present_flush_wait_limit_with_config(
            now,
            Some(oldest_age),
            full_wait,
            present_escalate_ms,
            explicit_wait.unwrap_or(PRESENT_REWRITE_WAIT),
            present_cooldown_ms,
            &mut state,
        )
    };
    let gate_allowed = !blocked_by_sync && srv_rewrite_drain_gate_enabled();
    let probe = if limit.is_zero() && gate_allowed && oldest_age >= std::time::Duration::from_secs(5) {
        stale_probe_limit(now, oldest_age, present_escalate_ms, &mut LAST_STALE_PROBE.lock().unwrap())
    } else {
        std::time::Duration::ZERO
    };
    let wait = limit.max(probe);
    let wait_started = std::time::Instant::now();
    let result = flush_deferred_srv_rewrites_with_limit_and_armed_override(
        wait,
        gate_allowed && !wait.is_zero(),
        override_armed_wait,
    );
    let gated_waited = if !wait.is_zero() {
        wait_started.elapsed()
    } else {
        std::time::Duration::ZERO
    };
    let waited = pre_waited.saturating_add(gated_waited);
    if !waited.is_zero() {
        PRESENT_ADAPTIVE_STATE.lock().unwrap().record_wait(waited);
    }
    record_present_rewrite_outcome(
        &PRESENT_REWRITE_STATS,
        blocked_by_sync,
        limit,
        is_adaptive,
        probe,
        waited,
        &result,
    );
    if !probe.is_zero() {
        static PROBES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = PROBES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() || matches!(result, Ok(count) if count > 0) {
            crate::xlog_info!("D3D12.X: stale SRV probe #{n} age_ms={} rewritten={:?}",
                oldest_age.as_millis(), result.as_ref().ok());
        }
    }
    if is_adaptive {
        let mut a = PRESENT_ADAPTIVE_STATE.lock().unwrap();
        a.spend_credit(pre_waited);
        match &result {
            Ok(_) => {
                a.last_ok_drain_ms = waited.as_millis() as u64;
                a.adaptive_consecutive_timeouts = 0;
            }
            Err(QuiesceError::TimedOut) => {
                a.adaptive_consecutive_timeouts = a.adaptive_consecutive_timeouts.saturating_add(1).min(2);
            }
            _ => {}
        }
        drop(a);
        static LONG_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = LONG_WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() || n % 16 == 0 {
            let (outcome, rewritten) = match &result {
                Ok(c) => ("ok", *c),
                Err(QuiesceError::TimedOut) => ("timeout", 0),
                Err(QuiesceError::Poisoned) => ("poisoned", 0),
                Err(QuiesceError::Disabled) => ("disabled", 0),
            };
            crate::xlog_info!(
                "D3D12.X: PresentX long SRV drain #{n}: pre_limit={}ms pre_waited={}ms gate_limit={}ms gate_waited={}ms backlog={}ms outcome={outcome} rewritten={rewritten}",
                prewait_limit.as_millis(),
                pre_waited.as_millis(),
                limit.as_millis(),
                gated_waited.as_millis(),
                backlog_ms,
            );
        }
    }
    match result {
        Ok(_) => {
            ESCALATE_STATE.lock().unwrap().consecutive_timeouts = 0;
            PRESENT_ESCALATE_STATE.lock().unwrap().consecutive_timeouts = 0;
        }
        Err(QuiesceError::TimedOut) if !limit.is_zero() => {
            let mut state = PRESENT_ESCALATE_STATE.lock().unwrap();
            state.consecutive_timeouts = state.consecutive_timeouts.saturating_add(1).min(MAX_PRESENT_BACKOFF_SHIFT);
        }
        _ => {}
    }
}

pub(in crate::hle::d3d12x) fn enqueue_pending_deferred_rewrite(resource: usize) {
    if resource == 0 {
        return;
    }
    PENDING_DEFERRED_REWRITES
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .entry(resource)
        .or_insert_with(std::time::Instant::now);
    PENDING_DEFERRED_REWRITES_ANY.store(true, std::sync::atomic::Ordering::Release);
}

fn requeue_deferred_rewrites(live: Vec<(usize, std::time::Instant)>) {
    if live.is_empty() { return; }
    let mut pending = PENDING_DEFERRED_REWRITES.lock().unwrap();
    let pending = pending.get_or_insert_with(HashMap::new);
    for (resource, since) in live {
        let at = pending.entry(resource).or_insert(since);
        *at = since.min(*at);
    }
    PENDING_DEFERRED_REWRITES_ANY.store(true, std::sync::atomic::Ordering::Release);
}

unsafe fn flush_deferred_srv_rewrites_with_limit(
    limit: std::time::Duration,
    gate_new_reserves: bool,
) -> Result<u64, QuiesceError> {
    flush_deferred_srv_rewrites_with_limit_and_armed_override(limit, gate_new_reserves, false)
}

unsafe fn flush_deferred_srv_rewrites_with_limit_and_armed_override(
    limit: std::time::Duration,
    gate_new_reserves: bool,
    allow_wait_with_armed_gpu_waits: bool,
) -> Result<u64, QuiesceError> {
    flush_deferred_srv_rewrites_with_gate_inner(limit, gate_new_reserves, allow_wait_with_armed_gpu_waits, |targets, remove_after| {
        // Re-scan under quiescence in case `CopyDescriptors` copied a pending slot before
        // this flush ran; iterate once more if any slot raced before `TRACKED_SRV_WRITES`.
        let mut total_rewritten = 0u64;
        let mut done_pairs: HashSet<(SrvSlot, u64)> = HashSet::new();
        let mut rewritten_res: HashSet<usize> = HashSet::new();
        let mut retry_res: HashSet<usize> = HashSet::new();
        for pass in 0..2 {
            let candidates: Vec<(SrvSlot, u64)> = TRACKED_SRVS
                .lock()
                .unwrap()
                .as_ref()
                .map(|tracked| tracked.collect_candidates_for_resources(targets, &done_pairs))
                .unwrap_or_default();
            if candidates.is_empty() {
                break;
            }
            let rewritten = run_exact_tracked_srv_mutations_locked_keeping(
                candidates,
                lease_tracked_srv_resource,
                |slots| super::super::console_heap::view_slot_words(slots),
                remove_after,
                |mutations, keep_slots| {
                    let mut count = 0u64;
                    let mut real_cache: HashMap<usize, Option<ID3D12Resource>> = HashMap::new();
                    for m in mutations {
                        let cached = real_cache
                            .entry(m.entry.resource)
                            .or_insert_with(|| materialized_resource(m.entry.resource));
                        let real_res: &ID3D12Resource = match cached.as_ref() {
                            Some(r) => r,
                            None if !is_deferred(m.entry.resource) => m.resource,
                            None => continue,
                        };
                        let mut rewritten_desc = m.entry.desc;
                        let (clamped, refused_clamped) = clamp_srv_for_trimmed_target_status(
                            real_res.as_raw() as usize,
                            rewritten_desc.as_ref(),
                            || Some(real_res.GetDesc()),
                        );
                        if let Some(clamped) = clamped {
                            rewritten_desc = Some(clamped);
                        }
                        let keep_lazy = super::levels::lazy_srvs_stay_tracked()
                            && has_lazy_levels_raw(real_res.as_raw() as usize);
                        let keep_dead = dead_textures::tracks_srvs_of(m.entry.resource);
                        if refused_clamped || keep_lazy || keep_dead {
                            // Keep this slot in `TRACKED_SRVS` while a temporary `refused_min_mip`
                            // clamp is active, while lazy-level reserved textures may later hit
                            // budget-refused fine mips under `UCL_LOCAL_BUDGET`, or while
                            // `UCL_RELEASE_DEAD_TEXTURES=1` may end this texture and later restore
                            // its nulled shared-heap SRVs on comeback.
                            keep_slots.insert((m.slot, m.entry.generation));
                        }
                        super::super::real::native_create_srv(
                            m.heap.device(),
                            real_res.as_raw(),
                            rewritten_desc.as_ref(),
                            m.heap.pc_srv,
                        );
                        if super::super::console_heap::republish_leased_srv(m.heap, m.entry.resource) {
                            dead_textures::note_view_restored();
                        }
                        // Only the generation actually published under write exclusion is done.
                        done_pairs.insert((m.slot, m.entry.generation));
                        rewritten_res.insert(m.entry.resource);
                        count += 1;
                    }
                    count
                },
            )
            .unwrap_or(0);
            total_rewritten += rewritten;
            if pass == 1 || rewritten == 0 {
                // Keep the original age of replacements for the next quiescent epoch.
                let retry = TRACKED_SRVS.lock().unwrap().as_ref().map(|tracked| {
                    tracked.pending_generation_targets(targets, &done_pairs)
                }).unwrap_or_default();
                for &(r, _) in &retry {
                    retry_res.insert(r);
                }
                requeue_deferred_rewrites(retry);
                break;
            }
        }
        // `rev#4207` a: ALWAYS clear `points_at_placeholder` for every rewritten slot (even when
        // pass 0 rewrote everything and pass 1 broke out on `candidates.is_empty()`).
        if !done_pairs.is_empty() {
            clear_points_at_placeholder(&done_pairs);
        }
        // `rev#4207` c: record rewrite latency ONLY for textures actually rewritten (not retries).
        if deferred_srv_census_secs() > 0 && !rewritten_res.is_empty() {
            let mut lat_samples = Vec::new();
            for &r in &rewritten_res {
                if !retry_res.contains(&r) {
                    if let Some(since) = targets.get(&r) {
                        lat_samples.push(since.elapsed().as_millis().min(u32::MAX as u128) as u32);
                    }
                }
            }
            record_rewrite_latencies(&lat_samples);
        }
        total_rewritten
    })
}

#[cfg(test)]
pub(super) unsafe fn flush_deferred_srv_rewrites_with(
    limit: std::time::Duration,
    rewrite: impl FnOnce(&HashMap<usize, std::time::Instant>, bool) -> u64,
) -> Result<u64, QuiesceError> {
    flush_deferred_srv_rewrites_with_gate(limit, false, rewrite)
}

#[cfg(test)]
pub(super) unsafe fn flush_deferred_srv_rewrites_at_present_for_test(
    present_wait: std::time::Duration,
    rewrite: impl FnOnce(&HashMap<usize, std::time::Instant>, bool) -> u64,
) -> Result<u64, QuiesceError> {
    let now = std::time::Instant::now();
    let Some(oldest_age) = prune_pending_deferred_rewrites_and_oldest(now) else {
        return Ok(0);
    };
    let (remaining_armed, _) = super::super::list_x::prune_and_count_armed_gpu_waits();
    let held_queues = super::super::deferred_queue::has_held_queues();
    let armed_gpu_waits = remaining_armed > 0;
    let override_armed_wait =
        armed_gpu_waits && !held_queues && oldest_age >= ARMED_WAIT_OVERRIDE_AGE;
    let blocked_by_sync = held_queues || (armed_gpu_waits && !override_armed_wait);
    let mut state = EscalateBackoff::default();
    let limit = if blocked_by_sync {
        std::time::Duration::ZERO
    } else {
        select_present_flush_wait_limit_with_config(
            now,
            Some(oldest_age),
            false,
            PRESENT_FAST_REWRITE_ESCALATE_MS,
            present_wait,
            0,
            &mut state,
        )
    };
    let gate = !blocked_by_sync && !limit.is_zero();
    flush_deferred_srv_rewrites_with_gate_inner(limit, gate, override_armed_wait, rewrite)
}

pub(super) unsafe fn flush_deferred_srv_rewrites_with_gate(
    limit: std::time::Duration,
    gate_new_reserves: bool,
    rewrite: impl FnOnce(&HashMap<usize, std::time::Instant>, bool) -> u64,
) -> Result<u64, QuiesceError> {
    flush_deferred_srv_rewrites_with_gate_inner(limit, gate_new_reserves, false, rewrite)
}

unsafe fn flush_deferred_srv_rewrites_with_gate_inner(
    limit: std::time::Duration,
    gate_new_reserves: bool,
    allow_wait_with_armed_gpu_waits: bool,
    rewrite: impl FnOnce(&HashMap<usize, std::time::Instant>, bool) -> u64,
) -> Result<u64, QuiesceError> {
    if !PENDING_DEFERRED_REWRITES_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return Ok(0);
    }
    let targets: HashMap<usize, std::time::Instant> = {
        let mut pending = PENDING_DEFERRED_REWRITES.lock().unwrap();
        let taken = pending.as_mut().map(std::mem::take).unwrap_or_default();
        PENDING_DEFERRED_REWRITES_ANY.store(false, std::sync::atomic::Ordering::Release);
        taken
    };
    if targets.is_empty() {
        return Ok(0);
    }
    let remove_after = !budget_evict_enabled();
    let started = std::time::Instant::now();
    let _armed_guard = ArmedWaitGateGuard::enter(gate_new_reserves && allow_wait_with_armed_gpu_waits);
    let res = with_quiescent_epochs_wait_with(
        srv_tracking_enabled(),
        &SHARED_VIEW_EPOCHS,
        Some(&SHARED_VIEW_EPOCHS_CV),
        super::super::alloc_pool::SubmissionReceipt::is_complete,
        super::super::alloc_pool::wait_all_receipts_until,
        gate_new_reserves,
        || {
            gate_new_reserves
                && (super::super::deferred_queue::has_held_queues()
                    || (!allow_wait_with_armed_gpu_waits
                        && super::super::list_x::has_armed_gpu_waits()))
        },
        limit,
        || rewrite(&targets, remove_after),
    );
    drop(_armed_guard);
    if matches!(res, Ok(_) | Err(QuiesceError::TimedOut)) {
        let us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        REWRITE_WAITS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        REWRITE_WAITS[1].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
        REWRITE_WAITS[2].fetch_max(us, std::sync::atomic::Ordering::Relaxed);
        if res.is_err() {
            REWRITE_WAITS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    match res {
        Ok(n) => {
            LAST_REWRITE_DRAIN_MS.store(srv_rewrite_clock_ms(), std::sync::atomic::Ordering::Release);
            note_rewrite_age(targets.values());
            if n > 0 {
                DEFERRED_STATS[4].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Err(QuiesceError::TimedOut) => {
            // Re-queue still-live targets (both deferred placeholders and placed non-deferred
            // textures, matching `prune_pending_deferred_rewrites_and_oldest`) without nesting locks.
            let live: Vec<(usize, std::time::Instant)> = {
                let mut not_deferred = Vec::new();
                let mut live = Vec::with_capacity(targets.len());
                {
                    let d = DEFERRED.lock().unwrap();
                    for (r, since) in targets {
                        if d.as_ref().is_some_and(|m| m.contains_key(&r)) {
                            live.push((r, since));
                        } else {
                            not_deferred.push((r, since));
                        }
                    }
                }
                for (r, since) in not_deferred {
                    if is_placed_texture(r) {
                        live.push((r, since));
                    }
                }
                live
            };
            note_rewrite_age(live.iter().map(|(_, since)| since));
            let waiting = live.len();
            requeue_deferred_rewrites(live);
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if k <= 4 || k.is_power_of_two() {
                if limit.is_zero() {
                    crate::xlog_info!("D3D12.X: deferred lazy SRV rewrite skipped — shared view heap not quiet ({k} times; {waiting} texture(s) waiting, will retry on next submit)");
                } else {
                    crate::xlog_warn!("D3D12.X: deferred lazy SRV rewrite timed out waiting for shared-view quiescence ({k} times; {waiting} texture(s) waiting, will retry on next submit)");
                }
            }
        }
        Err(QuiesceError::Poisoned) => {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                crate::xlog_warn!("D3D12.X: shared-view epoch poisoned; deferred lazy SRV rewrites suspended");
            }
        }
        Err(QuiesceError::Disabled) => {}
    }
    res
}

/// Remove a deferred placeholder entry on final title `Release`. Cleans up its backing `PAGES` /
/// `placements` / `PLACED_TEXTURES` entries and returns any materialized `ID3D12Resource` so the
/// caller can release it AFTER `placeholder`'s shared-heap descriptors are nulled.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn forget_deferred(resource: usize) -> Option<ID3D12Resource> {
    forget_deferred_with_bytes(resource).map(|(res, _, _)| res)
}

/// Remove a deferred placeholder entry on final title `Release` and return any materialized
/// `ID3D12Resource` together with `(dev_key, committed_bytes)` so `late_release` accounts for its
/// committed VRAM until release completes.
pub(in crate::hle::d3d12x) fn forget_deferred_with_bytes(resource: usize) -> Option<(ID3D12Resource, usize, u64)> {
    if resource == 0 || !any_deferred() {
        clear_owed_all(resource);
        return None;
    }
    let entry = DEFERRED.lock().unwrap().as_mut().and_then(|m| m.remove(&resource))?;
    clear_owed_all(resource);
    if let Some(m) = GPU_WRITE_MULTI_PENDING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.remove(&resource);
    }
    forget_deferred_raw_va(resource);
    dead_textures::forget(resource);
    DEFERRED_LIVE_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    if PENDING_DEFERRED_REWRITES_ANY.load(std::sync::atomic::Ordering::Relaxed) {
        if let Some(pending) = PENDING_DEFERRED_REWRITES.lock().unwrap().as_mut() {
            pending.remove(&resource);
            if pending.is_empty() {
                PENDING_DEFERRED_REWRITES_ANY.store(false, std::sync::atomic::Ordering::Release);
            }
        }
    }
    if entry.is_castable_alias {
        forget_castable_alias(resource);
        return entry.materialized.map(|primary| (primary, entry.dev_key, 0));
    }
    PLACED_TEXTURES.remove(resource);
    // (as `forget_for_recycle`, which skips it now that it left `PLACED_TEXTURES`; the caller
    // or `late_release` says when it is `gone`)
    if !entry.prefer_committed && !entry.prefer_small_tex {
        super::super::placements::released(resource);
    }
    match entry.materialized {
        Some(real_res) => {
            let committed_bytes = if entry.prefer_small_tex {
                let placed = if entry.materialized_reserved { 0 } else { entry.committed_bytes };
                DEFERRED_SMALL_TEX_STATS[4].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_SMALL_TEX_STATS[5].fetch_sub(placed, std::sync::atomic::Ordering::Relaxed);
                0
            } else if entry.prefer_committed {
                DEFERRED_SMALL_STATS[1].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_SMALL_STATS[6].fetch_sub(entry.committed_bytes, std::sync::atomic::Ordering::Relaxed);
                entry.committed_bytes
            } else {
                DEFERRED_STATS[1].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                // Keep returning 0 to `late_release::hold_resource_with_backing` so
                // `let_go_with_bytes`'s 128 MiB cap stays unchanged; track retiring fallback bytes
                // only for `memory_report`.
                if !entry.materialized_reserved && !entry.materialized_l0 && entry.committed_bytes > 0 {
                    let real_raw = real_res.as_raw() as usize;
                    let mut g = DEFERRED_FALLBACK_RETIRING.lock().unwrap_or_else(|e| e.into_inner());
                    g.get_or_insert_with(std::collections::HashMap::new)
                        .insert(real_raw, (entry.dev_key, entry.committed_bytes));
                    DEFERRED_FALLBACK_RETIRING_ACTIVE.store(true, std::sync::atomic::Ordering::Release);
                }
                0
            };
            let real_raw = real_res.as_raw() as usize;
            if entry.materialized_reserved {
                let _ = forget_pages(real_raw, false);
            } else {
                local_budget::release_live_l0(resource);
                record_texel_remove(&entry.texels);
            }
            Some((real_res, entry.dev_key, committed_bytes))
        }
        None => {
            if entry.prefer_small_tex {
                if !entry.ever_materialized {
                    DEFERRED_SMALL_TEX_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    DEFERRED_SMALL_TEX_STATS[1].fetch_sub(entry.deferred_bytes, std::sync::atomic::Ordering::Relaxed);
                    DEFERRED_SMALL_TEX_STATS[8].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                } else {
                    DEFERRED_SMALL_TEX_STATS[2].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    DEFERRED_SMALL_TEX_STATS[3].fetch_sub(entry.ended_saved_bytes, std::sync::atomic::Ordering::Relaxed);
                    DEFERRED_SMALL_TEX_STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            } else if entry.prefer_committed {
                if !entry.ever_materialized {
                    DEFERRED_SMALL_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    DEFERRED_SMALL_STATS[5].fetch_sub(entry.deferred_bytes, std::sync::atomic::Ordering::Relaxed);
                } else {
                    DEFERRED_SMALL_ENDED_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    DEFERRED_SMALL_ENDED_STATS[1].fetch_sub(entry.ended_saved_bytes, std::sync::atomic::Ordering::Relaxed);
                }
                DEFERRED_SMALL_STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                DEFERRED_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_STATS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            record_texel_remove(&entry.texels);
            None
        }
    }
}

/// Periodic `UCL_ACTIVITY=1` telemetry line: the virtual memory the live materialized deferred
/// textures hold. A reserved one holds VA for all its levels however few have pages, and on the
/// PS5 each 2 MiB of it costs a hardware CPU page table – thousands of them materializing at once
/// ran the console out of page tables. By VA size (2 MiB blocks), with their resident pages, to
/// choose which ones a budget should make committed instead; and the committed ones.
pub fn deferred_materialized_va_line() -> Option<String> {
    if !any_deferred() {
        return None;
    }
    let (reserved, small_committed, fallback_committed): (Vec<usize>, (u64, u64), u64) = {
        let g = DEFERRED.lock().unwrap();
        let m = g.as_ref()?;
        let mut reserved = Vec::new();
        let (mut small, mut fallback) = ((0u64, 0u64), 0u64);
        for e in m.values() {
            if e.is_castable_alias {
                continue;
            }
            let Some(real) = &e.materialized else { continue };
            if e.materialized_reserved {
                reserved.push(real.as_raw() as usize);
            } else if e.prefer_small_tex {
                continue;
            } else if e.prefer_committed {
                small.0 += 1;
                small.1 += e.committed_bytes;
            } else {
                fallback += 1;
            }
        }
        (reserved, small, fallback)
    };
    if reserved.is_empty() && small_committed.0 == 0 && fallback_committed == 0 {
        return None;
    }
    // (tiles, tiles with pages) of each reserved one, from its `Pages` target
    let tiles: Vec<(u64, u64)> = {
        let g = PAGES.lock().unwrap();
        reserved
            .iter()
            .filter_map(|key| {
                g.values().flatten().find_map(|p| p.targets.get(key)).map(|t| {
                    let total = t.total as u64;
                    (total, t.levels.as_ref().map_or(total, Levels::mapped_tiles))
                })
            })
            .collect()
    };
    Some(materialized_va_report(&tiles, small_committed, fallback_committed))
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct FallbackGroupKey {
    pub(super) reason: String,
    pub(super) layers: u16,
    pub(super) levels: u16,
    pub(super) format_class: String,
}

#[derive(Default)]
pub(super) struct FallbackGroupAcc {
    pub(super) count: u64,
    pub(super) bytes: u64,
    pub(super) uploaded: u64,
    pub(super) req_levels_sum: u64,
    pub(super) coh_count: u64,
    pub(super) coh_bytes: u64,
    pub(super) shadowed_count: u64,
    pub(super) shadowed_bytes: u64,
    pub(super) no_layout_count: u64,
    pub(super) no_layout_bytes: u64,
    pub(super) title_mapped: u64,
    pub(super) title_total: u64,
    pub(super) mip_mapped: [u64; 16],
    pub(super) mip_total: [u64; 16],
}

/// Collect committed relative `(start, end)` runs in `[base, base + len)` with ONE `VirtualQuery` walk.
fn committed_runs_at(base: usize, len: usize) -> Vec<(u64, u64)> {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
    let mut runs: Vec<(u64, u64)> = Vec::new();
    if base == 0 || len == 0 {
        return runs;
    }
    let (end, mut p) = (base.saturating_add(len), base);
    while p < end {
        // SAFETY: VirtualQuery accepts any address and writes only `m`.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(p as *const _, &mut m, std::mem::size_of_val(&m)) } == 0 {
            break;
        }
        let next = (m.BaseAddress as usize).saturating_add(m.RegionSize).min(end);
        if next <= p {
            break;
        }
        if m.State == MEM_COMMIT {
            let rel_s = (p - base) as u64;
            let rel_e = (next - base) as u64;
            if let Some(last) = runs.last_mut().filter(|r| r.1 == rel_s) {
                last.1 = rel_e;
            } else {
                runs.push((rel_s, rel_e));
            }
        }
        p = next;
    }
    runs
}

/// Collect mapped relative `(start, end)` runs in `[base, base + len)` with ONE `shown_pages_at` query.
/// Matches `mirrors::unmapped_pages` semantics: pages absent from `shown` or with `phys != 0` stay mapped.
fn paged_mapped_runs_at(base: usize, len: usize) -> Vec<(u64, u64)> {
    const MIRROR_PAGE: usize = 0x1_0000;
    if base == 0 || len == 0 {
        return Vec::new();
    }
    let end = base.saturating_add(len);
    let first = base & !(MIRROR_PAGE - 1);
    let last = end.saturating_sub(1) & !(MIRROR_PAGE - 1);
    let count = (last - first) / MIRROR_PAGE + 1;
    let shown = crate::hle::kernelx::mirrors::shown_pages_at(first, count);
    let mut runs: Vec<(u64, u64)> = Vec::new();
    let mut cur_start: u64 = 0;
    for (idx, phys) in shown {
        if phys != 0 {
            continue;
        }
        let page_s = first.saturating_add(idx.saturating_mul(MIRROR_PAGE));
        let page_e = page_s.saturating_add(MIRROR_PAGE);
        let rel_s = page_s.max(base).saturating_sub(base) as u64;
        let rel_e = page_e.min(end).saturating_sub(base) as u64;
        if rel_s > cur_start {
            if let Some(last_r) = runs.last_mut().filter(|r| r.1 == cur_start) {
                last_r.1 = rel_s;
            } else {
                runs.push((cur_start, rel_s));
            }
        }
        if rel_e > cur_start {
            cur_start = rel_e;
        }
    }
    let len_u = len as u64;
    if cur_start < len_u {
        if let Some(last_r) = runs.last_mut().filter(|r| r.1 == cur_start) {
            last_r.1 = len_u;
        } else {
            runs.push((cur_start, len_u));
        }
    }
    runs
}

/// Byte overlap of `[off, off + len)` against sorted disjoint `runs`.
pub(super) fn overlap_bytes_with_runs(runs: &[(u64, u64)], off: u64, len: u64) -> u64 {
    if len == 0 || runs.is_empty() {
        return 0;
    }
    let end = off.saturating_add(len);
    let mut idx = runs.partition_point(|&(_, r_end)| r_end <= off);
    let mut sum = 0u64;
    while let Some(&(r_start, r_end)) = runs.get(idx) {
        if r_start >= end {
            break;
        }
        let lo = r_start.max(off);
        let hi = r_end.min(end);
        if hi > lo {
            sum = sum.saturating_add(hi - lo);
        }
        idx += 1;
    }
    sum
}

fn format_mip_buckets(mip_mapped: &[u64; 16], mip_total: &[u64; 16]) -> String {
    let mb = |b: u64| b >> 20;
    let m3_map: u64 = mip_mapped[3..].iter().copied().sum();
    let m3_tot: u64 = mip_total[3..].iter().copied().sum();
    let mut parts = Vec::with_capacity(4);
    for m in 0..3 {
        if mip_total[m] > 0 {
            parts.push(format!("m{m}:{}/{}", mb(mip_mapped[m]), mb(mip_total[m])));
        }
    }
    if m3_tot > 0 {
        parts.push(format!("m3+:{}/{}", mb(m3_map), mb(m3_tot)));
    }
    parts.join(",")
}

pub(super) fn format_deferred_fallback_table(rows: &[(FallbackGroupKey, FallbackGroupAcc)], elapsed_ms: u128) -> Option<String> {
    if rows.is_empty() {
        return None;
    }
    let mut sorted: Vec<_> = rows.iter().collect();
    sorted.sort_by(|a, b| b.1.bytes.cmp(&a.1.bytes).then_with(|| b.1.count.cmp(&a.1.count)).then_with(|| a.0.cmp(&b.0)));
    let (mut tot_n, mut tot_b, mut tot_up, mut tot_req) = (0u64, 0u64, 0u64, 0u64);
    let (mut tot_coh_n, mut tot_coh_b) = (0u64, 0u64);
    let (mut tot_sh_n, mut tot_sh_b) = (0u64, 0u64);
    let (mut tot_nl_n, mut tot_nl_b) = (0u64, 0u64);
    let (mut tot_tmap, mut tot_ttot) = (0u64, 0u64);
    let mut tot_mip_map = [0u64; 16];
    let mut tot_mip_tot = [0u64; 16];
    let mut parts = Vec::with_capacity(sorted.len().min(12));
    for (k, a) in &sorted {
        tot_n += a.count;
        tot_b = tot_b.saturating_add(a.bytes);
        tot_up += a.uploaded;
        tot_req += a.req_levels_sum;
        tot_coh_n += a.coh_count;
        tot_coh_b = tot_coh_b.saturating_add(a.coh_bytes);
        tot_sh_n += a.shadowed_count;
        tot_sh_b = tot_sh_b.saturating_add(a.shadowed_bytes);
        tot_nl_n += a.no_layout_count;
        tot_nl_b = tot_nl_b.saturating_add(a.no_layout_bytes);
        tot_tmap = tot_tmap.saturating_add(a.title_mapped);
        tot_ttot = tot_ttot.saturating_add(a.title_total);
        for m in 0..16 {
            tot_mip_map[m] = tot_mip_map[m].saturating_add(a.mip_mapped[m]);
            tot_mip_tot[m] = tot_mip_tot[m].saturating_add(a.mip_total[m]);
        }
        if parts.len() < 12 {
            let avg = if a.count > 0 { a.req_levels_sum as f64 / a.count as f64 } else { 0.0 };
            let mip_str = format_mip_buckets(&a.mip_mapped, &a.mip_total);
            let title_part = if a.title_total > 0 {
                format!(" title_map={}/{}MB mips={mip_str}", a.title_mapped >> 20, a.title_total >> 20)
            } else {
                String::new()
            };
            let mut cols = String::new();
            if a.coh_count > 0 {
                cols.push_str(&format!(" coh={}/{}MB", a.coh_count, a.coh_bytes >> 20));
            }
            if a.shadowed_count > 0 {
                cols.push_str(&format!(" sh={}/{}MB", a.shadowed_count, a.shadowed_bytes >> 20));
            }
            if a.no_layout_count > 0 {
                cols.push_str(&format!(" no_lay={}/{}MB", a.no_layout_count, a.no_layout_bytes >> 20));
            }
            parts.push(format!(
                "{} layers={} mips={} fmt={}: n={} {} MB uploaded={}/{} req_mips_avg={avg:.1}{title_part}{cols}",
                k.reason,
                k.layers,
                k.levels,
                k.format_class,
                a.count,
                a.bytes >> 20,
                a.uploaded,
                a.count
            ));
        }
    }
    let tot_avg = if tot_n > 0 { tot_req as f64 / tot_n as f64 } else { 0.0 };
    let extra = if sorted.len() > 12 { format!(" (+{} more groups)", sorted.len() - 12) } else { String::new() };
    let tot_mip_parts: Vec<String> = (0..16)
        .filter(|&m| tot_mip_tot[m] > 0)
        .map(|m| format!("m{m}={}/{}", tot_mip_map[m] >> 20, tot_mip_tot[m] >> 20))
        .collect();
    let tot_title_part = if tot_ttot > 0 {
        format!(" title_map={}/{} MB by_mip(map/tot MB): {}", tot_tmap >> 20, tot_ttot >> 20, tot_mip_parts.join(" "))
    } else {
        String::new()
    };
    let tot_cols = format!(
        " coh={tot_coh_n}/{}MB sh={tot_sh_n}/{}MB no_lay={tot_nl_n}/{}MB",
        tot_coh_b >> 20,
        tot_sh_b >> 20,
        tot_nl_b >> 20
    );
    Some(format!(
        "deferred fallback table: TOTAL n={tot_n} {} MB uploaded={tot_up}/{tot_n} req_mips_avg={tot_avg:.1}{tot_title_part}{tot_cols}; {}{extra} (counted in {elapsed_ms} ms)",
        tot_b >> 20,
        parts.join(" | "),
    ))
}

/// Periodic log-only breakdown table of live large deferred fallback textures (reason, layers,
/// levels, format class, bytes, uploaded count, SRV-requested mip levels, committed/mapped
/// title memory across active non-coherent textures using one query per texture, and separate
/// columns for coherent-window, shadowed, and missing-layout entries).
pub fn deferred_fallback_table_line() -> Option<String> {
    if !any_deferred() {
        return None;
    }
    let started = std::time::Instant::now();
    let mut items: Vec<(FallbackGroupKey, [usize; 2], u64, bool, u64)> = Vec::new();
    {
        let g = DEFERRED.lock().unwrap();
        let m = g.as_ref()?;
        for (&placeholder, e) in m {
            if e.prefer_committed || e.prefer_small_tex || e.is_castable_alias || e.materialized_reserved {
                continue;
            }
            let Some(real) = e.materialized.as_ref() else { continue };
            let key = FallbackGroupKey {
                reason: e.fallback_reason.unwrap_or(DeferredFallbackReason::Other).label(),
                layers: if e.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { e.desc.DepthOrArraySize.max(1) },
                levels: e.desc.MipLevels.max(1),
                format_class: format_class(e.desc.Format),
            };
            let req = e.fallback_srv_mip_mask.load(std::sync::atomic::Ordering::Relaxed).count_ones() as u64;
            items.push((key, [placeholder, real.as_raw() as usize], e.committed_bytes, e.fallback_uploaded, req));
        }
    }
    if items.is_empty() {
        return None;
    }
    let names: Vec<[usize; 2]> = items.iter().map(|it| it.1).collect();
    let layouts = super::super::title_textures::fallback_title_layouts(&names);
    let uma = crate::gpu::uma::existing();
    let mut groups: std::collections::BTreeMap<FallbackGroupKey, FallbackGroupAcc> = std::collections::BTreeMap::new();
    for ((key, _, committed_bytes, uploaded, req), layout) in items.into_iter().zip(layouts) {
        let acc = groups.entry(key).or_default();
        acc.count += 1;
        acc.bytes = acc.bytes.saturating_add(committed_bytes);
        if uploaded {
            acc.uploaded += 1;
        }
        acc.req_levels_sum += req;
        match layout {
            super::super::title_textures::FallbackTitleLayout::Active { base, paged, tex } => {
                let tex_size = tex.size();
                if !paged && uma.is_some_and(|u| u.is_committed(base)) {
                    acc.coh_count += 1;
                    acc.coh_bytes = acc.coh_bytes.saturating_add(tex_size);
                } else if tex_size > 0 {
                    let runs = if paged {
                        paged_mapped_runs_at(base, tex_size as usize)
                    } else {
                        committed_runs_at(base, tex_size as usize)
                    };
                    acc.title_total = acc.title_total.saturating_add(tex_size);
                    acc.title_mapped = acc.title_mapped.saturating_add(overlap_bytes_with_runs(&runs, 0, tex_size));
                    let n_mips = (tex.mips as usize).min(16);
                    for mip in 0..n_mips {
                        for (off, len) in tex.mip_byte_ranges(mip) {
                            acc.mip_total[mip] = acc.mip_total[mip].saturating_add(len);
                            acc.mip_mapped[mip] = acc.mip_mapped[mip].saturating_add(overlap_bytes_with_runs(&runs, off, len));
                        }
                    }
                }
            }
            super::super::title_textures::FallbackTitleLayout::Shadowed { tex_bytes } => {
                acc.shadowed_count += 1;
                acc.shadowed_bytes = acc.shadowed_bytes.saturating_add(tex_bytes);
            }
            super::super::title_textures::FallbackTitleLayout::Missing => {
                acc.no_layout_count += 1;
                acc.no_layout_bytes = acc.no_layout_bytes.saturating_add(committed_bytes);
            }
        }
    }
    let rows: Vec<_> = groups.into_iter().collect();
    format_deferred_fallback_table(&rows, started.elapsed().as_millis())
}

/// How much video memory the materialized deferred textures hold whose memory the title no longer
/// keeps for them. UCL cannot see which textures the title's shaders still sample (their views
/// stay in the heap), so only these could go back to video memory without a guess. For a line a
/// minute with `UCL_ACTIVITY=1`: it asks the system about each texture's pages.
pub fn deferred_memory_census() -> Option<String> {
    if !any_deferred() {
        return None;
    }
    // (names, small committed, its bytes)
    let mut names = Vec::new();
    let mut held = Vec::new();
    {
        let g = DEFERRED.lock().unwrap();
        for (&key, e) in g.as_ref()? {
            let Some(real) = e.materialized.as_ref().filter(|_| !e.is_castable_alias) else { continue };
            names.push([key, real.as_raw() as usize]);
            held.push((!e.materialized_reserved, e.committed_bytes));
        }
    }
    if names.is_empty() {
        return None;
    }
    {
        let g = PAGES.lock().unwrap();
        for ([_, real], h) in names.iter().zip(&mut held).filter(|(_, h)| !h.0) {
            h.1 = g.values().flatten().find_map(|p| p.targets.get(real)).map_or(0, target_mapped_bytes);
        }
    }
    let places = super::super::title_textures::places(&names);
    let kinds = places.iter().map(|p| match *p {
        super::super::title_textures::Place::Own(at, len) => match (committed_bytes_at(at, len), len) {
            (0, _) => 3,
            (c, len) if c < len => 1,
            _ => 0,
        },
        super::super::title_textures::Place::Paged(at, len) => match crate::hle::kernelx::mirrors::unmapped_pages(at, len) {
            (0, _) => 2,
            (gone, all) if gone < all => 8,
            _ => 7,
        },
        super::super::title_textures::Place::TakenOver { unmapped: false, same: false } => 4,
        super::super::title_textures::Place::TakenOver { unmapped: false, same: true } => 9,
        super::super::title_textures::Place::TakenOver { unmapped: true, .. } => 5,
        super::super::title_textures::Place::Unknown => 6,
    });
    Some(memory_census_report(kinds.zip(held).map(|(k, (small, bytes))| (k, small, bytes))))
}

/// Bytes of `[at, at + len)` that are committed.
fn committed_bytes_at(at: usize, len: usize) -> usize {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
    let (end, mut p, mut sum) = (at.saturating_add(len), at, 0);
    while p < end {
        // SAFETY: the call takes any address and writes `m` only
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(p as *const _, &mut m, std::mem::size_of_val(&m)) } == 0 {
            break;
        }
        let next = (m.BaseAddress as usize).saturating_add(m.RegionSize).min(end);
        if next <= p {
            break;
        }
        if m.State == MEM_COMMIT {
            sum += next - p;
        }
        p = next;
    }
    sum
}

/// `deferred_memory_census` of (kind, small committed, bytes).
pub(super) fn memory_census_report(textures: impl Iterator<Item = (usize, bool, u64)>) -> String {
    const NAMES: [&str; 10] = ["memory there", "partly given back", "paged", "given back", "taken over, still mapped", "taken over, unmapped", "not known", "paged, no page left", "paged, some pages left", "taken over by one at the same place"];
    let mut by = [[(0u64, 0u64); 2]; NAMES.len()];
    for (kind, small, bytes) in textures {
        let b = &mut by[kind][usize::from(small)];
        b.0 += 1;
        b.1 += bytes;
    }
    let parts: Vec<String> = NAMES
        .iter()
        .zip(&by)
        .filter(|(_, b)| b[0].0 + b[1].0 > 0)
        .map(|(n, [r, c])| format!("{n}: {} reserved ({} MB), {} committed ({} MB)", r.0, r.1 >> 20, c.0, c.1 >> 20))
        .collect();
    format!("deferred textures by the title's memory: {}", parts.join("; "))
}

/// `deferred_materialized_va_line` of `tiles` ((tiles, tiles with pages) of each materialized
/// reserved texture), the small committed ones (count, bytes) and the fallback committed count.
pub(super) fn materialized_va_report(tiles: &[(u64, u64)], small_committed: (u64, u64), fallback_committed: u64) -> String {
    const BLOCK: u64 = 2 << 20;
    // by 2 MiB blocks of VA: 1, 2, 3-4, 5-8, 9+
    const NAMES: [&str; 5] = ["1 block", "2", "3-4", "5-8", "9+"];
    let bucket = |blocks: u64| match blocks {
        0..=1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        _ => 4,
    };
    // (textures, blocks, VA bytes, resident bytes)
    let mut by = [(0u64, 0u64, 0u64, 0u64); 5];
    for &(total, mapped) in tiles {
        let va = total * PAGE as u64;
        let blocks = va.div_ceil(BLOCK).max(1);
        let b = &mut by[bucket(blocks)];
        b.0 += 1;
        b.1 += blocks;
        b.2 += va;
        b.3 += mapped.min(total) * PAGE as u64;
    }
    let sum = by.iter().fold((0u64, 0u64, 0u64, 0u64), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3));
    let parts = NAMES
        .iter()
        .zip(by.iter())
        .map(|(name, b)| format!("{name}: {} ({} MB VA, {} MB resident)", b.0, b.2 >> 20, b.3 >> 20))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "deferred materialized VA: {} reserved textures hold {} MB of VA in {} x2M blocks, {} MB resident ({}%); by blocks of VA: {parts}; committed: {} small ({} MB), {} fallback",
        sum.0,
        sum.2 >> 20,
        sum.1,
        sum.3 >> 20,
        if sum.2 == 0 { 0 } else { sum.3 * 100 / sum.2 },
        small_committed.0,
        small_committed.1 >> 20,
        fallback_committed,
    )
}

/// Periodic `UCL_ACTIVITY=1` telemetry line for deferred lazy sampled textures (large reserved-target
/// and optional small committed-target reported separately).
pub fn deferred_lazy_summary() -> Option<String> {
    let s = |i: usize| DEFERRED_STATS[i].load(std::sync::atomic::Ordering::Relaxed);
    let sm = |i: usize| DEFERRED_SMALL_STATS[i].load(std::sync::atomic::Ordering::Relaxed);
    let sm_end = |i: usize| DEFERRED_SMALL_ENDED_STATS[i].load(std::sync::atomic::Ordering::Relaxed);
    let stx = |i: usize| DEFERRED_SMALL_TEX_STATS[i].load(std::sync::atomic::Ordering::Relaxed);
    let created = s(2);
    let small_created = sm(2);
    let stx_created = stx(6);
    let eager_1d3d = super::super::small_tex::eager_1d3d_stats();
    if created == 0 && small_created == 0 && stx_created == 0 && eager_1d3d.0 == 0 {
        return None;
    }
    let saved_2m: u64 = DEFERRED
        .lock()
        .unwrap()
        .as_ref()
        .map(|m| {
            m.values()
                .filter(|e| !e.prefer_committed && !e.prefer_small_tex && e.materialized.is_none())
                .map(|e| estimated_2m_blocks(&e.desc, e.console_bytes))
                .sum()
        })
        .unwrap_or(0);
    let why_of = |kind: usize| {
        MaterializeWhy::NAMES
            .iter()
            .zip(&MATERIALIZE_WHY[kind])
            .map(|(name, n)| format!("{name} {}", n.load(std::sync::atomic::Ordering::Relaxed)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let why = why_of(0);
    let w = |i: usize| REWRITE_WAITS[i].load(std::sync::atomic::Ordering::Relaxed);
    let (wall_ms, backlog_ms) = {
        let a = PRESENT_ADAPTIVE_STATE.lock().unwrap();
        (a.wall_ms(std::time::Instant::now()), a.last_backlog_ms)
    };
    let present_drain = format_present_drain_stats(
        present_rewrite_stats_snapshot(&PRESENT_REWRITE_STATS),
        wall_ms,
        backlog_ms,
    );
    let (waiting_textures, oldest_waiting_ms) = pending_rewrite_snapshot();
    let epochs_poisoned = {
        let g = SHARED_VIEW_EPOCHS.lock().unwrap();
        g.poisoned || g.pending.iter().any(|(_, state)| matches!(state, EpochRetirement::Poisoned))
    };
    let rewrite_tail = if epochs_poisoned {
        "rewrites suspended (epoch poisoned)".to_string()
    } else {
        format!(
            "{} textures waiting, oldest {} ms, max waited {} ms",
            waiting_textures,
            oldest_waiting_ms,
            w(4),
        )
    };
    let small_part = if small_created > 0 {
        let ended_part = if sm_end(0) > 0 {
            format!(" + {} ended ({} MB saved)", sm_end(0), sm_end(1) >> 20)
        } else {
            String::new()
        };
        format!(
            "; small->committed: live {} never-mat ({} MB saved){ended_part} + {} committed ({} MB) (total: {} created, {} committed, {} destroyed-deferred; committed by: {})",
            sm(0),
            sm(5) >> 20,
            sm(1),
            sm(6) >> 20,
            small_created,
            sm(3),
            sm(4),
            why_of(1),
        )
    } else {
        String::new()
    };
    let small_tex_part = if stx_created > 0 || eager_1d3d.0 > 0 {
        let zc = super::super::small_tex::zero_copy_stats();
        let ezf = super::super::small_tex::eager_zero_copy_failed();
        let ezf_part = if ezf > 0 { format!(", eager-zero-fail: {ezf}") } else { String::new() };
        let dq = dead_textures::small_queue_len();
        let ds = dead_textures::small_stale_stats();
        let ss = dead_textures::small_live_srv_stats();
        let sc = dead_textures::small_cover_diag_stats();
        let (gc, gb, ec, eb, h_bytes, h_us) = dead_textures::small_evidence_gauges();
        let (nk, nb, nw, pc, pb) = dead_textures::small_nolc_and_part_gauges();
        let (mk_m, mk_c, mk_gc) = dead_textures::marker_stats();
        let markers_part = if dead_textures::markers_enabled() || mk_m > 0 || mk_c > 0 || mk_gc > 0 {
            format!("; markers(mag2d={mk_m} cyan={mk_c} gone_cp={mk_gc})")
        } else {
            String::new()
        };
        let ro = super::super::small_tex::reuse_owner_stats();
        let heap_mb = super::super::small_tex::heap_bytes_total() >> 20;
        format!(
            "; small->small_tex: live {} never-mat ({} MB) + {} ended ({} MB) + {} placed ({} MB) heap={}MB (total: {} created, {} placed, {} oom-stay; zero-reuse: {} [{} MB, {} subs, {} us, {} waits]{ezf_part}; reuse-owner: checked={} shared_real={} shared_ph={} tracked={} staging={} lists={} skipped={}; small_srv: with_srv={} slots={} nulled_tex={} back={}; small_cover(w_yes/no): eq={}/{} cont={}/{} part={}/{} unk={}; small_ev_ended(ch={}/{}M az={}/{}M) small_ev_live(same={}/{}M part={}/{}M unk_no={}/{}M unk_pk={}/{}M unk_gw={}/{}M nolc={}/{}M hash={}M/{}ms); nolc_kind(twin={}/{}M sh_only={}/{}M none={}/{}M sw={}/{}M); part_share(<25={}/{}M 25-75={}/{}M >75={}/{}M){markers_part}; dead-q: {dq} (stale: g={} r={} p={} st={} ne={}); eager-1d3d: {} live [{} MB, {} total]; placed by: {})",
            stx(0),
            stx(1) >> 20,
            stx(2),
            stx(3) >> 20,
            stx(4),
            stx(5) >> 20,
            heap_mb,
            stx_created,
            stx(7),
            stx(10),
            zc.0,
            zc.1 >> 20,
            zc.2,
            zc.3,
            zc.4,
            ro[0],
            ro[1],
            ro[2],
            ro[3],
            ro[4],
            ro[5],
            ro[6],
            ss[0],
            ss[1],
            ss[2],
            ss[3],
            sc[0],
            sc[1],
            sc[2],
            sc[3],
            sc[4],
            sc[5],
            sc[6],
            ec[0], eb[0] >> 20,
            ec[1], eb[1] >> 20,
            gc[0], gb[0] >> 20,
            gc[1], gb[1] >> 20,
            gc[2], gb[2] >> 20,
            gc[3], gb[3] >> 20,
            gc[4], gb[4] >> 20,
            gc[5], gb[5] >> 20,
            h_bytes >> 20,
            h_us / 1000,
            nk[0], nb[0] >> 20,
            nk[1], nb[1] >> 20,
            nk[2], nb[2] >> 20,
            nw[0], nw[1] >> 20,
            pc[0], pb[0] >> 20,
            pc[1], pb[1] >> 20,
            pc[2], pb[2] >> 20,
            ds[0],
            ds[1],
            ds[2],
            ds[3],
            ds[4],
            eager_1d3d.1,
            eager_1d3d.2 >> 20,
            eager_1d3d.0,
            why_of(2),
        )
    } else {
        String::new()
    };
    let (dl_res, dl_miss) = super::super::title_textures::download_deferred_stats();
    let (gw_whole, gw_partial) = deferred_gpu_write_copy_stats();
    let gw_multi = DEFERRED_GPU_WRITE_MULTI_SUB.load(std::sync::atomic::Ordering::Relaxed);
    let gw_multi_unwritten = DEFERRED_GPU_WRITE_MULTI_SUB_UNWRITTEN.load(std::sync::atomic::Ordering::Relaxed);
    let owed_ok = OWED_INIT_OK.load(std::sync::atomic::Ordering::Relaxed);
    let owed_fail = OWED_INIT_FAILED.load(std::sync::atomic::Ordering::Relaxed);
    let owed_unpaid = OWED_DROPPED_UNPAID.load(std::sync::atomic::Ordering::Relaxed);
    let res_ok = OWED_RESIDUAL_OK.load(std::sync::atomic::Ordering::Relaxed);
    let res_fail = OWED_RESIDUAL_FAILED.load(std::sync::atomic::Ordering::Relaxed);
    let res_put_off = OWED_RESIDUAL_PUT_OFF.load(std::sync::atomic::Ordering::Relaxed);
    let skip_ncpu = OWED_SKIP_NON_CPU_BACKED.load(std::sync::atomic::Ordering::Relaxed);
    let skip_sh = OWED_SKIP_SHADOWED_SHARED.load(std::sync::atomic::Ordering::Relaxed);
    let skip_alias = OWED_SKIP_ALIASED.load(std::sync::atomic::Ordering::Relaxed);
    let skip_unmap = OWED_SKIP_UNMAPPED.load(std::sync::atomic::Ordering::Relaxed);
    let (copy_skips, barrier_skips) = super::super::list_x::deferred_skip_counts();
    let kickoff_tw = super::super::list_x::kickoff_texture_write_count();
    let upload_q = super::super::title_textures::upload_queue_timing_summary();
    let va_rev = super::super::title_textures::view_at_revive_stats();
    let srv_ended = srv_on_ended_placeholder_count();
    let fence_dl_part = format!(
        "; fence-dl: resolved {dl_res}, not-mat {dl_miss}; gpu-write-mat: whole {gw_whole}, partial {gw_partial}, multi-sub {gw_multi} (unwritten {gw_multi_unwritten}); owed-init: ok {owed_ok}, fail {owed_fail}, unpaid {owed_unpaid}, residual ok {res_ok}/fail {res_fail}/put-off {res_put_off} (skip non-cpu={skip_ncpu}, shadowed-shared={skip_sh}, aliased={skip_alias}, unmapped={skip_unmap}); view_at_revive(cov={} end={} up={} same={} ref_pl={} ct={} cl={} cs={} gw_k={} gw_c={}); srv_on_ended={srv_ended}; kickoff-tex-writes {kickoff_tw}; mat-skips: copy {copy_skips}, barrier {barrier_skips}; {upload_q}",
        va_rev[0], va_rev[1], va_rev[2], va_rev[3], va_rev[4], va_rev[5], va_rev[6], va_rev[7], va_rev[8], va_rev[9],
    );
    let check_part = check_deferred_placeholder_summary()
        .map(|s| format!("; {s}"))
        .unwrap_or_default();
    let lat_part = rewrite_latency_summary()
        .map(|s| format!("; {s}"))
        .unwrap_or_default();
    maybe_spawn_deferred_srv_census();
    let stale_armed = super::super::list_x::stale_armed_waits_pruned();
    Some(format!(
        "deferred lazy textures: live {} deferred (~{}x2M VA saved) + {} materialized; total: {} created, {} materialized, {} srv-rewritten, {} destroyed-deferred{small_part}{small_tex_part}{fence_dl_part}{check_part}{lat_part}; materialized by: {why}; srv-rewrite flushes {} ({} ms waited, max {} ms, {} not quiet; {present_drain}; stale_armed_pruned={stale_armed}; {rewrite_tail})",
        s(0),
        saved_2m,
        s(1),
        created,
        s(3),
        s(4),
        s(5),
        w(0),
        w(1) / 1000,
        w(2) / 1000,
        w(3),
    ))
}

/// Log-only gauge splitting materialized `small->committed` entries (`rev#4230` Items 1-2).
pub fn small_committed_gauge_line() -> Option<String> {
    if !any_deferred() {
        return None;
    }
    let entries: Vec<(usize, u64)> = DEFERRED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or_else(Vec::new, |m| {
            m.iter()
                .filter(|(_, e)| e.prefer_committed && !e.prefer_small_tex && e.materialized.is_some())
                .map(|(&placeholder, e)| (placeholder, e.committed_bytes))
                .collect()
        });
    if entries.is_empty() {
        return None;
    }
    let gauge = super::super::title_textures::small_committed_gauge_snapshot(&entries);
    Some(gauge.format_line())
}

#[cfg(test)]
mod deferred_soft_reclaim_tests {
    #![cfg(feature = "t-d3d12x-vram")]
    use super::*;
    use std::cell::Cell;
    use std::time::{Duration, Instant};

    /// Pure model of `deferred.rs`'s fallback control flow (soft `budget_refused_bind` vs real
    /// `E_OUTOFMEMORY` at resource creation): soft refusals go through `SoftBudgetReclaimGate` and
    /// skip redundant post-reclaim reserve/fallback retries when suppressed, whereas real
    /// `E_OUTOFMEMORY` ALWAYS executes full synchronous reclaim unconditionally.
    #[allow(clippy::too_many_arguments)]
    fn run_deferred_fallback_step(
        gate: &mut SoftBudgetReclaimGate,
        now: Instant,
        epochs: SoftReclaimEpochs,
        budget_refused_bind: bool,
        fallback_pressure: bool,
        need_bytes: u64,
        trims_non_local: bool,
        create_hr: Result<(), HRESULT>,
        mut run_soft_reclaim: impl FnMut() -> u64,
        mut retry_reserve: impl FnMut(),
        mut run_oom_reclaim: impl FnMut(),
    ) -> SoftReclaimOutcome {
        let mut soft_outcome = SoftReclaimOutcome::Suppressed;
        if budget_refused_bind && fallback_pressure {
            if gate.try_begin(now, epochs, trims_non_local).is_ok() {
                let freed = run_soft_reclaim();
                gate.finish(now, freed, need_bytes, epochs);
                soft_outcome = SoftReclaimOutcome::Ran { freed_bytes: freed };
                retry_reserve();
            }
        }
        if create_hr == Err(windows::Win32::Foundation::E_OUTOFMEMORY.0) {
            run_oom_reclaim();
        }
        soft_outcome
    }

    #[test]
    fn repeated_soft_budget_refusals_do_not_storm_reclaim_while_real_oom_always_runs_full_reclaim() {
        let mut gate = SoftBudgetReclaimGate::new();
        let t0 = Instant::now();
        let mut epochs = SoftReclaimEpochs { reclaim_open: 1, backoff_reset: 1, retired_heaps: 1 };
        let soft_runs = Cell::new(0u32);
        let reserve_retries = Cell::new(0u32);
        let oom_runs = Cell::new(0u32);

        // Simulate a 23-texture refresh burst where every texture hits soft `budget_refused_bind`
        // and the first reclaim yields 0 bytes: only 1 synchronous soft reclaim runs; the other 22
        // are suppressed immediately with zero duplicate reserve retries.
        for i in 0..23u64 {
            let outcome = run_deferred_fallback_step(
                &mut gate,
                t0 + Duration::from_millis(i * 2),
                epochs,
                true,
                true,
                1 << 20,
                false,
                Ok(()),
                || {
                    soft_runs.set(soft_runs.get() + 1);
                    0
                },
                || reserve_retries.set(reserve_retries.get() + 1),
                || oom_runs.set(oom_runs.get() + 1),
            );
            if i == 0 {
                assert_eq!(outcome, SoftReclaimOutcome::Ran { freed_bytes: 0 });
            } else {
                assert_eq!(outcome, SoftReclaimOutcome::Suppressed);
            }
        }
        assert_eq!(soft_runs.get(), 1, "zero-yield soft refusal burst must run at most 1 reclaim");
        assert_eq!(reserve_retries.get(), 1, "suppressed refusals must skip redundant double-reserve");
        assert_eq!(oom_runs.get(), 0);
        assert_eq!(gate.counts(), (1, 22));

        // While soft-budget reclaim is STILL suppressed in backoff, a real `E_OUTOFMEMORY` on
        // committed resource creation MUST STILL invoke full synchronous OOM reclaim unconditionally!
        let oom_step = run_deferred_fallback_step(
            &mut gate,
            t0 + Duration::from_millis(100),
            epochs,
            true,
            true,
            1 << 20,
            false,
            Err(windows::Win32::Foundation::E_OUTOFMEMORY.0),
            || {
                soft_runs.set(soft_runs.get() + 1);
                0
            },
            || reserve_retries.set(reserve_retries.get() + 1),
            || oom_runs.set(oom_runs.get() + 1),
        );
        assert_eq!(oom_step, SoftReclaimOutcome::Suppressed, "soft gate stays suppressed in cooldown");
        assert_eq!(oom_runs.get(), 1, "real E_OUTOFMEMORY must ALWAYS run full synchronous reclaim");

        // Once a progress epoch advances (e.g. GPU retirement completed or budget reopened), soft
        // budget reclaim immediately re-opens without waiting out the cooldown.
        epochs.retired_heaps += 1;
        let reopened = run_deferred_fallback_step(
            &mut gate,
            t0 + Duration::from_millis(110),
            epochs,
            true,
            true,
            1 << 20,
            false,
            Ok(()),
            || {
                soft_runs.set(soft_runs.get() + 1);
                16 << 20
            },
            || reserve_retries.set(reserve_retries.get() + 1),
            || oom_runs.set(oom_runs.get() + 1),
        );
        assert_eq!(reopened, SoftReclaimOutcome::Ran { freed_bytes: 16 << 20 });
        assert_eq!(soft_runs.get(), 2);
        assert_eq!(reserve_retries.get(), 2);
        assert_eq!(gate.zero_yield_streak(), 0);
    }
}

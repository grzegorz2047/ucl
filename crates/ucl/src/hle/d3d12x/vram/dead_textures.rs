//! `UCL_RELEASE_DEAD_TEXTURES=1`: deferred textures the title no longer uses go back to their
//! placeholder.
//!
//! A streaming title keeps thousands of texture objects whose memory it has long given to newer
//! textures. Their tiles are off by then (they read zeros), but each still holds a reserved
//! resource: a place among the lazy textures (`UCL_VRAM_TIER1_LAZY_MAX`) and, on the PS5, CPU page
//! tables, which only the end of the resource gives back. Here the resource itself ends, once the
//! texture's memory has been another's for `DEAD_FOR`:
//!
//! 1. the placeholder's descriptors in the shared heap become null views. A T# the title keeps
//!    only names an index of that heap: for a large reserved texture its tiles were already off
//!    (so it reads the zeros it read before), whereas for a `prefer_committed` small committed
//!    texture (`UCL_RELEASE_DEAD_SMALL_TEXTURES=1`) nulling replaces retained texels with zeros
//!    after `DEAD_FOR` and a draw through an old T# does not revive it (only a new view, barrier,
//!    copy, or uncover does);
//! 2. the entry is unmaterialized again: if the title comes back to the texture, its next upload,
//!    barrier or view makes a new resource, in the state the title's work left the old one in.
//!    While this switch is on, shared-heap SRVs of endable deferred textures remain tracked in
//!    `TRACKED_SRVS`, so `flush_deferred_srv_rewrites` restores any still-`GONE` slots on comeback
//!    while leaving slots rewritten, copied over, or raw-overwritten meanwhile untouched;
//! 3. the resource waits `GRACE` for lists recorded with it to be submitted, then goes to
//!    `late_release`, which waits for the queues.
//!
//! Not done for a texture that has a view outside the shared heap (`pin`): nothing finds such a
//! view again, and a copy of it would name a resource that is gone.

use super::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// How long a texture's memory must have been another's.
const DEAD_FOR: Duration = Duration::from_secs(20);
/// How long its resource then still waits before it goes to `late_release`.
const GRACE: Duration = Duration::from_secs(10);
/// How often the textures are looked at, how many large ones end at a look, and the time budget
/// for draining dead small textures (and their `GRACE` maturation queue) per look (Req (f)).
const EVERY: Duration = Duration::from_millis(250);
const AT_ONCE: usize = 32;
const SMALL_DRAIN_BUDGET: Duration = Duration::from_millis(1);

/// `[0]` resources ended, `[1]` descriptors nulled, `[2]` textures that came back, `[3]` left alone
/// for a view outside the shared heap, `[4]` views restored on comeback.
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Small (`prefer_committed`) cumulative stats: `[0]` ended count, `[1]` ended bytes, `[2]` came back.
static SMALL_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Small FIFO queue `Stale` exit counts by reason (Claude #4174):
/// `[0]` gone or uncovered, `[1]` revived, `[2]` pinned, `[3]` state (multi-state or write state,
/// requeued with `now`), `[4]` not endable.
static SMALL_STALE_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Latest observed `pending_small.len()` backlog for `UCL_ACTIVITY=1` summaries.
static SMALL_QUEUE_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Small (`prefer_committed` / `prefer_small_tex`) live-SRV-at-end stats:
/// `[0]` ended small textures with `live_srvs > 0` in `TRACKED_SRVS`,
/// `[1]` total live tracked SRV slots across those textures,
/// `[2]` ended small textures where `resource_gone` nulled `> 0` slots,
/// `[3]` ended small textures with live SRV or nulled slot that later came back.
static SMALL_LIVE_SRV_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Public snapshot of `SMALL_LIVE_SRV_STATS`.
pub(in crate::hle::d3d12x) fn small_live_srv_stats() -> [u64; 4] {
    std::array::from_fn(|i| SMALL_LIVE_SRV_STATS[i].load(Ordering::Relaxed))
}

/// Diagnostic-only cover stats at end of each small texture (`rev#4222` b):
/// `[0]` equal + written_yes, `[1]` equal + written_no,
/// `[2]` contains + written_yes, `[3]` contains + written_no,
/// `[4]` partial + written_yes, `[5]` partial + written_no,
/// `[6]` unknown (`None`).
static SMALL_COVER_DIAG: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Public snapshot of `SMALL_COVER_DIAG`.
pub(in crate::hle::d3d12x) fn small_cover_diag_stats() -> [u64; 7] {
    std::array::from_fn(|i| SMALL_COVER_DIAG[i].load(Ordering::Relaxed))
}

/// `rev#4226` #4 live gauges for items currently kept in `pending_small`:
/// `[0]` same, `[1]` partly, `[2]` unk_no_hashes, `[3]` unk_partly_known,
/// `[4]` unk_gpu_written, `[5]` no_live_cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum SmallGaugeClass {
    Same = 0,
    Partly = 1,
    UnkNoHashes = 2,
    UnkPartlyKnown = 3,
    UnkGpuWritten = 4,
    NoLiveCover = 5,
}

static SMALL_GAUGE_COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static SMALL_GAUGE_BYTES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Cumulative ended counts/bytes by endable evidence (`[0]` changed, `[1]` all_zero).
static SMALL_ENDED_EV_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static SMALL_ENDED_EV_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// `rev#4390` §1: zero-page-read live gauges for `NoLiveCover` items by table overlap kind:
/// `[0]` twin (`SameRangeLive`), `[1]` `ShadowedOnly`, `[2]` `NothingOverlaps`.
static SMALL_NOLC_KIND_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static SMALL_NOLC_KIND_BYTES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// `rev#4390` §1: subset of `NoLiveCover` items present in `Table::shadowed_writers`.
static SMALL_NOLC_WRITERS_COUNT: AtomicU64 = AtomicU64::new(0);
static SMALL_NOLC_WRITERS_BYTES: AtomicU64 = AtomicU64::new(0);
/// `rev#4383`: live gauges for live-covered `Partly` items by changed-page share (`<25%`, `25-75%`, `>75%`).
static SMALL_PART_SHARE_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static SMALL_PART_SHARE_BYTES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// `rev#4226` #6 hashing cost telemetry.
static SMALL_HASHED_BYTES: AtomicU64 = AtomicU64::new(0);
static SMALL_HASHED_US: AtomicU64 = AtomicU64::new(0);
/// `rev#4226` #5 marker write counters.
static MARKER_MAGENTA_WRITES: AtomicU64 = AtomicU64::new(0);
static MARKER_CYAN_WRITES: AtomicU64 = AtomicU64::new(0);

pub(in crate::hle::d3d12x) fn note_marker_magenta_writes(n: u64) {
    MARKER_MAGENTA_WRITES.fetch_add(n, Ordering::Relaxed);
}

pub(in crate::hle::d3d12x) fn note_marker_cyan_write() {
    MARKER_CYAN_WRITES.fetch_add(1, Ordering::Relaxed);
}

/// `(magenta_2d_writes, cyan_writes, gone_copies)`.
pub(in crate::hle::d3d12x) fn marker_stats() -> (u64, u64, u64) {
    (
        MARKER_MAGENTA_WRITES.load(Ordering::Relaxed),
        MARKER_CYAN_WRITES.load(Ordering::Relaxed),
        super::super::console_heap::gone_copy_count(),
    )
}

/// `(gauge_counts[6], gauge_bytes[6], ended_counts[2], ended_bytes[2], hashed_bytes, hashed_us)`.
pub(in crate::hle::d3d12x) fn small_evidence_gauges() -> ([u64; 6], [u64; 6], [u64; 2], [u64; 2], u64, u64) {
    (
        std::array::from_fn(|i| SMALL_GAUGE_COUNTS[i].load(Ordering::Relaxed)),
        std::array::from_fn(|i| SMALL_GAUGE_BYTES[i].load(Ordering::Relaxed)),
        std::array::from_fn(|i| SMALL_ENDED_EV_COUNTS[i].load(Ordering::Relaxed)),
        std::array::from_fn(|i| SMALL_ENDED_EV_BYTES[i].load(Ordering::Relaxed)),
        SMALL_HASHED_BYTES.load(Ordering::Relaxed),
        SMALL_HASHED_US.load(Ordering::Relaxed),
    )
}

/// `(nolc_kind_counts[3], nolc_kind_bytes[3], nolc_writers[2], part_share_counts[3], part_share_bytes[3])`.
pub(in crate::hle::d3d12x) fn small_nolc_and_part_gauges() -> ([u64; 3], [u64; 3], [u64; 2], [u64; 3], [u64; 3]) {
    (
        std::array::from_fn(|i| SMALL_NOLC_KIND_COUNTS[i].load(Ordering::Relaxed)),
        std::array::from_fn(|i| SMALL_NOLC_KIND_BYTES[i].load(Ordering::Relaxed)),
        [
            SMALL_NOLC_WRITERS_COUNT.load(Ordering::Relaxed),
            SMALL_NOLC_WRITERS_BYTES.load(Ordering::Relaxed),
        ],
        std::array::from_fn(|i| SMALL_PART_SHARE_COUNTS[i].load(Ordering::Relaxed)),
        std::array::from_fn(|i| SMALL_PART_SHARE_BYTES[i].load(Ordering::Relaxed)),
    )
}

fn set_item_nolc_diag(
    item: &mut SmallPendingItem,
    next: Option<(super::super::title_textures::SmallNolcDiag, u64)>,
) {
    if let Some((old_d, old_b)) = item.last_nolc_diag.take() {
        SMALL_NOLC_KIND_COUNTS[old_d.kind as usize].fetch_sub(1, Ordering::Relaxed);
        SMALL_NOLC_KIND_BYTES[old_d.kind as usize].fetch_sub(old_b, Ordering::Relaxed);
        if old_d.in_shadowed_writers {
            SMALL_NOLC_WRITERS_COUNT.fetch_sub(1, Ordering::Relaxed);
            SMALL_NOLC_WRITERS_BYTES.fetch_sub(old_b, Ordering::Relaxed);
        }
    }
    if let Some((new_d, new_b)) = next {
        SMALL_NOLC_KIND_COUNTS[new_d.kind as usize].fetch_add(1, Ordering::Relaxed);
        SMALL_NOLC_KIND_BYTES[new_d.kind as usize].fetch_add(new_b, Ordering::Relaxed);
        if new_d.in_shadowed_writers {
            SMALL_NOLC_WRITERS_COUNT.fetch_add(1, Ordering::Relaxed);
            SMALL_NOLC_WRITERS_BYTES.fetch_add(new_b, Ordering::Relaxed);
        }
        item.last_nolc_diag = Some((new_d, new_b));
    }
}

fn set_item_part_share(item: &mut SmallPendingItem, next: Option<(super::super::title_textures::SmallPartShare, u64)>) {
    if let Some((old_s, old_b)) = item.last_part_share.take() {
        SMALL_PART_SHARE_COUNTS[old_s as usize].fetch_sub(1, Ordering::Relaxed);
        SMALL_PART_SHARE_BYTES[old_s as usize].fetch_sub(old_b, Ordering::Relaxed);
    }
    if let Some((new_s, new_b)) = next {
        SMALL_PART_SHARE_COUNTS[new_s as usize].fetch_add(1, Ordering::Relaxed);
        SMALL_PART_SHARE_BYTES[new_s as usize].fetch_add(new_b, Ordering::Relaxed);
        item.last_part_share = Some((new_s, new_b));
    }
}

fn clear_item_gauges(item: &mut SmallPendingItem) {
    set_item_gauge(item, None);
    set_item_nolc_diag(item, None);
    set_item_part_share(item, None);
}

fn set_item_gauge(item: &mut SmallPendingItem, next: Option<(SmallGaugeClass, u64)>) {
    if let Some((old_c, old_b)) = item.last_gauge.take() {
        SMALL_GAUGE_COUNTS[old_c as usize].fetch_sub(1, Ordering::Relaxed);
        SMALL_GAUGE_BYTES[old_c as usize].fetch_sub(old_b, Ordering::Relaxed);
    }
    if let Some((new_c, new_b)) = next {
        SMALL_GAUGE_COUNTS[new_c as usize].fetch_add(1, Ordering::Relaxed);
        SMALL_GAUGE_BYTES[new_c as usize].fetch_add(new_b, Ordering::Relaxed);
        item.last_gauge = Some((new_c, new_b));
    }
    if next.is_none() {
        set_item_nolc_diag(item, None);
        set_item_part_share(item, None);
    }
}

/// Default-off diagnostic switch (`UCL_DEAD_TEX_MARKERS=1|on|true`):
/// - magenta 1x1x6 in slots of ended textures instead of null views,
/// - cyan 1x1x6 for views created on an ended placeholder.
pub(in crate::hle::d3d12x) fn markers_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = matches!(
            std::env::var("UCL_DEAD_TEX_MARKERS").ok().as_deref().map(str::trim),
            Some(v) if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
        );
        if on {
            crate::xlog_info!(
                "D3D12.X: UCL_DEAD_TEX_MARKERS=1 - ended texture slots bind magenta 1x1, ended placeholders bind cyan 1x1"
            );
        }
        on
    })
}

struct MarkerPair {
    magenta: ID3D12Resource,
    cyan: ID3D12Resource,
}
unsafe impl Send for MarkerPair {}

static MARKERS: Mutex<Option<HashMap<usize, Option<MarkerPair>>>> = Mutex::new(None);

unsafe fn create_solid_marker(dev: &ID3D12Device, rgba: [u8; 4]) -> Result<ID3D12Resource, (&'static str, i32)> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 1,
        Height: 1,
        DepthOrArraySize: 6,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut res: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &heap,
        D3D12_HEAP_FLAG_NONE,
        &desc,
        D3D12_RESOURCE_STATE_COMMON,
        None,
        &mut res,
    )
    .map_err(|e| ("CreateCommittedResource", e.code().0))?;
    let tex = res.ok_or(("CreateCommittedResource(null)", -1))?;
    for sub in 0u32..6 {
        tex.Map(sub, None, None).map_err(|e| ("Map", e.code().0))?;
        let wr = tex.WriteToSubresource(sub, None, rgba.as_ptr().cast(), 4, 4);
        tex.Unmap(sub, None);
        wr.map_err(|e| ("WriteToSubresource", e.code().0))?;
    }
    Ok(tex)
}

unsafe fn get_marker_for_device(dev: &ID3D12Device, cyan: bool) -> Option<ID3D12Resource> {
    let key = dev.as_raw() as usize;
    if let Some(pair_opt) = MARKERS.lock().unwrap().as_ref().and_then(|m| m.get(&key)) {
        return pair_opt
            .as_ref()
            .map(|p| if cyan { p.cyan.clone() } else { p.magenta.clone() });
    }
    // Create strictly outside `MARKERS` and `SLOT_WRITES`.
    let created = match (
        create_solid_marker(dev, [255, 0, 255, 255]),
        create_solid_marker(dev, [0, 255, 255, 255]),
    ) {
        (Ok(magenta), Ok(cyan_tex)) => {
            crate::xlog_info!(
                "D3D12.X: UCL_DEAD_TEX_MARKERS: created 1x1x6 magenta (2D-only on ended slots) and cyan marker textures"
            );
            Some(MarkerPair { magenta, cyan: cyan_tex })
        }
        (Err((stage, hr)), _) | (_, Err((stage, hr))) => {
            crate::xlog_warn!(
                "D3D12.X: UCL_DEAD_TEX_MARKERS: failed to create marker texture at {stage} (hr={hr:#x}); falling back to null views"
            );
            None
        }
    };
    let out = created
        .as_ref()
        .map(|p| if cyan { p.cyan.clone() } else { p.magenta.clone() });
    let mut g = MARKERS.lock().unwrap();
    let entry = g.get_or_insert_with(HashMap::new).entry(key).or_insert(created);
    entry
        .as_ref()
        .map(|p| if cyan { p.cyan.clone() } else { p.magenta.clone() })
        .or(out)
}

/// Return the 1x1x6 cyan marker texture for `dev_raw` (creating it lazily on first use).
pub(in crate::hle::d3d12x) unsafe fn cyan_marker_for_device(dev_raw: *mut std::ffi::c_void) -> Option<ID3D12Resource> {
    if !markers_enabled() || dev_raw.is_null() {
        return None;
    }
    let dev = ID3D12Device::from_raw_borrowed(&dev_raw)?;
    get_marker_for_device(dev, true)
}

/// Return the 1x1x6 magenta marker texture for `res`'s device (if `UCL_DEAD_TEX_MARKERS=1`).
unsafe fn magenta_marker_for_resource(res: &ID3D12Resource) -> Option<ID3D12Resource> {
    if !markers_enabled() {
        return None;
    }
    let mut dev: Option<ID3D12Device> = None;
    res.GetDevice(&mut dev).ok()?;
    let dev = dev?;
    get_marker_for_device(&dev, false)
}

/// Build an SRV description matching `orig` dimension for the 1x1x6 solid-color marker texture.
pub(in crate::hle::d3d12x) fn marker_srv_desc_for(orig: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let dim = orig.map_or(D3D12_SRV_DIMENSION_TEXTURE2D, |v| v.ViewDimension);
    let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: dim,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    match dim {
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                FirstArraySlice: 0,
                ArraySize: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            };
        }
        D3D12_SRV_DIMENSION_TEXTURECUBE => {
            desc.Anonymous.TextureCube = D3D12_TEXCUBE_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                ResourceMinLODClamp: 0.0,
            };
        }
        D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
            desc.Anonymous.TextureCubeArray = D3D12_TEXCUBE_ARRAY_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                First2DArrayFace: 0,
                NumCubes: 1,
                ResourceMinLODClamp: 0.0,
            };
        }
        _ => {
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            desc.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            };
        }
    }
    desc
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SmallPendingItem {
    due_at: Instant,
    seq: u64,
    backoff_secs: u64,
    res: usize,
    generation: u64,
    revival_gen: u64,
    last_gauge: Option<(SmallGaugeClass, u64)>,
    last_nolc_diag: Option<(super::super::title_textures::SmallNolcDiag, u64)>,
    last_part_share: Option<(super::super::title_textures::SmallPartShare, u64)>,
    part_share_scanned: bool,
}

impl Ord for SmallPendingItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.due_at
            .cmp(&other.due_at)
            .then_with(|| self.seq.cmp(&other.seq))
            .then_with(|| self.res.cmp(&other.res))
    }
}

impl PartialOrd for SmallPendingItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn next_backoff_secs(cur: u64) -> u64 {
    cur.max(DEAD_FOR.as_secs()).saturating_mul(2).min(160)
}

fn pending_bytes_of(res: usize) -> u64 {
    if !any_deferred() {
        return 0;
    }
    lock_deferred()
        .as_ref()
        .and_then(|m| m.get(&res))
        .map_or(0, |e| if e.committed_bytes > 0 { e.committed_bytes } else { e.deferred_bytes })
}

#[cfg(test)]
thread_local! {
    // (of the test's own thread: tests that run meanwhile keep theirs)
    static TEST_ENABLED_OVERRIDE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static TEST_SMALL_ENABLED_OVERRIDE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static TEST_END_SMALL_TEX_OVERRIDE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestEnabledGuard {
    prev: u8,
}

#[cfg(test)]
impl Drop for TestEnabledGuard {
    fn drop(&mut self) {
        TEST_ENABLED_OVERRIDE.set(self.prev);
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn enable_for_test() -> TestEnabledGuard {
    let prev = TEST_ENABLED_OVERRIDE.replace(2);
    TestEnabledGuard { prev }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestSmallEnabledGuard {
    prev: u8,
}

#[cfg(test)]
impl Drop for TestSmallEnabledGuard {
    fn drop(&mut self) {
        TEST_SMALL_ENABLED_OVERRIDE.set(self.prev);
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn enable_small_for_test() -> TestSmallEnabledGuard {
    let prev = TEST_SMALL_ENABLED_OVERRIDE.replace(2);
    TestSmallEnabledGuard { prev }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn disable_small_for_test() -> TestSmallEnabledGuard {
    let prev = TEST_SMALL_ENABLED_OVERRIDE.replace(1);
    TestSmallEnabledGuard { prev }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestEndSmallTexGuard {
    prev: u8,
}

#[cfg(test)]
impl Drop for TestEndSmallTexGuard {
    fn drop(&mut self) {
        TEST_END_SMALL_TEX_OVERRIDE.set(self.prev);
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn disable_end_small_tex_for_test() -> TestEndSmallTexGuard {
    let prev = TEST_END_SMALL_TEX_OVERRIDE.replace(1);
    TestEndSmallTexGuard { prev }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn enable_end_small_tex_for_test() -> TestEndSmallTexGuard {
    let prev = TEST_END_SMALL_TEX_OVERRIDE.replace(2);
    TestEndSmallTexGuard { prev }
}

#[derive(Default)]
struct State {
    next: Option<Instant>,
    /// large reserved `(placeholder, generation)` and since when it has been seen dead
    since_large: HashMap<(usize, u64), Instant>,
    /// small (`prefer_committed` / `prefer_small_tex`) min-heap ordered by `(due_at, seq)` so
    /// backed-off `40s/80s/160s` items never block fresh `20s` items (`rev#4223`).
    pending_small: BinaryHeap<Reverse<SmallPendingItem>>,
    next_small_seq: u64,
    /// large resources that wait for `GRACE`, with their placeholders
    waiting_large: VecDeque<(Instant, usize, ID3D12Resource)>,
    /// small resources that wait for `GRACE`, with their placeholders (drained with `SMALL_DRAIN_BUDGET`)
    waiting_small: VecDeque<(Instant, usize, ID3D12Resource)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum StaleReason {
    GoneOrUncovered = 0,
    Revived = 1,
    Pinned = 2,
    State = 3,
    NotEndable = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EndOutcome {
    Ended,
    Busy,
    Stale(StaleReason),
}

/// Cumulative small FIFO `Stale` counts: `[gone_or_uncovered, revived, pinned, state, not_endable]`.
pub(in crate::hle::d3d12x) fn small_stale_stats() -> [u64; 5] {
    std::array::from_fn(|i| SMALL_STALE_STATS[i].load(Ordering::Relaxed))
}

/// Latest `pending_small` backlog length.
pub(in crate::hle::d3d12x) fn small_queue_len() -> usize {
    SMALL_QUEUE_LEN.load(Ordering::Relaxed)
}

unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Placeholders with a view outside the shared heap. Leaf lock.
static PINNED: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
/// Placeholders whose resource ended here and that have none since. Leaf lock.
static ENDED: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
/// `prefer_committed` / `prefer_small_tex` placeholders whose resource ended here and that have none since. Leaf lock.
static ENDED_SMALL: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
/// Ended small placeholders that had a live tracked SRV or nulled slot at end time. Leaf lock.
static ENDED_SMALL_WITH_SRV: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// Cumulative small (`prefer_committed`) dead-texture stats: `(ended_count, ended_bytes, came_back)`.
pub(in crate::hle::d3d12x) fn small_stats() -> (u64, u64, u64) {
    (
        SMALL_STATS[0].load(Ordering::Relaxed),
        SMALL_STATS[1].load(Ordering::Relaxed),
        SMALL_STATS[2].load(Ordering::Relaxed),
    )
}

pub(in crate::hle::d3d12x) fn enabled() -> bool {
    #[cfg(test)]
    match TEST_ENABLED_OVERRIDE.get() {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("UCL_RELEASE_DEAD_TEXTURES").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::xlog_info!("D3D12.X: UCL_RELEASE_DEAD_TEXTURES: textures whose memory the title gave to others end after {} s", DEAD_FOR.as_secs());
        }
        on
    })
}

/// Pure parser for `UCL_RELEASE_DEAD_SMALL_TEXTURES`: opt-in sub-switch, default OFF.
fn parse_release_small(env: Option<&str>) -> bool {
    matches!(
        env.map(str::trim),
        Some(v) if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    )
}

/// Whether `UCL_RELEASE_DEAD_TEXTURES` also ends `prefer_committed` deferred textures
/// (`UCL_RELEASE_DEAD_SMALL_TEXTURES=1|on|true`; default OFF, requires `UCL_RELEASE_DEAD_TEXTURES=1`).
pub(in crate::hle::d3d12x) fn release_small_enabled() -> bool {
    if !enabled() {
        return false;
    }
    #[cfg(test)]
    match TEST_SMALL_ENABLED_OVERRIDE.get() {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_release_small(std::env::var("UCL_RELEASE_DEAD_SMALL_TEXTURES").ok().as_deref());
        if on {
            crate::xlog_info!(
                "D3D12.X: UCL_RELEASE_DEAD_SMALL_TEXTURES: small committed deferred textures also end after {} s",
                DEAD_FOR.as_secs()
            );
        }
        on
    })
}

/// Pure parser for `UCL_END_SMALL_TEX`: defaults ON (`true`) to preserve current behavior;
/// `0|off|false` keeps `UCL_DEFER_SMALL_TEX=1` deferral ON while preventing dead `small_tex` ending.
fn parse_end_small_tex(env: Option<&str>) -> bool {
    !matches!(
        env.map(str::trim),
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")
    )
}

/// Pure parser for `UCL_SMALL_PART_SHARE_DIAG`: default OFF (`false`, `rev#4390` §3).
fn parse_part_share_diag(env: Option<&str>) -> bool {
    matches!(
        env.map(str::trim),
        Some(v) if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    )
}

/// Diagnostic-only switch enabling one full page scan per `Partly` live-covered small texture
/// (`UCL_SMALL_PART_SHARE_DIAG=1|on|true`; default OFF so normal `tick()` stops at first unchanged page).
fn part_share_diag_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_part_share_diag(std::env::var("UCL_SMALL_PART_SHARE_DIAG").ok().as_deref());
        if on {
            crate::xlog_info!(
                "D3D12.X: UCL_SMALL_PART_SHARE_DIAG=1: measuring changed-page share once per Partly small texture"
            );
        }
        on
    })
}

/// Whether deferred `small_tex` textures are ended when dead (`UCL_END_SMALL_TEX`, default `1`).
pub(in crate::hle::d3d12x) fn end_small_tex_enabled() -> bool {
    if !super::super::small_tex::defer_enabled() {
        return false;
    }
    #[cfg(test)]
    match TEST_END_SMALL_TEX_OVERRIDE.get() {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_end_small_tex(std::env::var("UCL_END_SMALL_TEX").ok().as_deref());
        if !on {
            crate::xlog_info!(
                "D3D12.X: UCL_END_SMALL_TEX=0: deferred small_tex textures will not be ended when dead"
            );
        }
        on
    })
}

#[inline]
fn active() -> bool {
    enabled() || end_small_tex_enabled()
}

/// Whether `title_textures` should record newly shadowed/revived small (`!placed`) entries for
/// `dead_textures::tick()`'s FIFO queue.
#[inline]
pub(in crate::hle::d3d12x) fn small_candidates_active() -> bool {
    end_small_tex_enabled() || release_small_enabled()
}

/// Whether shared-heap SRVs of `resource` must remain in `TRACKED_SRVS` so comeback can restore
/// slots nulled when this texture ends.
pub(in crate::hle::d3d12x) fn tracks_srvs_of(resource: usize) -> bool {
    if resource == 0 || !any_deferred() || !active() {
        return false;
    }
    let d = lock_deferred();
    d.as_ref().and_then(|m| m.get(&resource)).is_some_and(may_end)
}

/// Count one shared-heap SRV restored from `GONE` back to its texture's new resource.
pub(super) fn note_view_restored() {
    if active() {
        STATS[4].fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn end_for_test(placeholder: usize, state: u32) -> Option<(ID3D12Resource, usize)> {
    let (real, nulled) = {
        let _write = lock_tracked_srv_write();
        let (real, was_small, old_bytes) = unmaterialize_detailed(placeholder, state).ok()?;
        ENDED.lock().unwrap().get_or_insert_with(HashSet::new).insert(placeholder);
        if was_small {
            ENDED_SMALL.lock().unwrap().get_or_insert_with(HashSet::new).insert(placeholder);
            SMALL_STATS[0].fetch_add(1, Ordering::Relaxed);
            SMALL_STATS[1].fetch_add(old_bytes, Ordering::Relaxed);
        }
        let live_srvs = TRACKED_SRVS
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |t| t.slot_count_for_resource(placeholder));
        let nulled = super::super::console_heap::resource_gone(placeholder);
        if was_small {
            if live_srvs > 0 {
                SMALL_LIVE_SRV_STATS[0].fetch_add(1, Ordering::Relaxed);
                SMALL_LIVE_SRV_STATS[1].fetch_add(live_srvs as u64, Ordering::Relaxed);
            }
            if nulled > 0 {
                SMALL_LIVE_SRV_STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            if live_srvs > 0 || nulled > 0 {
                ENDED_SMALL_WITH_SRV.lock().unwrap().get_or_insert_with(HashSet::new).insert(placeholder);
            }
        }
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(nulled as u64, Ordering::Relaxed);
        (real, nulled)
    };
    super::super::title_textures::note_dead_ended(placeholder);
    Some((real, nulled))
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn stats_for_test() -> [u64; 5] {
    std::array::from_fn(|i| STATS[i].load(Ordering::Relaxed))
}

/// `placeholder` gets a view outside the shared heap: its resource stays. Called before that view
/// takes the resource.
pub(in crate::hle::d3d12x) fn pin(placeholder: usize) {
    if active() && is_deferred(placeholder) {
        PINNED.lock().unwrap().get_or_insert_with(HashSet::new).insert(placeholder);
    }
}

/// The title released `placeholder`.
pub(super) fn forget(placeholder: usize) {
    if !active() {
        return;
    }
    for set in [&PINNED, &ENDED, &ENDED_SMALL, &ENDED_SMALL_WITH_SRV] {
        if let Some(s) = set.lock().unwrap().as_mut() {
            s.remove(&placeholder);
        }
    }
}

/// `placeholder` got a real resource.
pub(super) fn materialized(placeholder: usize) {
    super::super::title_textures::note_dead_revived(placeholder);
    if !active() {
        return;
    }
    if ENDED.lock().unwrap().as_mut().is_some_and(|s| s.remove(&placeholder)) {
        STATS[2].fetch_add(1, Ordering::Relaxed);
    }
    if ENDED_SMALL.lock().unwrap().as_mut().is_some_and(|s| s.remove(&placeholder)) {
        SMALL_STATS[2].fetch_add(1, Ordering::Relaxed);
    }
    if ENDED_SMALL_WITH_SRV.lock().unwrap().as_mut().is_some_and(|s| s.remove(&placeholder)) {
        SMALL_LIVE_SRV_STATS[3].fetch_add(1, Ordering::Relaxed);
    }
}

/// Of `dead` (what is dead now), those that have been for `DEAD_FOR`, the longest first, at most
/// `AT_ONCE`; `since` keeps the others and forgets what is no longer dead.
fn due(since: &mut HashMap<(usize, u64), Instant>, dead: &[(usize, u64)], now: Instant) -> Vec<(usize, u64)> {
    let mut next = HashMap::with_capacity(dead.len());
    let mut out: Vec<(Instant, (usize, u64))> = Vec::new();
    for &d in dead {
        let from = since.get(&d).copied().unwrap_or(now);
        next.insert(d, from);
        if now.saturating_duration_since(from) >= DEAD_FOR {
            out.push((from, d));
        }
    }
    *since = next;
    out.sort_unstable();
    out.truncate(AT_ONCE);
    out.into_iter().map(|(_, d)| d).collect()
}

/// Like `due`, returning the `AT_ONCE` longest-dead entries (used for large reserved textures).
#[cfg(test)]
fn due_all_sorted(since: &mut HashMap<(usize, u64), Instant>, dead: &[(usize, u64)], now: Instant) -> Vec<(usize, u64)> {
    let mut next = HashMap::with_capacity(dead.len());
    let mut out: Vec<(Instant, (usize, u64))> = Vec::new();
    for &d in dead {
        let from = since.get(&d).copied().unwrap_or(now);
        next.insert(d, from);
        if now.saturating_duration_since(from) >= DEAD_FOR {
            out.push((from, d));
        }
    }
    *since = next;
    out.sort_unstable();
    out.into_iter().map(|(_, d)| d).collect()
}

/// Take the real resource of `placeholder` out of its entry, which is as before it materialized
/// but for the state, now `state`. Distinguishes `upload_pins::is_upload_busy` (`Busy`) from
/// non-endable/missing (`Stale`) so the small FIFO queue can retry busy entries. The caller holds
/// `TRACKED_SRV_WRITES`, so no view of the resource is being made.
#[cfg(test)]
pub(super) fn unmaterialize(placeholder: usize, state: u32) -> Option<ID3D12Resource> {
    match unmaterialize_detailed(placeholder, state) {
        Ok((r, _, _)) => Some(r),
        Err(_) => None,
    }
}

fn unmaterialize_detailed(placeholder: usize, state: u32) -> Result<(ID3D12Resource, bool, u64), EndOutcome> {
    let mut d = lock_deferred();
    let Some(e) = d.as_mut().and_then(|m| m.get_mut(&placeholder)) else {
        return Err(EndOutcome::Stale(StaleReason::GoneOrUncovered));
    };
    if !may_end(e) {
        return Err(EndOutcome::Stale(StaleReason::NotEndable));
    }
    if e.materialized.as_ref().is_some_and(|r| upload_pins::is_upload_busy(r.as_raw() as usize)) {
        upload_pins::note_unmap_put_off_once();
        return Err(EndOutcome::Busy);
    }
    let Some(real) = e.materialized.take() else {
        return Err(EndOutcome::Stale(StaleReason::NotEndable));
    };
    let was_reserved = e.materialized_reserved;
    let was_small_tex = e.prefer_small_tex;
    let was_small = e.prefer_committed;
    let was_l0 = e.materialized_l0;
    let old_committed_bytes = std::mem::take(&mut e.committed_bytes);
    let saved_bytes = if was_small_tex && !was_reserved {
        old_committed_bytes
    } else if was_small {
        e.deferred_bytes
    } else {
        0
    };
    e.ended_saved_bytes = saved_bytes;
    e.materialized_reserved = false;
    e.materialized_l0 = false;
    e.fallback_reason = None;
    e.fallback_uploaded = false;
    e.initial_state = state;
    e.min_srv_mip = None;
    e.touch_mask = 0;
    e.whole_upload_due = false;
    deferred::clear_owed_all(placeholder);
    if !was_reserved {
        if let Some(tm) = e.texels.as_mut() {
            if tm.resident_texels > 0 {
                TEXEL_STATS[3].fetch_sub(tm.resident_texels, Ordering::Relaxed);
                tm.resident_texels = 0;
            }
        }
    }
    drop(d);
    if was_small_tex {
        let placed = if was_reserved { 0 } else { old_committed_bytes };
        DEFERRED_SMALL_TEX_STATS[4].fetch_sub(1, Ordering::Relaxed);
        DEFERRED_SMALL_TEX_STATS[5].fetch_sub(placed, Ordering::Relaxed);
        DEFERRED_SMALL_TEX_STATS[2].fetch_add(1, Ordering::Relaxed);
        DEFERRED_SMALL_TEX_STATS[3].fetch_add(saved_bytes, Ordering::Relaxed);
    } else if was_small {
        DEFERRED_SMALL_STATS[1].fetch_sub(1, Ordering::Relaxed);
        DEFERRED_SMALL_STATS[6].fetch_sub(old_committed_bytes, Ordering::Relaxed);
        DEFERRED_SMALL_ENDED_STATS[0].fetch_add(1, Ordering::Relaxed);
        DEFERRED_SMALL_ENDED_STATS[1].fetch_add(saved_bytes, Ordering::Relaxed);
    } else {
        DEFERRED_STATS[0].fetch_add(1, Ordering::Relaxed);
        DEFERRED_STATS[1].fetch_sub(1, Ordering::Relaxed);
    }
    if was_reserved {
        let _ = forget_pages(real.as_raw() as usize, false);
    } else if was_l0 {
        local_budget::release_live_l0(placeholder);
    }
    Ok((real, was_small || was_small_tex, old_committed_bytes))
}

fn may_end_with(e: &DeferredEntry, allow_small_committed: bool, allow_small_tex: bool) -> bool {
    let written = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if e.materialized.is_none() || e.is_castable_alias || (e.desc.Flags & written).0 != 0 {
        return false;
    }
    if e.prefer_small_tex {
        allow_small_tex
    } else if e.prefer_committed {
        allow_small_committed
    } else {
        e.materialized_reserved
    }
}

/// Whether the resource of `e` is one of those this is for: a large sampled texture's own,
/// a `prefer_committed` small deferred texture (`UCL_RELEASE_DEAD_SMALL_TEXTURES=1`), or a
/// deferred `small_tex` texture (`UCL_DEFER_SMALL_TEX=1`).
fn may_end(e: &DeferredEntry) -> bool {
    may_end_with(e, release_small_enabled(), end_small_tex_enabled())
}

/// Called before each submission of the title, with no lock held.
pub(in crate::hle::d3d12x) unsafe fn tick() {
    let allow_small_tex = end_small_tex_enabled();
    if !active() || !any_deferred() || !srv_tracking_enabled() || !super::super::late_release::enabled() || super::super::real::view_at_release_active() {
        return;
    }
    // (another thread's submission is at it)
    let Ok(mut state) = STATE.try_lock() else { return };
    let s = state.get_or_insert_with(State::default);
    let now = Instant::now();
    if s.next.is_some_and(|t| now < t) {
        return;
    }
    s.next = Some(now + EVERY);

    while s.waiting_large.front().is_some_and(|(at, ..)| now >= *at) {
        let Some((_, placeholder, real)) = s.waiting_large.pop_front() else { break };
        // (a copy of descriptors under way at the first look may have brought one back)
        if is_deferred(placeholder) {
            let _write = lock_tracked_srv_write();
            if materialized_resource(placeholder).is_none() {
                STATS[1].fetch_add(super::super::console_heap::resource_gone(placeholder) as u64, Ordering::Relaxed);
            }
        }
        super::super::late_release::hold_owned_resource(real);
    }
    // Bound 10 s-delayed `GRACE` maturation for small textures by `SMALL_DRAIN_BUDGET` too.
    let wait_small_start = Instant::now();
    let mut wait_small_drained = 0usize;
    while s.waiting_small.front().is_some_and(|(at, ..)| now >= *at) {
        if wait_small_drained > 0 && wait_small_start.elapsed() >= SMALL_DRAIN_BUDGET {
            break;
        }
        let Some((_, placeholder, real)) = s.waiting_small.pop_front() else { break };
        if is_deferred(placeholder) {
            let mag = magenta_marker_for_resource(&real);
            let _write = lock_tracked_srv_write();
            if materialized_resource(placeholder).is_none() {
                STATS[1].fetch_add(super::super::console_heap::resource_gone_ended(placeholder, mag.as_ref()) as u64, Ordering::Relaxed);
            }
        }
        super::super::late_release::hold_owned_resource(real);
        wait_small_drained += 1;
    }

    let allow_small_committed = release_small_enabled();
    let include_small = allow_small_committed || allow_small_tex;
    // Large reserved candidates stay in `title_textures::dead_candidates`; small (`!placed`)
    // candidates drain incrementally in O(delta) via `drain_newly_covered_small()` into
    // `s.pending_small` so 34k dead small textures never rebuild/sort per tick (Claude #4170 D).
    let covered_large = if enabled() {
        super::super::title_textures::covered_for_dead_textures(None, false)
    } else {
        Vec::new()
    };
    let newly_small = if include_small {
        super::super::title_textures::drain_newly_covered_small()
    } else {
        Vec::new()
    };
    let mut dead_large: Vec<(usize, u64)> = Vec::new();
    let mut large_rgens: HashMap<(usize, u64), u64> = HashMap::new();
    let mut to_prune: Vec<(usize, u64)> = Vec::new();
    let mut pinned_now = 0u64;
    {
        let d = lock_deferred();
        let p = PINNED.lock().unwrap();
        for &(res, generation, _, rgen) in &covered_large {
            match d.as_ref().and_then(|m| m.get(&res)) {
                Some(e) if may_end_with(e, allow_small_committed, allow_small_tex) => {
                    if p.as_ref().is_some_and(|p| p.contains(&res)) {
                        pinned_now += 1;
                    } else {
                        dead_large.push((res, generation));
                        large_rgens.insert((res, generation), rgen);
                    }
                }
                _ => {
                    to_prune.push((res, rgen));
                }
            }
        }
        for (res, generation, rgen) in newly_small {
            if let Some(e) = d.as_ref().and_then(|m| m.get(&res)) {
                if may_end_with(e, allow_small_committed, allow_small_tex)
                    && (e.prefer_committed || e.prefer_small_tex)
                {
                    if p.as_ref().is_some_and(|p| p.contains(&res)) {
                        pinned_now += 1;
                    } else {
                        let seq = s.next_small_seq;
                        s.next_small_seq = s.next_small_seq.wrapping_add(1);
                        s.pending_small.push(Reverse(SmallPendingItem {
                            due_at: now + DEAD_FOR,
                            seq,
                            backoff_secs: DEAD_FOR.as_secs(),
                            res,
                            generation,
                            revival_gen: rgen,
                            last_gauge: None,
                            last_nolc_diag: None,
                            last_part_share: None,
                            part_share_scanned: false,
                        }));
                    }
                }
            }
        }
    }
    super::super::title_textures::prune_dead_candidates(&to_prune);
    STATS[3].store(pinned_now, Ordering::Relaxed);
    let total_dead = dead_large.len() + s.pending_small.len();
    let use_markers = markers_enabled();
    let end_one = |res: usize,
                   generation: u64,
                   seen_rgen: Option<u64>,
                   q_len: usize,
                   waiting: &mut VecDeque<(Instant, usize, ID3D12Resource)>|
     -> (EndOutcome, u64) {
        let ended_bytes;
        let mag_cached = if use_markers {
            materialized_resource(res).and_then(|r| magenta_marker_for_resource(&r))
        } else {
            None
        };
        let ended = {
            let _write = lock_tracked_srv_write();
            // (it may have come back, been revived, changed state, or got a view elsewhere since the look)
            let (state, small_cover) = match super::super::title_textures::check_covered_for_dead_texture(
                res,
                generation,
                seen_rgen,
                include_small,
            ) {
                super::super::title_textures::CoveredCheck::Ready { state, small_cover, .. } => (state, small_cover),
                super::super::title_textures::CoveredCheck::NoLiveCover => {
                    return (EndOutcome::Stale(StaleReason::GoneOrUncovered), 0);
                }
                super::super::title_textures::CoveredCheck::GpuWritten => {
                    return (EndOutcome::Stale(StaleReason::State), 0);
                }
                super::super::title_textures::CoveredCheck::GoneOrUncovered => {
                    return (EndOutcome::Stale(StaleReason::GoneOrUncovered), 0);
                }
                super::super::title_textures::CoveredCheck::Revived => {
                    return (EndOutcome::Stale(StaleReason::Revived), 0);
                }
                super::super::title_textures::CoveredCheck::StateNotIdle => {
                    return (EndOutcome::Stale(StaleReason::State), 0);
                }
                super::super::title_textures::CoveredCheck::NotEndable => {
                    return (EndOutcome::Stale(StaleReason::NotEndable), 0);
                }
            };
            if PINNED.lock().unwrap().as_ref().is_some_and(|p| p.contains(&res)) {
                return (EndOutcome::Stale(StaleReason::Pinned), 0);
            }
            let (real, was_small, old_bytes) = match unmaterialize_detailed(res, state) {
                Ok(ok) => ok,
                Err(why) => return (why, 0),
            };
            ended_bytes = old_bytes;
            ENDED.lock().unwrap().get_or_insert_with(HashSet::new).insert(res);
            if was_small {
                ENDED_SMALL.lock().unwrap().get_or_insert_with(HashSet::new).insert(res);
                SMALL_STATS[0].fetch_add(1, Ordering::Relaxed);
                SMALL_STATS[1].fetch_add(old_bytes, Ordering::Relaxed);
                match small_cover {
                    Some(super::super::title_textures::SmallCoverInfo { kind, coverer_written }) => {
                        let slot = (kind as usize) * 2 + usize::from(!coverer_written);
                        SMALL_COVER_DIAG[slot].fetch_add(1, Ordering::Relaxed);
                    }
                    None => {
                        SMALL_COVER_DIAG[6].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            let live_srvs = TRACKED_SRVS
                .lock()
                .unwrap()
                .as_ref()
                .map_or(0, |t| t.slot_count_for_resource(res));
            let nulled = if was_small {
                super::super::console_heap::resource_gone_ended(res, mag_cached.as_ref())
            } else {
                super::super::console_heap::resource_gone(res)
            };
            if was_small {
                if live_srvs > 0 {
                    SMALL_LIVE_SRV_STATS[0].fetch_add(1, Ordering::Relaxed);
                    SMALL_LIVE_SRV_STATS[1].fetch_add(live_srvs as u64, Ordering::Relaxed);
                }
                if nulled > 0 {
                    SMALL_LIVE_SRV_STATS[2].fetch_add(1, Ordering::Relaxed);
                }
                if live_srvs > 0 || nulled > 0 {
                    ENDED_SMALL_WITH_SRV.lock().unwrap().get_or_insert_with(HashSet::new).insert(res);
                }
            }
            STATS[1].fetch_add(nulled as u64, Ordering::Relaxed);
            real
        };
        super::super::title_textures::note_dead_ended_if_revival(res, seen_rgen);
        waiting.push_back((now + GRACE, res, ended));
        let n = STATS[0].fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() || n % 512 == 0 {
            let (sm_end, sm_bytes, sm_back) = small_stats();
            let st = small_stale_stats();
            let ss = small_live_srv_stats();
            let sc = small_cover_diag_stats();
            let (gc, gb, ec, eb, h_bytes, h_us) = small_evidence_gauges();
            let (nk, nb, nw, pc, pb) = small_nolc_and_part_gauges();
            let (mk_m, mk_c, mk_gc) = marker_stats();
            let heap_mb = super::super::small_tex::heap_bytes_total() >> 20;
            crate::xlog_info!(
                "D3D12.X: {n} dead textures ended so far ({} descriptors nulled); {} came back; {} views restored; {} dead ones left alone for a view outside the shared heap; {} still dead; small: {sm_end} ended ({} MB), {sm_back} came back, heap={heap_mb}MB; small_srv(with_srv={}, slots={}, nulled_tex={}, back={}); small_cover(w_yes/no): eq={}/{} cont={}/{} part={}/{} unk={}; small_ev_ended(ch={}/{}M az={}/{}M) small_ev_live(same={}/{}M part={}/{}M unk_no={}/{}M unk_pk={}/{}M unk_gw={}/{}M nolc={}/{}M hash={}M/{}ms); nolc_kind(twin={}/{}M sh_only={}/{}M none={}/{}M sw={}/{}M); part_share(<25={}/{}M 25-75={}/{}M >75={}/{}M); markers(mag2d={mk_m} cyan={mk_c} gone_cp={mk_gc}); q={}, stale(gone={}, rev={}, pin={}, state={}, ne={})",
                STATS[1].load(Ordering::Relaxed),
                STATS[2].load(Ordering::Relaxed),
                STATS[4].load(Ordering::Relaxed),
                pinned_now,
                total_dead,
                sm_bytes >> 20,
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
                q_len,
                st[0],
                st[1],
                st[2],
                st[3],
                st[4],
            );
        }
        (EndOutcome::Ended, ended_bytes)
    };
    if enabled() {
        let q_len = s.pending_small.len();
        for (res, generation) in due(&mut s.since_large, &dead_large, now) {
            let seen_rgen = large_rgens.get(&(res, generation)).copied();
            let _ = end_one(res, generation, seen_rgen, q_len, &mut s.waiting_large);
        }
    }
    if include_small {
        let small_start = Instant::now();
        let mut small_drained = 0usize;
        let mut hashed_count = 0usize;
        let mut phase1_skipped = 0usize;
        let mut requeue: Vec<SmallPendingItem> = Vec::new();
        while s.pending_small.peek().is_some_and(|Reverse(it)| it.due_at <= now) {
            // Point 6: check 1 ms budget after EVERY texture really hashed (at least one per tick),
            // keeping 64 for Phase-1 skips.
            if (small_drained > 0 || hashed_count > 0 || phase1_skipped >= 64)
                && small_start.elapsed() >= SMALL_DRAIN_BUDGET
            {
                break;
            }
            let Some(Reverse(mut item)) = s.pending_small.pop() else {
                break;
            };
            if PINNED.lock().unwrap().as_ref().is_some_and(|p| p.contains(&item.res)) {
                set_item_gauge(&mut item, None);
                SMALL_STALE_STATS[StaleReason::Pinned as usize].fetch_add(1, Ordering::Relaxed);
                phase1_skipped += 1;
                continue;
            }
            // Phase 1: check eligibility, !gpu_written, and live different-range cover under TEXTURES.
            let snap = match super::super::title_textures::prepare_small_end_check(
                item.res,
                item.generation,
                Some(item.revival_gen),
            ) {
                super::super::title_textures::SmallEndPrep::Ready(snap) => snap,
                super::super::title_textures::SmallEndPrep::NoLiveCover(diag) => {
                    // `rev#4390` §1 & §3: zero page reads for `nolc`; classify overlap kind only.
                    let b = pending_bytes_of(item.res);
                    set_item_part_share(&mut item, None);
                    set_item_gauge(&mut item, Some((SmallGaugeClass::NoLiveCover, b)));
                    set_item_nolc_diag(&mut item, Some((diag, b)));
                    item.backoff_secs = next_backoff_secs(item.backoff_secs);
                    item.due_at = now + Duration::from_secs(item.backoff_secs);
                    requeue.push(item);
                    phase1_skipped += 1;
                    continue;
                }
                super::super::title_textures::SmallEndPrep::GpuWritten => {
                    let b = pending_bytes_of(item.res);
                    set_item_nolc_diag(&mut item, None);
                    set_item_part_share(&mut item, None);
                    set_item_gauge(&mut item, Some((SmallGaugeClass::UnkGpuWritten, b)));
                    item.backoff_secs = next_backoff_secs(item.backoff_secs);
                    item.due_at = now + Duration::from_secs(item.backoff_secs);
                    requeue.push(item);
                    phase1_skipped += 1;
                    continue;
                }
                super::super::title_textures::SmallEndPrep::GoneOrUncovered => {
                    clear_item_gauges(&mut item);
                    SMALL_STALE_STATS[StaleReason::GoneOrUncovered as usize].fetch_add(1, Ordering::Relaxed);
                    phase1_skipped += 1;
                    continue;
                }
                super::super::title_textures::SmallEndPrep::Revived => {
                    clear_item_gauges(&mut item);
                    SMALL_STALE_STATS[StaleReason::Revived as usize].fetch_add(1, Ordering::Relaxed);
                    phase1_skipped += 1;
                    continue;
                }
                super::super::title_textures::SmallEndPrep::StateNotIdle => {
                    SMALL_STALE_STATS[StaleReason::State as usize].fetch_add(1, Ordering::Relaxed);
                    item.due_at = now + DEAD_FOR;
                    requeue.push(item);
                    phase1_skipped += 1;
                    continue;
                }
                super::super::title_textures::SmallEndPrep::NotEndable => {
                    clear_item_gauges(&mut item);
                    SMALL_STALE_STATS[StaleReason::NotEndable as usize].fetch_add(1, Ordering::Relaxed);
                    phase1_skipped += 1;
                    continue;
                }
            };
            // Phase 2 (UNLOCKED): stop at first unchanged non-zero page unless diagnostic full scan
            // (`UCL_SMALL_PART_SHARE_DIAG=1`) has not yet measured this item.
            let full_part_scan = part_share_diag_enabled() && !item.part_share_scanned;
            let t_hash = Instant::now();
            let (ev, part_share, bytes_hashed) =
                super::super::title_textures::evaluate_small_end_evidence_detailed(&snap, full_part_scan);
            let hash_us = t_hash.elapsed().as_micros().min(u64::MAX as u128) as u64;
            if bytes_hashed > 0 {
                hashed_count += 1;
                SMALL_HASHED_BYTES.fetch_add(bytes_hashed, Ordering::Relaxed);
                SMALL_HASHED_US.fetch_add(hash_us, Ordering::Relaxed);
            } else {
                phase1_skipped += 1;
            }
            let end_ev_slot = match ev {
                super::super::title_textures::SmallEndEvidence::Changed => 0usize,
                super::super::title_textures::SmallEndEvidence::AllZero => 1usize,
                super::super::title_textures::SmallEndEvidence::Same => {
                    let b = pending_bytes_of(item.res);
                    set_item_nolc_diag(&mut item, None);
                    set_item_part_share(&mut item, None);
                    set_item_gauge(&mut item, Some((SmallGaugeClass::Same, b)));
                    item.backoff_secs = next_backoff_secs(item.backoff_secs);
                    item.due_at = now + Duration::from_secs(item.backoff_secs);
                    requeue.push(item);
                    continue;
                }
                super::super::title_textures::SmallEndEvidence::Partly => {
                    let b = pending_bytes_of(item.res);
                    set_item_nolc_diag(&mut item, None);
                    set_item_gauge(&mut item, Some((SmallGaugeClass::Partly, b)));
                    if full_part_scan {
                        item.part_share_scanned = true;
                        set_item_part_share(&mut item, part_share.map(|ps| (ps, b)));
                    }
                    item.backoff_secs = next_backoff_secs(item.backoff_secs);
                    item.due_at = now + Duration::from_secs(item.backoff_secs);
                    requeue.push(item);
                    continue;
                }
                super::super::title_textures::SmallEndEvidence::UnkNoHashes => {
                    let b = pending_bytes_of(item.res);
                    set_item_nolc_diag(&mut item, None);
                    set_item_part_share(&mut item, None);
                    set_item_gauge(&mut item, Some((SmallGaugeClass::UnkNoHashes, b)));
                    item.backoff_secs = next_backoff_secs(item.backoff_secs);
                    item.due_at = now + Duration::from_secs(item.backoff_secs);
                    requeue.push(item);
                    continue;
                }
                super::super::title_textures::SmallEndEvidence::UnkPartlyKnown => {
                    let b = pending_bytes_of(item.res);
                    set_item_nolc_diag(&mut item, None);
                    set_item_part_share(&mut item, None);
                    set_item_gauge(&mut item, Some((SmallGaugeClass::UnkPartlyKnown, b)));
                    item.backoff_secs = next_backoff_secs(item.backoff_secs);
                    item.due_at = now + Duration::from_secs(item.backoff_secs);
                    requeue.push(item);
                    continue;
                }
            };
            // Phase 3: re-verify generation/revival_gen/!gpu_written/live cover under locks and end.
            let q_len = s.pending_small.len();
            match end_one(
                item.res,
                item.generation,
                Some(item.revival_gen),
                q_len,
                &mut s.waiting_small,
            ) {
                (EndOutcome::Ended, ended_bytes) => {
                    clear_item_gauges(&mut item);
                    SMALL_ENDED_EV_COUNTS[end_ev_slot].fetch_add(1, Ordering::Relaxed);
                    SMALL_ENDED_EV_BYTES[end_ev_slot].fetch_add(ended_bytes, Ordering::Relaxed);
                    small_drained += 1;
                }
                (EndOutcome::Busy, _) => {
                    item.due_at = now + Duration::from_secs(1);
                    requeue.push(item);
                }
                (EndOutcome::Stale(reason), _) => {
                    SMALL_STALE_STATS[reason as usize].fetch_add(1, Ordering::Relaxed);
                    if reason == StaleReason::State {
                        item.due_at = now + DEAD_FOR;
                        requeue.push(item);
                    } else {
                        clear_item_gauges(&mut item);
                    }
                }
            }
        }
        for item in requeue {
            s.pending_small.push(Reverse(item));
        }
    }
    SMALL_QUEUE_LEN.store(s.pending_small.len(), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_texture_is_due_only_after_being_dead_without_a_break() {
        let t0 = Instant::now();
        let mut since = HashMap::new();
        let (a, b) = ((0x10, 1), (0x20, 1));
        assert!(due(&mut since, &[a, b], t0).is_empty());
        assert!(due(&mut since, &[a], t0 + DEAD_FOR / 2).is_empty());
        // b was alive at the last look: its time starts anew
        assert_eq!(due(&mut since, &[a, b], t0 + DEAD_FOR), vec![a]);
        assert_eq!(due(&mut since, &[b], t0 + DEAD_FOR * 2), vec![b]);
        // another texture registered at the same address is another one
        assert!(due(&mut since, &[(0x20, 2)], t0 + DEAD_FOR * 3).is_empty());
        assert_eq!(since.len(), 1);
    }

    #[test]
    fn the_longest_dead_go_first_and_only_so_many_at_once() {
        let t0 = Instant::now();
        let mut since: HashMap<(usize, u64), Instant> =
            (0..AT_ONCE as u64 + 8).map(|k| ((k as usize + 1, 0), t0 + Duration::from_millis(1000 - k))).collect();
        let dead: Vec<_> = since.keys().copied().collect();
        let out = due(&mut since, &dead, t0 + DEAD_FOR * 2);
        assert_eq!(out.len(), AT_ONCE);
        assert_eq!(out[0].0, AT_ONCE + 8);
        assert_eq!(since.len(), AT_ONCE + 8);
    }

    #[test]
    fn an_ended_texture_is_unmaterialized_in_the_state_it_was_left_in() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no GPU for the dead texture test");
            return;
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut tex: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex) }.unwrap();
        let tex = tex.unwrap();
        let entry = |reserved, small, flags| DeferredEntry {
            dev_key: 0x7E57_DEAD,
            va: 0x7E57_DEAD_0000,
            desc: D3D12_RESOURCE_DESC { Flags: flags, ..desc },
            initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
            console_bytes: Some(PAGE as u64),
            placeholder_array: 1,
            prefer_committed: small,
            prefer_small_tex: false,
            is_castable_alias: false,
            ever_materialized: false,
            ended_saved_bytes: 0,
            oom_retry_after: None,
            deferred_bytes: PAGE as u64,
            committed_bytes: 0,
            materialized: Some(tex.clone()),
            materialized_reserved: reserved,
            materialized_l0: false,
            texels: None,
            touch_mask: TOUCH_SRV,
            min_srv_mip: Some(1),
            whole_upload_due: true,
            fallback_reason: None,
            fallback_uploaded: false,
            fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
        };
        let placeholder = 0x7E57_DEAD_0001usize;
        let put = |e: DeferredEntry| {
            let old = lock_deferred().get_or_insert_with(HashMap::new).insert(placeholder, e);
            drop(old);
        };
        DEFERRED_LIVE_COUNT.fetch_add(1, Ordering::Relaxed);
        DEFERRED_STATS[1].fetch_add(1, Ordering::Relaxed);
        let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32;

        // a small committed one (with sub-switch OFF), one that is not reserved and a target stay as they are
        let _small_off = disable_small_for_test();
        for e in [entry(false, true, D3D12_RESOURCE_FLAG_NONE), entry(false, false, D3D12_RESOURCE_FLAG_NONE), entry(true, false, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)] {
            put(e);
            assert!(unmaterialize(placeholder, read).is_none());
            assert!(materialized_resource(placeholder).is_some());
        }
        drop(_small_off);
        put(entry(true, false, D3D12_RESOURCE_FLAG_NONE));
        assert_eq!(unmaterialize(placeholder, read).as_ref(), Some(&tex));
        assert!(unmaterialize(placeholder, read).is_none());
        // (its next upload is of all of it, into a resource made in that state)
        assert!(is_deferred(placeholder) && materialized_resource(placeholder).is_none() && deferred_upload_whole(placeholder));
        let e = lock_deferred().as_mut().unwrap().remove(&placeholder).unwrap();
        assert_eq!((e.initial_state, e.min_srv_mip, e.touch_mask, e.materialized_reserved), (read, None, 0, false));
        DEFERRED_LIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
        DEFERRED_STATS[0].fetch_sub(1, Ordering::Relaxed);

        // With `UCL_RELEASE_DEAD_SMALL_TEXTURES=1` (and `UCL_RELEASE_DEAD_TEXTURES=1`),
        // a `prefer_committed` entry unmaterializes cleanly and drops `deferred_small_committed_bytes_for`.
        {
            let _on = enable_for_test();
            let _small_on = enable_small_for_test();
            let small_bytes = 128u64 << 10;
            let mut small_e = entry(false, true, D3D12_RESOURCE_FLAG_NONE);
            small_e.committed_bytes = small_bytes;
            put(small_e);
            DEFERRED_LIVE_COUNT.fetch_add(1, Ordering::Relaxed);
            DEFERRED_SMALL_STATS[1].fetch_add(1, Ordering::Relaxed);
            DEFERRED_SMALL_STATS[6].fetch_add(small_bytes, Ordering::Relaxed);
            let s0_before = DEFERRED_SMALL_STATS[0].load(Ordering::Relaxed);
            let s1_before = DEFERRED_SMALL_STATS[1].load(Ordering::Relaxed);
            let s5_before = DEFERRED_SMALL_STATS[5].load(Ordering::Relaxed);
            let s6_before = DEFERRED_SMALL_STATS[6].load(Ordering::Relaxed);
            assert_eq!(deferred_small_committed_bytes_for(0x7E57_DEAD), small_bytes);
            assert_eq!(unmaterialize(placeholder, read).as_ref(), Some(&tex));
            assert_eq!(deferred_small_committed_bytes_for(0x7E57_DEAD), 0);
            assert_eq!(DEFERRED_SMALL_STATS[0].load(Ordering::Relaxed), s0_before);
            assert_eq!(DEFERRED_SMALL_STATS[1].load(Ordering::Relaxed), s1_before - 1);
            assert_eq!(DEFERRED_SMALL_STATS[5].load(Ordering::Relaxed), s5_before);
            assert_eq!(DEFERRED_SMALL_STATS[6].load(Ordering::Relaxed), s6_before - small_bytes);
            assert_eq!(DEFERRED_SMALL_ENDED_STATS[0].load(Ordering::Relaxed), 1);
            assert_eq!(DEFERRED_SMALL_ENDED_STATS[1].load(Ordering::Relaxed), PAGE as u64);
            assert!(is_deferred(placeholder) && materialized_resource(placeholder).is_none() && deferred_upload_whole(placeholder));
            let e = lock_deferred().as_mut().unwrap().remove(&placeholder).unwrap();
            assert_eq!((e.initial_state, e.committed_bytes, e.min_srv_mip, e.touch_mask, e.materialized_reserved), (read, 0, None, 0, false));
            DEFERRED_LIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
            DEFERRED_SMALL_ENDED_STATS[0].fetch_sub(1, Ordering::Relaxed);
            DEFERRED_SMALL_ENDED_STATS[1].fetch_sub(PAGE as u64, Ordering::Relaxed);
        }
    }

    #[test]
    fn parse_release_small_defaults_off_and_accepts_truthy_values() {
        assert!(!parse_release_small(None));
        assert!(!parse_release_small(Some("")));
        assert!(!parse_release_small(Some("0")));
        assert!(!parse_release_small(Some("off")));
        assert!(!parse_release_small(Some("false")));
        assert!(parse_release_small(Some("1")));
        assert!(parse_release_small(Some("on")));
        assert!(parse_release_small(Some("true")));
        assert!(parse_release_small(Some(" TRUE ")));
    }

    #[test]
    fn ucl_end_small_tex_env_defaults_on_and_disables_small_tex_ending() {
        assert!(parse_end_small_tex(None));
        assert!(parse_end_small_tex(Some("")));
        assert!(parse_end_small_tex(Some("1")));
        assert!(parse_end_small_tex(Some("on")));
        assert!(parse_end_small_tex(Some("true")));
        assert!(!parse_end_small_tex(Some("0")));
        assert!(!parse_end_small_tex(Some("off")));
        assert!(!parse_end_small_tex(Some("FALSE")));
        assert!(!parse_end_small_tex(Some(" 0 ")));

        let _defer_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
        {
            let _end_on = enable_end_small_tex_for_test();
            assert!(end_small_tex_enabled());
        }
        {
            let _end_off = disable_end_small_tex_for_test();
            assert!(!end_small_tex_enabled());
        }
        // `may_end_with` disables only `prefer_small_tex` when `allow_small_tex` is false.
        let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no GPU for ucl_end_small_tex test");
            return;
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut tex: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex) }.unwrap();
        let e = DeferredEntry {
            dev_key: 0x7E57_E100,
            va: 0x7E57_E100_0000,
            desc,
            initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
            console_bytes: Some(PAGE as u64),
            placeholder_array: 1,
            prefer_committed: false,
            prefer_small_tex: true,
            is_castable_alias: false,
            ever_materialized: true,
            ended_saved_bytes: 0,
            oom_retry_after: None,
            deferred_bytes: PAGE as u64,
            committed_bytes: 4096,
            materialized: tex,
            materialized_reserved: false,
            materialized_l0: false,
            texels: None,
            touch_mask: TOUCH_SRV,
            min_srv_mip: None,
            whole_upload_due: false,
            fallback_reason: None,
            fallback_uploaded: false,
            fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
        };
        assert!(may_end_with(&e, false, true));
        assert!(!may_end_with(&e, true, false));
    }

    #[test]
    fn tracks_srvs_of_follows_enabled_and_may_end() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no GPU for the dead texture test");
            return;
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut tex: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex) }.unwrap();
        let tex = tex.unwrap();
        let placeholder = 0x7E57_DEAD_0002usize;
        let put = |reserved, small, flags| {
            let e = DeferredEntry {
                dev_key: 0x7E57_DEAD,
                va: 0x7E57_DEAD_1000,
                desc: D3D12_RESOURCE_DESC { Flags: flags, ..desc },
                initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
                console_bytes: Some(PAGE as u64),
                placeholder_array: 1,
                prefer_committed: small,
                prefer_small_tex: false,
                is_castable_alias: false,
                ever_materialized: false,
                ended_saved_bytes: 0,
                oom_retry_after: None,
                deferred_bytes: PAGE as u64,
                committed_bytes: 0,
                materialized: Some(tex.clone()),
                materialized_reserved: reserved,
                materialized_l0: false,
                texels: None,
                touch_mask: TOUCH_SRV,
                min_srv_mip: None,
                whole_upload_due: false,
                fallback_reason: None,
                fallback_uploaded: false,
                fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
            };
            drop(lock_deferred().get_or_insert_with(HashMap::new).insert(placeholder, e));
        };
        DEFERRED_LIVE_COUNT.fetch_add(1, Ordering::Relaxed);

        put(true, false, D3D12_RESOURCE_FLAG_NONE);
        TEST_ENABLED_OVERRIDE.set(1);
        assert!(!tracks_srvs_of(placeholder));
        let _on = enable_for_test();
        assert!(tracks_srvs_of(placeholder));

        let _small_off = disable_small_for_test();
        put(false, true, D3D12_RESOURCE_FLAG_NONE);
        assert!(!tracks_srvs_of(placeholder));
        drop(_small_off);
        {
            let _small_on = enable_small_for_test();
            put(false, true, D3D12_RESOURCE_FLAG_NONE);
            assert!(tracks_srvs_of(placeholder));
        }
        put(false, false, D3D12_RESOURCE_FLAG_NONE);
        assert!(!tracks_srvs_of(placeholder));
        put(true, false, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        assert!(!tracks_srvs_of(placeholder));

        drop(lock_deferred().as_mut().unwrap().remove(&placeholder));
        DEFERRED_LIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
    }

    #[test]
    fn small_stats_tracks_ended_bytes_and_comeback() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no GPU for small_stats test");
            return;
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut tex: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex) }.unwrap();
        let tex = tex.unwrap();
        let _on = enable_for_test();
        let _small_on = enable_small_for_test();
        let placeholder = 0x7E57_DEAD_0003usize;
        let bytes = 192u64 << 10;
        let e = DeferredEntry {
            dev_key: 0x7E57_DEAD,
            va: 0x7E57_DEAD_2000,
            desc,
            initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
            console_bytes: Some(bytes),
            placeholder_array: 1,
            prefer_committed: true,
            prefer_small_tex: false,
            is_castable_alias: false,
            ever_materialized: false,
            ended_saved_bytes: 0,
            oom_retry_after: None,
            deferred_bytes: bytes,
            committed_bytes: bytes,
            materialized: Some(tex),
            materialized_reserved: false,
            materialized_l0: false,
            texels: None,
            touch_mask: TOUCH_SRV,
            min_srv_mip: None,
            whole_upload_due: false,
            fallback_reason: None,
            fallback_uploaded: false,
            fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
        };
        drop(lock_deferred().get_or_insert_with(HashMap::new).insert(placeholder, e));
        DEFERRED_LIVE_COUNT.fetch_add(1, Ordering::Relaxed);
        DEFERRED_SMALL_STATS[1].fetch_add(1, Ordering::Relaxed);
        DEFERRED_SMALL_STATS[6].fetch_add(bytes, Ordering::Relaxed);

        let before = small_stats();
        let _ = end_for_test(placeholder, D3D12_RESOURCE_STATE_COMMON.0 as u32).expect("end small");
        let mid = small_stats();
        assert_eq!(mid.0 - before.0, 1);
        assert_eq!(mid.1 - before.1, bytes);
        assert_eq!(mid.2 - before.2, 0);

        materialized(placeholder);
        let after = small_stats();
        assert_eq!(after.2 - before.2, 1);

        drop(lock_deferred().as_mut().unwrap().remove(&placeholder));
        DEFERRED_LIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
        DEFERRED_SMALL_ENDED_STATS[0].fetch_sub(1, Ordering::Relaxed);
        DEFERRED_SMALL_ENDED_STATS[1].fetch_sub(bytes, Ordering::Relaxed);
    }

    /// Claude #4168-3 / #4170 B: `revival_gen` prevents stale `prune_dead_candidates` and
    /// `note_dead_ended_if_revival` calls from losing a candidate revived since the snapshot.
    #[test]
    fn revival_gen_prevents_prune_and_note_dead_ended_from_losing_revived_candidates() {
        let _on = enable_for_test();
        let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
        let mut d = [0u8; 0x38];
        d[0..4].copy_from_slice(&3u32.to_le_bytes());
        d[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
        d[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
        d[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
        d[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
        d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
        d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
        let tex = std::sync::Arc::new(crate::hle::xg::Texture::new(&d).unwrap());
        let res_large = 0x7E57_9001usize;
        let cover_large = 0x7E57_9002usize;
        let va = 0x88_0000_0000usize;
        crate::hle::d3d12x::title_textures::register_test_shadowed_entry(
            res_large,
            cover_large,
            va,
            tex,
            true,
            true,
            D3D12_RESOURCE_STATE_COMMON,
        );

        let snap = crate::hle::d3d12x::title_textures::covered_for_dead_textures(Some(res_large), false);
        assert_eq!(snap.len(), 1);
        let (_, _, _, seen_rgen) = snap[0];

        // Concurrent revival (materialization) bumps `revival_gen`.
        crate::hle::d3d12x::title_textures::note_dead_revived(res_large);

        // Stale prune and stale note_dead_ended_if_revival MUST NOT drop the candidate.
        crate::hle::d3d12x::title_textures::prune_dead_candidates(&[(res_large, seen_rgen)]);
        crate::hle::d3d12x::title_textures::note_dead_ended_if_revival(res_large, Some(seen_rgen));
        let after_stale = crate::hle::d3d12x::title_textures::covered_for_dead_textures(None, false);
        assert!(
            after_stale.iter().any(|c| c.0 == res_large && c.3 == seen_rgen + 1),
            "stale prune/end must preserve revived large candidate"
        );

        // Fresh prune with current revival_gen DOES remove it.
        crate::hle::d3d12x::title_textures::prune_dead_candidates(&[(res_large, seen_rgen + 1)]);
        let after_fresh = crate::hle::d3d12x::title_textures::covered_for_dead_textures(None, false);
        assert!(after_fresh.iter().all(|c| c.0 != res_large));

        crate::hle::d3d12x::title_textures::remove_test_entry(res_large);
        crate::hle::d3d12x::title_textures::remove_test_entry(cover_large);
    }

    /// Claude #4174: verify `check_covered_for_dead_texture` classifies all skip reasons
    /// accurately (`GoneOrUncovered`, `Revived`, `StateNotIdle`, `NotEndable`, `Ready`).
    #[test]
    fn small_stale_reasons_and_state_requeue() {
        use crate::hle::d3d12x::title_textures::{
            CoveredCheck, check_covered_for_dead_texture, note_dead_revived,
            register_test_shadowed_entry, remove_test_entry,
        };
        let _on = enable_for_test();
        let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
        let mut d = [0u8; 0x38];
        d[0..4].copy_from_slice(&3u32.to_le_bytes());
        d[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
        d[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
        d[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
        d[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
        d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
        d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
        let tex = std::sync::Arc::new(crate::hle::xg::Texture::new(&d).unwrap());

        let ph_write = 0x7E59_1001usize;
        let cov_write = 0x7E59_1002usize;
        let va_write = 0x89_0000_0000usize;
        register_test_shadowed_entry(
            ph_write,
            cov_write,
            va_write,
            std::sync::Arc::clone(&tex),
            false,
            false,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let snap = crate::hle::d3d12x::title_textures::drain_newly_covered_small();
        let (_, gen_w, rgen_w) = snap
            .into_iter()
            .find(|&(r, _, _)| r == ph_write)
            .expect("small shadowed candidate");
        assert!(matches!(
            check_covered_for_dead_texture(ph_write, gen_w, Some(rgen_w), true),
            CoveredCheck::StateNotIdle
        ));
        assert!(matches!(
            check_covered_for_dead_texture(ph_write, gen_w + 99, Some(rgen_w), true),
            CoveredCheck::GoneOrUncovered
        ));
        note_dead_revived(ph_write);
        assert!(matches!(
            check_covered_for_dead_texture(ph_write, gen_w, Some(rgen_w), true),
            CoveredCheck::Revived
        ));
        assert!(matches!(
            check_covered_for_dead_texture(0x7E59_FFFF, gen_w, None, true),
            CoveredCheck::GoneOrUncovered
        ));
        // Clean up `newly_covered_small` and table entries.
        let _ = crate::hle::d3d12x::title_textures::drain_newly_covered_small();
        remove_test_entry(ph_write);
        remove_test_entry(cov_write);

        // Ready case.
        let ph_ok = 0x7E59_1003usize;
        let cov_ok = 0x7E59_1004usize;
        register_test_shadowed_entry(
            ph_ok,
            cov_ok,
            va_write + 0x1_0000,
            tex,
            false,
            false,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let snap_ok = crate::hle::d3d12x::title_textures::drain_newly_covered_small();
        let (_, gen_ok, rgen_ok) = snap_ok
            .into_iter()
            .find(|&(r, _, _)| r == ph_ok)
            .expect("ready small candidate");
        assert!(matches!(
            check_covered_for_dead_texture(ph_ok, gen_ok, Some(rgen_ok), true),
            CoveredCheck::Ready { state, revival_gen, .. }
                if state == D3D12_RESOURCE_STATE_COMMON.0 as u32 && revival_gen == rgen_ok
        ));
        remove_test_entry(ph_ok);
        remove_test_entry(cov_ok);
    }

    /// Claude #4170 D & E: measure O(1) front-check overhead on 34,000 queued NOT-due small
    /// textures AND measure real `end_one` cost per texture (with real GPU `ID3D12Resource`,
    /// `DEFERRED`, `TEXTURES`, `TRACKED_SRV_WRITES`, `console_heap::resource_gone`, and
    /// `note_dead_ended_if_revival`) to report actual `us/tex` and `tex/s`.
    #[test]
    fn small_drain_34k_queue_overhead_and_real_end_one_bench() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no GPU for real small-drain bench");
            return;
        };
        let _on = enable_for_test();
        let _small_on = enable_small_for_test();
        let _defer_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();

        // 1. Measure O(1) front check with 34,000 NOT-due small items in `pending_small`.
        let now = Instant::now();
        let mut q: VecDeque<(Instant, usize, u64, u64)> = (0..34_000usize)
            .map(|i| (now, 0x90_0000 + i, 1, 0))
            .collect();
        let t_check = Instant::now();
        let mut popped = 0usize;
        for _ in 0..200 {
            while q
                .front()
                .is_some_and(|(at, ..)| now.saturating_duration_since(*at) >= DEAD_FOR)
            {
                q.pop_front();
                popped += 1;
            }
        }
        let check_34k_ms = t_check.elapsed().as_secs_f64() * 1000.0 / 200.0;
        assert_eq!(popped, 0);

        // 2. Measure real `end_one` path across N real GPU resources.
        const N: usize = 256;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut d_tex = [0u8; 0x38];
        d_tex[0..4].copy_from_slice(&3u32.to_le_bytes());
        d_tex[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
        d_tex[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
        d_tex[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
        d_tex[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
        d_tex[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
        d_tex[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        d_tex[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
        let xg_tex = std::sync::Arc::new(crate::hle::xg::Texture::new(&d_tex).unwrap());

        let mut items = Vec::with_capacity(N);
        let stats_before: [u64; 5] = std::array::from_fn(|i| STATS[i].load(Ordering::Relaxed));
        let small_before = small_stats();
        let def_live_before = DEFERRED_LIVE_COUNT.load(Ordering::Relaxed);
        let def_stx_before: [u64; 4] = [
            DEFERRED_SMALL_TEX_STATS[2].load(Ordering::Relaxed),
            DEFERRED_SMALL_TEX_STATS[3].load(Ordering::Relaxed),
            DEFERRED_SMALL_TEX_STATS[4].load(Ordering::Relaxed),
            DEFERRED_SMALL_TEX_STATS[5].load(Ordering::Relaxed),
        ];
        for i in 0..N {
            let mut tex: Option<ID3D12Resource> = None;
            unsafe {
                dev.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut tex,
                )
            }
            .unwrap();
            let ph = 0x7E58_0000usize + i * 2;
            let cov = ph + 1;
            let va = 0x91_0000_0000usize + i * 0x1_0000;
            let e = DeferredEntry {
                dev_key: 0x7E58_DEAD,
                va,
                desc,
                initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
                console_bytes: Some(PAGE as u64),
                placeholder_array: 1,
                prefer_committed: false,
                prefer_small_tex: true,
                is_castable_alias: false,
                ever_materialized: true,
                ended_saved_bytes: 0,
                oom_retry_after: None,
                deferred_bytes: PAGE as u64,
                committed_bytes: 16 << 10,
                materialized: tex,
                materialized_reserved: false,
                materialized_l0: false,
                texels: None,
                touch_mask: TOUCH_SRV,
                min_srv_mip: None,
                whole_upload_due: false,
                fallback_reason: None,
                fallback_uploaded: false,
                fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
            };
            drop(lock_deferred().get_or_insert_with(HashMap::new).insert(ph, e));
            DEFERRED_LIVE_COUNT.fetch_add(1, Ordering::Relaxed);
            DEFERRED_SMALL_TEX_STATS[4].fetch_add(1, Ordering::Relaxed);
            DEFERRED_SMALL_TEX_STATS[5].fetch_add(16 << 10, Ordering::Relaxed);
            crate::hle::d3d12x::title_textures::register_test_shadowed_entry(
                ph,
                cov,
                va,
                std::sync::Arc::clone(&xg_tex),
                false,
                false,
                D3D12_RESOURCE_STATE_COMMON,
            );
            let snap = crate::hle::d3d12x::title_textures::covered_for_dead_textures(Some(ph), true);
            let (_, generation, _, rgen) = snap[0];
            items.push((ph, cov, generation, rgen));
        }

        let mut waiting = VecDeque::new();
        let t_end = Instant::now();
        let mut ended_count = 0usize;
        let mut drained_in_1ms = 0usize;
        for &(ph, _, generation, seen_rgen) in &items {
            let outcome = {
                let ended = {
                    let _write = lock_tracked_srv_write();
                    let Some(&(_, _, state, cur_rgen)) =
                        crate::hle::d3d12x::title_textures::covered_for_dead_textures(Some(ph), true)
                            .iter()
                            .find(|c| c.1 == generation)
                    else {
                        panic!("missing test entry {ph:#x}");
                    };
                    assert_eq!(cur_rgen, seen_rgen);
                    let (real, was_small, old_bytes) = unmaterialize_detailed(ph, state).expect("unmaterialize");
                    ENDED.lock().unwrap().get_or_insert_with(HashSet::new).insert(ph);
                    if was_small {
                        ENDED_SMALL.lock().unwrap().get_or_insert_with(HashSet::new).insert(ph);
                        SMALL_STATS[0].fetch_add(1, Ordering::Relaxed);
                        SMALL_STATS[1].fetch_add(old_bytes, Ordering::Relaxed);
                    }
                    let nulled = crate::hle::d3d12x::console_heap::resource_gone(ph);
                    STATS[1].fetch_add(nulled as u64, Ordering::Relaxed);
                    real
                };
                crate::hle::d3d12x::title_textures::note_dead_ended_if_revival(ph, Some(seen_rgen));
                waiting.push_back((now + GRACE, ph, ended));
                STATS[0].fetch_add(1, Ordering::Relaxed);
                EndOutcome::Ended
            };
            assert_eq!(outcome, EndOutcome::Ended);
            ended_count += 1;
            if t_end.elapsed() <= SMALL_DRAIN_BUDGET {
                drained_in_1ms = ended_count;
            }
        }
        let end_elapsed = t_end.elapsed();
        let us_per_tex = end_elapsed.as_secs_f64() * 1e6 / N as f64;
        let tex_per_sec = N as f64 / end_elapsed.as_secs_f64().max(1e-9);
        assert_eq!(ended_count, N);

        // Clean up test entries and counters.
        for &(ph, cov, _, _) in &items {
            drop(lock_deferred().as_mut().unwrap().remove(&ph));
            crate::hle::d3d12x::title_textures::remove_test_entry(ph);
            crate::hle::d3d12x::title_textures::remove_test_entry(cov);
            for set in [&ENDED, &ENDED_SMALL] {
                if let Some(s) = set.lock().unwrap().as_mut() {
                    s.remove(&ph);
                }
            }
        }
        drop(waiting);
        for (i, v) in stats_before.into_iter().enumerate() {
            STATS[i].store(v, Ordering::Relaxed);
        }
        SMALL_STATS[0].store(small_before.0, Ordering::Relaxed);
        SMALL_STATS[1].store(small_before.1, Ordering::Relaxed);
        SMALL_STATS[2].store(small_before.2, Ordering::Relaxed);
        DEFERRED_SMALL_TEX_STATS[2].store(def_stx_before[0], Ordering::Relaxed);
        DEFERRED_SMALL_TEX_STATS[3].store(def_stx_before[1], Ordering::Relaxed);
        DEFERRED_SMALL_TEX_STATS[4].store(def_stx_before[2], Ordering::Relaxed);
        DEFERRED_SMALL_TEX_STATS[5].store(def_stx_before[3], Ordering::Relaxed);
        DEFERRED_LIVE_COUNT.store(def_live_before, Ordering::Relaxed);

        println!(
            "[bench-real-small-drain] 34k_queued_not_due={check_34k_ms:.4} ms/tick, real_end_one={us_per_tex:.2} us/tex ({tex_per_sec:.0} tex/s, {drained_in_1ms} ended in 1ms budget, ~{:.0} tex/s at 4 ticks/s)",
            drained_in_1ms as f64 * 4.0
        );
    }

    #[test]
    fn small_pending_min_heap_backoff_20s_to_160s_does_not_block_fresh_items() {
        assert_eq!(next_backoff_secs(20), 40);
        assert_eq!(next_backoff_secs(40), 80);
        assert_eq!(next_backoff_secs(80), 160);
        assert_eq!(next_backoff_secs(160), 160);

        let t0 = Instant::now();
        let mut heap: BinaryHeap<Reverse<SmallPendingItem>> = BinaryHeap::new();
        // Backed-off item due at t0 + 160s.
        heap.push(Reverse(SmallPendingItem {
            due_at: t0 + Duration::from_secs(160),
            seq: 1,
            backoff_secs: 160,
            res: 0xAA,
            generation: 1,
            revival_gen: 0,
            last_gauge: None,
            last_nolc_diag: None,
            last_part_share: None,
            part_share_scanned: false,
        }));
        // Fresh item due at t0 + 20s.
        heap.push(Reverse(SmallPendingItem {
            due_at: t0 + Duration::from_secs(20),
            seq: 2,
            backoff_secs: 20,
            res: 0xBB,
            generation: 1,
            revival_gen: 0,
            last_gauge: None,
            last_nolc_diag: None,
            last_part_share: None,
            part_share_scanned: false,
        }));
        let first = heap.pop().unwrap().0;
        let second = heap.pop().unwrap().0;
        assert_eq!(first.res, 0xBB, "fresh 20s item must pop before backed-off 160s item");
        assert_eq!(second.res, 0xAA);
    }

    #[test]
    fn small_evidence_gauges_track_transitions_and_subtract_on_exit() {
        let mut item = SmallPendingItem {
            due_at: Instant::now(),
            seq: 1,
            backoff_secs: 20,
            res: 0xFACE,
            generation: 1,
            revival_gen: 0,
            last_gauge: None,
            last_nolc_diag: None,
            last_part_share: None,
            part_share_scanned: false,
        };
        let (c0, b0, ..) = small_evidence_gauges();
        set_item_gauge(&mut item, Some((SmallGaugeClass::Same, 4096)));
        let (c1, b1, ..) = small_evidence_gauges();
        assert_eq!(c1[0], c0[0] + 1);
        assert_eq!(b1[0], b0[0] + 4096);
        set_item_gauge(&mut item, Some((SmallGaugeClass::Partly, 8192)));
        let (c2, b2, ..) = small_evidence_gauges();
        assert_eq!(c2[0], c0[0]);
        assert_eq!(b2[0], b0[0]);
        assert_eq!(c2[1], c0[1] + 1);
        assert_eq!(b2[1], b0[1] + 8192);
        set_item_gauge(&mut item, None);
        let (c3, b3, ..) = small_evidence_gauges();
        assert_eq!(c3, c0);
        assert_eq!(b3, b0);
    }

    #[test]
    fn dead_tex_markers_create_magenta_and_cyan_1x1x6_textures_on_gpu() {
        let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no GPU for marker texture test");
            return;
        };
        let mag = unsafe { create_solid_marker(&dev, [255, 0, 255, 255]) }.expect("magenta marker created");
        let cya = unsafe { create_solid_marker(&dev, [0, 255, 255, 255]) }.expect("cyan marker created");
        let md = unsafe { mag.GetDesc() };
        let cd = unsafe { cya.GetDesc() };
        assert_eq!((md.Width, md.Height, md.DepthOrArraySize, md.MipLevels), (1, 1, 6, 1));
        assert_eq!((cd.Width, cd.Height, cd.DepthOrArraySize, cd.MipLevels), (1, 1, 6, 1));
        let srv_cube = D3D12_SHADER_RESOURCE_VIEW_DESC {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
            ..Default::default()
        };
        assert_eq!(marker_srv_desc_for(Some(&srv_cube)).ViewDimension, D3D12_SRV_DIMENSION_TEXTURECUBE);
        assert_eq!(marker_srv_desc_for(None).ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);
    }

    #[test]
    fn nolc_chain_and_part_share_diag_parse() {
        use crate::hle::d3d12x::title_textures::{
            check_covered_for_dead_texture, classify_part_share,
            prepare_small_end_check, register_test_active_entry, remove_test_entry,
            test_shadowed_gen_rgen, CoveredCheck, SmallEndPrep, SmallNolcDiag,
            SmallNolcKind, SmallPartShare,
        };
        let _vram_lock = super::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!parse_part_share_diag(None));
        assert!(!parse_part_share_diag(Some("")));
        assert!(!parse_part_share_diag(Some("0")));
        assert!(!parse_part_share_diag(Some("off")));
        assert!(!parse_part_share_diag(Some("false")));
        assert!(parse_part_share_diag(Some("1")));
        assert!(parse_part_share_diag(Some("on")));
        assert!(parse_part_share_diag(Some("true")));
        assert!(parse_part_share_diag(Some(" TRUE ")));
        assert_eq!(classify_part_share(1, 10), Some(SmallPartShare::Lt25));
        assert_eq!(classify_part_share(2, 4), Some(SmallPartShare::Mid25To75));
        assert_eq!(classify_part_share(3, 4), Some(SmallPartShare::Mid25To75));
        assert_eq!(classify_part_share(4, 5), Some(SmallPartShare::Gt75));
        assert_eq!(classify_part_share(0, 4), None);
        assert_eq!(classify_part_share(4, 4), None);

        let _on = enable_for_test();
        let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();

        let mut d = [0u8; 0x38];
        d[0..4].copy_from_slice(&3u32.to_le_bytes());
        d[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
        d[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
        d[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
        d[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
        d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
        d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
        let tex = std::sync::Arc::new(crate::hle::xg::Texture::new(&d).unwrap());

        // Chain: C covers A, D covers C (not A), remove C -> A stays shadowed with NothingOverlaps.
        let (a, c, d_res) = (0x7E5A_2001usize, 0x7E5A_2002usize, 0x7E5A_2003usize);
        let base_va = 0x8A_0000_0000usize;
        register_test_active_entry(a, base_va, std::sync::Arc::clone(&tex), false, D3D12_RESOURCE_STATE_COMMON);
        register_test_active_entry(c, base_va + 0x1000, std::sync::Arc::clone(&tex), false, D3D12_RESOURCE_STATE_COMMON);
        register_test_active_entry(d_res, base_va + 0x4000, tex, false, D3D12_RESOURCE_STATE_COMMON);
        remove_test_entry(c);
        let (gen, rgen) = test_shadowed_gen_rgen(a).expect("A must stay shadowed in chain");

        assert!(matches!(
            prepare_small_end_check(a, gen, Some(rgen)),
            SmallEndPrep::NoLiveCover(SmallNolcDiag {
                kind: SmallNolcKind::NothingOverlaps,
                in_shadowed_writers: false,
            })
        ));
        assert_eq!(
            check_covered_for_dead_texture(a, gen, Some(rgen), true),
            CoveredCheck::NoLiveCover
        );
        remove_test_entry(a);
        remove_test_entry(d_res);
    }
}

//! The title's own memory, seen by the GPU: sparse windows.
//!
//! A console title keeps GPU data in memory it reserves and commits itself (game C: one
//! 8 GB reservation of 64 KiB pages it commits in steps and places buffers in) – on the
//! console all of it is GPU-visible at the same addresses. UCL gives such reservations
//! addresses in the *sparse windows* of the unified-memory block (`gpu::uma`: windows 0..2
//! in `for_runtime`), so translated shaders reach them through `mem`…`mem2` like any unified
//! memory. On the GPU each sparse window is a reserved (tiled) buffer of 4 GiB whose 64 KiB
//! tiles are mapped onto video-memory heaps as the title commits pages.
//! The CPU's view stays the title's memory: what the CPU wrote (write-watch) is copied into
//! the tiles before the title's next ExecuteCommandLists via an asynchronous ring-buffered
//! staging upload queue, and the title's queues GPU-wait on the upload fence (no CPU stall).
//! Only the bytes the CPU changed go (64-byte chunks against a hash of what was sent last,
//! `changed_chunks`): the rest of a written page may hold what the GPU wrote there (counters,
//! indirect arguments) and must not be overwritten with the CPU's stale view of it.
//! Buffers the title places there get reserved resources over the same tiles, so PC-side
//! copies, views and barriers see the same memory.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ffi::c_void;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows_sys::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_DECOMMIT, PAGE_GUARD,
    PAGE_NOACCESS,
};
#[cfg(test)]
use windows_sys::Win32::System::Memory::PAGE_READWRITE;

const TILE: usize = 0x1_0000;
/// tiles of a video-memory pool heap (4 MiB). A heap goes back only when every tile of it is
/// free (`State::retire_free_pools`), and a title frees its tiles in runs spread over all its
/// heaps: with heaps of 64 MiB a retail title's world load unmapped 1.5 GB of its 4.6 GB of
/// tiles and 3 of 78 heaps went back (0.2 GB); with heaps of 4 MiB 1.25 GB went back.
const POOL_TILES: u32 = 64;
/// tiles decommitted while no title work was submitted that stay mapped (`State::parked`) before
/// they are unmapped together: 256 MB of video memory
const PARKED_MAX: usize = 4096;
/// clamped `State::parked` cap (`8 MB`) under active local VRAM pressure so idle parked tiles
/// unmap and return to OS budget promptly instead of hoarding 256 MB during a VRAM cliff.
const PARKED_MAX_PRESSURE: usize = 128;
/// tiles waiting for their mapping call (`State::pending`) before they are sent at once: 256 MB
const PENDING_MAX: usize = 4096;
/// a pool tile freed is not reused before this (`State::cooling`): work the title submitted
/// before its unmap may still read it on the title's queues, and the sparse queue that maps,
/// clears and fills it for its next address does not wait for those
const COOL: std::time::Duration = std::time::Duration::from_secs(2);
/// shortened cooling window (`250 ms`) under active local VRAM pressure after `quarantined` has
/// already proven completion of all sparse and title queue work submitted before unmap.
const COOL_PRESSURE: std::time::Duration = std::time::Duration::from_millis(250);

/// Active `State::parked` unmap threshold: clamps `4096` (256 MB) -> `128` (8 MB) under local pressure.
#[inline]
pub(super) const fn effective_parked_max(local_pressure: bool) -> usize {
    if local_pressure { PARKED_MAX_PRESSURE } else { PARKED_MAX }
}

/// Active `State::cooling` tile-reuse cooldown: clamps `2000 ms` -> `250 ms` under local pressure.
#[inline]
pub(super) const fn effective_cool(local_pressure: bool) -> std::time::Duration {
    if local_pressure { COOL_PRESSURE } else { COOL }
}
/// bytes of the ring-buffered upload staging buffer
const STAGING: usize = 64 << 20;
/// Default sparse upload staging ring size under Wine (`32 MiB`, saving 32 MiB of persistently
/// mapped unified/non-local memory from frame 1; override via `UCL_SPARSE_STAGING_MB`).
const WINE_STAGING: usize = 32 << 20;
const MIN_STAGING_MB: usize = 16;
const MAX_STAGING_MB: usize = STAGING >> 20;

pub(super) fn parse_staging_bytes_for(env: Option<&str>, under_wine: bool) -> usize {
    let default = if under_wine { WINE_STAGING } else { STAGING };
    let Some(mb) = env.and_then(|s| s.trim().parse::<usize>().ok()) else {
        return default;
    };
    mb.clamp(MIN_STAGING_MB, MAX_STAGING_MB) << 20
}

pub(super) fn staging_bytes() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        let env = std::env::var("UCL_SPARSE_STAGING_MB").ok();
        parse_staging_bytes_for(env.as_deref(), crate::util::under_wine())
    })
}
/// alignment of sub-allocations inside the upload staging ring (write-combined cacheline)
const RING_ALIGN: usize = 64;
/// number of in-flight upload command allocators / lists
const UPLOAD_SLOTS: usize = 16;
/// bytes of the dedicated pre-zeroed buffer for tile/hole clears (1 MiB)
const ZERO_BUF: usize = 1 << 20;
/// bytes of the GPU→CPU readback staging buffer
const READBACK_STAGING: usize = 16 << 20;

/// changed runs of fewer bytes go up together in a compute dispatch (`scatter`) when there are
/// this many of them, of this many chunks at most (4 MiB, so the ring fills in pieces).
/// At 32 KiB, full 4–28 KiB dirty page runs batch through GPU scatter instead of falling back to
/// individual `CopyBufferRegion` calls (511 chunks max/run << `SCATTER_CHUNKS` << `MAX_CHUNKS`).
const SCATTER_RUN: usize = 32 << 10;
const SCATTER_FROM: usize = 8;
const SCATTER_CHUNKS: usize = 1 << 16;

const PAGE: usize = 0x1000;
const PAGES_PER_TILE: usize = TILE / PAGE;
const CHUNK: usize = super::scatter_upload::CHUNK;
const CHUNKS: usize = PAGE / CHUNK;

/// Fast non-cryptographic integer hasher for page/tile lookup maps on the hot submit path.
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        }
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
    #[inline]
    fn finish(&self) -> u64 {
        // Tile addresses are 64 KiB aligned. Move mixed bits into the low bucket-index bits.
        self.0.rotate_right(23)
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
type FxHashSet<K> = std::collections::HashSet<K, BuildHasherDefault<FxHasher>>;

struct TileEntry {
    pool: (u32, u32),
    /// bit `i` set => 4 KiB page `i` of this 64 KiB tile is uncommitted (a hole)
    holes: u16,
    /// bit `i` set => the title gave page `i` a protection other than writable
    not_rw: u16,
    /// per-4 KiB-page hashes of the 64-byte chunks last sent to the GPU (`None` = all zero)
    sent: [Option<Box<[u64; CHUNKS]>>; PAGES_PER_TILE],
    /// 0: the bytes are at the tile's own address. Else the 64 KiB-aligned CPU address they are
    /// read from and land at (a tile of a GPU view, `State::mirrors`); `holes` are then the
    /// uncommitted pages there. The tile's own address is no CPU memory: the title reserved it
    /// with no access, as the console's GPU-only view of the same pages
    src: usize,
    /// what the CPU memory of a tile over a CPU view is: new for each such entry (`next_gen`), and
    /// again whenever a page of it becomes a hole. A copy back or an immediate recorded with
    /// another lands nowhere: the memory it was for is gone (decommitted and committed again, or
    /// another CPU view shown). 0: a tile of the window's own, whose memory is its address's
    gen: u32,
    /// Monotonic non-zero per-tile revision updated on tile creation and whenever `sent`, `holes`,
    /// or mirror backing changes so a released-lock `readback_now` detects concurrent uploads,
    /// clears, readbacks, or `alias_physical_tile` reuse before landing.
    sent_rev: u64,
    /// `UCL_ACTIVITY=1` telemetry: whether any tracked GPU write operation or write-capable view
    /// (UAV/RTV/DSV/copy-dest/memory-op/immediate/root UAV) targeted this tile.
    gpu_written: bool,
    /// Lowest sparse-fence value a title queue must have waited behind before an after-execute
    /// readback may copy from this pool tile (`0` = no check). Set to `State::value + 1` under
    /// `STATE` whenever an address receives pool memory or its content is declared new so a queue
    /// whose work ran before the map/clear/fill cannot copy stale pool bytes back into CPU memory.
    not_before: u64,
    /// `State::diag.submits` stamp when this mirror tile was last created, written, or retargeted,
    /// used for cold LRU mirror eviction under `UCL_VIEW_MIRROR_CAP_MB`.
    last_used_submit: u64,
}

/// `TileEntry::pool` of a tile the title committed that has no video memory yet
/// (`UCL_SPARSE_LAZY=1`): it gets a pool tile once the CPU's first bytes go up to it or a
/// placed buffer or a copy back names it (`State::materialize`). Until then the window reads
/// zeros there, as the title's freshly committed pages do.
const LAZY: (u32, u32) = (u32::MAX, u32::MAX);

/// `UCL_SPARSE_LAZY=1`: pages a title commits in a sparse window get their video memory at
/// their first use, not at the commit. Off by default: a compute program that writes through a
/// window to memory no buffer was placed on would write nothing there.
fn lazy_commits() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::LAZY_COMMITS_FOR_TEST.with(|c| c.get()) {
        return on;
    }
    lazy_asked() && !LAZY_REFUSED.load(Ordering::Relaxed)
}

/// `UCL_SPARSE_LAZY=1` was given
fn lazy_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_SPARSE_LAZY").is_ok_and(|v| v.trim() == "1"))
}

/// `UCL_SPARSE_LAZY=1` on a device whose unmapped tiles do not read zeros (`null_tiles_read_zero`):
/// commits map at once, as without it
static LAZY_REFUSED: AtomicBool = AtomicBool::new(false);

/// Set to `true` once any sparse window tile has been demoted to `LAZY` under a placed `vram`
/// texture (`demote_texture_tiles`), so `will_write` begins recording GPU memory operations for
/// on-demand materialization without requiring `UCL_SPARSE_LAZY=1`.
static HAS_DEMOTED_LAZY: AtomicBool = AtomicBool::new(false);

/// Policy for demoting strictly-contained, unpinned, never-CPU-written sparse tiles under newly
/// placed `vram` textures back to `LAZY`:
/// - `UCL_SPARSE_DEMOTE_TEXTURES=0` -> `Never`
/// - `UCL_SPARSE_DEMOTE_TEXTURES=1`, Wine, or tight local VRAM (`< 6.5 GiB`) -> `Always`
/// - Native Windows with ample VRAM unset -> `UnderHardPressure` (engages only while
///   `UCL_HARD_VRAM_RECLAIM` hard over-budget pressure is active, avoiding steady-state placement
///   overhead when VRAM is healthy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DemoteTexturesPolicy {
    Never,
    Always,
    UnderHardPressure,
}

pub(super) fn demote_textures_policy_for_budget(
    env: Option<&str>,
    under_wine: bool,
    local_vram_budget: Option<u64>,
) -> DemoteTexturesPolicy {
    match env.map(str::trim) {
        Some("0") => DemoteTexturesPolicy::Never,
        Some("1") => DemoteTexturesPolicy::Always,
        _ if under_wine => DemoteTexturesPolicy::Always,
        _ if local_vram_budget.is_some_and(|b| b > 0 && b < super::vram::TIGHT_VRAM_BUDGET_BYTES) => {
            DemoteTexturesPolicy::Always
        }
        _ => DemoteTexturesPolicy::UnderHardPressure,
    }
}

#[cfg(test)]
pub(super) fn demote_textures_policy_for(env: Option<&str>, under_wine: bool) -> DemoteTexturesPolicy {
    demote_textures_policy_for_budget(env, under_wine, None)
}

pub(super) const fn demote_textures_active_for(policy: DemoteTexturesPolicy, hard_pressure: bool) -> bool {
    match policy {
        DemoteTexturesPolicy::Never => false,
        DemoteTexturesPolicy::Always => true,
        DemoteTexturesPolicy::UnderHardPressure => hard_pressure,
    }
}

/// Whether sparse tiles strictly covered by placed `vram` textures should be demoted back to
/// `LAZY` at baseline (default ON under Wine or tight `< 6.5 GiB` VRAM; opt-out
/// `UCL_SPARSE_DEMOTE_TEXTURES=0`, opt-in `=1` on native Windows with ample VRAM).
#[cfg(test)]
fn demote_textures_enabled_for(env: Option<&str>, under_wine: bool) -> bool {
    demote_textures_active_for(demote_textures_policy_for(env, under_wine), false)
}

/// Pure helper for [`may_demote`]: requires `bytes >= TILE` and either explicit `Always` policy
/// or hard/over-budget local VRAM pressure (`hard_reclaim || (compact && local_over_budget)`),
/// never early `local_pressure_active()`. Demoting duplicate sparse tiles FREES VRAM and WDDM
/// commit, so it remains enabled even when `host_phys_low` is true.
pub(super) const fn may_demote_with(
    bytes: usize,
    policy: DemoteTexturesPolicy,
    hard_reclaim: bool,
    compact: bool,
    local_over_budget: bool,
    _host_phys_low: bool,
) -> bool {
    let pressure = hard_reclaim || (compact && local_over_budget);
    bytes >= TILE && demote_textures_active_for(policy, pressure)
}

/// Whether `demote_texture_tiles` can do anything for a texture of `bytes`: to ask before its
/// address is looked up, at every texture placed.
pub(super) fn may_demote(bytes: usize) -> bool {
    may_demote_with(
        bytes,
        demote_textures_policy(),
        super::vram::hard_reclaim_active(),
        super::vram::compact_enabled(),
        super::vram::local_over_budget_active(),
        super::vram::host_phys_low(),
    )
}

/// Demotion requires a VA in a sparse UMA window. Window bounds and kinds are
/// immutable, unlike the physical mapping or commit state at a VA.
pub(super) fn may_demote_at(va: usize) -> bool {
    crate::gpu::uma::get().is_some_and(|u| u.is_sparse(va))
}

pub(super) fn demote_textures_policy() -> DemoteTexturesPolicy {
    static ENV_POLICY: std::sync::OnceLock<Option<DemoteTexturesPolicy>> = std::sync::OnceLock::new();
    if let Some(explicit) = *ENV_POLICY.get_or_init(|| {
        match std::env::var("UCL_SPARSE_DEMOTE_TEXTURES").ok().as_deref().map(str::trim) {
            Some("0") => Some(DemoteTexturesPolicy::Never),
            Some("1") => Some(DemoteTexturesPolicy::Always),
            _ if crate::util::under_wine() => Some(DemoteTexturesPolicy::Always),
            _ => None,
        }
    }) {
        return explicit;
    }
    // Cache the resolved adapter policy once the active UCL D3D12 device reports its hardware
    // adapter's static `DedicatedVideoMemory` (avoiding latching an arbitrary iGPU before device
    // creation or a transient low OS budget dip on an 8+ GB GPU).
    static RESOLVED: AtomicU8 = AtomicU8::new(0);
    match RESOLVED.load(Ordering::Acquire) {
        1 => return DemoteTexturesPolicy::Always,
        2 => return DemoteTexturesPolicy::UnderHardPressure,
        _ => {}
    }
    let dedicated = super::memory_report::active_device_dedicated_vram_bytes();
    let policy = demote_textures_policy_for_budget(None, false, dedicated);
    if dedicated.is_some_and(|b| b > 0) {
        RESOLVED.store(
            match policy {
                DemoteTexturesPolicy::Always => 1,
                _ => 2,
            },
            Ordering::Release,
        );
    }
    policy
}

/// Tile-aligned range `[first, end)` strictly contained inside `[va, va + bytes)`.
/// Partial leading or trailing tiles are excluded so adjacent buffers sharing a 64 KiB tile
/// with a texture keep their sparse backing.
fn strict_tile_range(va: usize, bytes: usize) -> Option<(usize, usize)> {
    let va_end = va.checked_add(bytes)?;
    let first = va.checked_add(TILE - 1)? & !(TILE - 1);
    let end = va_end & !(TILE - 1);
    (first < end).then_some((first, end))
}

/// Append `UpdateTileMappings` range entries for a contiguous unmapped run of `run` tiles:
/// - `is_poison`: `REUSE_SINGLE_TILE` onto tile 0 of the poison heap.
/// - `zero_tiles > 1`: contiguous `FLAG_NONE` chunks (offset 0, count <= `zero_tiles`) so the
///   Vulkan layer and kernel coalesce each unmapped run instead of creating one VM map entry per
///   64 KiB tile.
/// - `zero_tiles == 1`: `REUSE_SINGLE_TILE` fallback onto tile 0.
/// - `zero_tiles == 0` (Tier 2+): `FLAG_NULL` without heap offsets.
fn push_unmap_tile_ranges(
    run: u32,
    zero_tiles: u32,
    is_poison: bool,
    flags: &mut Vec<D3D12_TILE_RANGE_FLAGS>,
    offsets: &mut Vec<u32>,
    counts: &mut Vec<u32>,
) {
    if run == 0 {
        return;
    }
    if is_poison || zero_tiles == 1 {
        flags.push(D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE);
        offsets.push(0);
        counts.push(run);
    } else if zero_tiles > 1 {
        let mut rem = run;
        while rem > 0 {
            let take = rem.min(zero_tiles);
            flags.push(D3D12_TILE_RANGE_FLAG_NONE);
            offsets.push(0);
            counts.push(take);
            rem -= take;
        }
    } else {
        flags.push(D3D12_TILE_RANGE_FLAG_NULL);
        counts.push(run);
    }
}

/// Whether a tile of a reserved buffer with no video memory reads zeros and takes writes that go
/// nowhere on `dev` (tiled resources tier 2). On tier 1 a touch of one is undefined.
unsafe fn null_tiles_read_zero(dev: &ID3D12Device) -> bool {
    #[cfg(test)]
    if let Some(v) = tests::NULL_TILES_READ_ZERO_OVERRIDE.with(|c| c.get()) {
        return v;
    }
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut c_void, std::mem::size_of_val(&o) as u32).is_ok() && o.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_2.0
}

/// The parts of `runs` (address, bytes) that lie in tiles `keep` holds for, cut where a tile
/// ends; neighbours left together are one run.
fn runs_where(runs: &[(usize, usize)], mut keep: impl FnMut(usize) -> bool) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &(a, n) in runs {
        let end = a.saturating_add(n);
        let mut at = a;
        while at < end {
            let t = at & !(TILE - 1);
            let stop = t.saturating_add(TILE).min(end);
            if keep(t) {
                push_run(&mut out, at, stop - at);
            }
            at = stop;
        }
    }
    out
}

/// the last `TileEntry::gen` given out
static TILE_GEN: AtomicU32 = AtomicU32::new(0);

/// A `TileEntry::gen` for a tile over a CPU view (never 0)
fn next_gen() -> u32 {
    TILE_GEN.fetch_add(1, Ordering::Relaxed) % u32::MAX + 1
}

/// Strictly monotonic non-zero revision for `TileEntry::sent_rev` so every new/re-aliased tile
/// entry and every mutation of `sent`, `holes`, or mirror backing gets a fresh identity that
/// cannot collide with an in-flight released-lock `readback_now` snapshot.
static TILE_SENT_REV: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_sent_rev() -> u64 {
    TILE_SENT_REV.fetch_add(1, Ordering::Relaxed)
}

impl TileEntry {
    fn with_holes(pool: (u32, u32), holes: u16) -> Self {
        Self { pool, holes, not_rw: 0, sent: std::array::from_fn(|_| None), src: 0, gen: 0, sent_rev: next_sent_rev(), gpu_written: false, not_before: 0, last_used_submit: 0 }
    }

    #[inline]
    fn bump_sent_rev(&mut self) {
        self.sent_rev = next_sent_rev();
    }

    /// The CPU address of the tile at `t` (this entry's tile)
    #[inline]
    fn cpu(&self, t: usize) -> usize {
        if self.src == 0 {
            t
        } else {
            self.src
        }
    }
}

struct State {
    generation: u64,
    mapping_epoch: u64,
    /// Exact-generation ownership for the staged prepare/accept/publish sparse path. The legacy
    /// submission path remains authoritative until activation PRs journal and consume its work.
    #[allow(dead_code)]
    coordination: SparseCoordination,
    dev: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: u64,
    /// reusable auto-reset Win32 event for fence waits (no per-wait CreateEventW/CloseHandle)
    event: HANDLE,
    /// fence signalled on title queues after their lists, so a copy back waits for them
    rb_fence: ID3D12Fence,
    rb_value: u64,
    /// copies back after the title's submissions (`readback_after_execute`): on a queue of their
    /// own (`rbq`, None: on `queue`, waited for on the CPU), landing in the title's memory once
    /// done (`drain_readbacks`). The title's queues can wait for work the title submits after
    /// this one, from the same thread: waiting here for its lists stopped that submission – and,
    /// on `queue`, every upload behind it (`before_execute` waiting for ring room).
    rbq: Option<(ID3D12CommandQueue, ID3D12Fence)>,
    rbq_value: u64,
    /// async readback job queues and reusable staging pool (leaf lock separate from `STATE`)
    readbacks: Arc<SharedReadbacks>,
    /// async readback recorder and per-queue fence map (locked outside `STATE`)
    rb_submit: Arc<Mutex<RbSubmit>>,
    /// (window start, reserved buffer) of each sparse window
    windows: Vec<(usize, ID3D12Resource)>,
    /// Cached byte size of each entry in `windows` (avoids `uma::get()` on hot `window_index` path)
    window_sizes: Vec<usize>,
    /// video-memory pool heaps (None: given back, its index free for the next one)
    pools: Vec<Option<ID3D12Heap>>,
    /// Newly created sparse tile pool heaps awaiting unlocked `SetResidencyPriority(Low)`
    /// (`UCL_RESIDENCY_PRIORITY=1`).
    pending_priority_heaps: Vec<ID3D12Heap>,
    /// pool tiles to use, partitioned by heap (`FreePools`): those of a pool that were never used,
    /// and cooled ones (`cooling`)
    free: FreePools,
    /// pool tiles freed (`flush_parked`, once `quarantined` lets them go, and `release_if_unused`),
    /// oldest first, with when: used again `COOL` after that at the earliest (`take_tile`).
    /// Before, a tile unmapped went to `free` and was the next one taken, mapped, cleared and
    /// filled for another address on the sparse queue while title work submitted before the
    /// unmap could still read it.
    cooling: VecDeque<((u32, u32), std::time::Instant)>,
    /// pools all of whose tiles came free: released once the GPU is past `value` and a moment
    /// went by (titles' queues may still read what was mapped there)
    retired: Vec<(ID3D12Heap, u64, std::time::Instant)>,
    /// when `retire_free_pools` last ran (`retire_due`)
    retire_tried: std::time::Instant,
    /// tile address → pool tile + uncommitted page hole mask + per-page sent chunk hashes
    mapped: FxHashMap<usize, TileEntry>,
    /// pool tiles also used by placed buffers (not freed while they are)
    pinned: FxHashMap<(u32, u32), u32>,
    /// per-(va, pool tile) placed-buffer pin counts so aliased tiles only stay kept at VAs
    /// directly referenced by a placed buffer
    pinned_at: FxHashMap<(usize, (u32, u32)), u32>,
    /// pool tiles shared across multiple sparse VAs via physical-page aliasing -> live VA holders
    /// in `mapped`, `parked`, or `kept`
    aliased_tiles: FxHashMap<(u32, u32), FxHashSet<usize>>,
    /// physical page home address -> `(pool tile, origin_va)` for pinned tiles so pages moving
    /// through their home still reuse their pinned pool tile
    phys_home_tile: FxHashMap<usize, ((u32, u32), usize)>,
    /// reverse index `pool tile -> physical page home` for O(1) cleanup when a tile is unpinned
    tile_phys_home: FxHashMap<(u32, u32), usize>,
    /// tile address → pool tile of tiles decommitted since the last title submit, still mapped
    /// in their window: unmapped together (`flush_parked`) before the next submit, when the free
    /// list runs out, or past `PARKED_MAX`; a commit there before that takes its tile back with
    /// no new mapping. (A retail title moving physical pages one at a time while it loads
    /// decommits and commits again thousands of tiles a second, and each `UpdateTileMappings`
    /// took ~0.15 ms.)
    parked: FxHashMap<usize, (u32, u32)>,
    /// tile address → pool tile of decommitted tiles a placed buffer uses: they stay mapped in
    /// their window until the buffer is gone. Memory committed there again is then the same for
    /// the window (what shaders write) and the buffer (what an ExecuteIndirect or a copy of the
    /// title reads); with a new tile in the window the buffer kept the old one, with old bytes
    kept: FxHashMap<usize, (u32, u32)>,
    /// tile addresses given a pool tile in `mapped` whose `UpdateTileMappings` has not been sent
    /// yet: mapped together (`flush_pending`, one call per window) before the next title submit,
    /// before UCL's own GPU work on the windows, or past `PENDING_MAX`. (A retail title starting
    /// on a Series S profile maps 4.3 GB of physical pages in small pieces: one mapping call
    /// each, ~0.4 ms, held its loading thread ~25 s and its stall watchdog ended it.)
    pending: Vec<usize>,
    /// placed buffers → the tiles they use (address, pool tile)
    buffers: FxHashMap<usize, Vec<(usize, (u32, u32))>>,
    /// unmapped parked pool tiles awaiting `self.queue` and in-flight title queues before they
    /// cool (`cooling`)
    quarantined: VecDeque<RetiredTiles>,
    /// per-title-queue fences used to mark in-flight GPU work (`note_queue`, `quarantine_tiles_for`);
    /// raw keys are removed only by exact-generation queue retirement (`forget_queue`) before that
    /// queue's address can be reused
    queue_fences: FxHashMap<usize, (ID3D12Fence, u64)>,
    /// reused tiles / decommitted partial pages to clear: (address, bytes)
    to_zero: BTreeSet<(usize, usize)>,
    /// ring-buffered upload staging heap (`STAGING` bytes, persistently mapped)
    staging: Option<(ID3D12Resource, *mut u8)>,
    /// monotonic ring-buffer write/submitted/retired byte cursors
    ring_write: u64,
    ring_submitted: u64,
    ring_free: u64,
    /// submitted ring chunks awaiting GPU completion: `(fence_val, ring_end_pos)`
    inflight: VecDeque<(u64, u64)>,
    /// false after ExecuteCommandLists succeeded but its ordering Signal failed: no upload
    /// allocator or staging byte may be reused because completion can no longer be proved.
    uploads_ordered: bool,
    /// dedicated 1 MiB pre-zeroed buffer for tile/hole clears (zero staging bandwidth)
    zero_buf: Option<ID3D12Resource>,
    /// Tier-1 shared contiguous pre-zeroed `DEFAULT` buffer heap (`(heap, tile_count)`, up to
    /// 2 MiB = 32 tiles) used with contiguous `D3D12_TILE_RANGE_FLAG_NONE` chunks when unmapping
    /// or demoting tiles on devices where `NULL` tile mappings do not read zeros. Using contiguous
    /// runs instead of `REUSE_SINGLE_TILE` lets vkd3d-proton and the kernel coalesce unmapped runs
    /// into one VM map entry per 2 MiB instead of one per 64 KiB tile.
    zero_heap: Option<(ID3D12Heap, u32)>,
    /// Number of currently live `LAZY` entries created by `demote_texture_tiles_for`.
    demoted_lazy: usize,
    /// ring of async upload command allocators + lists
    slots: Vec<UploadSlot>,
    next_slot: usize,
    /// dedicated readback staging buffer + command allocator / list
    readback: Option<(ID3D12Resource, *mut u8)>,
    rb_alloc: ID3D12CommandAllocator,
    rb_list: ID3D12GraphicsCommandList,
    rb_last_fence: u64,
    /// the fence value each title queue last waited for
    waited: FxHashMap<usize, u64>,
    /// last `link_epoch` observed by each title queue at preparation (standalone tests)
    #[cfg(test)]
    waited_link_epoch: FxHashMap<usize, u64>,
    /// `mapped` as runs of neighbouring tiles (start -> end), kept with it: sorted out of all of
    /// them again (a retail title has 150,000) for each look behind a commit
    runs: BTreeMap<usize, usize>,
    /// reusable buffer for dirty runs in `before_execute` (avoids per-submit heap alloc)
    scratch_runs: Vec<(usize, usize)>,
    /// reusable scratch buffers for `upload_dirty` / `scatter_small` (avoids per-submit heap allocs)
    upload_scratch: UploadScratch,
    /// `UCL_LOOK_STATS=2`: the title's pages UCL wrote itself since the last look (copies back
    /// landed, immediates stored; `OWN_PAGES_MAX` at most), for `write_watch_stats::own_writes`
    own_pages: Vec<usize>,
    /// CPU tile → the window tiles over it (tiles of a GPU view, `map_mirror`), with video memory
    /// or not: what the CPU writes there goes to each of them. Several can show one CPU tile
    mirrors: FxHashMap<usize, Vec<usize>>,
    /// window tile → the CPU tile under it, for each tile in `mirrors`
    mirror_src: FxHashMap<usize, usize>,
    /// monotonic counter bumped whenever a GPU-view tile's CPU-source link changes (`link_mirror`,
    /// `unlink_kept`), paired with `mirror_link_epoch` to reject immediates after a relink
    link_epoch: u64,
    /// `link_epoch` value at the last link change of each currently linked window tile
    mirror_link_epoch: FxHashMap<usize, u64>,
    /// the CPU tiles of `mirrors` as runs (start -> end): where a CPU write has to reach the GPU
    /// too (`mapped_ranges`). Tiles over a CPU view are never in `runs`: their own addresses are
    /// not the CPU's
    src_runs: BTreeMap<usize, usize>,
    /// `src_runs` for the threads that decommit the title's CPU memory, and their decommits under
    /// way (`SOURCES`; a test's state has one of its own)
    sources: &'static Mutex<Sources>,
    /// window tiles given video memory over their CPU view since the last submit: all of their
    /// committed pages go up with it (the CPU wrote them before the tile was there, and those
    /// writes were taken by a look before)
    fill: Vec<usize>,
    /// window tiles asked for (`map_mirror`) and not handled yet
    asks: Vec<usize>,
    /// window tiles whose GPU-view page changed (`remapped`), linked again at the next submit
    remaps: Vec<usize>,
    /// window tiles linked over their CPU tiles (`mirror_src`) that wait for their video memory
    /// and fill, oldest first (`fill_later`)
    later: VecDeque<(usize, usize)>,
    /// committed pages filled at a submit at most, for tiles given video memory there
    /// (`UCL_MIRROR_FILL_MB`): the rest wait for the next
    fill_pages: usize,
    /// tiles over a CPU view with video memory now, and the most there may be (`UCL_MIRROR_MB`)
    mirrored: usize,
    mirror_cap: usize,
    /// LRU eviction cap for GPU-view mirror tiles (`UCL_VIEW_MIRROR_CAP_MB`, in tiles; `0` = off).
    /// Unlike `mirror_cap` (hard refusal ceiling), exceeding `view_mirror_cap` evicts cold
    /// unpinned/GPU-idle LRU mirror tiles down to ~87.5% of the cap via normal `parked` quarantine.
    view_mirror_cap: usize,
    /// tiles over a CPU view left without video memory for `mirror_cap`, or as none was to be had:
    /// given it once there is room (`retry_refused`), or once their CPU view is written
    refused: FxHashSet<usize>,
    /// when a tile over a CPU view last found no video memory (`take_tile`): for a moment the
    /// others do not try to make a heap again (each tried, and logged it), and the refused ones
    /// wait
    no_memory: Option<std::time::Instant>,
    /// pool tiles kept for what the GPU writes single values into (`imm_tile`), with parts only
    imm_reserve: Vec<(u32, u32)>,
    /// The tiles that the submit under way has the GPU write single values into (`owed_uses`).
    imm_due: Vec<usize>,
    /// tiles listed with no video memory (`LAZY`) whose CPU bytes found none at an upload
    /// (`upload_dirty`): all that is committed there goes up at a submit once there is some
    starved: Vec<usize>,
    counts: MirrorCounts,
    diag: ViewDiag,
    /// `UCL_VIEW_POISON`: the tile the windows' tiles without video memory show (`poison_windows`)
    poison: Option<Poison>,
    /// Dirty CPU pages whose write-watch bits were reset before an upload failed.
    retry_pages: Vec<usize>,
    /// Wine/fake page-view lifecycle state (`None` when page views are off).
    page_views: Option<PageViews>,
    /// View windows mapped in parts (`UCL_VIEW_PARTS`; None: every window is mapped as a whole).
    parts: Option<Arc<super::view_parts::ViewParts>>,
    /// Test-only record of `(gpu_va, is_unmap)` mappings queued by `map_tiles` / `unmap_tiles`
    /// since the last `signal()`, forwarded to `ViewMaker::mapping_queued`.
    #[cfg(test)]
    sent_tiles: std::cell::RefCell<Vec<(u64, bool)>>,
    /// `UCL_DRIVER_REMOVAL_DUMP`: the tile mappings sent since the last upload submit, for the
    /// submit ring (a cell: `map_tiles` and `unmap_tiles` take `&self`; untouched when off)
    ring_remaps: std::cell::RefCell<super::sparse_submit_ring::Remaps>,
}

/// The one 64 KiB of video memory the tiles of the windows without video memory of their own are
/// mapped to (`D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE`), a buffer placed over it, and the
/// pattern's upload copy it is filled from again (`refresh_poison`: what a shader wrote there
/// lands in the one tile).
struct Poison {
    heap: ID3D12Heap,
    buf: ID3D12Resource,
    src: ID3D12Resource,
    at: std::time::Instant,
}

impl Drop for State {
    fn drop(&mut self) {
        #[cfg(test)]
        tests::finish_queues(self);
        super::submit_markers::forget_list(self.rb_list.as_raw());
        if !self.event.is_invalid() {
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }
}

// D3D12 objects are free-threaded; staging pointers and event handle are only used under STATE lock
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static NEXT_STATE_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Serialize mutation of upload slots, staging cursors and retry journals. Fence waits release this
/// gate while a shared generation lifetime keeps their exact native backing. Lock order is
/// `WAIT_GATES` → `UPLOAD_STATE_LIFETIME` (shared) → `UPLOAD_GATE` → `STATE`;
/// initialization takes `PLACEMENT` then the lifetime lock exclusively before `UPLOAD_GATE`.
static UPLOAD_GATE: Mutex<()> = Mutex::new(());

/// A waiter keeps its exact `State` generation and all of that generation's native backing alive
/// while `UPLOAD_GATE` is released. Other uploaders take shared ownership and can cross the wait;
/// setup takes exclusive ownership before `UPLOAD_GATE` and cannot replace `STATE` meanwhile.
static UPLOAD_STATE_LIFETIME: std::sync::RwLock<()> = std::sync::RwLock::new(());

type UploadGuard = std::sync::MutexGuard<'static, ()>;

#[derive(Clone, Copy, Default)]
struct UploadGateTimes {
    wait_us: u64,
    hold_us: u64,
    released_us: u64,
}

struct UploadGateTiming {
    enabled: bool,
    held_since: Option<std::time::Instant>,
    times: UploadGateTimes,
}

impl UploadGateTiming {
    fn acquire(enabled: bool) -> (Option<UploadGuard>, Self) {
        let waiting = enabled.then(std::time::Instant::now);
        let guard = UPLOAD_GATE.lock().unwrap();
        let acquired = enabled.then(std::time::Instant::now);
        let wait_us = waiting.zip(acquired).map_or(0, |(waiting, acquired)| acquired.duration_since(waiting).as_micros() as u64);
        (Some(guard), Self { enabled, held_since: acquired, times: UploadGateTimes { wait_us, ..Default::default() } })
    }

    fn with_released<T>(&mut self, guard: &mut Option<UploadGuard>, wait: impl FnOnce() -> T) -> T {
        let released = self.enabled.then(std::time::Instant::now);
        if let (Some(held_since), Some(released)) = (self.held_since.take(), released) {
            self.times.hold_us = self.times.hold_us.wrapping_add(released.duration_since(held_since).as_micros() as u64);
        }
        drop(guard.take());
        let result = wait();
        *guard = Some(UPLOAD_GATE.lock().unwrap());
        let acquired = self.enabled.then(std::time::Instant::now);
        if let (Some(released), Some(acquired)) = (released, acquired) {
            self.times.released_us = self.times.released_us.wrapping_add(acquired.duration_since(released).as_micros() as u64);
        }
        self.held_since = acquired;
        result
    }

    fn release(&mut self, guard: &mut Option<UploadGuard>) {
        if let Some(held_since) = self.held_since.take() {
            self.times.hold_us = self.times.hold_us.wrapping_add(held_since.elapsed().as_micros() as u64);
        }
        drop(guard.take());
    }

    fn finish(mut self) -> UploadGateTimes {
        if let Some(held_since) = self.held_since.take() {
            self.times.hold_us = self.times.hold_us.wrapping_add(held_since.elapsed().as_micros() as u64);
        }
        self.times
    }
}

/// A placement may release `STATE` while the driver creates its reserved resource. Keep sparse
/// state replacement and another placement from crossing that exact-state transaction.
static PLACEMENT: Mutex<()> = Mutex::new(());

/// Serializes sparse preparation through wait enqueue for one title queue. Without this, a
/// concurrent submission could observe a reserved `waited` value and execute before the thread
/// which reserved it has called the native queue `Wait`.
static WAIT_GATES: Mutex<FxHashMap<usize, Arc<Mutex<()>>>> = Mutex::new(FxHashMap::with_hasher(BuildHasherDefault::new()));

/// Last sparse-fence value whose native `Wait` actually went into each title queue, paired with
/// `State::generation` and `State::link_epoch`: `queue raw -> (generation, value, link_epoch)`.
/// Updated inside `queue_submit::with` together with `native_queue_wait` (or on its own when no
/// GPU `Wait` was needed but `link_epoch` advanced), read before locking `STATE` in
/// `readback_after_execute_with`, and cleared on queue retirement in `forget_queue`.
static RAN_BEHIND: Mutex<FxHashMap<usize, (u64, u64, u64)>> = Mutex::new(FxHashMap::with_hasher(BuildHasherDefault::new()));

fn record_ran_behind(queue: usize, generation: u64, value: u64, link_epoch: u64) {
    let mut map = RAN_BEHIND.lock().unwrap();
    map.entry(queue)
        .and_modify(|entry| {
            if entry.0 == generation {
                entry.1 = entry.1.max(value);
                entry.2 = entry.2.max(link_epoch);
            } else {
                *entry = (generation, value, link_epoch);
            }
        })
        .or_insert((generation, value, link_epoch));
}

fn record_ran_link_epoch(queue: usize, generation: u64, link_epoch: u64) {
    let mut map = RAN_BEHIND.lock().unwrap();
    map.entry(queue)
        .and_modify(|entry| {
            if entry.0 == generation {
                entry.2 = entry.2.max(link_epoch);
            } else {
                *entry = (generation, 0, link_epoch);
            }
        })
        .or_insert((generation, 0, link_epoch));
}

fn ran_behind_for(queue: usize) -> Option<(u64, u64, u64)> {
    RAN_BEHIND.lock().unwrap().get(&queue).copied()
}

/// The state's queue again, outside `STATE` (`queue`). `STATE` is held around D3D12 calls (an
/// upload's allocator `Reset` in `begin_slot`), and `late_release` asks for the queue from a
/// resource's last `Release`, which D3D12 can make inside a call of its own on another thread
/// (a list's `Reset`, with `UCL_DRED=1` on every start): the two then waited for each other.
static QUEUE: Mutex<Option<ID3D12CommandQueue>> = Mutex::new(None);

/// The active state's async readback queue, reachable without locking `STATE` (`settle_readbacks*`,
/// `start_readback_thread`). Only locked briefly to clone the `Arc` (never nested with other locks).
static READBACKS: Mutex<Option<Arc<SharedReadbacks>>> = Mutex::new(None);

fn readbacks_arc() -> Option<Arc<SharedReadbacks>> {
    READBACKS.lock().unwrap().clone()
}

fn remove_queue_fence<F>(fences: &mut FxHashMap<usize, (F, u64)>, raw: usize) -> Option<(F, u64)> {
    fences.remove(&raw)
}

/// Remove raw queue-address state before a retired queue's final owner is released. Retired tile
/// batches own fence clones independently; the cached fence drops after unlocking.
pub(super) fn forget_queue(id: super::present::QueueId) {
    let (gone, rb_submit) = {
        let mut state = STATE.lock().unwrap();
        let _held = holding(Holder::Other);
        match state.as_mut() {
            Some(state) => {
                state.waited.remove(&id.raw());
                #[cfg(test)]
                state.waited_link_epoch.remove(&id.raw());
                (remove_queue_fence(&mut state.queue_fences, id.raw()), Some(Arc::clone(&state.rb_submit)))
            }
            None => (None, None),
        }
    };
    // (the copy-back fences of the queue: `RbSubmit` never nests with `STATE`; a copy back still
    // in flight keeps its own clones of them)
    let rb_gone = rb_submit.and_then(|sub| sub.lock().unwrap().rb_queue_fences.remove(&id.raw()));
    let gate = WAIT_GATES.lock().unwrap().remove(&id.raw());
    RAN_BEHIND.lock().unwrap().remove(&id.raw());
    drop(gone);
    drop(rb_gone);
    drop(gate);
}

/// generation counter incremented whenever the set of mapped tiles changes (for watch_ranges cache)
static MAPPED_GEN: AtomicU64 = AtomicU64::new(0);

/// Generation counter of `mapped_ranges()` (changes only when tiles are mapped or unmapped).
pub fn mapped_gen() -> u64 {
    MAPPED_GEN.load(Ordering::Acquire)
}

fn buffer_desc(bytes: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

#[cfg(test)]
pub(super) unsafe fn create_sparse_queues_for_test(dev: &ID3D12Device) -> bool {
    new_state(dev, Vec::new()).is_ok()
}

unsafe fn new_state(dev: &ID3D12Device, windows: Vec<(usize, ID3D12Resource)>) -> windows::core::Result<State> {
    if lazy_asked() && !null_tiles_read_zero(dev) && !LAZY_REFUSED.swap(true, Ordering::Relaxed) {
        crate::xlog_warn!("sparse windows: UCL_SPARSE_LAZY=1 is left out - on this device a tile with no video memory does not read zeros (tiled resources tier under 2)");
    }
    let queue: ID3D12CommandQueue = super::title_textures::own_work(|| dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()))?;
    let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
    let rb_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
    let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None)?;
    let rbq = match (|| -> windows::core::Result<(ID3D12CommandQueue, ID3D12Fence)> {
        let q: ID3D12CommandQueue = super::title_textures::own_work(|| dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()))?;
        let _ = q.SetName(windows::core::w!("ucl sparse readback queue"));
        Ok((q, dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)?))
    })() {
        Ok(pair) => Some(pair),
        Err(e) => {
            crate::xlog_warn!("sparse: async readback queue creation failed ({e}) – falling back to synchronous readbacks");
            None
        }
    };
    let mut slots = Vec::with_capacity(UPLOAD_SLOTS);
    for _ in 0..UPLOAD_SLOTS {
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
        list.Close()?;
        let _ = list.SetName(windows::core::w!("ucl sparse upload list"));
        let _ = alloc.SetName(windows::core::w!("ucl sparse upload allocator"));
        slots.push(UploadSlot { alloc, list, fence_val: 0, tally: Default::default() });
    }
    let rb_alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    let rb_list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &rb_alloc, None)?;
    rb_list.Close()?;
    let _ = rb_list.SetName(windows::core::w!("ucl sparse readback list"));
    let _ = rb_alloc.SetName(windows::core::w!("ucl sparse readback allocator"));
    let _ = queue.SetName(windows::core::w!("ucl sparse queue"));
    let readbacks = Arc::new(SharedReadbacks::new(rb_fence.clone(), rbq.as_ref().map(|(_, f)| f.clone())));
    let rb_submit = Arc::new(Mutex::new(RbSubmit::new(dev.clone())));
    let generation = NEXT_STATE_GENERATION.fetch_add(1, Ordering::Relaxed);
    let fence_allocation = fence.as_raw() as usize as u64;
    let coordination = SparseCoordination::new(generation, fence_allocation)
        .expect("valid sparse state generation and fence identity");
    let u_opt = crate::gpu::uma::get();
    let window_sizes: Vec<usize> = windows
        .iter()
        .map(|&(base, _)| {
            u_opt
                .and_then(|u| u.window_of(base).map(|k| u.buffer_size(k)))
                .unwrap_or(crate::gpu::uma::WINDOW)
        })
        .collect();
    Ok(State {
        generation,
        mapping_epoch: 0,
        coordination,
        dev: dev.clone(),
        queue,
        fence,
        value: 0,
        event,
        rb_fence,
        rb_value: 0,
        rbq,
        rbq_value: 0,
        readbacks,
        rb_submit,
        windows,
        window_sizes,
        pools: Vec::new(),
        pending_priority_heaps: Vec::new(),
        free: FreePools::new(),
        cooling: VecDeque::new(),
        retired: Vec::new(),
        retire_tried: std::time::Instant::now(),
        mapped: FxHashMap::default(),
        pinned: FxHashMap::default(),
        pinned_at: FxHashMap::default(),
        aliased_tiles: FxHashMap::default(),
        phys_home_tile: FxHashMap::default(),
        tile_phys_home: FxHashMap::default(),
        parked: FxHashMap::default(),
        kept: FxHashMap::default(),
        pending: Vec::new(),
        buffers: FxHashMap::default(),
        quarantined: VecDeque::new(),
        queue_fences: FxHashMap::default(),
        to_zero: BTreeSet::new(),
        staging: None,
        ring_write: 0,
        ring_submitted: 0,
        ring_free: 0,
        inflight: VecDeque::new(),
        uploads_ordered: true,
        zero_buf: None,
        zero_heap: None,
        demoted_lazy: 0,
        slots,
        next_slot: 0,
        readback: None,
        rb_alloc,
        rb_list,
        rb_last_fence: 0,
        waited: FxHashMap::default(),
        #[cfg(test)]
        waited_link_epoch: FxHashMap::default(),
        runs: BTreeMap::new(),
        scratch_runs: Vec::new(),
        upload_scratch: UploadScratch::default(),
        own_pages: Vec::new(),
        mirrors: FxHashMap::default(),
        mirror_src: FxHashMap::default(),
        link_epoch: 0,
        mirror_link_epoch: FxHashMap::default(),
        src_runs: BTreeMap::new(),
        sources: &SOURCES,
        fill: Vec::new(),
        asks: Vec::new(),
        remaps: Vec::new(),
        later: VecDeque::new(),
        fill_pages: fill_pages(),
        mirrored: 0,
        mirror_cap: mirror_cap(),
        view_mirror_cap: {
            let cap = view_mirror_cap_for(dev);
            if cap > 0 {
                let target = view_mirror_evict_target(cap);
                crate::xlog_info!(
                    "sparse: GPU view mirror cap {} MiB ({cap} tiles; LRU evict target {} MiB)",
                    (cap * TILE) >> 20,
                    (target * TILE) >> 20,
                );
            }
            cap
        },
        refused: FxHashSet::default(),
        no_memory: None,
        imm_reserve: Vec::new(),
        imm_due: Vec::new(),
        starved: Vec::new(),
        counts: MirrorCounts::default(),
        diag: ViewDiag { keep: view_switches().keep, stats: view_switches().stats, ..Default::default() },
        poison: None,
        retry_pages: Vec::new(),
        page_views: None,
        parts: super::view_parts::global().cloned(),
        #[cfg(test)]
        sent_tiles: std::cell::RefCell::new(Vec::new()),
        ring_remaps: Default::default(),
    })
}

/// pool heap number of the tiles of a shadowed window: they are the window's own buffer, not
/// pool tiles (never mapped, freed or pinned)
const SHADOW_POOL: u32 = u32::MAX;

/// A committed window the GPU could not open as a heap (`real::open_uma`): `buf` in video
/// memory stands for `[base, base + size)` and is kept in step like the tiles of a sparse
/// window -- the CPU's writes (write-watch, changed 64-byte chunks) go to it before each
/// ExecuteCommandLists, GPU writes come back on Map and after the lists' memory operations.
/// All of it counts as mapped from the start: the window is committed. False: no queue for
/// the copies (the buffer then never sees the CPU's writes).
pub unsafe fn shadow_window(dev: &ID3D12Device, base: usize, size: usize, buf: &ID3D12Resource) -> bool {
    let mut g = STATE.lock().unwrap();
    let _held = holding(Holder::Other);
    if g.is_none() {
        // no sparse window was made (`init`): the copies still need the queue and the lists
        match new_state(dev, Vec::new()) {
            Ok(s) => *g = Some(s),
            Err(e) => {
                crate::xlog_warn!("shadowed window at {base:#x}: {e}");
                return false;
            }
        }
    }
    let Some(s) = g.as_mut() else { return false };
    s.windows.push((base, buf.clone()));
    s.window_sizes.push(size);
    for (i, t) in (base..base + size).step_by(TILE).enumerate() {
        s.mapped.insert(t, TileEntry::with_holes((SHADOW_POOL, i as u32), 0));
    }
    early_add(&mut s.runs, base, base + size.next_multiple_of(TILE));
    MAPPED_GEN.fetch_add(1, Ordering::Release);
    true
}

/// Serializes on-demand creation of deferred sparse/view window buffers so concurrent threads
/// never create two reserved resources for the same window index.
static WINDOW_CREATE: Mutex<()> = Mutex::new(());
/// Bitmask of window indices (`0..MAX_HEAP_WINDOWS`) whose on-demand `CreateReservedResource`
/// failed on the current device, cleared by `init`.
static WINDOW_FAILED: AtomicU32 = AtomicU32::new(0);
/// `create_window_resource`: the kernel had no memory for the window's first part. It may have
/// some later, so this alone does not close the window for good (`HRESULT_FROM_WIN32(ERROR_RETRY)`).
const NO_MEMORY_NOW: windows::core::HRESULT = windows::core::HRESULT(0x8007_04D5_u32 as i32);

/// Whether `UCL_VIEW_KEEP` or `UCL_VIEW_POISON` is set (`view_parts::global`).
pub(super) fn view_keep_or_poison() -> bool {
    let sw = view_switches();
    sw.keep || sw.poison.is_some()
}

fn parse_lazy_windows(env: Option<&str>, under_wine: bool) -> bool {
    match env.map(str::trim) {
        Some("0") | Some("false") | Some("off") => false,
        Some("1") | Some("true") | Some("on") => true,
        _ => under_wine,
    }
}

/// Whether upper sparse windows (`k > 0`) and GPU-view windows are created lazily on first use
/// instead of eagerly during `init`. Defaults to on under Wine (on PS5 RADV each 4 GiB sparse
/// buffer creates 2048 non-coalescable 2 MiB `sceKernelMapDirectMemory` zero-block mappings, so
/// creating 9 × 4 GiB eagerly overflows the kernel's direct-memory map limit before the title loads).
pub(super) fn lazy_windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_lazy_windows(std::env::var("UCL_SPARSE_LAZY_WINDOWS").ok().as_deref(), crate::util::under_wine()))
}

/// True when window `k` is a sparse/view window deferred until first use. Window 0 is always eager.
pub(super) fn is_lazy_window(u: &crate::gpu::uma::Uma, k: usize) -> bool {
    is_lazy_window_with(u, k, lazy_windows())
}

fn is_lazy_window_with(u: &crate::gpu::uma::Uma, k: usize, lazy: bool) -> bool {
    lazy && (u.is_view_window(k) || (k > 0 && u.is_sparse_window(k)))
}

fn managed_window_mask_for_range(u: &crate::gpu::uma::Uma, a: usize, n: usize) -> u32 {
    if n == 0 {
        return 0;
    }
    let end = a.saturating_add(n);
    let mut mask = 0u32;
    for k in 0..u.shader_windows().min(crate::gpu::uma::MAX_HEAP_WINDOWS) {
        if !u.is_sparse_window(k) && !u.is_view_window(k) {
            continue;
        }
        let base = u.window(k).0;
        let size = u.buffer_size(k);
        if a < base.saturating_add(size) && end > base {
            mask |= 1u32 << k;
        }
    }
    mask
}

unsafe fn create_window_resource(dev: &ID3D12Device, u: &crate::gpu::uma::Uma, k: usize) -> windows::core::Result<ID3D12Resource> {
    let guarded = crate::gpu::recomp::pso::mem_windows() & crate::gpu::recomp::PART_GUARD != 0;
    create_window_resource_in(dev, u, k, super::view_parts::global().map(|p| &**p), guarded)
}

/// `create_window_resource` with a view window mapped in parts by `parts`.
unsafe fn create_window_resource_in(
    dev: &ID3D12Device,
    u: &crate::gpu::uma::Uma,
    k: usize,
    parts: Option<&super::view_parts::ViewParts>,
    guarded: bool,
) -> windows::core::Result<ID3D12Resource> {
    let size = u.buffer_size(k);
    let mut r: Option<ID3D12Resource> = None;
    // Create the internal window buffer inside `own_work` so an already-adopted device's
    // `CreateReservedResource` hook never adopts it or registers its ~4 GiB native VA in
    // `PC_BUFFER_VAS` (matching eager windows created before device adoption).
    super::title_textures::own_work(|| {
        dev.CreateReservedResource(&buffer_desc(size as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut r)
    })?;
    let r = r.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_OUTOFMEMORY))?;
    // (a name for what a device removal reports about an address, `real::log_device_removed`)
    let _ = r.SetName(&windows::core::HSTRING::from(format!("ucl memory window {k}{}", if u.is_view_window(k) { " (GPU views)" } else { "" })));
    if let Some(parts) = parts.filter(|_| u.is_view_window(k)) {
        // (nobody else has seen the buffer yet, and `r` keeps it alive meanwhile)
        if parts.take(k, u.window(k).0, size, &r, guarded) == super::view_parts::Taken::Unusable {
            return Err(windows::Win32::Foundation::E_FAIL.into());
        }
        // (its first part before anyone sees it: a guarded access anywhere in the window may read
        // there)
        if let Err(lasting) = parts.open_first(k, u.window(k).0) {
            parts.give_back(k, &r);
            return Err(if lasting { windows::Win32::Foundation::E_FAIL } else { NO_MEMORY_NOW }.into());
        }
    }
    Ok(r)
}

#[cfg(test)]
pub(super) unsafe fn create_window_resource_for_test(
    dev: &ID3D12Device,
    u: &crate::gpu::uma::Uma,
    k: usize,
) -> windows::core::Result<ID3D12Resource> {
    create_window_resource(dev, u, k)
}

/// Create an internal sparse-subsystem committed buffer (`UPLOAD` or `READBACK`) inside
/// `own_work` so an already-adopted device's `CreateCommittedResource` hook never adopts it or
/// registers its native GPU VA in `PC_BUFFER_VAS`.
unsafe fn create_internal_committed_buffer(
    dev: &ID3D12Device,
    heap_type: D3D12_HEAP_TYPE,
    bytes: u64,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut r: Option<ID3D12Resource> = None;
    let mut d = buffer_desc(bytes);
    d.Flags = D3D12_RESOURCE_FLAG_NONE;
    super::title_textures::own_work(|| {
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &d,
            state,
            None,
            &mut r,
        )
    })?;
    r.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_OUTOFMEMORY))
}

#[cfg(test)]
pub(super) unsafe fn create_internal_committed_buffer_for_test(
    dev: &ID3D12Device,
    heap_type: D3D12_HEAP_TYPE,
    bytes: u64,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    create_internal_committed_buffer(dev, heap_type, bytes, state)
}

/// Exercise every sparse-internal buffer allocation site (`poison_windows`, `staging_ptr`,
/// `ensure_zero_buf`, `readback_buf`, and `take_or_alloc_rb_job`) on an already-adopted device and
/// verify that none of the internal resources are adopted or entered into `PC_BUFFER_VAS`.
#[cfg(test)]
pub(super) unsafe fn exercise_internal_buffers_on_adopted_device_for_test(dev: &ID3D12Device) {
    assert_eq!(super::real::pc_buffer_va_count_for_test(), 0, "PC_BUFFER_VAS must start empty");
    let mut state = new_state(dev, Vec::new()).expect("sparse State on adopted device");
    assert_eq!(super::real::pc_buffer_va_count_for_test(), 0, "new_state must not populate PC_BUFFER_VAS");

    state.poison_windows(0xDEAD_BEEF);
    let poison = state.poison.as_ref().expect("poison_windows must allocate poison tile on WARP");
    assert!(!super::real::is_adopted(poison.buf.as_raw()), "poison placed buffer must not be adopted");
    assert!(!super::real::is_adopted(poison.src.as_raw()), "poison upload buffer must not be adopted");
    assert_eq!(
        super::real::live_pc_buffer_room(poison.buf.GetGPUVirtualAddress(), 1),
        None,
        "poison placed buffer must not enter PC_BUFFER_VAS"
    );
    assert_eq!(
        super::real::live_pc_buffer_room(poison.src.GetGPUVirtualAddress(), 1),
        None,
        "poison upload buffer must not enter PC_BUFFER_VAS"
    );
    assert_eq!(super::real::pc_buffer_va_count_for_test(), 0, "poison_windows must leave PC_BUFFER_VAS empty");

    assert!(state.staging_ptr().is_some(), "staging_ptr must allocate upload ring on WARP");
    let staging_res = &state.staging.as_ref().unwrap().0;
    assert!(!super::real::is_adopted(staging_res.as_raw()), "staging ring must not be adopted");
    assert_eq!(super::real::live_pc_buffer_room(staging_res.GetGPUVirtualAddress(), 1), None);
    assert_eq!(super::real::pc_buffer_va_count_for_test(), 0, "staging_ptr must leave PC_BUFFER_VAS empty");

    assert!(state.ensure_zero_buf(), "ensure_zero_buf must allocate zero upload buffer on WARP");
    let zero_res = state.zero_buf.as_ref().unwrap();
    assert!(!super::real::is_adopted(zero_res.as_raw()), "zero upload buffer must not be adopted");
    assert_eq!(super::real::live_pc_buffer_room(zero_res.GetGPUVirtualAddress(), 1), None);
    assert_eq!(super::real::pc_buffer_va_count_for_test(), 0, "ensure_zero_buf must leave PC_BUFFER_VAS empty");

    let (rb_res, _) = state.readback_buf().expect("readback_buf must allocate readback buffer on WARP");
    assert!(!super::real::is_adopted(rb_res.as_raw()), "readback buffer must not be adopted");
    assert_eq!(super::real::live_pc_buffer_room(rb_res.GetGPUVirtualAddress(), 1), None);
    assert_eq!(super::real::pc_buffer_va_count_for_test(), 0, "readback_buf must leave PC_BUFFER_VAS empty");
    drop(rb_res);

    let job = take_or_alloc_rb_job(&state.dev, &state.readbacks, 64 << 10, D3D12_COMMAND_LIST_TYPE_DIRECT)
        .expect("take_or_alloc_rb_job must allocate readback job buffer on WARP");
    assert!(!super::real::is_adopted(job.buf.as_raw()), "readback job buffer must not be adopted");
    assert_eq!(super::real::live_pc_buffer_room(job.buf.GetGPUVirtualAddress(), 1), None);
    assert_eq!(super::real::pc_buffer_va_count_for_test(), 0, "take_or_alloc_rb_job must leave PC_BUFFER_VAS empty");
    drop(job);
    drop(state);
    assert_eq!(super::real::pc_buffer_va_count_for_test(), 0);
}

/// Ensure sparse/view window `k` has a live D3D12 reserved buffer in `State::windows`, `UMA_BUFFER`,
/// and the shared descriptor heap. Fast path when already materialized is a single atomic load.
/// Must not be called while holding `STATE`.
pub(super) unsafe fn ensure_window(k: usize) -> bool {
    if k >= crate::gpu::uma::MAX_HEAP_WINDOWS {
        return false;
    }
    if super::real::uma_window_va(k).is_some() {
        return true;
    }
    let bit = 1u32 << k;
    if (WINDOW_FAILED.load(Ordering::Acquire) & bit) != 0 {
        return false;
    }
    let Some(u) = crate::gpu::uma::get() else { return false };
    if !u.is_sparse_window(k) && !u.is_view_window(k) {
        return false;
    }
    let base = u.window(k).0;
    let size = u.buffer_size(k);
    let _guard = WINDOW_CREATE.lock().unwrap();
    if super::real::uma_window_va(k).is_some() {
        return true;
    }
    if (WINDOW_FAILED.load(Ordering::Acquire) & bit) != 0 {
        return false;
    }
    let dev = {
        let g = lock_state();
        let _held = holding(Holder::Other);
        let Some(s) = g.as_ref() else { return false };
        if s.window_index(base).is_some() {
            return true;
        }
        s.dev.clone()
    };
    let r = match create_window_resource(&dev, u, k) {
        Ok(r) => r,
        Err(e) => {
            if e.code() != NO_MEMORY_NOW {
                WINDOW_FAILED.fetch_or(bit, Ordering::AcqRel);
            }
            crate::xlog_warn!("sparse window {k} (on demand): CreateReservedResource: {e}");
            return false;
        }
    };
    let installed = {
        let mut g = lock_state();
        let _held = holding(Holder::Other);
        match g.as_mut() {
            Some(s) if s.dev.as_raw() == dev.as_raw() => {
                if s.window_index(base).is_some() {
                    give_window_back(k, &r);
                    return true;
                }
                if s.poison.is_some() {
                    let tiles = size.div_ceil(TILE) as u32;
                    s.poison_all(&r, tiles);
                    s.refresh_poison();
                }
                s.windows.push((base, r.clone()));
                s.window_sizes.push(size);
                true
            }
            _ => false,
        }
    };
    if !installed {
        give_window_back(k, &r);
        return false;
    }
    let gpu_va = r.GetGPUVirtualAddress();
    let buf_raw = r.into_raw() as usize;
    super::console_heap::set_window_view(k, buf_raw, size);
    if !super::real::set_uma_window(k, buf_raw, gpu_va) {
        drop(ID3D12Resource::from_raw(buf_raw as *mut c_void));
    }
    crate::xlog_info!(
        "D3D12.X: materialized {} window {k} ({} MB) on demand at VA {gpu_va:#x}",
        if u.is_view_window(k) { "GPU-view" } else { "sparse" },
        size >> 20
    );
    true
}

unsafe fn materialize_window_mask(mut mask: u32) {
    while mask != 0 {
        let k = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let _ = ensure_window(k);
    }
}

unsafe fn ensure_windows_in_range(a: usize, n: usize) {
    if n == 0 || !lazy_windows() {
        return;
    }
    let Some(u) = crate::gpu::uma::get() else { return };
    let mut mask = managed_window_mask_for_range(u, a, n);
    let failed = WINDOW_FAILED.load(Ordering::Acquire);
    mask &= !failed;
    while mask != 0 {
        let k = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if super::real::uma_window_va(k).is_none() {
            let _ = ensure_window(k);
        }
    }
}

/// This thread's submits find no free tile until then.
#[cfg(test)]
pub(super) fn no_tiles_until(t: std::time::Instant) {
    tests::NO_TILES_UNTIL.with(|c| c.set(Some(t)));
}

#[cfg(test)]
pub(super) fn device_for_view_parts_test() -> ID3D12Device {
    unsafe { tests::test_device() }
}

/// The GPU is to use `[a, a + n)`: when that lies in view windows mapped in parts (`view_parts`),
/// their buffers are made and those parts mapped now. False: some could not be. Must not be
/// called while holding `STATE`.
pub(super) fn open_view_range(a: usize, n: usize) -> bool {
    let Some(parts) = super::view_parts::global() else { return true };
    let Some(u) = crate::gpu::uma::get() else { return false };
    unsafe { ensure_windows_in_range(a, n) };
    // (a window whose buffer could not be made is not known to `parts`)
    let there = |at: usize| {
        u.window_of(at).map(|k| {
            let (base, bytes) = u.window(k);
            (base, bytes, if super::real::uma_window_va(k).is_some() { u.buffer_size(k) } else { 0 })
        })
    };
    let ready = parts.ensure(a, n);
    super::view_parts::covered(a, n, there) && ready
}

/// `open_view_range` for one address the GPU gets with a length it goes by itself (a constant
/// buffer of the title's own PC shader): `[a, a + n)` has to lie in one window's buffer too, as
/// the next window's is somewhere else. Always true without `UCL_VIEW_PARTS`.
pub(super) fn open_view_buffer(a: usize, n: usize) -> bool {
    if super::view_parts::global().is_none() {
        return true;
    }
    let Some(u) = crate::gpu::uma::get() else { return false };
    super::view_parts::in_one_buffer(a, n, |at| u.window_of(at).map(|k| (u.window(k).0, u.buffer_size(k)))) && open_view_range(a, n)
}

/// The buffer of view window `k` that `create_window_resource` made is not used after all.
fn give_window_back(k: usize, r: &ID3D12Resource) {
    if let Some(parts) = super::view_parts::global() {
        parts.give_back(k, r);
    }
}

/// The sparse windows' buffers on `dev`: `(window_index, buffer_raw, gpu_va)` for each
/// sparse window in `gpu::uma` and each view window, made the same way (empty: no sparse
/// windows). Nothing of a view window is mapped here: its tiles get video memory when asked for.
pub unsafe fn init(dev: &ID3D12Device) -> Vec<(usize, usize, u64)> {
    let Some(u) = crate::gpu::uma::get() else { return Vec::new() };
    let lazy = lazy_windows();
    let early_mask = if lazy {
        let early = EARLY.lock().unwrap();
        early.iter().fold(0u32, |m, (&a, &b)| m | managed_window_mask_for_range(u, a, b.saturating_sub(a)))
    } else {
        0
    };
    let mut any_managed = false;
    let mut deferred_sparse = 0usize;
    let mut deferred_views = 0usize;
    let mut created: Vec<(usize, usize, ID3D12Resource)> = Vec::new();
    for k in 0..u.shader_windows() {
        if !u.is_sparse_window(k) && !u.is_view_window(k) {
            continue;
        }
        any_managed = true;
        if is_lazy_window_with(u, k, lazy) && (early_mask & (1u32 << k)) == 0 {
            if u.is_view_window(k) {
                deferred_views += 1;
            } else {
                deferred_sparse += 1;
            }
            continue;
        }
        let (base, _) = u.window(k);
        let r = match create_window_resource(dev, u, k) {
            Ok(r) => r,
            Err(e) => {
                crate::xlog_warn!("sparse window {k}: CreateReservedResource: {e}");
                // `created` drops here and releases every COM resource created so far.
                created.iter().for_each(|(k, _, r)| give_window_back(*k, r));
                return Vec::new();
            }
        };
        created.push((k, base, r));
    }
    if !any_managed {
        return Vec::new();
    }
    let windows: Vec<(usize, ID3D12Resource)> = created.iter().map(|(_, base, r)| (*base, r.clone())).collect();
    let made = new_state(dev, windows);
    match made {
        Ok(mut s) => {
            let views = created.iter().filter(|w| u.is_view_window(w.0)).count();
            if deferred_sparse + deferred_views > 0 {
                crate::xlog_info!(
                    "D3D12.X: {} sparse window(s) for the title's own memory and {views} for GPU views of it (tiled buffers on video memory; {deferred_sparse} sparse + {deferred_views} view window(s) deferred until first use)",
                    created.len() - views
                );
            } else {
                crate::xlog_info!("D3D12.X: {} sparse window(s) for the title's own memory and {views} for GPU views of it (tiled buffers on video memory)", created.len() - views);
            }
            let sw = view_switches();
            if let Some(pattern) = sw.poison {
                s.poison_windows(pattern);
            }
            if sw.stats {
                crate::xlog_info!(
                    "D3D12.X: GPU-view diagnostics: keep {}, poison {}, a line every 2 s",
                    if sw.keep { format!("on ({} tiles at most, UCL_MIRROR_MB)", s.mirror_cap) } else { "off".into() },
                    match (sw.poison, s.poison.is_some()) {
                        (Some(p), true) => format!("{p:#010x}"),
                        (Some(_), false) => "failed (zeros)".into(),
                        (None, _) => "off".into(),
                    }
                );
                start_view_stats();
            }
            s.try_enable_runtime_page_views(sw);
            let has_page_views = prepare_page_views_for_global(&mut s);
            // a state this replaces (the windows set up again) goes after the lock: the release of
            // its last buffers reaches `forget_buffer`, which takes the lock (#344)
            // (the queue first: `queue()` never answers with one older than the state's)
            let pending_prio = {
                let _placement = PLACEMENT.lock().unwrap();
                let _upload_lifetime = UPLOAD_STATE_LIFETIME.write().unwrap();
                let _uploads = UPLOAD_GATE.lock().unwrap();
                let old_queue = QUEUE.lock().unwrap().replace(s.queue.clone());
                let _old_rb = READBACKS.lock().unwrap().replace(Arc::clone(&s.readbacks));
                let mut state = STATE.lock().unwrap();
                let held = holding(Holder::Other);
                WINDOW_FAILED.store(0, Ordering::Release);
                let mut old = state.replace(s);
                let s = state.as_mut().unwrap();
                let pv_on = s.page_views.is_some();
                GLOBAL_HAS_PAGE_VIEWS.store(pv_on, Ordering::Release);
                PAGE_VIEWS_EVER.fetch_or(pv_on, Ordering::Release);
                IMM_NAMING.store(pv_on, Ordering::Release);
                for (a, b) in std::mem::take(&mut *EARLY.lock().unwrap()) {
                    super::title_textures::mark_hot(a, b - a);
                    s.commit_range(a, b - a);
                }
                for (a, b) in std::mem::take(&mut *EARLY_NOT_RW.lock().unwrap()) {
                    mark_protection(&mut s.mapped, a, b - a, false);
                }
                let pending_prio = s.take_pending_priority_heaps();
                drop(held);
                drop(state);
                if has_page_views {
                    global_view_coord().wake();
                }
                let _ = leak_views_on_replace(&mut old);
                if old.as_ref().is_some_and(|state| !state.uploads_ordered) {
                    // ExecuteCommandLists was accepted but no fence can prove when its allocator,
                    // staging source, or destination windows become unused. Keep that generation
                    // alive until process exit rather than release memory the GPU may still touch.
                    crate::xlog_warn!("sparse: retaining an unordered upload generation after its queue Signal failed");
                    std::mem::forget(old);
                } else {
                    drop(old);
                }
                drop(old_queue);
                pending_prio
            };
            apply_pending_priorities(pending_prio);
            created
                .into_iter()
                .map(|(k, _, r)| {
                    let va = r.GetGPUVirtualAddress();
                    (k, r.into_raw() as usize, va)
                })
                .collect()
        }
        Err(e) => {
            crate::xlog_warn!("sparse windows: {e}");
            created.iter().for_each(|(k, _, r)| give_window_back(*k, r));
            Vec::new()
        }
    }
}

impl State {
    /// Whether window tile `t` may have memory: always but in a window mapped in parts, whose
    /// part is mapped now if it was not. False: the kernel had no memory for it, ask again later.
    #[inline]
    fn tile_open(&self, t: usize) -> bool {
        self.parts.as_ref().is_none_or(|p| p.ensure(t, TILE))
    }

    #[inline]
    fn window_index(&self, a: usize) -> Option<usize> {
        self.windows.iter().enumerate().position(|(i, (b, _))| {
            let len = self.window_sizes.get(i).copied().unwrap_or(crate::gpu::uma::WINDOW);
            a >= *b && a < *b + len
        })
    }

    #[inline]
    pub(super) fn window_index_cached(&self, a: usize, last_wi: &mut Option<usize>) -> Option<usize> {
        if let Some(wi) = *last_wi {
            if let Some(&(b, _)) = self.windows.get(wi) {
                let len = self.window_sizes.get(wi).copied().unwrap_or(crate::gpu::uma::WINDOW);
                if a >= b && a < b + len {
                    return Some(wi);
                }
            }
        }
        let wi = self.window_index(a);
        *last_wi = wi;
        wi
    }

    /// Bitmask of deferred sparse/view windows referenced by this submit's pending GPU-view asks,
    /// remaps, or write asks that are not yet materialized in `self.windows` (and have not failed).
    /// View tiles are only counted when backed by a mapped CPU page (`Under::Cpu`).
    fn missing_lazy_windows(&self, write_asks: &[(usize, usize)]) -> u32 {
        let Some(u) = crate::gpu::uma::get() else { return 0 };
        let failed = WINDOW_FAILED.load(Ordering::Acquire);
        let mut mask = 0u32;
        for &g in self.asks.iter().take(MIRROR_ASKS_MAX) {
            if self.mapped.contains_key(&g) || self.mirror_src.contains_key(&g) || self.window_index(g).is_some() {
                continue;
            }
            if let Some(k) = u.window_of(g).filter(|&k| k < crate::gpu::uma::MAX_HEAP_WINDOWS && (u.is_sparse_window(k) || u.is_view_window(k))) {
                let off = g - u.window(k).0;
                if off >= u.buffer_size(k) {
                    continue;
                }
                let bit = 1u32 << k;
                if (mask | failed) & bit == 0 && matches!(tile_shows(g), Under::Cpu(_)) {
                    mask |= bit;
                }
            }
        }
        for &g in self.remaps.iter().take(MIRROR_ASKS_MAX) {
            if self.mapped.get(&g).is_some_and(|e| e.src == 0) || self.window_index(g).is_some() {
                continue;
            }
            if let Some(k) = u.window_of(g).filter(|&k| k < crate::gpu::uma::MAX_HEAP_WINDOWS && (u.is_sparse_window(k) || u.is_view_window(k))) {
                let off = g - u.window(k).0;
                if off >= u.buffer_size(k) {
                    continue;
                }
                let bit = 1u32 << k;
                if (mask | failed) & bit == 0 && matches!(tile_shows(g), Under::Cpu(_)) {
                    mask |= bit;
                }
            }
        }
        for &(a, n) in write_asks {
            let mut m = managed_window_mask_for_range(u, a, n) & !(mask | failed);
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                if self.window_index(u.window(k).0).is_none() {
                    mask |= 1u32 << k;
                }
            }
        }
        mask
    }
}

/// Allocate a zeroed, write-watched block in the sparse VRAM windows (never straddling a
/// 4 GiB window boundary when `size <= 4 GiB`). Commits the CPU pages and maps VRAM tiles
/// (or queues them until the D3D12 device exists). Returns `(address, rounded_size)`.
pub unsafe fn alloc(size: usize, align: usize) -> Option<(usize, usize)> {
    let u = crate::gpu::uma::get()?;
    let (addr, rounded) = u.sparse_alloc(size, align)?;
    if !crate::hle::kernelx::commit_cpu_copy(addr, rounded) {
        u.sparse_release(addr);
        return None;
    }
    committed(addr, rounded);
    Some((addr, rounded))
}

unsafe fn alloc_lazy_with(
    size: usize,
    align: usize,
    above_window0: bool,
    reserve: impl FnOnce(&crate::gpu::uma::Uma, usize, usize) -> Option<(usize, usize)>,
) -> Option<(usize, usize)> {
    let u = crate::gpu::uma::get()?;
    let (addr, rounded) = reserve(u, size, align)?;
    if above_window0 && (addr < 0x1_0000_0000 || u.window_of(addr) == Some(0)) {
        u.sparse_release(addr);
        return None;
    }
    if !crate::hle::kernelx::lazy::sparse_cpu_enabled()
        || addr % crate::hle::kernelx::lazy::PAGE != 0
        || rounded % crate::hle::kernelx::lazy::PAGE != 0
    {
        if !crate::hle::kernelx::commit_cpu_copy(addr, rounded) {
            u.sparse_release(addr);
            return None;
        }
    } else {
        crate::hle::kernelx::lazy::mark_sparse(addr, rounded);
    }
    committed(addr, rounded);
    Some((addr, rounded))
}

/// `alloc`, with the CPU pages committed on first use (`kernelx::lazy`, `UCL_SPARSE_LAZY_CPU=1`):
/// for memory the CPU may never write (the title's graphics memory, heaps of placed resources).
/// The block is told committed all the same – its tiles get video memory and its pages are no
/// holes (a lazy page holds zeros, as a committed one would) – so a page committed on first use
/// later needs telling nobody: its first write is write-watched like any other.
pub unsafe fn alloc_lazy(size: usize, align: usize) -> Option<(usize, usize)> {
    alloc_lazy_with(size, align, false, crate::gpu::uma::Uma::sparse_alloc)
}

/// `alloc_lazy` strictly in sparse windows 1+ so large coherent-routed GPU heaps never fall back
/// into low-4 GiB window 0 (preserving it for 32-bit descriptor heaps and physical page homes).
pub unsafe fn alloc_lazy_above(size: usize, align: usize) -> Option<(usize, usize)> {
    alloc_lazy_with(size, align, true, crate::gpu::uma::Uma::sparse_alloc_above)
}

/// Allocate a zeroed, write-watched block strictly inside sparse window `window` (e.g.
/// window 0 for 32-bit-addressed descriptor heaps). Returns `(address, rounded_size)`.
pub unsafe fn alloc_in(window: usize, size: usize, align: usize) -> Option<(usize, usize)> {
    let u = crate::gpu::uma::get()?;
    let (addr, rounded) = u.sparse_alloc_in(window, size, align)?;
    if !crate::hle::kernelx::commit_cpu_copy(addr, rounded) {
        u.sparse_release(addr);
        return None;
    }
    committed(addr, rounded);
    Some((addr, rounded))
}

/// Release a sparse allocation from `alloc` / `alloc_in` (false: not a sparse allocation).
pub unsafe fn free(p: usize) -> bool {
    let Some(u) = crate::gpu::uma::get() else { return false };
    if !u.is_sparse(p) {
        return false;
    }
    // decommitted before the address goes back: once released, another thread may get it,
    // commit it and write there
    let Some((start, len)) = u.sparse_reservation(p).filter(|&(start, _)| start == p) else { return false };
    decommitted(start, len);
    // (its lazy pages too: the address may be handed out again, committed and written)
    // (all of it still uncommitted: nothing for the OS to decommit)
    if !crate::hle::kernelx::lazy::unmark_sparse_if_all(start, len) {
        VirtualFree(p as *mut c_void, len, MEM_DECOMMIT);
        crate::hle::kernelx::lazy::unmark_sparse(start, len);
    }
    u.sparse_release(p).is_some()
}

/// After `queue.ExecuteCommandLists`: copy GPU-written sparse ranges (e.g. `Write32/64`,
/// `FillMemoryWith32BitValueX`, `CopyMemoryToMemoryX`) back to their CPU view so CPU reads
/// and spin-waits see the GPU writes without clobbering `sent` hashes.
/// Result of checking a 64 KiB sparse/GPU-view tile for committed write backing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::hle::d3d12x) enum TileBoundState {
    Bound,
    Unmapped,
    Lazy,
    NoSource,
    PartialHoles(u16),
    PartNotReady,
}

impl TileBoundState {
    pub(in crate::hle::d3d12x) fn as_str(self) -> String {
        match self {
            Self::Bound => "bound".to_string(),
            Self::Unmapped => "unmapped".to_string(),
            Self::Lazy => "lazy".to_string(),
            Self::NoSource => "no_source".to_string(),
            Self::PartialHoles(h) => format!("holes({h:#06x})"),
            Self::PartNotReady => "part_not_ready".to_string(),
        }
    }
}

/// Check each 64 KiB tile of `ranges` (`(va, len)`) under a single `STATE` lock, invoking
/// `on_unbound(range_idx, tile_start, tile_end, state, first_tile_bound)` for each coalesced run
/// of unbound tiles inside sparse or GPU-view windows. Non-sparse/coherent addresses are skipped.
pub(in crate::hle::d3d12x) fn check_write_tile_runs(
    ranges: &[(u64, u64)],
    mut on_unbound: impl FnMut(usize, u64, u64, TileBoundState, bool),
) {
    if ranges.is_empty() || state_held_by_current_thread() {
        return;
    }
    let g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = g.as_ref() else {
        return;
    };
    let mut cached_no_src: Option<usize> = None;
    for (idx, &(va, len)) in ranges.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let first_tile = (va as usize) & !(TILE - 1);
        let end_va = va.saturating_add(len);
        let end_tile = (end_va.saturating_add(TILE as u64 - 1) as usize) & !(TILE - 1);
        let mut classify = |w: usize| -> Option<TileBoundState> {
            s.window_index(w)?;
            if s.parts.as_ref().is_some_and(|p| !p.is_ready(w, TILE)) {
                return Some(TileBoundState::PartNotReady);
            }
            if let Some(e) = s.mapped.get(&w) {
                if e.pool == LAZY {
                    return Some(TileBoundState::Lazy);
                }
                if e.holes == 0xFFFF {
                    return Some(TileBoundState::PartialHoles(0xFFFF));
                }
                if e.src != 0 {
                    let ns = *cached_no_src.get_or_insert_with(no_source);
                    if e.src == ns {
                        return Some(TileBoundState::NoSource);
                    }
                }
                if e.holes != 0 {
                    return Some(TileBoundState::PartialHoles(e.holes));
                }
                return Some(TileBoundState::Bound);
            }
            if s.page_views.as_ref().is_some_and(|pv| pv.live.contains_key(&w)) {
                return Some(TileBoundState::Bound);
            }
            if s.kept.contains_key(&w) || s.parked.contains_key(&w) {
                return Some(TileBoundState::Bound);
            }
            Some(TileBoundState::Unmapped)
        };
        let first_bound = matches!(classify(first_tile), None | Some(TileBoundState::Bound));
        let mut cur_start: Option<u64> = None;
        let mut cur_state = TileBoundState::Bound;
        let mut w = first_tile;
        while w < end_tile {
            match classify(w) {
                None | Some(TileBoundState::Bound) => {
                    if let Some(st) = cur_start.take() {
                        on_unbound(idx, st, w as u64, cur_state, first_bound);
                    }
                }
                Some(state) => {
                    if cur_start.is_none() {
                        cur_start = Some(w as u64);
                        cur_state = state;
                    } else if cur_state != state {
                        let st = cur_start.unwrap();
                        on_unbound(idx, st, w as u64, cur_state, first_bound);
                        cur_start = Some(w as u64);
                        cur_state = state;
                    }
                }
            }
            let Some(next) = w.checked_add(TILE) else { break };
            w = next;
        }
        if let Some(st) = cur_start {
            on_unbound(idx, st, end_tile as u64, cur_state, first_bound);
        }
    }
}

/// Read-only snapshot of CPU-side `(base, len)` ranges backed by live mapped GPU sparse tiles
/// (`pool != LAZY`), merged into contiguous 64 KiB runs. Never initializes sparse `STATE` or UMA
/// and avoids self-deadlock if called while the current thread holds `STATE`.
pub(crate) fn mapped_tile_ranges() -> Vec<(usize, usize)> {
    if state_held_by_current_thread() {
        return Vec::new();
    }
    let mut tiles: Vec<usize> = {
        let g = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(s) = g.as_ref() else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(s.mapped.len());
        let mut cached_no_src: Option<usize> = None;
        for (&tile, e) in &s.mapped {
            if e.pool == LAZY || e.holes == 0xFFFF {
                continue;
            }
            let cpu = if e.src == 0 {
                tile
            } else {
                let ns = *cached_no_src.get_or_insert_with(no_source);
                if e.src == ns {
                    continue;
                }
                e.src
            };
            if cpu != 0 {
                out.push(cpu);
            }
        }
        out
    };
    if tiles.is_empty() {
        return Vec::new();
    }
    tiles.sort_unstable();
    tiles.dedup();
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for t in tiles {
        if let Some(last) = ranges.last_mut() {
            if last.0.saturating_add(last.1) == t {
                last.1 = last.1.saturating_add(TILE);
                continue;
            }
        }
        ranges.push((t, TILE));
    }
    ranges
}

/// The queue tile mappings go out on, once there is one. Answered without `STATE` (`QUEUE`):
/// a caller may be inside a D3D12 call that a holder of `STATE` waits for.
pub fn queue() -> Option<ID3D12CommandQueue> {
    QUEUE.lock().unwrap().clone()
}

/// Placed buffers released while `STATE` was held, let go by the next `lock_state`. Held only
/// to push or take, never across a call out.
static FORGOTTEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// `STATE`, with the buffers released while it was held let go first.
fn lock_state() -> std::sync::MutexGuard<'static, Option<State>> {
    lock_state_in(&STATE, &FORGOTTEN)
}

fn lock_state_in<'a>(state: &'a Mutex<Option<State>>, forgotten: &Mutex<Vec<usize>>) -> std::sync::MutexGuard<'a, Option<State>> {
    let mut g = state.lock().unwrap();
    forget_released_in(&mut g, forgotten);
    g
}

/// `forget_released_in` for the global state (`FORGOTTEN`).
fn forget_released(g: &mut Option<State>) {
    forget_released_in(g, &FORGOTTEN);
}

fn forget_released_in(g: &mut Option<State>, forgotten: &Mutex<Vec<usize>>) {
    let gone = std::mem::take(&mut *forgotten.lock().unwrap());
    let Some(s) = g.as_mut() else { return };
    for res in gone {
        forget_in(s, res);
    }
}

mod coordination;
use coordination::*;
pub(super) use coordination::PreparationOutcome;

mod pools;
use pools::*;
pub use pools::pool_bytes;
pub(super) use pools::{memory_bytes_for, reclaim_under_pressure_deadline, tile_none_count};

/// Live `(bytes, count)` of internal helper heaps (`zero_heap` and `poison` tile) owned by sparse
/// `State` on `device`.
pub(in crate::hle::d3d12x) fn helper_heap_stats_for(device: usize) -> (u64, u64) {
    if device == 0 {
        return (0, 0);
    }
    let g = lock_state();
    let Some(s) = g.as_ref() else { return (0, 0) };
    if s.dev.as_raw() as usize != device {
        return (0, 0);
    }
    let (mut bytes, mut count) = (0u64, 0u64);
    if let Some((_, tiles)) = s.zero_heap.as_ref() {
        bytes = bytes.saturating_add((*tiles as u64).saturating_mul(TILE as u64));
        count = count.saturating_add(1);
    }
    if s.poison.is_some() {
        bytes = bytes.saturating_add(TILE as u64);
        count = count.saturating_add(1);
    }
    (bytes, count)
}

mod commit;
use commit::*;
pub use commit::{
    DeferredSparseOp, apply_deferred_ops, committed, committed_with_protection, alias_physical_tile, alias_physical_tiles_and_commit,
    forget_physical_homes, decommitted, decommitted_with_home, decommitted_ranges_with_homes,
    decommit, send_pending, known_writable, protection_changed,
};
#[cfg(test)]
pub(crate) use commit::{set_before_decommitted_hook, is_tile_committed_for_test};
pub(super) use commit::demote_texture_tiles;

mod page_views;
use page_views::*;
pub(crate) use page_views::{forget_imm_tiles, default_reclaim_hard_cap, reclaim_views_timed, reclaim_views};
pub(super) use page_views::{shaders_write_pages, imm_naming_enabled, should_name_imm_tile, note_imm_tiles, check_resolve_query_not_view};
#[cfg(test)]
pub(super) use page_views::is_imm_tile;
pub(super) use page_views::{tiles_seen, TileSeen};

mod mirrors;
use mirrors::*;
pub use mirrors::{mirror_asks_forgotten, remapped, moved, copy_and_move, page_tiles, map_mirror, source_decommit, source_release, source_decommitted, forget_mirrors, cpu_of, mapped_ranges};
pub(crate) use mirrors::{sources_shows_with_gen, publish_if_unshown};
#[cfg(test)]
pub(crate) use mirrors::{TestSourceRunGuard, register_test_source_run, remaps_contains, clear_test_remap, set_before_copy_and_move_state};

mod upload;
use upload::*;
pub use upload::changed_chunks;
pub(super) use upload::note_look;

mod readbacks;
use readbacks::*;
pub use readbacks::{has_shader_copy_readbacks, readback_after_execute, readbacks_async, settle_readbacks, settle_readbacks_try, settle_readbacks_within, readback_now};
pub(crate) use readbacks::trim_readback_pool_under_pressure;
pub(super) use readbacks::{IMM_KEEP_MAX, TrackedWriteGuard, drain_rb_pool, pc_execute};

mod submit;
use submit::*;
pub use submit::{place_buffer, forget_buffer};
pub(super) use submit::{will_write, shader_will_write, before_execute, before_execute_again, before_execute_with_writes, has_owed_buffers, lock_owed_buffer_lifetime, forget_owed_buffer_locked, pool_heap_bytes, retry_owed_buffers, log_shutdown_telemetry};

mod owed_uses;
#[cfg(test)]
use owed_uses::{buffers_lack, wait_in, Uses};
use owed_uses::IMM_RESERVE;
#[cfg(test)]
pub(super) use owed_uses::NAMED;
pub(super) use owed_uses::{forget_buffer_uses, note_buffer_use, note_bundle_uses, note_tile_write, only_due_for, wait_for_due, wait_for_memory, Due};
use owed_uses::{due_tiles, has_shader_writes_asked, keep_shader_writes, shader_writes_asked};
#[cfg(test)]
pub(super) use owed_uses::{evict_cold, marks, refill, shown_from, name_for_test, names_anything, nothing_named, rechecks_refused, refuse_recheck_until, remap_backlog};

mod metrics;
use metrics::*;
pub use metrics::{timing_totals, note_watch, look_counters, look_delta, look_line, tile_activity_breakdown, tile_calls, tile_calls_line};
pub(crate) use metrics::{TILE_FLAG_CPU_WRITTEN, TILE_FLAG_GPU_WRITTEN, TILE_FLAG_PINNED, TILE_FLAG_ALIASED, TILE_FLAG_LAZY, TILE_FLAG_MIRRORED, SparseTileStatesSnapshot, tile_states_snapshot, state_held_by_current_thread};
#[cfg(test)]
pub(crate) use metrics::hold_state_for_test;
pub(super) use metrics::{
    LookSample, note_gpu_write_range, note_tile_write_range, note_look_mirrors, note_look_own_uploads_wait,
    note_look_recheck_ranges, note_look_sample, note_look_texture_upload, note_texture_selection,
    note_watch_sample,
};

#[cfg(test)]
pub(super) mod tests;

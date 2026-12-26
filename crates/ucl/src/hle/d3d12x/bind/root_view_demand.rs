//! Which root views a draw or dispatch wants as GPU views of unified memory.
use super::*;

/// Bytes asked for at a root view's address in a GPU view (`gpu_view_demand`). A root view names an
/// address and no size, and no lookup by address says which of the title's buffers it lies in.
pub(in crate::hle::d3d12x) const ROOT_VIEW_BYTES: u64 = 64 << 10;

/// Safety cap (16 MiB) on any resolved root-UAV extent so a huge virtual reservation cannot blow VRAM.
pub(in crate::hle::d3d12x) const ROOT_UAV_MAX_EXTENT_BYTES: u64 = 16 << 20;

const ROOT_VIEW_TILE_SHIFT: u32 = 16;
const WANT_CACHE_SLOTS: usize = 64;

/// How much of a root UAV in a view window is asked for before the dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum RootUavExtent {
    /// 64 KiB from its address
    Tile,
    /// 64 KiB, but a packed acceleration structure whole: the passes that expand it in place write
    /// up to its end, and what they write where the GPU has no memory is lost
    Bvh,
    /// also every other root UAV up to the end of the buffer it lies in (at most 16 MiB)
    Whole,
}

/// `UCL_ROOT_UAV_FULL_EXTENT`: `0` tile, `1` whole, anything else (or nothing) structures only.
fn parse_extent(raw: Option<&str>) -> RootUavExtent {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "false" | "off") => RootUavExtent::Tile,
        Some("1" | "true" | "on") => RootUavExtent::Whole,
        _ => RootUavExtent::Bvh,
    }
}

#[cfg(test)]
thread_local! {
    static TEST_ROOT_UAV_EXTENT_OVERRIDE: std::cell::Cell<Option<RootUavExtent>> =
        const { std::cell::Cell::new(None) };
}

/// The extent in force (`parse_extent`).
pub(in crate::hle::d3d12x) fn root_uav_extent() -> RootUavExtent {
    #[cfg(test)]
    if let Some(ov) = TEST_ROOT_UAV_EXTENT_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static MODE: std::sync::OnceLock<RootUavExtent> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_extent(std::env::var("UCL_ROOT_UAV_FULL_EXTENT").ok().as_deref());
        if mode != RootUavExtent::Bvh {
            crate::xlog_info!("D3D12.X: UCL_ROOT_UAV_FULL_EXTENT: root UAVs in view windows are asked for by {mode:?}");
        }
        mode
    })
}

/// Extracted root descriptor binding carrying `(slot, kind, va)` out of `BindEntry::state` so
/// extent resolution and `gpu_view_demand` run strictly outside the bind-state lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RootViewBinding {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) slot: u32,
    pub(super) kind: RootViewKind,
    pub(super) va: u64,
}

const EMPTY_ROOT_BINDING: RootViewBinding = RootViewBinding {
    slot: 0,
    kind: RootViewKind::Unknown,
    va: 0,
};

/// Stack-backed collector for root-UAV `(slot, kind, va)` bindings extracted under `BindEntry::state`.
pub(super) enum SmallRootViews<const N: usize> {
    Inline { items: [RootViewBinding; N], len: usize },
    Heap(Vec<RootViewBinding>),
}

impl<const N: usize> SmallRootViews<N> {
    #[inline]
    pub(super) fn new() -> Self {
        Self::Inline { items: [EMPTY_ROOT_BINDING; N], len: 0 }
    }

    #[inline]
    pub(super) fn push(&mut self, value: RootViewBinding) {
        match self {
            Self::Inline { items, len } => {
                if *len < N {
                    items[*len] = value;
                    *len += 1;
                } else {
                    let mut heap = Vec::with_capacity(N * 2);
                    heap.extend_from_slice(&items[..*len]);
                    heap.push(value);
                    *self = Self::Heap(heap);
                }
            }
            Self::Heap(heap) => heap.push(value),
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[RootViewBinding] {
        match self {
            Self::Inline { items, len } => &items[..*len],
            Self::Heap(heap) => heap.as_slice(),
        }
    }
}

/// Source that determined a root UAV's resolved extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum RootUavExtentSource {
    Default64K,
    CompressedBvh,
    OtherResource,
}

/// Checked extent resolved for a root UAV outside `BindEntry::state`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct ResolvedRootUavExtent {
    pub(in crate::hle::d3d12x) bytes: u64,
    pub(in crate::hle::d3d12x) source: RootUavExtentSource,
}

static ROOT_UAV_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static ROOT_UAV_GT64K_COMPRESSED_BVH: AtomicU64 = AtomicU64::new(0);
static ROOT_UAV_GT64K_OTHER_RESOURCE: AtomicU64 = AtomicU64::new(0);
static ROOT_UAV_REQUESTED_TILES: AtomicU64 = AtomicU64::new(0);
static ROOT_UAV_CACHE_INVALIDATIONS: AtomicU64 = AtomicU64::new(0);
static ROOT_UAV_REMAPS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn note_root_uav_cache_invalidation() {
    ROOT_UAV_CACHE_INVALIDATIONS.fetch_add(1, Ordering::Relaxed);
}

/// Lightweight always-on root-UAV extent telemetry snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct RootUavTelemetrySnapshot {
    pub dispatches: u64,
    pub gt64k_compressed_bvh: u64,
    pub gt64k_other_resource: u64,
    pub requested_tiles: u64,
    pub root_uav_cache_invalidations: u64,
    pub root_uav_remaps: u64,
}

pub(in crate::hle::d3d12x) fn root_uav_telemetry_snapshot() -> RootUavTelemetrySnapshot {
    RootUavTelemetrySnapshot {
        dispatches: ROOT_UAV_DISPATCHES.load(Ordering::Relaxed),
        gt64k_compressed_bvh: ROOT_UAV_GT64K_COMPRESSED_BVH.load(Ordering::Relaxed),
        gt64k_other_resource: ROOT_UAV_GT64K_OTHER_RESOURCE.load(Ordering::Relaxed),
        requested_tiles: ROOT_UAV_REQUESTED_TILES.load(Ordering::Relaxed),
        root_uav_cache_invalidations: ROOT_UAV_CACHE_INVALIDATIONS.load(Ordering::Relaxed),
        root_uav_remaps: ROOT_UAV_REMAPS.load(Ordering::Relaxed),
    }
}

/// Bounded root-view demand cache keyed strictly by `(kind, vw_gen, va, extent)` so distinct VAs
/// sharing a 64 KiB tile span (`A+0x100 -> A+0x200`), same-VA extent changes, kind changes, or
/// generation bumps never conflate or suppress a demand.
#[derive(Clone, Debug)]
pub(super) struct RootViewWantCache {
    generation: (u64, u64),
    entries: [(RootViewKind, u64, u64); WANT_CACHE_SLOTS],
    len: usize,
    next: usize,
}

impl RootViewWantCache {
    pub(super) const fn new() -> Self {
        Self {
            generation: (u64::MAX, u64::MAX),
            entries: [(RootViewKind::Unknown, 0, 0); WANT_CACHE_SLOTS],
            len: 0,
            next: 0,
        }
    }

    /// Returns `true` when `(kind, vw_gen, va, extent)` was NOT cached (and inserts it), or
    /// `false` when this exact tuple was already demanded in `vw_gen`.
    pub(super) fn check_or_insert(
        &mut self,
        kind: RootViewKind,
        vw_gen: (u64, u64),
        va: u64,
        extent: u64,
    ) -> bool {
        if self.generation != vw_gen {
            if self.len > 0 {
                note_root_uav_cache_invalidation();
            }
            self.generation = vw_gen;
            self.len = 0;
            self.next = 0;
        } else if self.entries[..self.len]
            .iter()
            .any(|&(k, cached_va, cached_len)| k == kind && cached_va == va && cached_len == extent)
        {
            return false;
        }
        self.entries[self.next] = (kind, va, extent);
        self.next = (self.next + 1) % WANT_CACHE_SLOTS;
        if self.len < WANT_CACHE_SLOTS {
            self.len += 1;
        }
        true
    }
}

thread_local! {
    static ROOT_UAV_WANT_CACHE: RefCell<RootViewWantCache> = const { RefCell::new(RootViewWantCache::new()) };
}

/// Resolve a root UAV's checked extent using pluggable memory/resource/window queries (called
/// strictly outside `BindEntry::state`).
pub(super) fn resolve_root_uav_extent_with(
    va: u64,
    read_hdr64: impl FnOnce(u64) -> Option<[u8; 64]>,
    known_resource_room: impl FnOnce(u64, u64) -> Option<u64>,
    view_window_room: impl FnOnce(u64) -> Option<u64>,
) -> ResolvedRootUavExtent {
    if va == 0 {
        return ResolvedRootUavExtent { bytes: ROOT_VIEW_BYTES, source: RootUavExtentSource::Default64K };
    }
    let max_room = view_window_room(va)
        .unwrap_or(ROOT_UAV_MAX_EXTENT_BYTES)
        .min(ROOT_UAV_MAX_EXTENT_BYTES);
    if max_room == 0 {
        return ResolvedRootUavExtent { bytes: ROOT_VIEW_BYTES, source: RootUavExtentSource::Default64K };
    }
    if (va & 0xFF) == 0 {
        if let Some(hdr) = read_hdr64(va) {
            if let Some(total) = crate::gpu::bvh::compressed_blas_bytes(&hdr) {
                return ResolvedRootUavExtent {
                    bytes: total.min(max_room).max(1),
                    source: RootUavExtentSource::CompressedBvh,
                };
            }
        }
    }
    if let Some(room) = known_resource_room(va, max_room).filter(|&r| r > 0) {
        return ResolvedRootUavExtent {
            bytes: room.min(max_room),
            source: RootUavExtentSource::OtherResource,
        };
    }
    ResolvedRootUavExtent {
        bytes: ROOT_VIEW_BYTES.min(max_room),
        source: RootUavExtentSource::Default64K,
    }
}

/// Guarded 64-byte header read from a CPU address using `dstorage::read_own`
/// (`ReadProcessMemory`, identical to `bvh_tile_demand.rs`), returning `None` cleanly without
/// raising an Access Violation if the page is unmapped, uncommitted, `PAGE_NOACCESS`,
/// `PAGE_GUARD`, or concurrently decommitted/reprotected by a guest thread.
fn read_hdr64_from_cpu(cpu: u64) -> Option<[u8; 64]> {
    let at = usize::try_from(cpu).ok()?;
    if at == 0 {
        return None;
    }
    let mut hdr = [0u8; 64];
    // SAFETY: `dstorage::read_own` performs a kernel-copied `ReadProcessMemory` on the current
    // process, returning `false` on unreadable/unmapped/`PAGE_NOACCESS`/`PAGE_GUARD` pages
    // without faulting or consuming `PAGE_GUARD`.
    unsafe { crate::hle::dstorage::read_own(at, hdr.as_mut_ptr(), hdr.len()) }.then_some(hdr)
}

/// Generic root-UAV extent resolver (strictly outside `BindEntry::state`, not invoked with
/// `RootUavExtent::Tile`; step 2 only with `RootUavExtent::Whole`):
/// 1. On 256-byte-aligned GPU-view addresses with a mapped CPU mirror, reads 64 bytes via
///    SEH-safe `dstorage::read_own` and checks `bvh::compressed_blas_bytes(&hdr)`;
/// 2. Otherwise checks guest-owned live console buffers (`real::console_buffer_room_at_va`) or
///    a bounded dedicated view reservation (`Uma::view_reservation`, `<= 16 MiB`) — never
///    `real::live_pc_buffer_room`, which tracks unrelated non-UMA PC addresses;
/// 3. Falls back to `ROOT_VIEW_BYTES` (64 KiB).
pub(in crate::hle::d3d12x) fn resolve_root_uav_extent(va: u64, mode: RootUavExtent) -> ResolvedRootUavExtent {
    resolve_root_uav_extent_with(
        va,
        |addr| {
            let cpu = super::super::gpu_view_demand::cpu_run(addr, 64)?;
            if cpu == 0 || cpu == addr {
                return None;
            }
            read_hdr64_from_cpu(cpu)
        },
        |addr, _cap| {
            if mode != RootUavExtent::Whole {
                return None;
            }
            if let Some(room) = super::super::real::console_buffer_room_at_va(addr) {
                return Some(room);
            }
            crate::gpu::uma::get()
                .and_then(|u| u.view_reservation(addr as usize))
                .and_then(|(start, size)| {
                    (size as u64 <= ROOT_UAV_MAX_EXTENT_BYTES)
                        .then(|| start.saturating_add(size).saturating_sub(addr as usize) as u64)
                })
                .filter(|&r| r > 0)
        },
        |addr| {
            let span = view_span();
            in_span(span, addr)
                .then(|| span.0.saturating_add(span.1).saturating_sub(addr))
        },
    )
}

#[inline]
fn tile_span_count(va: u64, len: u64) -> u64 {
    if len == 0 {
        return 0;
    }
    let first = va >> ROOT_VIEW_TILE_SHIFT;
    let last = va.saturating_add(len - 1) >> ROOT_VIEW_TILE_SHIFT;
    last.saturating_sub(first).saturating_add(1)
}

pub(super) fn want_root_uav_bindings_with(
    bindings: &[RootViewBinding],
    path: super::super::gpu_view_demand::Path,
    vw_gen: (u64, u64),
    full_extent: bool,
    cache: &mut RootViewWantCache,
    mut resolve: impl FnMut(u64) -> ResolvedRootUavExtent,
    mut note_write: impl FnMut(u64, u64),
    mut want: impl FnMut(super::super::gpu_view_demand::Path, u64, u64, (u64, u64)),
) {
    if bindings.is_empty() {
        return;
    }
    let mut any_bvh_gt64k = false;
    let mut any_other_gt64k = false;
    let mut requested_tiles = 0u64;
    let mut remaps = 0u64;
    for &b in bindings {
        if b.va == 0 {
            continue;
        }
        let effective_len = if full_extent {
            let resolved = resolve(b.va);
            if resolved.bytes > ROOT_VIEW_BYTES {
                match resolved.source {
                    RootUavExtentSource::CompressedBvh => any_bvh_gt64k = true,
                    RootUavExtentSource::OtherResource => any_other_gt64k = true,
                    RootUavExtentSource::Default64K => {}
                }
            }
            resolved.bytes.max(ROOT_VIEW_BYTES)
        } else {
            ROOT_VIEW_BYTES
        };
        note_write(b.va, effective_len);
        if cache.check_or_insert(b.kind, vw_gen, b.va, effective_len) {
            want(path, b.va, effective_len, vw_gen);
            requested_tiles = requested_tiles.saturating_add(tile_span_count(b.va, effective_len));
            remaps = remaps.saturating_add(1);
        }
    }
    ROOT_UAV_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    if any_bvh_gt64k {
        ROOT_UAV_GT64K_COMPRESSED_BVH.fetch_add(1, Ordering::Relaxed);
    }
    if any_other_gt64k {
        ROOT_UAV_GT64K_OTHER_RESOURCE.fetch_add(1, Ordering::Relaxed);
    }
    if requested_tiles != 0 {
        ROOT_UAV_REQUESTED_TILES.fetch_add(requested_tiles, Ordering::Relaxed);
    }
    if remaps != 0 {
        ROOT_UAV_REMAPS.fetch_add(remaps, Ordering::Relaxed);
    }
}

/// Resolve and request root-UAV bindings strictly OUTSIDE `BindEntry::state`. With
/// `RootUavExtent::Tile` it stays zero-cost by skipping guest-header / range resolution
/// completely and demanding `ROOT_VIEW_BYTES` (64 KiB); otherwise it resolves the checked extent
/// up to 16 MiB via SEH-safe `read_own` (and guest-owned ranges with `RootUavExtent::Whole`). Always notifies `sparse::will_write` and updates lightweight
/// invalidation / remap telemetry.
pub(super) fn want_root_uav_bindings(
    bindings: &[RootViewBinding],
    path: super::super::gpu_view_demand::Path,
    vw_gen: (u64, u64),
) {
    if bindings.is_empty() {
        return;
    }
    let mode = root_uav_extent();
    ROOT_UAV_WANT_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        want_root_uav_bindings_with(
            bindings,
            path,
            vw_gen,
            mode != RootUavExtent::Tile,
            &mut cache,
            |va| resolve_root_uav_extent(va, mode),
            |va, len| {
                super::super::sparse::shader_will_write(va as usize, len as usize);
            },
            |p, va, len, g| {
                let _ = super::super::gpu_view_demand::want_with_gen(p, va, len, g);
            },
        );
    });
}

/// The view windows of unified memory as one range (start, bytes; 0 bytes: none, as in every
/// layout below 16 windows). The layout is fixed when unified memory is made, so an address the
/// title gives costs one compare to be told apart from a GPU view.
pub(in crate::hle::d3d12x) fn view_span() -> (u64, u64) {
    static SPAN: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *SPAN.get_or_init(|| crate::gpu::uma::get().map_or((0, 0), view_span_of))
}

/// `view_span` of `u` (its view windows follow each other).
pub(in crate::hle::d3d12x) fn view_span_of(u: &crate::gpu::uma::Uma) -> (u64, u64) {
    let mut views = (0..u.shader_windows()).filter(|&k| u.is_view_window(k)).map(|k| u.window(k));
    let Some((start, bytes)) = views.next() else { return (0, 0) };
    let end = views.last().map_or(start + bytes, |(at, bytes)| at + bytes);
    (start as u64, (end - start) as u64)
}

/// Whether `va` lies in `span` (a `view_span`).
pub(in crate::hle::d3d12x) fn in_span((start, bytes): (u64, u64), va: u64) -> bool {
    va.wrapping_sub(start) < bytes
}

/// Whether `va` lies in a view window.
pub(in crate::hle::d3d12x) fn in_views(va: u64) -> bool {
    in_span(view_span(), va)
}

/// `gpu_view_demand::want` for an address the title gave the GPU: one compare for any other address.
pub(in crate::hle::d3d12x) fn want_view(path: super::super::gpu_view_demand::Path, va: u64, len: u64) -> bool {
    in_views(va) && super::super::gpu_view_demand::want(path, va, len)
}

/// The root views of `args` (packed by `layout`) in the view windows `span`, and the bytes asked
/// for at each.
pub(super) fn root_views_wanted<'a>(layout: &'a Layout, args: &'a [u8], span: (u64, u64)) -> impl Iterator<Item = (u64, u64)> + 'a {
    console_list::root_views(layout, args).filter(move |&va| in_span(span, va)).map(|va| (va, ROOT_VIEW_BYTES))
}

/// A bind of the root arguments `args` with per-slot descriptor `kinds` preserved: non-UAV root
/// views demand 64 KiB, while root UAVs resolve checked extent and record telemetry outside any
/// bind-state lock.
pub(in crate::hle::d3d12x) fn want_root_views_with_kinds(
    layout: Option<&Layout>,
    kinds: Option<&[RootViewKind]>,
    args: &[u8],
    path: super::super::gpu_view_demand::Path,
) {
    let span = view_span();
    if span.1 == 0 {
        return;
    }
    let Some(l) = layout else { return };
    let vw_gen = super::super::gpu_view_demand::generation();
    let mut uavs = SmallRootViews::<8>::new();
    for (slot, kind, va) in console_list::root_view_entries(l, kinds, args) {
        if !in_span(span, va) {
            continue;
        }
        if kind == RootViewKind::Uav {
            uavs.push(RootViewBinding { slot, kind, va });
        } else {
            super::super::gpu_view_demand::want_with_gen(path, va, ROOT_VIEW_BYTES, vw_gen);
        }
    }
    if !uavs.as_slice().is_empty() {
        want_root_uav_bindings(uavs.as_slice(), path, vw_gen);
    }
}

/// Record-time check of the console root views packed in `args` (by `layout`) against the UMA
/// memory windows. A root view names an address without a size, so only the address itself (1 byte)
/// is checked against its window buffer. Runs independently of `view_span()` so committed/sparse
/// windows are checked too.
pub(in crate::hle::d3d12x) fn check_root_views(
    layout: Option<&Layout>,
    args: &[u8],
    site: super::super::va_checks::Site,
    list: usize,
    pso: usize,
) {
    use super::super::va_checks;
    if !va_checks::on() {
        return;
    }
    let Some(l) = layout else { return };
    let Some(u) = crate::gpu::uma::get() else { return };
    let base = u.base() as u64;
    let shader_windows = u.shader_windows();
    for va in console_list::root_views(l, args) {
        if let Some(reason) = va_checks::classify_window(
            va,
            1,
            base,
            shader_windows,
            |k| u.buffer_size(k) as u64,
            super::super::real::uma_window_va,
        ) {
            va_checks::note(site, reason, || va_checks::Detail {
                console: va,
                pc: 0,
                bytes: 1,
                cover: va_checks::window_cover(va, base, shader_windows, |k| u.buffer_size(k) as u64),
                list,
                label: va_checks::pso_label(pso),
                cause: None,
            });
        }
    }
}

#[cfg(test)]
mod root_uav_extent_tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::*;
    use super::super::super::gpu_view_demand::Path;

    fn make_compressed_blas_hdr(total_bytes: u64) -> [u8; 64] {
        let mut hdr = [0u8; 64];
        let total_blocks = (total_bytes / 64).saturating_sub(1) as u32;
        let off_leaves: u32 = 128; // absolute (>= 64), 128-byte aligned
        let n_leaves: u32 = 1;
        let off_hier: u32 = (off_leaves + n_leaves * 64).next_multiple_of(128);
        hdr[0..4].copy_from_slice(&0x8102_0006u32.to_le_bytes());
        hdr[4..8].copy_from_slice(&total_blocks.to_le_bytes());
        hdr[12..16].copy_from_slice(&n_leaves.to_le_bytes());
        hdr[40..44].copy_from_slice(&off_hier.to_le_bytes());
        hdr[48..52].copy_from_slice(&((128u32 >> 3) | 5u32).to_le_bytes());
        hdr[52..56].copy_from_slice(&off_leaves.to_le_bytes());
        hdr
    }

    fn make_rts0_blob(types: &[u32]) -> Vec<u8> {
        let poff = 24usize;
        let mut blob = vec![0u8; poff + 12 * types.len()];
        blob[0..4].copy_from_slice(&1u32.to_le_bytes());
        blob[4..8].copy_from_slice(&(types.len() as u32).to_le_bytes());
        blob[8..12].copy_from_slice(&(poff as u32).to_le_bytes());
        for (k, &ty) in types.iter().enumerate() {
            let pay = blob.len() as u32;
            let o = poff + 12 * k;
            blob[o..o + 4].copy_from_slice(&ty.to_le_bytes());
            blob[o + 8..o + 12].copy_from_slice(&pay.to_le_bytes());
            match ty {
                1 => {
                    blob.extend_from_slice(&0u32.to_le_bytes());
                    blob.extend_from_slice(&0u32.to_le_bytes());
                    blob.extend_from_slice(&2u32.to_le_bytes());
                }
                _ => {
                    blob.extend_from_slice(&[0u8; 8]);
                }
            }
        }
        blob
    }

    #[test]
    fn root_view_cache_distinguishes_same_tile_vas_and_same_va_length_or_gen_updates() {
        let span = (0x8_0000_0000u64, 0x1_0000_0000u64);
        let a = 0x8_0010_0000u64;
        let va1 = a + 0x100;
        let va2 = a + 0x200;
        // Both VAs share the exact same legacy 64 KiB tile span `[t, t + 1]`.
        assert!(same_root_view_tile_span(va1, va2));

        let layout = Arc::new(Layout {
            params: vec![
                Param::Descriptor { at: 0 },
                Param::Descriptor { at: 8 },
            ],
            size: 16,
            inline: 16,
            inline_gfx: 16,
            heaps: [false; 2],
            inline_ms: 16,
            remap_tables: None,
            uav_tables: None,
        });
        let kinds = Arc::new(vec![RootViewKind::Srv, RootViewKind::Uav]);
        let mut s = State {
            layout: Some(layout),
            layout_kinds: Some(kinds),
            args: vec![0u8; 16],
            ..Default::default()
        };

        s.put_arg_bytes_with_kind(false, 0, 0, &(a + 0x1000).to_le_bytes(), Some(RootViewKind::Srv));
        s.put_arg_bytes_with_kind(false, 1, 0, &va1.to_le_bytes(), Some(RootViewKind::Uav));

        let tel_before = root_uav_telemetry_snapshot();
        let mut cache = RootViewWantCache::new();
        let mut demanded: Vec<(u64, u64)> = Vec::new();
        let mut writes: Vec<(u64, u64)> = Vec::new();

        // 1. Bind A+0x100 as UAV with resolved extent 128 KiB.
        let mut non_uav = SmallU64::<16>::new();
        let mut uavs = SmallRootViews::<8>::new();
        collect_want_views_and_uavs_locked(&mut s, false, span, (1, 0), Path::RootView, &mut non_uav, &mut uavs);
        assert_eq!(non_uav.as_slice(), &[a + 0x1000]);
        assert_eq!(uavs.as_slice(), &[RootViewBinding { slot: 1, kind: RootViewKind::Uav, va: va1 }]);
        want_root_uav_bindings_with(
            uavs.as_slice(),
            Path::RootView,
            (1, 0),
            true,
            &mut cache,
            |va| {
                assert_eq!(va, va1);
                ResolvedRootUavExtent { bytes: 128 << 10, source: RootUavExtentSource::CompressedBvh }
            },
            |va, len| writes.push((va, len)),
            |_, va, len, _| demanded.push((va, len)),
        );
        assert_eq!(demanded, vec![(va1, 128 << 10)]);
        assert_eq!(writes, vec![(va1, 128 << 10)]);

        // 2. Update slot 1 from A+0x100 -> A+0x200 within the SAME 64 KiB tile span, with different extent (256 KiB):
        //    must NEVER conflate via `same_root_view_tile_span`, must invalidate compute cache, and must demand (va2, 256 KiB).
        s.put_arg_bytes_with_kind(false, 1, 0, &va2.to_le_bytes(), Some(RootViewKind::Uav));
        assert!(s.cached_want.is_none(), "UAV update within same 64 KiB tile span must invalidate cached_want");
        let mut non_uav2 = SmallU64::<16>::new();
        let mut uavs2 = SmallRootViews::<8>::new();
        collect_want_views_and_uavs_locked(&mut s, false, span, (1, 0), Path::RootView, &mut non_uav2, &mut uavs2);
        assert_eq!(uavs2.as_slice(), &[RootViewBinding { slot: 1, kind: RootViewKind::Uav, va: va2 }]);
        want_root_uav_bindings_with(
            uavs2.as_slice(),
            Path::RootView,
            (1, 0),
            true,
            &mut cache,
            |va| {
                assert_eq!(va, va2);
                ResolvedRootUavExtent { bytes: 256 << 10, source: RootUavExtentSource::CompressedBvh }
            },
            |va, len| writes.push((va, len)),
            |_, va, len, _| demanded.push((va, len)),
        );
        assert_eq!(demanded, vec![(va1, 128 << 10), (va2, 256 << 10)]);

        // 3. Same-VA reuse (va2) with unchanged extent and generation deduplicates demand (cache HIT).
        let mut non_uav3 = SmallU64::<16>::new();
        let mut uavs3 = SmallRootViews::<8>::new();
        collect_want_views_and_uavs_locked(&mut s, false, span, (1, 0), Path::RootView, &mut non_uav3, &mut uavs3);
        assert!(non_uav3.as_slice().is_empty(), "unchanged non-UAV slot stays cached");
        assert_eq!(uavs3.as_slice(), &[RootViewBinding { slot: 1, kind: RootViewKind::Uav, va: va2 }]);
        want_root_uav_bindings_with(
            uavs3.as_slice(),
            Path::RootView,
            (1, 0),
            true,
            &mut cache,
            |_| ResolvedRootUavExtent { bytes: 256 << 10, source: RootUavExtentSource::CompressedBvh },
            |_, _| {},
            |_, va, len, _| demanded.push((va, len)),
        );
        assert_eq!(demanded.len(), 2, "identical (kind, gen, va, extent) must deduplicate");

        // 4. Same-VA reuse (va2) with UPDATED extent (384 KiB) at same generation MUST miss cache and re-demand!
        want_root_uav_bindings_with(
            uavs3.as_slice(),
            Path::RootView,
            (1, 0),
            true,
            &mut cache,
            |_| ResolvedRootUavExtent { bytes: 384 << 10, source: RootUavExtentSource::CompressedBvh },
            |_, _| {},
            |_, va, len, _| demanded.push((va, len)),
        );
        assert_eq!(demanded.last(), Some(&(va2, 384 << 10)));

        // 5. Same-VA reuse (va2) with unchanged extent (384 KiB) at UPDATED generation (2, 0) MUST miss cache and re-demand!
        want_root_uav_bindings_with(
            uavs3.as_slice(),
            Path::RootView,
            (2, 0),
            true,
            &mut cache,
            |_| ResolvedRootUavExtent { bytes: 384 << 10, source: RootUavExtentSource::CompressedBvh },
            |_, _| {},
            |_, va, len, _| demanded.push((va, len)),
        );
        assert_eq!(demanded.len(), 4);
        assert_eq!(demanded.last(), Some(&(va2, 384 << 10)));

        // 6. Kind change on the same VA (slot 0: Srv -> Uav at unchanged VA `a + 0x1000`) MUST invalidate and extract as UAV!
        s.put_arg_bytes_with_kind(false, 0, 0, &(a + 0x1000).to_le_bytes(), Some(RootViewKind::Uav));
        assert!(s.cached_want.is_none(), "kind change at identical VA must invalidate cached_want");
        let mut non_uav4 = SmallU64::<16>::new();
        let mut uavs4 = SmallRootViews::<8>::new();
        collect_want_views_and_uavs_locked(&mut s, false, span, (2, 0), Path::RootView, &mut non_uav4, &mut uavs4);
        assert!(non_uav4.as_slice().is_empty());
        assert_eq!(
            uavs4.as_slice(),
            &[
                RootViewBinding { slot: 0, kind: RootViewKind::Uav, va: a + 0x1000 },
                RootViewBinding { slot: 1, kind: RootViewKind::Uav, va: va2 },
            ]
        );

        let tel_after = root_uav_telemetry_snapshot();
        // Invalidations: step 2 (bind cache VA update), step 5 (want-cache gen bump), step 6 (bind cache kind change).
        assert!(
            tel_after.root_uav_cache_invalidations >= tel_before.root_uav_cache_invalidations + 3,
            "expected >= 3 root-UAV cache invalidations (before={}, after={})",
            tel_before.root_uav_cache_invalidations,
            tel_after.root_uav_cache_invalidations,
        );
        // Re-maps: steps 1, 2, 4, 5 (step 3 was a cache hit).
        assert!(
            tel_after.root_uav_remaps >= tel_before.root_uav_remaps + 4,
            "expected >= 4 root-UAV remaps (before={}, after={})",
            tel_before.root_uav_remaps,
            tel_after.root_uav_remaps,
        );
    }

    #[test]
    fn root_uav_extent_resolution_caps_at_16mib_and_reads_nothing_by_tile() {
        let va = 0x8_0020_0000u64;
        // 1. Compressed BLAS header (256 KiB) takes priority on 256-byte aligned VA.
        let hdr_256k = make_compressed_blas_hdr(256 << 10);
        let r_bvh = resolve_root_uav_extent_with(va, |_| Some(hdr_256k), |_, _| Some(1 << 20), |_| Some(64 << 20));
        assert_eq!(r_bvh, ResolvedRootUavExtent { bytes: 256 << 10, source: RootUavExtentSource::CompressedBvh });

        // 2. Oversized compressed BLAS header (32 MiB) is clamped to 16 MiB cap.
        let hdr_32m = make_compressed_blas_hdr(32 << 20);
        let r_bvh_cap = resolve_root_uav_extent_with(va, |_| Some(hdr_32m), |_, _| None, |_| Some(64 << 20));
        assert_eq!(
            r_bvh_cap,
            ResolvedRootUavExtent { bytes: ROOT_UAV_MAX_EXTENT_BYTES, source: RootUavExtentSource::CompressedBvh }
        );

        // 3. Non-BVH known resource (512 KiB and 64 MiB) resolves as OtherResource and caps at 16 MiB.
        let r_res = resolve_root_uav_extent_with(va, |_| None, |_, _| Some(512 << 10), |_| Some(64 << 20));
        assert_eq!(r_res, ResolvedRootUavExtent { bytes: 512 << 10, source: RootUavExtentSource::OtherResource });
        let r_res_cap = resolve_root_uav_extent_with(va, |_| None, |_, _| Some(64 << 20), |_| Some(64 << 20));
        assert_eq!(
            r_res_cap,
            ResolvedRootUavExtent { bytes: ROOT_UAV_MAX_EXTENT_BYTES, source: RootUavExtentSource::OtherResource }
        );

        // 4. `Tile` is strictly zero-cost: NEVER invokes the extent resolver and requests only 64 KiB.
        assert_eq!([None, Some(""), Some("0"), Some("1")].map(parse_extent), [
            RootUavExtent::Bvh,
            RootUavExtent::Bvh,
            RootUavExtent::Tile,
            RootUavExtent::Whole,
        ]);
        let prev = TEST_ROOT_UAV_EXTENT_OVERRIDE.with(|c| c.replace(Some(RootUavExtent::Tile)));
        assert_eq!(root_uav_extent(), RootUavExtent::Tile);
        TEST_ROOT_UAV_EXTENT_OVERRIDE.with(|c| c.set(prev));
        let before = root_uav_telemetry_snapshot();
        let mut cache = RootViewWantCache::new();
        let mut got_off = Vec::new();
        let mut resolve_calls_off = 0usize;
        want_root_uav_bindings_with(
            &[RootViewBinding { slot: 0, kind: RootViewKind::Uav, va }],
            Path::RootView,
            (1, 0),
            false,
            &mut cache,
            |_| {
                resolve_calls_off += 1;
                r_bvh
            },
            |_, _| {},
            |_, addr, len, _| got_off.push((addr, len)),
        );
        assert_eq!(resolve_calls_off, 0, "`Tile` must never read guest headers or resolve extents");
        assert_eq!(got_off, vec![(va, ROOT_VIEW_BYTES)]);
        let mid = root_uav_telemetry_snapshot();
        assert!(mid.dispatches >= before.dispatches + 1);
        assert!(mid.root_uav_remaps >= before.root_uav_remaps + 1);

        // 5. Opt-in-ON flag invokes resolver, increments >64 KiB telemetry, and requests full resolved 256 KiB extent
        //    (cache misses because extent changed 64K -> 256K).
        let mut got_on = Vec::new();
        let mut resolve_calls_on = 0usize;
        want_root_uav_bindings_with(
            &[RootViewBinding { slot: 0, kind: RootViewKind::Uav, va }],
            Path::RootView,
            (1, 0),
            true,
            &mut cache,
            |_| {
                resolve_calls_on += 1;
                r_bvh
            },
            |_, _| {},
            |_, addr, len, _| got_on.push((addr, len)),
        );
        assert_eq!(resolve_calls_on, 1);
        assert_eq!(got_on, vec![(va, 256 << 10)]);
        let after_on = root_uav_telemetry_snapshot();
        assert!(after_on.gt64k_compressed_bvh >= mid.gt64k_compressed_bvh + 1);
        assert!(after_on.root_uav_remaps >= mid.root_uav_remaps + 1);
    }

    #[test]
    fn root_uav_header_read_falls_back_cleanly_on_noaccess_guard_and_uncommitted_pages() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION,
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE,
        };

        let hdr_256k = make_compressed_blas_hdr(256 << 10);
        unsafe {
            // Reserve 2 pages: page 0 committed RW with a valid compressed BLAS header, page 1 uncommitted.
            let base = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE, PAGE_NOACCESS);
            assert!(!base.is_null(), "VirtualAlloc(MEM_RESERVE) failed");
            let page0 = VirtualAlloc(base, 0x1000, MEM_COMMIT, PAGE_READWRITE);
            assert_eq!(page0, base, "VirtualAlloc(MEM_COMMIT) page 0 failed");
            std::ptr::copy_nonoverlapping(hdr_256k.as_ptr(), page0.cast::<u8>(), hdr_256k.len());

            let page0_va = page0 as usize as u64;
            let page1_va = (page0 as usize + 0x1000) as u64;
            assert_eq!(page0_va & 0xFF, 0);

            // 1. Committed readable page resolves CompressedBvh (256 KiB).
            let ok_res = resolve_root_uav_extent_with(
                page0_va,
                read_hdr64_from_cpu,
                |_, _| None,
                |_| Some(ROOT_UAV_MAX_EXTENT_BYTES),
            );
            assert_eq!(
                ok_res,
                ResolvedRootUavExtent {
                    bytes: 256 << 10,
                    source: RootUavExtentSource::CompressedBvh,
                }
            );

            // 2. PAGE_NOACCESS falls back cleanly to Default64K without AV.
            let mut old = 0u32;
            assert_ne!(
                VirtualProtect(page0 as *const c_void, 0x1000, PAGE_NOACCESS, &mut old),
                0,
                "VirtualProtect(PAGE_NOACCESS) failed"
            );
            assert_eq!(read_hdr64_from_cpu(page0_va), None);
            let noaccess_res = resolve_root_uav_extent_with(
                page0_va,
                read_hdr64_from_cpu,
                |_, _| None,
                |_| Some(ROOT_UAV_MAX_EXTENT_BYTES),
            );
            assert_eq!(
                noaccess_res,
                ResolvedRootUavExtent {
                    bytes: ROOT_VIEW_BYTES,
                    source: RootUavExtentSource::Default64K,
                }
            );

            // 3. PAGE_READWRITE | PAGE_GUARD falls back cleanly to Default64K without AV or consuming PAGE_GUARD.
            assert_ne!(
                VirtualProtect(
                    page0 as *const c_void,
                    0x1000,
                    PAGE_READWRITE | PAGE_GUARD,
                    &mut old,
                ),
                0,
                "VirtualProtect(PAGE_READWRITE | PAGE_GUARD) failed"
            );
            assert_eq!(read_hdr64_from_cpu(page0_va), None);
            let guard_res = resolve_root_uav_extent_with(
                page0_va,
                read_hdr64_from_cpu,
                |_, _| None,
                |_| Some(ROOT_UAV_MAX_EXTENT_BYTES),
            );
            assert_eq!(
                guard_res,
                ResolvedRootUavExtent {
                    bytes: ROOT_VIEW_BYTES,
                    source: RootUavExtentSource::Default64K,
                }
            );
            let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            assert_ne!(
                VirtualQuery(
                    page0 as *const c_void,
                    &mut mbi,
                    std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                ),
                0
            );
            assert_ne!(
                mbi.Protect & PAGE_GUARD,
                0,
                "guarded header read must not consume PAGE_GUARD"
            );

            // 4. Uncommitted (MEM_RESERVE) page 1 and unmapped low VA fall back cleanly without AV.
            assert_eq!(read_hdr64_from_cpu(page1_va), None);
            let uncomm_res = resolve_root_uav_extent_with(
                page1_va,
                read_hdr64_from_cpu,
                |_, _| None,
                |_| Some(ROOT_UAV_MAX_EXTENT_BYTES),
            );
            assert_eq!(
                uncomm_res,
                ResolvedRootUavExtent {
                    bytes: ROOT_VIEW_BYTES,
                    source: RootUavExtentSource::Default64K,
                }
            );
            assert_eq!(read_hdr64_from_cpu(0x1000), None);

            VirtualFree(base, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn root_view_slot_and_kind_preserved_across_rts0_and_split() {
        let blob = make_rts0_blob(&[1, 2, 3, 4]);
        let (layout, kinds) = console_list::layout_and_kinds_from_blob(&blob).expect("RTS0 layout+kinds");
        assert_eq!(layout.params.len(), 4);
        assert_eq!(
            kinds,
            vec![RootViewKind::Unknown, RootViewKind::Cbv, RootViewKind::Srv, RootViewKind::Uav]
        );

        let rs_raw = 0x7E57_AA10usize;
        console_list::note_root_signature(rs_raw, &blob);
        let list_a = 0x7E57_AA20usize as *mut c_void;
        let list_b = 0x7E57_AA30usize as *mut c_void;
        reset(list_a, 0x7E57_AA01, 0);
        reset(list_b, 0x7E57_AA02, 0);

        let span = (0x8_0000_0000u64, 0x1_0000_0000u64);
        let va_cbv = 0x8_0001_0000u64;
        let va_srv = 0x8_0002_0000u64;
        let va_uav = 0x8_0003_0000u64;
        unsafe {
            set_compute_root_signature(list_a, rs_raw as *mut c_void);
            set_compute_root_descriptor(list_a, 1, va_cbv);
            set_compute_root_descriptor(list_a, 2, va_srv);
            set_compute_root_uav(list_a, 3, va_uav);
        }

        // Carry root state across mid-list split (`prepare_split` -> `install_prepared_split`).
        inherit_for_split(list_a, list_b, 0x7E57_AA03);

        with(list_b, |s| {
            let mut non_uav = SmallU64::<16>::new();
            let mut uavs = SmallRootViews::<8>::new();
            collect_want_views_and_uavs_locked(s, false, span, (1, 0), Path::RootView, &mut non_uav, &mut uavs);
            assert_eq!(non_uav.as_slice(), &[va_cbv, va_srv]);
            assert_eq!(
                uavs.as_slice(),
                &[RootViewBinding { slot: 3, kind: RootViewKind::Uav, va: va_uav }]
            );
        });

        remove_state_for_test(list_a);
        remove_state_for_test(list_b);
    }
}

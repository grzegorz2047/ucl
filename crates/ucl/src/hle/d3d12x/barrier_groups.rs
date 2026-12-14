//! Command list #146 `Barrier(groups)`: a title's enhanced barriers as the PC's transitions.
//!
//! A title that names layouts instead of states makes all its transitions through this call (a
//! retail title's frame held 15 `ResourceBarrier` calls, its upscaler's, and thousands of these).
//! Answered with a UAV barrier alone, the PC's textures stayed in the state they were made in:
//! a render target was sampled without the driver ever taking it out of its compressed form, a
//! depth buffer read as a texture was never expanded, and a depth buffer the title moved into
//! unordered access never reached `depth_uav`, whose copies between a depth plane and its twin
//! hang on that transition.
//!
//! Each texture barrier becomes a legacy transition between the states its layouts stand for
//! (`state_of`), on the subresources it names, and goes the way a title's `ResourceBarrier`
//! goes (`list_x::resource_barrier_x`). A layout says where a texture is; the access bits only
//! say which uses the title makes of it there, so the states come from the layouts. A barrier to
//! the undefined layout (the title is done with what the texture holds) moves nothing; one from
//! it starts at the state the texture was last moved to here. Buffer and global barriers have no
//! layout: the UAV barrier `list_x::uav_barrier_x` sends stands for them.
//!
//! `UCL_BARRIER_GROUPS=0` turns the transitions off (the UAV barrier stays).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use super::sharded::Sharded;

/// D3D12_BARRIER_LAYOUT_UNDEFINED
const UNDEFINED: u32 = 0xFFFF_FFFF;
/// D3D12_BARRIER_SYNC_SPLIT
const SYNC_SPLIT: u32 = 0x8000_0000;
/// D3D12_BARRIER_ACCESS_COMMON / NO_ACCESS / UNORDERED_ACCESS / all write bits
const ACCESS_COMMON: u32 = D3D12_BARRIER_ACCESS_COMMON.0 as u32;
const ACCESS_NO_ACCESS: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
const ACCESS_UNORDERED_ACCESS: u32 = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
const ACCESS_WRITE_MASK: u32 = (D3D12_BARRIER_ACCESS_RENDER_TARGET.0
    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
    | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
    | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0
    | D3D12_BARRIER_ACCESS_COPY_DEST.0
    | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0
    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0
    | D3D12_BARRIER_ACCESS_VIDEO_DECODE_WRITE.0
    | D3D12_BARRIER_ACCESS_VIDEO_PROCESS_WRITE.0
    | D3D12_BARRIER_ACCESS_VIDEO_ENCODE_WRITE.0) as u32;
/// D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ
const ACCESS_DEPTH_READ: u32 = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32;

#[inline]
pub(super) fn sync_needs_barrier(sync_before: u32, sync_after: u32) -> bool {
    sync_before != 0 && sync_after != 0 && sync_after != SYNC_SPLIT
}

#[inline]
pub(super) fn access_may_write(access: u32) -> bool {
    access != ACCESS_NO_ACCESS && (access == ACCESS_COMMON || (access & ACCESS_WRITE_MASK) != 0)
}

#[inline]
pub(super) fn group_sync_access_needs_uav(
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
) -> bool {
    sync_needs_barrier(sync_before, sync_after)
        && (access_may_write(access_before) || access_may_write(access_after))
}

#[inline]
fn layout_is_uav(layout: u32) -> bool {
    matches!(layout, 3 | 20 | 26)
}

#[inline]
fn layout_is_common(layout: u32) -> bool {
    matches!(layout, 0 | 18 | 24 | 30)
}
/// D3D12_RESOURCE_STATE_*
const RENDER_TARGET: u32 = 0x4;
const UNORDERED_ACCESS: u32 = 0x8;
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;
const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;
const RESOLVE_DEST: u32 = 0x1000;
const RESOLVE_SOURCE: u32 = 0x2000;
const SHADING_RATE_SOURCE: u32 = 0x100_0000;
/// D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY, END_ONLY
const BEGIN_ONLY: u32 = 1;
const END_ONLY: u32 = 2;

/// Whether the title's barrier groups become transitions (`UCL_BARRIER_GROUPS`, on unless "0").
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("UCL_BARRIER_GROUPS").map_or(true, |v| v.trim() != "0");
        if !on {
            crate::xlog_info!("D3D12.X: UCL_BARRIER_GROUPS=0 – the title's barrier groups (#146) move no texture");
        }
        on
    })
}

/// The state the PC has a texture in where the title has it in `layout` with `access`
/// (`depth`: a depth buffer). None: the undefined layout, or one UCL does not know.
pub(super) fn state_of(layout: u32, access: u32, depth: bool) -> Option<u32> {
    // reading layouts take a depth buffer's read-only depth use with them
    let read = |s: u32| if depth && (access & ACCESS_DEPTH_READ != 0 || access & 0x8000_0000 != 0) { s | DEPTH_READ } else { s };
    Some(match layout {
        // COMMON / PRESENT, and the queues' own
        0 | 18 | 24 | 30 => 0,
        // GENERIC_READ, DIRECT_QUEUE_GENERIC_READ, COMPUTE_QUEUE_GENERIC_READ,
        // DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE
        1 | 19 | 25 | 31 => read(SHADER_RESOURCE | COPY_SOURCE),
        2 => RENDER_TARGET,
        3 | 20 | 26 => UNORDERED_ACCESS,
        4 => DEPTH_WRITE,
        // (read by the depth test and by shaders at once)
        5 => DEPTH_READ | SHADER_RESOURCE,
        6 | 21 | 27 => read(SHADER_RESOURCE),
        7 | 22 | 28 => COPY_SOURCE,
        8 | 23 | 29 => COPY_DEST,
        9 => RESOLVE_SOURCE,
        10 => RESOLVE_DEST,
        11 => SHADING_RATE_SOURCE,
        _ => return None,
    })
}

/// Inline stack capacity for [`Subresources`] before overflowing to a heap `Vec`.
pub(super) const INLINE_SUBRESOURCES: usize = 16;

/// Subresource indices returned by [`subresources`]: kept inline on the stack for the common
/// `<= 16` subresource case and overflowing to a heap `Vec` only for larger partial ranges.
#[derive(Clone, Debug)]
pub(super) enum Subresources {
    Inline { items: [u32; INLINE_SUBRESOURCES], len: u8 },
    Heap(Vec<u32>),
}

impl Subresources {
    #[inline]
    pub(super) fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { items, len } => &items[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_inline(&self) -> bool {
        matches!(self, Self::Inline { .. })
    }
}

impl std::ops::Deref for Subresources {
    type Target = [u32];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl PartialEq for Subresources {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for Subresources {}

/// The subresources a barrier's range names in a texture of `mips` levels, `array` slices and
/// `planes` planes: `range` is D3D12_BARRIER_SUBRESOURCE_RANGE (index or first level, levels,
/// first slice, slices, first plane, planes; no levels: the first word is a subresource index).
/// None: all of them.
pub(super) fn subresources(range: [u32; 6], mips: u32, array: u32, planes: u32) -> Option<Subresources> {
    let [first_mip, n_mips, first_slice, n_slices, first_plane, n_planes] = range;
    let (mips, array, planes) = (mips.max(1), array.max(1), planes.max(1));
    if n_mips == 0 {
        return (first_mip != u32::MAX && (mips * array * planes > 1)).then(|| {
            let mut items = [0u32; INLINE_SUBRESOURCES];
            items[0] = first_mip;
            Subresources::Inline { items, len: 1 }
        });
    }
    // (slices and planes of 0 are one, as the PC reads the range)
    let m = first_mip.min(mips)..first_mip.saturating_add(n_mips).min(mips);
    let s = first_slice.min(array)..first_slice.saturating_add(n_slices.max(1)).min(array);
    let p = first_plane.min(planes)..first_plane.saturating_add(n_planes.max(1)).min(planes);
    let count = m.len() * s.len() * p.len();
    if count == (mips * array * planes) as usize {
        return None;
    }
    if count <= INLINE_SUBRESOURCES {
        let mut items = [0u32; INLINE_SUBRESOURCES];
        let mut idx = 0usize;
        for plane in p {
            for slice in s.clone() {
                for mip in m.clone() {
                    items[idx] = mip + slice * mips + plane * mips * array;
                    idx += 1;
                }
            }
        }
        return Some(Subresources::Inline { items, len: idx as u8 });
    }
    let mut out = Vec::with_capacity(count);
    for plane in p {
        for slice in s.clone() {
            for mip in m.clone() {
                out.push(mip + slice * mips + plane * mips * array);
            }
        }
    }
    Some(Subresources::Heap(out))
}

/// Inline capacity for stack-backed barrier planning scratch buffers (`SmallBuf`).
pub(super) const INLINE_PLAN_ITEMS: usize = 8;

/// Stack-backed growable buffer for `Copy + Default` barrier-planning items, avoiding heap
/// allocations on the common `<= N` barrier batch while spilling transparently to a `Vec`.
#[derive(Clone, Debug)]
pub(super) enum SmallBuf<T: Copy + Default, const N: usize> {
    Inline { items: [T; N], len: usize },
    Heap(Vec<T>),
}

impl<T: Copy + Default, const N: usize> SmallBuf<T, N> {
    #[inline]
    pub(super) fn new() -> Self {
        Self::Inline { items: [T::default(); N], len: 0 }
    }

    #[inline]
    pub(super) fn with_capacity(cap: usize) -> Self {
        if cap <= N {
            Self::new()
        } else {
            Self::Heap(Vec::with_capacity(cap))
        }
    }

    #[inline]
    pub(super) fn push(&mut self, value: T) {
        match self {
            Self::Inline { items, len } => {
                if *len < N {
                    items[*len] = value;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(N.saturating_mul(2).max(1));
                    v.extend_from_slice(&items[..*len]);
                    v.push(value);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(value),
        }
    }

    #[inline]
    pub(super) fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        for item in iter {
            self.push(item);
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { items, len } => &items[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { items, len } => &mut items[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    pub(super) fn retain_mut<F: FnMut(&mut T) -> bool>(&mut self, mut f: F) {
        match self {
            Self::Inline { items, len } => {
                let mut write = 0usize;
                for read in 0..*len {
                    if f(&mut items[read]) {
                        if write != read {
                            items[write] = items[read];
                        }
                        write += 1;
                    }
                }
                *len = write;
            }
            Self::Heap(v) => v.retain_mut(f),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_inline(&self) -> bool {
        matches!(self, Self::Inline { .. })
    }
}

impl<T: Copy + Default, const N: usize> std::ops::Deref for SmallBuf<T, N> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T: Copy + Default, const N: usize> std::ops::DerefMut for SmallBuf<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

/// One texture barrier as the words of a D3D12_TEXTURE_BARRIER the PC reads it by.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Texture {
    pub sync: (u32, u32),
    pub access: (u32, u32),
    pub layout: (u32, u32),
    pub res: usize,
    pub range: [u32; 6],
}

/// What a texture is like for `transitions_of`: (depth buffer, levels, slices, planes).
pub(super) type Shape = (bool, u32, u32, u32);

/// Per-plane tracked states: `[plane 0 (colour or depth), plane 1 (stencil)]`.
pub(super) type PlaneStates = [Option<u32>; 2];

/// Which planes (up to 2) a barrier's subresource range covers.
fn touched_planes(range: [u32; 6], mips: u32, array: u32, planes: u32) -> [bool; 2] {
    let [first_mip, n_mips, _, _, first_plane, n_planes] = range;
    let (mips, array, planes) = (mips.max(1), array.max(1), planes.clamp(1, 2));
    if n_mips == 0 {
        if first_mip == u32::MAX {
            return [true, planes > 1];
        }
        let plane = first_mip / (mips * array);
        return [plane == 0, plane == 1 && planes > 1];
    }
    let p_end = first_plane.saturating_add(n_planes.max(1)).min(planes);
    [first_plane == 0 && p_end > 0, first_plane <= 1 && p_end > 1 && planes > 1]
}

/// Restrict `range` to a single plane `plane` (0 or 1) of a multi-plane texture.
fn range_for_plane(range: [u32; 6], mips: u32, array: u32, plane: u32) -> [u32; 6] {
    let [first_mip, n_mips, first_slice, n_slices, _, _] = range;
    if n_mips == 0 {
        if first_mip == u32::MAX {
            return [0, mips.max(1), 0, array.max(1), plane, 1];
        }
        return range;
    }
    [first_mip, n_mips, first_slice, n_slices, plane, 1]
}

/// The transitions (PC D3D12_RESOURCE_BARRIERs as words) of the title's texture barriers `b`:
/// `shape` gives a texture's shape (None: not a texture UCL can ask), `last` the per-plane states
/// a texture was last moved to here, and `moved` notes the per-plane state after a barrier.
#[cfg(test)]
pub(super) fn transitions_of(
    b: &[Texture],
    shape: &mut dyn FnMut(usize) -> Option<Shape>,
    last: &mut dyn FnMut(usize) -> PlaneStates,
    moved: &mut dyn FnMut(usize, usize, u32, u32),
) -> SmallBuf<[u32; 8], INLINE_PLAN_ITEMS> {
    transitions_of_with_noop(b, shape, last, moved, &mut |_| false, &mut |_| {})
}

fn transitions_of_with_noop(
    b: &[Texture],
    shape: &mut dyn FnMut(usize) -> Option<Shape>,
    last: &mut dyn FnMut(usize) -> PlaneStates,
    moved: &mut dyn FnMut(usize, usize, u32, u32),
    keep_noop: &mut dyn FnMut(usize) -> bool,
    on_unemitted: &mut dyn FnMut(usize),
) -> SmallBuf<[u32; 8], INLINE_PLAN_ITEMS> {
    let mut out = SmallBuf::with_capacity(b.len());
    for (idx, t) in b.iter().enumerate() {
        let len_before = out.len();
        'barrier: {
            if t.res == 0 {
                break 'barrier;
            }
            let Some((depth, mips, array, planes)) = shape(t.res) else { break 'barrier };
            let stride = mips.max(1) * array.max(1);
            let after = state_of(t.layout.1, t.access.1, depth);
            let explicit_before = match t.layout.0 {
                UNDEFINED => None,
                l => state_of(l, t.access.0, depth),
            };
            if t.layout.1 != UNDEFINED && after.is_none() || t.layout.0 != UNDEFINED && explicit_before.is_none() {
                unknown_layout(t.layout);
                break 'barrier;
            }
            let touched = touched_planes(t.range, mips, array, planes);
            // a barrier split over two lists: its first half ends in SYNC_SPLIT, its second starts there
            let flags = if t.sync.1 == SYNC_SPLIT { BEGIN_ONLY } else if t.sync.0 == SYNC_SPLIT { END_ONLY } else { 0 };
            let force_keep_noop = keep_noop(t.res);
            let push_range = |out: &mut SmallBuf<[u32; 8], INLINE_PLAN_ITEMS>, range: [u32; 6], before: u32, after: u32| {
                if before == after && !force_keep_noop {
                    return;
                }
                let word = |sub: u32| [0, flags, t.res as u32, (t.res as u64 >> 32) as u32, sub, before, after, 0];
                match subresources(range, mips, array, planes) {
                    None => out.push(word(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES)),
                    Some(subs) => out.extend(subs.as_slice().iter().copied().map(word)),
                }
            };
            if t.layout.0 != UNDEFINED {
                let before = explicit_before.unwrap();
                match after {
                    Some(a) => {
                        for p in 0..2 {
                            if touched[p] {
                                moved(t.res, p, a, stride);
                            }
                        }
                        push_range(&mut out, t.range, before, a);
                    }
                    // to the undefined layout: the texture stays where it is
                    None => {
                        for p in 0..2 {
                            if touched[p] {
                                moved(t.res, p, before, stride);
                            }
                        }
                    }
                }
                break 'barrier;
            }
            // from the undefined layout: start from the last tracked state of each touched plane
            let Some(a) = after else { break 'barrier };
            let prev = last(t.res);
            for p in 0..2 {
                if touched[p] {
                    moved(t.res, p, a, stride);
                }
            }
            match (touched[0], touched[1]) {
                (true, true) if prev[0] == prev[1] => {
                    if let Some(before) = prev[0] {
                        push_range(&mut out, t.range, before, a);
                    }
                }
                (true, true) => {
                    for p in 0..2 {
                        if let Some(before) = prev[p] {
                            push_range(&mut out, range_for_plane(t.range, mips, array, p as u32), before, a);
                        }
                    }
                }
                (true, false) => {
                    if let Some(before) = prev[0] {
                        push_range(&mut out, t.range, before, a);
                    }
                }
                (false, true) => {
                    if let Some(before) = prev[1] {
                        push_range(&mut out, t.range, before, a);
                    }
                }
                (false, false) => {}
            }
        }
        if out.len() == len_before {
            on_unemitted(idx);
        }
    }
    out
}

fn unknown_layout(layout: (u32, u32)) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        crate::xlog_warn!("D3D12.X: a barrier group's texture barrier between layouts {:#x} and {:#x}, one of which UCL does not know: the texture is not moved ({n} so far)", layout.0, layout.1);
    }
}

/// Per-resource tracked states (plane 0 = colour/depth, plane 1 = stencil) and plane subresource stride.
#[derive(Clone, Copy, Default)]
struct Tracked {
    states: PlaneStates,
    plane_stride: u32,
}

/// Immutable `D3D12_RESOURCE_DESC` fields needed by `plan_barriers`, cached per adopted texture
/// pointer and evicted by [`forget`] before address reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CachedTexDesc {
    pub(super) flags: u32,
    pub(super) mips: u16,
    pub(super) array: u16,
    pub(super) planes: u8,
    pub(super) format: i32,
}

impl CachedTexDesc {
    pub(super) fn from_desc(d: &D3D12_RESOURCE_DESC) -> Option<Self> {
        if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            return None;
        }
        let array = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { d.DepthOrArraySize };
        // (two planes: the depth-stencil formats R32G8X24 and R24G8 and their views)
        let planes = if matches!(d.Format.0, 19..=22 | 44..=47) { 2 } else { 1 };
        Some(Self {
            flags: d.Flags.0 as u32,
            mips: d.MipLevels,
            array,
            planes,
            format: d.Format.0,
        })
    }

    #[inline]
    pub(super) fn shape(self) -> Shape {
        let depth = (self.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32) != 0;
        (depth, u32::from(self.mips), u32::from(self.array), u32::from(self.planes))
    }

    #[inline]
    fn asked(self) -> Asked {
        Asked {
            flags: self.flags,
            subresources: u32::from(self.mips) * u32::from(self.array) * u32::from(self.planes),
            format: self.format,
        }
    }
}

/// Slot stored in [`DESC_CACHE`] per adopted resource pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DescSlot {
    /// Cached immutable texture metadata for an adopted `ID3D12Resource`.
    Cached(CachedTexDesc),
    /// Adopted resource handed out a distinct secondary COM interface pointer from
    /// `QueryInterface` (`*ppv != this`), so its final `Release` may bypass `res_release(this)`.
    /// Suppresses caching at this address until [`forget`] (final release or `real::adopt`) clears
    /// the slot.
    Uncacheable,
}

/// The per-plane state each texture was last moved to by a barrier group (the title's recording order).
static LAST: Sharded<Tracked> = Sharded::new();
/// Cached immutable texture descriptions for adopted resources (`is_adopted(res)` only).
///
/// ABA & TOCTOU safety invariants:
/// 1. Only adopted resources without distinct secondary QI pointers populate `DescSlot::Cached`.
/// 2. Every destruction / reuse path evicts strictly before address reuse (including unadopted
///    allocations):
///    - `real::res_release`: calls [`evict_desc_cache`] before the native decrement on `!last`
///      (closing the concurrent double-Release `!last && n == 0` window) and [`forget`] on
///      `n == 0` (before `late_release` or native final Release on `last == true`).
///    - `late_release::dispose_resource_final` and `vram` reserved-pool evictions: call [`forget`]
///      before native final Release.
///    - `real::adopt`: calls [`forget`] before installing the adopted vtable.
///    - `real::res_qi_override` / `adopt_if_resource`: calls [`mark_uncacheable`] whenever
///      `QueryInterface` hands out `*ppv != this`, evicting any cached entry and disabling future
///      caching at `this` until `forget`/`adopt`.
/// 3. [`FORGET_GEN`] is bumped under `res`'s `DESC_CACHE` shard lock in [`forget`],
///    [`evict_desc_cache`], and [`mark_uncacheable`]. [`resolve_tex_desc`] snapshots `FORGET_GEN`
///    before calling `adopted()` / `query()` and [`store_tex_desc`] aborts the insert under the
///    same shard lock if `FORGET_GEN` changed or the slot is `DescSlot::Uncacheable`.
static DESC_CACHE: Sharded<DescSlot> = Sharded::new();
/// Monotonic activation flag for `DESC_CACHE` (set with `SeqCst` on first miss before snapshotting
/// `FORGET_GEN`, and in `mark_uncacheable`) so `forget` / `evict_desc_cache` stay a single atomic
/// load when `#146` barriers and tear-off QIs are unused.
static DESC_CACHE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Monotonic per-shard eviction generations bumped while holding `res`'s `DESC_CACHE` shard lock.
/// Sharding avoids unrelated resource releases in other buckets aborting concurrent `DESC_CACHE` inserts.
static FORGET_GEN: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];

#[inline]
fn forget_gen_for(res: usize) -> &'static AtomicU64 {
    &FORGET_GEN[((res >> 4) ^ (res >> 12)) & 63]
}
/// Texture barriers read, and transitions made of them.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[inline]
fn cached_tex_desc(res: usize) -> Option<CachedTexDesc> {
    if !DESC_CACHE_ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    match DESC_CACHE.get(res) {
        Some(DescSlot::Cached(desc)) => Some(desc),
        Some(DescSlot::Uncacheable) | None => None,
    }
}

#[inline]
fn store_tex_desc(res: usize, desc: CachedTexDesc, gen_before: u64) {
    let _ = DESC_CACHE.insert_if(res, DescSlot::Cached(desc), |existing| {
        forget_gen_for(res).load(Ordering::Relaxed) == gen_before
            && !matches!(existing, Some(DescSlot::Uncacheable))
    });
}

/// Look up cached immutable texture metadata for `res`, falling back to `query` on miss.
/// Snapshots [`FORGET_GEN`] BEFORE calling `adopted()` / `query()`, and inserts into `DESC_CACHE`
/// ONLY when `adopted()` is `true`, `FORGET_GEN` has not changed under `res`'s shard lock, and
/// `res` is not marked `Uncacheable` (TOCTOU- and ABA-safe with zero hit-path overhead).
pub(super) fn resolve_tex_desc(
    res: usize,
    adopted: impl FnOnce() -> bool,
    query: impl FnOnce() -> Option<D3D12_RESOURCE_DESC>,
) -> Option<CachedTexDesc> {
    if res == 0 {
        return None;
    }
    if let Some(hit) = cached_tex_desc(res) {
        return Some(hit);
    }
    if !DESC_CACHE_ACTIVE.load(Ordering::Acquire) {
        DESC_CACHE_ACTIVE.store(true, Ordering::SeqCst);
    }
    let gen_before = forget_gen_for(res).load(Ordering::Acquire);
    let d = query()?;
    let cached = CachedTexDesc::from_desc(&d)?;
    if adopted() {
        store_tex_desc(res, cached, gen_before);
    }
    Some(cached)
}

/// Keep `LAST` in sync when a legacy `ResourceBarrier` transitions a tracked texture (e.g. to
/// `COMMON` before returning to enhanced barriers). No-op if the resource is not tracked.
pub(super) fn note_legacy_state(res: usize, sub: u32, after: u32) {
    if COUNTS[0].load(Ordering::Relaxed) == 0 {
        return;
    }
    let res = super::vram::castable_primary_raw_or_self(res);
    let _ = LAST.modify_if_present(res, |cur| {
        if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
            cur.states[0] = Some(after);
            if cur.states[1].is_some() {
                cur.states[1] = Some(after);
            }
        } else if cur.plane_stride > 0 {
            let p = (sub / cur.plane_stride) as usize;
            if p < 2 {
                cur.states[p] = Some(after);
            }
        }
        false
    });
}

/// Evict any `DescSlot::Cached` entry for `res` and bump [`FORGET_GEN`] under `res`'s shard lock
/// without clearing `LAST` layout state or `DescSlot::Uncacheable`. Called by `real::res_release`
/// before the native decrement on `!last` so a concurrent double-Release reaching refcount 0 never
/// leaves a stale cached descriptor across unadopted address reuse.
pub(super) fn evict_desc_cache(res: usize) {
    if res == 0 || !DESC_CACHE_ACTIVE.load(Ordering::SeqCst) {
        return;
    }
    DESC_CACHE.remove_if_and(
        res,
        |slot| matches!(slot, DescSlot::Cached(_)),
        |_| {
            forget_gen_for(res).fetch_add(1, Ordering::AcqRel);
        },
    );
}

/// Evict any cached descriptor for `res` and disable caching for `res` until [`forget`] clears it
/// (called when `QueryInterface` hands out a distinct secondary pointer `*ppv != this` whose
/// `Release` may bypass `res_release(this)`).
pub(super) fn mark_uncacheable(res: usize) {
    if res == 0 {
        return;
    }
    DESC_CACHE_ACTIVE.store(true, Ordering::SeqCst);
    DESC_CACHE.insert_and(res, DescSlot::Uncacheable, |_| {
        forget_gen_for(res).fetch_add(1, Ordering::AcqRel);
    });
}

/// The last reference of `res` goes (`real::res_release` / `late_release::dispose_resource_final`
/// / `vram` reserved-pool eviction), or a newly adopted resource claims `res` (`real::adopt`):
/// evict layout state, cached texture desc, and any `Uncacheable` mark while bumping [`FORGET_GEN`]
/// under `res`'s shard lock so concurrent inserts abort cleanly.
pub(super) fn forget(res: usize) {
    if COUNTS[0].load(Ordering::Relaxed) != 0 {
        LAST.remove(res);
    }
    if DESC_CACHE_ACTIVE.load(Ordering::SeqCst) {
        DESC_CACHE.remove_and(res, |_| {
            forget_gen_for(res).fetch_add(1, Ordering::AcqRel);
        });
    }
}

/// `state` as a texture with the PC resource flags `flags` (D3D12_RESOURCE_FLAGS) can be in it on
/// a direct list (`direct`) or a compute one: the reading states the texture or the list cannot
/// have are left out of it. None: it cannot be there at all (a render target state of a texture
/// that is none on the PC, a depth state on a compute list) – the PC refuses such a transition
/// when the list closes, and the title stops on that.
pub(super) fn legal(state: u32, flags: u32, direct: bool) -> Option<u32> {
    const ALLOW_RENDER_TARGET: u32 = 0x1;
    const ALLOW_DEPTH_STENCIL: u32 = 0x2;
    const ALLOW_UNORDERED_ACCESS: u32 = 0x4;
    const DENY_SHADER_RESOURCE: u32 = 0x8;
    let mut s = state;
    if s & RENDER_TARGET != 0 && flags & ALLOW_RENDER_TARGET == 0 || s & UNORDERED_ACCESS != 0 && flags & ALLOW_UNORDERED_ACCESS == 0 || s & DEPTH_WRITE != 0 && flags & ALLOW_DEPTH_STENCIL == 0 {
        return None;
    }
    if flags & ALLOW_DEPTH_STENCIL == 0 {
        s &= !DEPTH_READ;
    }
    if flags & DENY_SHADER_RESOURCE != 0 {
        s &= !SHADER_RESOURCE;
    }
    if !direct {
        if s & (RENDER_TARGET | DEPTH_WRITE | DEPTH_READ | RESOLVE_DEST | RESOLVE_SOURCE | SHADING_RATE_SOURCE) != 0 {
            return None;
        }
        // (PIXEL_SHADER_RESOURCE)
        s &= !0x80;
    }
    Some(s)
}

/// What `transitions` asks of a texture once: its flags, its subresources, and its format.
#[derive(Clone, Copy, Default)]
struct Asked {
    flags: u32,
    subresources: u32,
    format: i32,
}

/// Per-texture metadata tracked in parallel with `textures` in `plan_barriers` to detect any
/// `LayoutBefore == UNDEFINED` or UAV-involved texture barrier that produced no emitted transition
/// or scoped UAV barrier (forcing fail-closed `need_global_uav = true`).
#[derive(Clone, Copy, Default)]
struct TexBarrierMeta {
    res: usize,
    discard: bool,
    layout_before_undefined: bool,
    uav_involved: bool,
}

/// Result of inspecting a title's `#146 Barrier(n, groups)` call.
pub(super) struct BarrierPlan {
    /// Validated legacy transitions for explicit, unsplit, single-owner DISCARD candidates.
    pub(super) discards: Vec<[u32; 8]>,
    pub(super) transitions: SmallBuf<[u32; 8], INLINE_PLAN_ITEMS>,
    /// Texture handles requiring a same-state write-sync barrier (dropped by `transitions_of`
    /// because `before == after`, e.g., `UAV -> UAV` or `COMMON -> COMMON` write sync).
    pub(super) scoped_uav: SmallBuf<usize, INLINE_PLAN_ITEMS>,
    /// True when any `GLOBAL`/`BUFFER`/unknown/unreadable barrier group, or any unemitted
    /// `LayoutBefore == UNDEFINED` / UAV-involved texture barrier, requires a global `UAV(NULL)`.
    pub(super) need_global_uav: bool,
    /// True when at least one `#146` `TEXTURE` barrier with `LayoutBefore == UNDEFINED` or UAV
    /// involvement produced no emitted transition/scoped UAV barrier (forces `need_global_uav`).
    pub(super) had_unemitted_undefined_or_uav: bool,
    /// True when any `#146` `TEXTURE` barrier in this batch had `LayoutBefore == UNDEFINED` or UAV
    /// involvement (including multi-subresource castables kept by `force_keep_noop` whose true
    /// per-subresource state may later reconcile to `Skip { need_uav_flush: false }` in `copies.rs`,
    /// which MUST then fail closed to global `UAV(NULL)` instead of emitting 0 barriers).
    pub(super) has_undefined_or_uav_texture: bool,
    /// Diagnostic: `#146` call contained only `TEXTURE` barriers with no UAV/write-same-state needs.
    pub(super) tex_only_no_uav: bool,
    /// Diagnostic: `#146` call emitted at least one texture transition touching `UNORDERED_ACCESS`.
    pub(super) has_texture_uav_transition: bool,
    /// Conservative PC `D3D12_GLOBAL_BARRIER` synthesized from `#146` `GLOBAL`/`BUFFER` groups
    /// (or fail-closed fallback), used when `UCL_ENHANCED_BARRIERS` is active.
    pub(super) enhanced_global: Option<D3D12_GLOBAL_BARRIER>,
}

/// Fast userspace readability check for `#146` barrier structs/arrays: active stack frames between
/// the current stack pointer and the thread's stack base are guaranteed committed and readable
/// (Windows places the stack guard page strictly below the committed limit). Non-stack pointers
/// fall back to `crate::gpu::shader::readable`.
#[inline]
fn fast_readable(p: usize, len: usize) -> bool {
    if p == 0 || len == 0 {
        return false;
    }
    let Some(end) = p.checked_add(len) else {
        return false;
    };
    let sp = (&end as *const usize) as usize;
    let (mut lo, mut hi) = (0usize, 0usize);
    unsafe {
        windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut lo, &mut hi);
    }
    if p >= sp && end <= hi {
        return true;
    }
    crate::gpu::shader::readable(p, len)
}

#[inline]
fn fast_readable_slice<T>(p: *const T, count: usize) -> bool {
    let addr = p as usize;
    if addr == 0 || (addr & (std::mem::align_of::<T>() - 1)) != 0 {
        return false;
    }
    let Some(bytes) = count.checked_mul(std::mem::size_of::<T>()) else {
        return false;
    };
    fast_readable(addr, bytes)
}

/// Inspect all `n` `D3D12_BARRIER_GROUP`s at `groups` (`GLOBAL`, `BUFFER`, and `TEXTURE`) and
/// produce the legacy transitions, same-state texture UAV targets, and global-UAV requirement.
pub(super) unsafe fn plan_barriers(n: u32, groups: *const c_void, direct: bool) -> BarrierPlan {
    let fallback = || BarrierPlan {
        discards: Vec::new(),
        transitions: SmallBuf::new(),
        scoped_uav: SmallBuf::new(),
        need_global_uav: true,
        had_unemitted_undefined_or_uav: false,
        has_undefined_or_uav_texture: false,
        tex_only_no_uav: false,
        has_texture_uav_transition: false,
        enhanced_global: Some(D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_ALL,
            SyncAfter: D3D12_BARRIER_SYNC_ALL,
            AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
            AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
        }),
    };
    if !enabled() || n == 0 || groups.is_null() {
        return fallback();
    }
    let count = (n as usize).min(256);
    if !fast_readable_slice(groups as *const D3D12_BARRIER_GROUP, count) {
        return fallback();
    }
    let mut textures: SmallBuf<Texture, INLINE_PLAN_ITEMS> = SmallBuf::new();
    let mut tex_meta: SmallBuf<TexBarrierMeta, INLINE_PLAN_ITEMS> = SmallBuf::new();
    let mut has_discard = false;
    let mut scoped_uav: SmallBuf<usize, INLINE_PLAN_ITEMS> = SmallBuf::new();
    let mut need_global_uav = false;
    let mut all_textures_only = true;
    let mut any_tex_uav_or_common = false;
    let mut global_accum = super::list_x::enhanced_barriers::GlobalBarrierAccum::new();
    let mut push_scoped = |res: usize| {
        if res != 0 && !scoped_uav.contains(&res) {
            scoped_uav.push(res);
        }
    };
    for grp in std::slice::from_raw_parts(groups as *const D3D12_BARRIER_GROUP, count) {
        let nb = (grp.NumBarriers as usize).min(4096);
        if nb == 0 {
            continue;
        }
        match grp.Type {
            D3D12_BARRIER_TYPE_GLOBAL => {
                all_textures_only = false;
                let p = grp.Anonymous.pGlobalBarriers;
                if !fast_readable_slice(p, nb) {
                    need_global_uav = true;
                    global_accum.mark_fail_closed();
                    continue;
                }
                for gb in std::slice::from_raw_parts(p, nb) {
                    let sb = gb.SyncBefore.0 as u32;
                    let sa = gb.SyncAfter.0 as u32;
                    let ab = gb.AccessBefore.0 as u32;
                    let aa = gb.AccessAfter.0 as u32;
                    if buffer_or_global_entry_needs_sync(sb, sa, ab, aa) {
                        need_global_uav = true;
                        global_accum.push(sb, sa, ab, aa, false);
                    }
                }
            }
            D3D12_BARRIER_TYPE_BUFFER => {
                all_textures_only = false;
                let p = grp.Anonymous.pBufferBarriers;
                if !fast_readable_slice(p, nb) {
                    need_global_uav = true;
                    global_accum.mark_fail_closed();
                    continue;
                }
                for bb in std::slice::from_raw_parts(p, nb) {
                    let sb = bb.SyncBefore.0 as u32;
                    let sa = bb.SyncAfter.0 as u32;
                    let ab = bb.AccessBefore.0 as u32;
                    let aa = bb.AccessAfter.0 as u32;
                    if buffer_or_global_entry_needs_sync(sb, sa, ab, aa) {
                        need_global_uav = true;
                        global_accum.push(sb, sa, ab, aa, true);
                    }
                }
            }
            D3D12_BARRIER_TYPE_TEXTURE => {
                let p = grp.Anonymous.pTextureBarriers;
                if !fast_readable_slice(p, nb) {
                    need_global_uav = true;
                    global_accum.mark_fail_closed();
                    continue;
                }
                for tb in std::slice::from_raw_parts(p, nb) {
                    let r = &tb.Subresources;
                    let raw_res: usize = std::mem::transmute_copy(&tb.pResource);
                    let res = super::vram::castable_primary_raw_or_self(raw_res);
                    let sb = tb.SyncBefore.0 as u32;
                    let sa = tb.SyncAfter.0 as u32;
                    let ab = tb.AccessBefore.0 as u32;
                    let aa = tb.AccessAfter.0 as u32;
                    let raw_lb = tb.LayoutBefore.0 as u32;
                    let la = tb.LayoutAfter.0 as u32;
                    // State lives on the castable primary only; an alias's LayoutBefore does not carry
                    // layout state, so resolve its before-state from the primary's tracked state.
                    let layout_before = if raw_res != res { UNDEFINED } else { raw_lb };
                    if (layout_before != UNDEFINED && state_of(layout_before, ab, true).is_none())
                        || (la != UNDEFINED && state_of(la, aa, true).is_none())
                    {
                        need_global_uav = true;
                        global_accum.mark_fail_closed();
                    }
                    let access_has_uav = (ab | aa) & ACCESS_UNORDERED_ACCESS != 0;
                    if access_has_uav && !layout_is_uav(raw_lb) && !layout_is_uav(la) {
                        // A non-UAV legacy transition (e.g. RENDER_TARGET -> SHADER_RESOURCE or
                        // COMMON -> SHADER_RESOURCE) does not carry the UNORDERED_ACCESS state bit
                        // and cannot guarantee a UAV cache flush; fail closed to global UAV(NULL).
                        need_global_uav = true;
                        global_accum.mark_fail_closed();
                    }
                    let touches_uav_or_common = layout_is_uav(raw_lb)
                        || layout_is_uav(la)
                        || layout_is_common(raw_lb)
                        || layout_is_common(la)
                        || ab == ACCESS_COMMON
                        || aa == ACCESS_COMMON
                        || access_has_uav;
                    if touches_uav_or_common {
                        any_tex_uav_or_common = true;
                    }
                    if group_sync_access_needs_uav(sb, sa, ab, aa) {
                        let same_uav = (layout_is_uav(raw_lb) && layout_is_uav(la))
                            || (raw_lb == la && touches_uav_or_common);
                        if same_uav {
                            push_scoped(res);
                        }
                    }
                    let layout_before_undefined = raw_lb == UNDEFINED || layout_before == UNDEFINED;
                    let uav_involved = layout_is_uav(raw_lb)
                        || layout_is_uav(la)
                        || (ab | aa) & ACCESS_UNORDERED_ACCESS != 0
                        || (group_sync_access_needs_uav(sb, sa, ab, aa) && touches_uav_or_common);
                    textures.push(Texture {
                        sync: (sb, sa),
                        access: (ab, aa),
                        layout: (layout_before, la),
                        res,
                        range: [r.IndexOrFirstMipLevel, r.NumMipLevels, r.FirstArraySlice, r.NumArraySlices, r.FirstPlane, r.NumPlanes],
                    });
                    // Alias normalization also manufactures UNDEFINED. Only the original
                    // layout and flag together authorize dropping the previous contents.
                    let explicit = tb.Flags.0 == D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0;
                    if explicit {
                        static SEEN: AtomicU64 = AtomicU64::new(0);
                        let seen = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
                        if seen.is_power_of_two() {
                            crate::xlog_info!("D3D12.X: #146 DISCARD seen x{seen} (last layout {raw_lb:#x}->{la:#x}, direct={direct})");
                        }
                    }
                    let discard = explicit && direct && raw_res == res && res != 0 && raw_lb == UNDEFINED
                        && sb != SYNC_SPLIT && sa != SYNC_SPLIT
                        && ((r.NumMipLevels == 0 && matches!(r.IndexOrFirstMipLevel, 0 | u32::MAX))
                            || (r.IndexOrFirstMipLevel == 0 && r.NumMipLevels == 1
                                && r.FirstArraySlice == 0 && r.NumArraySlices == 1
                                && r.FirstPlane == 0 && r.NumPlanes == 1));
                    has_discard |= discard;
                    tex_meta.push(TexBarrierMeta {
                        discard,
                        res,
                        layout_before_undefined,
                        uav_involved,
                    });
                }
            }
            _ => {
                all_textures_only = false;
                need_global_uav = true;
                global_accum.mark_fail_closed();
            }
        }
    }
    if textures.is_empty() {
        return BarrierPlan {
            discards: Vec::new(),
            transitions: SmallBuf::new(),
            scoped_uav,
            need_global_uav,
            had_unemitted_undefined_or_uav: false,
            has_undefined_or_uav_texture: false,
            tex_only_no_uav: false,
            has_texture_uav_transition: false,
            enhanced_global: global_accum.finish(direct),
        };
    }
    let mut asked: SmallBuf<(usize, Asked), INLINE_PLAN_ITEMS> = SmallBuf::new();
    let mut unemitted_indices: SmallBuf<usize, INLINE_PLAN_ITEMS> = SmallBuf::new();
    let mut out = transitions_of_with_noop(
        &textures,
        &mut |res| {
            let desc = resolve_tex_desc(
                res,
                // `resolve_tex_desc` invokes `adopted` strictly after `query` verified
                // readability and invoked `GetDesc()`, so no duplicate `VirtualQuery` is needed.
                || super::real::is_adopted_known_readable(res as *mut c_void),
                || {
                    if !crate::gpu::shader::readable(res, 8) {
                        return None;
                    }
                    let r = res as *mut c_void;
                    Some(ID3D12Resource::from_raw_borrowed(&r)?.GetDesc())
                },
            )?;
            if !asked.iter().any(|a| a.0 == res) {
                asked.push((res, desc.asked()));
            }
            Some(desc.shape())
        },
        &mut |res| {
            LAST.get(res).map_or_else(
                || {
                    let init = super::vram::castable_primary_initial_state(res);
                    [init, None]
                },
                |t| t.states,
            )
        },
        &mut |res, plane, state, stride| {
            LAST.with(res, |cur| {
                cur.states[plane] = Some(state);
                cur.plane_stride = stride;
            });
        },
        &mut |res| super::vram::is_multisub_castable_alias(res),
        &mut |idx| unemitted_indices.push(idx),
    );
    let mut had_unemitted_undefined_or_uav = false;
    for &idx in unemitted_indices.as_slice() {
        let m = tex_meta[idx];
        // Never suppress `LayoutBefore == UNDEFINED` via recording-time `LAST`: cross-queue/order
        // differences can leave the real GPU resource in SRV/RTV/COPY_DEST/COMMON, so `UNDEFINED`
        // must always fail closed to `D3D12_GLOBAL_BARRIER`.
        if m.layout_before_undefined
            || (m.uav_involved && (m.res == 0 || !scoped_uav.contains(&m.res)))
        {
            had_unemitted_undefined_or_uav = true;
        }
    }
    out.retain_mut(|w| {
        let res = (w[2] as u64 | (w[3] as u64) << 32) as usize;
        let note_dropped = |had: &mut bool| {
            if tex_meta.iter().any(|m| {
                m.res == res
                    && (m.layout_before_undefined
                        || (m.uav_involved && !scoped_uav.contains(&res)))
            }) {
                *had = true;
            }
        };
        let Some(a) = asked.iter().find(|a| a.0 == res).map(|a| a.1) else {
            note_dropped(&mut had_unemitted_undefined_or_uav);
            return false;
        };
        if w[4] != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES && w[4] >= a.subresources {
            note_dropped(&mut had_unemitted_undefined_or_uav);
            return refused(w, a, "a subresource the texture does not have");
        }
        // Multi-subresource castable aliases track exact per-subresource states in
        // `vram::castable_alias`; single-plane `LAST` must neither falsely drop them on
        // `before == after` nor reject a compute transition when another subresource sits in a
        // direct-only state (`reconcile_castable_transition_expanded_with_target` resolves the
        // true per-subresource `before` state downstream in `copies.rs`).
        let multisub_castable = super::vram::is_multisub_castable_alias(res);
        // a depth buffer the PC gave no unordered access (`device_x::pc_resource_desc`) cannot
        // be in UNORDERED_ACCESS: one `depth_uav` keeps is taken from there by
        // `depth_uav::plan_barriers`, any other rests where that would park it
        let depth_only = a.flags & 0x2 != 0 && a.flags & 0x4 == 0;
        let kept = depth_only && super::depth_uav::kept(res);
        for i in 5..7 {
            if depth_only && w[i] == UNORDERED_ACCESS {
                if !kept {
                    w[i] = super::depth_uav::PARK;
                }
                continue;
            }
            match legal(w[i], a.flags, direct) {
                Some(s) => w[i] = s,
                None if i == 5 && multisub_castable => w[i] = 0,
                None => {
                    note_dropped(&mut had_unemitted_undefined_or_uav);
                    return refused(w, a, if direct { "a state the PC's texture cannot be in" } else { "a state a compute list cannot move a texture to or from" });
                }
            }
        }
        let keep = w[5] != w[6] || multisub_castable;
        if !keep {
            note_dropped(&mut had_unemitted_undefined_or_uav);
        }
        keep
    });
    if had_unemitted_undefined_or_uav {
        need_global_uav = true;
        global_accum.mark_fail_closed();
    }
    let enhanced_global = global_accum.finish(direct);
    let read = COUNTS[0].fetch_add(textures.len() as u64, Ordering::Relaxed) + textures.len() as u64;
    let made = COUNTS[1].fetch_add(out.len() as u64, Ordering::Relaxed) + out.len() as u64;
    if (read - textures.len() as u64).leading_zeros() != read.leading_zeros() && read >= 1024 {
        crate::xlog_info!("D3D12.X: barrier groups (#146): {read} texture barriers of the title so far, {made} transitions made of them, {} not made (the PC would refuse them)", REFUSED.load(Ordering::Relaxed));
    }
    if log_each() {
        for w in out.as_slice() {
            let res = (w[2] as u64 | (w[3] as u64) << 32) as usize;
            if let Some(a) = asked.iter().find(|a| a.0 == res).map(|a| a.1) {
                static SEEN: std::sync::Mutex<Option<std::collections::HashSet<(u32, i32, u32, u32, u32, u32, bool)>>> = std::sync::Mutex::new(None);
                let mut g = SEEN.lock().unwrap();
                let seen = g.get_or_insert_with(Default::default);
                if seen.len() < 400 && seen.insert((a.flags, a.format, w[4], w[5], w[6], w[1], direct)) {
                    crate::xlog_info!("D3D12.X: barrier groups: a transition of a kind not seen before: texture {res:#x} (flags {:#x}, format {}, {} subresources), subresource {:#x}, {:#x} → {:#x}, flags {:#x}, on a {} list", a.flags, a.format, a.subresources, w[4], w[5], w[6], w[1], if direct { "direct" } else { "compute or copy" });
                }
            }
        }
    }
    let has_undefined_or_uav_texture = tex_meta
        .iter()
        .any(|m| m.layout_before_undefined || m.uav_involved);
    let has_texture_uav_transition = out.iter().any(|w| (w[5] | w[6]) & UNORDERED_ACCESS != 0);
    let tex_only_no_uav = all_textures_only
        && !need_global_uav
        && scoped_uav.is_empty()
        && !has_texture_uav_transition
        && !any_tex_uav_or_common;
    let mut discards = Vec::new();
    if has_discard && all_textures_only {
        for w in out.as_slice() {
            let res = (w[2] as u64 | (w[3] as u64) << 32) as usize;
            let mut matching = tex_meta.iter().filter(|m| m.res == res);
            if w[1] == 0 && (w[5] == RENDER_TARGET || w[6] == RENDER_TARGET)
                && matching.next().is_some_and(|m| m.discard) && matching.next().is_none()
                && asked.iter().any(|(r, a)| *r == res && a.subresources == 1 && a.flags & 3 == 1)
            {
                discards.push(*w);
            }
        }
    }
    BarrierPlan {
        discards,
        transitions: out,
        scoped_uav,
        need_global_uav,
        had_unemitted_undefined_or_uav,
        has_undefined_or_uav_texture,
        tex_only_no_uav,
        has_texture_uav_transition,
        enhanced_global,
    }
}

/// Transitions not made: the PC would refuse them.
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// A transition that is not made (false, for `retain_mut`).
fn refused(w: &[u32; 8], a: Asked, why: &str) -> bool {
    let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        crate::xlog_warn!("D3D12.X: barrier groups: a transition of a texture (flags {:#x}, format {}, {} subresources) not made – {why}: subresource {:#x}, {:#x} → {:#x} ({n} so far)", a.flags, a.format, a.subresources, w[4], w[5], w[6]);
    }
    false
}

/// `UCL_BARRIER_LOG=1`: each kind of transition made, once.
fn log_each() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_BARRIER_LOG").is_ok_and(|v| v.trim() == "1"))
}

/// Whether a `#146` `GLOBAL` or `BUFFER` barrier entry requires synchronization.
/// Includes execution-only `ACCESS_NO_ACCESS` entries when `sync_needs_barrier(sb, sa)` is true,
/// shared between `plan_barriers` and `list_x::copies::try_plan_slot146_scoped_buffers` so the
/// scoped buffer planner can never drop an entry that `plan_barriers` expects to synchronize.
#[inline]
pub(crate) fn buffer_or_global_entry_needs_sync(sb: u32, sa: u32, ab: u32, aa: u32) -> bool {
    group_sync_access_needs_uav(sb, sa, ab, aa)
        || (sync_needs_barrier(sb, sa) && (ab == ACCESS_NO_ACCESS || aa == ACCESS_NO_ACCESS))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod tests_hotpath {
    use super::*;
    use std::sync::atomic::AtomicU32;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    #[test]
    fn fast_readable_accepts_stack_and_rejects_invalid_low_pointers() {
        let local = [0u64; 8];
        assert!(fast_readable(local.as_ptr() as usize, std::mem::size_of_val(&local)));
        assert!(!fast_readable(0, 8));
        assert!(!fast_readable(local.as_ptr() as usize, 0));
        assert!(!fast_readable(0x1000, 8));
    }

    static DESC_CACHE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn plan_barriers_adopted_desc_cache_hit_skips_get_desc_and_evicts_on_forget() {
        let _guard = DESC_CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        #[repr(C)]
        struct CountingTex {
            vt: *const usize,
            calls: AtomicU32,
        }
        unsafe extern "system" fn get_desc(
            this: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            (*this.cast::<CountingTex>()).calls.fetch_add(1, Ordering::SeqCst);
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 128,
                Height: 128,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            });
            out
        }

        let mut vt = Box::new([0usize; 16]);
        vt[10] = get_desc as usize;
        let vt_addr = vt.as_ptr() as usize;
        super::super::real::register_test_ext_vtable(vt_addr);

        let tex = Box::new(CountingTex { vt: vt.as_ptr(), calls: AtomicU32::new(0) });
        let raw = &*tex as *const CountingTex as usize;
        let ptr = raw as *mut c_void;
        forget(raw);

        let make_grp = |tb: &D3D12_TEXTURE_BARRIER| D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: tb },
        };

        unsafe {
            let tb = D3D12_TEXTURE_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC(0x100),
                SyncAfter: D3D12_BARRIER_SYNC(0x100),
                AccessBefore: D3D12_BARRIER_ACCESS(0x4),
                AccessAfter: D3D12_BARRIER_ACCESS(0x80),
                LayoutBefore: D3D12_BARRIER_LAYOUT(2), // RENDER_TARGET
                LayoutAfter: D3D12_BARRIER_LAYOUT(6),  // SHADER_RESOURCE
                pResource: std::mem::ManuallyDrop::new(Some(ID3D12Resource::from_raw(ptr))),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    ..Default::default()
                },
                Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
            };
            let grp = make_grp(&tb);

            // Miss populates sharded DESC_CACHE via lock-free `is_adopted_known_readable`.
            let p1 = plan_barriers(1, &grp as *const _ as *const c_void, true);
            assert_eq!(p1.transitions.len(), 1);
            assert_eq!(tex.calls.load(Ordering::SeqCst), 1);

            // Second barrier hits DESC_CACHE without invoking GetDesc or is_adopted.
            let p2 = plan_barriers(1, &grp as *const _ as *const c_void, true);
            assert_eq!(p2.transitions.len(), 1);
            assert_eq!(tex.calls.load(Ordering::SeqCst), 1);

            // Eviction forces a re-query on the next barrier.
            evict_desc_cache(raw);
            let p3 = plan_barriers(1, &grp as *const _ as *const c_void, true);
            assert_eq!(p3.transitions.len(), 1);
            assert_eq!(tex.calls.load(Ordering::SeqCst), 2);

            let mut tb = tb;
            tb.LayoutBefore = D3D12_BARRIER_LAYOUT(-1);
            tb.AccessBefore = D3D12_BARRIER_ACCESS(0x80000000u32 as _);
            let inspect = |t: &D3D12_TEXTURE_BARRIER, direct| {
                forget(raw);
                LAST.with(raw, |state| state.states[0] = Some(4)); // tracked RT
                plan_barriers(1, &make_grp(t) as *const _ as *const c_void, direct)
            };
            assert!(inspect(&tb, true).discards.is_empty());
            tb.Flags = D3D12_TEXTURE_BARRIER_FLAGS(1);
            let flagged = inspect(&tb, true);
            assert_eq!(flagged.transitions.len(), 1);
            assert_eq!(flagged.discards.len(), 1, "lost explicit DISCARD");
            assert_eq!(flagged.discards[0], flagged.transitions[0]);
            assert!(inspect(&tb, false).discards.is_empty());
            tb.Subresources = D3D12_BARRIER_SUBRESOURCE_RANGE {
                NumMipLevels: 1, NumArraySlices: 1, NumPlanes: 1, ..Default::default()
            };
            assert_eq!(inspect(&tb, true).discards.len(), 1);
            tb.Subresources.FirstArraySlice = 1;
            assert!(inspect(&tb, true).discards.is_empty());
            tb.Subresources.FirstArraySlice = 0;
            tb.SyncAfter = D3D12_BARRIER_SYNC(SYNC_SPLIT as _);
            assert!(inspect(&tb, true).discards.is_empty());
            tb.SyncAfter = D3D12_BARRIER_SYNC(0x100);
            tb.LayoutBefore = D3D12_BARRIER_LAYOUT(2);
            assert!(inspect(&tb, true).discards.is_empty());
        }

        forget(raw);
        super::super::real::unregister_test_ext_vtable(vt_addr);
    }

    #[test]
    fn sharded_desc_cache_spreads_keys_and_forgets_independently() {
        let _guard = DESC_CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let make_desc = |mips: u16| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            MipLevels: mips,
            DepthOrArraySize: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let keys: Vec<usize> = (0..128).map(|i| 0x7E57_D000 + i * 0x40).collect();
        for &k in &keys {
            forget(k);
        }
        for (i, &k) in keys.iter().enumerate() {
            let d = resolve_tex_desc(k, || true, || Some(make_desc((i % 7 + 1) as u16))).unwrap();
            assert_eq!(d.mips, (i % 7 + 1) as u16);
        }
        // Evicting even keys must leave odd keys cached.
        for (i, &k) in keys.iter().enumerate() {
            if i % 2 == 0 {
                forget(k);
            }
        }
        for (i, &k) in keys.iter().enumerate() {
            if i % 2 == 1 {
                let hit = resolve_tex_desc(
                    k,
                    || panic!("odd key must stay cached"),
                    || panic!("odd key must stay cached"),
                )
                .unwrap();
                assert_eq!(hit.mips, (i % 7 + 1) as u16);
            } else {
                let mut queried = false;
                let _ = resolve_tex_desc(k, || true, || {
                    queried = true;
                    Some(make_desc(9))
                });
                assert!(queried, "forgotten even key must re-query");
            }
        }
        for &k in &keys {
            forget(k);
        }
    }
}

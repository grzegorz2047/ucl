//! Root arguments of console code, bound when it dispatches with a translated pipeline.
//!
//! A translated console shader reads its root arguments the console's way (user SGPRs s4…,
//! the rest from a table at s[0:1]: `console_list::user_data`) and memory through UCL's
//! shader ABI (u0 io, u1 res, u2… unified memory). So on a command list of console code the
//! compute root signature and root arguments are kept here – packed by the root signature's
//! layout – instead of going to the PC list, and each Dispatch with a translated pipeline
//! binds the ABI root signature, writes the user SGPRs (`io`) and the argument table to
//! unified memory and dispatches. That memory stays until the list's allocator is reset.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use super::console_list::{self, Layout, Param, RootViewKind};
use crate::gpu::recomp::pso::TwoPassDraw;

const INLINE_ROOT_CONSTANTS: usize = 16;

#[derive(Clone)]
enum RootWords {
    Inline { words: [u32; INLINE_ROOT_CONSTANTS], len: u8 },
    Heap(Vec<u32>),
}

impl RootWords {
    #[inline]
    fn from_slice(src: &[u32]) -> Self {
        if src.len() <= INLINE_ROOT_CONSTANTS {
            let mut words = [0u32; INLINE_ROOT_CONSTANTS];
            words[..src.len()].copy_from_slice(src);
            Self::Inline { words, len: src.len() as u8 }
        } else {
            Self::Heap(src.to_vec())
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { words, len } => &words[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    fn as_ptr(&self) -> *const u32 {
        self.as_slice().as_ptr()
    }

    #[cfg(test)]
    #[inline]
    fn is_inline(&self) -> bool {
        matches!(self, Self::Inline { .. })
    }
}

#[derive(Clone)]
enum PcGfxOp {
    Table(u32, u64),
    Constant(u32, u32, u32),
    Constants(u32, RootWords, u32),
    Cbv(u32, u64),
    Srv(u32, u64),
    Uav(u32, u64),
}

impl PcGfxOp {
    const KIND_TABLE: usize = 0;
    const KIND_CBV: usize = 1;
    const KIND_SRV: usize = 2;
    const KIND_UAV: usize = 3;

    #[inline]
    fn keyed_slot(&self) -> Option<(usize, u32)> {
        match *self {
            Self::Table(i, _) => Some((Self::KIND_TABLE, i)),
            Self::Cbv(i, _) => Some((Self::KIND_CBV, i)),
            Self::Srv(i, _) => Some((Self::KIND_SRV, i)),
            Self::Uav(i, _) => Some((Self::KIND_UAV, i)),
            Self::Constant(..) | Self::Constants(..) => None,
        }
    }
}

/// Recorded PC graphics root bindings replayed only if an untranslated PC pipeline draws.
///
/// Keyed bindings (`Table`/`Cbv`/`Srv`/`Uav` for root parameter index `< 64`) update in amortized
/// O(1) via a 4x64-bit presence bitmask and inline position table instead of `Vec::retain`, while
/// preserving exact D3D12 replay order (re-setting a keyed parameter replaces its prior entry and
/// moves it to the end; `Constant`/`Constants` append in call order).
struct PcGfxOps {
    entries: Vec<Option<PcGfxOp>>,
    live: usize,
    last_live: usize,
    present: [u64; 4],
    pos: [[u16; 64]; 4],
    has_overflow: bool,
}

impl Default for PcGfxOps {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            live: 0,
            last_live: usize::MAX,
            present: [0; 4],
            pos: [[0; 64]; 4],
            has_overflow: false,
        }
    }
}

impl Clone for PcGfxOps {
    fn clone(&self) -> Self {
        if self.live == 0 {
            return Self::default();
        }
        let mut out = Self::default();
        out.entries.reserve_exact(self.live);
        for op in self.iter() {
            let idx = out.entries.len();
            if let Some((kind, param)) = op.keyed_slot() {
                if param < 64 && idx < u16::MAX as usize {
                    out.present[kind] |= 1u64 << param;
                    out.pos[kind][param as usize] = idx as u16;
                } else {
                    out.has_overflow = true;
                }
            }
            out.entries.push(Some(op.clone()));
        }
        out.live = out.entries.len();
        out.last_live = out.live.saturating_sub(1);
        out
    }
}

impl PcGfxOps {
    #[inline]
    fn clear(&mut self) {
        self.entries.clear();
        self.live = 0;
        self.last_live = usize::MAX;
        self.present = [0; 4];
        self.has_overflow = false;
    }

    #[cfg(test)]
    #[inline]
    fn len(&self) -> usize {
        self.live
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = &PcGfxOp> {
        self.entries.iter().filter_map(Option::as_ref)
    }

    #[inline]
    fn iter_mut(&mut self) -> impl Iterator<Item = &mut PcGfxOp> {
        self.entries.iter_mut().filter_map(Option::as_mut)
    }

    #[inline]
    fn maybe_compact(&mut self) {
        if self.entries.len() >= 64
            && (self.entries.len() >= self.live.saturating_mul(2).saturating_add(32)
                || self.entries.len() >= u16::MAX as usize)
        {
            self.compact();
        }
    }

    fn compact(&mut self) {
        let mut write = 0usize;
        self.present = [0; 4];
        self.has_overflow = false;
        for read in 0..self.entries.len() {
            if let Some(slot) = self.entries[read].as_ref().map(PcGfxOp::keyed_slot) {
                if let Some((kind, param)) = slot {
                    if param < 64 && write < u16::MAX as usize {
                        self.present[kind] |= 1u64 << param;
                        self.pos[kind][param as usize] = write as u16;
                    } else {
                        self.has_overflow = true;
                    }
                }
                if write != read {
                    self.entries[write] = self.entries[read].take();
                }
                write += 1;
            }
        }
        self.entries.truncate(write);
        debug_assert_eq!(write, self.live);
        self.last_live = if write == 0 { usize::MAX } else { write - 1 };
    }

    #[inline]
    fn set_keyed(&mut self, kind: usize, param: u32, op: PcGfxOp) {
        if param < 64 {
            let bit = 1u64 << param;
            if (self.present[kind] & bit) != 0 {
                let old_pos = self.pos[kind][param as usize] as usize;
                if old_pos == self.last_live {
                    self.entries[old_pos] = Some(op);
                    return;
                }
                self.entries[old_pos] = None;
                self.live -= 1;
                self.present[kind] &= !bit;
            } else if self.has_overflow {
                if self.tombstone_or_replace_slow(kind, param, &op) {
                    return;
                }
            }
            self.maybe_compact();
            let new_pos = self.entries.len();
            self.entries.push(Some(op));
            self.live += 1;
            self.last_live = new_pos;
            if new_pos < u16::MAX as usize {
                self.present[kind] |= bit;
                self.pos[kind][param as usize] = new_pos as u16;
            } else {
                self.has_overflow = true;
            }
            return;
        }
        if self.tombstone_or_replace_slow(kind, param, &op) {
            return;
        }
        self.maybe_compact();
        let new_pos = self.entries.len();
        self.entries.push(Some(op));
        self.live += 1;
        self.last_live = new_pos;
        self.has_overflow = true;
    }

    #[cold]
    fn tombstone_or_replace_slow(&mut self, kind: usize, param: u32, op: &PcGfxOp) -> bool {
        let mut found = None;
        for (idx, slot) in self.entries.iter().enumerate() {
            if slot.as_ref().and_then(PcGfxOp::keyed_slot) == Some((kind, param)) {
                found = Some(idx);
                break;
            }
        }
        if let Some(old_pos) = found {
            if old_pos == self.last_live {
                self.entries[old_pos] = Some(op.clone());
                return true;
            }
            self.entries[old_pos] = None;
            self.live -= 1;
        }
        false
    }

    #[inline]
    fn set_table(&mut self, i: u32, handle: u64) {
        self.set_keyed(PcGfxOp::KIND_TABLE, i, PcGfxOp::Table(i, handle));
    }

    #[inline]
    fn set_cbv(&mut self, i: u32, va: u64) {
        self.set_keyed(PcGfxOp::KIND_CBV, i, PcGfxOp::Cbv(i, va));
    }

    #[inline]
    fn set_srv(&mut self, i: u32, va: u64) {
        self.set_keyed(PcGfxOp::KIND_SRV, i, PcGfxOp::Srv(i, va));
    }

    #[inline]
    fn set_uav(&mut self, i: u32, va: u64) {
        self.set_keyed(PcGfxOp::KIND_UAV, i, PcGfxOp::Uav(i, va));
    }

    #[inline]
    fn push_constant(&mut self, i: u32, value: u32, offset: u32) {
        self.maybe_compact();
        let new_pos = self.entries.len();
        self.entries.push(Some(PcGfxOp::Constant(i, value, offset)));
        self.live += 1;
        self.last_live = new_pos;
    }

    #[inline]
    fn push_constants(&mut self, i: u32, words: RootWords, offset: u32) {
        self.maybe_compact();
        let new_pos = self.entries.len();
        self.entries.push(Some(PcGfxOp::Constants(i, words, offset)));
        self.live += 1;
        self.last_live = new_pos;
    }
}

impl IntoIterator for PcGfxOps {
    type Item = PcGfxOp;
    type IntoIter = std::iter::Flatten<std::vec::IntoIter<Option<PcGfxOp>>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter().flatten()
    }
}

#[cfg(test)]
impl std::ops::Index<usize> for PcGfxOps {
    type Output = PcGfxOp;

    fn index(&self, index: usize) -> &Self::Output {
        if self.entries.len() == self.live {
            self.entries[index].as_ref().expect("live PcGfxOp")
        } else {
            self.iter().nth(index).expect("PcGfxOps index out of bounds")
        }
    }
}

/// Cached UMA argument-table slot for the current recording's spilled root arguments (`args[inline..]`).
/// Reused across consecutive draws/stages/dispatches whenever `inline`, `args.len()`, and the spilled
/// bytes are unchanged since the previous bind on the same command list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CachedTable {
    inline: usize,
    args_len: usize,
    table_at: usize,
}

/// Cached `want_root_views` result for the current root arguments, view generation, and `gpu_view_demand::Path`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CachedWant {
    vw_gen: (u64, u64),
    path: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GfxWantSlot {
    vw_gen: Option<(u64, u64)>,
    /// Per-root-parameter dirty bitmask for `param_index < 64` (bit `i` set => root descriptor
    /// slot `i` changed 64 KiB tile span since this path's last collection at `vw_gen`).
    dirty_mask: u64,
    full_dirty: bool,
}

impl GfxWantSlot {
    #[inline]
    fn mark_slot_dirty(&mut self, i: u32) -> bool {
        if self.vw_gen.is_none() {
            return false;
        }
        if i < 64 {
            let bit = 1u64 << i;
            let was_clean = (self.dirty_mask & bit) == 0 && !self.full_dirty;
            self.dirty_mask |= bit;
            was_clean
        } else {
            let was_clean = !self.full_dirty;
            self.full_dirty = true;
            was_clean
        }
    }

    #[cfg(test)]
    #[inline]
    fn is_clean(&self) -> bool {
        self.vw_gen.is_some() && !self.full_dirty && self.dirty_mask == 0
    }
}

/// Per-`gpu_view_demand::Path` graphics root-view cache so alternating between ordinary draws
/// (`Path::RootView`) and two-pass mesh stages (`Path::MeshStage`) never evicts each other,
/// and updating a single root descriptor re-checks only that dirty slot instead of rescanning
/// every graphics root descriptor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GfxWantCache {
    root_view: GfxWantSlot,
    mesh_stage: GfxWantSlot,
    other: Option<CachedWant>,
}

impl GfxWantCache {
    #[inline]
    fn mark_slot_dirty(&mut self, i: u32) -> bool {
        let a = self.root_view.mark_slot_dirty(i);
        let b = self.mesh_stage.mark_slot_dirty(i);
        let c = self.other.take().is_some();
        a || b || c
    }

    #[cfg(test)]
    fn is_some(&self) -> bool {
        self.root_view.is_clean() || self.mesh_stage.is_clean() || self.other.is_some()
    }

    #[cfg(test)]
    fn is_none(&self) -> bool {
        !self.is_some()
    }
}

/// Stack-backed collector for root-view GPU addresses gathered under a bind-state lock so
/// `gpu_view_demand::want` always runs after releasing the lock.
enum SmallU64<const N: usize> {
    Inline { items: [u64; N], len: usize },
    Heap(Vec<u64>),
}

impl<const N: usize> SmallU64<N> {
    #[inline]
    fn new() -> Self {
        Self::Inline { items: [0; N], len: 0 }
    }

    #[inline]
    fn push(&mut self, value: u64) {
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
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Inline { items, len } => &items[..*len],
            Self::Heap(heap) => heap.as_slice(),
        }
    }
}

/// Cached PC-side root signature pointer and `[u64; 4]` static UMA window VAs (slots `2..6`)
/// currently bound on the native PC command list for one pipeline side (compute or graphics).
/// Invalidated on `Reset`, `ClearState`, mid-list split, `Close`, `ExecuteBundle`, and any
/// non-ABI `Set{Compute,Graphics}RootSignature` (title PC graphics ops, two-pass stages,
/// deferred runs, clamp/guard/slicer/D24Convert helpers).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CachedPcRootState {
    pub(super) rs: usize,
    pub(super) windows: [u64; 4],
    pub(super) windows_valid: bool,
}

/// Per-slot runtime root descriptor kind overrides (`0..64` inline, overflow in `Vec`),
/// preserving `(slot, kind)` across root updates and mid-list splits even when `RTS0` metadata
/// is unavailable.
#[derive(Clone, Debug, PartialEq, Eq)]
struct RootSlotKinds {
    inline: [u8; 64],
    overflow: Vec<(u32, RootViewKind)>,
}

impl Default for RootSlotKinds {
    fn default() -> Self {
        Self { inline: [0; 64], overflow: Vec::new() }
    }
}

impl RootSlotKinds {
    #[inline]
    fn clear(&mut self) {
        self.inline.fill(0);
        self.overflow.clear();
    }

    #[inline]
    fn decode(v: u8) -> RootViewKind {
        match v {
            1 => RootViewKind::Cbv,
            2 => RootViewKind::Srv,
            3 => RootViewKind::Uav,
            _ => RootViewKind::Unknown,
        }
    }

    #[inline]
    fn get(&self, slot: u32) -> RootViewKind {
        if slot < 64 {
            Self::decode(self.inline[slot as usize])
        } else {
            self.overflow.iter().find(|&&(s, _)| s == slot).map_or(RootViewKind::Unknown, |&(_, k)| k)
        }
    }

    #[inline]
    fn set(&mut self, slot: u32, kind: RootViewKind) {
        if slot < 64 {
            self.inline[slot as usize] = kind as u8;
        } else if let Some(entry) = self.overflow.iter_mut().find(|(s, _)| *s == slot) {
            entry.1 = kind;
        } else if kind != RootViewKind::Unknown {
            self.overflow.push((slot, kind));
        }
    }
}

/// Pure parser for `UCL_RECORD_TABLE_TARGETS`: opt-in, default OFF.
fn parse_record_table_targets(env: Option<&str>) -> bool {
    matches!(
        env.map(str::trim),
        Some(v) if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    )
}

/// Opt-in switch for recording descriptor-table targets into `list_x::target_uses`
/// (`UCL_RECORD_TABLE_TARGETS=1|on|true` enables it; default OFF).
fn record_table_targets_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_record_table_targets(std::env::var("UCL_RECORD_TABLE_TARGETS").ok().as_deref())
    })
}

static TABLE_TARGET_HITS: AtomicU64 = AtomicU64::new(0);
static TABLE_TARGET_MISSES: AtomicU64 = AtomicU64::new(0);
static TABLE_TARGET_SCAN_NS: AtomicU64 = AtomicU64::new(0);
static TABLE_TARGET_RECORDED: AtomicU64 = AtomicU64::new(0);

/// Cumulative `(hits, misses, scan_ns, recorded)` counters for descriptor-table target recording.
pub fn table_target_stats_snapshot() -> (u64, u64, u64, u64) {
    (
        TABLE_TARGET_HITS.load(Ordering::Relaxed),
        TABLE_TARGET_MISSES.load(Ordering::Relaxed),
        TABLE_TARGET_SCAN_NS.load(Ordering::Relaxed),
        TABLE_TARGET_RECORDED.load(Ordering::Relaxed),
    )
}

/// Per-recording cache key for descriptor-table target recording.
/// Invalidated on Reset, ClearState, and every recording split (never carried in `PreparedSplit`);
/// avoids re-reading descriptor-heap memory on steady-state draws/dispatches.
#[derive(Clone, Copy, Default)]
struct TableTargetCache {
    valid: bool,
    layout_ptr: usize,
    offsets_hash: u64,
    view_gen: u64,
}

impl TableTargetCache {
    #[inline]
    fn matches(&self, layout_ptr: usize, offsets_hash: u64, view_gen: u64) -> bool {
        self.valid
            && self.layout_ptr == layout_ptr
            && self.offsets_hash == offsets_hash
            && self.view_gen == view_gen
    }

    #[inline]
    fn clear(&mut self) {
        self.valid = false;
        self.layout_ptr = 0;
        self.offsets_hash = 0;
        self.view_gen = 0;
    }
}

#[inline]
fn table_offsets_key(layout: Option<&Layout>, args: &[u8]) -> (usize, u64) {
    let Some(layout) = layout else { return (0, 0) };
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut tables = 0u32;
    for p in &layout.params {
        if let Param::Table { at } = *p {
            let at = at as usize;
            if let Some(b) = args.get(at..at + 4) {
                let off = u32::from_le_bytes(b.try_into().unwrap());
                if off != 0 {
                    h ^= (at as u64) << 32 | off as u64;
                    h = h.wrapping_mul(0x100_0000_01b3);
                    tables += 1;
                }
            }
        }
    }
    if tables == 0 {
        return (0, 0);
    }
    (layout as *const Layout as usize, h)
}

#[derive(Default)]
struct State {
    // Per physical recording. No resource address survives Reset or a recording split.
    reads_indirect: bool,
    root_uavs: u64,
    indirect_inputs: Vec<(u64, u8)>,
    /// Coalesced page-aligned `(va, bytes)` console ranges bound via root CBV/SRV/UAV descriptors
    /// and root descriptor tables on this recording so cooled write-watch blocks are rechecked at
    /// submit time.
    sparse_reads: Vec<(usize, usize)>,
    /// Per-recording direct-mapped dedup cache of `(handle_u32 | (slots << 32))` descriptor tables
    /// already inspected for buffer V# backing ranges.
    recent_table_reads: [u64; 32],
    layout: Option<Arc<Layout>>,
    layout_kinds: Option<Arc<Vec<RootViewKind>>>,
    layout_table_slots: Option<Arc<Vec<u16>>>,
    slot_kinds: RootSlotKinds,
    args: Vec<u8>,
    /// the graphics root signature's layout and arguments
    layout_gfx: Option<Arc<Layout>>,
    layout_kinds_gfx: Option<Arc<Vec<RootViewKind>>>,
    layout_table_slots_gfx: Option<Arc<Vec<u16>>>,
    slot_kinds_gfx: RootSlotKinds,
    args_gfx: Vec<u8>,
    /// the title's graphics root signature (a PC object), bound before a draw with an
    /// untranslated pipeline – created with it – since SetGraphicsRootSignature binds nothing
    rs_gfx: usize,
    /// graphics root bindings replayed for untranslated PC pipelines
    pc_gfx_ops: PcGfxOps,
    pso: usize,
    /// Retained nonblocking decision for `pso`.
    resolution: Option<super::pso_async::PipelineResolution>,
    /// 32-bit addresses of the view heap and the sampler heap set (0: none)
    heaps: [u32; 2],
    /// Bit-inverted console `#142` quad sample mask (`!mask`, default `0` = all 64 bits enabled).
    quad_sample_mask_inv: u64,
    /// the PC allocator (native backing, `native_backing`) this recording is on (`alloc_pool`:
    /// not always the title's allocator)
    allocator: usize,
    /// unified memory of this recording (io, argument tables)
    uma: Vec<usize>,
    /// where the next draw's io and argument table go (blocks in `uma`)
    arena: crate::gpu::uma::Arena,
    /// cached UMA table slots (`args[inline..]`) for compute, graphics ABI, and two-pass MS stages
    cached_table: Option<CachedTable>,
    cached_table_gfx: Option<CachedTable>,
    cached_table_ms: Option<CachedTable>,
    /// cached zeroed 256 B dummy `u1` (`res`) UMA slot reused across all ABI draws/dispatches in
    /// this recording (0 = not allocated yet; cleared when the recording/arena resets)
    cached_res_at: usize,
    /// cached `want_root_views` generation/path marks for compute and graphics root descriptors
    cached_want: Option<CachedWant>,
    cached_want_gfx: GfxWantCache,
    /// per-recording invalidation cache keys (compute and graphics: layout pointer + table offsets hash + view write gen)
    table_targets_compute: TableTargetCache,
    table_targets_gfx: TableTargetCache,
    /// cached active PC root signature pointer and static UMA window VAs (`views[2..6]`) on the
    /// native PC command list, tracked separately for compute and graphics
    pc_root_compute: CachedPcRootState,
    pc_root_gfx: CachedPcRootState,
    /// a heap of views is bound (`list_x::ensure_view_heap`), and what that call said (the shared
    /// view heap is bound: `list_x::note_shared_view_heap_use`)
    heap_bound: bool,
    shared_view_bound: bool,
    /// whether `list_x::note_shared_view_heap_use` has already been called in the current recording
    /// segment (cleared on every recording/heap/kickoff/split invalidation)
    shared_view_noted: bool,
    /// allocation identity (`NativeGeneration::identity()`) of the last pinned `NativeGeneration`
    /// already recorded in `list_x::record_native_generation` for the current recording segment
    last_pinned_gen: usize,
    /// cached translated graphics PSO metadata `(gen_identity, real_pso, rs_raw)` valid while
    /// `gen_identity != 0` matches the current pinned `NativeGeneration`
    cached_gfx_pso: (usize, usize, usize),
    /// cached translated compute PSO metadata `(gen_identity, real_pso, rs_raw, user_sgprs)` valid
    /// while `gen_identity != 0` matches the current pinned `NativeGeneration` and `root == 0`
    cached_cs_pso: (usize, usize, usize, Option<u32>),
    /// Native `ID3D12PipelineState*` currently bound on the underlying PC command list
    /// (`0` = unknown / invalidated, forcing the next ABI bind to call `SetPipelineState`).
    pc_bound_pso: usize,
    /// Base native `ID3D12PipelineState*` that `pc_bound_pso` is a `RSSetDepthBiasX` derived
    /// fallback variant of (`0` when `pc_bound_pso` is not a derived depth-bias fallback).
    pc_bound_derived_for_base: usize,
    shared: Option<Arc<Shared>>,
    shared_refused: bool,
    res_buf: Option<TwoPassBuf>,
    res_retired: Vec<TwoPassBuf>,
    res_marks: Vec<(usize, ID3D12Fence, u64)>,
    res_untracked: bool,
    fb_uses: Vec<(usize, u32, u32, Arc<()>)>,
    /// rewritten indirect arguments (`scratch_args`): the block (and its bytes), its bytes in
    /// use, the bytes of blocks this recording took, and the current block's history id
    scratch: Option<(ID3D12Resource, u64)>,
    scratch_id: u64,
    scratch_used: u64,
    scratch_taken: u64,
    /// `scratch` was left in INDIRECT_ARGUMENT by the last two-pass ExecuteIndirect (only with
    /// `two_pass_batch`; otherwise it goes back to COMMON after each)
    scratch_in_args: bool,
    /// the record regions a mesh pass may still be reading, with no UAV barrier on the records
    /// since (`two_pass_plan`; only with `two_pass_batch`)
    record_open: Option<u8>,
    /// two-pass draws deferred to `flush_two_pass` (`two_pass_defer`) and the title's pipeline
    /// sets between them, in the title's order
    deferred: Vec<RunItem>,
    deferred_draw_count: usize,
    deferred_has_two_pass: bool,
    /// the records of deferred draws: a region each from the start (`batch_region`), and whether
    /// the mesh passes of the last run may still read them (no barrier after them)
    batch_buf: Option<TwoPassBuf>,
    batch_used: u64,
    batch_open: bool,
    /// recording sequence number and raw two-pass buffer pointers referenced by ExecuteIndirect
    /// notes (`UCL_DRED_EI=1`, diagnostic only)
    serial: u64,
    ei_refs: Vec<usize>,
}

mod two_pass_buffers;
use two_pass_buffers::*;
pub(super) use two_pass_buffers::{sample_scratch_pressure, two_pass_counts, two_pass_submitted};

mod two_pass_holders;
use two_pass_holders::*;
pub(super) use two_pass_holders::{HolderReport, check_counts, note_kickoff_kept_state, report_for};

mod shared_queues;
use shared_queues::*;
pub(super) use shared_queues::{forget_counted_direct_queue, note_title_direct_queue_created, note_title_direct_queue_seen, resolve_shared_unknown_mark};

mod shared_records;
use shared_records::*;
pub(super) use shared_records::{forget_two_pass_queue_log, with_shared_two_pass_submit_opt};
#[cfg(test)]
pub(super) use shared_records::{lock_warp_tests_for_test, make_and_let_go_two_pass_for_test};

mod free_buffers;
use free_buffers::*;
pub(super) use free_buffers::{drain_free_res, release_allocator_res, trim_free_res};

mod states;
use states::*;
pub use states::activity;
pub use states::draws_including_pc;
pub(super) use states::{
    clear_after_copy_barrier_fallback, clear_after_legacy_uav_barrier, clear_rt_ds_dirty,
    clear_uav_dirty, clear_uma_uav_dirty, has_list_uav_write, is_legacy_uav_only, is_rt_ds_dirty,
    is_uav_dirty, is_uma_uav_dirty, last_global_barrier, mark_rt_ds_dirty, mark_uav_dirty,
    note_last_global_barrier, reset_uav_dirty,
};
#[cfg(feature = "pipeline-resolution-bench")]
pub use states::BindStateBench;

fn native_backing(list: *mut c_void, allocator: usize) -> usize {
    if allocator == 0 {
        0
    } else {
        super::alloc_pool::recording_backing(list as usize)
            .unwrap_or_else(|| super::alloc_pool::current(allocator))
    }
}

/// The list was created or reset onto `allocator` with `initial_pso`: the previous
/// recording's memory is the previous native backing's until that backing is reset, and
/// pipeline and root signature state reset per D3D12 `CreateCommandList` / `Reset` semantics.
pub(super) fn reset(list: *mut c_void, allocator: usize, initial_pso: usize) {
    super::tiny_uav_probe::list_reset(list as usize);
    super::hdr_target_scan::list_reset(list as usize);
    let resolution = super::pso_async::begin_pipeline_resolution(initial_pso);
    install_reset(list, allocator, initial_pso, resolution);
}

fn install_reset(
    list: *mut c_void,
    allocator: usize,
    initial_pso: usize,
    resolution: Option<super::pso_async::PipelineResolution>,
) {
    let backing = native_backing(list, allocator);
    clear_chain_synced(list);
    let (old, old_serial, blocks, res_bufs, res_marks, res_untracked, had_fb, old_shared, old_resolution) = with(list, |s| {
        let old = std::mem::replace(&mut s.allocator, backing);
        let old_serial = std::mem::replace(&mut s.serial, next_recording_serial());
        s.ei_refs.clear();
        s.reads_indirect = false;
        s.indirect_inputs.clear();
        s.sparse_reads.clear();
        s.recent_table_reads.fill(0);
        s.table_targets_compute.clear();
        s.table_targets_gfx.clear();
        s.root_uavs = 0;
        s.arena = Default::default();
        s.invalidate_root_caches();
        s.heap_bound = false;
        s.pso = initial_pso;
        let old_resolution = std::mem::replace(&mut s.resolution, resolution);
        s.layout = None;
        s.layout_kinds = None;
        s.layout_table_slots = None;
        s.slot_kinds.clear();
        s.args.clear();
        s.layout_gfx = None;
        s.layout_kinds_gfx = None;
        s.layout_table_slots_gfx = None;
        s.slot_kinds_gfx.clear();
        s.args_gfx.clear();
        s.table_targets_compute.clear();
        s.table_targets_gfx.clear();
        s.rs_gfx = 0;
        s.pc_gfx_ops.clear();
        s.heaps = [0; 2];
        s.quad_sample_mask_inv = 0;
        // (the scratch blocks are in `res_retired` already)
        (s.scratch, s.scratch_id, s.scratch_used, s.scratch_taken, s.scratch_in_args, s.record_open) = (None, 0, 0, 0, false, None);
        let old_shared = s.shared.take();
        s.shared_refused = false;
        let mut res_bufs = std::mem::take(&mut s.res_retired);
        if let Some(b) = s.res_buf.take() {
            res_bufs.push(b);
        }
        res_bufs.extend(s.end_batch());
        let res_marks = std::mem::take(&mut s.res_marks);
        let res_untracked = std::mem::take(&mut s.res_untracked);
        let had_fb = !s.fb_uses.is_empty();
        s.fb_uses.clear();
        (old, old_serial, std::mem::take(&mut s.uma), res_bufs, res_marks, res_untracked, had_fb, old_shared, old_resolution)
    });
    if !res_bufs.is_empty() || !res_marks.is_empty() || res_untracked || had_fb || old_shared.is_some() {
        untrack_two_pass_list(list as usize);
    }
    drop(old_shared);
    unmark_deferring(list);
    console_list::hold_until_reset(old, blocks);
    retire_recording_res_for(list as usize, old_serial, old, res_bufs, res_marks, res_untracked);
    drop(old_resolution);
    reset_uav_dirty(list);
}

impl State {
    #[inline]
    fn invalidate_compute_caches(&mut self) {
        self.cached_table = None;
        self.cached_want = None;
    }

    #[inline]
    fn invalidate_gfx_caches(&mut self) {
        self.cached_table_gfx = None;
        self.cached_table_ms = None;
        self.cached_want_gfx = GfxWantCache::default();
    }

    #[inline]
    fn invalidate_pc_root_compute(&mut self) {
        self.pc_root_compute = CachedPcRootState::default();
    }

    #[inline]
    fn invalidate_pc_root_gfx(&mut self) {
        self.pc_root_gfx = CachedPcRootState::default();
    }

    #[inline]
    fn invalidate_pc_root_both(&mut self) {
        self.pc_root_compute = CachedPcRootState::default();
        self.pc_root_gfx = CachedPcRootState::default();
        self.shared_view_noted = false;
        self.last_pinned_gen = 0;
        self.cached_gfx_pso = (0, 0, 0);
        self.cached_cs_pso = (0, 0, 0, None);
        self.pc_bound_pso = 0;
        self.pc_bound_derived_for_base = 0;
    }

    #[inline]
    fn invalidate_root_caches(&mut self) {
        self.invalidate_compute_caches();
        self.invalidate_gfx_caches();
        self.invalidate_pc_root_both();
        self.cached_res_at = 0;
    }

    #[inline]
    fn effective_root_kind(&self, gfx: bool, slot: u32) -> RootViewKind {
        let runtime = if gfx { self.slot_kinds_gfx.get(slot) } else { self.slot_kinds.get(slot) };
        if runtime != RootViewKind::Unknown {
            return runtime;
        }
        let from_layout = if gfx { &self.layout_kinds_gfx } else { &self.layout_kinds };
        if let Some(k) = from_layout.as_deref().and_then(|ks| ks.get(slot as usize).copied()) {
            if k != RootViewKind::Unknown {
                return k;
            }
        }
        if !gfx && slot < 64 && (self.root_uavs & (1u64 << slot)) != 0 {
            return RootViewKind::Uav;
        }
        RootViewKind::Unknown
    }

    fn put_arg_bytes(&mut self, gfx: bool, i: u32, offset: u32, bytes: &[u8]) {
        self.put_arg_bytes_with_kind(gfx, i, offset, bytes, None);
    }

    fn put_arg_bytes_with_kind(
        &mut self,
        gfx: bool,
        i: u32,
        offset: u32,
        bytes: &[u8],
        kind: Option<RootViewKind>,
    ) {
        let old_kind = self.effective_root_kind(gfx, i);
        if let Some(k) = kind {
            if gfx {
                self.slot_kinds_gfx.set(i, k);
            } else {
                self.slot_kinds.set(i, k);
            }
        }
        let new_kind = self.effective_root_kind(gfx, i);
        let kind_changed = old_kind != new_kind;
        let (layout, args) = if gfx { (&self.layout_gfx, &mut self.args_gfx) } else { (&self.layout, &mut self.args) };
        let Some((at, limit, is_descriptor)) = layout.as_ref().and_then(|l| l.params.get(i as usize)).and_then(|p| match *p {
            Param::Constants { at, count } => {
                let end = (at as usize).checked_add((count as usize).checked_mul(4)?)?;
                let start = (at as usize).checked_add((offset as usize).checked_mul(4)?)?;
                Some((start, end, false))
            }
            Param::Descriptor { at } => Some((at as usize, (at as usize).checked_add(8)?, true)),
            Param::Table { at } => Some((at as usize, (at as usize).checked_add(4)?, false)),
        }) else {
            return;
        };
        let Some(end) = at.checked_add(bytes.len()) else {
            return;
        };
        let write_end = end.min(limit);
        if write_end > at {
            if let Some(t) = args.get_mut(at..write_end) {
                let src = &bytes[..write_end - at];
                let is_uav = old_kind == RootViewKind::Uav || new_kind == RootViewKind::Uav;
                if t == src {
                    if is_descriptor && kind_changed {
                        let invalidated = if gfx {
                            self.cached_want_gfx.mark_slot_dirty(i)
                        } else {
                            self.cached_want.take().is_some()
                        };
                        if is_uav && invalidated {
                            note_root_uav_cache_invalidation();
                        }
                    }
                    return;
                }
                let keep_want = if is_descriptor
                    && !is_uav
                    && !kind_changed
                    && src.len() == 8
                    && t.len() == 8
                    && !super::gpu_view_demand::has_reach_override()
                {
                    let old_va = u64::from_le_bytes(t[..8].try_into().unwrap());
                    let new_va = u64::from_le_bytes(src[..8].try_into().unwrap());
                    let span = root_view_demand::view_span();
                    (span.1 != 0 && !in_span(span, old_va) && !in_span(span, new_va))
                        || (old_va != 0 && new_va != 0 && same_root_view_tile_span(old_va, new_va))
                } else {
                    false
                };
                t.copy_from_slice(src);
                if gfx {
                    if is_descriptor && !keep_want {
                        let invalidated = self.cached_want_gfx.mark_slot_dirty(i);
                        if is_uav && invalidated {
                            note_root_uav_cache_invalidation();
                        }
                    }
                    if self.cached_table_gfx.is_some_and(|c| write_end > c.inline) {
                        self.cached_table_gfx = None;
                    }
                    if self.cached_table_ms.is_some_and(|c| write_end > c.inline) {
                        self.cached_table_ms = None;
                    }
                } else {
                    if is_descriptor && !keep_want {
                        let invalidated = self.cached_want.take().is_some();
                        if is_uav && invalidated {
                            note_root_uav_cache_invalidation();
                        }
                    }
                    if self.cached_table.is_some_and(|c| write_end > c.inline) {
                        self.cached_table = None;
                    }
                }
            }
        }
    }

    fn put_arg_words(&mut self, gfx: bool, i: u32, offset: u32, words: &[u32]) {
        if words.is_empty() {
            return;
        }
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `words` is a valid slice of initialized `u32`s whose byte length fits in `isize::MAX`.
            let bytes = unsafe {
                std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words))
            };
            self.put_arg_bytes(gfx, i, offset, bytes);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for (k, &w) in words.iter().enumerate() {
                self.put_arg_bytes(gfx, i, offset.saturating_add(k as u32), &w.to_le_bytes());
            }
        }
    }

    /// The deferred draws of a recording that ends without them (a Reset without a Close, a
    /// list let go): dropped, and the buffer of their records for the caller to hold.
    fn end_batch(&mut self) -> Option<TwoPassBuf> {
        self.deferred.clear();
        self.deferred_draw_count = 0;
        self.deferred_has_two_pass = false;
        (self.batch_used, self.batch_open) = (0, false);
        self.batch_buf.take()
    }
}

pub(super) struct PreparedNativePipeline {
    original: usize,
    raw: usize,
    resolution: Option<super::pso_async::PipelineResolution>,
    generation: Option<super::pso_async::NativeGeneration>,
    poison_on_commit: bool,
}

impl PreparedNativePipeline {
    pub(super) fn new(original: usize) -> Self {
        Self::from_resolution(original, super::pso_async::begin_pipeline_resolution(original))
    }

    fn from_resolution(
        original: usize,
        resolution: Option<super::pso_async::PipelineResolution>,
    ) -> Self {
        use super::pso_async::{NativePipelineBindMode, NativePipelineChoice};
        let choice = resolution.as_ref().map(|r| r.select_for_native_bind(NativePipelineBindMode::ForBind));
        let (raw, generation, poison_on_commit) = match choice {
            Some(NativePipelineChoice::Exact { raw, generation }) => (raw, Some(generation), false),
            Some(NativePipelineChoice::InitialFallback { raw, .. }) => (raw, None, false),
            Some(NativePipelineChoice::Unavailable) => {
                (0, None, !resolution.as_ref().unwrap().unavailable_is_emission_guarded())
            }
            None => (original, None, false),
        };
        Self { original, raw, resolution, generation, poison_on_commit }
    }

    pub(super) fn raw(&self) -> usize { self.raw }

    pub(super) fn record_generation(self, list: usize) {
        super::list_x::record_native_generation(list, self.generation);
        if self.poison_on_commit {
            super::list_x::poison_recording(list);
        }
    }

    pub(super) fn commit(self, list: *mut c_void, allocator: usize) {
        super::list_x::record_native_generation(list as usize, self.generation);
        install_reset(list, allocator, self.original, self.resolution);
        if self.poison_on_commit {
            super::list_x::poison_recording(list as usize);
        }
    }
}

/// `ClearState(pso)`: resets pipeline and root-argument state back to creation defaults
/// with `pso` bound, keeping the current recording's allocator and UMA arena intact.
#[cfg(test)]
pub(super) fn clear_state(list: *mut c_void, pso: usize) {
    let resolution = super::pso_async::begin_pipeline_resolution(pso);
    install_clear_state(list, pso, resolution);
}

fn install_clear_state(
    list: *mut c_void,
    pso: usize,
    resolution: Option<super::pso_async::PipelineResolution>,
) {
    let old_resolution = with(list, |s| {
        s.heap_bound = false;
        s.root_uavs = 0;
        s.invalidate_root_caches();
        s.pso = pso;
        let old_resolution = std::mem::replace(&mut s.resolution, resolution);
        s.layout = None;
        s.layout_kinds = None;
        s.layout_table_slots = None;
        s.slot_kinds.clear();
        s.args.clear();
        s.layout_gfx = None;
        s.layout_kinds_gfx = None;
        s.layout_table_slots_gfx = None;
        s.slot_kinds_gfx.clear();
        s.args_gfx.clear();
        s.table_targets_compute.clear();
        s.table_targets_gfx.clear();
        s.rs_gfx = 0;
        s.pc_gfx_ops.clear();
        s.heaps = [0; 2];
        s.quad_sample_mask_inv = 0;
        old_resolution
    });
    drop(old_resolution);
}

/// Allocation-bearing root state captured before a mid-list split commits. Preparation also
/// transfers the reserved destination's old UMA ownership (and retires its previous recording's
/// two-pass buffers and deferred run), so installation cannot allocate.
pub(super) struct PreparedSplit {
    to: usize,
    root_uavs: u64,
    allocator: usize,
    layout: Option<Arc<Layout>>,
    layout_kinds: Option<Arc<Vec<RootViewKind>>>,
    layout_table_slots: Option<Arc<Vec<u16>>>,
    slot_kinds: RootSlotKinds,
    args: Vec<u8>,
    layout_gfx: Option<Arc<Layout>>,
    layout_kinds_gfx: Option<Arc<Vec<RootViewKind>>>,
    layout_table_slots_gfx: Option<Arc<Vec<u16>>>,
    slot_kinds_gfx: RootSlotKinds,
    args_gfx: Vec<u8>,
    rs_gfx: usize,
    pc_gfx_ops: PcGfxOps,
    pso: usize,
    resolution: Option<super::pso_async::PipelineResolution>,
    heaps: [u32; 2],
    quad_sample_mask_inv: u64,
    sparse_reads: Vec<(usize, usize)>,
}

impl PreparedSplit {
    /// Native Reset may borrow only an already-owned exact generation. A retained asynchronous
    /// pipeline which is not ready starts the continuation with no PSO and binds at emission.
    pub(super) fn initial_pipeline(&self) -> (usize, Option<super::pso_async::NativeGeneration>) {
        initial_pipeline_for_reset(self.pso, self.resolution.as_ref())
    }
}

fn initial_pipeline_for_reset(
    pso: usize,
    resolution: Option<&super::pso_async::PipelineResolution>,
) -> (usize, Option<super::pso_async::NativeGeneration>) {
    match resolution {
        Some(resolution) => resolution.ready_for_reset().map_or((0, None), |(raw, pin)| (raw, Some(pin))),
        None => (pso, None),
    }
}

/// Exact retained initial pipeline for Reset after a recording is submitted. This snapshots the
/// bind identity before waiting on no work and never resolves the title's reusable address.
pub(super) fn initial_pipeline(list: *mut c_void) -> (usize, Option<super::pso_async::NativeGeneration>) {
    let (pso, resolution) = with(list, |s| (s.pso, s.resolution.clone()));
    initial_pipeline_for_reset(pso, resolution.as_ref())
}

/// Carry bound pipeline and root-signature / root-argument state from `from` to `to` across a
/// deferred mid-list split (`to` records into `allocator` with its own fresh UMA arena while
/// `from` retains its previously allocated blocks until `allocator` resets): the part that
/// allocates and retires, before the split commits (`install_prepared_split` stores it).
pub(super) fn prepare_split(from: *mut c_void, to: *mut c_void, allocator: usize) -> PreparedSplit {
    let backing = native_backing(to, allocator);
    let (
        layout,
        layout_kinds,
        layout_table_slots,
        slot_kinds,
        args,
        layout_gfx,
        layout_kinds_gfx,
        layout_table_slots_gfx,
        slot_kinds_gfx,
        args_gfx,
        rs_gfx,
        pc_gfx_ops,
        pso,
        resolution,
        heaps,
        root_uavs,
        quad_sample_mask_inv,
        sparse_reads,
    ) = with(from, |s| {
        (
            s.layout.clone(),
            s.layout_kinds.clone(),
            s.layout_table_slots.clone(),
            s.slot_kinds.clone(),
            s.args.clone(),
            s.layout_gfx.clone(),
            s.layout_kinds_gfx.clone(),
            s.layout_table_slots_gfx.clone(),
            s.slot_kinds_gfx.clone(),
            s.args_gfx.clone(),
            s.rs_gfx,
            s.pc_gfx_ops.clone(),
            s.pso,
            s.resolution.clone(),
            s.heaps,
            s.root_uavs,
            s.quad_sample_mask_inv,
            s.sparse_reads.clone(),
        )
    });
    let (old, old_serial, blocks, res_bufs, res_marks, res_untracked, had_fb, old_shared) = with(to, |s| {
        let old = std::mem::replace(&mut s.allocator, 0);
        let old_serial = std::mem::replace(&mut s.serial, next_recording_serial());
        s.ei_refs.clear();
        s.reads_indirect = false;
        s.indirect_inputs.clear();
        s.sparse_reads.clear();
        s.recent_table_reads.fill(0);
        s.table_targets_compute.clear();
        s.table_targets_gfx.clear();
        s.root_uavs = 0;
        s.arena = Default::default();
        s.invalidate_root_caches();
        s.heap_bound = false;
        // the two-pass record buffers and argument scratch of `to`'s previous recording, as in
        // `reset`: the GPU may still read them, so the new one takes fresh ones
        (s.scratch, s.scratch_id, s.scratch_used, s.scratch_taken, s.scratch_in_args, s.record_open) = (None, 0, 0, 0, false, None);
        let old_shared = s.shared.take();
        s.shared_refused = false;
        let mut res_bufs = std::mem::take(&mut s.res_retired);
        if let Some(b) = s.res_buf.take() {
            res_bufs.push(b);
        }
        res_bufs.extend(s.end_batch());
        let res_marks = std::mem::take(&mut s.res_marks);
        let res_untracked = std::mem::take(&mut s.res_untracked);
        let had_fb = !s.fb_uses.is_empty();
        s.fb_uses.clear();
        (old, old_serial, std::mem::take(&mut s.uma), res_bufs, res_marks, res_untracked, had_fb, old_shared)
    });
    if !res_bufs.is_empty() || !res_marks.is_empty() || res_untracked || had_fb || old_shared.is_some() {
        untrack_two_pass_list(to as usize);
    }
    drop(old_shared);
    unmark_deferring(to);
    console_list::hold_until_reset(old, blocks);
    retire_recording_res_for(to as usize, old_serial, old, res_bufs, res_marks, res_untracked);
    reset_uav_dirty(to);
    PreparedSplit {
        to: to as usize,
        allocator: backing,
        layout,
        layout_kinds,
        layout_table_slots,
        slot_kinds,
        args,
        layout_gfx,
        layout_kinds_gfx,
        layout_table_slots_gfx,
        slot_kinds_gfx,
        args_gfx,
        rs_gfx,
        pc_gfx_ops,
        pso,
        resolution,
        heaps,
        root_uavs,
        quad_sample_mask_inv,
        sparse_reads,
    }
}

/// Install a preflighted split state without cloning or growing the state map.
pub(super) fn install_prepared_split(prepared: PreparedSplit) {
    let PreparedSplit {
        to,
        allocator,
        layout,
        layout_kinds,
        layout_table_slots,
        slot_kinds,
        args,
        layout_gfx,
        layout_kinds_gfx,
        layout_table_slots_gfx,
        slot_kinds_gfx,
        args_gfx,
        rs_gfx,
        pc_gfx_ops,
        pso,
        resolution,
        heaps,
        root_uavs,
        quad_sample_mask_inv,
        sparse_reads,
    } = prepared;
    let entry = STATES.get(to).expect("prepared split destination state");
    let old_resolution = {
        let mut s = entry.state.lock().unwrap();
        debug_assert_eq!(s.allocator, 0);
        debug_assert!(s.uma.is_empty());
        s.allocator = allocator;
        s.root_uavs = root_uavs;
        s.layout = layout;
        s.layout_kinds = layout_kinds;
        s.layout_table_slots = layout_table_slots;
        s.slot_kinds = slot_kinds;
        s.args = args;
        s.layout_gfx = layout_gfx;
        s.layout_kinds_gfx = layout_kinds_gfx;
        s.layout_table_slots_gfx = layout_table_slots_gfx;
        s.slot_kinds_gfx = slot_kinds_gfx;
        s.args_gfx = args_gfx;
        s.rs_gfx = rs_gfx;
        s.pc_gfx_ops = pc_gfx_ops;
        s.pso = pso;
        s.heaps = heaps;
        s.quad_sample_mask_inv = quad_sample_mask_inv;
        s.sparse_reads = sparse_reads;
        s.table_targets_compute.clear();
        s.table_targets_gfx.clear();
        s.recent_table_reads.fill(0);
        s.invalidate_root_caches();
        std::mem::replace(&mut s.resolution, resolution)
    };
    entry.uma_uav_dirty.store(true, Ordering::Release);
    entry.rt_ds_dirty.store(true, Ordering::Release);
    drop(old_resolution);
}

/// The title changed what descriptor heaps the list has: they are looked at again.
pub(super) fn heaps_changed(list: *mut c_void) {
    with(list, |s| {
        s.heap_bound = false;
        s.shared_view_noted = false;
    });
}

/// Invalidate per-recording caches and reset `uav_dirty` to `true` when `list` resets on PC
/// without necessarily creating a brand-new `BindEntry`.
pub(super) fn invalidate_caches_if_present(list: *mut c_void) {
    with_if_present(list, |s| {
        s.heap_bound = false;
        s.invalidate_root_caches();
    });
    clear_chain_synced(list);
    reset_uav_dirty(list);
}

/// Invalidate cached root argument tables / view wants on `Close` without inserting a `BindEntry`.
pub(super) fn invalidate_root_caches_if_present(list: *mut c_void) {
    with_if_present(list, |s| s.invalidate_root_caches());
}

/// Invalidate the cached PC root signature and static UMA windows for one side (`gfx = true` for
/// graphics, `false` for compute) whenever a non-ABI root signature or root slot is bound directly
/// on the PC command list. Also clears `pc_bound_pso` since helper passes switch pipelines.
pub(in crate::hle::d3d12x) fn invalidate_pc_root_cache(list: *mut c_void, gfx: bool) {
    with_if_present(list, |s| {
        s.pc_bound_pso = 0;
        s.pc_bound_derived_for_base = 0;
        if gfx {
            s.invalidate_pc_root_gfx();
        } else {
            s.invalidate_pc_root_compute();
        }
    });
}

/// Update the tracked native `ID3D12PipelineState*` last bound on `list` if it has a `BindEntry`.
pub(in crate::hle::d3d12x) fn set_pc_bound_pso_if_present(list: *mut c_void, pso: usize) {
    with_if_present(list, |s| {
        s.pc_bound_pso = pso;
        s.pc_bound_derived_for_base = 0;
    });
}

/// Record that `derived` is currently bound on `list` as a `RSSetDepthBiasX` fallback variant
/// for its base native PSO so consecutive ABI binds for that base do not clobber the override.
pub(in crate::hle::d3d12x) fn set_pc_bound_derived_pso_if_present(
    list: *mut c_void,
    fallback_base: usize,
    derived: usize,
) {
    with_if_present(list, |s| {
        if derived == 0 {
            s.pc_bound_pso = 0;
            s.pc_bound_derived_for_base = 0;
        } else {
            let base = if s.pc_bound_derived_for_base != 0 {
                s.pc_bound_derived_for_base
            } else if s.pc_bound_pso != 0 {
                s.pc_bound_pso
            } else {
                fallback_base
            };
            s.pc_bound_derived_for_base = base;
            s.pc_bound_pso = derived;
        }
    });
}

/// Invalidate both compute and graphics PC root signature / UMA window caches on `list`.
pub(in crate::hle::d3d12x) fn invalidate_pc_root_cache_both(list: *mut c_void) {
    with_if_present(list, |s| s.invalidate_pc_root_both());
}

#[inline]
unsafe fn ensure_view_heap_cached_with(
    this: *mut c_void,
    ensure: impl FnOnce(*mut c_void) -> super::list_x::EnsureViewHeapResult,
) -> bool {
    if let Some(shared) = with(this, |s| s.heap_bound.then_some(s.shared_view_bound)) {
        return shared;
    }
    let res = ensure(this);
    if res.cacheable {
        with(this, |s| {
            s.heap_bound = true;
            s.shared_view_bound = res.shared_view_bound;
        });
    }
    res.shared_view_bound
}

/// Ensure the shared view/sampler descriptor heaps are bound on `this`, caching the result on
/// `State::heap_bound` only once the bound heap set is settled (`cacheable == true`) until
/// `heaps_changed` / reset / clear-state / split invalidates it.
unsafe fn ensure_view_heap_cached(this: *mut c_void) -> bool {
    ensure_view_heap_cached_with(this, |list| super::list_x::ensure_view_heap(list))
}

/// Collect non-UAV root-view GPU addresses into `out_non_uav` and active root-UAV `(slot, kind, va)`
/// bindings into `out_uavs` while holding `BindEntry::state`. Non-UAV slots retain cached delta
/// scanning; root UAVs are ALWAYS extracted with `(slot, kind, va)` so checked extent resolution,
/// `(kind, vw_gen, va, extent)` caching, and `gpu_view_demand` run strictly outside the state lock
/// without dropping length or overwriting with fixed 64 KiB.
fn collect_want_views_and_uavs_locked(
    s: &mut State,
    gfx: bool,
    span: (u64, u64),
    vw_gen: (u64, u64),
    path: super::gpu_view_demand::Path,
    out_non_uav: &mut SmallU64<16>,
    out_uavs: &mut SmallRootViews<8>,
) {
    if span.1 == 0 {
        return;
    }
    if let Some(l) = if gfx { s.layout_gfx.as_deref() } else { s.layout.as_deref() } {
        let args = if gfx { &s.args_gfx } else { &s.args };
        for (slot, p) in l.params.iter().enumerate() {
            if let Param::Descriptor { at } = *p {
                if s.effective_root_kind(gfx, slot as u32) == RootViewKind::Uav {
                    let at = at as usize;
                    if let Some(bytes) = args.get(at..at + 8) {
                        let va = u64::from_le_bytes(bytes.try_into().unwrap());
                        if in_span(span, va) {
                            out_uavs.push(RootViewBinding {
                                slot: slot as u32,
                                kind: RootViewKind::Uav,
                                va,
                            });
                        }
                    }
                }
            }
        }
    }
    if gfx {
        let slot_copy = match path {
            super::gpu_view_demand::Path::RootView => Some(s.cached_want_gfx.root_view),
            super::gpu_view_demand::Path::MeshStage => Some(s.cached_want_gfx.mesh_stage),
            _ => None,
        };
        if let Some(slot) = slot_copy {
            if slot.vw_gen == Some(vw_gen) && !slot.full_dirty {
                let mut dirty = slot.dirty_mask;
                if dirty == 0 {
                    return;
                }
                if let Some(l) = s.layout_gfx.as_deref() {
                    while dirty != 0 {
                        let idx = dirty.trailing_zeros() as usize;
                        dirty &= dirty - 1;
                        if let Some(&Param::Descriptor { at }) = l.params.get(idx) {
                            if s.effective_root_kind(true, idx as u32) == RootViewKind::Uav {
                                continue;
                            }
                            let at = at as usize;
                            if let Some(bytes) = s.args_gfx.get(at..at + 8) {
                                let va = u64::from_le_bytes(bytes.try_into().unwrap());
                                if in_span(span, va) {
                                    out_non_uav.push(va);
                                }
                            }
                        }
                    }
                }
                match path {
                    super::gpu_view_demand::Path::RootView => s.cached_want_gfx.root_view.dirty_mask = 0,
                    super::gpu_view_demand::Path::MeshStage => s.cached_want_gfx.mesh_stage.dirty_mask = 0,
                    _ => {}
                }
                return;
            }
            if let Some(l) = s.layout_gfx.as_deref() {
                for (idx, p) in l.params.iter().enumerate() {
                    if let Param::Descriptor { at } = *p {
                        if s.effective_root_kind(true, idx as u32) == RootViewKind::Uav {
                            continue;
                        }
                        let at = at as usize;
                        if let Some(bytes) = s.args_gfx.get(at..at + 8) {
                            let va = u64::from_le_bytes(bytes.try_into().unwrap());
                            if in_span(span, va) {
                                out_non_uav.push(va);
                            }
                        }
                    }
                }
            }
            let slot = match path {
                super::gpu_view_demand::Path::RootView => &mut s.cached_want_gfx.root_view,
                super::gpu_view_demand::Path::MeshStage => &mut s.cached_want_gfx.mesh_stage,
                _ => unreachable!(),
            };
            slot.vw_gen = Some(vw_gen);
            slot.dirty_mask = 0;
            slot.full_dirty = false;
        } else {
            let target = CachedWant { vw_gen, path: path as u8 };
            if s.cached_want_gfx.other == Some(target) {
                return;
            }
            if let Some(l) = s.layout_gfx.as_deref() {
                for (idx, p) in l.params.iter().enumerate() {
                    if let Param::Descriptor { at } = *p {
                        if s.effective_root_kind(true, idx as u32) == RootViewKind::Uav {
                            continue;
                        }
                        let at = at as usize;
                        if let Some(bytes) = s.args_gfx.get(at..at + 8) {
                            let va = u64::from_le_bytes(bytes.try_into().unwrap());
                            if in_span(span, va) {
                                out_non_uav.push(va);
                            }
                        }
                    }
                }
            }
            s.cached_want_gfx.other = Some(target);
        }
    } else {
        let target = CachedWant { vw_gen, path: path as u8 };
        if s.cached_want == Some(target) {
            return;
        }
        if let Some(l) = s.layout.as_deref() {
            for (idx, p) in l.params.iter().enumerate() {
                if let Param::Descriptor { at } = *p {
                    if s.effective_root_kind(false, idx as u32) == RootViewKind::Uav {
                        continue;
                    }
                    let at = at as usize;
                    if let Some(bytes) = s.args.get(at..at + 8) {
                        let va = u64::from_le_bytes(bytes.try_into().unwrap());
                        if in_span(span, va) {
                            out_non_uav.push(va);
                        }
                    }
                }
            }
        }
        s.cached_want = Some(target);
    }
}

/// Collect root-view GPU addresses from `s` into `out` (to be passed to `gpu_view_demand::want` after
/// releasing the bind-state lock) unless already checked for the current root args, view
/// generation, and `path`. Call only after all fallible arena allocations for the bind succeed.
fn collect_want_views_locked(
    s: &mut State,
    gfx: bool,
    span: (u64, u64),
    vw_gen: (u64, u64),
    path: super::gpu_view_demand::Path,
    out: &mut SmallU64<16>,
) {
    if span.1 == 0 {
        return;
    }
    if gfx {
        let slot = match path {
            super::gpu_view_demand::Path::RootView => Some(&mut s.cached_want_gfx.root_view),
            super::gpu_view_demand::Path::MeshStage => Some(&mut s.cached_want_gfx.mesh_stage),
            _ => None,
        };
        if let Some(slot) = slot {
            if slot.vw_gen == Some(vw_gen) && !slot.full_dirty {
                let mut dirty = slot.dirty_mask;
                if dirty == 0 {
                    return;
                }
                if let Some(l) = s.layout_gfx.as_deref() {
                    while dirty != 0 {
                        let idx = dirty.trailing_zeros() as usize;
                        dirty &= dirty - 1;
                        if let Some(&Param::Descriptor { at }) = l.params.get(idx) {
                            let at = at as usize;
                            if let Some(bytes) = s.args_gfx.get(at..at + 8) {
                                let va = u64::from_le_bytes(bytes.try_into().unwrap());
                                if in_span(span, va) {
                                    out.push(va);
                                }
                            }
                        }
                    }
                }
                slot.dirty_mask = 0;
                return;
            }
            if let Some(l) = s.layout_gfx.as_deref() {
                for (va, _) in root_views_wanted(l, &s.args_gfx, span) {
                    out.push(va);
                }
            }
            slot.vw_gen = Some(vw_gen);
            slot.dirty_mask = 0;
            slot.full_dirty = false;
        } else {
            let target = CachedWant { vw_gen, path: path as u8 };
            if s.cached_want_gfx.other == Some(target) {
                return;
            }
            if let Some(l) = s.layout_gfx.as_deref() {
                for (va, _) in root_views_wanted(l, &s.args_gfx, span) {
                    out.push(va);
                }
            }
            s.cached_want_gfx.other = Some(target);
        }
    } else {
        let target = CachedWant { vw_gen, path: path as u8 };
        if s.cached_want == Some(target) {
            return;
        }
        if let Some(l) = s.layout.as_deref() {
            for (va, _) in root_views_wanted(l, &s.args, span) {
                out.push(va);
            }
        }
        s.cached_want = Some(target);
    }
}

pub(super) fn inherit_for_split(from: *mut c_void, to: *mut c_void, allocator: usize) {
    install_prepared_split(prepare_split(from, to, allocator));
}

/// The pipeline the title has bound on `this` (a stand-in while its build goes on).
pub(super) fn bound_pso(this: *mut c_void) -> usize {
    with(this, |s| s.pso)
}

pub(super) fn reads_indirect(this: *mut c_void) -> bool {
    with_if_present(this, |s| s.reads_indirect).unwrap_or(false)
}

/// Single descriptor-table scan for both `target_uses` recording (on cache miss) and
/// `placements::TableUses` remapping (when `any_superseded` is true).
unsafe fn scan_table_targets_and_superseded(
    this: *mut c_void,
    u: &crate::gpu::uma::Uma,
    gfx: bool,
    layout: Option<&Layout>,
    args: &[u8],
    table_cache_miss: Option<u64>,
    any_superseded: bool,
) {
    if table_cache_miss.is_none() && !any_superseded {
        return;
    }
    let Some(layout) = layout else { return };
    let t0 = table_cache_miss.map(|_| std::time::Instant::now());
    let mut targets: Vec<usize> = Vec::new();
    let mut uses = super::placements::TableUses::default();
    layout.scan_remap_tables(
        args,
        |offset, table| {
            let addr = u.base() + offset;
            if !(u.in_committed_window(addr, table.len())
                && crate::hle::dstorage::read_own(addr, table.as_mut_ptr(), table.len()))
            {
                super::title_textures::read_committed_into(addr, table);
            }
        },
        |table| {
            visit_superseded_slots(table, |res| {
                if any_superseded {
                    uses.note(res);
                }
                if table_cache_miss.is_some() {
                    let c = super::barrier_groups::cached_castable_barrier_info(res).canonical_or(res);
                    if c != 0 {
                        targets.push(c);
                    }
                }
            });
        },
    );
    drop(uses);
    if let Some(view_gen) = table_cache_miss {
        finish_table_target_scan(this, gfx, layout, args, view_gen, &mut targets, t0.unwrap().elapsed().as_nanos());
    }
}

/// Phase-2 diagnostic hook for `UCL_UNBOUND_WRITE_CHECK=1`: record ONLY declared
/// `D3D12_DESCRIPTOR_RANGE_TYPE_UAV` (`kind == 1`) texture slots with real slot index and PSO.
unsafe fn note_table_uavs_for_diag(
    this: *mut c_void,
    u: &crate::gpu::uma::Uma,
    layout: Option<&Layout>,
    args: &[u8],
    pso: usize,
) {
    let Some(layout) = layout else { return };
    layout.scan_uav_tables(
        args,
        |offset, table| {
            let addr = u.base() + offset;
            if !(u.in_committed_window(addr, table.len())
                && crate::hle::dstorage::read_own(addr, table.as_mut_ptr(), table.len()))
            {
                super::title_textures::read_committed_into(addr, table);
            }
        },
        |slot_base, table| {
            for (slot_idx, slot) in table.chunks_exact(32).enumerate() {
                let index = u32::from_le_bytes(slot[..4].try_into().unwrap());
                if slot[15] >> 4 < 8 || index == 0 {
                    continue;
                }
                let res = super::console_heap::named_by_index(index);
                if res != 0 && res != super::console_heap::GONE {
                    super::unbound_write_check::note_table_uav(
                        this,
                        res,
                        slot_base + slot_idx as u32,
                        None,
                        pso,
                    );
                }
            }
        },
    );
}

fn finish_table_target_scan(
    this: *mut c_void,
    gfx: bool,
    layout: &Layout,
    args: &[u8],
    view_gen: u64,
    targets: &mut Vec<usize>,
    elapsed_ns: u128,
) {
    let (layout_ptr, offsets_hash) = table_offsets_key(Some(layout), args);
    if layout_ptr == 0 {
        return;
    }
    if targets.len() > 1 {
        targets.sort_unstable();
        targets.dedup();
    }
    super::placements::retain_live(targets);
    if !targets.is_empty() {
        super::list_x::record_target_uses(this as usize, targets);
    }
    with_if_present(this, |s| {
        let cache = if gfx { &mut s.table_targets_gfx } else { &mut s.table_targets_compute };
        cache.valid = true;
        cache.layout_ptr = layout_ptr;
        cache.offsets_hash = offsets_hash;
        cache.view_gen = view_gen;
    });
    TABLE_TARGET_MISSES.fetch_add(1, Ordering::Relaxed);
    TABLE_TARGET_RECORDED.fetch_add(targets.len() as u64, Ordering::Relaxed);
    TABLE_TARGET_SCAN_NS.fetch_add(elapsed_ns.min(u64::MAX as u128) as u64, Ordering::Relaxed);
}

#[inline]
fn visit_superseded_slots(table: &[u8], mut visit: impl FnMut(usize)) {
    for slot in table.chunks_exact(32) {
        let index = u32::from_le_bytes(slot[..4].try_into().unwrap());
        if slot[15] >> 4 < 8 || index == 0 {
            continue;
        }
        let res = super::console_heap::named_by_index(index);
        if res != 0 && res != super::console_heap::GONE {
            visit(res);
        }
    }
}

/// `UCL_DUMP_TARGETS`: the resources the first 16 slots of each descriptor table of `this`'s
/// graphics arguments name, each once (as `trace_reads_of_watched` reads them).
pub(super) fn table_resources(this: *mut c_void) -> Vec<usize> {
    table_resources_of(this, true, 16)
}

/// The resources the first `slots` slots of each descriptor table of `this`'s graphics (`gfx`)
/// or compute arguments name, each once.
fn table_resources_of(this: *mut c_void, gfx: bool, slots: usize) -> Vec<usize> {
    let Some(u) = crate::gpu::uma::get() else { return Vec::new() };
    let (layout, args) = with(this, |s| if gfx { (s.layout_gfx.clone(), s.args_gfx.clone()) } else { (s.layout.clone(), s.args.clone()) });
    let Some(layout) = layout else { return Vec::new() };
    let word = |at: usize| args.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
    let mut out = Vec::new();
    for p in layout.params.iter() {
        let Param::Table { at } = *p else { continue };
        let t = word(at as usize) as usize;
        for k in 0..slots {
            if let Some(r) = super::console_heap::resource_at(u.base() + t + 32 * k).filter(|r| !out.contains(r)) {
                out.push(r);
            }
        }
    }
    out
}

/// `UCL_CAPTURE_FRAME`: a draw or dispatch of the title's on `this` (`gfx`: with the graphics
/// root arguments), with the root arguments, heaps and pipeline it has, until the call returns.
pub(super) unsafe fn capture_work(this: *mut c_void, kind: impl FnOnce() -> super::capture::WorkKind, gfx: bool) -> super::capture::Guard {
    use super::capture::{RootArg, RootVal};
    super::capture::op(this, || {
        let (root, heaps, pso) = with(this, |s| {
            let (layout, args) = if gfx { (&s.layout_gfx, &s.args_gfx) } else { (&s.layout, &s.args) };
            let word = |at: usize| args.get(at..at + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
            let root: Vec<RootArg> = layout.as_ref().map_or(Vec::new(), |l| {
                l.params
                    .iter()
                    .enumerate()
                    .map(|(i, p)| RootArg {
                        i: i as u32,
                        v: match *p {
                            Param::Constants { at, count } => RootVal::Constants((0..count as usize).map(|k| word(at as usize + 4 * k)).collect()),
                            Param::Descriptor { at } => RootVal::View(word(at as usize) as u64 | (word(at as usize + 4) as u64) << 32),
                            Param::Table { at } => RootVal::Table(word(at as usize)),
                        },
                    })
                    .collect()
            });
            (root, s.heaps, s.pso)
        });
        let views = table_resources_of(this, gfx, super::capture::TABLE_SLOTS);
        Some(super::capture::work(this, kind(), pso, gfx, root, heaps, views))
    })
}

/// A put-off dispatch that could not be recorded.
pub(super) fn dispatch_dropped() {
    count(DISPATCHES_SKIPPED);
}

/// `to` goes on in the arena `from` took its pieces from (`from` takes no more).
pub(super) fn pass_arena(from: *mut c_void, to: *mut c_void) {
    let arena = with(from, |s| {
        s.invalidate_root_caches();
        std::mem::take(&mut s.arena)
    });
    with(to, |s| {
        s.invalidate_root_caches();
        s.arena = arena;
    });
}

/// Read-only snapshot of two-pass state still kept on `list` (`UCL_DRED_EI=1` KickoffX diagnostic):
/// `(has_res_buf, retired_count, scratch_used, scratch_taken, marks_count)`.
pub(super) fn kept_state(list: *mut c_void) -> (bool, usize, u64, u64, usize) {
    let Some(entry) = STATES.get(list as usize) else {
        return (false, 0, 0, 0, 0);
    };
    let s = entry.state.lock().unwrap();
    (s.res_buf.is_some(), s.res_retired.len(), s.scratch_used, s.scratch_taken, s.res_marks.len())
}

/// The list is gone.
pub(super) fn forget(list: *mut c_void) {
    unmark_deferring(list);
    clear_chain_synced(list);
    if let Some(mut s) = take_state(list as usize) {
        let batch = s.end_batch();
        let had_shared = s.shared.take().is_some();
        if !s.res_retired.is_empty()
            || s.res_buf.is_some()
            || batch.is_some()
            || !s.res_marks.is_empty()
            || s.res_untracked
            || !s.fb_uses.is_empty()
            || had_shared
        {
            untrack_two_pass_list(list as usize);
        }
        console_list::hold_until_reset(s.allocator, s.uma);
        if let Some(b) = s.res_buf.take() {
            s.res_retired.push(b);
        }
        s.res_retired.extend(batch);
        retire_recording_res_for(list as usize, s.serial, s.allocator, s.res_retired, s.res_marks, s.res_untracked);
    }
}

fn take_state(list: usize) -> Option<State> {
    let entry = STATES.remove(list)?;
    let state = std::mem::take(&mut *entry.state.lock().unwrap());
    Some(state)
}

#[cfg(test)]
pub(crate) fn seed_reset_state_for_test(list: *mut c_void, allocator: usize, pso: usize, uma: Vec<usize>) {
    with(list, |s| {
        s.allocator = allocator;
        s.pso = pso;
        s.layout = Some(Arc::new(Layout::default()));
        s.args = vec![1, 2, 3, 4];
        s.layout_gfx = Some(Arc::new(Layout::default()));
        s.args_gfx = vec![5, 6, 7, 8];
        s.uma = uma;
    });
}

#[cfg(test)]
pub(crate) fn reset_state_for_test(list: *mut c_void) -> (usize, usize, Vec<u8>, Vec<u8>, Vec<usize>) {
    with(list, |s| (s.allocator, s.pso, s.args.clone(), s.args_gfx.clone(), s.uma.clone()))
}

#[cfg(test)]
pub(crate) fn remove_state_for_test(list: *mut c_void) {
    drop(take_state(list as usize));
}

/// SetDescriptorHeaps: the console addresses of `heaps`, for shaders that index them themselves
/// (`Layout::heaps`).
pub(super) fn set_heaps(list: *mut c_void, heaps: &[usize]) {
    let mut bases = [0u32; 2];
    for (sampler, base) in heaps.iter().filter_map(|&h| super::console_heap::base(h)) {
        bases[sampler as usize] = base;
    }
    with(list, |s| s.heaps = bases);
}

/// Record console `#142` quad sample mask on `list` (stored inverted so default `0` = all enabled).
pub(super) fn set_quad_sample_mask(list: *mut c_void, mask: u64) {
    if !list.is_null() {
        with(list, |s| s.quad_sample_mask_inv = !mask);
    }
}

/// bytes of compute parameter `i` at constant `offset`
fn put(list: *mut c_void, i: u32, offset: u32, bytes: &[u8]) {
    with(list, |s| s.put_arg_bytes(false, i, offset, bytes));
}

/// #34 SetGraphicsRootSignature (PC #30)
pub(super) unsafe extern "system" fn set_graphics_root_signature(this: *mut c_void, rs: *mut c_void) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    let _c = super::capture::op(this, || Some(super::capture::Op::RootSig { gfx: true, rs: rs as usize }));
    let layout = console_list::layout_of(rs as usize);
    let kinds = console_list::descriptor_kinds_of(rs as usize);
    let table_slots = console_list::table_view_slots_of(rs as usize);
    with(this, |s| {
        // the same root signature again keeps the bound arguments (D3D12: only a different
        // one invalidates them)
        if !console_list::same_layout(&s.layout_gfx, &layout) {
            let size = layout.as_ref().map_or(0, |l| l.size as usize);
            s.args_gfx.clear();
            s.args_gfx.resize(size, 0);
            s.slot_kinds_gfx.clear();
            s.invalidate_gfx_caches();
        }
        s.layout_gfx = layout;
        s.layout_kinds_gfx = kinds;
        s.layout_table_slots_gfx = table_slots;
        s.rs_gfx = rs as usize;
        s.pc_gfx_ops.clear();
    });
}

/// Resolve how many descriptor slots should be scanned for `sparse_reads` on a root table bind,
/// deduplicating repeated `(handle, slots)` binds within the same recording.
#[inline]
fn table_scan_slots_for_bind(s: &mut State, gfx: bool, i: u32, handle: u64) -> u16 {
    if handle == 0 || !super::title_textures::hot_looks_enabled() {
        return 0;
    }
    let table_slots = if gfx { &s.layout_table_slots_gfx } else { &s.layout_table_slots };
    let slots = match table_slots.as_ref().and_then(|v| v.get(i as usize).copied()) {
        Some(0) => return 0,
        Some(n) => n,
        None => 1,
    };
    let key = ((handle as u32) as u64) | ((slots as u64) << 32);
    let idx = ((handle as usize) >> 5) & 31;
    if s.recent_table_reads[idx] == key {
        return 0;
    }
    // A missing heap or a partly unreadable table must not suppress the next bind.
    // Evict the previous colliding key, but publish only after recording the ranges.
    s.recent_table_reads[idx] = 0;
    slots
}

#[inline]
fn finish_table_scan(s: &mut State, handle: u64, slots: u16, ranges: &[(usize, usize)], complete: bool) {
    for &(at, len) in ranges {
        if !super::title_textures::sparse_reads_cover_range(&s.sparse_reads, at, len) {
            super::title_textures::coalesce_sparse_read_into(&mut s.sparse_reads, at, len);
        }
    }
    // Registered heaps must fit in window zero. The low word identifies their
    // table for both console offsets and absolute addresses accepted by inspect.
    if complete && !ranges.is_empty() {
        let idx = ((handle as usize) >> 5) & 31;
        s.recent_table_reads[idx] = ((handle as u32) as u64) | ((slots as u64) << 32);
    }
}

/// Inspect a bound descriptor table outside `bind`'s lock and coalesce the table slice plus any
/// buffer V# backing ranges into `s.sparse_reads` so cooled blocks are rechecked at submit time.
fn record_table_sparse_reads(this: *mut c_void, handle: u64, scan_slots: u16) {
    if scan_slots == 0 {
        return;
    }
    let mut ranges = [(0usize, 0usize); super::console_heap::MAX_TABLE_SCAN_SLOTS + 1];
    let (n, complete) = super::console_heap::table_buffer_ranges(handle, scan_slots, &mut ranges);
    if n != 0 {
        with(this, |s| finish_table_scan(s, handle, scan_slots, &ranges[..n], complete));
    }
}

/// #36 SetGraphicsRootDescriptorTable (PC #32)
pub(super) unsafe extern "system" fn set_graphics_root_table(this: *mut c_void, i: u32, handle: u64) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    let bytes = (handle as u32).to_le_bytes();
    let scan_slots = with(this, |s| {
        s.put_arg_bytes(true, i, 0, &bytes);
        s.pc_gfx_ops.set_table(i, handle);
        table_scan_slots_for_bind(s, true, i, handle)
    });
    record_table_sparse_reads(this, handle, scan_slots);
}

/// #38 SetGraphicsRoot32BitConstant (PC #34)
pub(super) unsafe extern "system" fn set_graphics_root_constant(this: *mut c_void, i: u32, value: u32, offset: u32) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    let bytes = value.to_le_bytes();
    with(this, |s| {
        s.put_arg_bytes(true, i, offset, &bytes);
        s.pc_gfx_ops.push_constant(i, value, offset);
    });
}

/// #40 SetGraphicsRoot32BitConstants (PC #36)
pub(super) unsafe extern "system" fn set_graphics_root_constants(this: *mut c_void, i: u32, n: u32, data: *const u32, offset: u32) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    if !data.is_null() {
        let slice = std::slice::from_raw_parts(data, n as usize);
        let words = RootWords::from_slice(slice);
        with(this, |s| {
            s.put_arg_words(true, i, offset, slice);
            s.pc_gfx_ops.push_constants(i, words, offset);
        });
    }
}

/// Testable core for [`record_root_sparse_read`]: checks full-interval coverage so overlapping
/// root reads (such as an unknown-VA 256 KiB fallback followed by a rebind at `+252 KiB`) always
/// extend through their uncovered tail.
#[inline]
fn record_root_sparse_read_with(
    dst: &mut Vec<(usize, usize)>,
    va: u64,
    room_at_va: impl FnOnce(u64) -> Option<u64>,
) {
    if va == 0 {
        return;
    }
    const FALLBACK_LEN: usize = 256 << 10;
    const MAX_LEN: usize = 256 << 20;
    let at = va as usize;
    let len = room_at_va(va)
        .map_or(FALLBACK_LEN, |room| usize::try_from(room).unwrap_or(MAX_LEN).clamp(0x1000, MAX_LEN));
    if super::title_textures::sparse_reads_cover_range(dst, at, len) {
        return;
    }
    super::title_textures::coalesce_sparse_read_into(dst, at, len);
}

/// Record a root CBV/SRV/UAV GPU address into `s.sparse_reads` when `UCL_WATCH_HOT=1` is active.
#[inline]
fn record_root_sparse_read(dst: &mut Vec<(usize, usize)>, va: u64) {
    if va == 0 || !super::title_textures::hot_looks_enabled() {
        return;
    }
    record_root_sparse_read_with(dst, va, super::real::console_buffer_room_at_va);
}

/// Coalesce all root-descriptor sparse reads recorded on `list` into `out`.
pub(super) fn append_sparse_reads_of(list: *mut c_void, out: &mut Vec<(usize, usize)>) {
    with_if_present(list, |s| {
        for &(at, len) in &s.sparse_reads {
            super::title_textures::coalesce_sparse_read_into(out, at, len);
        }
    });
}

/// #42 SetGraphicsRootConstantBufferView (PC #38)
pub(super) unsafe extern "system" fn set_graphics_root_cbv(this: *mut c_void, i: u32, va: u64) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    note_address(va);
    let bytes = va.to_le_bytes();
    with(this, |s| {
        s.put_arg_bytes_with_kind(true, i, 0, &bytes, Some(RootViewKind::Cbv));
        s.pc_gfx_ops.set_cbv(i, va);
        record_root_sparse_read(&mut s.sparse_reads, va);
    });
}

/// #44 SetGraphicsRootShaderResourceView (PC #40)
pub(super) unsafe extern "system" fn set_graphics_root_srv(this: *mut c_void, i: u32, va: u64) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    note_address(va);
    let bytes = va.to_le_bytes();
    with(this, |s| {
        s.put_arg_bytes_with_kind(true, i, 0, &bytes, Some(RootViewKind::Srv));
        s.pc_gfx_ops.set_srv(i, va);
        record_root_sparse_read(&mut s.sparse_reads, va);
    });
}

/// #46 SetGraphicsRootUnorderedAccessView (PC #42)
pub(super) unsafe extern "system" fn set_graphics_root_uav(this: *mut c_void, i: u32, va: u64) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    note_address(va);
    super::sparse::note_gpu_write_range(va as usize, 1);
    let bytes = va.to_le_bytes();
    let pso = with(this, |s| {
        s.put_arg_bytes_with_kind(true, i, 0, &bytes, Some(RootViewKind::Uav));
        s.pc_gfx_ops.set_uav(i, va);
        record_root_sparse_read(&mut s.sparse_reads, va);
        s.pso
    });
    super::unbound_write_check::note_root_uav(this, va, true, pso);
}

enum TitleRootSkip {
    NoRootSignature,
    UnbackedRootView(&'static str, u32, u64),
}

/// Resolve all recorded PC graphics root ops in place before touching the native list. An
/// explicit null root view (`va == 0`) stays `0` so replay clears any prior draw's binding; a
/// non-zero root CBV/SRV/UAV whose backing is gone (`pc_va_of(va) == 0`) rejects the draw
/// instead of passing VA 0 to a shader that expects a live buffer or retaining a prior draw's VA.
fn resolve_pc_graphics_ops(ops: &mut PcGfxOps, list: usize, rs: usize) -> Result<(), TitleRootSkip> {
    use super::va_checks::{self, Cover, Detail, Reason, Site};
    let check_va = va_checks::on();
    for op in ops.iter_mut() {
        let (site, kind, idx, va) = match op {
            PcGfxOp::Cbv(i, va) => (Site::PcRootCbv, "CBV", *i, va),
            PcGfxOp::Srv(i, va) => (Site::PcRootSrv, "SRV", *i, va),
            PcGfxOp::Uav(i, va) => (Site::PcRootUav, "UAV", *i, va),
            _ => continue,
        };
        let console_va = *va;
        if console_va == 0 {
            if check_va {
                va_checks::note(site, Reason::Zero, || Detail {
                    console: 0,
                    pc: 0,
                    bytes: 1,
                    cover: Cover::None,
                    list,
                    label: rs as u64,
                    cause: None,
                });
            }
            continue;
        }
        // (the title's own PC shaders look at no ready mask: a constant buffer is 64 KiB at most, the
        // end of any other root view is not known)
        let open = !in_views(console_va)
            || (super::sparse::open_view_buffer(console_va as usize, if kind == "CBV" { 0x1_0000 } else { 1 })
                && (kind == "CBV" || super::view_parts::open_ended(console_va as usize)));
        let pc_va = if open { super::list_x::pc_va_of(console_va) } else { 0 };
        if pc_va == 0 {
            if check_va {
                va_checks::note(site, Reason::Unbacked, || Detail {
                    console: console_va,
                    pc: 0,
                    bytes: 1,
                    cover: Cover::None,
                    list,
                    label: rs as u64,
                    cause: None,
                });
            }
            return Err(TitleRootSkip::UnbackedRootView(kind, idx, console_va));
        }
        *va = pc_va;
    }
    Ok(())
}

unsafe fn replay_pc_graphics_ops(list: &ID3D12GraphicsCommandList, ops: PcGfxOps, table_slots: Option<&[u16]>) {
    invalidate_pc_root_cache(list.as_raw(), true);
    for op in ops {
        match op {
            PcGfxOp::Table(i, handle) => {
                let max_slots = table_slots
                    .and_then(|v| v.get(i as usize).copied())
                    .filter(|&n| n > 0)
                    .map(u32::from);
                if let Some(gpu) = super::console_heap::pc_gpu_table_handle(handle, max_slots) {
                    list.SetGraphicsRootDescriptorTable(i, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
                }
            }
            PcGfxOp::Constant(i, value, offset) => {
                list.SetGraphicsRoot32BitConstant(i, value, offset);
            }
            PcGfxOp::Constants(i, words, offset) => {
                if !words.is_empty() {
                    list.SetGraphicsRoot32BitConstants(i, words.len() as u32, words.as_ptr() as *const c_void, offset);
                }
            }
            PcGfxOp::Cbv(i, pc_va) => {
                list.SetGraphicsRootConstantBufferView(i, pc_va);
            }
            PcGfxOp::Srv(i, pc_va) => {
                list.SetGraphicsRootShaderResourceView(i, pc_va);
            }
            PcGfxOp::Uav(i, pc_va) => {
                list.SetGraphicsRootUnorderedAccessView(i, pc_va);
            }
        }
    }
}

/// `UCL_TRACE_ADDRESSES=1`: root descriptor addresses of console code – in unified memory
/// (translated shaders see them) or not – counted and logged
fn note_address(va: u64) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static IN: AtomicU64 = AtomicU64::new(0);
    static OUT: AtomicU64 = AtomicU64::new(0);
    if !*ON.get_or_init(|| std::env::var_os("UCL_TRACE_ADDRESSES").is_some()) {
        return;
    }
    let inside = crate::gpu::uma::get().is_some_and(|u| u.contains(va as usize));
    let (i, o) = if inside { (IN.fetch_add(1, Ordering::Relaxed) + 1, OUT.load(Ordering::Relaxed)) } else { (IN.load(Ordering::Relaxed), OUT.fetch_add(1, Ordering::Relaxed) + 1) };
    if (i + o).is_power_of_two() {
        crate::xlog_info!("D3D12.X: root descriptor addresses: {i} in unified memory, {o} outside (latest {va:#x})");
    }
}

#[inline]
fn same_root_view_tile_span(a: u64, b: u64) -> bool {
    const TILE_SHIFT: u32 = 16;
    let span = |va: u64| (va >> TILE_SHIFT, va.saturating_add(ROOT_VIEW_BYTES - 1) >> TILE_SHIFT);
    span(a) == span(b)
}

mod root_view_demand;
use root_view_demand::*;
pub(super) use root_view_demand::{
    check_root_views, in_span, in_views, resolve_root_uav_extent, root_uav_extent,
    root_uav_telemetry_snapshot, view_span, want_root_views_with_kinds, want_view,
    RootUavExtent, RootUavExtentSource, ROOT_UAV_MAX_EXTENT_BYTES, ROOT_VIEW_BYTES,
};
#[cfg(test)]
pub(super) use indirect_executes::classify_slicer_console_va;
pub(super) use root_view_demand::view_span_of;

mod command_signatures;
use command_signatures::*;
pub(super) use command_signatures::{
    IndirectSignatureInfo, forget_dispatch_mesh_signature, indirect_signature, note_dispatch_mesh_signature,
    note_indirect_sig_layout, note_indirect_signature,
};

mod resource_barriers;
use resource_barriers::*;

mod two_pass_plans;
use two_pass_plans::*;
pub(super) use two_pass_plans::two_pass_defer;

mod deferred_draws;
use deferred_draws::*;
pub(super) use deferred_draws::{RunEnd, before_list_call, keeps_two_pass_batch_layout_invariant};

mod deferred_commands;
use deferred_commands::*;
pub(super) use deferred_commands::{
    flush_two_pass, queue_blend_factor, queue_depth_bias, queue_depth_bounds, queue_scissors,
    queue_stencil_ref, queue_topology, queue_viewports,
};

mod indirect_feedback;
pub(super) mod producer_links;
use indirect_feedback::*;
pub(super) use indirect_feedback::poll_two_pass_feedback;

mod two_pass_stages;
use two_pass_stages::*;

mod scaled_args;
use scaled_args::*;
#[cfg(test)]
pub(super) use scaled_args::SCALE_ARGS_HLSL;

mod indirect_probe;

mod mesh_dispatches;
use mesh_dispatches::*;
pub(super) use mesh_dispatches::dispatch_mesh;

mod indirect_executes;
use indirect_executes::*;
pub(super) use indirect_executes::{
    buf_ref_of, classify_indirect_address, execute_indirect, execute_indirect_retained,
    left_out_for_parts,
    note_dispatch_chain_indirect, note_pc_execute_indirect,
};
pub(crate) use indirect_executes::log_slicer_va_summary;

/// A DrawInstanced of the console's rect list (three corners of each rectangle, the fourth
/// implied) as two triangles a rectangle; false: not a rect list, or one this cannot expand
/// (the caller draws the three vertices as a triangle – half of each rectangle).
///
/// The PC has no rect lists. The fourth corner is made here, on the CPU, from the title's
/// vertex data: v3 = v0 + v2 − v1 (seen in a retail title's full-screen passes: (−1,1) (−1,−1)
/// (1,−1) with texture coordinates (0,0) (0,1) (1,1) – the missing corner is (1,1), (1,0)).
/// The vertex layout is not looked at: each 4-byte word that is the same in all three vertices
/// is kept (a packed colour), any other is taken as a float. Vertices a shader makes from the
/// vertex index alone (no vertex buffer) are not expanded.
unsafe fn draw_rects(this: *mut c_void, list: &ID3D12GraphicsCommandList, pso: usize, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) -> bool {
    let Some(vbs) = super::list_x::rect_list_state(this) else { return false };
    if !cpu_rect_expansion(pso) {
        static GS_DRAWS: AtomicU64 = AtomicU64::new(0);
        let n = GS_DRAWS.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            crate::xlog_info!(
                "D3D12.X: rect list GS draws: {n} (general_path={}, pso={pso:#x}, vertices={vertices}, instances={instances})",
                crate::gpu::recomp::emit::rect_list_general_enabled()
            );
        }
        return false;
    }
    let rects = (vertices / 3) as usize;
    if vbs.is_empty() || rects == 0 || rects > 4096 {
        return false;
    }
    let mut views = Vec::new();
    for &(slot, (va, bytes, stride), _) in &vbs {
        let s = stride as usize;
        if va == 0 || s == 0 || s % 4 != 0 {
            return false;
        }
        let Some(first_off) = (first_vertex as usize).checked_mul(s) else { return false };
        let Some(len) = rects.checked_mul(3).and_then(|n| n.checked_mul(s)) else { return false };
        let Some(end_off) = first_off.checked_add(len) else { return false };
        if end_off > bytes as usize {
            return false;
        }
        let Some(out_len) = rects.checked_mul(6).and_then(|n| n.checked_mul(s)) else { return false };
        let Ok(out_bytes) = u32::try_from(out_len) else { return false };
        let Some(start) = (va as usize).checked_add(first_off) else { return false };
        // (a buffer in a GPU view is read where the CPU has it, its CPU view: the range of the
        // vertices, which must be one piece there)
        let at = if in_views(va) {
            let Some(c) = super::gpu_view_demand::cpu_run(start as u64, len as u64) else { return false };
            c as usize
        } else {
            start
        };
        if at.checked_add(len).is_none() {
            return false;
        }
        let mut buf = vec![0u8; len];
        if !crate::hle::dstorage::read_own(at, buf.as_mut_ptr(), len) {
            return false;
        }
        let p = allocate_upload_memory(this, out_len, 16);
        if p.is_null() {
            return false;
        }
        let word = |v: usize, w: usize| {
            let off = v * s + w * 4;
            u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
        };
        for r in 0..rects {
            let out = p.add(r * 6 * s);
            let src = buf.as_ptr().add(r * 3 * s);
            // v0 v1 v2, then v0 v2 v3
            std::ptr::copy_nonoverlapping(src, out, 3 * s);
            std::ptr::copy_nonoverlapping(src, out.add(3 * s), s);
            std::ptr::copy_nonoverlapping(src.add(2 * s), out.add(4 * s), s);
            for w in 0..s / 4 {
                let (a, b, c) = (word(r * 3, w), word(r * 3 + 1, w), word(r * 3 + 2, w));
                let d = if a == b && b == c { a } else { (f32::from_bits(a) + f32::from_bits(c) - f32::from_bits(b)).to_bits() };
                out.add(5 * s + w * 4).cast::<u32>().write_unaligned(d);
            }
        }
        let pc_va = super::list_x::pc_va_of(p as u64);
        if pc_va == 0 {
            return false;
        }
        views.push((slot, D3D12_VERTEX_BUFFER_VIEW { BufferLocation: pc_va, SizeInBytes: out_bytes, StrideInBytes: stride }));
    }
    for (slot, v) in &views {
        list.IASetVertexBuffers(*slot, Some(&[*v]));
    }
    super::real::native_draw_instanced(this, rects as u32 * 6, instances, 0, first_instance);
    for &(slot, _, pc) in &vbs {
        if let Some(v) = pc {
            list.IASetVertexBuffers(slot, Some(&[v]));
        }
    }
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) == 0 {
        crate::xlog_info!("D3D12.X: rect lists are drawn as two triangles a rectangle, the fourth corner made on the CPU");
    }
    true
}

/// Whether a rect list drawn with the bound pipeline `pso` is expanded on the CPU (`draw_rects`):
/// not with the rect list GS (`real::has_rect_list_gs`), which completes each rect itself – both
/// would draw every rect twice (each CPU half is three corners of the rect).
fn cpu_rect_expansion(pso: usize) -> bool {
    !super::real::has_rect_list_gs(pso)
}

/// Log unique small-quad (4 or 6 vertices/indices) and console `RECT_LIST` draw topologies once
/// per `(pso, indexed, topo, rect_list, count)` (capped at 256 unique entries) to pinpoint
/// half-quad / missing-triangle rendering defects without hot-path overhead.
unsafe fn note_small_or_rect_draw(this: *mut c_void, pso: usize, indexed: bool, count: u32, instances: u32) {
    const MAX_LOGGED: u64 = 256;
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.load(Ordering::Relaxed) >= MAX_LOGGED {
        return;
    }
    let small = count == 4 || count == 6;
    let (topo, rect_list) = super::list_x::current_topology(this);
    if !small && !rect_list {
        return;
    }
    let topo_u32 = topo.unwrap_or(u32::MAX);
    let rect_gs = super::real::has_rect_list_gs(pso);
    static SEEN: Mutex<Option<HashSet<(usize, bool, u32, bool, u32)>>> = Mutex::new(None);
    let inserted = {
        let mut g = SEEN.lock().unwrap();
        let set = g.get_or_insert_with(HashSet::new);
        set.len() < MAX_LOGGED as usize && set.insert((pso, indexed, topo_u32, rect_list, count))
    };
    if inserted {
        let n = LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
        let rt0 = super::present::rt0_resource(this as usize).and_then(|r| {
            ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map(|x| {
                let d = x.GetDesc();
                (d.Width, d.Height, d.Format.0)
            })
        });
        crate::xlog_info!(
            "D3D12.X: [DRAW-TOPO] small/rect draw #{n}: indexed={indexed} count={count} instances={instances} topo={topo_u32} rect_list={rect_list} rect_gs={rect_gs} pso={pso:#x} rt0={rt0:?}"
        );
    }
}

/// #12 DrawInstanced
pub(super) unsafe extern "system" fn draw_instanced(this: *mut c_void, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailDraw);
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::DrawRecord);
    let _c = capture_work(this, || super::capture::WorkKind::Draw { vertices, instances, first_vertex, first_instance }, true);
    DRAW_ARGS.with(|d| d.set((false, vertices, instances, first_vertex, 0)));
    if let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) {
        if let Some((bound_pso, pso)) = graphics_bound_borrowed(this, list) {
            note_small_or_rect_draw(this, pso, false, vertices, instances);
            super::list_x::note_quad_mask_draw(this, pso, false, vertices, instances);
            let t = super::gpu_profile::begin(this, bound_pso, super::gpu_profile::Kind::Draw, [vertices, instances, 0]);
            mark_rt_ds_dirty(this);
            super::submit_markers::note_op(this, super::submit_markers::OpKind::Draw);
            super::list_x::prepare_draw(this);
            if !draw_rects(this, list, pso, vertices, instances, first_vertex, first_instance) {
                super::list_x::sync_title_buffers(this, None, first_vertex, vertices, if first_instance != 0 { instances.max(2) } else { instances });
                super::real::native_draw_instanced(this, vertices, instances, first_vertex, first_instance);
            }
            super::gpu_profile::end(this, t);
            if super::tiny_uav_probe::follow_recording() {
                let (layout, args, view_heap) = with(this, |s| (s.layout_gfx.clone(), s.args_gfx.clone(), s.heaps[0]));
                super::tiny_uav_probe::after_graphics_draw(this, list, bound_pso, pso, layout.as_ref(), &args, view_heap);
            }
            if super::hdr_target_scan::recording() {
                super::hdr_target_scan::after_graphics_draw(this, list, bound_pso, pso);
            }
        }
    }
}

thread_local! {
    /// the draw being bound: (indexed, count, instances, first index / vertex, base vertex) – for the frame trace
    static DRAW_ARGS: std::cell::Cell<(bool, u32, u32, u32, i32)> = const { std::cell::Cell::new((false, 0, 0, 0, 0)) };
}

#[cfg(test)]
static LAST_ABI_PSO: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
static STOP_ABI_LIST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
static STOP_ABI_AFTER_BIND_LIST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
static STOP_ABI_TEST: Mutex<()> = Mutex::new(());

/// #13 DrawIndexedInstanced
pub(super) unsafe extern "system" fn draw_indexed_instanced(this: *mut c_void, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailDraw);
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::DrawRecord);
    let _c = capture_work(this, || super::capture::WorkKind::DrawIndexed { indices, instances, first_index, base_vertex, first_instance }, true);
    DRAW_ARGS.with(|d| d.set((true, indices, instances, first_index, base_vertex)));
    if let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) {
        if let Some((bound_pso, resolved_pso)) = graphics_bound_borrowed(this, list) {
            super::list_x::sync_title_buffers(this, Some((first_index, indices, base_vertex)), 0, 0, if first_instance != 0 { instances.max(2) } else { instances });
            emit_prepared_indexed_draw_resolved(list, bound_pso, resolved_pso, indices, instances, first_index, base_vertex, first_instance);
        }
    }
}

/// Prepare an indexed draw once, before callers make temporary native state changes.
pub(super) unsafe fn prepare_indexed_draw(
    this: *mut c_void,
    indices: u32,
    instances: u32,
    first_index: u32,
    base_vertex: i32,
) -> Option<ID3D12GraphicsCommandList> {
    DRAW_ARGS.with(|d| d.set((true, indices, instances, first_index, base_vertex)));
    let list = ID3D12GraphicsCommandList::from_raw_borrowed(&this)?;
    graphics_bound_borrowed(this, list)?;
    Some(list.clone())
}

#[allow(clippy::too_many_arguments)]
unsafe fn emit_prepared_indexed_draw_resolved(
    list: &ID3D12GraphicsCommandList,
    bound_pso: usize,
    resolved_pso: usize,
    indices: u32,
    instances: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
) {
    let this = list.as_raw();
    note_small_or_rect_draw(this, resolved_pso, true, indices, instances);
    super::list_x::note_quad_mask_draw(this, resolved_pso, true, indices, instances);
    let t = super::gpu_profile::begin(this, bound_pso, super::gpu_profile::Kind::Draw, [indices, instances, 0]);
    mark_rt_ds_dirty(this);
    super::submit_markers::note_op(this, super::submit_markers::OpKind::Draw);
    super::list_x::prepare_draw(this);
    super::real::native_draw_indexed_instanced(this, indices, instances, first_index, base_vertex, first_instance);
    super::gpu_profile::end(this, t);
    if super::tiny_uav_probe::follow_recording() {
        let (layout, args, view_heap) = with(this, |s| (s.layout_gfx.clone(), s.args_gfx.clone(), s.heaps[0]));
        super::tiny_uav_probe::after_graphics_draw(this, list, bound_pso, bound_pso, layout.as_ref(), &args, view_heap);
    }
    if super::hdr_target_scan::recording() {
        super::hdr_target_scan::after_graphics_draw(this, list, bound_pso, resolved_pso);
    }
}

/// Submit an indexed draw whose translated graphics state has already been prepared.
pub(super) unsafe fn emit_prepared_indexed_draw(
    list: &ID3D12GraphicsCommandList,
    indices: u32,
    instances: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
) {
    let this = list.as_raw();
    let bound_pso = with(this, |s| s.pso);
    let resolved_pso = super::pso_async::peek(bound_pso);
    emit_prepared_indexed_draw_resolved(list, bound_pso, resolved_pso, indices, instances, first_index, base_vertex, first_instance);
}

/// Resolve one retained bind for correctness-critical draw or dispatch emission and record its
/// exact generation before native commands can consume it. None is fail-closed.
fn resolve_pipeline(
    list: usize,
    pso: usize,
    resolution: Option<super::pso_async::PipelineResolution>,
) -> Option<usize> {
    match resolution.map(|resolution| resolution.resolve_for_emission()) {
        Some(super::pso_async::PipelineChoice::Available { raw, generation }) => {
            super::list_x::record_native_generation(list, Some(generation));
            Some(raw)
        }
        Some(super::pso_async::PipelineChoice::Unavailable) => None,
        None => Some(pso),
    }
}

#[cfg(test)]
fn resolve_bound_graphics_pipeline(this: *mut c_void, list: usize) -> Option<(usize, usize)> {
    let (pso, resolution) = with(this, |s| (s.pso, s.resolution.clone()));
    resolve_pipeline(list, pso, resolution).map(|real| (pso, real))
}

unsafe fn note_translated_draw_skip(this: *mut c_void, e: &str) {
    super::targets::note_draw(this, super::targets::SKIPPED);
    super::list_x::note_dropped_draw(this);
    count(DRAWS_SKIPPED);
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        crate::xlog_warn!("D3D12.X: draw with a translated pipeline skipped: {e}");
    }
}

unsafe fn finish_untranslated_graphics(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    pso: usize,
    real: usize,
) -> Option<(usize, usize)> {
    // A finished two-pass MS/GS pipeline is a PC mesh shader pipeline (MS+PS) registered in
    // TWO_PASS rather than TRANSLATED_GRAPHICS. Binding the title's graphics RS and issuing
    // DrawInstanced / DrawIndexedInstanced against a mesh PSO invalidates the command list
    // (Close → E_INVALIDARG). It draws only through DispatchMesh.
    if super::real::two_pass_of_exact(real).is_some() || super::real::is_direct_mesh_exact(real) {
        super::targets::note_draw(this, super::targets::SKIPPED);
        count(DRAWS_SKIPPED);
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::xlog_warn!(
                "D3D12.X: draw with mesh pipeline ({real:#x}) skipped – PC pipeline is a mesh shader"
            );
        }
        return None;
    }
    if super::targets::enabled() {
        super::targets::note_draw(this, if super::pso_async::is_pending(pso) { super::targets::STANDIN } else { super::targets::PC });
    }
    count(DRAWS_PC);
    if super::present::trace_frame() {
        // which pipelines draw without a translation (first 12 distinct)
        static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let mut g = SEEN.lock().unwrap();
        if !g.contains(&pso) && g.len() < 12 {
            g.push(pso);
            crate::xlog_info!(
                "frame trace: draw with an untranslated pipeline {pso:#x} (resolves to {real:#x}; pending {}, two-pass {}, RT0 {:?})",
                super::pso_async::is_pending(pso),
                super::real::two_pass_of_exact(real).is_some(),
                super::present::rt0_resource(this as usize).map(|r| ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map(|x| { let d = x.GetDesc(); (d.Width, d.Height, d.Format.0) }))
            );
        }
    }
    // a pending stand-in draws nothing: an occlusion query around it resolves as visible
    if super::pso_async::is_pending(pso) {
        if let Some(hash) = super::pso_async::standin_hash(pso) {
            static LOGGED_SKIP: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
            let first = LOGGED_SKIP.lock().unwrap().get_or_insert_with(Default::default).insert(hash);
            if first {
                let rt0 = super::present::rt0_resource(this as usize).and_then(|r| {
                    ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map(|x| {
                        let d = x.GetDesc();
                        (d.Width, d.Height, d.Format.0)
                    })
                });
                crate::xlog_info!(
                    "D3D12.X: draw with pending graphics stand-in {:016x} skipped (RT0 {:?})",
                    hash,
                    rt0
                );
            }
        }
        super::list_x::note_dropped_draw(this);
    }
    // a PC pipeline (also a stand-in or fallback): bind the title's root signature and
    // replay any recorded PC graphics root arguments (CBVs, constants, descriptor tables).
    if let Err(why) = bind_title_root_signature(this, list) {
        note_title_root_skip(why);
        return None;
    }
    Some((pso, real))
}

/// Whether the list currently has a non-full console `#142 SetQuadSampleMaskX` active (`mask != u64::MAX`).
pub(in crate::hle::d3d12x) fn quad_sample_mask_active(list: *mut c_void) -> bool {
    with(list, |s| s.quad_sample_mask_inv != 0)
}

unsafe fn finish_translated_graphics_slow(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    pso: usize,
    real: usize,
) -> Option<(usize, usize)> {
    let effective = if quad_sample_mask_active(this) {
        super::real::quad_mask_variant::resolve_graphics_or_base(real)
    } else {
        real
    };
    if super::present::trace_frame() {
        trace_ui_draw(this, pso, effective, false);
    }
    match bind_abi_graphics_borrowed(this, list, pso, effective) {
        Ok(()) => {
            super::targets::note_draw(this, super::targets::RAN);
            count(DRAWS);
            Some((pso, effective))
        }
        Err(e) => {
            note_translated_draw_skip(this, &e);
            None
        }
    }
}

/// Prepare graphics bindings on a borrowed command list in a single `BindEntry` lock on the
/// steady-state translated hot path (zero COM `AddRef`/`Release` on list, root signature, or PSO).
unsafe fn graphics_bound_borrowed(this: *mut c_void, list: &ID3D12GraphicsCommandList) -> Option<(usize, usize)> {
    let trace_on = super::present::trace_frame();
    let uma_opt = crate::gpu::uma::get();
    let check_va = super::va_checks::on();
    let any_superseded = super::placements::any_superseded();
    let span = view_span();
    let vw_gen = if span.1 != 0 { super::gpu_view_demand::generation() } else { (0, 0) };
    let fast_uma = if !trace_on {
        uma_opt.and_then(|u| {
            let first = first_window(super::real::uma_window_va(0), u.shadowed()).ok()?;
            let (win_vas, missing_mask) = resolve_abi_windows(u, first, check_va);
            Some((u, first, win_vas, missing_mask))
        })
    } else {
        None
    };

    enum Step {
        ResolveSlow(usize, Option<super::pso_async::PipelineResolution>),
        Untranslated {
            pso: usize,
            real: usize,
            generation: Option<super::pso_async::NativeGeneration>,
        },
        TranslatedFast {
            pso: usize,
            real: usize,
            generation: Option<super::pso_async::NativeGeneration>,
            rs_raw: usize,
            first: u64,
            win_vas: [u64; 4],
            missing_mask: u8,
            prep: LockedAbiPrep,
        },
        TranslatedArenaFull {
            generation: Option<super::pso_async::NativeGeneration>,
            asked: usize,
        },
        TranslatedSlow {
            pso: usize,
            real: usize,
            generation: Option<super::pso_async::NativeGeneration>,
        },
    }

    let mut wanted_views = SmallU64::<16>::new();
    // Hold any redundant `NativeGeneration` here so it drops strictly outside `BindEntry::state`.
    let mut redundant_gen: Option<super::pso_async::NativeGeneration> = None;
    let step = with(this, |s| {
        let pso = s.pso;
        let (real, mut generation, gen_id) = match &s.resolution {
            None => (pso, None, 0usize),
            Some(res) => match res.ready_for_reset() {
                Some((real, generation)) => {
                    let id = generation.identity();
                    (real, Some(generation), id)
                }
                None => return Step::ResolveSlow(pso, s.resolution.clone()),
            },
        };
        if gen_id != 0 && s.last_pinned_gen == gen_id {
            redundant_gen = generation.take();
        }
        let cached_rs = (gen_id != 0 && s.cached_gfx_pso.0 == gen_id && s.cached_gfx_pso.1 == real)
            .then_some(s.cached_gfx_pso.2);
        if cached_rs.is_none() && !super::real::is_translated_graphics(real) {
            if gen_id != 0 && generation.is_some() {
                s.last_pinned_gen = gen_id;
            }
            return Step::Untranslated { pso, real, generation };
        }
        #[cfg(test)]
        if STOP_ABI_LIST.load(Ordering::Acquire) == this as usize
            || STOP_ABI_AFTER_BIND_LIST.load(Ordering::Acquire) == this as usize
        {
            if gen_id != 0 && generation.is_some() {
                s.last_pinned_gen = gen_id;
            }
            return Step::TranslatedSlow { pso, real, generation };
        }
        if !s.heap_bound || s.quad_sample_mask_inv != 0 {
            if gen_id != 0 && generation.is_some() {
                s.last_pinned_gen = gen_id;
            }
            return Step::TranslatedSlow { pso, real, generation };
        }
        let Some((u, first, win_vas, missing_mask)) = fast_uma else {
            if gen_id != 0 && generation.is_some() {
                s.last_pinned_gen = gen_id;
            }
            return Step::TranslatedSlow { pso, real, generation };
        };
        let rs_raw = match cached_rs {
            Some(r) => r,
            None => match super::real::pso_root_signature_exact(real)
                .or_else(|| super::real::abi_rs_cached().map(|p| p as usize))
                .filter(|&r| r != 0)
            {
                Some(r) => {
                    if gen_id != 0 {
                        s.cached_gfx_pso = (gen_id, real, r);
                    }
                    r
                }
                None => {
                    if gen_id != 0 && generation.is_some() {
                        s.last_pinned_gen = gen_id;
                    }
                    return Step::TranslatedSlow { pso, real, generation };
                }
            },
        };
        if gen_id != 0 && generation.is_some() {
            s.last_pinned_gen = gen_id;
        }
        match prepare_abi_bind_locked(
            s, u, true, None, rs_raw, win_vas, [0; 3], None, 0, span, vw_gen, check_va, any_superseded, None, 0, real,
            &mut wanted_views,
        ) {
            Ok(Some(prep)) => Step::TranslatedFast {
                pso,
                real,
                generation,
                rs_raw,
                first,
                win_vas,
                missing_mask,
                prep,
            },
            Ok(None) => Step::TranslatedSlow { pso, real, generation },
            Err(asked) => Step::TranslatedArenaFull { generation, asked },
        }
    });
    drop(redundant_gen);

    match step {
        Step::TranslatedFast { pso, real, generation, rs_raw, first, win_vas, missing_mask, prep } => {
            super::list_x::record_native_generation(this as usize, generation);
            let u = fast_uma.unwrap().0;
            if missing_mask != 0 {
                note_missing_abi_windows(u, first, missing_mask, super::va_checks::Site::AbiGfx, this as usize, real);
            }
            match finish_abi_bind_borrowed_with_gen(
                this, list, u, pso, real, true, 0, rs_raw, first, win_vas, prep, &wanted_views, vw_gen,
                check_va, any_superseded,
            ) {
                Ok(_) => {
                    super::targets::note_draw(this, super::targets::RAN);
                    count(DRAWS);
                    Some((pso, real))
                }
                Err(e) => {
                    note_translated_draw_skip(this, &e);
                    None
                }
            }
        }
        Step::TranslatedArenaFull { generation, asked } => {
            super::list_x::record_native_generation(this as usize, generation);
            if let Some(u) = uma_opt {
                note_arena_full(u, asked);
            }
            note_translated_draw_skip(this, "unified memory is full");
            None
        }
        Step::TranslatedSlow { pso, real, generation } => {
            super::list_x::record_native_generation(this as usize, generation);
            finish_translated_graphics_slow(this, list, pso, real)
        }
        Step::Untranslated { pso, real, generation } => {
            super::list_x::record_native_generation(this as usize, generation);
            finish_untranslated_graphics(this, list, pso, real)
        }
        Step::ResolveSlow(pso, resolution) => {
            let Some(real) = resolve_pipeline(this as usize, pso, resolution) else {
                super::list_x::note_dropped_draw(this);
                count(DRAWS_SKIPPED);
                return None;
            };
            if !super::real::is_translated_graphics(real) {
                finish_untranslated_graphics(this, list, pso, real)
            } else {
                finish_translated_graphics_slow(this, list, pso, real)
            }
        }
    }
}

#[cfg(test)]
unsafe fn graphics_bound(this: *mut c_void) -> Option<(ID3D12GraphicsCommandList, usize)> {
    let list = ID3D12GraphicsCommandList::from_raw_borrowed(&this)?;
    let (_, real) = graphics_bound_borrowed(this, list)?;
    Some((list.clone(), real))
}

mod draw_traces;
use draw_traces::*;
pub(super) use draw_traces::{trace_dsv_formats, trace_formats};

/// #33 SetComputeRootSignature (PC #29)
pub(super) unsafe extern "system" fn set_compute_root_signature(this: *mut c_void, rs: *mut c_void) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    let _c = super::capture::op(this, || Some(super::capture::Op::RootSig { gfx: false, rs: rs as usize }));
    let layout = console_list::layout_of(rs as usize);
    let kinds = console_list::descriptor_kinds_of(rs as usize);
    let table_slots = console_list::table_view_slots_of(rs as usize);
    with(this, |s| {
        if !console_list::same_layout(&s.layout, &layout) {
            s.root_uavs = 0;
            let size = layout.as_ref().map_or(0, |l| l.size as usize);
            s.args.clear();
            s.args.resize(size, 0);
            s.slot_kinds.clear();
            s.invalidate_compute_caches();
        }
        s.layout = layout;
        s.layout_kinds = kinds;
        s.layout_table_slots = table_slots;
    });
}

/// #35 SetComputeRootDescriptorTable (PC #31): the table's console address, 32 bits
pub(super) unsafe extern "system" fn set_compute_root_table(this: *mut c_void, i: u32, handle: u64) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    let bytes = (handle as u32).to_le_bytes();
    let scan_slots = with(this, |s| {
        s.put_arg_bytes(false, i, 0, &bytes);
        table_scan_slots_for_bind(s, false, i, handle)
    });
    record_table_sparse_reads(this, handle, scan_slots);
}

/// #37 SetComputeRoot32BitConstant (PC #33)
pub(super) unsafe extern "system" fn set_compute_root_constant(this: *mut c_void, i: u32, value: u32, offset: u32) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    put(this, i, offset, &value.to_le_bytes());
}

/// #39 SetComputeRoot32BitConstants (PC #35)
pub(super) unsafe extern "system" fn set_compute_root_constants(this: *mut c_void, i: u32, n: u32, data: *const u32, offset: u32) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    if !data.is_null() {
        let slice = std::slice::from_raw_parts(data, n as usize);
        with(this, |s| s.put_arg_words(false, i, offset, slice));
    }
}

/// #41 / #43 SetComputeRoot{ConstantBuffer,ShaderResource}View (PC #37 / #39): the 64-bit GPU address
pub(super) unsafe extern "system" fn set_compute_root_descriptor(this: *mut c_void, i: u32, va: u64) {
    put_compute_view(this, i, va, false);
}

fn put_compute_view(this: *mut c_void, i: u32, va: u64, uav: bool) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    note_address(va);
    let pso = with(this, |s| {
        let kind = if uav {
            Some(RootViewKind::Uav)
        } else if s.effective_root_kind(false, i) == RootViewKind::Uav {
            Some(RootViewKind::Srv)
        } else {
            None
        };
        s.put_arg_bytes_with_kind(false, i, 0, &va.to_le_bytes(), kind);
        record_root_sparse_read(&mut s.sparse_reads, va);
        if let Some(bit) = 1u64.checked_shl(i) {
            s.root_uavs = (s.root_uavs & !bit) | if uav && va != 0 { bit } else { 0 };
        }
        s.pso
    });
    if uav {
        super::unbound_write_check::note_root_uav(this, va, false, pso);
    }
}

/// #45 SetComputeRootUnorderedAccessView (PC #41): the 64-bit GPU address
pub(super) unsafe extern "system" fn set_compute_root_uav(this: *mut c_void, i: u32, va: u64) {
    super::sparse::note_gpu_write_range(va as usize, 1);
    put_compute_view(this, i, va, true);
}

mod pipeline_binds;
use pipeline_binds::*;
pub(super) use pipeline_binds::{clear_pipeline_state, set_pipeline_state};

mod compute_dispatches;
use compute_dispatches::*;
pub(super) use compute_dispatches::{allocate_upload_memory, dispatch, dispatch_flags, dispatch_loop_budget_wanted};

mod abi_binds;
use abi_binds::*;
pub(super) use abi_binds::fold;

#[cfg(test)]
pub(super) fn last_draw_args() -> (bool, u32, u32, u32, i32) {
    DRAW_ARGS.with(|d| d.get())
}

#[cfg(test)]
pub(super) fn counts_snapshot() -> [u64; 5] {
    activity_snapshot()
}

#[cfg(test)]
pub(super) fn tracked_pso(list: *mut c_void) -> usize {
    let Some(entry) = STATES.get(list as usize) else { return 0 };
    let pso = entry.state.lock().unwrap().pso;
    pso
}

#[cfg(test)]
fn state_locks_available_for_test(list: usize) -> bool {
    let shard = match STATES.shards[state_shard_index(list)].try_lock() {
        Ok(shard) => shard,
        Err(_) => return false,
    };
    let entry = shard.as_ref().and_then(|states| states.get(&list)).cloned();
    drop(shard);
    let Some(entry) = entry else { return true };
    let available = entry.state.try_lock().is_ok();
    available
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod pc_gfx_roots_tests;

#[cfg(test)]
mod hotpath_tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::*;

    #[test]
    fn draw_instanced_and_indexed_avoid_com_addref_release_on_command_list() {
        #[repr(C)]
        struct FakeDrawList {
            vt: *const usize,
            addref_calls: AtomicU32,
            release_calls: AtomicU32,
            draw_calls: AtomicU32,
            draw_indexed_calls: AtomicU32,
            set_gfx_rs_calls: AtomicU32,
        }
        unsafe extern "system" fn count_addref(this: *mut c_void) -> u32 {
            (*this.cast::<FakeDrawList>()).addref_calls.fetch_add(1, Ordering::SeqCst) + 1
        }
        unsafe extern "system" fn count_release(this: *mut c_void) -> u32 {
            (*this.cast::<FakeDrawList>()).release_calls.fetch_add(1, Ordering::SeqCst)
        }
        unsafe extern "system" fn on_draw(this: *mut c_void, _: u32, _: u32, _: u32, _: u32) {
            (*this.cast::<FakeDrawList>()).draw_calls.fetch_add(1, Ordering::SeqCst);
        }
        unsafe extern "system" fn on_draw_indexed(this: *mut c_void, _: u32, _: u32, _: u32, _: i32, _: u32) {
            (*this.cast::<FakeDrawList>()).draw_indexed_calls.fetch_add(1, Ordering::SeqCst);
        }
        unsafe extern "system" fn on_set_gfx_rs(this: *mut c_void, _: *mut c_void) {
            (*this.cast::<FakeDrawList>()).set_gfx_rs_calls.fetch_add(1, Ordering::SeqCst);
        }

        let mut vt = [0usize; 64];
        vt[1] = count_addref as usize;
        vt[2] = count_release as usize;
        vt[12] = on_draw as usize;
        vt[13] = on_draw_indexed as usize;
        vt[30] = on_set_gfx_rs as usize;

        let fake_rs_vt = [0usize; 8];
        let fake_rs = Box::new(fake_rs_vt.as_ptr());
        let rs_raw = (&*fake_rs as *const *const usize) as usize;

        let fake = Box::new(FakeDrawList {
            vt: vt.as_ptr(),
            addref_calls: AtomicU32::new(0),
            release_calls: AtomicU32::new(0),
            draw_calls: AtomicU32::new(0),
            draw_indexed_calls: AtomicU32::new(0),
            set_gfx_rs_calls: AtomicU32::new(0),
        });
        let this = (&*fake as *const FakeDrawList) as *mut c_void;

        with(this, |s| {
            s.pso = 0x7E57_9100;
            s.rs_gfx = rs_raw;
        });

        unsafe {
            draw_instanced(this, 3, 1, 0, 0);
            draw_indexed_instanced(this, 6, 1, 0, 0, 0);
        }

        assert_eq!(fake.draw_calls.load(Ordering::SeqCst), 1);
        assert_eq!(fake.draw_indexed_calls.load(Ordering::SeqCst), 1);
        assert_eq!(fake.set_gfx_rs_calls.load(Ordering::SeqCst), 2);
        assert_eq!(fake.addref_calls.load(Ordering::SeqCst), 0, "draw hot path must not AddRef command list");
        assert_eq!(fake.release_calls.load(Ordering::SeqCst), 0, "draw hot path must not Release command list");

        remove_state_for_test(this);
    }

    #[test]
    fn pc_gfx_ops_o1_table_preserves_replay_order_compaction_and_overflow_slots() {
        let mut ops = PcGfxOps::default();
        assert_eq!(ops.len(), 0);
        // Updating the tail keyed entry overwrites in place without growing `entries`.
        ops.set_table(0, 0x100);
        ops.set_table(0, 0x200);
        assert_eq!(ops.len(), 1);
        assert_eq!(ops.entries.len(), 1);

        // Interleave constants with keyed ops; re-setting an earlier key moves it to the end.
        ops.push_constant(5, 11, 0);
        ops.set_cbv(2, 0xA00);
        ops.set_srv(2, 0xB00);
        ops.set_uav(2, 0xC00);
        ops.set_table(0, 0x300);
        ops.set_cbv(2, 0xD00);
        // Overflow root index >= 64 must also replace in place / move to end cleanly.
        ops.set_srv(70, 0xE00);
        ops.push_constants(6, RootWords::from_slice(&[1, 2, 3]), 4);
        ops.set_srv(70, 0xF00);

        let snap = |o: &PcGfxOps| -> Vec<(u8, u32, u64)> {
            o.iter()
                .map(|op| match op {
                    PcGfxOp::Table(i, v) => (0, *i, *v),
                    PcGfxOp::Constant(i, v, o) => (1, *i, (*v as u64) | ((*o as u64) << 32)),
                    PcGfxOp::Constants(i, w, o) => (2, *i, (w.len() as u64) | ((*o as u64) << 32)),
                    PcGfxOp::Cbv(i, v) => (3, *i, *v),
                    PcGfxOp::Srv(i, v) => (4, *i, *v),
                    PcGfxOp::Uav(i, v) => (5, *i, *v),
                })
                .collect()
        };
        let expected = vec![
            (1, 5, 11),
            (4, 2, 0xB00),
            (5, 2, 0xC00),
            (0, 0, 0x300),
            (3, 2, 0xD00),
            (2, 6, 3 | (4u64 << 32)),
            (4, 70, 0xF00),
        ];
        assert_eq!(ops.len(), expected.len());
        assert_eq!(snap(&ops), expected);
        // Indexing must resolve live ops transparently even with tombstones present.
        assert!(matches!(ops[0], PcGfxOp::Constant(5, 11, 0)));
        assert!(matches!(ops[6], PcGfxOp::Srv(70, 0xF00)));
        // Clone compacts tombstones and stays functionally identical.
        let cloned = ops.clone();
        assert_eq!(cloned.entries.len(), cloned.len());
        assert_eq!(snap(&cloned), expected);

        // Stress 2,000 alternating keyed updates: compaction must bound backing vec length.
        ops.clear();
        for step in 0..2000u64 {
            ops.set_table((step % 4) as u32, 0x1000 + step);
            ops.set_cbv((step % 4) as u32, 0x2000 + step);
        }
        assert_eq!(ops.len(), 8);
        assert!(ops.entries.len() < 64, "compaction must keep entries bounded (got {})", ops.entries.len());
    }

    #[test]
    fn shared_view_and_pinned_generation_caches_reset_on_invalidation() {
        let mut s = State {
            shared_view_noted: true,
            last_pinned_gen: 0x1234,
            cached_gfx_pso: (0x1234, 0x5678, 0x9ABC),
            cached_cs_pso: (0x1234, 0x5678, 0x9ABC, Some(12)),
            pc_bound_pso: 0xDEAD,
            pc_bound_derived_for_base: 0xBEEF,
            ..Default::default()
        };
        s.invalidate_pc_root_both();
        assert!(!s.shared_view_noted);
        assert_eq!(s.last_pinned_gen, 0);
        assert_eq!(s.cached_gfx_pso, (0, 0, 0));
        assert_eq!(s.cached_cs_pso, (0, 0, 0, None));
        assert_eq!(s.pc_bound_pso, 0);
        assert_eq!(s.pc_bound_derived_for_base, 0);
    }

    #[test]
    fn split_clears_table_cache_so_continuation_draw_records_targets() {
        let _guard = super::super::vram::VRAM_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let from = 0xDEAD_2001usize;
        let to = 0xDEAD_2002usize;
        let tracked = 0xDEAD_3001usize;
        let sampled = 0xDEAD_3002usize;
        unsafe {
            super::super::list_x::on_create(from as *mut c_void, 0, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
            super::super::list_x::on_create(to as *mut c_void, 0, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        }
        let layout = Arc::new(Layout {
            params: vec![super::super::console_list::Param::Table { at: 0 }],
            size: 4,
            ..Default::default()
        });
        let args = 0x1000u32.to_le_bytes().to_vec();
        let (lp, hh) = table_offsets_key(Some(&layout), &args);
        let gen0 = super::super::console_heap::view_write_gen();
        with(from as *mut c_void, |s| {
            s.layout = Some(Arc::clone(&layout));
            s.args = args.clone();
            s.table_targets_compute = TableTargetCache {
                valid: true,
                layout_ptr: lp,
                offsets_hash: hh,
                view_gen: gen0,
            };
            s.table_targets_gfx = s.table_targets_compute;
        });

        // Real split MUST invalidate both table target caches on continuation segment `to`.
        let prepared = prepare_split(from as *mut c_void, to as *mut c_void, 0);
        install_prepared_split(prepared);
        let (comp_valid, gfx_valid) = with(to as *mut c_void, |s| {
            (
                s.table_targets_compute.matches(lp, hh, gen0),
                s.table_targets_gfx.matches(lp, hh, gen0),
            )
        });
        assert!(!comp_valid, "compute table cache must be cleared on split");
        assert!(!gfx_valid, "gfx table cache must be cleared on split");

        // Place `tracked` in `placements::REGISTRY` so `retain_live` keeps it and drops `sampled`.
        let prev_tracked = super::super::placements::register_for_test(tracked, 0x9200_0000);
        let mut raw = vec![sampled, tracked, tracked];
        finish_table_target_scan(to as *mut c_void, false, &layout, &args, gen0, &mut raw, 100);
        let mut collected = Vec::new();
        super::super::list_x::collect_target_uses_into(to, &mut collected);
        assert_eq!(collected, vec![tracked], "continuation draw must record tracked target only");
        assert!(with(to as *mut c_void, |s| s.table_targets_compute.matches(lp, hh, gen0)));

        // Benchmark real key hashing + view_write_gen + cache lookup + miss recording.
        let t0 = std::time::Instant::now();
        let mut hits = 0u64;
        for i in 0..6000usize {
            let (k_lp, k_hh) = table_offsets_key(Some(&layout), &args);
            let vg = super::super::console_heap::view_write_gen();
            let hit = with(to as *mut c_void, |s| s.table_targets_compute.matches(k_lp, k_hh, vg));
            if hit && i % 2 == 0 {
                hits += 1;
            }
        }
        let hit_ns = t0.elapsed().as_nanos();
        println!("table_target_cache real hit bench (6000 lookups): hits={hits}, elapsed={hit_ns}ns ({:.1}ns/op)", hit_ns as f64 / 6000.0);

        super::super::placements::unregister_for_test(tracked, prev_tracked);
        super::super::list_x::on_release(from);
        super::super::list_x::on_release(to);
    }

    #[test]
    fn parse_record_table_targets_defaults_off_and_accepts_truthy_values() {
        assert!(!parse_record_table_targets(None));
        assert!(!parse_record_table_targets(Some("")));
        assert!(!parse_record_table_targets(Some("0")));
        assert!(!parse_record_table_targets(Some("off")));
        assert!(!parse_record_table_targets(Some("false")));
        assert!(!parse_record_table_targets(Some("no")));
        assert!(parse_record_table_targets(Some("1")));
        assert!(parse_record_table_targets(Some("on")));
        assert!(parse_record_table_targets(Some("true")));
        assert!(parse_record_table_targets(Some(" TRUE ")));
    }
}

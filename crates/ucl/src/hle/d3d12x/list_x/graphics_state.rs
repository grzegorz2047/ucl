//! Graphics state bindings, depth bias and PSO tracking, predication, and nested occlusion queries.
use super::*;

/// a query: (heap, index)
pub(super) type Query = (usize, u32);

/// Number of command lists currently inside an active occlusion query (zero-cost fast-path guard
/// for `note_dropped_draw` on the hot draw path).
pub(super) static ACTIVE_OCCLUSION_LISTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// One list's occlusion queries: the one active on the PC (with its type and whether any draw
/// inside it was skipped or rendered with a pending stand-in PSO) and the outer ones it ended early.
#[derive(Default)]
pub(super) struct Occlusion {
    pub(super) active: Option<(Query, D3D12_QUERY_TYPE, bool)>,
    pub(super) ended_early: Vec<Query>,
}

impl Drop for Occlusion {
    fn drop(&mut self) {
        if self.active.is_some() {
            ACTIVE_OCCLUSION_LISTS.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Occlusion {
    /// Begin `q` on the PC; Some(outer): end that one on the PC first.
    pub(super) fn begin(&mut self, q: Query, ty: D3D12_QUERY_TYPE) -> Option<(Query, D3D12_QUERY_TYPE)> {
        let outer = self.active.replace((q, ty, false));
        match outer {
            None => {
                ACTIVE_OCCLUSION_LISTS.fetch_add(1, Ordering::Relaxed);
                None
            }
            Some((o, oty, _)) => {
                self.ended_early.push(o);
                Some((o, oty))
            }
        }
    }

    /// End the currently active PC query early (e.g. before a `KickoffX` split), so `EndQuery`
    /// later resolves it as visible.
    pub(super) fn end_active_early(&mut self) -> Option<(Query, D3D12_QUERY_TYPE)> {
        let (q, ty, _) = self.active.take()?;
        ACTIVE_OCCLUSION_LISTS.fetch_sub(1, Ordering::Relaxed);
        self.ended_early.push(q);
        Some((q, ty))
    }

    /// Record that a draw inside the currently active occlusion query was skipped or used a
    /// pending stand-in PSO, so the query must resolve as visible rather than falsely culling.
    pub(super) fn mark_dropped_draw(&mut self) {
        if let Some(a) = &mut self.active {
            a.2 = true;
        }
    }

    /// Returns `(forward_pc_end, force_visible)`:
    /// - `forward_pc_end`: whether the PC list must call `EndQuery` for `q`.
    /// - `force_visible`: whether `ResolveQueryData` must overwrite `q` with a visible count
    ///   (either an outer nested/split query ended early, or an active query that saw a dropped draw).
    pub(super) fn end(&mut self, q: Query) -> (bool, bool) {
        if self.active.is_some_and(|(a, _, _)| a == q) {
            let (_, _, dropped) = self.active.take().unwrap();
            ACTIVE_OCCLUSION_LISTS.fetch_sub(1, Ordering::Relaxed);
            return (true, dropped);
        }
        match self.ended_early.iter().position(|e| *e == q) {
            Some(i) => {
                self.ended_early.swap_remove(i);
                (false, true)
            }
            None => (true, false),
        }
    }
}

/// Called by `bind` when a graphics draw on `list` is skipped or uses a pending stand-in PSO:
/// if `list` currently has an open occlusion query, force it to resolve as visible so the title
/// does not falsely occlusion-cull world geometry while shaders compile or fail to bind.
pub(in crate::hle::d3d12x) fn note_dropped_draw(list: *mut c_void) {
    if list.is_null() || ACTIVE_OCCLUSION_LISTS.load(Ordering::Relaxed) == 0 {
        return;
    }
    LISTS.with_if_present(list as usize, |s| {
        s.occlusion.mark_dropped_draw();
    });
}

/// Recorded `OMSetRenderTargets` state for `KickoffX` restoration and `UCL_TRACE_FRAME`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RenderTargets {
    /// Requested `NumRenderTargetDescriptors` (clamped to D3D12 max 8; 0 if `handles` is empty).
    pub(super) num_targets: u32,
    /// Saved descriptor handles: 1 base handle when `single != 0` and `num_targets > 0`,
    /// otherwise `num_targets` handles.
    pub(super) handles: Vec<usize>,
    pub(super) single: i32,
    pub(super) dsv: Option<usize>,
}

/// D3D12 maximum viewports / scissor rects per pipeline
/// (`D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE`).
pub(super) const MAX_VIEWPORTS_SCISSORS: usize = 16;

/// Bitmask flags tracking which fixed-function fields match the live PC command list for
/// redundant-call deduplication.
pub(super) const DEDUP_VIEWPORTS: u8 = 1 << 0;
pub(super) const DEDUP_SCISSORS: u8 = 1 << 1;
const DEDUP_BLEND: u8 = 1 << 2;
const DEDUP_STENCIL: u8 = 1 << 3;
const DEDUP_DEPTH_BOUNDS: u8 = 1 << 4;
pub(super) const DEDUP_TOPOLOGY: u8 = 1 << 5;

const ZERO_VIEWPORT: D3D12_VIEWPORT = D3D12_VIEWPORT {
    TopLeftX: 0.0,
    TopLeftY: 0.0,
    Width: 0.0,
    Height: 0.0,
    MinDepth: 0.0,
    MaxDepth: 0.0,
};

const ZERO_RECT: windows::Win32::Foundation::RECT = windows::Win32::Foundation::RECT {
    left: 0,
    top: 0,
    right: 0,
    bottom: 0,
};

#[inline]
fn viewport_bits_eq(a: &D3D12_VIEWPORT, b: &D3D12_VIEWPORT) -> bool {
    a.TopLeftX.to_bits() == b.TopLeftX.to_bits()
        && a.TopLeftY.to_bits() == b.TopLeftY.to_bits()
        && a.Width.to_bits() == b.Width.to_bits()
        && a.Height.to_bits() == b.Height.to_bits()
        && a.MinDepth.to_bits() == b.MinDepth.to_bits()
        && a.MaxDepth.to_bits() == b.MaxDepth.to_bits()
}

#[inline]
fn rect_eq(a: &windows::Win32::Foundation::RECT, b: &windows::Win32::Foundation::RECT) -> bool {
    a.left == b.left && a.top == b.top && a.right == b.right && a.bottom == b.bottom
}

/// Fixed-capacity inline viewport buffer (zero per-call heap allocation).
#[derive(Clone, Copy)]
pub(super) struct InlineViewports {
    items: [D3D12_VIEWPORT; MAX_VIEWPORTS_SCISSORS],
    len: u8,
}

impl Default for InlineViewports {
    fn default() -> Self {
        Self { items: [ZERO_VIEWPORT; MAX_VIEWPORTS_SCISSORS], len: 0 }
    }
}

impl InlineViewports {
    #[inline]
    pub(super) fn as_slice(&self) -> &[D3D12_VIEWPORT] {
        &self.items[..self.len as usize]
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub(super) fn matches_bits(&self, slice: &[D3D12_VIEWPORT]) -> bool {
        self.len as usize == slice.len()
            && self.as_slice().iter().zip(slice.iter()).all(|(a, b)| viewport_bits_eq(a, b))
    }

    #[inline]
    pub(super) fn set(&mut self, slice: &[D3D12_VIEWPORT]) {
        debug_assert!(slice.len() <= MAX_VIEWPORTS_SCISSORS);
        self.items[..slice.len()].copy_from_slice(slice);
        self.len = slice.len() as u8;
    }
}

/// Fixed-capacity inline scissor-rect buffer (zero per-call heap allocation).
#[derive(Clone, Copy)]
pub(super) struct InlineScissors {
    items: [windows::Win32::Foundation::RECT; MAX_VIEWPORTS_SCISSORS],
    len: u8,
}

impl Default for InlineScissors {
    fn default() -> Self {
        Self { items: [ZERO_RECT; MAX_VIEWPORTS_SCISSORS], len: 0 }
    }
}

impl InlineScissors {
    #[inline]
    pub(super) fn as_slice(&self) -> &[windows::Win32::Foundation::RECT] {
        &self.items[..self.len as usize]
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub(super) fn matches(&self, slice: &[windows::Win32::Foundation::RECT]) -> bool {
        self.len as usize == slice.len()
            && self.as_slice().iter().zip(slice.iter()).all(|(a, b)| rect_eq(a, b))
    }

    #[inline]
    pub(super) fn set(&mut self, slice: &[windows::Win32::Foundation::RECT]) {
        debug_assert!(slice.len() <= MAX_VIEWPORTS_SCISSORS);
        self.items[..slice.len()].copy_from_slice(slice);
        self.len = slice.len() as u8;
    }
}

/// Cached native `ID3D12GraphicsCommandList9::RSSetDepthBias` dispatch state per command list.
/// Never retains an owned COM reference inside `LISTS` (which would cycle and leak the list).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum NativeDepthBiasCache {
    /// Not yet probed via `QueryInterface(IID_ID3D12GraphicsCommandList9)`.
    #[default]
    Unprobed,
    /// Probed and unsupported on this list; skip `QueryInterface` on subsequent calls.
    Unsupported,
    /// Same-identity interface (`cl9.as_raw() == list`): invoke slot 82 directly without
    /// `QueryInterface`, checking the current vtable pointer to follow any `Reset()` vtable swap.
    DirectSlot { vtable: usize, set_depth_bias: usize },
    /// Distinct COM tearoff (`cl9.as_raw() != list`, e.g. debug layer): query on demand.
    Tearoff,
}

/// D3D12 maximum vertex buffer input slots (`D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT`).
pub(super) const MAX_VB_SLOTS: usize = 32;

/// Flat stack-stored vertex buffer bindings (`[Option<...>; 32]`) replacing `BTreeMap` in
/// [`Bindings`] to eliminate heap allocations on every `IASetVertexBuffers` call and `Bindings::clone`.
#[derive(Clone)]
pub(super) struct VertexBufferSlots {
    views: [Option<D3D12_VERTEX_BUFFER_VIEW>; MAX_VB_SLOTS],
    titles: [Option<(u64, u32, u32)>; MAX_VB_SLOTS],
    /// Bitmask of populated slots in `0..32` for O(1) empty checks and ascending iteration.
    mask: u32,
}

impl Default for VertexBufferSlots {
    fn default() -> Self {
        Self {
            views: [None; MAX_VB_SLOTS],
            titles: [None; MAX_VB_SLOTS],
            mask: 0,
        }
    }
}

impl VertexBufferSlots {
    #[inline]
    pub(super) fn set(&mut self, slot: u32, view: D3D12_VERTEX_BUFFER_VIEW, title: (u64, u32, u32)) {
        if let Some(idx) = (slot as usize).checked_sub(0).filter(|&i| i < MAX_VB_SLOTS) {
            self.views[idx] = Some(view);
            self.titles[idx] = Some(title);
            self.mask |= 1u32 << idx;
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn get_view(&self, slot: u32) -> Option<D3D12_VERTEX_BUFFER_VIEW> {
        let idx = slot as usize;
        if idx < MAX_VB_SLOTS { self.views[idx] } else { None }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn get_title(&self, slot: u32) -> Option<(u64, u32, u32)> {
        let idx = slot as usize;
        if idx < MAX_VB_SLOTS { self.titles[idx] } else { None }
    }

    #[inline]
    pub(super) fn first_title(&self) -> Option<(u32, (u64, u32, u32))> {
        if self.mask == 0 {
            return None;
        }
        let slot = self.mask.trailing_zeros();
        self.titles[slot as usize].map(|t| (slot, t))
    }

    #[inline]
    pub(super) fn iter_views(&self) -> impl Iterator<Item = (u32, &D3D12_VERTEX_BUFFER_VIEW)> {
        let mut bits = self.mask;
        std::iter::from_fn(move || {
            while bits != 0 {
                let slot = bits.trailing_zeros();
                bits &= bits - 1;
                if let Some(v) = self.views[slot as usize].as_ref() {
                    return Some((slot, v));
                }
            }
            None
        })
    }

    #[inline]
    pub(super) fn iter_titles(&self) -> impl Iterator<Item = (u32, (u64, u32, u32))> + '_ {
        let mut bits = self.mask;
        std::iter::from_fn(move || {
            while bits != 0 {
                let slot = bits.trailing_zeros();
                bits &= bits - 1;
                if let Some(t) = self.titles[slot as usize] {
                    return Some((slot, t));
                }
            }
            None
        })
    }

    #[inline]
    pub(super) fn iter_titles_and_views(
        &self,
    ) -> impl Iterator<Item = (u32, (u64, u32, u32), Option<D3D12_VERTEX_BUFFER_VIEW>)> + '_ {
        let mut bits = self.mask;
        std::iter::from_fn(move || {
            while bits != 0 {
                let slot = bits.trailing_zeros();
                bits &= bits - 1;
                if let Some(t) = self.titles[slot as usize] {
                    return Some((slot, t, self.views[slot as usize]));
                }
            }
            None
        })
    }
}

/// What console code set on a list that a PC Reset clears: `KickoffX` closes, submits and
/// resets the PC list mid-recording, and on the console a kickoff leaves the list's state as it
/// was – so it is set again (descriptor heaps above all: translated shaders index the bound
/// heap, and a draw without one reads garbage descriptors).
#[derive(Default, Clone)]
pub(super) struct Bindings {
    pub(super) heaps: Vec<usize>,
    pub(super) has_sampler_heap: bool,
    pub(super) shared_view_heap: bool,
    pub(super) topology: Option<u32>,
    pub(super) viewports: InlineViewports,
    pub(super) scissors: InlineScissors,
    /// Last blend factor as exact IEEE-754 bit patterns (`f32::to_bits`).
    pub(super) blend: Option<[u32; 4]>,
    pub(super) stencil: Option<u32>,
    /// Bitmask (`DEDUP_*`) of fixed-function states whose cached values match the live PC list.
    pub(super) fixed_dedup_valid: u8,
    pub(super) vertex_buffers: VertexBufferSlots,
    pub(super) render_targets: Option<RenderTargets>,
    /// the title's (address, bytes, format) of the index buffer (`UCL_TRACE_FRAME`)
    pub(super) index_title: Option<(u64, u32, i32)>,
    /// the title set the console's rect list topology
    pub(super) rect_list: bool,
    /// latest raw arguments `(a1, a2, a3)` passed to console command-list slot `#142` (quad sample mask)
    pub(super) quad_sample_mask: Option<(usize, usize, usize)>,
    /// Last `real::native_pso_bind_epoch(list)` observed when `ListState::native_bias` matched
    /// the PC command list (`u64::MAX` when invalidated by a local `PC_SET_PIPELINE_STATE`).
    pub(super) native_bias_epoch: u64,
    /// Last `DepthClipEnable` boolean passed via `RSSetDepthBiasX` arg 5 (None = not overridden).
    pub(super) depth_clip_enable: Option<bool>,
    /// Draws executed (`prepare_draw`) since the latest `RSSetDepthBiasX` on the current PSO
    /// (diagnostic counter for `SetPipelineState` clear-logging).
    pub(super) draws_since_bias_set: u32,
    /// True after `on_set_pipeline_state` cleared a non-None dynamic depth bias, until the next
    /// `RSSetDepthBiasX`, `Reset`, or `ClearState` (diagnostic flag for `DRAWS_AFTER_PSO_CLEARED_BIAS`).
    pub(super) cleared_bias_on_pso_switch: bool,
}

/// Whether `list` draws rect lists now, and the title's vertex buffers (slot, (address, bytes, stride)).
pub(in crate::hle::d3d12x) fn rect_list_state(list: *mut c_void) -> Option<Vec<(u32, (u64, u32, u32), Option<D3D12_VERTEX_BUFFER_VIEW>)>> {
    LISTS
        .with_if_present(list as usize, |s| {
            let b = &s.bindings;
            b.rect_list.then(|| b.vertex_buffers.iter_titles_and_views().collect())
        })
        .flatten()
}

/// `UCL_TRACE_FRAME`: the fixed-function state a list last set (topology, first viewport and
/// scissor, render targets) as text, and what the bound DSV names (`UCL_DUMP_TARGETS` keeps that).
pub(in crate::hle::d3d12x) fn state_summary(list: *mut c_void) -> String {
    let mut out = String::new();
    let mut dsv = None;
    with_bindings(list, |b| {
        dsv = b.render_targets.as_ref().and_then(|rt| rt.dsv);
        let vp = b.viewports.as_slice().first().map(|v| (v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth));
        let sc = b.scissors.as_slice().first().map(|r| (r.left, r.top, r.right, r.bottom));
        out = format!(
            "topology {:?}, stencil ref {:?}, viewport {vp:?} ({} set), scissor {sc:?} ({} set), render targets {:?}{}",
            b.topology,
            b.stencil,
            b.viewports.len(),
            b.scissors.len(),
            b.render_targets.as_ref().map(|rt| (rt.num_targets as usize, rt.dsv.is_some())),
            b.render_targets.as_ref().and_then(|rt| rt.dsv).map_or(String::new(), |d| format!(", DSV {d:#x}"))
        );
    });
    // (after the bindings' lock: the map has its own; the resource is taken with a reference of
    // its own there, since another CreateDepthStencilView at the handle releases the map's)
    if let Some(x) = dsv.and_then(super::super::present::rtv_resource).and_then(|r| unsafe { super::super::present::view_resource(r) }) {
        let d = unsafe { x.GetDesc() };
        // flags: the resource's; the view's (1 read-only depth, 2 read-only stencil) when `depth_uav` keeps the DSV
        out += &format!(" names {:#x} {}x{} PC format {} flags {:#x}", x.as_raw() as usize, d.Width, d.Height, d.Format.0, d.Flags.0);
        if let Some(f) = dsv.and_then(super::super::depth_uav::dsv_flags) {
            out += &format!(", view flags {f:#x}");
        }
    }
    out
}

/// `UCL_TRACE_FRAME`: the vertex and index buffers a list binds, with their first vertices
/// and indices as the CPU sees the title's memory.
pub(in crate::hle::d3d12x) unsafe fn geometry_summary(list: *mut c_void, draw: (bool, u32, u32, u32, i32)) -> String {
    let (vbs, ib) = {
        let mut out = (Vec::new(), None);
        with_bindings(list, |b| out = (b.vertex_buffers.iter_titles().collect::<Vec<_>>(), b.index_title));
        out
    };
    let words = |a: u64, n: usize| -> Option<Vec<u32>> {
        (a != 0 && crate::gpu::shader::readable(a as usize, 4 * n)).then(|| (0..n).map(|k| ((a as usize + 4 * k) as *const u32).read_unaligned()).collect())
    };
    let mut out = Vec::new();
    for (slot, (a, size, stride)) in vbs {
        let per = (stride as usize / 4).clamp(1, 12);
        let verts: Vec<String> = (0..4u64).filter_map(|i| words(a + i * stride as u64, per).map(|w| format!("{w:x?}"))).collect();
        out.push(format!("VB{slot} {a:#x} ({size} bytes, stride {stride}): {}", verts.join(" ")));
    }
    // the vertices the draw names: through its indices (indexed) or from its first vertex
    let (indexed, count, _, first, base) = draw;
    let n = count.min(6) as usize;
    let names: Option<Vec<u64>> = if indexed {
        ib.and_then(|(a, _, fmt)| {
            let w = if fmt == 57 { 2 } else { 4 };
            let at = a as usize + w * first as usize;
            (a != 0 && crate::gpu::shader::readable(at, w * n)).then(|| {
                (0..n).map(|k| if w == 2 { ((at + 2 * k) as *const u16).read_unaligned() as u64 } else { ((at + 4 * k) as *const u32).read_unaligned() as u64 }).map(|i| (i as i64 + base as i64) as u64).collect()
            })
        })
    } else {
        Some((0..n as u64).map(|k| first as u64 + k).collect())
    };
    out.push(format!("IB {:x?}; the draw's vertices (as indexed now) {names:?}", ib.map(|(a, size, fmt)| (a, size, fmt))));
    // the title fills ring buffers after recording a draw: the vertices are read again when
    // the list is executed (`dump_pending_geometry`)
    if let Some((_, vb)) = vbs_first(list) {
        PENDING_GEOMETRY.lock().unwrap().push((list as usize, vb, ib, draw));
    }
    out.join("; ")
}

/// draws whose vertices are dumped when their list runs: (list, (VB address, bytes, stride),
/// (IB address, bytes, format), draw arguments)
#[allow(clippy::type_complexity)]
static PENDING_GEOMETRY: Mutex<Vec<(usize, (u64, u32, u32), Option<(u64, u32, i32)>, (bool, u32, u32, u32, i32))>> = Mutex::new(Vec::new());

/// `UCL_TRACE_FRAME`: the vertices of traced draws as the title's memory holds them at the
/// next present (the CPU has written the frame's vertices by then).
pub(in crate::hle::d3d12x) unsafe fn dump_pending_geometry() {
    let mine: Vec<_> = std::mem::take(&mut *PENDING_GEOMETRY.lock().unwrap());
    for (_, (a, _, stride), ib, (indexed, count, _, first, base)) in mine {
        let n = count.min(48) as usize;
        let names: Vec<u64> = match (indexed, ib) {
            (true, Some((ia, _, fmt))) => {
                let w = if fmt == 57 { 2 } else { 4 };
                let at = ia as usize + w * first as usize;
                if !crate::gpu::shader::readable(at, w * n) {
                    continue;
                }
                (0..n).map(|k| if w == 2 { ((at + 2 * k) as *const u16).read_unaligned() as u64 } else { ((at + 4 * k) as *const u32).read_unaligned() as u64 }).map(|i| (i as i64 + base as i64) as u64).collect()
            }
            _ => (0..n as u64).map(|k| first as u64 + k).collect(),
        };
        let per = (stride as usize / 4).clamp(1, 12);
        let mut unique = names.clone();
        unique.sort_unstable();
        unique.dedup();
        let verts: Vec<String> = unique
            .iter()
            .take(24)
            .map(|&i| {
                let at = (a + i * stride as u64) as usize;
                let w: Option<Vec<u32>> = crate::gpu::shader::readable(at, 4 * per).then(|| (0..per).map(|k| ((at + 4 * k) as *const u32).read_unaligned()).collect());
                format!("v{i}: {w:x?}")
            })
            .collect();
        crate::xlog_info!("frame trace: … its vertices at the present (VB {a:#x}, stride {stride}, indices {names:?}): {}", verts.join("; "));
    }
}

fn vbs_first(list: *mut c_void) -> Option<(u32, (u64, u32, u32))> {
    let mut first = None;
    with_bindings(list, |b| first = b.vertex_buffers.first_title());
    first
}

/// The depth-stencil view handle a list last bound (`UCL_TRACE_FRAME`).
pub(in crate::hle::d3d12x) fn bound_dsv(list: *mut c_void) -> Option<usize> {
    let mut d = None;
    with_bindings(list, |b| d = b.render_targets.as_ref().and_then(|rt| rt.dsv));
    d
}

/// depth-stencil views bound by draws that read a watched target: their clears are traced
pub(super) static WATCHED_DSVS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

pub(in crate::hle::d3d12x) fn watch_dsv(dsv: usize) {
    let mut g = WATCHED_DSVS.lock().unwrap();
    if !g.contains(&dsv) && g.len() < 8 {
        g.push(dsv);
    }
}

pub(super) fn with_bindings(list: *mut c_void, f: impl FnOnce(&mut Bindings)) {
    LISTS.with(list as usize, |s| f(&mut s.bindings));
}

/// (tests) The view heaps UCL counts as bound on `list`; forgetting the list with `forget`.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn bound_heaps(list: *mut c_void, forget: bool) -> Vec<usize> {
    let mut heaps = Vec::new();
    with_bindings(list, |b| heaps = b.heaps.clone());
    if forget {
        drop(LISTS.remove(list as usize));
    }
    heaps
}

pub(super) const PC_IA_SET_PRIMITIVE_TOPOLOGY: usize = 20;

pub(super) const PC_RS_SET_VIEWPORTS: usize = 21;

pub(super) const PC_RS_SET_SCISSOR_RECTS: usize = 22;

pub(super) const PC_OM_SET_BLEND_FACTOR: usize = 23;

pub(super) const PC_OM_SET_STENCIL_REF: usize = 24;

pub(super) const PC_OM_SET_RENDER_TARGETS: usize = 46;

/// PC vtable slot of `ID3D12GraphicsCommandList9::RSSetDepthBias`.
pub(super) const PC_RS_SET_DEPTH_BIAS: usize = 82;

/// console #20 IASetPrimitiveTopology (PC #20)
/// The console's rect list (AMD's DI_PT_RECTLIST, 0x11): three vertices of a rectangle, the
/// fourth implied. The PC has no such topology: the draw is a triangle list, and a translated
/// pipeline of topology type 19 completes each rect in a geometry shader (`pso::rect_list_gs`);
/// where it has none (refused, see `real::rect_list_gs`) each rect is drawn as the triangle of
/// its three vertices (a retail game's full-screen passes).
pub(super) const RECT_LIST: u32 = 17;

pub(in crate::hle::d3d12x) unsafe extern "system" fn ia_set_topology_x(this: *mut c_void, t: u32) {
    // a topology the PC does not have (console ones): logged once each
    if !matches!(t, 0..=5 | 10..=13 | 33..=64) {
        static SEEN: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
        let new = {
            let mut g = SEEN.lock().unwrap();
            let n = !g.contains(&t);
            if n {
                g.push(t);
            }
            n
        };
        if new {
            crate::xlog_warn!("D3D12.X: IASetPrimitiveTopology({t}) – a console topology the PC does not have{}", if t == RECT_LIST { ": rect lists are drawn as triangle lists, completed by a GS in rect list pipelines" } else { "" });
        }
    }
    if super::super::bind::queue_topology(this, t) {
        return;
    }
    apply_topology(this, t);
}

pub(in crate::hle::d3d12x) unsafe fn apply_topology(this: *mut c_void, t: u32) {
    let rect = t == RECT_LIST;
    let pc_t = if rect { windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST.0 as u32 } else { t };
    let mut redundant = false;
    with_bindings(this, |b| {
        if (b.fixed_dedup_valid & DEDUP_TOPOLOGY) != 0 && b.topology == Some(pc_t) {
            redundant = true;
        } else {
            b.topology = Some(pc_t);
            b.fixed_dedup_valid |= DEDUP_TOPOLOGY;
        }
        b.rect_list = rect;
    });
    if redundant {
        return;
    }
    pc::<unsafe extern "system" fn(*mut c_void, u32)>(this, PC_IA_SET_PRIMITIVE_TOPOLOGY)(this, pc_t)
}

/// Current bound primitive topology (PC enum value) and whether the title originally set
/// console `RECT_LIST` (`17`) on this command list.
pub(in crate::hle::d3d12x) fn current_topology(this: *mut c_void) -> (Option<u32>, bool) {
    let mut out = (None, false);
    with_bindings(this, |b| out = (b.topology, b.rect_list));
    out
}

static QUAD_MASK_CALLS: AtomicU64 = AtomicU64::new(0);
static QUAD_MASK_DRAWS_TOTAL: AtomicU64 = AtomicU64::new(0);
static QUAD_MASK_DRAWS_NONTRIVIAL: AtomicU64 = AtomicU64::new(0);
static QUAD_MASK_DRAWS_ZERO: AtomicU64 = AtomicU64::new(0);

/// Classify a raw `#142` quad-sample-mask argument word (`a1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QuadMaskKind {
    Full,
    Zero,
    Partial,
}

pub(super) fn classify_quad_mask(a1: usize) -> QuadMaskKind {
    let mask = a1 as u64;
    if mask == 0 {
        QuadMaskKind::Zero
    } else if mask == u64::MAX {
        QuadMaskKind::Full
    } else {
        QuadMaskKind::Partial
    }
}

/// console #142 (quad sample mask): record raw arguments `(a1, a2, a3)` in list bindings and
/// log the first 32 distinct argument patterns so Phase 2 can wire exact PS quad-mask variants.
pub(in crate::hle::d3d12x) unsafe extern "system" fn set_quad_sample_mask_x(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    a3: usize,
) -> i32 {
    let calls = QUAD_MASK_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if !this.is_null() {
        with_bindings(this, |b| b.quad_sample_mask = Some((a1, a2, a3)));
        super::super::bind::set_quad_sample_mask(this, a1 as u64);
    }
    static SEEN: Mutex<Option<HashSet<(usize, usize, usize)>>> = Mutex::new(None);
    let log_unique = {
        let mut g = SEEN.lock().unwrap();
        let set = g.get_or_insert_with(HashSet::new);
        set.len() < 32 && set.insert((a1, a2, a3))
    };
    if log_unique {
        crate::xlog_info!(
            "D3D12.X: [QUAD-MASK] #142 call #{calls} kind={:?} args=({a1:#x}, {a2:#x}, {a3:#x})",
            classify_quad_mask(a1)
        );
    } else if calls.is_power_of_two() && calls >= 64 {
        crate::xlog_info!(
            "D3D12.X: [QUAD-MASK] #142 summary: calls={calls} draws_with_state={} nontrivial={} zero={}",
            QUAD_MASK_DRAWS_TOTAL.load(Ordering::Relaxed),
            QUAD_MASK_DRAWS_NONTRIVIAL.load(Ordering::Relaxed),
            QUAD_MASK_DRAWS_ZERO.load(Ordering::Relaxed),
        );
    }
    0
}

/// Draw-time telemetry for draws issued while console `#142` quad sample mask state is set.
pub(in crate::hle::d3d12x) fn note_quad_mask_draw(
    this: *mut c_void,
    pso: usize,
    indexed: bool,
    count: u32,
    instances: u32,
) {
    if this.is_null() || QUAD_MASK_CALLS.load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut state = None;
    with_bindings(this, |b| state = b.quad_sample_mask);
    let Some((a1, a2, _a3)) = state else { return };
    let total = QUAD_MASK_DRAWS_TOTAL.fetch_add(1, Ordering::Relaxed) + 1;
    let kind = classify_quad_mask(a1);
    match kind {
        QuadMaskKind::Zero => {
            QUAD_MASK_DRAWS_ZERO.fetch_add(1, Ordering::Relaxed);
            QUAD_MASK_DRAWS_NONTRIVIAL.fetch_add(1, Ordering::Relaxed);
        }
        QuadMaskKind::Partial => {
            QUAD_MASK_DRAWS_NONTRIVIAL.fetch_add(1, Ordering::Relaxed);
        }
        QuadMaskKind::Full => return,
    }
    static SEEN_DRAWS: Mutex<Option<HashSet<(usize, usize, usize, bool)>>> = Mutex::new(None);
    let first = {
        let mut g = SEEN_DRAWS.lock().unwrap();
        let set = g.get_or_insert_with(HashSet::new);
        set.len() < 32 && set.insert((a1, a2, pso, indexed))
    };
    if first {
        let rt0 = unsafe {
            super::super::present::rt0_resource(this as usize).and_then(|r| {
                windows::Win32::Graphics::Direct3D12::ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map(|x| {
                    let d = x.GetDesc();
                    (d.Width, d.Height, d.Format.0)
                })
            })
        };
        crate::xlog_info!(
            "D3D12.X: [QUAD-MASK] draw #{total} kind={kind:?} args=({a1:#x}, {a2:#x}) pso={pso:#x} rt0={rt0:?} indexed={indexed} count={count} instances={instances}"
        );
    }
}

#[cfg(test)]
mod quad_mask_tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;

    #[test]
    fn quad_mask_classifier_distinguishes_zero_full_and_partial() {
        assert_eq!(classify_quad_mask(0), QuadMaskKind::Zero);
        assert_eq!(classify_quad_mask(usize::MAX), QuadMaskKind::Full);
        assert_eq!(classify_quad_mask(0xFFFF_FFFF), QuadMaskKind::Partial);
        assert_eq!(classify_quad_mask(0xFFFF), QuadMaskKind::Partial);
        assert_eq!(classify_quad_mask(0x5555), QuadMaskKind::Partial);
        assert_eq!(classify_quad_mask(0x000F), QuadMaskKind::Partial);
    }
}

/// `draw` on the PC list with a triangle list bound, and the title's topology again after it:
/// the title's draw was a DispatchMesh, which neither has nor changes one (`with_bindings` keeps
/// what the title set, so its rect list flag too). A list without one is left with the triangle
/// list: the title sets its own before a draw that reads it.
pub(in crate::hle::d3d12x) unsafe fn with_triangle_list(this: *mut c_void, draw: impl FnOnce()) {
    let set = pc::<unsafe extern "system" fn(*mut c_void, u32)>(this, PC_IA_SET_PRIMITIVE_TOPOLOGY);
    let triangles = windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST.0 as u32;
    let mut title = None;
    let mut valid = false;
    with_bindings(this, |b| {
        title = b.topology;
        valid = (b.fixed_dedup_valid & DEDUP_TOPOLOGY) != 0;
    });
    if !(valid && title == Some(triangles)) {
        set(this, triangles);
    }
    draw();
    if let Some(t) = title.filter(|&t| t != triangles) {
        set(this, t);
    }
}

/// console #21 RSSetViewports (PC #21)
pub(in crate::hle::d3d12x) unsafe extern "system" fn rs_set_viewports_x(this: *mut c_void, n: u32, v: *const D3D12_VIEWPORT) {
    let _c = super::super::capture::op(this, || {
        let vs = if v.is_null() { &[][..] } else { std::slice::from_raw_parts(v, n as usize) };
        Some(super::super::capture::Op::Viewports(vs.iter().map(|v| [v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth]).collect()))
    });
    let count = n as usize;
    let vs = if v.is_null() || count == 0 { &[][..] } else { std::slice::from_raw_parts(v, count) };
    if super::super::bind::queue_viewports(this, vs) {
        return;
    }
    if v.is_null() || count == 0 || count > MAX_VIEWPORTS_SCISSORS {
        with_bindings(this, |b| {
            b.viewports.clear();
            b.fixed_dedup_valid &= !DEDUP_VIEWPORTS;
        });
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const D3D12_VIEWPORT)>(this, PC_RS_SET_VIEWPORTS)(this, n, v);
        return;
    }
    let mut redundant = false;
    with_bindings(this, |b| {
        if (b.fixed_dedup_valid & DEDUP_VIEWPORTS) != 0 && b.viewports.matches_bits(vs) {
            redundant = true;
        } else {
            b.viewports.set(vs);
            b.fixed_dedup_valid |= DEDUP_VIEWPORTS;
        }
    });
    if redundant {
        return;
    }
    pc::<unsafe extern "system" fn(*mut c_void, u32, *const D3D12_VIEWPORT)>(this, PC_RS_SET_VIEWPORTS)(this, n, v)
}

pub(in crate::hle::d3d12x) unsafe fn apply_viewports(this: *mut c_void, viewports: &[[u32; 6]]) {
    let count = viewports.len();
    if count == 0 {
        with_bindings(this, |b| {
            b.viewports.clear();
            b.fixed_dedup_valid &= !DEDUP_VIEWPORTS;
        });
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const D3D12_VIEWPORT)>(this, PC_RS_SET_VIEWPORTS)(this, 0, std::ptr::null());
        return;
    }
    if count > MAX_VIEWPORTS_SCISSORS {
        let vs: Vec<D3D12_VIEWPORT> = viewports
            .iter()
            .map(|&[x, y, w, h, mn, mx]| D3D12_VIEWPORT {
                TopLeftX: f32::from_bits(x),
                TopLeftY: f32::from_bits(y),
                Width: f32::from_bits(w),
                Height: f32::from_bits(h),
                MinDepth: f32::from_bits(mn),
                MaxDepth: f32::from_bits(mx),
            })
            .collect();
        with_bindings(this, |b| {
            b.viewports.clear();
            b.fixed_dedup_valid &= !DEDUP_VIEWPORTS;
        });
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const D3D12_VIEWPORT)>(this, PC_RS_SET_VIEWPORTS)(this, vs.len() as u32, vs.as_ptr());
        return;
    }
    let mut buf = [ZERO_VIEWPORT; MAX_VIEWPORTS_SCISSORS];
    for (dst, &[x, y, w, h, mn, mx]) in buf[..count].iter_mut().zip(viewports.iter()) {
        *dst = D3D12_VIEWPORT {
            TopLeftX: f32::from_bits(x),
            TopLeftY: f32::from_bits(y),
            Width: f32::from_bits(w),
            Height: f32::from_bits(h),
            MinDepth: f32::from_bits(mn),
            MaxDepth: f32::from_bits(mx),
        };
    }
    let vs = &buf[..count];
    let mut redundant = false;
    with_bindings(this, |b| {
        if (b.fixed_dedup_valid & DEDUP_VIEWPORTS) != 0 && b.viewports.matches_bits(vs) {
            redundant = true;
        } else {
            b.viewports.set(vs);
            b.fixed_dedup_valid |= DEDUP_VIEWPORTS;
        }
    });
    if redundant {
        return;
    }
    pc::<unsafe extern "system" fn(*mut c_void, u32, *const D3D12_VIEWPORT)>(this, PC_RS_SET_VIEWPORTS)(this, count as u32, vs.as_ptr())
}

/// console #22 RSSetScissorRects (PC #22)
pub(in crate::hle::d3d12x) unsafe extern "system" fn rs_set_scissors_x(this: *mut c_void, n: u32, r: *const windows::Win32::Foundation::RECT) {
    let _c = super::super::capture::op(this, || {
        let rs = if r.is_null() { &[][..] } else { std::slice::from_raw_parts(r, n as usize) };
        Some(super::super::capture::Op::Scissors(rs.iter().map(|r| [r.left, r.top, r.right, r.bottom]).collect()))
    });
    let count = n as usize;
    let rs = if r.is_null() || count == 0 { &[][..] } else { std::slice::from_raw_parts(r, count) };
    if super::super::bind::queue_scissors(this, rs) {
        return;
    }
    if r.is_null() || count == 0 || count > MAX_VIEWPORTS_SCISSORS {
        with_bindings(this, |b| {
            b.scissors.clear();
            b.fixed_dedup_valid &= !DEDUP_SCISSORS;
        });
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const windows::Win32::Foundation::RECT)>(this, PC_RS_SET_SCISSOR_RECTS)(this, n, r);
        return;
    }
    let mut redundant = false;
    with_bindings(this, |b| {
        if (b.fixed_dedup_valid & DEDUP_SCISSORS) != 0 && b.scissors.matches(rs) {
            redundant = true;
        } else {
            b.scissors.set(rs);
            b.fixed_dedup_valid |= DEDUP_SCISSORS;
        }
    });
    if redundant {
        return;
    }
    pc::<unsafe extern "system" fn(*mut c_void, u32, *const windows::Win32::Foundation::RECT)>(this, PC_RS_SET_SCISSOR_RECTS)(this, n, r)
}

pub(in crate::hle::d3d12x) unsafe fn apply_scissors(this: *mut c_void, rects: &[[i32; 4]]) {
    let count = rects.len();
    if count == 0 {
        with_bindings(this, |b| {
            b.scissors.clear();
            b.fixed_dedup_valid &= !DEDUP_SCISSORS;
        });
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const windows::Win32::Foundation::RECT)>(this, PC_RS_SET_SCISSOR_RECTS)(this, 0, std::ptr::null());
        return;
    }
    if count > MAX_VIEWPORTS_SCISSORS {
        let rs: Vec<windows::Win32::Foundation::RECT> = rects
            .iter()
            .map(|&[left, top, right, bottom]| windows::Win32::Foundation::RECT { left, top, right, bottom })
            .collect();
        with_bindings(this, |b| {
            b.scissors.clear();
            b.fixed_dedup_valid &= !DEDUP_SCISSORS;
        });
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const windows::Win32::Foundation::RECT)>(this, PC_RS_SET_SCISSOR_RECTS)(this, rs.len() as u32, rs.as_ptr());
        return;
    }
    let mut buf = [ZERO_RECT; MAX_VIEWPORTS_SCISSORS];
    for (dst, &[left, top, right, bottom]) in buf[..count].iter_mut().zip(rects.iter()) {
        *dst = windows::Win32::Foundation::RECT { left, top, right, bottom };
    }
    let rs = &buf[..count];
    let mut redundant = false;
    with_bindings(this, |b| {
        if (b.fixed_dedup_valid & DEDUP_SCISSORS) != 0 && b.scissors.matches(rs) {
            redundant = true;
        } else {
            b.scissors.set(rs);
            b.fixed_dedup_valid |= DEDUP_SCISSORS;
        }
    });
    if redundant {
        return;
    }
    pc::<unsafe extern "system" fn(*mut c_void, u32, *const windows::Win32::Foundation::RECT)>(this, PC_RS_SET_SCISSOR_RECTS)(this, count as u32, rs.as_ptr())
}

/// console #23 OMSetBlendFactor (PC #23)
pub(in crate::hle::d3d12x) unsafe extern "system" fn om_set_blend_factor_x(this: *mut c_void, f: *const [f32; 4]) {
    let bits = f.as_ref().map(|v| v.map(f32::to_bits));
    if super::super::bind::queue_blend_factor(this, bits) {
        return;
    }
    let Some(bits) = bits else {
        with_bindings(this, |b| {
            b.blend = None;
            b.fixed_dedup_valid &= !DEDUP_BLEND;
        });
        pc::<unsafe extern "system" fn(*mut c_void, *const [f32; 4])>(this, PC_OM_SET_BLEND_FACTOR)(this, f);
        return;
    };
    let mut redundant = false;
    with_bindings(this, |b| {
        if (b.fixed_dedup_valid & DEDUP_BLEND) != 0 && b.blend == Some(bits) {
            redundant = true;
        } else {
            b.blend = Some(bits);
            b.fixed_dedup_valid |= DEDUP_BLEND;
        }
    });
    if redundant {
        return;
    }
    pc::<unsafe extern "system" fn(*mut c_void, *const [f32; 4])>(this, PC_OM_SET_BLEND_FACTOR)(this, f)
}

pub(in crate::hle::d3d12x) unsafe fn apply_blend_factor(this: *mut c_void, bits: Option<[u32; 4]>) {
    let Some(bits) = bits else {
        with_bindings(this, |b| {
            b.blend = None;
            b.fixed_dedup_valid &= !DEDUP_BLEND;
        });
        pc::<unsafe extern "system" fn(*mut c_void, *const [f32; 4])>(this, PC_OM_SET_BLEND_FACTOR)(this, std::ptr::null());
        return;
    };
    let mut redundant = false;
    with_bindings(this, |b| {
        if (b.fixed_dedup_valid & DEDUP_BLEND) != 0 && b.blend == Some(bits) {
            redundant = true;
        } else {
            b.blend = Some(bits);
            b.fixed_dedup_valid |= DEDUP_BLEND;
        }
    });
    if redundant {
        return;
    }
    let v = bits.map(f32::from_bits);
    pc::<unsafe extern "system" fn(*mut c_void, *const [f32; 4])>(this, PC_OM_SET_BLEND_FACTOR)(this, &v)
}

/// console #24 OMSetStencilRef (PC #24)
pub(in crate::hle::d3d12x) unsafe extern "system" fn om_set_stencil_ref_x(this: *mut c_void, r: u32) {
    if super::super::bind::queue_stencil_ref(this, r) {
        return;
    }
    apply_stencil_ref(this, r);
}

pub(in crate::hle::d3d12x) unsafe fn apply_stencil_ref(this: *mut c_void, r: u32) {
    let mut redundant = false;
    with_bindings(this, |b| {
        if (b.fixed_dedup_valid & DEDUP_STENCIL) != 0 && b.stencil == Some(r) {
            redundant = true;
        } else {
            b.stencil = Some(r);
            b.fixed_dedup_valid |= DEDUP_STENCIL;
        }
    });
    if redundant {
        return;
    }
    pc::<unsafe extern "system" fn(*mut c_void, u32)>(this, PC_OM_SET_STENCIL_REF)(this, r)
}

/// OMSetRenderTargets as the PC list got it (`real::cl_om_set_render_targets`)
pub(in crate::hle::d3d12x) unsafe fn note_render_targets(this: *mut c_void, n: u32, rtvs: *const usize, single: i32, dsv: *const usize) {
    let num_targets = if rtvs.is_null() { 0 } else { n.min(D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT) };
    let read_count = if single != 0 { num_targets.min(1) } else { num_targets } as usize;
    // SAFETY: `rtvs` is non-null whenever `read_count > 0`, and D3D12 requires at least 1
    // handle when `RTsSingleHandleToDescriptorRange != 0` or `num_targets` handles otherwise.
    let handles = if read_count == 0 { Vec::new() } else { std::slice::from_raw_parts(rtvs, read_count).to_vec() };
    let d = dsv.as_ref().copied();
    with_bindings(this, |b| b.render_targets = Some(RenderTargets { num_targets, handles, single, dsv: d }));
}

/// The render target views bound on `list` (each one of a single descriptor range too).
pub(in crate::hle::d3d12x) unsafe fn bound_render_targets(list: *mut c_void) -> Vec<usize> {
    static INC: AtomicU32 = AtomicU32::new(0);
    let Some(rt) = LISTS.with_if_present(list as usize, |s| s.bindings.render_targets.clone()).flatten() else {
        return Vec::new();
    };
    if rt.single == 0 || rt.num_targets <= 1 {
        return rt.handles;
    }
    let Some(&base) = rt.handles.first() else { return Vec::new() };
    let mut inc = INC.load(Ordering::Relaxed) as usize;
    if inc == 0 {
        inc = device_of(list).map_or(0, |d| d.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize);
        INC.store(inc as u32, Ordering::Relaxed);
    }
    (0..rt.num_targets as usize).map(|i| base + i * inc).collect()
}

/// Set again what `b` holds (after KickoffX's Reset or a deferred mid-list split).
pub(super) unsafe fn restore_bindings(this: *mut c_void, b: &Bindings, ty: D3D12_COMMAND_LIST_TYPE) {
    if ty == D3D12_COMMAND_LIST_TYPE_COPY {
        return;
    }
    if !b.heaps.is_empty() {
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const usize)>(this, 28)(this, b.heaps.len() as u32, b.heaps.as_ptr());
    }
    if ty != D3D12_COMMAND_LIST_TYPE_DIRECT {
        return;
    }
    if let Some(t) = b.topology {
        pc::<unsafe extern "system" fn(*mut c_void, u32)>(this, PC_IA_SET_PRIMITIVE_TOPOLOGY)(this, t);
    }
    if !b.viewports.is_empty() {
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const D3D12_VIEWPORT)>(this, PC_RS_SET_VIEWPORTS)(this, b.viewports.len() as u32, b.viewports.as_slice().as_ptr());
    }
    if !b.scissors.is_empty() {
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const windows::Win32::Foundation::RECT)>(this, PC_RS_SET_SCISSOR_RECTS)(this, b.scissors.len() as u32, b.scissors.as_slice().as_ptr());
    }
    if let Some(bits) = b.blend {
        let f = bits.map(f32::from_bits);
        pc::<unsafe extern "system" fn(*mut c_void, *const [f32; 4])>(this, PC_OM_SET_BLEND_FACTOR)(this, &f);
    }
    if let Some(r) = b.stencil {
        pc::<unsafe extern "system" fn(*mut c_void, u32)>(this, PC_OM_SET_STENCIL_REF)(this, r);
    }
    for (slot, v) in b.vertex_buffers.iter_views() {
        pc::<unsafe extern "system" fn(*mut c_void, u32, u32, *const D3D12_VERTEX_BUFFER_VIEW)>(this, PC_IA_SET_VERTEX_BUFFERS)(this, slot, 1, v);
    }
    if let Some(rt) = &b.render_targets {
        let d = rt.dsv.unwrap_or(0);
        let (n, rts_ptr) = if rt.handles.is_empty() { (0, std::ptr::null()) } else { (rt.num_targets, rt.handles.as_ptr()) };
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const usize, i32, *const usize)>(this, PC_OM_SET_RENDER_TARGETS)(
            this,
            n,
            rts_ptr,
            rt.single,
            if rt.dsv.is_some() { &d } else { std::ptr::null() },
        );
    }
}

#[cfg(test)]
thread_local! {
    /// Optional test interceptor for `try_native_depth_bias` so unit tests deterministically
    /// verify the native `ID3D12GraphicsCommandList9::RSSetDepthBias` path and its fallback
    /// even on Windows builds whose inbox D3D12Core.dll stops at `ID3D12GraphicsCommandList7`.
    pub(super) static TEST_NATIVE_BIAS: std::cell::RefCell<Option<Box<dyn FnMut(usize, DepthBias) -> bool>>> = const { std::cell::RefCell::new(None) };
}

/// Read native `ID3D12GraphicsCommandList9::RSSetDepthBias` (slot 82) from `list`'s current
/// native vtable (`orig_fn` when UCL adopted `list`, otherwise `list`'s own vtable).
#[inline]
unsafe fn native_depth_bias_slot(list: *mut c_void) -> usize {
    if real::is_adopted(list) {
        real::orig_fn(list, PC_RS_SET_DEPTH_BIAS)
    } else {
        let vt = *(list as *const *const usize);
        *vt.add(PC_RS_SET_DEPTH_BIAS)
    }
}

/// Apply depth bias natively via `ID3D12GraphicsCommandList9::RSSetDepthBias` (exact f32,
/// without rounding to i32 or deriving a patched PSO). Returns `false` if unavailable.
///
/// Probes `ID3D12GraphicsCommandList9` once per command list and caches slot 82 directly when
/// `QueryInterface` returns the same COM identity, avoiding per-call `QueryInterface` overhead
/// and COM reference cycles while following any `Reset()` vtable swap.
pub(super) unsafe fn try_native_depth_bias(list: *mut c_void, bias: DepthBias) -> bool {
    let ok = try_native_depth_bias_inner(list, bias);
    if ok {
        let epoch = real::native_pso_bind_epoch(list);
        LISTS.with_if_present(list as usize, |s| {
            s.bindings.native_bias_epoch = epoch;
        });
        if !bias.is_zero() {
            DEPTH_BIAS_USED.store(true, Ordering::Release);
        }
    }
    ok
}

unsafe fn try_native_depth_bias_inner(list: *mut c_void, bias: DepthBias) -> bool {
    if list.is_null() {
        return false;
    }
    #[cfg(test)]
    if let Some(res) = TEST_NATIVE_BIAS.with(|h| h.borrow_mut().as_mut().map(|f| f(list as usize, bias))) {
        return res;
    }
    let key = list as usize;
    let cached = LISTS
        .with_if_present(key, |s| s.native_depth_bias_cache)
        .unwrap_or(NativeDepthBiasCache::Unprobed);
    type SetDepthBiasFn = unsafe extern "system" fn(*mut c_void, f32, f32, f32);
    match cached {
        NativeDepthBiasCache::DirectSlot { vtable, set_depth_bias } => {
            let cur_vt = *(list as *const usize);
            let fn_ptr = if cur_vt == vtable {
                set_depth_bias
            } else {
                let refreshed = native_depth_bias_slot(list);
                if refreshed != 0 {
                    LISTS.with_if_present(key, |s| {
                        s.native_depth_bias_cache = NativeDepthBiasCache::DirectSlot {
                            vtable: cur_vt,
                            set_depth_bias: refreshed,
                        };
                    });
                }
                refreshed
            };
            if fn_ptr != 0 {
                let f: SetDepthBiasFn = std::mem::transmute(fn_ptr);
                f(list, bias.depth_bias(), bias.depth_bias_clamp(), bias.slope_scaled_depth_bias());
                return true;
            }
        }
        NativeDepthBiasCache::Unsupported => return false,
        NativeDepthBiasCache::Tearoff => {
            let Some(cl) = ID3D12GraphicsCommandList::from_raw_borrowed(&list) else {
                return false;
            };
            let Ok(cl9) = cl.cast::<ID3D12GraphicsCommandList9>() else {
                return false;
            };
            cl9.RSSetDepthBias(bias.depth_bias(), bias.depth_bias_clamp(), bias.slope_scaled_depth_bias());
            return true;
        }
        NativeDepthBiasCache::Unprobed => {}
    }
    let Some(cl) = ID3D12GraphicsCommandList::from_raw_borrowed(&list) else {
        return false;
    };
    let Ok(cl9) = cl.cast::<ID3D12GraphicsCommandList9>() else {
        LISTS.with_if_present(key, |s| {
            s.native_depth_bias_cache = NativeDepthBiasCache::Unsupported;
        });
        return false;
    };
    let next_cache = if cl9.as_raw() == list {
        let cur_vt = *(list as *const usize);
        let fn_ptr = native_depth_bias_slot(list);
        if fn_ptr != 0 {
            NativeDepthBiasCache::DirectSlot { vtable: cur_vt, set_depth_bias: fn_ptr }
        } else {
            NativeDepthBiasCache::Tearoff
        }
    } else {
        NativeDepthBiasCache::Tearoff
    };
    match next_cache {
        NativeDepthBiasCache::DirectSlot { set_depth_bias, .. } => {
            let f: SetDepthBiasFn = std::mem::transmute(set_depth_bias);
            f(list, bias.depth_bias(), bias.depth_bias_clamp(), bias.slope_scaled_depth_bias());
        }
        _ => {
            cl9.RSSetDepthBias(bias.depth_bias(), bias.depth_bias_clamp(), bias.slope_scaled_depth_bias());
        }
    }
    drop(cl9);
    LISTS.with_if_present(key, |s| {
        s.native_depth_bias_cache = next_cache;
    });
    true
}

/// Whether native `ID3D12GraphicsCommandList9::RSSetDepthBias` must be emitted to guarantee the
/// hardware rasterizer holds `target` on a dynamic-depth-bias PSO whose baked bias is `static_bias`.
///
/// Per D3D12 spec, `SetPipelineState` resets hardware dynamic depth bias back to the newly bound
/// PSO's baked rasterizer state (`static_bias`). When `native_stale` is true (a PC
/// `SetPipelineState` ran since the last `RSSetDepthBias`), emission is required whenever `target`
/// differs from the PSO's baked `static_bias`.
#[inline]
pub(super) fn native_depth_bias_needs_sync(
    target: DepthBias,
    static_bias: DepthBias,
    native_bias: DepthBias,
    native_stale: bool,
) -> bool {
    target != native_bias || (native_stale && target != static_bias)
}

/// Whether `bias` requires deriving a patched fallback PSO for a non-dynamic pipeline whose
/// optional base info is `info`. An explicit zero override (`Some(DepthBias::ZERO)`) only needs
/// derivation when the non-dynamic PSO has a non-zero baked static bias.
#[inline]
pub(super) fn needs_fallback_depth_bias_pso(bias: Option<DepthBias>, info: Option<(bool, DepthBias)>) -> bool {
    match bias {
        Some(b) if b.is_zero() => matches!(info, Some((_, sb)) if !sb.is_zero()),
        Some(_) => true,
        None => false,
    }
}

#[cfg(test)]
thread_local! {
    static TEST_DEPTH_BIAS_CLEAR_ON_PSO: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestDepthBiasClearOnPsoGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestDepthBiasClearOnPsoGuard {
    fn drop(&mut self) {
        TEST_DEPTH_BIAS_CLEAR_ON_PSO.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(super) fn set_depth_bias_clear_on_pso_for_test(enabled: bool) -> TestDepthBiasClearOnPsoGuard {
    let prev = TEST_DEPTH_BIAS_CLEAR_ON_PSO.with(|c| c.replace(Some(enabled)));
    TestDepthBiasClearOnPsoGuard { prev }
}

/// Whether `SetPipelineState` clears any active `RSSetDepthBiasX` override back to the newly
/// bound PSO's baked static bias (`UCL_DEPTH_BIAS_CLEAR_ON_PSO`, default ON; set `0`/`false`/`off`
/// for sticky A/B testing).
fn depth_bias_clear_on_pso() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_DEPTH_BIAS_CLEAR_ON_PSO.with(std::cell::Cell::get) {
        return v;
    }
    static CLEAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CLEAR.get_or_init(|| {
        !matches!(
            std::env::var("UCL_DEPTH_BIAS_CLEAR_ON_PSO")
                .ok()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "false" | "off")
        )
    })
}

/// Track `SetPipelineState` on a command list (for `RSSetDepthBiasX` and `KickoffX`).
///
/// Per both Xbox `RSSetDepthBiasX` (invalidates current PSO's depth-bias options until the next
/// `SetPipelineState` loads the new PSO's baked rasterizer state) and PC D3D12
/// `D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS` (`SetPipelineState` resets hardware depth bias
/// to the newly bound PSO's baked `static_bias`), `SetPipelineState` clears any active dynamic
/// depth-bias override (`s.depth_bias = None`) and records `s.native_bias = static_bias` unless
/// `UCL_DEPTH_BIAS_CLEAR_ON_PSO=0` requests legacy sticky A/B behavior.
pub(in crate::hle::d3d12x) unsafe fn on_set_pipeline_state(list: *mut c_void, pso: usize) {
    let key = list as usize;
    let cur_epoch = real::native_pso_bind_epoch(list);
    let info = if pso != 0 { device_x::base_depth_bias_info(pso) } else { None };
    let static_bias = match info {
        Some((true, sb)) => sb,
        _ => DepthBias::ZERO,
    };
    if depth_bias_clear_on_pso() {
        let cleared_diag = LISTS.with(key, |s| {
            // UCL-owned exact binds bypass this hook, so every call here is title-visible.
            let old_pso = s.bound_pso;
            let old_bias = s.depth_bias.take();
            let draws_used = s.bindings.draws_since_bias_set;
            s.bound_pso = pso;
            s.using_fallback_pso = false;
            s.pso_dirty = false;
            s.native_bias = static_bias;
            s.bindings.native_bias_epoch = cur_epoch;
            s.bindings.depth_clip_enable = None;
            s.bindings.draws_since_bias_set = 0;
            s.bindings.cleared_bias_on_pso_switch |= old_bias.is_some();
            old_bias.map(|b| (old_pso, b, draws_used))
        });
        if !static_bias.is_zero() {
            DEPTH_BIAS_USED.store(true, Ordering::Release);
        }
        if let Some((old_pso, old_bias, draws_used)) = cleared_diag {
            static CLEARED_ON_PSO: AtomicU64 = AtomicU64::new(0);
            let n = CLEARED_ON_PSO.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                crate::xlog_info!(
                    "D3D12.X: SetPipelineState cleared dynamic depth bias (#{n}): {old_pso:#x} -> {pso:#x}, old=({}, {}, {}), new_static=({}, {}, {}), draws_since_bias_set={draws_used}",
                    old_bias.depth_bias(),
                    old_bias.depth_bias_clamp(),
                    old_bias.slope_scaled_depth_bias(),
                    static_bias.depth_bias(),
                    static_bias.depth_bias_clamp(),
                    static_bias.slope_scaled_depth_bias(),
                );
            }
        }
        return;
    }

    // Opt-out A/B path (`UCL_DEPTH_BIAS_CLEAR_ON_PSO=0`): preserve `s.depth_bias` across PSO binds
    // and re-emit native `RSSetDepthBias` whenever the sticky override differs from `static_bias`.
    let sync_target = LISTS.with(key, |s| {
        s.bound_pso = pso;
        s.using_fallback_pso = false;
        s.bindings.cleared_bias_on_pso_switch = false;
        let is_bundle = s.list_type == Some(D3D12_COMMAND_LIST_TYPE_BUNDLE);
        if !is_bundle {
            if let Some((true, static_bias)) = info {
                let target = s.depth_bias.unwrap_or(static_bias);
                s.pso_dirty = false;
                if native_depth_bias_needs_sync(target, static_bias, static_bias, true) {
                    Some((target, needs_fallback_depth_bias_pso(s.depth_bias, info)))
                } else {
                    s.native_bias = target;
                    s.bindings.native_bias_epoch = cur_epoch;
                    None
                }
            } else {
                s.pso_dirty = needs_fallback_depth_bias_pso(s.depth_bias, info);
                if s.pso_dirty {
                    DEPTH_BIAS_USED.store(true, Ordering::Release);
                }
                None
            }
        } else {
            s.pso_dirty = needs_fallback_depth_bias_pso(s.depth_bias, info);
            if s.pso_dirty {
                DEPTH_BIAS_USED.store(true, Ordering::Release);
            }
            None
        }
    });
    if let Some((target, has_override)) = sync_target {
        if try_native_depth_bias(list, target) {
            let synced_epoch = real::native_pso_bind_epoch(list);
            LISTS.with_if_present(key, |s| {
                s.native_bias = target;
                s.bindings.native_bias_epoch = synced_epoch;
            });
            if !target.is_zero() {
                DEPTH_BIAS_USED.store(true, Ordering::Release);
            }
            if device_x::is_dynamic_depth_bias_stream_pso(pso) {
                device_x::note_stream_dynamic_depth_bias_applied(pso, target);
            }
        } else if has_override {
            LISTS.with_if_present(key, |s| {
                s.pso_dirty = true;
            });
            DEPTH_BIAS_USED.store(true, Ordering::Release);
        }
    }
}

/// Track `ClearState` on a command list: resets dynamic state and binds `pso`.
pub(in crate::hle::d3d12x) unsafe fn on_clear_state(list: *mut c_void, pso: usize) {
    let key = list as usize;
    let cur_epoch = real::native_pso_bind_epoch(list);
    let is_bundle = LISTS
        .with_if_present(key, |s| {
            s.bound_pso = pso;
            s.depth_bias = None;
            s.native_bias = DepthBias::ZERO;
            s.pso_dirty = false;
            s.using_fallback_pso = false;
            s.index_buffer = None;
            s.depth_bounds = None;
            s.predication = None;
            s.bindings = Bindings::default();
            s.bindings.native_bias_epoch = cur_epoch;
            s.list_type == Some(D3D12_COMMAND_LIST_TYPE_BUNDLE)
        })
        .unwrap_or(false);
    if !is_bundle && pso != 0 {
        if let Some((true, static_bias)) = device_x::base_depth_bias_info(pso) {
            if !static_bias.is_zero() && try_native_depth_bias(list, static_bias) {
                LISTS.with_if_present(key, |s| {
                    s.native_bias = static_bias;
                });
                DEPTH_BIAS_USED.store(true, Ordering::Release);
                if device_x::is_dynamic_depth_bias_stream_pso(pso) {
                    device_x::note_stream_dynamic_depth_bias_applied(pso, static_bias);
                }
            }
        }
    }
}

/// command list #68 / #106 OMSetDepthBounds(min, max) (PC #62)
pub(in crate::hle::d3d12x) unsafe extern "system" fn set_depth_bounds_x(this: *mut c_void, min: f32, max: f32) {
    if super::super::bind::queue_depth_bounds(this, min, max) {
        return;
    }
    apply_depth_bounds(this, min, max);
}

pub(in crate::hle::d3d12x) unsafe fn apply_depth_bounds(this: *mut c_void, min: f32, max: f32) {
    let new_bits = (min.to_bits(), max.to_bits());
    let redundant = LISTS.with(this as usize, |s| {
        let hit = (s.bindings.fixed_dedup_valid & DEDUP_DEPTH_BOUNDS) != 0
            && s.depth_bounds.is_some_and(|(a, b)| (a.to_bits(), b.to_bits()) == new_bits);
        if !hit {
            s.depth_bounds = Some((min, max));
            s.bindings.fixed_dedup_valid |= DEDUP_DEPTH_BOUNDS;
        }
        hit
    });
    if redundant {
        return;
    }
    pc::<unsafe extern "system" fn(*mut c_void, f32, f32)>(this, PC_OM_SET_DEPTH_BOUNDS)(this, min, max);
}

/// command list #78 DispatchX(x, y, z, flags)
pub(in crate::hle::d3d12x) unsafe extern "system" fn dispatch_x(this: *mut c_void, x: u32, y: u32, z: u32, flags: u32) {
    let _ = super::super::bind::dispatch_flags(this, x, y, z, flags);
}

/// Return `list`'s dedicated 256-byte predication buffer, creating it lazily in `COMMON` state.
unsafe fn predication_buffer(list: *mut c_void) -> Option<usize> {
    if let Some(p) = LISTS
        .with_if_present(list as usize, |s| s.pred_buf.as_ref().map(|r| r.as_raw() as usize))
        .flatten()
    {
        return Some(p);
    }
    let dev = device_of(list)?;
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 256,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let mut buf: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buf).ok()?;
    let buf = buf?;
    real::claim_committed_default(buf.as_raw() as usize, real::CommittedOwner::InternalHelper);
    let mut buf_opt = Some(buf);
    let (raw, extra) = LISTS.with(list as usize, |s| {
        let buf = buf_opt.take().unwrap();
        if let Some(existing) = s.pred_buf.as_ref() {
            (existing.as_raw() as usize, Some(buf))
        } else {
            let raw = buf.as_raw() as usize;
            s.pred_buf = Some(buf);
            (raw, None)
        }
    });
    drop(extra);
    Some(raw)
}

/// Before `Close()` on a DIRECT command list (normal `Close`, `mid-list split`, or `KickoffX`):
/// transition any aliased castable primary left in a non-compute-legal state (e.g. `RENDER_TARGET`,
/// `DEPTH_*`, `PIXEL_SHADER_RESOURCE`) back to `COMMON (0)` so subsequent COMPUTE (`type 2`) lists
/// always see a compute-legal state without risking `Close -> E_INVALIDARG` or skipped decompress.
pub(in crate::hle::d3d12x) unsafe fn close_castable_direct_primaries(list: *mut c_void) {
    if list.is_null()
        || !super::super::vram::any_castable_alias()
        || !LISTS.has_castable_ops(list as usize)
    {
        return;
    }
    if tracked_list_type(list).unwrap_or_else(|| list_type(list)) != D3D12_COMMAND_LIST_TYPE_DIRECT {
        return;
    }
    let Some(to_common) = LISTS.with_if_present(list as usize, |s| {
        if s.castable_transitions.is_empty() {
            return Vec::new();
        }
        super::super::vram::finalize_castable_direct_close(
            &mut s.castable_state,
            &s.castable_pending_splits,
            &mut s.castable_transitions,
        )
    }) else {
        return;
    };
    if to_common.is_empty() {
        return;
    }
    let barriers: Vec<[u32; 8]> = to_common
        .iter()
        .map(|(res, sub, before)| {
            let r = res.as_raw() as usize;
            [0, 0, r as u32, (r as u64 >> 32) as u32, *sub, *before, 0, 0]
        })
        .collect();
    super::super::barrier_stats::note_pc_barrier_batch(barriers.len() as u64, 0);
    pc::<unsafe extern "system" fn(*mut c_void, u32, *const [u32; 8])>(list, PC_RESOURCE_BARRIER)(
        list,
        barriers.len() as u32,
        barriers.as_ptr(),
    );
}

/// Before `Close()` on a command list: transition non-compute-legal castable primaries on DIRECT
/// lists back to `COMMON`, and return `pred_buf` to `COMMON` if it is currently in
/// `D3D12_RESOURCE_STATE_PREDICATION`.
pub(in crate::hle::d3d12x) unsafe fn before_close(list: *mut c_void) {
    if list.is_null() {
        return;
    }
    clear_pending_direct_console_buf_write(list);
    close_castable_direct_primaries(list);
    if !PREDICATION_USED.load(Ordering::Acquire) {
        return;
    }
    let pb = LISTS
        .with_if_present(list as usize, |s| {
            if s.pred_in_state {
                s.pred_in_state = false;
                s.pred_buf.as_ref().map(|r| r.as_raw() as usize)
            } else {
                None
            }
        })
        .flatten();
    if let Some(pb) = pb {
        transition(list, pb, D3D12_RESOURCE_STATE_PREDICATION, D3D12_RESOURCE_STATE_COMMON);
    }
}

/// Clear active predication and cached fixed-function state when
/// `ID3D12GraphicsCommandList::Reset` resets a recording.
pub(in crate::hle::d3d12x) fn on_pc_reset(list: *mut c_void, initial_pso: usize) {
    reset_copy_scratch(list);
    if list.is_null() {
        return;
    }
    clear_pending_direct_console_buf_write(list);
    super::super::bind::invalidate_caches_if_present(list);
    let clear_predication = PREDICATION_USED.load(Ordering::Acquire);
    let cur_epoch = real::native_pso_bind_epoch(list);
    let static_bias = if initial_pso != 0 {
        match device_x::base_depth_bias_info(initial_pso) {
            Some((true, sb)) => sb,
            _ => DepthBias::ZERO,
        }
    } else {
        DepthBias::ZERO
    };
    let Some((old_generations, old_named)) = LISTS.with_if_present(list as usize, |s| {
        s.poisoned = false;
        s.bound_pso = initial_pso;
        s.depth_bias = None;
        s.native_bias = static_bias;
        s.pso_dirty = false;
        s.using_fallback_pso = false;
        s.depth_bounds = None;
        s.bindings = Bindings::default();
        s.bindings.native_bias_epoch = cur_epoch;
        if clear_predication {
            s.predication = None;
            s.pred_in_state = false;
        }
        let old_named = std::mem::take(&mut s.list_named);
        s.list_named_since = None;
        s.submitted_since_reset = false;
        (s.take_native_generations(), old_named)
    }) else {
        return;
    };
    if !old_named.is_empty() {
        let raws: Vec<usize> = old_named.iter().map(|&(r, _)| r).collect();
        super::super::late_release::list_named_clear(list as usize, &raws);
    }
    if !static_bias.is_zero() {
        DEPTH_BIAS_USED.store(true, Ordering::Release);
    }
    crate::hle::thread_priority::boost_title_record_thread();
    drop(old_generations);
}

/// Copy 8 predicate bytes from `(uma_buf, off)` into `pb` with exact barrier transitions and
/// bind `SetPredication(pb, 0, op)` on `this`.
pub(super) unsafe fn apply_predication_copy(this: *mut c_void, uma_buf: usize, off: u64, pb: usize, op: D3D12_PREDICATION_OP) {
    type F = unsafe extern "system" fn(*mut c_void, usize, u64, D3D12_PREDICATION_OP);
    let f = pc::<F>(this, PC_SET_PREDICATION);
    let (was_active, was_in_state) = LISTS
        .with_if_present(this as usize, |s| (s.predication.is_some(), s.pred_in_state))
        .unwrap_or((false, false));
    // Disarm any active predicate before copying the new predicate value so a failing predicate
    // does not suppress `CopyBufferRegion` when switching directly between buffers.
    if was_active {
        f(this, 0, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    }
    transition(this, uma_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    let pb_before = if was_in_state { D3D12_RESOURCE_STATE_PREDICATION } else { D3D12_RESOURCE_STATE_COMMON };
    transition(this, pb, pb_before, D3D12_RESOURCE_STATE_COPY_DEST);
    copy_buffer_region(this, pb, 0, uma_buf, off, 8);
    transition(this, uma_buf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    transition(this, pb, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PREDICATION);
    f(this, pb, 0, op);
    PREDICATION_USED.store(true, Ordering::Release);
    LISTS.with_if_present(this as usize, |s| {
        s.predication = Some(op);
        s.pred_in_state = true;
    });
}

/// command list #85 SetPredicationBufferX({ u64 address; u32 operation }*)
///
/// # Safety
/// `this` must be a valid adopted `ID3D12GraphicsCommandList` pointer, and non-null `desc`
/// must point to readable memory if present.
pub unsafe extern "system" fn set_predication_buffer_x(this: *mut c_void, desc: *const u64) {
    static N: AtomicU64 = AtomicU64::new(0);
    let ty = list_type(this);
    if ty != D3D12_COMMAND_LIST_TYPE_DIRECT && ty != D3D12_COMMAND_LIST_TYPE_COMPUTE {
        return warn(&N, "SetPredicationBufferX", format_args!("unsupported command list type {}", ty.0));
    }
    type F = unsafe extern "system" fn(*mut c_void, usize, u64, D3D12_PREDICATION_OP);
    if desc.is_null() {
        let f = pc::<F>(this, PC_SET_PREDICATION);
        f(this, 0, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        let pb = LISTS
            .with_if_present(this as usize, |s| {
                s.predication = None;
                if s.pred_in_state {
                    s.pred_in_state = false;
                    s.pred_buf.as_ref().map(|r| r.as_raw() as usize)
                } else {
                    None
                }
            })
            .flatten();
        if let Some(pb) = pb {
            transition(this, pb, D3D12_RESOURCE_STATE_PREDICATION, D3D12_RESOURCE_STATE_COMMON);
        }
        return;
    }
    if !crate::gpu::shader::readable(desc as usize, 12) {
        return warn(&N, "SetPredicationBufferX", format_args!("descriptor {desc:p} is not readable"));
    }
    let (va, op_raw) = (desc.read_unaligned(), (desc.add(1) as *const u32).read_unaligned());
    if op_raw > 1 {
        return warn(&N, "SetPredicationBufferX", format_args!("unknown predication op {op_raw}"));
    }
    // (the GPU alone reads the predicate: in a GPU view, from its tile)
    super::super::bind::want_view(super::super::gpu_view_demand::Path::MemoryOp, va, 8);
    let Some((uma_buf, off)) = real::uma_window_buffer_gpu(va as usize, 8).filter(|&(b, _)| b != 0 && va.is_multiple_of(8)) else {
        return warn(&N, "SetPredicationBufferX", format_args!("{va:#x} is not 8-byte aligned in unified memory"));
    };
    let Some(pb) = predication_buffer(this) else {
        return warn(&N, "SetPredicationBufferX", format_args!("could not allocate predication buffer"));
    };
    apply_predication_copy(this, uma_buf, off, pb, D3D12_PREDICATION_OP(op_raw as i32));
}

/// Diagnostic counter for `RSSetDepthBiasX` calls requesting `DepthClipEnable = 0` (arg 5),
/// which PC `ID3D12GraphicsCommandList9::RSSetDepthBias` cannot toggle dynamically.
static DEPTH_CLIP_DISABLE_REQUESTS: AtomicU64 = AtomicU64::new(0);
static DRAWS_AFTER_PSO_CLEARED_BIAS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
fn depth_clip_disable_requests_for_test() -> u64 {
    DEPTH_CLIP_DISABLE_REQUESTS.load(Ordering::Relaxed)
}

/// command list #94 RSSetDepthBiasX(depthBias, depthBiasClamp, slopeScaledDepthBias, depthClipEnable):
/// dynamic depth bias override. Observed x64 ABI: `RCX = this`, `EDX = depth_bias (i32)`,
/// `XMM2 = depth_bias_clamp (f32)`, `XMM3 = slope_scaled_depth_bias (f32)`,
/// `[RSP+0x20] = depth_clip_enable (i32 / BOOL)`.
/// Uses `ID3D12GraphicsCommandList9::RSSetDepthBias` natively when
/// `D3D12_FEATURE_D3D12_OPTIONS16::DynamicDepthBiasSupported` and the bound PSO support it
/// (zero PSO derivation), falling back to the patched-PSO cache (`device_x::depth_bias_pso`)
/// otherwise.
pub(in crate::hle::d3d12x) unsafe extern "system" fn set_depth_bias_x(
    this: *mut c_void,
    depth_bias: i32,
    depth_bias_clamp: f32,
    slope_scaled_depth_bias: f32,
    depth_clip_enable: i32,
) {
    let clip_enabled = depth_clip_enable != 0;
    static DEPTH_BIAS_CALLS: AtomicU64 = AtomicU64::new(0);
    let call_n = DEPTH_BIAS_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if matches!(call_n, 1 | 2 | 4 | 8 | 16 | 64 | 1024) {
        let bound_pso = LISTS.with_if_present(this as usize, |s| s.bound_pso).unwrap_or(0);
        crate::xlog_info!(
            "D3D12.X: RSSetDepthBiasX #{call_n}: depth_bias={depth_bias}, clamp={depth_bias_clamp}, slope={slope_scaled_depth_bias}, clip={depth_clip_enable}, pso={bound_pso:#x}"
        );
    }
    let bias_f32 = depth_bias as f32;
    if super::super::bind::queue_depth_bias(
        this,
        bias_f32,
        depth_bias_clamp,
        slope_scaled_depth_bias,
        |tracked_pso| {
            let is_bundle = tracked_list_type(this) == Some(D3D12_COMMAND_LIST_TYPE_BUNDLE);
            if is_bundle {
                false
            } else if tracked_pso != 0 {
                matches!(device_x::base_depth_bias_info(tracked_pso), Some((true, _)))
            } else {
                device_of(this).is_some_and(|dev| device_x::dynamic_depth_bias_supported(dev.as_raw()))
            }
        },
    ) {
        if !clip_enabled {
            let n = DEPTH_CLIP_DISABLE_REQUESTS.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 || (n <= 8 && n.is_power_of_two()) || n == 64 || n == 1024 {
                crate::xlog_warn!(
                    "D3D12.X: RSSetDepthBiasX (deferred) requested DepthClipEnable=0 (bias={depth_bias}, clamp={depth_bias_clamp}, slope={slope_scaled_depth_bias}, #{n} so far; native RSSetDepthBias keeps PSO DepthClipEnable)"
                );
            }
        }
        return;
    }
    apply_depth_bias_with_clip(this, bias_f32, depth_bias_clamp, slope_scaled_depth_bias, Some(clip_enabled));
}

pub(in crate::hle::d3d12x) unsafe fn apply_depth_bias(this: *mut c_void, depth_bias: f32, depth_bias_clamp: f32, slope_scaled_depth_bias: f32) {
    apply_depth_bias_with_clip(this, depth_bias, depth_bias_clamp, slope_scaled_depth_bias, None);
}

unsafe fn apply_depth_bias_with_clip(
    this: *mut c_void,
    depth_bias: f32,
    depth_bias_clamp: f32,
    slope_scaled_depth_bias: f32,
    depth_clip_enable: Option<bool>,
) {
    static NON_FINITE: AtomicU64 = AtomicU64::new(0);
    let clean = |v: f32| {
        if v.is_finite() {
            v
        } else {
            if once(&NON_FINITE, 4) {
                crate::xlog_warn!("D3D12.X: RSSetDepthBiasX – non-finite value {v} clamped to 0.0");
            }
            0.0
        }
    };
    let bias = DepthBias::new(clean(depth_bias), clean(depth_bias_clamp), clean(slope_scaled_depth_bias));
    let key = this as usize;
    let cur_epoch = real::native_pso_bind_epoch(this);

    let (bound_pso, is_bundle, prev_clip) = LISTS.with(key, |s| {
        let prev_clip = s.bindings.depth_clip_enable;
        if let Some(clip) = depth_clip_enable {
            s.bindings.depth_clip_enable = Some(clip);
        }
        s.bindings.draws_since_bias_set = 0;
        s.bindings.cleared_bias_on_pso_switch = false;
        (s.bound_pso, s.list_type == Some(D3D12_COMMAND_LIST_TYPE_BUNDLE), prev_clip)
    });
    if depth_clip_enable == Some(false) {
        let n = DEPTH_CLIP_DISABLE_REQUESTS.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 || (n <= 8 && n.is_power_of_two()) || n == 64 || n == 1024 {
            crate::xlog_warn!(
                "D3D12.X: RSSetDepthBiasX requested DepthClipEnable=0 (bias={depth_bias}, clamp={depth_bias_clamp}, slope={slope_scaled_depth_bias}, prev_clip={prev_clip:?}, pso={bound_pso:#x}, #{n} so far; native RSSetDepthBias keeps PSO DepthClipEnable)"
            );
        }
    }
    let info = if bound_pso != 0 { device_x::base_depth_bias_info(bound_pso) } else { None };
    let static_bias = info.map_or(DepthBias::ZERO, |(_, sb)| sb);

    let can_native = if is_bundle {
        false
    } else if bound_pso != 0 {
        matches!(info, Some((true, _)))
    } else {
        device_of(this).is_some_and(|dev| device_x::dynamic_depth_bias_supported(dev.as_raw()))
    };

    // Explicit RSSetDepthBiasX (even `(0, 0.0, 0.0)`) must stay `Some(bias)` so it overrides any
    // non-zero static bias on the current/subsequent PSOs and never collapses back to `None`.
    DEPTH_BIAS_USED.store(true, Ordering::Release);

    if can_native {
        let target = bias;
        let (need_restore_base, need_native_call) = LISTS.with(key, |s| {
            s.depth_bias = Some(bias);
            s.pso_dirty = false;
            let restore = s.using_fallback_pso && s.bound_pso != 0;
            s.using_fallback_pso = false;
            let native_stale = s.bindings.native_bias_epoch != cur_epoch || restore;
            let need_call = native_depth_bias_needs_sync(target, static_bias, s.native_bias, native_stale);
            if !need_call {
                s.bindings.native_bias_epoch = cur_epoch;
            }
            (if restore { Some(s.bound_pso) } else { None }, need_call)
        });
        if let Some(base) = need_restore_base {
            let resolved = resolve_and_record_pipeline(this as usize, base);
            pc::<unsafe extern "system" fn(*mut c_void, usize)>(this, PC_SET_PIPELINE_STATE)(this, resolved);
            super::super::bind::set_pc_bound_pso_if_present(this, resolved);
            LISTS.with_if_present(key, |s| {
                s.bindings.native_bias_epoch = u64::MAX;
            });
        }
        if !need_native_call {
            return;
        }
        if try_native_depth_bias(this, target) {
            let synced_epoch = real::native_pso_bind_epoch(this);
            LISTS.with_if_present(key, |s| {
                s.native_bias = target;
                s.bindings.native_bias_epoch = synced_epoch;
            });
            if bound_pso != 0 && device_x::is_dynamic_depth_bias_stream_pso(bound_pso) {
                device_x::note_stream_dynamic_depth_bias_applied(bound_pso, target);
            }
            return;
        }
        // ID3D12GraphicsCommandList9 unavailable: fall through to patched-PSO fallback.
        if needs_fallback_depth_bias_pso(Some(bias), info) {
            LISTS.with_if_present(key, |s| {
                s.pso_dirty = true;
            });
        }
        return;
    }

    let need_fallback = needs_fallback_depth_bias_pso(Some(bias), info);
    let restore = LISTS.with(key, |s| {
        if !need_fallback {
            // Explicit zero override on a non-dynamic PSO whose baked static bias is already zero
            // (or an unbuilt stand-in): keep `Some(DepthBias::ZERO)` and restore the base PSO if
            // a fallback variant was active.
            let was_active = s.depth_bias.is_some();
            s.depth_bias = Some(bias);
            let was_fallback = std::mem::take(&mut s.using_fallback_pso);
            s.pso_dirty = false;
            if (was_active || was_fallback) && s.bound_pso != 0 {
                Some(s.bound_pso)
            } else {
                None
            }
        } else {
            if s.depth_bias != Some(bias) || !s.using_fallback_pso {
                s.depth_bias = Some(bias);
                s.pso_dirty = true;
            }
            None
        }
    });
    if let Some(base) = restore {
        let resolved = resolve_and_record_pipeline(this as usize, base);
        pc::<unsafe extern "system" fn(*mut c_void, usize)>(this, PC_SET_PIPELINE_STATE)(this, resolved);
        super::super::bind::set_pc_bound_pso_if_present(this, resolved);
        LISTS.with_if_present(key, |s| {
            s.bindings.native_bias_epoch = u64::MAX;
        });
    }
}

/// Apply a pending `RSSetDepthBiasX` override or lazy-resolved native dynamic depth bias before
/// a draw, mesh dispatch, or graphics `ExecuteIndirect` on `list`.
pub(in crate::hle::d3d12x) unsafe fn prepare_draw(list: *mut c_void) {
    if !DEPTH_BIAS_USED.load(Ordering::Acquire) && !device_x::any_stream_nonzero_static_bias() {
        return;
    }
    let cur_epoch = real::native_pso_bind_epoch(list);
    let mut draw_after_cleared_pso = 0usize;
    let state = LISTS
        .with_if_present(list as usize, |s| {
            if s.depth_bias.is_some() {
                s.bindings.draws_since_bias_set = s.bindings.draws_since_bias_set.saturating_add(1);
            }
            if s.bindings.cleared_bias_on_pso_switch && s.bound_pso != 0 {
                draw_after_cleared_pso = s.bound_pso;
            }
            let native_stale = s.bindings.native_bias_epoch != cur_epoch;
            if !s.pso_dirty && !native_stale {
                if let Some(b) = s.depth_bias {
                    if b == s.native_bias {
                        return None;
                    }
                } else if s.native_bias.is_zero() && !device_x::any_stream_nonzero_static_bias() {
                    return None;
                }
            }
            Some((
                s.bound_pso,
                s.depth_bias,
                s.native_bias,
                native_stale,
                s.pso_dirty,
                s.using_fallback_pso,
                s.list_type == Some(D3D12_COMMAND_LIST_TYPE_BUNDLE),
            ))
        })
        .flatten();
    if draw_after_cleared_pso != 0 {
        if let Some((true, sb)) = device_x::base_depth_bias_info(draw_after_cleared_pso) {
            let n = DRAWS_AFTER_PSO_CLEARED_BIAS.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                crate::xlog_info!(
                    "D3D12.X: draw #{n} executed after SetPipelineState cleared dynamic depth bias (pso={draw_after_cleared_pso:#x}, static=({}, {}, {}))",
                    sb.depth_bias(),
                    sb.depth_bias_clamp(),
                    sb.slope_scaled_depth_bias(),
                );
            }
        }
    }
    let Some((bound_pso, bias, native_bias, native_stale, pso_dirty, using_fallback, is_bundle)) = state else {
        return;
    };
    if bound_pso == 0 {
        return;
    }
    if !is_bundle {
        if let Some((true, static_bias)) = device_x::base_depth_bias_info(bound_pso) {
            let target = bias.unwrap_or(static_bias);
            if native_depth_bias_needs_sync(target, static_bias, native_bias, native_stale) {
                if try_native_depth_bias(list, target) {
                    LISTS.with_if_present(list as usize, |s| {
                        s.native_bias = target;
                        s.pso_dirty = false;
                        s.bindings.native_bias_epoch = cur_epoch;
                    });
                    if !target.is_zero() {
                        DEPTH_BIAS_USED.store(true, Ordering::Release);
                    }
                    if device_x::is_dynamic_depth_bias_stream_pso(bound_pso) {
                        device_x::note_stream_dynamic_depth_bias_applied(bound_pso, target);
                    }
                    return;
                }
            } else {
                LISTS.with_if_present(list as usize, |s| {
                    if pso_dirty {
                        s.pso_dirty = false;
                    }
                    s.bindings.native_bias_epoch = cur_epoch;
                });
                return;
            }
        }
    }
    if !pso_dirty {
        if native_stale {
            LISTS.with_if_present(list as usize, |s| {
                s.bindings.native_bias_epoch = cur_epoch;
            });
        }
        return;
    }
    let popped = LISTS
        .with_if_present(list as usize, |s| {
            if !s.pso_dirty {
                return false;
            }
            s.pso_dirty = false;
            true
        })
        .unwrap_or(false);
    if !popped {
        return;
    }
    let (target, is_fallback) = match bias {
        Some(b) => {
            static MISS: AtomicU64 = AtomicU64::new(0);
            let Some(dev) = device_of(list) else { return };
            match device_x::depth_bias_pso(dev.as_raw(), bound_pso, b) {
                Some(derived) => (derived, true),
                None => {
                    if once(&MISS, 4) {
                        crate::xlog_warn!("D3D12.X: RSSetDepthBiasX – could not derive pipeline for {bound_pso:#x}, using base pipeline");
                    }
                    return;
                }
            }
        }
        None if using_fallback => (bound_pso, false),
        None => return,
    };
    let resolved = resolve_and_record_pipeline(list as usize, target);
    let resolved = if resolved != 0 && super::super::bind::quad_sample_mask_active(list) {
        super::super::real::quad_mask_variant::resolve_graphics_or_base(resolved)
    } else {
        resolved
    };
    pc::<unsafe extern "system" fn(*mut c_void, usize)>(list, PC_SET_PIPELINE_STATE)(list, resolved);
    if resolved == 0 {
        super::super::bind::set_pc_bound_pso_if_present(list, 0);
    } else if is_fallback {
        let fallback_base = super::super::pso_async::peek(bound_pso);
        super::super::bind::set_pc_bound_derived_pso_if_present(list, fallback_base, resolved);
    } else {
        super::super::bind::set_pc_bound_pso_if_present(list, resolved);
    }
    LISTS.with_if_present(list as usize, |s| {
        s.using_fallback_pso = is_fallback;
        s.bindings.native_bias_epoch = u64::MAX;
    });
}

// ---------------------------------------------------------------------------------------
// nested occlusion queries & Reset
// ---------------------------------------------------------------------------------------

/// outer queries ended early, and the result they resolve to
pub(super) static VISIBLE: Mutex<Option<HashMap<Query, u64>>> = Mutex::new(None);

/// what such an OCCLUSION query reports (BINARY_OCCLUSION: 1)
pub(super) const VISIBLE_SAMPLES: u64 = 0x1_0000;

fn is_occlusion(ty: D3D12_QUERY_TYPE) -> bool {
    ty == D3D12_QUERY_TYPE_OCCLUSION || ty == D3D12_QUERY_TYPE_BINARY_OCCLUSION
}

pub(super) type QueryFn = unsafe extern "system" fn(*mut c_void, usize, D3D12_QUERY_TYPE, u32);

/// command list #28 BeginQuery(heap, type, index) (PC #52)
pub(in crate::hle::d3d12x) unsafe extern "system" fn begin_query_x(this: *mut c_void, heap: usize, ty: D3D12_QUERY_TYPE, index: u32) {
    static N: AtomicU64 = AtomicU64::new(0);
    if is_occlusion(ty) {
        let outer = LISTS.with(this as usize, |s| s.occlusion.begin((heap, index), ty));
        if let Some(((h, i), oty)) = outer {
            if once(&N, 1) {
                crate::xlog_info!("D3D12.X: nested occlusion query – the outer one ends there and reports visible, the inner one counts");
            }
            pc::<QueryFn>(this, PC_END_QUERY)(this, h, oty, i);
        }
        if let Some(m) = VISIBLE.lock().unwrap().as_mut() {
            m.remove(&(heap, index));
        }
    }
    pc::<QueryFn>(this, PC_BEGIN_QUERY)(this, heap, ty, index);
}

/// command list #29 EndQuery(heap, type, index) (PC #53)
pub(in crate::hle::d3d12x) unsafe extern "system" fn end_query_x(this: *mut c_void, heap: usize, ty: D3D12_QUERY_TYPE, index: u32) {
    if is_occlusion(ty) {
        let (forward, force_visible) = LISTS.with(this as usize, |s| s.occlusion.end((heap, index)));
        if force_visible {
            let v = if ty == D3D12_QUERY_TYPE_BINARY_OCCLUSION { 1 } else { VISIBLE_SAMPLES };
            VISIBLE.lock().unwrap().get_or_insert_with(HashMap::new).insert((heap, index), v);
        }
        if !forward {
            return;
        }
    }
    pc::<QueryFn>(this, PC_END_QUERY)(this, heap, ty, index);
}

/// Byte size written per query by `ResolveQueryData` for each `D3D12_QUERY_TYPE`.
fn query_result_bytes(ty: D3D12_QUERY_TYPE) -> u64 {
    use std::mem::size_of;
    match ty {
        D3D12_QUERY_TYPE_PIPELINE_STATISTICS => size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS>() as u64,
        D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0
        | D3D12_QUERY_TYPE_SO_STATISTICS_STREAM1
        | D3D12_QUERY_TYPE_SO_STATISTICS_STREAM2
        | D3D12_QUERY_TYPE_SO_STATISTICS_STREAM3 => size_of::<D3D12_QUERY_DATA_SO_STATISTICS>() as u64,
        // D3D12_QUERY_DATA_VIDEO_DECODE_STATISTICS: 2x u64 + DXGI_RATIONAL (8 B) + u32 + 4 B pad.
        D3D12_QUERY_TYPE_VIDEO_DECODE_STATISTICS => 32,
        D3D12_QUERY_TYPE_PIPELINE_STATISTICS1 => size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS1>() as u64,
        _ => 8,
    }
}

/// Avoid scanning every requested query under the shared lock for sparse
/// override tables. Preserve ascending destination order for immediate writes.
pub(super) fn query_overrides(m: &HashMap<Query, u64>, heap: usize, first: u32, limit: u32) -> Vec<(u32, u64)> {
    if m.capacity() >= (limit - first) as usize {
        return (first..limit).filter_map(|i| m.get(&(heap, i)).map(|&v| (i, v))).collect();
    }
    let mut hits: Vec<_> = m.iter().filter_map(|(&(h, i), &value)| {
        (h == heap && (first..limit).contains(&i)).then_some((i, value))
    }).collect();
    hits.sort_unstable_by_key(|&(i, _)| i);
    hits
}

/// command list #30 ResolveQueryData(heap, type, first, count, destination, offset) (PC #54):
/// outer occlusion queries ended early (or queries whose draws were dropped/pending) are written
/// over the resolved data (after it, in COPY_DEST as ResolveQueryData wants the destination).
/// Buffers placed below their console address add `buffer_delta(dest)` to the destination offset.
pub(in crate::hle::d3d12x) unsafe extern "system" fn resolve_query_data_x(this: *mut c_void, heap: usize, ty: D3D12_QUERY_TYPE, first: u32, count: u32, dest: usize, offset: u64) {
    // Validate the entire write before recording it in the shadow or on the host.
    // The logical resource size excludes the host placement prefix.
    if heap == 0 || dest == 0 || count == 0 || offset & 7 != 0 {
        return;
    }
    let Some(limit) = first.checked_add(count) else { return };
    let bytes = u64::from(count) * query_result_bytes(ty);
    let Some(end) = offset.checked_add(bytes) else { return };
    let buffer = real::console_buffer(dest);
    if buffer.is_some_and(|(p, n)| end > n as u64 || p.checked_add(end as usize).is_none()) {
        return;
    }
    let Some(pc_offset) = offset.checked_add(real::buffer_delta(dest)) else { return };
    if pc_offset & 7 != 0 || pc_offset.checked_add(bytes).is_none() {
        return;
    }
    note_copy_into(this as usize, dest, offset, bytes);
    note_pending_direct_console_buf_write(this, dest);
    super::super::bind::mark_uav_dirty(this);
    type F = unsafe extern "system" fn(*mut c_void, usize, D3D12_QUERY_TYPE, u32, u32, usize, u64);
    pc::<F>(this, PC_RESOLVE_QUERY_DATA)(this, heap, ty, first, count, dest, pc_offset);
    if !is_occlusion(ty) {
        return;
    }
    let visible: Vec<(u32, u64)> = match VISIBLE.lock().unwrap().as_ref() {
        Some(m) if !m.is_empty() => query_overrides(m, heap, first, limit),
        _ => return,
    };
    let dest = dest as *mut c_void;
    if visible.is_empty() || visible.len() > u32::MAX as usize / 2 {
        return;
    }
    // `dest` may be an adopted console ID3D12Resource whose slot 11 (`GetGPUVirtualAddress`)
    // returns the console CPU UMA address; `WriteBufferImmediate` requires the real PC GPU VA.
    // Guard `real::orig_fn` with `real::is_adopted` so unadopted PC resources (and test fakes)
    // do not read `vt[-1]` out of bounds.
    let pc_va = if real::is_adopted(dest) {
        type GpuVaFn = unsafe extern "system" fn(*mut c_void) -> u64;
        std::mem::transmute::<usize, GpuVaFn>(real::orig_fn(dest, 11))(dest)
    } else if let Some(res) = ID3D12Resource::from_raw_borrowed(&dest) {
        res.GetGPUVirtualAddress()
    } else {
        return;
    };
    if pc_va == 0 {
        return;
    }
    // Each overridden occlusion result writes two adjacent DWORDs.
    let Some(at) = pc_va.checked_add(pc_offset).filter(|a| a.checked_add(bytes).is_some()) else { return };
    if super::super::sparse::imm_naming_enabled() {
        if let Some((p, _)) = buffer {
            if super::super::gpu_view_demand::is_view(p as u64) {
                super::super::sparse::check_resolve_query_not_view(
                    p + offset as usize,
                    bytes as usize,
                );
            }
        }
    }
    let params: Vec<D3D12_WRITEBUFFERIMMEDIATE_PARAMETER> = visible
        .iter()
        .flat_map(|&(i, v)| {
            let a = at + 8 * (i - first) as u64;
            [D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: a, Value: v as u32 }, D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: a + 4, Value: (v >> 32) as u32 }]
        })
        .collect();
    let modes = vec![D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT; params.len()];
    type W = unsafe extern "system" fn(*mut c_void, u32, *const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER, *const D3D12_WRITEBUFFERIMMEDIATE_MODE);
    pc::<W>(this, PC_WRITE_BUFFER_IMMEDIATE)(this, params.len() as u32, params.as_ptr(), modes.as_ptr());
}

#[cfg(test)]
mod h2_depth_bias_tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;

    struct NativeBiasHookGuard;
    impl Drop for NativeBiasHookGuard {
        fn drop(&mut self) {
            TEST_NATIVE_BIAS.with(|h| *h.borrow_mut() = None);
        }
    }

    #[repr(C)]
    struct FakeDepthBiasList {
        vt: *const usize,
        pso_calls: AtomicUsize,
    }

    unsafe extern "system" fn fake_set_pso(this: *mut c_void, _pso: usize) {
        (*(this as *const FakeDepthBiasList)).pso_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn install_native_bias_log() -> (Arc<Mutex<Vec<(usize, DepthBias)>>>, NativeBiasHookGuard) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&log);
        TEST_NATIVE_BIAS.with(|h| {
            *h.borrow_mut() = Some(Box::new(move |list, bias| {
                sink.lock().unwrap().push((list, bias));
                true
            }));
        });
        (log, NativeBiasHookGuard)
    }

    #[test]
    fn on_pc_reset_clears_native_bias_so_next_frame_reemits_rs_set_depth_bias() {
        let (log, _hook) = install_native_bias_log();
        let mut orig_vt = [0usize; 64];
        orig_vt[PC_SET_PIPELINE_STATE] = fake_set_pso as usize;
        let mut ext_vt = [0usize; 2];
        ext_vt[0] = orig_vt.as_ptr() as usize;

        let fake = Box::new(FakeDepthBiasList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            pso_calls: AtomicUsize::new(0),
        });
        let list_ptr = &*fake as *const FakeDepthBiasList as *mut c_void;
        let list_key = list_ptr as usize;
        let alloc = 0x5544_1001usize;
        let stream_pso = 0x5544_2001usize;
        let shadow_bias = DepthBias::new(-4.5, 0.05, 1.5);

        device_x::forget_base(stream_pso);
        device_x::note_dynamic_depth_bias_pso(stream_pso, DepthBias::ZERO);

        unsafe {
            on_create(list_ptr, alloc, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
            on_set_pipeline_state(list_ptr, stream_pso);
            apply_depth_bias(list_ptr, -4.5, 0.05, 1.5);
            // Redundant call in the same recording deduplicates against native_bias.
            apply_depth_bias(list_ptr, -4.5, 0.05, 1.5);
            assert_eq!(*log.lock().unwrap(), vec![(list_key, shadow_bias)]);

            // PC Reset() clears hardware dynamic depth bias to 0; on_pc_reset must clear cached native_bias.
            on_pc_reset(list_ptr, 0);
            LISTS
                .with_if_present(list_key, |s| {
                    assert_eq!(s.native_bias, DepthBias::ZERO);
                    assert_eq!(s.depth_bias, None);
                    assert!(!s.pso_dirty);
                    assert!(!s.using_fallback_pso);
                })
                .unwrap();

            // Next frame sets the exact same bias: hardware RSSetDepthBias must fire again.
            on_set_pipeline_state(list_ptr, stream_pso);
            apply_depth_bias(list_ptr, -4.5, 0.05, 1.5);
            assert_eq!(*log.lock().unwrap(), vec![(list_key, shadow_bias), (list_key, shadow_bias)]);
            assert_eq!(fake.pso_calls.load(Ordering::Relaxed), 0);
        }

        device_x::forget_base(stream_pso);
        on_release(list_key);
        crate::hle::d3d12x::bind::remove_state_for_test(list_ptr);
        crate::hle::d3d12x::alloc_pool::forget_list(list_key);
        unsafe { crate::hle::d3d12x::alloc_pool::forget(alloc) };
    }

    #[test]
    fn dynamic_depth_bias_reaches_graphics_stream_and_mesh_stream_draws() {
        let (log, _hook) = install_native_bias_log();
        let mut orig_vt = [0usize; 64];
        orig_vt[PC_SET_PIPELINE_STATE] = fake_set_pso as usize;
        let mut ext_vt = [0usize; 2];
        ext_vt[0] = orig_vt.as_ptr() as usize;

        let fake = Box::new(FakeDepthBiasList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            pso_calls: AtomicUsize::new(0),
        });
        let list_ptr = &*fake as *const FakeDepthBiasList as *mut c_void;
        let list_key = list_ptr as usize;
        let alloc = 0x5544_1002usize;
        let gfx_stream_pso = 0x5544_2002usize;
        let mesh_stream_pso = 0x5544_2003usize;
        let mesh_static_pso = 0x5544_2004usize;

        device_x::forget_base(gfx_stream_pso);
        device_x::forget_base(mesh_stream_pso);
        device_x::forget_base(mesh_static_pso);

        let gfx_static = DepthBias::new(2.0, 0.0, 0.5);
        let gfx_override = DepthBias::new(-8.25, 0.125, 2.0);
        let mesh_override = DepthBias::new(-16.5, 0.25, 3.0);
        let mesh_static = DepthBias::new(5.5, 0.1, 1.25);

        let before_count = device_x::stream_dynamic_depth_bias_applied_count();
        device_x::note_dynamic_depth_bias_pso(gfx_stream_pso, gfx_static);

        unsafe {
            on_create(list_ptr, alloc, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

            // 1. Graphics stream PSO: SetPipelineState loads baked static bias natively;
            //    RSSetDepthBiasX emits exact f32 override.
            on_set_pipeline_state(list_ptr, gfx_stream_pso);
            apply_depth_bias(list_ptr, -8.25, 0.125, 2.0);
            prepare_draw(list_ptr);
            assert_eq!(
                *log.lock().unwrap(),
                vec![(list_key, gfx_override)],
                "graphics stream PSO must emit RSSetDepthBiasX override without redundant SetPipelineState bias call"
            );

            // 2. Mesh stream PSO (lazy stand-in): bound & biased before background build completes,
            //    then resolved before DispatchMesh -> prepare_draw emits native RSSetDepthBias without SetPipelineState.
            on_set_pipeline_state(list_ptr, mesh_stream_pso);
            apply_depth_bias(list_ptr, -16.5, 0.25, 3.0);
            assert_eq!(
                log.lock().unwrap().len(),
                1,
                "unbuilt stand-in must defer until resolution"
            );
            device_x::note_dynamic_depth_bias_pso(mesh_stream_pso, DepthBias::ZERO);
            prepare_draw(list_ptr);
            assert_eq!(
                *log.lock().unwrap(),
                vec![
                    (list_key, gfx_override),
                    (list_key, mesh_override),
                ],
                "prepare_draw before mesh dispatch must emit deferred dynamic depth bias once resolved"
            );
            // Second draw with the same mesh PSO & bias deduplicates cleanly.
            prepare_draw(list_ptr);
            assert_eq!(log.lock().unwrap().len(), 2);

            // 3. Lazy-resolved mesh stream PSO with non-zero static bias and no RSSetDepthBiasX override.
            on_pc_reset(list_ptr, 0);
            on_set_pipeline_state(list_ptr, mesh_static_pso);
            device_x::note_dynamic_depth_bias_pso(mesh_static_pso, mesh_static);
            prepare_draw(list_ptr);
            assert_eq!(
                log.lock().unwrap().last().copied(),
                Some((list_key, mesh_static)),
                "prepare_draw must restore non-zero static bias when a lazy mesh PSO resolves"
            );

            assert_eq!(
                fake.pso_calls.load(Ordering::Relaxed),
                0,
                "native dynamic depth bias on stream/mesh PSOs must never call SetPipelineState"
            );
            assert!(
                device_x::stream_dynamic_depth_bias_applied_count() >= before_count + 3,
                "diagnostic counter must increment for stream/mesh dynamic depth bias emissions"
            );
        }

        device_x::forget_base(gfx_stream_pso);
        device_x::forget_base(mesh_stream_pso);
        device_x::forget_base(mesh_static_pso);
        on_release(list_key);
        crate::hle::d3d12x::bind::remove_state_for_test(list_ptr);
        crate::hle::d3d12x::alloc_pool::forget_list(list_key);
        unsafe { crate::hle::d3d12x::alloc_pool::forget(alloc) };
    }

    #[test]
    fn set_depth_bias_x_abi_preserves_i32_bias_f32_clamp_slope_and_depth_clip_enable() {
        let (log, _hook) = install_native_bias_log();
        let mut orig_vt = [0usize; 64];
        orig_vt[PC_SET_PIPELINE_STATE] = fake_set_pso as usize;
        let mut ext_vt = [0usize; 2];
        ext_vt[0] = orig_vt.as_ptr() as usize;

        let fake = Box::new(FakeDepthBiasList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            pso_calls: AtomicUsize::new(0),
        });
        let list_ptr = &*fake as *const FakeDepthBiasList as *mut c_void;
        let list_key = list_ptr as usize;
        let alloc = 0x5544_1003usize;
        let pso = 0x5544_2010usize;

        device_x::forget_base(pso);
        device_x::note_dynamic_depth_bias_pso(pso, DepthBias::ZERO);

        // Invoke through an explicit `extern "system"` function pointer matching the x64 ABI:
        // RCX=this, EDX=i32 depth_bias, XMM2=f32 clamp, XMM3=f32 slope, [RSP+0x20]=i32 depth_clip_enable.
        let entry: unsafe extern "system" fn(*mut c_void, i32, f32, f32, i32) = set_depth_bias_x;
        let clip_before = depth_clip_disable_requests_for_test();

        unsafe {
            on_create(list_ptr, alloc, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
            on_set_pipeline_state(list_ptr, pso);

            entry(list_ptr, -4096, 0.125, -2.5, 1);
            assert_eq!(
                *log.lock().unwrap(),
                vec![(list_key, DepthBias::new(-4096.0, 0.125, -2.5))]
            );
            LISTS
                .with_if_present(list_key, |s| {
                    assert_eq!(s.depth_bias, Some(DepthBias::new(-4096.0, 0.125, -2.5)));
                    assert_eq!(s.bindings.depth_clip_enable, Some(true));
                })
                .unwrap();
            assert_eq!(depth_clip_disable_requests_for_test(), clip_before);

            entry(list_ptr, 250, -0.05, 1.75, 0);
            assert_eq!(
                log.lock().unwrap().last().copied(),
                Some((list_key, DepthBias::new(250.0, -0.05, 1.75)))
            );
            LISTS
                .with_if_present(list_key, |s| {
                    assert_eq!(s.bindings.depth_clip_enable, Some(false));
                })
                .unwrap();
            assert_eq!(depth_clip_disable_requests_for_test(), clip_before + 1);
        }

        device_x::forget_base(pso);
        on_release(list_key);
        crate::hle::d3d12x::bind::remove_state_for_test(list_ptr);
        crate::hle::d3d12x::alloc_pool::forget_list(list_key);
        unsafe { crate::hle::d3d12x::alloc_pool::forget(alloc) };
    }

    #[test]
    fn explicit_zero_depth_bias_overrides_nonzero_static_bias_unlike_none() {
        let (log, _hook) = install_native_bias_log();
        let mut raw_vt = [0usize; 84];
        raw_vt[PC_SET_PIPELINE_STATE] = fake_set_pso as usize;

        let fake = Box::new(FakeDepthBiasList {
            vt: raw_vt.as_ptr(),
            pso_calls: AtomicUsize::new(0),
        });
        let list_ptr = &*fake as *const FakeDepthBiasList as *mut c_void;
        let list_key = list_ptr as usize;
        let alloc = 0x5544_1004usize;
        let static_pso = 0x5544_2011usize;
        let lazy_static_pso = 0x5544_2012usize;
        let static_bias = DepthBias::new(100.0, 0.0, 1.0);

        device_x::forget_base(static_pso);
        device_x::forget_base(lazy_static_pso);
        device_x::note_dynamic_depth_bias_pso(static_pso, static_bias);

        unsafe {
            on_create(list_ptr, alloc, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

            // 1. No override (`None`): SetPipelineState loads baked static_bias natively (no redundant RSSetDepthBias).
            on_set_pipeline_state(list_ptr, static_pso);
            prepare_draw(list_ptr);
            assert!(log.lock().unwrap().is_empty());
            LISTS
                .with_if_present(list_key, |s| {
                    assert_eq!(s.depth_bias, None);
                    assert_eq!(s.native_bias, static_bias);
                })
                .unwrap();

            // 2. Explicit `(0, 0.0, 0.0, 1)` on the same PSO: keeps `Some(DepthBias::ZERO)`
            //    (must not collapse to `None`) and overrides non-zero `static_bias` with 0.
            set_depth_bias_x(list_ptr, 0, 0.0, 0.0, 1);
            prepare_draw(list_ptr);
            assert_eq!(*log.lock().unwrap(), vec![(list_key, DepthBias::ZERO)]);
            LISTS
                .with_if_present(list_key, |s| {
                    assert_eq!(s.depth_bias, Some(DepthBias::ZERO));
                    assert_eq!(s.bindings.draws_since_bias_set, 1);
                })
                .unwrap();

            // 3. Internal native PC SetPipelineState (e.g. indirect_guard + ABI restore of the SAME guest PSO)
            //    resets hardware back to static_bias -> prepare_draw must re-emit explicit `(0, 0, 0)`!
            real::native_set_pipeline_state(list_ptr, static_pso);
            prepare_draw(list_ptr);
            assert_eq!(
                *log.lock().unwrap(),
                vec![(list_key, DepthBias::ZERO), (list_key, DepthBias::ZERO)]
            );

            // 4. Guest SetPipelineState to a biased PSO clears explicit `(0, 0, 0)` override back to `None`
            //    so the new PSO's baked static bias (`-200000`) is restored without clobbering to 0.
            let biased_pso = 0x5544_2013usize;
            let decal_bias = DepthBias::new(-200_000.0, 0.0, 0.0);
            device_x::forget_base(biased_pso);
            device_x::note_dynamic_depth_bias_pso(biased_pso, decal_bias);
            on_set_pipeline_state(list_ptr, biased_pso);
            prepare_draw(list_ptr);
            LISTS
                .with_if_present(list_key, |s| {
                    assert_eq!(s.depth_bias, None);
                    assert_eq!(s.native_bias, decal_bias);
                    assert_eq!(s.bindings.draws_since_bias_set, 0);
                })
                .unwrap();
            assert_eq!(
                log.lock().unwrap().len(),
                2,
                "guest SetPipelineState must restore new PSO static bias without re-emitting stale 0 override"
            );
            device_x::forget_base(biased_pso);

            // 5. Lazy stand-in PSO with explicit `(0, 0, 0, 1)` set before resolution must still
            //    override the newly resolved PSO's non-zero static bias with 0.
            on_pc_reset(list_ptr, 0);
            log.lock().unwrap().clear();
            on_set_pipeline_state(list_ptr, lazy_static_pso);
            set_depth_bias_x(list_ptr, 0, 0.0, 0.0, 1);
            device_x::note_dynamic_depth_bias_pso(lazy_static_pso, static_bias);
            real::native_set_pipeline_state(list_ptr, lazy_static_pso);
            prepare_draw(list_ptr);
            assert_eq!(
                *log.lock().unwrap(),
                vec![(list_key, DepthBias::ZERO)],
                "explicit zero override on lazy PSO must emit 0, never static_bias"
            );
        }

        device_x::forget_base(static_pso);
        device_x::forget_base(lazy_static_pso);
        on_release(list_key);
        crate::hle::d3d12x::bind::remove_state_for_test(list_ptr);
        crate::hle::d3d12x::alloc_pool::forget_list(list_key);
        unsafe { crate::hle::d3d12x::alloc_pool::forget(alloc) };
    }

    #[test]
    fn native_pso_bind_and_execute_indirect_resync_dynamic_depth_bias_for_graphics_only() {
        #[repr(C)]
        struct FakeEiList {
            vt: *const usize,
            pso_calls: AtomicUsize,
            ei_calls: AtomicUsize,
        }
        unsafe extern "system" fn on_pso(this: *mut c_void, _pso: usize) {
            (*(this as *const FakeEiList)).pso_calls.fetch_add(1, Ordering::Relaxed);
        }
        unsafe extern "system" fn on_ei(
            this: *mut c_void,
            _sig: usize,
            _max: u32,
            _args: usize,
            _args_off: u64,
            _count: usize,
            _count_off: u64,
        ) {
            (*(this as *const FakeEiList)).ei_calls.fetch_add(1, Ordering::Relaxed);
        }

        let (log, _hook) = install_native_bias_log();
        let mut raw_vt = [0usize; 84];
        raw_vt[PC_SET_PIPELINE_STATE] = on_pso as usize;
        raw_vt[59] = on_ei as usize;

        let fake = Box::new(FakeEiList {
            vt: raw_vt.as_ptr(),
            pso_calls: AtomicUsize::new(0),
            ei_calls: AtomicUsize::new(0),
        });
        let list_ptr = &*fake as *const FakeEiList as *mut c_void;
        let list_key = list_ptr as usize;
        let alloc = 0x5544_1005usize;
        let pso_a = 0x5544_2020usize;
        let pso_b = 0x5544_2021usize;
        let gfx_sig = 0x5544_3001usize;
        let cs_sig = 0x5544_3002usize;
        let slope_bias = DepthBias::new(0.0, 0.0, -2.0);

        device_x::forget_base(pso_a);
        device_x::forget_base(pso_b);
        device_x::note_dynamic_depth_bias_pso(pso_a, DepthBias::ZERO);
        device_x::note_dynamic_depth_bias_pso(pso_b, DepthBias::ZERO);

        crate::hle::d3d12x::bind::note_indirect_signature(
            gfx_sig,
            crate::hle::d3d12x::bind::IndirectSignatureInfo::from_layout(false, false, 16, false)
                .with_arg_types(1u16 << (D3D12_INDIRECT_ARGUMENT_TYPE_DRAW.0 as u16)),
        );
        crate::hle::d3d12x::bind::note_indirect_signature(
            cs_sig,
            crate::hle::d3d12x::bind::IndirectSignatureInfo::from_layout(true, false, 12, true)
                .with_arg_types(1u16 << (D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0 as u16)),
        );

        unsafe {
            on_create(list_ptr, alloc, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

            // 1. Active override on pso_a survives indirect_guard + ABI restore on the SAME guest PSO:
            //    compute ExecuteIndirect must NOT emit RSSetDepthBias; graphics ExecuteIndirect MUST.
            real::native_set_pipeline_state(list_ptr, pso_a);
            on_set_pipeline_state(list_ptr, pso_a);
            set_depth_bias_x(list_ptr, 0, 0.0, -2.0, 1);
            assert_eq!(*log.lock().unwrap(), vec![(list_key, slope_bias)]);

            real::note_native_pso_bind(list_ptr);
            real::native_execute_indirect(list_ptr, cs_sig, 1, 0, 0, 0, 0);
            assert_eq!(
                log.lock().unwrap().len(),
                1,
                "compute ExecuteIndirect must not invoke prepare_draw / RSSetDepthBias"
            );
            real::native_execute_indirect(list_ptr, gfx_sig, 1, 0, 0, 0, 0);
            assert_eq!(
                *log.lock().unwrap(),
                vec![(list_key, slope_bias), (list_key, slope_bias)],
                "graphics ExecuteIndirect must resync dynamic depth bias after indirect_guard / ABI PSO restore"
            );

            // 2. Guest SetPipelineState to pso_b clears the prior PSO's RSSetDepthBiasX override
            //    back to pso_b's baked static bias (ZERO), and binding a third PSO (pso_c) without
            //    a new RSSetDepthBiasX MUST preserve `cleared_bias_on_pso_switch` until the draw
            //    (A(bias) -> B -> C -> draw).
            let pso_c = 0x0000_7357_B1A5_0033usize;
            device_x::note_dynamic_depth_bias_pso(pso_c, DepthBias::ZERO);
            real::native_set_pipeline_state(list_ptr, pso_b);
            on_set_pipeline_state(list_ptr, pso_b);
            real::native_set_pipeline_state(list_ptr, pso_c);
            on_set_pipeline_state(list_ptr, pso_c);
            LISTS
                .with_if_present(list_key, |s| {
                    assert_eq!(s.depth_bias, None);
                    assert_eq!(s.native_bias, DepthBias::ZERO);
                    assert!(
                        s.bindings.cleared_bias_on_pso_switch,
                        "second PSO switch C must preserve cleared_bias_on_pso_switch from A(bias) -> B"
                    );
                })
                .unwrap();
            let before_draws_after_clear = DRAWS_AFTER_PSO_CLEARED_BIAS.load(Ordering::Relaxed);
            prepare_draw(list_ptr);
            assert!(
                DRAWS_AFTER_PSO_CLEARED_BIAS.load(Ordering::Relaxed) > before_draws_after_clear,
                "A(bias) -> B -> C -> draw must be counted by DRAWS_AFTER_PSO_CLEARED_BIAS"
            );
            assert_eq!(
                log.lock().unwrap().len(),
                2,
                "guest SetPipelineState must clear prior PSO override instead of leaking -2.0 onto pso_b/pso_c"
            );
            assert_eq!(fake.pso_calls.load(Ordering::Relaxed), 3);
            assert_eq!(fake.ei_calls.load(Ordering::Relaxed), 2);
            device_x::forget_base(pso_c);
        }

        device_x::forget_base(pso_a);
        device_x::forget_base(pso_b);
        on_release(list_key);
        crate::hle::d3d12x::bind::remove_state_for_test(list_ptr);
        crate::hle::d3d12x::alloc_pool::forget_list(list_key);
        unsafe { crate::hle::d3d12x::alloc_pool::forget(alloc) };
    }

    #[test]
    fn int_depth_bias_static_and_dynamic_parity_across_depth_formats() {
        // Verify `depth_bias as f32` preserves exact integer parity with static
        // `D3D12_RASTERIZER_DESC::DepthBias` (INT) for typical D16/D24/D32 bias values.
        for &(int_bias, clamp, slope) in &[
            (0i32, 0.0f32, 0.0f32),
            (-1, 0.0, -1.0),
            (1, 0.0, 1.0),
            (-64, 0.01, -2.0),
            (1000, -0.05, 1.5),
            (-100_000, 0.0, 0.0),
            (100_000, 0.25, 3.5),
        ] {
            let dyn_bias = DepthBias::new(int_bias as f32, clamp, slope);
            let mut desc = [0u8; 0x290];
            dyn_bias.patch_desc(&mut desc);
            let roundtrip = DepthBias::from_desc(&desc);
            assert_eq!(roundtrip, dyn_bias, "static/dynamic parity mismatch for bias={int_bias}");
            assert_eq!(dyn_bias.depth_bias(), int_bias as f32);
            assert_eq!(dyn_bias.depth_bias_clamp(), clamp);
            assert_eq!(dyn_bias.slope_scaled_depth_bias(), slope);
        }
    }
}

//! Binding UCL's shader ABI for a draw or dispatch: root signature, io, views; folded group counts.
use super::*;

/// A dispatch of `x` × `y` × `z` groups as D3D12 takes it: (the count for
/// `recomp::IO_GROUP_LIMIT` – 0: not folded –, the groups to dispatch). More than 65 535 in X
/// with 1 in Y is folded into Y; any other count past 65 535 is clamped (logged once).
pub(in crate::hle::d3d12x) fn fold(x: u32, y: u32, z: u32) -> (u32, [u32; 3]) {
    let (limit, groups) = fold_counts(x, y, z);
    if limit == 0 && groups != [x, y, z] {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 4 {
            if left_out([x, y, z], groups) {
                crate::xlog_warn!("D3D12.X: a dispatch of {x}x{y}x{z} groups is left out: more groups than a dispatch may have (UCL_INDIRECT_MAX_GROUPS)");
            } else {
                crate::xlog_warn!("D3D12.X: a dispatch of {x}x{y}x{z} groups cannot be folded – clamped to 65535 a dimension");
            }
        }
    }
    (limit, groups)
}

/// Whether `fold_counts` left a dispatch of `asked` groups out (it gave no groups for counts
/// that had some).
pub(super) fn left_out(asked: [u32; 3], groups: [u32; 3]) -> bool {
    groups == [0, 0, 0] && asked.iter().all(|&n| n != 0)
}

/// `fold` without its log line (for a caller that says it with the program)
pub(super) fn fold_counts(x: u32, y: u32, z: u32) -> (u32, [u32; 3]) {
    fold_counts_within(x, y, z, super::super::indirect_guard::max_groups())
}

/// `fold_counts` with `most`, the groups in all a dispatch that needs folding or clamping may
/// still run (`indirect_guard`'s bound). Counts D3D12 takes pass as they are, whatever their
/// product. Past them, more groups than that are counts no title asks for – where the counts
/// should be lies something else: 1 065 353 216, the bits of 1.0f, is 16 257 rows of 65 535
/// groups once folded, and 70 000 x 70 000 x 16 clamped is still 68 thousand million – and
/// nothing runs: such a dispatch kept an NVIDIA GPU busy until the driver reset the device.
pub(super) fn fold_counts_within(x: u32, y: u32, z: u32, most: u32) -> (u32, [u32; 3]) {
    use crate::gpu::recomp::FOLD_X;
    if x <= FOLD_X && y <= 65_535 && z <= 65_535 {
        return (0, [x, y, z]);
    }
    let (limit, groups) =
        if y == 1 && z <= 65_535 && x.div_ceil(FOLD_X) <= 65_535 { (x, [FOLD_X, x.div_ceil(FOLD_X), z]) } else { (0, [x.min(65_535), y.min(65_535), z.min(65_535)]) };
    // (a folded dispatch has up to one row of groups more than the console's count; the bound in
    // 32 bits, as `clamp`'s pass takes it)
    if groups.iter().map(|&n| n as u64).product::<u64>() > most.saturating_add(FOLD_X) as u64 {
        return (0, [0, 0, 0]);
    }
    (limit, groups)
}

/// What a bind on UCL's ABI set on a list, for setting it again after other work in between
/// (`rebind`), and the GPU address of its `io`.
pub(in crate::hle::d3d12x) struct Bound {
    pub(super) rs: ID3D12RootSignature,
    pub(super) views: [u64; 6],
    /// the title's pipeline and the PC pipeline bound for it (held)
    pub(super) original: usize,
    pub(super) pso: ID3D12PipelineState,
    pub io: u64,
}

/// Decision returned by [`AbiRootBindPlan::plan_and_update`] telling `set_abi_roots` which PC
/// calls to emit (slots 0 and 1 are always bound).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AbiRootBindPlan {
    pub(super) bind_rs: bool,
    /// Bitmask of static UMA window slots `k in 0..4` (root UAV slots `2..6`) to bind.
    pub(super) window_mask: u8,
}

impl AbiRootBindPlan {
    pub(super) const FULL: Self = Self { bind_rs: true, window_mask: 0b1111 };

    /// Plan minimal PC root-signature / static UMA window binds and update `cache` in place.
    #[inline]
    pub(super) fn plan_and_update(
        cache: &mut CachedPcRootState,
        rs_raw: usize,
        windows: [u64; 4],
    ) -> Self {
        if rs_raw == 0 || cache.rs != rs_raw || !cache.windows_valid {
            *cache = CachedPcRootState {
                rs: rs_raw,
                windows,
                windows_valid: rs_raw != 0,
            };
            return Self::FULL;
        }
        let mut window_mask = 0u8;
        for (k, &va) in windows.iter().enumerate() {
            if cache.windows[k] != va {
                cache.windows[k] = va;
                window_mask |= 1u8 << k;
            }
        }
        Self { bind_rs: false, window_mask }
    }
}

/// The binding a bind on UCL's ABI made, set on `list` (`this`) again.
pub(in crate::hle::d3d12x) unsafe fn rebind(this: *mut c_void, list: &ID3D12GraphicsCommandList, b: &Bound, gfx: bool) {
    set_abi_roots(list, b, gfx);
    // (past the hook of a title's SetPipelineState: the pipeline was resolved at the bind)
    let pso_raw = b.pso.as_raw() as usize;
    super::super::real::bind_pipeline_exact(this, b.original, pso_raw);
    set_pc_bound_pso_if_present(this, pso_raw);
}

#[inline]
unsafe fn set_abi_roots_raw(
    list: &ID3D12GraphicsCommandList,
    rs: &ID3D12RootSignature,
    views: [u64; 6],
    pso_raw: usize,
    gfx: bool,
    plan: AbiRootBindPlan,
) {
    if gfx {
        if plan.bind_rs {
            list.SetGraphicsRootSignature(rs);
        }
        list.SetGraphicsRootUnorderedAccessView(0, views[0]);
        list.SetGraphicsRootUnorderedAccessView(1, views[1]);
        if plan.window_mask != 0 {
            for k in 0..4 {
                if (plan.window_mask & (1u8 << k)) != 0 {
                    list.SetGraphicsRootUnorderedAccessView((2 + k) as u32, views[2 + k]);
                }
            }
        }
    } else {
        if plan.bind_rs {
            list.SetComputeRootSignature(rs);
        }
        list.SetComputeRootUnorderedAccessView(0, views[0]);
        list.SetComputeRootUnorderedAccessView(1, views[1]);
        if plan.window_mask != 0 {
            for k in 0..4 {
                if (plan.window_mask & (1u8 << k)) != 0 {
                    list.SetComputeRootUnorderedAccessView((2 + k) as u32, views[2 + k]);
                }
            }
        }
        super::super::real::dispatch_chain::set_unused_roots(list, pso_raw, views[0]);
    }
}

#[inline]
unsafe fn set_abi_roots_planned(
    list: &ID3D12GraphicsCommandList,
    b: &Bound,
    gfx: bool,
    plan: AbiRootBindPlan,
) {
    set_abi_roots_raw(list, &b.rs, b.views, b.pso.as_raw() as usize, gfx, plan);
}

/// A bind's root signature and its six root views (`io`, res, the four memory windows), skipping
/// redundant `Set*RootSignature` and unchanged static UMA window binds (`views[2..6]`) when the
/// list is tracked in `STATES` and already has the same PC root signature bound.
pub(super) unsafe fn set_abi_roots(list: &ID3D12GraphicsCommandList, b: &Bound, gfx: bool) {
    let rs_raw = b.rs.as_raw() as usize;
    let windows = [b.views[2], b.views[3], b.views[4], b.views[5]];
    let plan = with_if_present(list.as_raw(), |s| {
        let cache = if gfx { &mut s.pc_root_gfx } else { &mut s.pc_root_compute };
        AbiRootBindPlan::plan_and_update(cache, rs_raw, windows)
    })
    .unwrap_or(AbiRootBindPlan::FULL);
    set_abi_roots_planned(list, b, gfx, plan);
}

/// UCL's ABI for a translated pipeline: its root signature, the user SGPRs (`io`, the kept
/// arguments the console's way – compute or graphics) and the argument table in unified
/// memory, u1 res, u2… the memory windows; then the pipeline. The list's arguments and its
/// pieces of unified memory are taken under one lock.
#[cfg(test)]
pub(super) struct PreparedAbiState {
    pub(super) layout: Option<Arc<Layout>>,
    pub(super) args: Vec<u8>,
    pub(super) inline: usize,
    pub(super) table_at: usize,
    pub(super) io_at: usize,
    pub(super) res_at: usize,
    pub(super) allocator: usize,
}

#[cfg(test)]
pub(super) fn prepare_abi_state(
    this: *mut c_void,
    u: &crate::gpu::uma::Uma,
    gfx: bool,
    user_sgprs: Option<u32>,
) -> Result<PreparedAbiState, String> {
    // 32-bit console addresses: window 0; pieces of the list's arena (not a 64 KiB grain each)
    let full = |asked: usize| {
        note_arena_full(u, asked);
        "unified memory is full".to_string()
    };
    with(this, |state| {
        let (layout, args) = if gfx {
            (state.layout_gfx.clone(), state.args_gfx.clone())
        } else {
            (state.layout.clone(), state.args.clone())
        };
        let inline = layout
            .as_ref()
            .map_or(0, |layout| if gfx { layout.inline_gfx } else { console_list::inline_for(layout, user_sgprs) } as usize)
            .min(args.len());
        let table_bytes = (args.len() - inline).max(16);
        let table_at = state.arena.take(u, table_bytes, 256, &mut state.uma)
            .ok_or_else(|| full(table_bytes))? as usize;
        let io_bytes = crate::gpu::recomp::KERNEL_SGPRS * std::mem::size_of::<u32>();
        let io_at = state.arena.take(u, io_bytes, 256, &mut state.uma).ok_or_else(|| full(io_bytes))? as usize;
        let res_at = state.arena.take(u, 256, 256, &mut state.uma).ok_or_else(|| full(256))? as usize;
        Ok(PreparedAbiState { layout, args, inline, table_at, io_at, res_at, allocator: state.allocator })
    })
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn fill_abi_io_into(
    io: &mut [u32; crate::gpu::recomp::KERNEL_SGPRS],
    layout: Option<&Layout>,
    args: &[u8],
    table_at: usize,
    gfx: bool,
    user_sgprs: Option<u32>,
    uma_base: usize,
    heaps: [u32; 2],
    limits: [u32; 3],
    groups: Option<[u32; 3]>,
    group_limit: u32,
    quad_mask_inv: u64,
) {
    match layout {
        Some(layout) if gfx => console_list::fill_user_data_gfx(layout, args, table_at as u64, heaps, io),
        Some(layout) => console_list::fill_user_data_for(layout, user_sgprs, args, table_at as u64, heaps, io),
        None => {
            io[0] = table_at as u32;
            io[1] = (table_at >> 32) as u32;
        }
    }
    io[crate::gpu::recomp::IO_UMA_BASE_HI] = (uma_base >> 32) as u32;
    if let Some(groups) = groups.filter(|_| dispatch_loop_budget_wanted()) {
        io[crate::gpu::recomp::IO_LOOP_BUDGET] = crate::gpu::recomp::dispatch_loop_budget(groups);
    }
    io[crate::gpu::recomp::IO_GROUP_LIMIT] = group_limit;
    if gfx {
        io[crate::gpu::recomp::IO_QUAD_SAMPLE_MASK_LO] = quad_mask_inv as u32;
        io[crate::gpu::recomp::IO_QUAD_SAMPLE_MASK_HI] = (quad_mask_inv >> 32) as u32;
    } else {
        for (k, limit) in limits.into_iter().enumerate() {
            io[crate::gpu::recomp::IO_THREAD_LIMIT[k]] = limit;
        }
    }
}

/// The user SGPRs of a bind (`io`). `groups`: the thread groups of a dispatch whose counts are
/// known here (`IO_LOOP_BUDGET`: the console's, also when folded). `group_limit`: a folded
/// dispatch's group count in X (`recomp::IO_GROUP_LIMIT`), 0 for any other. `limits`: a
/// `DispatchX` with thread dimensions' thread counts (`IO_THREAD_LIMIT`, compute only).
#[cfg_attr(all(not(test), target_endian = "little"), allow(dead_code))]
pub(super) fn prepared_abi_io(
    layout: Option<&Layout>, args: &[u8], table_at: usize, gfx: bool,
    user_sgprs: Option<u32>, uma_base: usize, heaps: [u32; 2], limits: [u32; 3],
    groups: Option<[u32; 3]>, group_limit: u32,
) -> [u32; crate::gpu::recomp::KERNEL_SGPRS] {
    prepared_abi_io_with_quad_mask(layout, args, table_at, gfx, user_sgprs, uma_base, heaps, limits, groups, group_limit, 0)
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(all(not(test), target_endian = "little"), allow(dead_code))]
pub(super) fn prepared_abi_io_with_quad_mask(
    layout: Option<&Layout>, args: &[u8], table_at: usize, gfx: bool,
    user_sgprs: Option<u32>, uma_base: usize, heaps: [u32; 2], limits: [u32; 3],
    groups: Option<[u32; 3]>, group_limit: u32, quad_mask_inv: u64,
) -> [u32; crate::gpu::recomp::KERNEL_SGPRS] {
    let mut io = [0u32; crate::gpu::recomp::KERNEL_SGPRS];
    fill_abi_io_into(&mut io, layout, args, table_at, gfx, user_sgprs, uma_base, heaps, limits, groups, group_limit, quad_mask_inv);
    io
}

/// Write the full shader `io` buffer (`io.len() * 4` little-endian bytes) to `dst`.
///
/// Takes `&[u32]` and computes `io.len() * size_of::<u32>()` (never `size_of_val(&vec)`) while
/// copying through `*mut u8` so no alignment assumption is made on `dst`.
pub(super) unsafe fn write_abi_io(io: &[u32], dst: *mut u8) {
    debug_assert_eq!(io.len(), crate::gpu::recomp::KERNEL_SGPRS);
    #[cfg(target_endian = "little")]
    std::ptr::copy_nonoverlapping(
        io.as_ptr() as *const u8,
        dst,
        io.len() * std::mem::size_of::<u32>(),
    );
    #[cfg(not(target_endian = "little"))]
    {
        for (k, word) in io.iter().enumerate() {
            let bytes = word.to_le_bytes();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(k * 4), 4);
        }
    }
}

// A snapshot can outlive the lock that protected its arguments. Ownership of the
// bytes passes through the return value; no borrow of State or TLS survives a call.
thread_local! {
    static ABI_SPARE: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
}
const ABI_SPARE_LIMIT: usize = 1024;

pub(super) struct AbiBytes(Vec<u8>);
impl AbiBytes {
    #[inline]
    fn copy(src: &[u8]) -> Self {
        if src.is_empty() || src.len() > ABI_SPARE_LIMIT {
            return Self(src.to_vec());
        }
        let mut v = ABI_SPARE.try_with(|s| s.take()).unwrap_or_default();
        v.clear();
        v.extend_from_slice(src);
        Self(v)
    }
}
impl std::ops::Deref for AbiBytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        &self.0
    }
}
impl Drop for AbiBytes {
    #[inline]
    fn drop(&mut self) {
        if self.0.capacity() != 0 && self.0.capacity() <= ABI_SPARE_LIMIT {
            let _ = ABI_SPARE.try_with(|s| {
                let mut old = s.take();
                if self.0.capacity() > old.capacity() {
                    std::mem::swap(&mut self.0, &mut old);
                }
                s.set(old);
            });
        }
    }
}

#[inline]
fn take_abi_args(state: &State, gfx: bool) -> (Option<Arc<Layout>>, AbiBytes) {
    if gfx {
        (state.layout_gfx.clone(), AbiBytes::copy(&state.args_gfx))
    } else {
        (state.layout.clone(), AbiBytes::copy(&state.args))
    }
}

/// Result of preparing one ABI bind while holding `BindEntry::state`.
pub(super) struct LockedAbiPrep {
    pub(super) io_at: usize,
    pub(super) res_at: usize,
    pub(super) allocator: usize,
    pub(super) note_shared_view_use: bool,
    pub(super) bind_pso: bool,
    pub(super) root_plan: AbiRootBindPlan,
    pub(super) diag: Option<(Option<Arc<Layout>>, AbiBytes)>,
    pub(super) table_cache_miss: Option<u64>,
    pub(super) wanted_uavs: SmallRootViews<8>,
}

/// Resolve the 4 static UMA window VAs (`views[2..6]`) and a bitmask of any missing checked
/// windows (only populated when `check_va` is true, so diagnostics can be reported outside locks).
#[inline]
pub(super) fn resolve_abi_windows(u: &crate::gpu::uma::Uma, first: u64, check_va: bool) -> ([u64; 4], u8) {
    let mut win_vas = [first; 4];
    let mut missing_mask = 0u8;
    // (every window slot gets a buffer: direct DXIL compute reads all four, `with_mem_raw_loads`)
    let checked_windows = if check_va { u.shader_windows().min(4) } else { 0 };
    if first == 0 {
        let win_va = super::super::real::uma_window_va(0).filter(|&v| v != 0);
        if win_va.is_none() && 0 < checked_windows {
            missing_mask |= 1u8;
        }
        win_vas[0] = win_va.unwrap_or(first);
    }
    for k in 1..4 {
        let win_va = super::super::real::uma_window_va(k).filter(|&v| v != 0);
        if win_va.is_none() && k < checked_windows {
            missing_mask |= 1u8 << k;
        }
        win_vas[k] = win_va.unwrap_or(first);
    }
    (win_vas, missing_mask)
}

pub(super) fn note_missing_abi_windows(
    u: &crate::gpu::uma::Uma,
    first: u64,
    missing_mask: u8,
    abi_site: super::super::va_checks::Site,
    list: usize,
    pso: usize,
) {
    for k in 0..4 {
        if (missing_mask & (1u8 << k)) != 0 {
            super::super::va_checks::note(abi_site, super::super::va_checks::Reason::WindowMissing, || {
                super::super::va_checks::Detail {
                    console: u.window(k).0 as u64,
                    pc: first,
                    bytes: 0,
                    cover: super::super::va_checks::Cover::Window {
                        k,
                        buf: u.buffer_size(k) as u64,
                        room: 0,
                    },
                    list,
                    label: super::super::va_checks::pso_label(pso),
                    cause: None,
                }
            });
        }
    }
}

/// Allocate / reuse UMA ABI buffers, write `io`, collect view-want addresses, and plan minimal PC
/// root binds while holding `&mut State`.
///
/// `res_at` (`u1`) is allocated and zeroed ONCE per command-list recording (`s.cached_res_at`):
/// translated Compute / Vertex / Pixel / rect-list-GS shaders bound on this path never read or
/// write `u1` (`dxil::kernel` omits `u1` altogether for Compute/VS/PS; HLSL emits `res.Store`/
/// `res.Load` solely in test-runner `Mode::Kernel` and two-pass `Mode::Mesh`/`Mode::Geometry`,
/// which bind dedicated record buffers via `two_pass_stages`). Keeping a valid zeroed dummy VA in
/// `u1` prevents NVIDIA root-UAV prefetch faults without burning 256 B of UMA per draw/dispatch.
///
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AbiBindMode {
    Compute,
    Graphics,
    DirectMesh,
}

impl AbiBindMode {
    fn is_gfx(self) -> bool {
        matches!(self, Self::Graphics | Self::DirectMesh)
    }
}

unsafe fn arena_table_for_gfx_slot(
    cached: &mut Option<CachedTable>,
    inline: usize,
    args_gfx: &[u8],
    u: &crate::gpu::uma::Uma,
    arena: &mut crate::gpu::uma::Arena,
    uma: &mut Vec<usize>,
) -> Result<usize, usize> {
    let args_len = args_gfx.len();
    match *cached {
        Some(c) if c.inline == inline && c.args_len == args_len => Ok(c.table_at),
        _ => {
            let table_bytes = (args_len - inline).max(16);
            let p = arena.take(u, table_bytes, 256, uma).ok_or(table_bytes)?;
            let spill = &args_gfx[inline..];
            if !spill.is_empty() {
                std::ptr::copy_nonoverlapping(spill.as_ptr(), p, spill.len());
            }
            let addr = p as usize;
            *cached = Some(CachedTable { inline, args_len, table_at: addr });
            Ok(addr)
        }
    }
}

#[inline]
fn fill_direct_mesh_ms_io(
    io: &mut [u32; crate::gpu::recomp::KERNEL_SGPRS],
    layout: Option<&Layout>,
    args_gfx: &[u8],
    ms_table_at: usize,
    heaps: [u32; 2],
    dims: Option<[u32; 3]>,
) {
    let dst = &mut io[crate::gpu::recomp::IO_DIRECT_MS_USER_BASE
        ..crate::gpu::recomp::IO_DIRECT_MS_USER_BASE + crate::gpu::recomp::IO_DIRECT_MS_USER_WORDS];
    match layout {
        Some(l) => console_list::fill_user_data_ms(l, args_gfx, ms_table_at as u64, heaps, dst),
        None => {
            dst[8] = ms_table_at as u32;
            dst[9] = (ms_table_at >> 32) as u32;
        }
    }
    if let Some([x, y, _]) = dims {
        io[crate::gpu::recomp::IO_DIRECT_MS_DIM_X] = x;
        io[crate::gpu::recomp::IO_DIRECT_MS_DIM_XY] = x.saturating_mul(y);
    }
}

/// Returns `Ok(None)` when `set_heap.is_none() && !s.heap_bound`, and `Err(asked_bytes)` when the
/// recording's UMA arena is full so the caller can log outside the lock.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn prepare_abi_bind_locked(
    s: &mut State,
    u: &crate::gpu::uma::Uma,
    gfx: bool,
    user_sgprs: Option<u32>,
    rs_raw: usize,
    win_vas: [u64; 4],
    limits: [u32; 3],
    groups: Option<[u32; 3]>,
    group_limit: u32,
    span: (u64, u64),
    vw_gen: (u64, u64),
    check_va: bool,
    any_superseded: bool,
    set_heap: Option<super::super::list_x::EnsureViewHeapResult>,
    root: usize,
    pso_raw: usize,
    out_views: &mut SmallU64<16>,
) -> Result<Option<LockedAbiPrep>, usize> {
    prepare_abi_bind_mode_locked(
        s,
        u,
        if gfx { AbiBindMode::Graphics } else { AbiBindMode::Compute },
        user_sgprs,
        rs_raw,
        win_vas,
        limits,
        groups,
        group_limit,
        span,
        vw_gen,
        check_va,
        any_superseded,
        set_heap,
        root,
        pso_raw,
        out_views,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn prepare_abi_bind_mode_locked(
    s: &mut State,
    u: &crate::gpu::uma::Uma,
    mode: AbiBindMode,
    user_sgprs: Option<u32>,
    rs_raw: usize,
    win_vas: [u64; 4],
    limits: [u32; 3],
    groups: Option<[u32; 3]>,
    group_limit: u32,
    span: (u64, u64),
    vw_gen: (u64, u64),
    check_va: bool,
    any_superseded: bool,
    set_heap: Option<super::super::list_x::EnsureViewHeapResult>,
    root: usize,
    pso_raw: usize,
    out_views: &mut SmallU64<16>,
) -> Result<Option<LockedAbiPrep>, usize> {
    let gfx = mode.is_gfx();
    let shared_view_bound = match set_heap {
        Some(res) => {
            if res.cacheable {
                s.heap_bound = true;
                s.shared_view_bound = res.shared_view_bound;
            }
            res.shared_view_bound
        }
        None => {
            if !s.heap_bound {
                return Ok(None);
            }
            s.shared_view_bound
        }
    };
    let table_at = if gfx {
        let inline = s.layout_gfx.as_ref().map_or(0, |l| l.inline_gfx as usize).min(s.args_gfx.len());
        arena_table_for_gfx_slot(&mut s.cached_table_gfx, inline, &s.args_gfx, u, &mut s.arena, &mut s.uma)?
    } else {
        let inline = s
            .layout
            .as_ref()
            .map_or(0, |l| console_list::inline_for(l, user_sgprs) as usize)
            .min(s.args.len());
        arena_table_for_gfx_slot(&mut s.cached_table, inline, &s.args, u, &mut s.arena, &mut s.uma)?
    };
    let ms_table_at = if mode == AbiBindMode::DirectMesh {
        let ms_inline = s.layout_gfx.as_ref().map_or(0, |l| l.inline_ms as usize).min(s.args_gfx.len());
        Some(arena_table_for_gfx_slot(&mut s.cached_table_ms, ms_inline, &s.args_gfx, u, &mut s.arena, &mut s.uma)?)
    } else {
        None
    };
    let io_bytes = crate::gpu::recomp::KERNEL_SGPRS * std::mem::size_of::<u32>();
    let io_at = s.arena.take(u, io_bytes, 256, &mut s.uma).ok_or(io_bytes)? as usize;
    let res_at = if s.cached_res_at != 0 {
        s.cached_res_at
    } else {
        let p = s.arena.take(u, 256, 256, &mut s.uma).ok_or(256usize)? as usize;
        std::ptr::write_bytes(p as *mut u8, 0, 256);
        s.cached_res_at = p;
        p
    };
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `s.arena.take(u, io_bytes, 256, ...)` returns a 256-byte-aligned exclusive slot
        // of `KERNEL_SGPRS * 4` bytes in write-back UMA RAM. Filling directly in place avoids a
        // 512-byte stack zero-init + 512-byte memcpy on every draw and dispatch.
        debug_assert_eq!(io_at % std::mem::align_of::<u32>(), 0);
        let io = &mut *(io_at as *mut [u32; crate::gpu::recomp::KERNEL_SGPRS]);
        io.fill(0);
        if gfx {
            let io_groups = if mode == AbiBindMode::DirectMesh { None } else { groups };
            fill_abi_io_into(io, s.layout_gfx.as_deref(), &s.args_gfx, table_at, true, user_sgprs, u.base(), s.heaps, limits, io_groups, group_limit, s.quad_sample_mask_inv);
            if let Some(ms_at) = ms_table_at {
                fill_direct_mesh_ms_io(io, s.layout_gfx.as_deref(), &s.args_gfx, ms_at, s.heaps, groups);
            }
        } else {
            fill_abi_io_into(io, s.layout.as_deref(), &s.args, table_at, false, user_sgprs, u.base(), s.heaps, limits, groups, group_limit, 0);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut io = if gfx {
            let io_groups = if mode == AbiBindMode::DirectMesh { None } else { groups };
            prepared_abi_io_with_quad_mask(s.layout_gfx.as_deref(), &s.args_gfx, table_at, true, user_sgprs, u.base(), s.heaps, limits, io_groups, group_limit, s.quad_sample_mask_inv)
        } else {
            prepared_abi_io(s.layout.as_deref(), &s.args, table_at, false, user_sgprs, u.base(), s.heaps, limits, groups, group_limit)
        };
        if let Some(ms_at) = ms_table_at {
            fill_direct_mesh_ms_io(&mut io, s.layout_gfx.as_deref(), &s.args_gfx, ms_at, s.heaps, groups);
        }
        write_abi_io(&io, io_at as *mut u8);
    }
    let mut wanted_uavs = SmallRootViews::<8>::new();
    collect_want_views_and_uavs_locked(
        s,
        gfx,
        span,
        vw_gen,
        super::super::gpu_view_demand::Path::RootView,
        out_views,
        &mut wanted_uavs,
    );
    let table_cache_miss = if record_table_targets_enabled() {
        let view_gen = super::super::console_heap::view_write_gen();
        let (layout_ref, args_ref, cache_ref) = if gfx {
            (s.layout_gfx.as_deref(), s.args_gfx.as_slice(), &s.table_targets_gfx)
        } else {
            (s.layout.as_deref(), s.args.as_slice(), &s.table_targets_compute)
        };
        let (lp, hh) = table_offsets_key(layout_ref, args_ref);
        if lp == 0 {
            None
        } else if cache_ref.matches(lp, hh, view_gen) {
            TABLE_TARGET_HITS.fetch_add(1, Ordering::Relaxed);
            None
        } else {
            Some(view_gen)
        }
    } else {
        None
    };
    let diag = (check_va || any_superseded || table_cache_miss.is_some() || super::super::unbound_write_check::on()).then(|| take_abi_args(s, gfx));
    let cache = if gfx { &mut s.pc_root_gfx } else { &mut s.pc_root_compute };
    let root_plan = AbiRootBindPlan::plan_and_update(cache, rs_raw, win_vas);
    let note_shared_view_use = shared_view_bound
        && !s.shared_view_noted
        && super::super::vram::srv_tracking_enabled();
    if note_shared_view_use {
        s.shared_view_noted = true;
    }
    let bind_pso = if root == 0 {
        if pso_raw != 0
            && (s.pc_bound_pso == pso_raw
                || (s.pc_bound_derived_for_base == pso_raw && s.pc_bound_pso != 0))
        {
            false
        } else {
            s.pc_bound_pso = pso_raw;
            s.pc_bound_derived_for_base = 0;
            true
        }
    } else {
        false
    };
    Ok(Some(LockedAbiPrep {
        io_at,
        res_at,
        allocator: s.allocator,
        note_shared_view_use,
        bind_pso,
        root_plan,
        diag,
        table_cache_miss,
        wanted_uavs,
    }))
}

/// Complete an ABI bind after releasing `BindEntry::state` without cloning `ID3D12RootSignature`
/// or `ID3D12PipelineState` COM handles.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn finish_abi_bind_borrowed_with_gen(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    u: &crate::gpu::uma::Uma,
    original: usize,
    pso: usize,
    gfx: bool,
    root: usize,
    rs_raw: usize,
    first: u64,
    win_vas: [u64; 4],
    prep: LockedAbiPrep,
    wanted_views: &SmallU64<16>,
    vw_gen: (u64, u64),
    check_va: bool,
    any_superseded: bool,
) -> Result<[u64; 6], String> {
    let rs_ptr = rs_raw as *mut c_void;
    let rs = ID3D12RootSignature::from_raw_borrowed(&rs_ptr).ok_or("root signature")?;
    let abi_site = if gfx { super::super::va_checks::Site::AbiGfx } else { super::super::va_checks::Site::AbiCompute };
    if let Some((layout, args)) = prep.diag {
        if check_va {
            check_root_views(layout.as_deref(), &args, super::super::va_checks::Site::TranslatedRootAbi, this as usize, pso);
        }
        scan_table_targets_and_superseded(this, u, gfx, layout.as_deref(), &args, prep.table_cache_miss, any_superseded);
        if super::super::unbound_write_check::on() {
            note_table_uavs_for_diag(this, u, layout.as_deref(), &args, pso);
        }
    }
    for &va in wanted_views.as_slice() {
        super::super::gpu_view_demand::want_with_gen(super::super::gpu_view_demand::Path::RootView, va, ROOT_VIEW_BYTES, vw_gen);
    }
    if !prep.wanted_uavs.as_slice().is_empty() {
        want_root_uav_bindings(
            prep.wanted_uavs.as_slice(),
            super::super::gpu_view_demand::Path::RootView,
            vw_gen,
        );
    }
    let w0_base = u.base();
    let w0_size = u.buffer_size(0);
    let va = |p: usize| {
        if first != 0 && p >= w0_base {
            let off = p - w0_base;
            if off < w0_size {
                return first + off as u64;
            }
        }
        match super::super::real::uma_va_of(p) {
            Some(v) => v,
            None => {
                super::super::va_checks::note(abi_site, super::super::va_checks::Reason::IoFallback, || super::super::va_checks::Detail {
                    console: p as u64,
                    pc: first,
                    bytes: 256,
                    cover: super::super::va_checks::Cover::None,
                    list: this as usize,
                    label: super::super::va_checks::pso_label(pso),
                    cause: None,
                });
                first
            }
        }
    };
    let views = [va(prep.io_at), va(prep.res_at), win_vas[0], win_vas[1], win_vas[2], win_vas[3]];
    set_abi_roots_raw(list, rs, views, pso, gfx, prep.root_plan);
    if root == 0 && prep.bind_pso {
        super::super::real::bind_pipeline_exact(this, original, pso);
    }
    if prep.note_shared_view_use {
        super::super::list_x::note_shared_view_heap_use(this);
    }
    Ok(views)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn finish_abi_bind_borrowed(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    u: &crate::gpu::uma::Uma,
    original: usize,
    pso: usize,
    gfx: bool,
    root: usize,
    rs_raw: usize,
    first: u64,
    win_vas: [u64; 4],
    prep: LockedAbiPrep,
    wanted_views: &SmallU64<16>,
    check_va: bool,
    any_superseded: bool,
) -> Result<[u64; 6], String> {
    let vw_gen = if wanted_views.as_slice().is_empty() && prep.wanted_uavs.as_slice().is_empty() {
        (0, 0)
    } else {
        super::super::gpu_view_demand::generation()
    };
    finish_abi_bind_borrowed_with_gen(
        this, list, u, original, pso, gfx, root, rs_raw, first, win_vas, prep, wanted_views, vw_gen,
        check_va, any_superseded,
    )
}

/// Bind a translated graphics pipeline on UCL's ABI without cloning `ID3D12RootSignature` or
/// `ID3D12PipelineState` (used by `graphics_bound_borrowed` slow paths).
pub(super) unsafe fn bind_abi_graphics_borrowed(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    original: usize,
    pso: usize,
) -> Result<(), String> {
    bind_abi_graphics_mode_borrowed(this, list, original, pso, AbiBindMode::Graphics, None)
}

/// Bind a direct 1-pass `ms_6_6` + `ps_6_6` pipeline on UCL's ABI, populating PS user data in
/// `io[0..34]`, MS user data in `io[40..74]`, and optional 3D dispatch strides (`dims`) in
/// `io[IO_DIRECT_MS_DIM_X..=IO_DIRECT_MS_DIM_XY]`.
pub(super) unsafe fn bind_abi_direct_mesh_borrowed(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    original: usize,
    pso: usize,
    dims: Option<[u32; 3]>,
) -> Result<(), String> {
    bind_abi_graphics_mode_borrowed(this, list, original, pso, AbiBindMode::DirectMesh, dims)
}

/// Snapshot a direct 1-pass `ms_6_6` + `ps_6_6` stage into unified memory (`io`, PS/MS argument
/// tables, zeroed `res_at`) for deferred batch replay without recording any PC root/PSO calls or
/// mutating `s.pc_root_gfx` / `s.pc_bound_pso`.
pub(super) unsafe fn prepare_direct_mesh_stage(
    this: *mut c_void,
    pso: usize,
    dims: Option<[u32; 3]>,
) -> Result<StageBind, String> {
    let Some(u) = crate::gpu::uma::get() else {
        ensure_view_heap_cached(this);
        return Err("no unified memory".into());
    };
    let first = match first_window(super::super::real::uma_window_va(0), u.shadowed()) {
        Ok(v) => v,
        Err(e) => {
            ensure_view_heap_cached(this);
            return Err(e);
        }
    };
    let rs_raw = super::super::real::pso_root_signature_exact(pso)
        .or_else(|| super::super::real::abi_rs_cached().map(|p| p as usize))
        .ok_or("no UCL ABI root signature")?;
    let rs_ptr = rs_raw as *mut c_void;
    if ID3D12RootSignature::from_raw_borrowed(&rs_ptr).is_none() {
        return Err("root signature".into());
    }
    if pso == 0 {
        return Err("pipeline".into());
    }
    let check_va = super::super::va_checks::on();
    let (win_vas, missing_mask) = resolve_abi_windows(u, first, check_va);
    if missing_mask != 0 {
        note_missing_abi_windows(u, first, missing_mask, super::super::va_checks::Site::AbiGfx, this as usize, pso);
    }
    let span = view_span();
    let vw_gen = if span.1 != 0 { super::super::gpu_view_demand::generation() } else { (0, 0) };
    let any_superseded = super::super::placements::any_superseded();
    let mut wanted_views = SmallU64::<16>::new();

    struct LockedDirectMeshPrep {
        io_at: usize,
        res_at: usize,
        note_shared_view_use: bool,
        diag: Option<(Option<Arc<Layout>>, AbiBytes)>,
        table_cache_miss: Option<u64>,
        wanted_uavs: SmallRootViews<8>,
    }

    let run_locked = |s: &mut State,
                      set_heap: Option<super::super::list_x::EnsureViewHeapResult>,
                      out_views: &mut SmallU64<16>|
     -> Result<Option<LockedDirectMeshPrep>, usize> {
        let shared_view_bound = match set_heap {
            Some(res) => {
                if res.cacheable {
                    s.heap_bound = true;
                    s.shared_view_bound = res.shared_view_bound;
                }
                res.shared_view_bound
            }
            None => {
                if !s.heap_bound {
                    return Ok(None);
                }
                s.shared_view_bound
            }
        };
        let inline = s.layout_gfx.as_ref().map_or(0, |l| l.inline_gfx as usize).min(s.args_gfx.len());
        let table_at = arena_table_for_gfx_slot(&mut s.cached_table_gfx, inline, &s.args_gfx, u, &mut s.arena, &mut s.uma)?;
        let ms_inline = s.layout_gfx.as_ref().map_or(0, |l| l.inline_ms as usize).min(s.args_gfx.len());
        let ms_table_at = arena_table_for_gfx_slot(&mut s.cached_table_ms, ms_inline, &s.args_gfx, u, &mut s.arena, &mut s.uma)?;
        let io_bytes = crate::gpu::recomp::KERNEL_SGPRS * std::mem::size_of::<u32>();
        let io_at = s.arena.take(u, io_bytes, 256, &mut s.uma).ok_or(io_bytes)? as usize;
        let res_at = if s.cached_res_at != 0 {
            s.cached_res_at
        } else {
            let p = s.arena.take(u, 256, 256, &mut s.uma).ok_or(256usize)? as usize;
            std::ptr::write_bytes(p as *mut u8, 0, 256);
            s.cached_res_at = p;
            p
        };
        #[cfg(target_endian = "little")]
        {
            debug_assert_eq!(io_at % std::mem::align_of::<u32>(), 0);
            let io = &mut *(io_at as *mut [u32; crate::gpu::recomp::KERNEL_SGPRS]);
            io.fill(0);
            fill_abi_io_into(io, s.layout_gfx.as_deref(), &s.args_gfx, table_at, true, None, u.base(), s.heaps, [0; 3], None, 0, s.quad_sample_mask_inv);
            fill_direct_mesh_ms_io(io, s.layout_gfx.as_deref(), &s.args_gfx, ms_table_at, s.heaps, dims);
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut io = prepared_abi_io_with_quad_mask(s.layout_gfx.as_deref(), &s.args_gfx, table_at, true, None, u.base(), s.heaps, [0; 3], None, 0, s.quad_sample_mask_inv);
            fill_direct_mesh_ms_io(&mut io, s.layout_gfx.as_deref(), &s.args_gfx, ms_table_at, s.heaps, dims);
            write_abi_io(&io, io_at as *mut u8);
        }
        let mut wanted_uavs = SmallRootViews::<8>::new();
        collect_want_views_and_uavs_locked(
            s,
            true,
            span,
            vw_gen,
            super::super::gpu_view_demand::Path::RootView,
            out_views,
            &mut wanted_uavs,
        );
        let table_cache_miss = if record_table_targets_enabled() {
            let view_gen = super::super::console_heap::view_write_gen();
            let (lp, hh) = table_offsets_key(s.layout_gfx.as_deref(), &s.args_gfx);
            if lp == 0 {
                None
            } else if s.table_targets_gfx.matches(lp, hh, view_gen) {
                TABLE_TARGET_HITS.fetch_add(1, Ordering::Relaxed);
                None
            } else {
                Some(view_gen)
            }
        } else {
            None
        };
        let diag = (check_va || any_superseded || table_cache_miss.is_some() || super::super::unbound_write_check::on()).then(|| take_abi_args(s, true));
        let note_shared_view_use = shared_view_bound
            && !s.shared_view_noted
            && super::super::vram::srv_tracking_enabled();
        if note_shared_view_use {
            s.shared_view_noted = true;
        }
        Ok(Some(LockedDirectMeshPrep { io_at, res_at, note_shared_view_use, diag, table_cache_miss, wanted_uavs }))
    };

    let prep = match with(this, |s| run_locked(s, None, &mut wanted_views)) {
        Ok(Some(prep)) => prep,
        Ok(None) => {
            let shared = super::super::list_x::ensure_view_heap(this);
            match with(this, |s| run_locked(s, Some(shared), &mut wanted_views)) {
                Ok(Some(prep)) => prep,
                Ok(None) => unreachable!("prepare_direct_mesh_stage with Some(shared) always returns Some"),
                Err(asked) => {
                    note_arena_full(u, asked);
                    return Err("unified memory is full".into());
                }
            }
        }
        Err(asked) => {
            note_arena_full(u, asked);
            return Err("unified memory is full".into());
        }
    };

    if let Some((layout, args)) = prep.diag {
        if check_va {
            check_root_views(layout.as_deref(), &args, super::super::va_checks::Site::TranslatedRootAbi, this as usize, pso);
        }
        scan_table_targets_and_superseded(this, u, true, layout.as_deref(), &args, prep.table_cache_miss, any_superseded);
        if super::super::unbound_write_check::on() {
            note_table_uavs_for_diag(this, u, layout.as_deref(), &args, pso);
        }
    }
    for &va in wanted_views.as_slice() {
        super::super::gpu_view_demand::want_with_gen(super::super::gpu_view_demand::Path::RootView, va, ROOT_VIEW_BYTES, vw_gen);
    }
    if !prep.wanted_uavs.as_slice().is_empty() {
        want_root_uav_bindings(
            prep.wanted_uavs.as_slice(),
            super::super::gpu_view_demand::Path::RootView,
            vw_gen,
        );
    }
    let w0_base = u.base();
    let w0_size = u.buffer_size(0);
    let va = |p: usize| {
        if first != 0 && p >= w0_base {
            let off = p - w0_base;
            if off < w0_size {
                return first + off as u64;
            }
        }
        match super::super::real::uma_va_of(p) {
            Some(v) => v,
            None => {
                super::super::va_checks::note(
                    super::super::va_checks::Site::AbiGfx,
                    super::super::va_checks::Reason::IoFallback,
                    || super::super::va_checks::Detail {
                        console: p as u64,
                        pc: first,
                        bytes: 256,
                        cover: super::super::va_checks::Cover::None,
                        list: this as usize,
                        label: super::super::va_checks::pso_label(pso),
                        cause: None,
                    },
                );
                first
            }
        }
    };
    if prep.note_shared_view_use {
        super::super::list_x::note_shared_view_heap_use(this);
    }
    Ok(StageBind {
        rs: rs_raw,
        pso,
        views: [va(prep.io_at), va(prep.res_at), win_vas[0], win_vas[1], win_vas[2], win_vas[3]],
    })
}

unsafe fn bind_abi_graphics_mode_borrowed(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    original: usize,
    pso: usize,
    mode: AbiBindMode,
    groups: Option<[u32; 3]>,
) -> Result<(), String> {
    #[cfg(test)]
    {
        if STOP_ABI_LIST.load(Ordering::Acquire) == this as usize {
            LAST_ABI_PSO.store(pso, Ordering::Release);
            return Err("stopped after resolved PSO for test".into());
        }
    }
    #[cfg(test)]
    if STOP_ABI_AFTER_BIND_LIST.load(Ordering::Acquire) == this as usize {
        super::super::real::bind_pipeline_exact(this, original, pso);
        LAST_ABI_PSO.store(pso, Ordering::Release);
        return Err("stopped after exact native bind for test".into());
    }
    let Some(u) = crate::gpu::uma::get() else {
        ensure_view_heap_cached(this);
        return Err("no unified memory".into());
    };
    let first = match first_window(super::super::real::uma_window_va(0), u.shadowed()) {
        Ok(v) => v,
        Err(e) => {
            ensure_view_heap_cached(this);
            return Err(e);
        }
    };
    let rs_raw = super::super::real::pso_root_signature_exact(pso)
        .or_else(|| super::super::real::abi_rs_cached().map(|p| p as usize))
        .ok_or("no UCL ABI root signature")?;
    let rs_ptr = rs_raw as *mut c_void;
    if ID3D12RootSignature::from_raw_borrowed(&rs_ptr).is_none() {
        return Err("root signature".into());
    }
    if pso == 0 {
        return Err("pipeline".into());
    }
    let check_va = super::super::va_checks::on();
    let (win_vas, missing_mask) = resolve_abi_windows(u, first, check_va);
    if missing_mask != 0 {
        note_missing_abi_windows(u, first, missing_mask, super::super::va_checks::Site::AbiGfx, this as usize, pso);
    }
    let span = view_span();
    let vw_gen = if span.1 != 0 { super::super::gpu_view_demand::generation() } else { (0, 0) };
    let any_superseded = super::super::placements::any_superseded();
    let mut wanted_views = SmallU64::<16>::new();
    let prep = match with(this, |s| {
        prepare_abi_bind_mode_locked(
            s, u, mode, None, rs_raw, win_vas, [0; 3], groups, 0, span, vw_gen, check_va, any_superseded, None, 0, pso,
            &mut wanted_views,
        )
    }) {
        Ok(Some(prep)) => prep,
        Ok(None) => {
            let shared = super::super::list_x::ensure_view_heap(this);
            match with(this, |s| {
                prepare_abi_bind_mode_locked(
                    s, u, mode, None, rs_raw, win_vas, [0; 3], groups, 0, span, vw_gen, check_va, any_superseded,
                    Some(shared), 0, pso, &mut wanted_views,
                )
            }) {
                Ok(Some(prep)) => prep,
                Ok(None) => unreachable!("prepare_abi_bind_mode_locked with Some(shared) always returns Some"),
                Err(asked) => {
                    note_arena_full(u, asked);
                    return Err("unified memory is full".into());
                }
            }
        }
        Err(asked) => {
            note_arena_full(u, asked);
            return Err("unified memory is full".into());
        }
    };
    finish_abi_bind_borrowed_with_gen(
        this, list, u, original, pso, true, 0, rs_raw, first, win_vas, prep, &wanted_views, vw_gen, check_va, any_superseded,
    )?;
    Ok(())
}

/// A draw's or an indirect command's bind on UCL's ABI (no groups known here)
pub(super) unsafe fn bind_abi_resolved(
    this: *mut c_void, list: &ID3D12GraphicsCommandList, original: usize, pso: usize, gfx: bool,
) -> Result<Bound, String> {
    bind_abi_with_root_resolved(this, list, original, pso, gfx, 0, [0; 3], None, 0)
}

/// Borrowed variant of [`bind_abi_with_root_resolved`] that avoids cloning `ID3D12RootSignature`
/// and `ID3D12PipelineState` when callers do not need to store a `Bound` across helper passes.
pub(super) unsafe fn bind_abi_with_root_borrowed(
    this: *mut c_void, list: &ID3D12GraphicsCommandList, original: usize, pso: usize, gfx: bool,
    root: usize, limits: [u32; 3], groups: Option<[u32; 3]>, group_limit: u32,
) -> Result<(usize, [u64; 6], usize), String> {
    #[cfg(test)]
    {
        if STOP_ABI_LIST.load(Ordering::Acquire) == this as usize {
            LAST_ABI_PSO.store(pso, Ordering::Release);
            return Err("stopped after resolved PSO for test".into());
        }
    }
    #[cfg(test)]
    if STOP_ABI_AFTER_BIND_LIST.load(Ordering::Acquire) == this as usize && root == 0 {
        super::super::real::bind_pipeline_exact(this, original, pso);
        LAST_ABI_PSO.store(pso, Ordering::Release);
        return Err("stopped after exact native bind for test".into());
    }
    // the shared view and sampler heaps: once a recording until the title sets heaps again
    // (`heaps_changed`), folded into the same bind-state lock on the hot path
    let Some(u) = crate::gpu::uma::get() else {
        ensure_view_heap_cached(this);
        return Err("no unified memory".into());
    };
    let first = match first_window(super::super::real::uma_window_va(0), u.shadowed()) {
        Ok(v) => v,
        Err(e) => {
            ensure_view_heap_cached(this);
            return Err(e);
        }
    };
    if pso == 0 {
        return Err("pipeline".into());
    }
    let abi_site = if gfx { super::super::va_checks::Site::AbiGfx } else { super::super::va_checks::Site::AbiCompute };
    let check_va = super::super::va_checks::on();
    let (win_vas, missing_mask) = resolve_abi_windows(u, first, check_va);
    if missing_mask != 0 {
        note_missing_abi_windows(u, first, missing_mask, abi_site, this as usize, pso);
    }
    let span = view_span();
    let vw_gen = if span.1 != 0 { super::super::gpu_view_demand::generation() } else { (0, 0) };
    let any_superseded = super::super::placements::any_superseded();
    let mut wanted_views = SmallU64::<16>::new();

    // Resolve `(rs_raw, user_sgprs)` inside the single `BindEntry::state` lock, reusing
    // `s.cached_cs_pso` on repeated dispatches with the same pinned `NativeGeneration` (skipping
    // `PSO_RS` and `PSO_USER_SGPRS` sharded locks). Callers needing owned COM handles clone only
    // after binding succeeds so hot compute dispatches perform zero refcount traffic.
    let bvh_shader = if !gfx && super::super::bvh_dispatch_log::enabled() {
        super::super::bvh_dispatch_log::lookup_pso(original, pso)
    } else {
        None
    };

    enum CsPrep {
        Ready(usize, LockedAbiPrep, Option<super::super::bvh_dispatch_log::DispatchSnapshot>),
        NeedHeap(usize, Option<u32>),
        NoRs,
        ArenaFull(usize),
    }

    let mut dropped_gen: Option<super::super::pso_async::NativeGeneration> = None;
    let first_try = with(this, |s| {
        let (rs_raw, user_sgprs) = if root != 0 {
            let us = if gfx { None } else { super::super::real::pso_user_sgprs_exact(pso) };
            (root, us)
        } else if !gfx {
            let gen_id = match s.resolution.as_ref().and_then(|r| r.ready_for_reset()) {
                Some((raw, generation)) if raw == pso => {
                    let id = generation.identity();
                    dropped_gen = Some(generation);
                    id
                }
                Some((_, generation)) => {
                    dropped_gen = Some(generation);
                    0
                }
                None => 0,
            };
            if gen_id != 0 && s.cached_cs_pso.0 == gen_id && s.cached_cs_pso.1 == pso {
                (s.cached_cs_pso.2, s.cached_cs_pso.3)
            } else {
                let Some(r) = super::super::real::pso_root_signature_exact(pso)
                    .or_else(|| super::super::real::abi_rs_cached().map(|p| p as usize))
                    .filter(|&r| r != 0)
                else {
                    return CsPrep::NoRs;
                };
                let us = super::super::real::pso_user_sgprs_exact(pso);
                if gen_id != 0 {
                    s.cached_cs_pso = (gen_id, pso, r, us);
                }
                (r, us)
            }
        } else {
            let Some(r) = super::super::real::pso_root_signature_exact(pso)
                .or_else(|| super::super::real::abi_rs_cached().map(|p| p as usize))
                .filter(|&r| r != 0)
            else {
                return CsPrep::NoRs;
            };
            (r, None)
        };
        if rs_raw == 0 {
            return CsPrep::NoRs;
        }
        match prepare_abi_bind_locked(
            s, u, gfx, user_sgprs, rs_raw, win_vas, limits, groups, group_limit, span, vw_gen, check_va,
            any_superseded, None, root, pso, &mut wanted_views,
        ) {
            Ok(Some(prep)) => {
                let bvh_snap = bvh_shader.map(|_| {
                    let io = std::slice::from_raw_parts(prep.io_at as *const u32, crate::gpu::recomp::KERNEL_SGPRS);
                    super::super::bvh_dispatch_log::DispatchSnapshot::capture(io, user_sgprs, &s.args)
                });
                CsPrep::Ready(rs_raw, prep, bvh_snap)
            }
            Ok(None) => CsPrep::NeedHeap(rs_raw, user_sgprs),
            Err(asked) => CsPrep::ArenaFull(asked),
        }
    });
    drop(dropped_gen);

    let (rs_raw, prep, bvh_snap) = match first_try {
        CsPrep::Ready(rs_raw, prep, bvh_snap) => (rs_raw, prep, bvh_snap),
        CsPrep::NeedHeap(rs_raw, user_sgprs) => {
            let shared = super::super::list_x::ensure_view_heap(this);
            match with(this, |s| {
                prepare_abi_bind_locked(
                    s, u, gfx, user_sgprs, rs_raw, win_vas, limits, groups, group_limit, span, vw_gen, check_va,
                    any_superseded, Some(shared), root, pso, &mut wanted_views,
                )
                .map(|opt| {
                    opt.map(|prep| {
                        let bvh_snap = bvh_shader.map(|_| {
                            let io = std::slice::from_raw_parts(prep.io_at as *const u32, crate::gpu::recomp::KERNEL_SGPRS);
                            super::super::bvh_dispatch_log::DispatchSnapshot::capture(io, user_sgprs, &s.args)
                        });
                        (prep, bvh_snap)
                    })
                })
            }) {
                Ok(Some((prep, bvh_snap))) => (rs_raw, prep, bvh_snap),
                Ok(None) => unreachable!("prepare_abi_bind_locked with Some(shared) always returns Some"),
                Err(asked) => {
                    note_arena_full(u, asked);
                    return Err("unified memory is full".into());
                }
            }
        }
        CsPrep::NoRs => return Err("no UCL ABI root signature".into()),
        CsPrep::ArenaFull(asked) => {
            note_arena_full(u, asked);
            return Err("unified memory is full".into());
        }
    };
    let allocator = prep.allocator;
    let views = finish_abi_bind_borrowed_with_gen(
        this, list, u, original, pso, gfx, root, rs_raw, first, win_vas, prep, &wanted_views, vw_gen, check_va, any_superseded,
    )?;
    if let (Some(shader), Some(snap)) = (bvh_shader, bvh_snap) {
        super::super::bvh_dispatch_log::record_dispatch(shader, groups, snap);
    }
    Ok((rs_raw, views, allocator))
}

/// A bind on UCL's ABI of `pso`, the PC pipeline resolved for the title's `original`. `root`:
/// a root signature to bind in place of the pipeline's (a split chain's indirect form; the
/// pipeline is then not bound here).
pub(super) unsafe fn bind_abi_with_root_resolved(
    this: *mut c_void, list: &ID3D12GraphicsCommandList, original: usize, pso: usize, gfx: bool,
    root: usize, limits: [u32; 3], groups: Option<[u32; 3]>, group_limit: u32,
) -> Result<Bound, String> {
    let (rs_raw, views, _) = bind_abi_with_root_borrowed(
        this, list, original, pso, gfx, root, limits, groups, group_limit,
    )?;
    let rs_ptr = rs_raw as *mut c_void;
    let rs = ID3D12RootSignature::from_raw_borrowed(&rs_ptr).ok_or("root signature")?.clone();
    let pc = ID3D12PipelineState::from_raw_borrowed(&(pso as *mut c_void)).ok_or("pipeline")?.clone();
    Ok(Bound { rs, views, original, pso: pc, io: views[0] })
}

#[cfg(test)]
mod abi_io_tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::*;
    use crate::gpu::recomp::{
        IO_GROUP_LIMIT, IO_LOOP_BUDGET, IO_QUAD_SAMPLE_MASK_HI, IO_QUAD_SAMPLE_MASK_LO,
        IO_THREAD_LIMIT, IO_UMA_BASE_HI, KERNEL_SGPRS,
    };

    #[test]
    fn quad_sample_mask_written_inverted_for_gfx_and_two_pass_mesh_only() {
        let mask: u64 = 0xFFFF_0000_0000_FFFF;
        let inv = !mask;
        let gfx_io = prepared_abi_io_with_quad_mask(None, &[], 0x1000, true, None, 0, [0; 2], [0; 3], None, 0, inv);
        assert_eq!(
            (gfx_io[IO_QUAD_SAMPLE_MASK_LO], gfx_io[IO_QUAD_SAMPLE_MASK_HI]),
            (inv as u32, (inv >> 32) as u32)
        );
        let cs_io = prepared_abi_io_with_quad_mask(None, &[], 0x1000, false, None, 0, [0; 2], [0; 3], None, 0, inv);
        assert_eq!((cs_io[IO_QUAD_SAMPLE_MASK_LO], cs_io[IO_QUAD_SAMPLE_MASK_HI]), (0, 0));

        let tp_mesh_io = two_pass_io_with_quad_mask(None, &[], 0x1000, false, 0, [0; 2], inv);
        assert_eq!(
            (tp_mesh_io[IO_QUAD_SAMPLE_MASK_LO], tp_mesh_io[IO_QUAD_SAMPLE_MASK_HI]),
            (inv as u32, (inv >> 32) as u32)
        );
        let tp_cs_io = two_pass_io_with_quad_mask(None, &[], 0x1000, true, 0, [0; 2], inv);
        assert_eq!((tp_cs_io[IO_QUAD_SAMPLE_MASK_LO], tp_cs_io[IO_QUAD_SAMPLE_MASK_HI]), (0, 0));
    }

    #[test]
    fn write_abi_io_copies_all_kernel_sgprs_not_vec_header() {
        let mut io = prepared_abi_io(
            None,
            &[],
            0x1122_3344_5566_7788usize,
            false,
            None,
            0x0000_0042_0000_0000usize,
            [0xAAAA_BBBB, 0xCCCC_DDDD],
            [17, 19, 23],
            Some([8, 4, 2]),
            65_535,
        );
        assert_eq!(io.len(), KERNEL_SGPRS);
        // Populate words past the 24-byte Vec header (`s6..`) and the tail word (`s127`).
        io[6] = 0xDEAD_BEEF;
        io[7] = 0xCAFE_BABE;
        io[KERNEL_SGPRS - 1] = 0x8765_4321;

        let expected_bytes = KERNEL_SGPRS * std::mem::size_of::<u32>();
        assert!(expected_bytes > std::mem::size_of::<Vec<u32>>());
        let mut dst = vec![0xAAu8; expected_bytes];
        unsafe {
            write_abi_io(&io, dst.as_mut_ptr());
        }

        let got: Vec<u32> = dst
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got.as_slice(), &io[..]);
        assert_eq!(got[6], 0xDEAD_BEEF);
        assert_eq!(got[IO_UMA_BASE_HI], 0x0000_0042);
        assert_eq!(got[IO_GROUP_LIMIT], 65_535);
        assert_eq!(got[IO_THREAD_LIMIT[0]], 17);
        assert_eq!(got[IO_THREAD_LIMIT[1]], 19);
        assert_eq!(got[IO_THREAD_LIMIT[2]], 23);
        assert_eq!(got[KERNEL_SGPRS - 1], 0x8765_4321);
        // Ensure IO_LOOP_BUDGET matches whatever prepared_abi_io populated (no 0xAAAA_AAAA residue).
        assert_eq!(got[IO_LOOP_BUDGET], io[IO_LOOP_BUDGET]);
        assert_ne!(got[IO_LOOP_BUDGET], 0xAAAA_AAAA);
    }

    #[test]
    fn cached_res_at_reuses_single_zeroed_dummy_slot_per_recording_and_resets_on_invalidate() {
        let u = crate::gpu::uma::Uma::with_windows(1, 8 << 20).expect("test UMA");
        let mut s = State {
            heap_bound: true,
            allocator: 0x7301_9000,
            ..Default::default()
        };
        let mut views = SmallU64::<16>::new();
        let p1 = unsafe {
            prepare_abi_bind_locked(
                &mut s,
                &u,
                true,
                None,
                0x100,
                [0x1000, 0x2000, 0x3000, 0x4000],
                [0; 3],
                None,
                0,
                (0, 0),
                (0, 0),
                false,
                false,
                None,
                0,
                0xABCD,
                &mut views,
            )
        }
        .unwrap()
        .unwrap();
        let p2 = unsafe {
            prepare_abi_bind_locked(
                &mut s,
                &u,
                true,
                None,
                0x100,
                [0x1000, 0x2000, 0x3000, 0x4000],
                [0; 3],
                None,
                0,
                (0, 0),
                (0, 0),
                false,
                false,
                None,
                0,
                0xABCD,
                &mut views,
            )
        }
        .unwrap()
        .unwrap();

        assert_ne!(p1.res_at, 0);
        assert_eq!(p1.res_at, p2.res_at, "consecutive binds in the same recording must reuse cached_res_at");
        assert_ne!(p1.io_at, p2.io_at, "each bind still gets its own io block");
        let res_bytes = unsafe { std::slice::from_raw_parts(p1.res_at as *const u8, 256) };
        assert!(res_bytes.iter().all(|&b| b == 0), "cached_res_at must be zero-initialized");
        assert_eq!(p1.root_plan, AbiRootBindPlan::FULL);
        assert_eq!(p2.root_plan, AbiRootBindPlan { bind_rs: false, window_mask: 0 });
        assert!(p1.bind_pso);
        assert!(!p2.bind_pso, "consecutive same-PSO ABI bind must elide SetPipelineState");

        s.invalidate_root_caches();
        assert_eq!(s.cached_res_at, 0, "invalidate_root_caches must clear cached_res_at");
        let p3 = unsafe {
            prepare_abi_bind_locked(
                &mut s,
                &u,
                true,
                None,
                0x100,
                [0x1000, 0x2000, 0x3000, 0x4000],
                [0; 3],
                None,
                0,
                (0, 0),
                (0, 0),
                false,
                false,
                None,
                0,
                0xABCD,
                &mut views,
            )
        }
        .unwrap()
        .unwrap();
        assert_ne!(p3.res_at, p1.res_at, "post-invalidation bind must allocate a fresh res_at slot");
        assert!(p3.bind_pso, "post-invalidation bind must restore SetPipelineState");
        for block in s.uma {
            assert!(u.free(block));
        }
    }

    fn console_cs_blob(code: &[u8], rsrc2: u32, threads: [u32; 3], flags: u32) -> Vec<u8> {
        let le = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());
        let code_at = 0x308usize;
        let mut fssm = vec![0u8; code_at];
        fssm[0..4].copy_from_slice(b"FSSM");
        fssm[4..8].copy_from_slice(&0x101u32.to_le_bytes());
        fssm[0xC0..0xC8].copy_from_slice(&((code_at - 0x10) as u64).to_le_bytes());
        fssm[0xC8..0xD0].copy_from_slice(&(code.len() as u64).to_le_bytes());
        fssm[0xD4..0xD8].copy_from_slice(&flags.to_le_bytes());
        fssm[0x100..0x108].copy_from_slice(&0x0000_00C0_0002_0106u64.to_le_bytes());
        for (k, x) in [rsrc2, threads[0], threads[1], threads[2]].into_iter().enumerate() {
            fssm[0x138 + 4 * k..0x13C + 4 * k].copy_from_slice(&x.to_le_bytes());
        }
        fssm.extend_from_slice(code);
        let size = (fssm.len() - 0x10) as u32;
        fssm[8..12].copy_from_slice(&size.to_le_bytes());
        let z = miniz_oxide::deflate::compress_to_vec_zlib(&fssm, 6);
        let mut xbch = b"XBCH".to_vec();
        for x in [3, z.len() as u32, 0, fssm.len() as u32, 0] {
            le(&mut xbch, x);
        }
        xbch.extend_from_slice(&z);
        let table = 0x18 + 12;
        let data_at = table + 2 * 12;
        let mut d = Vec::new();
        for x in [5 << 16 | 0x66, 0, u32::from_le_bytes(*b"DXIL"), 0x106, 0, 4] {
            le(&mut d, x);
        }
        d.extend_from_slice(b"XDAT");
        for x in [2, table as u32, 0x12, data_at as u32, 16, 0x0d, (data_at + 16) as u32, xbch.len() as u32] {
            le(&mut d, x);
        }
        d.extend_from_slice(&[0x5a; 16]);
        d.extend_from_slice(&xbch);
        while d.len() % 4 != 0 {
            d.push(0);
        }
        let nobc = d.len();
        d.extend_from_slice(b"NOBC");
        let dwords = (d.len() / 4) as u32;
        d[4..8].copy_from_slice(&dwords.to_le_bytes());
        d[16..20].copy_from_slice(&((nobc - 8) as u32).to_le_bytes());
        let mut v = vec![0u8; 36];
        v[0..4].copy_from_slice(b"DXBC");
        v[20..24].copy_from_slice(&1u32.to_le_bytes());
        v[28..32].copy_from_slice(&1u32.to_le_bytes());
        v[32..36].copy_from_slice(&36u32.to_le_bytes());
        v.extend_from_slice(b"DXIL");
        le(&mut v, d.len() as u32);
        v.extend_from_slice(&d);
        let total = v.len() as u32;
        v[24..28].copy_from_slice(&total.to_le_bytes());
        v
    }

    /// Real-GPU end-to-end test through production `bind::dispatch` ->
    /// `bind_abi_with_root_resolved` -> `write_abi_io`: verifies that user SGPRs past the first 6
    /// dwords (`s6..s9`) AND `IO_UMA_BASE_HI` (`s112`, byte 448, required to translate 64-bit UMA
    /// addresses) reach the shader intact on the GPU.
    #[test]
    fn abi_binds_real_gpu_dispatch_delivers_high_user_sgprs_and_uma_base_hi() {
        const CHILD: &str = "UCL_TEST_CHILD_ABI_BINDS_REAL_GPU";
        if std::env::var_os(CHILD).is_none() {
            crate::gpu::recomp::runner::run_child_test(
                "hle::d3d12x::bind::abi_binds::abi_io_tests::abi_binds_real_gpu_dispatch_delivers_high_user_sgprs_and_uma_base_hi",
                CHILD,
                "real-GPU abi_binds dispatch (isolated child so global Real backend stays uninitialized in parent)",
            );
            return;
        }

        use crate::gpu::rdna2::encode;
        use crate::gpu::recomp::runner;
        use crate::hle::d3d12x::{pso_async, real};

        if crate::gpu::recomp::dxc::location().is_err() {
            runner::child_skip("no DXC");
        }
        if crate::hle::d3d12x::backend() != crate::hle::d3d12x::Backend::Real {
            runner::child_skip("no GPU");
        }
        if !runner::wave32_supported().unwrap_or(false) {
            runner::child_skip("no wave32 GPU");
        }
        let raw = real::device_raw();
        let dev = unsafe { ID3D12Device::from_raw_borrowed(&raw) }.unwrap().clone();
        let Some(u) = crate::gpu::uma::get() else {
            runner::child_skip("no UMA");
        };
        if u.shadowed() || real::uma_window_vas().first().copied().unwrap_or(0) == 0 {
            runner::child_skip("coherent UMA unavailable");
        }

        let out_ptr = u.alloc(256, 256).expect("coherent UMA allocation");
        let out_addr = out_ptr as usize as u64;
        assert_ne!(
            (u.base() >> 32) as u32,
            0,
            "test requires non-zero UMA base high dword to exercise IO_UMA_BASE_HI"
        );
        let sentinel = [0x5555_5555u32; 4];
        unsafe {
            std::ptr::copy_nonoverlapping(sentinel.as_ptr(), out_ptr as *mut u32, sentinel.len());
        }

        // Wave32 kernel with 10 user SGPRs (`s0..s9`):
        // - `s4..s5` = 64-bit UMA destination address (relies on `IO_UMA_BASE_HI` at `s112`
        //   matching `u.base() >> 32` when translating the 64-bit store into UMA),
        // - `s6..s9` = 4 distinct 32-bit values strictly past the 24-byte `Vec` header (`s0..s5`).
        let expected = [0xDEAD_BEEFu32, 0xCAFE_BABE, 0x1357_2468, 0x9ABC_DEF0];
        let ops: &[(&str, &str, &[(&str, u64)], Option<u32>)] = &[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 4)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 5)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 6)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 7)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 8)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 9)], None),
            ("GLOBAL_STORE_DWORDX4", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 2), ("SADDR", 0x7D)], None),
            ("S_ENDPGM", "ENC_SOPP", &[], None),
        ];
        let code: Vec<u8> = ops
            .iter()
            .flat_map(|(n, e, f, l)| encode(n, e, f, *l).unwrap_or_else(|x| panic!("{n}: {x}")))
            .collect();
        let blob = console_cs_blob(&code, 10 << 1, [32, 1, 1], 0x20);

        let param = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 6 },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: 1,
            pParameters: &param,
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let game_rs: ID3D12RootSignature = unsafe {
            let mut ser = None;
            D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut ser, None).unwrap();
            let ser = ser.unwrap();
            dev.CreateRootSignature(
                0,
                std::slice::from_raw_parts(ser.GetBufferPointer() as *const u8, ser.GetBufferSize()),
            )
            .unwrap()
        };
        let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(game_rs.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: blob.as_ptr() as _, BytecodeLength: blob.len() },
            ..Default::default()
        };
        let pso: Result<ID3D12PipelineState, _> = unsafe { dev.CreateComputePipelineState(&desc) };
        unsafe { std::mem::ManuallyDrop::drop(&mut desc.pRootSignature) };
        let pso = pso.expect("CreateComputePipelineState through backend hook");
        let real_raw = pso_async::resolve_wait(pso.as_raw() as usize);
        assert!(
            real::is_translated_compute(real_raw),
            "compute PSO was not built from translated shader: {:?}",
            real::stats().translation_errors
        );

        unsafe {
            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let cl: ID3D12GraphicsCommandList = dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None::<&ID3D12PipelineState>)
                .unwrap();
            let cl_raw = cl.as_raw();
            let consts = [
                out_addr as u32,
                (out_addr >> 32) as u32,
                expected[0],
                expected[1],
                expected[2],
                expected[3],
            ];
            // Invoke the exact production console hooks that title dispatches run through.
            super::super::set_compute_root_signature(cl_raw, game_rs.as_raw());
            super::super::set_compute_root_constants(cl_raw, 0, consts.len() as u32, consts.as_ptr(), 0);
            super::super::set_pipeline_state(cl_raw, pso.as_raw());
            super::super::dispatch(cl_raw, 1, 1, 1);
            cl.Close().unwrap();

            let cmd: ID3D12CommandList = cl.cast().unwrap();
            real::native_queue_execute(&queue, &cmd);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            real::native_queue_signal(&queue, &fence, 1).unwrap();
            let t0 = std::time::Instant::now();
            while real::fence_completed(&fence) < 1 && t0.elapsed().as_secs() < 10 {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            assert!(dev.GetDeviceRemovedReason().is_ok(), "device removed during ABI dispatch test");
            assert!(real::fence_completed(&fence) >= 1, "GPU dispatch did not complete in 10 s");

            let mut got = [0u32; 4];
            for (i, slot) in got.iter_mut().enumerate() {
                *slot = std::ptr::read_volatile((out_ptr as *const u32).add(i));
            }
            assert_eq!(
                got, expected,
                "real abi_binds GPU dispatch failed to deliver s6..s9 and/or IO_UMA_BASE_HI (got {got:#x?})"
            );
        }
    }

    #[test]
    fn direct_mesh_abi_populates_dual_ps_and_ms_io_banks_and_reuses_tables() {
        use crate::gpu::recomp::{
            IO_DIRECT_MS_DIM_X, IO_DIRECT_MS_DIM_XY, IO_DIRECT_MS_USER_BASE, IO_DIRECT_MS_USER_WORDS,
            IO_LOOP_BUDGET, IO_UMA_BASE_HI,
        };

        let u = crate::gpu::uma::Uma::with_windows(1, 8 << 20).expect("test UMA");
        let layout = Arc::new(Layout {
            params: vec![
                console_list::Param::Constants { at: 0, count: 4 },
                console_list::Param::Constants { at: 16, count: 2 },
                console_list::Param::Constants { at: 24, count: 2 },
            ],
            size: 32,
            inline: 16,
            inline_gfx: 16,
            inline_ms: 24,
            remap_tables: None,
            uav_tables: None,
            heaps: [true, true],
        });
        let mut args_gfx = Vec::with_capacity(32);
        for w in 0xA000_0001u32..=0xA000_0008u32 {
            args_gfx.extend_from_slice(&w.to_le_bytes());
        }
        let mut s = State {
            heap_bound: true,
            layout_gfx: Some(layout),
            args_gfx,
            heaps: [0x1234_0000, 0x5678_0000],
            ..Default::default()
        };
        let mut views = SmallU64::<16>::new();
        let prep1 = unsafe {
            prepare_abi_bind_mode_locked(
                &mut s,
                &u,
                AbiBindMode::DirectMesh,
                None,
                0x200,
                [0x1000; 4],
                [0; 3],
                None,
                0,
                (0, 0),
                (0, 0),
                false,
                false,
                None,
                0,
                0xBEEF,
                &mut views,
            )
        }
        .unwrap()
        .unwrap();

        let tbl_gfx = s.cached_table_gfx.expect("PS/gfx spill table cached");
        let tbl_ms = s.cached_table_ms.expect("MS spill table cached");
        assert_eq!(tbl_gfx.inline, 16);
        assert_eq!(tbl_ms.inline, 24);
        assert_ne!(tbl_gfx.table_at, tbl_ms.table_at);

        let io = unsafe { std::slice::from_raw_parts(prep1.io_at as *const u32, KERNEL_SGPRS) };
        // PS bank at io[0..34]: table ptr at io[0..2], inline args at io[8..12], heaps at io[12..14].
        assert_eq!(io[0], tbl_gfx.table_at as u32);
        assert_eq!(io[1], (tbl_gfx.table_at as u64 >> 32) as u32);
        assert_eq!(&io[8..12], &[0xA000_0001, 0xA000_0002, 0xA000_0003, 0xA000_0004]);
        assert_eq!(&io[12..14], &[0x1234_0000, 0x5678_0000]);

        // MS bank at io[40..74]: table ptr at 40+8..40+10, inline args at 40+16..40+22 (`FIRST_SGPR_MS=16`), heaps at 40+22..40+24.
        let ms_io = &io[IO_DIRECT_MS_USER_BASE..IO_DIRECT_MS_USER_BASE + IO_DIRECT_MS_USER_WORDS];
        assert_eq!(ms_io[8], tbl_ms.table_at as u32);
        assert_eq!(ms_io[9], (tbl_ms.table_at as u64 >> 32) as u32);
        assert_eq!(
            &ms_io[16..22],
            &[0xA000_0001, 0xA000_0002, 0xA000_0003, 0xA000_0004, 0xA000_0005, 0xA000_0006]
        );
        assert_eq!(&ms_io[22..24], &[0x1234_0000, 0x5678_0000]);
        assert_eq!(io[IO_UMA_BASE_HI], (u.base() >> 32) as u32);
        assert_eq!((io[IO_DIRECT_MS_DIM_X], io[IO_DIRECT_MS_DIM_XY]), (0, 0));

        // Second bind with unchanged args must reuse both cached spill tables while allocating fresh io,
        // and explicit 3D strides must populate IO_DIRECT_MS_DIM_X/XY without altering IO_LOOP_BUDGET.
        let prep2 = unsafe {
            prepare_abi_bind_mode_locked(
                &mut s,
                &u,
                AbiBindMode::DirectMesh,
                None,
                0x200,
                [0x1000; 4],
                [0; 3],
                Some([1000, 100, 2]),
                0,
                (0, 0),
                (0, 0),
                false,
                false,
                None,
                0,
                0xBEEF,
                &mut views,
            )
        }
        .unwrap()
        .unwrap();
        let io2 = unsafe { std::slice::from_raw_parts(prep2.io_at as *const u32, KERNEL_SGPRS) };
        assert_eq!((io2[IO_DIRECT_MS_DIM_X], io2[IO_DIRECT_MS_DIM_XY]), (1000, 100_000));
        assert_eq!(io2[IO_LOOP_BUDGET], 0);
        assert_eq!(s.cached_table_gfx.unwrap().table_at, tbl_gfx.table_at);
        assert_eq!(s.cached_table_ms.unwrap().table_at, tbl_ms.table_at);
        assert_ne!(prep2.io_at, prep1.io_at);
        for block in s.uma {
            assert!(u.free(block));
        }
    }
}

#[cfg(all(test, feature = "t-d3d12x-bind-pso"))]
mod measure_abi;

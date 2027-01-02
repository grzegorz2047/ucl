//! Resource barriers, DMA close, buffer/texture copies, footprint realignment, clears, and resolves.
use super::*;

#[inline]
unsafe fn apply_enhanced_global_clean_state(
    this: *mut c_void,
    gb: &D3D12_GLOBAL_BARRIER,
    direct: bool,
    allow_clear_dirty: bool,
) {
    if allow_clear_dirty {
        if enhanced_barriers::clears_rt_ds_dirty(gb, direct) {
            super::super::bind::clear_rt_ds_dirty(this);
        }
        if enhanced_barriers::clears_uma_uav_dirty(gb, direct) {
            super::super::bind::clear_uma_uav_dirty(this);
        }
        super::super::bind::note_last_global_barrier(this, gb);
    }
    if global_barrier_flushes_direct_buf_writes(gb, direct) {
        clear_pending_direct_console_buf_write(this);
    }
}

#[inline]
pub(in crate::hle::d3d12x) unsafe fn can_elide_subsumed_global_barrier(
    this: *mut c_void,
    gb: &D3D12_GLOBAL_BARRIER,
    direct: bool,
) -> bool {
    if !super::super::barrier_stats::elide_clean_uav_barriers_enabled() {
        return false;
    }
    let Some(prev) = super::super::bind::last_global_barrier(this) else {
        return false;
    };
    if !enhanced_barriers::global_barrier_subsumes(&prev, gb) {
        return false;
    }
    PENDING_DIRECT_BUF_WRITE_COUNT.load(Ordering::Relaxed) == 0
        || global_barrier_flushes_direct_buf_writes(&prev, direct)
        || (scoped_alias_barriers_enabled() && !has_pending_direct_console_buf_write(this))
}

unsafe fn emit_uav_barrier_pc(this: *mut c_void, origin: super::super::barrier_stats::UavNullOrigin) {
    super::super::barrier_stats::note_uav_null(origin);
    super::super::barrier_stats::note_pc_barrier_batch(0, 0);
    // Zero-initialize the entire 32-byte `D3D12_RESOURCE_BARRIER` union so trailing union bytes
    // past `D3D12_RESOURCE_UAV_BARRIER` are deterministic zeros rather than stack garbage.
    let mut b: D3D12_RESOURCE_BARRIER = std::mem::zeroed();
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    pc::<unsafe extern "system" fn(*mut c_void, u32, *const D3D12_RESOURCE_BARRIER)>(this, PC_RESOURCE_BARRIER)(this, 1, &b);
    super::super::bind::clear_after_legacy_uav_barrier(this);
    clear_pending_direct_console_buf_write(this);
}

/// Legacy `#26` buffer transition states whose producer and consumer both access UCL's UMA window
/// resource directly on PC (shader UAV/SRV/CBV + VB/IB via `gpu_va`). Strictly excludes `COMMON`,
/// `COPY_SOURCE`, `COPY_DEST`, `INDIRECT_ARGUMENT`, `PREDICATION`, `STREAM_OUTPUT`, and RT/BVH
/// states because those access `console_buf` directly rather than `win_raw`.
const PURE_UMA_BUFFER_STATES: u32 = 0x1 | 0x2 | UNORDERED_ACCESS | 0x40 | 0x80;

/// Inline capacity of [`PendingDirectBufSet`] per command list before overflowing to list-wide
/// fail-closed mode.
const PENDING_DIRECT_BUF_CAP: usize = 8;

/// Per-command-list inline set of console buffer handles + `(va, len)` ranges that have unflushed
/// direct PC writes (`CopyBufferRegion`, `CopyResource`, buffer-target `CopyTextureRegion`,
/// `ResolveQueryData`, `ClearUnorderedAccessView*`, `CopyTiles`, or `AtomicCopyBufferUINT*`).
///
/// Tracks up to `PENDING_DIRECT_BUF_CAP` (8) distinct console buffer writes inline with zero
/// heap allocation (storing `(res, va, len)` plus the `vram::current_remap_seq()` at first write
/// so an aliased handle `B2` released while the list is still open, a paired GPU-view alias, or a
/// subsequent `MapTitlePhysicalPages` / `CopyPageMappingsBatchX` VA remap still fails closed for
/// `B1`); if a 9th entry arrives, a bundle executes, `UCL_VRAM_ALIAS_INVALIDATE=0` disables remap
/// tracking, or a `CopyPageMappingsBatchX`-remapped buffer is written, sets `overflow = true`
/// (failing closed for ALL console buffers on that list until a full global flush/reset).
#[derive(Clone, Copy, Default)]
struct PendingDirectBufSet {
    bufs: [(usize, usize, usize); PENDING_DIRECT_BUF_CAP],
    len: u8,
    overflow: bool,
    remap_seq: u64,
}

impl PendingDirectBufSet {
    #[inline]
    fn insert(&mut self, res: usize, va: usize, bytes: usize, cur_remap_seq: u64) {
        if self.overflow {
            return;
        }
        if bytes == 0 || va.checked_add(bytes).is_none() {
            self.overflow = true;
            return;
        }
        let n = self.len as usize;
        if n == 0 {
            self.remap_seq = cur_remap_seq;
        }
        if self.bufs[..n].iter().any(|&(r, v, l)| r == res && v == va && l == bytes) {
            return;
        }
        if n < PENDING_DIRECT_BUF_CAP {
            self.bufs[n] = (res, va, bytes);
            self.len += 1;
        } else {
            self.overflow = true;
        }
    }

    #[inline]
    fn mark_overflow(&mut self) {
        self.overflow = true;
    }

    #[inline]
    fn matches_va_range(&self, res: usize, q_va: usize, q_len: usize) -> bool {
        if q_len == 0 {
            return true;
        }
        let q_end = q_va.saturating_add(q_len);
        let n = self.len as usize;
        self.bufs[..n].iter().any(|&(r, v, l)| {
            r == res || (v < q_end && q_va < v.saturating_add(l))
        })
    }

    #[inline]
    fn matches(
        &self,
        res: usize,
        query_range: Option<(usize, usize)>,
        query_source: Option<(usize, usize)>,
    ) -> bool {
        if self.overflow || res == 0 {
            return true;
        }
        let n = self.len as usize;
        if n == 0 {
            return false;
        }
        let Some((q_va, q_len)) = query_range else {
            return true;
        };
        if self.matches_va_range(res, q_va, q_len) {
            return true;
        }
        if let Some((src_va, src_len)) = query_source {
            if self.matches_va_range(res, src_va, src_len) {
                return true;
            }
        }
        false
    }
}

/// Fast-path count + per-list map of console buffers with unflushed direct PC writes targeting a
/// UMA console buffer handle. When a targeted console buffer (or overlapping/remapped/mirrored VA
/// range) is present, or `overflow == true`, `#146`, `#26`, and `indirect_guard` fail closed to
/// `D3D12_GLOBAL_BARRIER` while non-overlapping console buffers on the same list continue to scope
/// cleanly; zero lock overhead whenever no direct console-buffer write is pending anywhere.
static PENDING_DIRECT_BUF_WRITE_COUNT: AtomicUsize = AtomicUsize::new(0);
static PENDING_DIRECT_BUF_WRITE_LISTS: std::sync::OnceLock<Mutex<HashMap<usize, PendingDirectBufSet>>> =
    std::sync::OnceLock::new();

#[inline]
pub(in crate::hle::d3d12x) fn note_pending_direct_console_buf_write(list: *mut c_void, res: usize) {
    if res == 0 {
        return;
    }
    super::super::sparse::note_buffer_use(list as usize, res);
    let Some((va, len)) = real::console_buffer(res) else {
        return;
    };
    // Sample `current_remap_seq()` (Acquire) before reading mirror/pair state so any concurrent
    // `mirrors::apply_batches` or `mirrors::released` (which updates mirror state before bumping
    // `REMAP_SEQ`) is observed either in `mirrored`/`source_va` or via `remap_overlaps_any_since`.
    let cur_remap_seq = super::super::vram::current_remap_seq();
    let remap_untracked = !super::super::vram::alias_invalidate_enabled();
    let mirrored = crate::hle::kernelx::mirrors::any_mapped()
        && crate::hle::kernelx::mirrors::touched(va, len);
    let source_va = if !mirrored && !remap_untracked && crate::hle::kernelx::mirrors::any_pairs() {
        crate::hle::kernelx::mirrors::source(va)
    } else {
        None
    };
    let map = PENDING_DIRECT_BUF_WRITE_LISTS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = map.lock().unwrap();
    let existed = g.contains_key(&(list as usize));
    let entry = g.entry(list as usize).or_default();
    if mirrored || remap_untracked {
        entry.mark_overflow();
    } else {
        entry.insert(res, va, len, cur_remap_seq);
        if let Some(src_va) = source_va {
            if src_va != va {
                entry.insert(res, src_va, len, cur_remap_seq);
            }
        }
    }
    if !existed {
        PENDING_DIRECT_BUF_WRITE_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

/// Fail-closed marker when a bundle executes on `list` (bundles may contain direct console-buffer
/// writes whose `PendingDirectBufSet` was cleared on `bundle->Close()`).
#[inline]
pub(super) fn mark_pending_direct_console_buf_write_overflow(list: *mut c_void) {
    let map = PENDING_DIRECT_BUF_WRITE_LISTS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = map.lock().unwrap();
    let existed = g.contains_key(&(list as usize));
    g.entry(list as usize).or_default().mark_overflow();
    if !existed {
        PENDING_DIRECT_BUF_WRITE_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(in crate::hle::d3d12x) fn clear_pending_direct_console_buf_write(list: *mut c_void) {
    if PENDING_DIRECT_BUF_WRITE_COUNT.load(Ordering::Relaxed) == 0 {
        return;
    }
    if let Some(map) = PENDING_DIRECT_BUF_WRITE_LISTS.get() {
        let mut g = map.lock().unwrap();
        if g.remove(&(list as usize)).is_some() {
            PENDING_DIRECT_BUF_WRITE_COUNT.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

#[inline]
pub(in crate::hle::d3d12x) fn has_pending_direct_console_buf_write(list: *mut c_void) -> bool {
    if PENDING_DIRECT_BUF_WRITE_COUNT.load(Ordering::Relaxed) == 0 {
        return false;
    }
    if !super::super::bind::is_uma_uav_dirty(list) {
        clear_pending_direct_console_buf_write(list);
        return false;
    }
    PENDING_DIRECT_BUF_WRITE_LISTS
        .get()
        .is_some_and(|map| map.lock().unwrap().contains_key(&(list as usize)))
}

/// True iff `list` has an unflushed direct PC write targeting console buffer `res`, any
/// overlapping/mirrored/remapped VA range (including paired GPU-view aliases or physical-page
/// remaps recorded since the write), or overflowed `PENDING_DIRECT_BUF_CAP` / executed a bundle /
/// `res == 0`.
#[inline]
pub(in crate::hle::d3d12x) fn has_pending_direct_console_buf_write_to(
    list: *mut c_void,
    res: usize,
) -> bool {
    if PENDING_DIRECT_BUF_WRITE_COUNT.load(Ordering::Relaxed) == 0 {
        return false;
    }
    if !super::super::bind::is_uma_uav_dirty(list) {
        clear_pending_direct_console_buf_write(list);
        return false;
    }
    // Resolve `res`'s VA range and mirror aliases BEFORE taking `PENDING_DIRECT_BUF_WRITE_LISTS`
    // so locks remain strictly leaf-only and non-nested.
    let query_range = if res == 0 { None } else { real::console_buffer(res) };
    let query_mirrored = query_range.is_some_and(|(q_va, q_len)| {
        crate::hle::kernelx::mirrors::any_mapped()
            && crate::hle::kernelx::mirrors::touched(q_va, q_len)
    });
    let query_source = if !query_mirrored && crate::hle::kernelx::mirrors::any_pairs() {
        query_range.and_then(|(q_va, q_len)| {
            crate::hle::kernelx::mirrors::source(q_va).map(|src_va| (src_va, q_len))
        })
    } else {
        None
    };
    let snap = PENDING_DIRECT_BUF_WRITE_LISTS
        .get()
        .and_then(|map| map.lock().unwrap().get(&(list as usize)).copied());
    let Some(set) = snap else {
        return false;
    };
    if set.overflow || res == 0 {
        return true;
    }
    let n = set.len as usize;
    if n == 0 {
        return false;
    }
    if query_mirrored || !super::super::vram::alias_invalidate_enabled() {
        return true;
    }
    if set.matches(res, query_range, query_source) {
        return true;
    }
    if super::super::vram::current_remap_seq() != set.remap_seq {
        let mut check_ranges = [(0usize, 0usize); PENDING_DIRECT_BUF_CAP + 2];
        let mut check_len = 0usize;
        for &(_, v, l) in &set.bufs[..n] {
            check_ranges[check_len] = (v, v.saturating_add(l));
            check_len += 1;
        }
        if let Some((q_va, q_len)) = query_range {
            check_ranges[check_len] = (q_va, q_va.saturating_add(q_len));
            check_len += 1;
        }
        if let Some((src_va, src_len)) = query_source {
            check_ranges[check_len] = (src_va, src_va.saturating_add(src_len));
            check_len += 1;
        }
        if super::super::vram::remap_overlaps_any_since(
            set.remap_seq,
            &check_ranges[..check_len],
        ) {
            return true;
        }
    }
    false
}

#[inline]
fn global_barrier_flushes_direct_buf_writes(gb: &D3D12_GLOBAL_BARRIER, direct: bool) -> bool {
    if enhanced_barriers::is_full_global_sync(gb) {
        return true;
    }
    // Require full buffer/UMA consumer coverage (including CBV/PREDICATION/CLEAR_UAV/RT_AS) AND
    // explicit `COPY | CLEAR_UAV` + `COPY_DEST | UAV` producer coverage so narrow/partial global
    // barriers never drop pending direct console-buffer writes.
    if !enhanced_barriers::flushes_uma_buffer_scopes(gb, direct) {
        return false;
    }
    let sb = gb.SyncBefore.0 as u32;
    let ab = gb.AccessBefore.0 as u32;
    let sync_before_ok = (sb & D3D12_BARRIER_SYNC_ALL.0 as u32) != 0
        || ((sb & D3D12_BARRIER_SYNC_COPY.0 as u32) != 0
            && (sb & D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32) != 0);
    let access_before_ok = gb.AccessBefore == D3D12_BARRIER_ACCESS_COMMON
        || ((ab & D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32) != 0
            && (ab & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32) != 0);
    sync_before_ok && access_before_ok
}

#[inline]
fn fallback_global_for_list_type(ty: D3D12_COMMAND_LIST_TYPE) -> Option<D3D12_GLOBAL_BARRIER> {
    if ty == D3D12_COMMAND_LIST_TYPE_DIRECT {
        Some(enhanced_barriers::slot146_fallback_global_barrier(true))
    } else if ty == D3D12_COMMAND_LIST_TYPE_COMPUTE {
        Some(enhanced_barriers::slot146_fallback_global_barrier(false))
    } else if ty == D3D12_COMMAND_LIST_TYPE_COPY {
        Some(enhanced_barriers::copy_queue_global_barrier())
    } else {
        None
    }
}

/// Choose the fallback `D3D12_GLOBAL_BARRIER` during `resource_barrier_x_inner` reconciliation:
/// preserves `copy_queue_global_barrier()` on `COPY` lists and escalates to full
/// `SYNC_ALL / ACCESS_COMMON` whenever `force_full_sync` is required (e.g., castable `Skip`/
/// `Emit`/`EmitMany` needing a non-UAV/non-SRV flush, collapsed castable aliasing, or empty
/// fail-closed `#146` skip under `UCL_SCOPED_BARRIERS=1` where `enhanced_slot146_global` started
/// as `None`).
#[inline]
fn fallback_global_for_reconcile(
    ty: D3D12_COMMAND_LIST_TYPE,
    force_full_sync: bool,
) -> Option<D3D12_GLOBAL_BARRIER> {
    if ty == D3D12_COMMAND_LIST_TYPE_COPY {
        return Some(enhanced_barriers::copy_queue_global_barrier());
    }
    if force_full_sync
        && (ty == D3D12_COMMAND_LIST_TYPE_DIRECT || ty == D3D12_COMMAND_LIST_TYPE_COMPUTE)
    {
        return Some(enhanced_barriers::full_global_barrier());
    }
    fallback_global_for_list_type(ty)
}

/// Queue- and RT/DS-aware texture-only alias global barrier for `TexAliasScope::TextureOnlyAlias`.
///
/// Because `D3D12_GLOBAL_BARRIER` forbids combining layout-exclusive texture accesses
/// (`RENDER_TARGET`, `DEPTH_STENCIL_*`, `RESOLVE_*`) with `UNORDERED_ACCESS`/`SHADER_RESOURCE`/
/// `COPY_*`, `texture_only_alias_global_barrier` only synchronizes layout-compatible shader/copy
/// texture scopes. Whenever a `DIRECT` list may hold unflushed RT/DS/Resolve work
/// (`is_rt_ds_dirty || is_legacy_uav_only`), promote to `full_global_barrier()` (`SYNC_ALL` /
/// `ACCESS_COMMON`) so aliased RT/DS -> UAV/SRV transitions never drop RT/DS cache flushes.
#[inline]
unsafe fn tex_alias_global_for_list(
    this: *mut c_void,
    ty: D3D12_COMMAND_LIST_TYPE,
) -> D3D12_GLOBAL_BARRIER {
    if ty == D3D12_COMMAND_LIST_TYPE_COPY {
        enhanced_barriers::copy_queue_global_barrier()
    } else if ty == D3D12_COMMAND_LIST_TYPE_DIRECT
        && (super::super::bind::is_rt_ds_dirty(this)
            || super::super::bind::is_legacy_uav_only(this))
    {
        enhanced_barriers::full_global_barrier()
    } else {
        enhanced_barriers::texture_only_alias_global_barrier(ty == D3D12_COMMAND_LIST_TYPE_DIRECT)
    }
}

/// Inline stack capacity of [`ScopedBufferPlan`] before spilling to heap up to
/// [`SCOPED_ENHANCED_BUF_CAP`].
const SCOPED_ENHANCED_BUF_INLINE: usize = 8;

/// Maximum deduplicated UMA-window `D3D12_BUFFER_BARRIER`s (or active `#146` buffer barrier
/// entries) emitted per `#146` / `#26` call before failing closed to `D3D12_GLOBAL_BARRIER`.
const SCOPED_ENHANCED_BUF_CAP: usize = 32;

/// Scoped buffer barrier plan for `#146` / `#26` under `UCL_SCOPED_BARRIERS=1` +
/// `UCL_ENHANCED_BARRIERS=1`: deduplicated `COMMON`-initial UMA window buffers emitted via
/// `D3D12_BUFFER_BARRIER(two_pass_uav_buffer_params(direct))`. Keeps `<= 8` entries inline on the
/// stack and spills transparently to heap up to 32 entries. Console buffer handles are NEVER mixed
/// into `D3D12_BUFFER_BARRIER` (on `#146`, producer accesses hit the UMA window directly; on
/// `#26`, any legacy `UAV(c)` / `Transition(c)` stays in-place in `out`).
struct ScopedBufferPlan {
    uma_windows: super::super::barrier_groups::SmallBuf<usize, SCOPED_ENHANCED_BUF_INLINE>,
}

impl ScopedBufferPlan {
    #[inline]
    fn new() -> Self {
        Self {
            uma_windows: super::super::barrier_groups::SmallBuf::new(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.uma_windows.is_empty()
    }

    #[inline]
    fn clear(&mut self) {
        self.uma_windows = super::super::barrier_groups::SmallBuf::new();
    }

    #[inline]
    fn try_push(&mut self, win_raw: usize) -> bool {
        if !self.uma_windows.contains(&win_raw) {
            if self.uma_windows.len() >= SCOPED_ENHANCED_BUF_CAP {
                return false;
            }
            self.uma_windows.push(win_raw);
        }
        true
    }
}

/// Legacy states touching RenderTarget, DepthStencil, Resolve, or Shading-Rate stages/caches,
/// which `texture_only_alias_global_barrier` and `slot146_fallback_global_barrier` intentionally
/// omit (requiring `full_global_barrier()` when aliased).
const RT_DS_RESOLVE_STATES: u32 = 0x4 | 0x10 | 0x20 | 0x1000 | 0x2000 | 0x100_0000;

/// Strictly read-only non-zero texture states: `NON_PIXEL_SHADER_RESOURCE | PIXEL_SHADER_RESOURCE |
/// COPY_SOURCE`.
const READ_ONLY_TEX_STATES: u32 = 0x40 | 0x80 | 0x800;

/// Pure shader UAV/SRV non-zero texture states: `UNORDERED_ACCESS | NON_PIXEL_SHADER_RESOURCE |
/// PIXEL_SHADER_RESOURCE`.
const PURE_TEX_UAV_SRV_STATES: u32 = UNORDERED_ACCESS | 0x40 | 0x80;

/// Parse `UCL_SCOPED_ALIAS_BARRIERS` (default OFF; `"1"`, `"true"`, or `"on"` enables sound
/// castable/texture-alias scoping and subsumed alias global-barrier deduplication).
fn parse_env_scoped_alias_barriers(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "on")
    )
}

#[cfg(test)]
std::thread_local! {
    static TEST_SCOPED_ALIAS_BARRIERS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
struct ScopedAliasBarriersGuard(Option<bool>);

#[cfg(test)]
impl Drop for ScopedAliasBarriersGuard {
    fn drop(&mut self) {
        TEST_SCOPED_ALIAS_BARRIERS.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
fn set_scoped_alias_barriers_for_test(val: Option<bool>) -> ScopedAliasBarriersGuard {
    ScopedAliasBarriersGuard(TEST_SCOPED_ALIAS_BARRIERS.with(|c| c.replace(val)))
}

/// Whether `UCL_SCOPED_ALIAS_BARRIERS=1` (opt-in, default OFF for clean A/B isolation) enables:
/// - scoping `Unaliased` non-UAV `CastablePrimary` `Emit` transitions, read-only `Skip` no-ops,
///   `END_ONLY` `Skip`/`EmitMany` UAV syncs, and out-of-UAV `EmitMany` transitions without
///   escalating to global full sync;
/// - lowering `TextureOnlyAlias` castable barriers and `Unaliased` non-RT/DS/UAV `#146` same-state
///   texture syncs onto narrow `texture_only_alias_global_barrier` (promoting safely to
///   `full_global_barrier()` whenever RT/DS states or `is_rt_ds_dirty` apply);
/// - keeping pure UAV/SRV `MayAliasBuffer` castable fallbacks on queue-appropriate UMA global sync
///   (instead of unconditional `SYNC_ALL`) and deduplicating back-to-back alias global barriers
///   subsumed by an already-emitted `last_global_barrier` with zero intervening GPU work.
fn scoped_alias_barriers_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_SCOPED_ALIAS_BARRIERS.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_env_scoped_alias_barriers(
            std::env::var("UCL_SCOPED_ALIAS_BARRIERS").ok().as_deref(),
        );
        if on {
            crate::xlog_info!(
                "D3D12.X: UCL_SCOPED_ALIAS_BARRIERS=1 – scoping castable/texture-alias barriers and deduplicating subsumed alias global barriers"
            );
        }
        on
    })
}

/// Parse `UCL_SCOPED_UMA_BUF_BARRIERS` (default ON; `"0"`, `"false"`, or `"off"` disables
/// `D3D12_BUFFER_BARRIER` downgrade on UMA window buffers and keeps them on `D3D12_GLOBAL_BARRIER`).
fn parse_env_scoped_uma_buf_barriers(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off")
    )
}

#[cfg(test)]
std::thread_local! {
    static TEST_SCOPED_UMA_BUF_BARRIERS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
struct ScopedUmaBufBarriersGuard(Option<bool>);

#[cfg(test)]
impl Drop for ScopedUmaBufBarriersGuard {
    fn drop(&mut self) {
        TEST_SCOPED_UMA_BUF_BARRIERS.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
fn set_scoped_uma_buf_barriers_for_test(val: Option<bool>) -> ScopedUmaBufBarriersGuard {
    ScopedUmaBufBarriersGuard(TEST_SCOPED_UMA_BUF_BARRIERS.with(|c| c.replace(val)))
}

/// Whether `#146` and `#26` UMA buffer barriers under `UCL_ENHANCED_BARRIERS=1` +
/// `UCL_SCOPED_BARRIERS=1` may downgrade to `D3D12_BUFFER_BARRIER` on the backing UMA window
/// buffer (`UCL_SCOPED_UMA_BUF_BARRIERS=0` forces all three UMA `scoped_bufs` sites back onto
/// `D3D12_GLOBAL_BARRIER` for clean A/B isolation and NVIDIA L2 workaround parity).
fn scoped_uma_buf_barriers_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_SCOPED_UMA_BUF_BARRIERS.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_env_scoped_uma_buf_barriers(
            std::env::var("UCL_SCOPED_UMA_BUF_BARRIERS").ok().as_deref(),
        );
        if !on {
            crate::xlog_info!(
                "D3D12.X: UCL_SCOPED_UMA_BUF_BARRIERS=0 – keeping UMA window buffer barriers on D3D12_GLOBAL_BARRIER"
            );
        }
        on
    })
}

#[cfg(test)]
std::thread_local! {
    static TEST_SCOPED_UMA_WINDOW: std::cell::RefCell<Option<Box<dyn Fn(usize, usize) -> Option<usize>>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) struct ScopedUmaWindowGuard(Option<Box<dyn Fn(usize, usize) -> Option<usize>>>);

#[cfg(test)]
impl Drop for ScopedUmaWindowGuard {
    fn drop(&mut self) {
        TEST_SCOPED_UMA_WINDOW.with(|c| *c.borrow_mut() = self.0.take());
    }
}

#[cfg(test)]
pub(super) fn set_scoped_uma_window_for_test(
    f: impl Fn(usize, usize) -> Option<usize> + 'static,
) -> ScopedUmaWindowGuard {
    let prev = TEST_SCOPED_UMA_WINDOW.with(|c| c.borrow_mut().replace(Box::new(f)));
    ScopedUmaWindowGuard(prev)
}

use super::super::barrier_groups::fast_readable_slice;

/// Lock-free verified-once cache of real process-lifetime UMA window raw pointers (from
/// `real::uma_window_buffer_gpu`, never freed/reused for the lifetime of the process) already
/// proven to be readable `ALLOW_UNORDERED_ACCESS` buffers.
static VERIFIED_UMA_WINDOWS: [AtomicUsize; crate::gpu::uma::MAX_HEAP_WINDOWS] =
    [const { AtomicUsize::new(0) }; crate::gpu::uma::MAX_HEAP_WINDOWS];

unsafe fn is_verified_real_uma_window(win_raw: usize) -> bool {
    for slot in &VERIFIED_UMA_WINDOWS {
        let v = slot.load(Ordering::Acquire);
        if v == win_raw {
            return true;
        }
        if v == 0 {
            break;
        }
    }
    if !enhanced_barriers::is_readable_verified_uav_buffer_raw(win_raw) {
        return false;
    }
    for slot in &VERIFIED_UMA_WINDOWS {
        let cur = slot.load(Ordering::Acquire);
        if cur == win_raw {
            return true;
        }
        if cur == 0
            && slot
                .compare_exchange(0, win_raw, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            return true;
        }
    }
    true
}

#[inline]
fn lookup_scoped_uma_window(va: usize, len: usize) -> Option<(usize, bool)> {
    #[cfg(test)]
    if let Some(win) = TEST_SCOPED_UMA_WINDOW.with(|c| c.borrow().as_ref().and_then(|f| f(va, len))) {
        return Some((win, false));
    }
    real::uma_window_buffer_gpu(va, len).map(|(w, _)| (w, true))
}

/// Resolve a console buffer handle `res` to `(uma_window_raw, res_has_uav)` ONLY when:
/// - `res` is a live UMA console buffer (`real::console_buffer(res) == Some((va, len))`),
/// - `[va, va + len)` lies completely inside ONE verified non-console `COMMON` UMA window buffer,
/// - ZERO placed VRAM resources overlap `[va, va + len)`, and
/// - ZERO other live or pending-`late_release` console buffers overlap `[va, va + len)`.
///
/// Fails closed (`None`) on NULL, non-UMA/unknown/unreadable handles, placement/console aliasing,
/// lock contention, or non-buffer resources so callers emit `D3D12_GLOBAL_BARRIER`.
unsafe fn resolve_scoped_uma_buffer_target(res: usize) -> Option<(usize, bool)> {
    if res == 0 {
        return None;
    }
    let (va, len) = real::console_buffer(res)?;
    if len == 0 {
        return None;
    }
    let (win_raw, from_real_uma) = lookup_scoped_uma_window(va, len)?;
    if win_raw == 0 || real::console_buffer(win_raw).is_some() {
        return None;
    }
    let win_ok = if from_real_uma {
        is_verified_real_uma_window(win_raw)
    } else {
        enhanced_barriers::is_readable_verified_uav_buffer_raw(win_raw)
    };
    if !win_ok {
        return None;
    }
    if crate::hle::kernelx::mirrors::blocks_scoped_barrier(va, len) {
        return None;
    }
    if super::super::placements::try_any_placement_overlaps_va(va, len).unwrap_or(true) {
        return None;
    }
    if real::try_any_other_console_buffer_overlaps_va(va, len, res).unwrap_or(true) {
        return None;
    }
    let flags = if real::is_adopted(res as *mut c_void) {
        enhanced_barriers::read_adopted_buffer_flags(res)?
    } else {
        enhanced_barriers::read_verified_buffer_flags(res)?
    };
    let has_uav = (flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) != 0;
    Some((win_raw, has_uav))
}

/// Attempt to plan scoped UMA-window `D3D12_BUFFER_BARRIER`s for `#146 Barrier(n, barriers)`
/// under `UCL_SCOPED_BARRIERS=1` + `UCL_ENHANCED_BARRIERS=1`.
///
/// Succeeds (`Some(plan)`) ONLY when:
/// - `groups` is readable with ZERO `GLOBAL` groups and ZERO unknown group types,
/// - there are `1..=SCOPED_ENHANCED_BUF_CAP` active `BUFFER` barriers needing synchronization,
/// - EVERY active `BUFFER` barrier has non-null `pResource`, clean non-COPY/non-COMMON/non-RT_AS
///   scopes (`slot146_buffer_scopes_allow_scoped`), and resolves cleanly via
///   [`resolve_scoped_uma_buffer_target`].
/// Otherwise returns `None` so `uav_barrier_x` fails closed cleanly to `D3D12_GLOBAL_BARRIER`.
unsafe fn try_plan_slot146_scoped_buffers(
    list: *mut c_void,
    n: u32,
    barriers: *const c_void,
    direct: bool,
) -> Option<ScopedBufferPlan> {
    if !scoped_uma_buf_barriers_enabled() || n == 0 || barriers.is_null() {
        return None;
    }
    let count = (n as usize).min(256);
    if !fast_readable_slice(barriers as *const D3D12_BARRIER_GROUP, count) {
        return None;
    }
    let mut plan = ScopedBufferPlan::new();
    let mut active_bufs = 0usize;
    for grp in std::slice::from_raw_parts(barriers as *const D3D12_BARRIER_GROUP, count) {
        let nb = (grp.NumBarriers as usize).min(4096);
        if nb == 0 {
            continue;
        }
        match grp.Type {
            D3D12_BARRIER_TYPE_TEXTURE => {
                // Defense in depth: fail closed to global sync if any texture barrier array is
                // unreadable/misaligned or carries `ACCESS_UNORDERED_ACCESS` on non-UAV layouts
                // (where a legacy texture transition cannot provide a UAV cache flush).
                let p = grp.Anonymous.pTextureBarriers;
                if !fast_readable_slice(p, nb) {
                    return None;
                }
                let is_uav_layout = |l: D3D12_BARRIER_LAYOUT| {
                    matches!(
                        l,
                        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
                            | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS
                            | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS
                    )
                };
                let is_rt_or_dsw_layout = |l: D3D12_BARRIER_LAYOUT| {
                    matches!(
                        l,
                        D3D12_BARRIER_LAYOUT_RENDER_TARGET
                            | D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE
                    )
                };
                for tb in std::slice::from_raw_parts(p, nb) {
                    let has_uav_access = ((tb.AccessBefore.0 | tb.AccessAfter.0)
                        & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0)
                        != 0;
                    if has_uav_access
                        && !is_uav_layout(tb.LayoutBefore)
                        && !is_uav_layout(tb.LayoutAfter)
                    {
                        return None;
                    }
                    if tb.LayoutBefore == tb.LayoutAfter
                        && is_rt_or_dsw_layout(tb.LayoutBefore)
                        && super::super::barrier_groups::buffer_or_global_entry_needs_sync(
                            tb.SyncBefore.0 as u32,
                            tb.SyncAfter.0 as u32,
                            tb.AccessBefore.0 as u32,
                            tb.AccessAfter.0 as u32,
                        )
                    {
                        return None;
                    }
                }
            }
            D3D12_BARRIER_TYPE_BUFFER => {
                let p = grp.Anonymous.pBufferBarriers;
                if !fast_readable_slice(p, nb) {
                    return None;
                }
                for bb in std::slice::from_raw_parts(p, nb) {
                    let sb = bb.SyncBefore.0 as u32;
                    let sa = bb.SyncAfter.0 as u32;
                    let ab = bb.AccessBefore.0 as u32;
                    let aa = bb.AccessAfter.0 as u32;
                    if !super::super::barrier_groups::buffer_or_global_entry_needs_sync(sb, sa, ab, aa) {
                        continue;
                    }
                    active_bufs += 1;
                    if active_bufs > SCOPED_ENHANCED_BUF_CAP {
                        return None;
                    }
                    if !enhanced_barriers::slot146_buffer_scopes_allow_scoped(sb, sa, ab, aa, direct)
                    {
                        return None;
                    }
                    let r: usize = transmute_copy(&bb.pResource);
                    if has_pending_direct_console_buf_write_to(list, r) {
                        return None;
                    }
                    let (win_raw, _) = resolve_scoped_uma_buffer_target(r)?;
                    if !plan.try_push(win_raw) {
                        return None;
                    }
                }
            }
            _ => return None,
        }
    }
    (!plan.is_empty()).then_some(plan)
}

unsafe fn emit_slot146_global_or_legacy(
    this: *mut c_void,
    ty: D3D12_COMMAND_LIST_TYPE,
    gb_opt: Option<D3D12_GLOBAL_BARRIER>,
) -> bool {
    if ty == D3D12_COMMAND_LIST_TYPE_COPY {
        let gb = enhanced_barriers::copy_queue_global_barrier();
        if can_elide_subsumed_global_barrier(this, &gb, false) {
            super::super::barrier_stats::note_uav_null_elided_clean(1);
            return false;
        }
        if enhanced_barriers::emit_global_barrier(this, gb) {
            super::super::bind::note_last_global_barrier(this, &gb);
            return true;
        }
        // Copy lists never take legacy `D3D12_RESOURCE_BARRIER_TYPE_UAV` (matches `flush_barrier`).
        return false;
    }
    if ty == D3D12_COMMAND_LIST_TYPE_DIRECT || ty == D3D12_COMMAND_LIST_TYPE_COMPUTE {
        let direct = ty == D3D12_COMMAND_LIST_TYPE_DIRECT;
        let gb = gb_opt.unwrap_or_else(|| enhanced_barriers::slot146_fallback_global_barrier(direct));
        if enhanced_barriers::enabled() && can_elide_subsumed_global_barrier(this, &gb, direct) {
            super::super::barrier_stats::note_uav_null_elided_clean(1);
            return false;
        }
        if enhanced_barriers::emit_global_barrier(this, gb) {
            apply_enhanced_global_clean_state(this, &gb, direct, true);
            return true;
        }
        emit_uav_barrier_pc(this, super::super::barrier_stats::UavNullOrigin::Slot146);
        return true;
    }
    false
}

enum ScopedUavTargets {
    One(usize),
    Many(Vec<usize>),
}

impl ScopedUavTargets {
    #[inline]
    fn as_slice(&self) -> &[usize] {
        match self {
            Self::One(r) => std::slice::from_ref(r),
            Self::Many(v) => v.as_slice(),
        }
    }
}

enum ScopedUavOutcome {
    Unaliased(ScopedUavTargets),
    /// Provably unaliased texture lacking `ALLOW_UNORDERED_ACCESS`, `ALLOW_RENDER_TARGET`, and
    /// `ALLOW_DEPTH_STENCIL` (e.g. `#146` `COMMON -> COMMON` copy/SRV sync): safe to lower to
    /// narrow `texture_only_alias_global_barrier` under `UCL_SCOPED_ALIAS_BARRIERS=1`.
    UnaliasedNonUavTex,
    TextureOnlyAlias,
    MayAliasBuffer,
}

/// Resolve a texture handle for scoped `D3D12_RESOURCE_BARRIER_TYPE_UAV`:
/// - `Unaliased(targets)` when `vram::texture_alias_scope(canon) == TexAliasScope::Unaliased` and
///   the texture carries `ALLOW_UNORDERED_ACCESS` (or has an active `depth_uav` twin);
/// - `UnaliasedNonUavTex` (under `UCL_SCOPED_ALIAS_BARRIERS=1`) when `Unaliased` without UAV,
///   render-target, or depth-stencil flags (narrow texture-only shader/copy sync);
/// - `TextureOnlyAlias` when `vram::texture_alias_scope(canon) == TexAliasScope::TextureOnlyAlias`
///   (zero overlapping console buffers, mirrors, or physical-page aliasing -> narrow texture-only
///   global barrier under Enhanced Barriers);
/// - `MayAliasBuffer` otherwise (fail closed to full global sync).
unsafe fn resolve_scoped_uav_outcome(res: usize) -> ScopedUavOutcome {
    let canon = super::super::barrier_groups::cached_castable_barrier_info(res).canonical_or(res);
    match super::super::vram::texture_alias_scope(canon) {
        super::super::vram::TexAliasScope::MayAliasBuffer => return ScopedUavOutcome::MayAliasBuffer,
        super::super::vram::TexAliasScope::TextureOnlyAlias => return ScopedUavOutcome::TextureOnlyAlias,
        super::super::vram::TexAliasScope::Unaliased => {}
    }
    // Hit `barrier_groups::DESC_CACHE` first to avoid per-barrier `ID3D12Resource::GetDesc()` COM
    // calls; `resolve_tex_desc` falls back to `GetDesc()` on miss and returns `None` for buffers.
    let Some(cached) = super::super::barrier_groups::resolve_tex_desc(
        canon,
        || real::is_adopted(canon as *mut c_void),
        || {
            let r = canon as *mut c_void;
            Some(ID3D12Resource::from_raw_borrowed(&r)?.GetDesc())
        },
    ) else {
        return ScopedUavOutcome::MayAliasBuffer;
    };
    if cached.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32 != 0 {
        return ScopedUavOutcome::Unaliased(ScopedUavTargets::One(canon));
    }
    if super::super::depth_uav::any() {
        if let Some(twins) = super::super::depth_uav::try_twins_of(canon) {
            return ScopedUavOutcome::Unaliased(ScopedUavTargets::Many(twins));
        }
    }
    const RT_DS_FLAGS: u32 = (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0
        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) as u32;
    if scoped_alias_barriers_enabled() && (cached.flags & RT_DS_FLAGS) == 0 {
        return ScopedUavOutcome::UnaliasedNonUavTex;
    }
    ScopedUavOutcome::MayAliasBuffer
}

/// Legacy buffer-transition fallback when `UCL_COPY_BARRIERS` (default on) requires a copy/indirect-covering
/// barrier in `#146` legacy mode and the device does not expose Enhanced Barriers
/// (`ID3D12GraphicsCommandList7::Barrier`). Emits real `D3D12_RESOURCE_BARRIER_TYPE_TRANSITION`
/// barriers (`before -> target -> COMMON`) on the affected UMA window / UAV buffers (and
/// `COPY_DEST -> COMMON` on pending direct-written console buffers), always including `UAV(NULL)`
/// in the first batch so shader writes to textures remain ordered (never `UAV(NULL)` alone when
/// there is a buffer to protect).
unsafe fn emit_legacy_copy_buffer_transitions(
    this: *mut c_void,
    plan: Option<&super::super::barrier_groups::BarrierPlan>,
) {
    static LOGGED_ONCE: AtomicBool = AtomicBool::new(false);
    if !LOGGED_ONCE.swap(true, Ordering::Relaxed) {
        crate::xlog_info!(
            "D3D12.X: UCL_COPY_BARRIERS: Enhanced Barriers not supported on this device/list – using legacy buffer transition fallback"
        );
    }
    let mut uav_targets: super::super::barrier_groups::SmallBuf<usize, 16> =
        super::super::barrier_groups::SmallBuf::new();
    let mut copy_dest_targets: super::super::barrier_groups::SmallBuf<usize, 8> =
        super::super::barrier_groups::SmallBuf::new();
    let push_all_uma = |dst: &mut super::super::barrier_groups::SmallBuf<usize, 16>| {
        let (raws, count) = real::uma_window_raws();
        for &raw in &raws[..count] {
            if raw != 0 && !dst.contains(&raw) {
                dst.push(raw);
            }
        }
    };
    if let Some(p) = plan {
        let mut need_all_uma = false;
        for &r in p.copy_scope_buffers.as_slice() {
            if let Some((va, len)) = real::console_buffer(r) {
                if p.copy_scope_has_copy_dest_before && has_pending_direct_console_buf_write_to(this, r) {
                    if !copy_dest_targets.contains(&r) {
                        copy_dest_targets.push(r);
                    }
                }
                if let Some((win_raw, _)) = lookup_scoped_uma_window(va, len) {
                    if win_raw != 0 && !uav_targets.contains(&win_raw) {
                        uav_targets.push(win_raw);
                    }
                } else {
                    need_all_uma = true;
                }
            } else if enhanced_barriers::is_readable_verified_uav_buffer_raw(r) {
                if !uav_targets.contains(&r) {
                    uav_targets.push(r);
                }
            } else {
                need_all_uma = true;
            }
        }
        if p.copy_scope_has_global_or_unknown
            || need_all_uma
            || (uav_targets.is_empty() && copy_dest_targets.is_empty())
        {
            push_all_uma(&mut uav_targets);
        }
    } else {
        push_all_uma(&mut uav_targets);
    }

    let raw_target = plan
        .map(|p| p.copy_fallback_target_state)
        .filter(|&s| s != 0)
        .unwrap_or(D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
    let after_state = match raw_target {
        x if x == D3D12_RESOURCE_STATE_COPY_DEST.0 as u32 => x,
        x if x == D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0 as u32 => x,
        _ => D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32,
    };
    let before_state = if super::super::bind::has_list_uav_write(this) {
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32
    } else {
        D3D12_RESOURCE_STATE_COMMON.0 as u32
    };
    let all_subs = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    let mut pre_batch = InlineBarriers::with_capacity(uav_targets.len() + copy_dest_targets.len() + 1);
    for &buf in uav_targets.as_slice() {
        pre_batch.push([
            0,
            0,
            buf as u32,
            (buf as u64 >> 32) as u32,
            all_subs,
            before_state,
            after_state,
            0,
        ]);
    }
    for &cb in copy_dest_targets.as_slice() {
        if !uav_targets.contains(&cb) {
            pre_batch.push([
                0,
                0,
                cb as u32,
                (cb as u64 >> 32) as u32,
                all_subs,
                D3D12_RESOURCE_STATE_COPY_DEST.0 as u32,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                0,
            ]);
        }
    }
    let rb = pc::<unsafe extern "system" fn(*mut c_void, u32, *const [u32; 8])>(
        this,
        PC_RESOURCE_BARRIER,
    );
    // Always include `UAV(NULL)` in the first batch so shader writes to textures remain ordered
    // alongside the buffer transitions (or alone when zero UMA/UAV buffers exist).
    let pre_transitions = pre_batch.len() as u64;
    pre_batch.push([2u32, 0, 0, 0, 0, 0, 0, 0]);
    super::super::barrier_stats::note_pc_barrier_batch(pre_transitions, 1);
    rb(this, pre_batch.len() as u32, pre_batch.as_ptr());
    if !uav_targets.is_empty() {
        let mut post_batch = InlineBarriers::with_capacity(uav_targets.len());
        for &buf in uav_targets.as_slice() {
            post_batch.push([
                0,
                0,
                buf as u32,
                (buf as u64 >> 32) as u32,
                all_subs,
                after_state,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                0,
            ]);
        }
        super::super::barrier_stats::note_pc_barrier_batch(post_batch.len() as u64, 0);
        rb(this, post_batch.len() as u32, post_batch.as_ptr());
    }
    super::super::bind::clear_after_copy_barrier_fallback(this, pre_transitions > 0);
}

unsafe fn emit_slot146_copy_barrier(
    this: *mut c_void,
    ty: D3D12_COMMAND_LIST_TYPE,
    gb: D3D12_GLOBAL_BARRIER,
    plan: Option<&super::super::barrier_groups::BarrierPlan>,
) -> bool {
    let direct = ty == D3D12_COMMAND_LIST_TYPE_DIRECT;
    if enhanced_barriers::emit_global_barrier_if_supported(this, gb) {
        apply_enhanced_global_clean_state(this, &gb, direct, true);
    } else {
        emit_legacy_copy_buffer_transitions(this, plan);
    }
    super::super::barrier_stats::note_copy_barrier_emitted();
    true
}

/// command list #146 console compute/UAV barrier (used by `XboxBvhBuilder.dll` between BVH
/// build passes and by titles using enhanced barriers): translates barrier groups (`barrier_groups`)
/// into legacy transitions routed through `resource_barrier_x`. Under default mode, emits a global
/// UAV barrier upfront (eliding repeat global `UAV(NULL)` on a clean list when
/// `UCL_ELIDE_CLEAN_UAV_BARRIERS` is on); under `UCL_SCOPED_BARRIERS=1`, skips the global UAV
/// barrier for pure non-UAV texture transitions and scopes known-unaliased texture UAV-to-UAV
/// barriers.
pub(in crate::hle::d3d12x) unsafe extern "system" fn uav_barrier_x(this: *mut c_void, n: u32, barriers: *const c_void) {
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListBarrier);
    let ty = tracked_list_type(this).unwrap_or_else(|| list_type(this));
    let direct = ty == D3D12_COMMAND_LIST_TYPE_DIRECT;
    let is_copy = ty == D3D12_COMMAND_LIST_TYPE_COPY;
    if !super::super::barrier_groups::enabled() {
        let use_enhanced =
            enhanced_barriers::enabled() && (direct || ty == D3D12_COMMAND_LIST_TYPE_COMPUTE || is_copy);
        if !use_enhanced && (direct || ty == D3D12_COMMAND_LIST_TYPE_COMPUTE) {
            let elide_on = super::super::barrier_stats::elide_clean_uav_barriers_enabled();
            let is_dirty = super::super::bind::is_uav_dirty(this);
            let is_leg_only = super::super::bind::is_legacy_uav_only(this);
            if elide_on && !is_dirty && is_leg_only {
                super::super::barrier_stats::note_copy_barrier_would_elide();
            }
            if super::super::barrier_stats::copy_barriers_enabled() {
                let gb = enhanced_barriers::full_global_barrier();
                if can_elide_subsumed_global_barrier(this, &gb, direct)
                    || (elide_on && !is_dirty && !is_leg_only)
                {
                    super::super::barrier_stats::note_uav_null_elided_clean(1);
                } else {
                    emit_slot146_copy_barrier(this, ty, gb, None);
                }
                return;
            }
        }
        let elide_clean = super::super::barrier_stats::elide_clean_uav_barriers_enabled()
            && !super::super::bind::is_uav_dirty(this)
            && !(use_enhanced && !is_copy && super::super::bind::is_legacy_uav_only(this));
        if elide_clean {
            super::super::barrier_stats::note_uav_null_elided_clean(1);
        } else {
            let gb = if is_copy {
                enhanced_barriers::copy_queue_global_barrier()
            } else {
                enhanced_barriers::full_global_barrier()
            };
            emit_slot146_global_or_legacy(this, ty, Some(gb));
        }
        return;
    }
    let plan = super::super::barrier_groups::plan_barriers(n, barriers, direct);
    for w in &plan.discards {
        if w[5] == D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32 {
            discard_exclusive_rt(this, w);
        }
    }
    // Re-sample clean state after pre-barrier RT discards/clears, which mark `rt_ds_dirty = true`
    // (and `uma_uav_dirty = true`).
    let supports_enhanced_ty = direct || ty == D3D12_COMMAND_LIST_TYPE_COMPUTE || is_copy;
    let use_enhanced = enhanced_barriers::enabled() && supports_enhanced_ty;
    let need_tex_uav_sync = plan.has_texture_uav_transition || !plan.scoped_uav.is_empty();
    let copy_barrier_needed = !use_enhanced
        && (direct || ty == D3D12_COMMAND_LIST_TYPE_COMPUTE)
        && plan.needs_non_uav_scope;
    let would_elide_copy = copy_barrier_needed
        && super::super::barrier_stats::elide_clean_uav_barriers_enabled()
        && !super::super::bind::is_uav_dirty(this)
        && super::super::bind::is_legacy_uav_only(this);
    if would_elide_copy {
        super::super::barrier_stats::note_copy_barrier_would_elide();
    }
    if copy_barrier_needed && super::super::barrier_stats::copy_barriers_enabled() {
        // Never weaker than legacy `UAV(NULL)`: emit at least `slot146_fallback_global_barrier(direct)`
        // (which is `compute_flush_barrier()` on compute lists) — or `full_global_barrier()` when
        // the plan needs RT/DS sync or is unknown — so earlier shader writes are always ordered
        // before copies/indirect reads, and UMA clean elision remains sound.
        let needs_full = plan.had_same_layout_rt_ds
            || plan.enhanced_global.as_ref().is_some_and(|eg| {
                enhanced_barriers::is_full_global_sync(eg)
                    || enhanced_barriers::global_barrier_requires_rt_ds_sync(eg)
            });
        let gb = if needs_full {
            enhanced_barriers::full_global_barrier()
        } else {
            enhanced_barriers::slot146_fallback_global_barrier(direct)
        };
        let req_rt_ds = needs_full || enhanced_barriers::global_barrier_requires_rt_ds_sync(&gb);
        let clean_for_gb = !super::super::bind::is_legacy_uav_only(this)
            && if req_rt_ds {
                !super::super::bind::is_uav_dirty(this)
            } else {
                !super::super::bind::is_uma_uav_dirty(this)
            };
        let can_elide = can_elide_subsumed_global_barrier(this, &gb, direct)
            || (super::super::barrier_stats::elide_clean_uav_barriers_enabled() && clean_for_gb);
        if can_elide {
            super::super::barrier_stats::note_uav_null_elided_clean(1);
        } else {
            emit_slot146_copy_barrier(this, ty, gb, Some(&plan));
        }
        if !plan.transitions.is_empty() {
            let _ = resource_barrier_x_inner(
                this,
                plan.transitions.len() as u32,
                plan.transitions.as_ptr(),
                true,
                plan.has_undefined_or_uav_texture,
                None,
                ScopedBufferPlan::new(),
                None,
                false,
                true,
            );
        }
        for w in &plan.discards {
            if w[6] == D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32 {
                discard_exclusive_rt(this, w);
            }
        }
        return;
    }
    let planned_gb = (!is_copy && use_enhanced).then(|| {
        if plan.had_same_layout_rt_ds {
            enhanced_barriers::full_global_barrier()
        } else {
            enhanced_barriers::slot146_global_for_plan(plan.enhanced_global, need_tex_uav_sync, direct)
        }
    });
    let needs_rt_ds = is_copy
        || plan.had_same_layout_rt_ds
        || planned_gb
            .as_ref()
            .is_none_or(enhanced_barriers::global_barrier_requires_rt_ds_sync);
    let elide_clean = super::super::barrier_stats::elide_clean_uav_barriers_enabled()
        && !(use_enhanced && !is_copy && super::super::bind::is_legacy_uav_only(this))
        && if needs_rt_ds {
            !super::super::bind::is_uav_dirty(this)
        } else {
            !super::super::bind::is_uma_uav_dirty(this)
        };
    emit_slot146_plan(this, n, barriers, ty, elide_clean, &plan);
    for w in &plan.discards {
        if w[6] == D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32 {
            discard_exclusive_rt(this, w);
        }
    }
}

// DiscardResource requires the resource already in RT state. No speculative state
// transitions, extra queue submissions or clears of overlapping/unknown backings.
unsafe fn discard_exclusive_rt(list: *mut c_void, w: &[u32; 8]) {
    let raw = (w[2] as u64 | (w[3] as u64) << 32) as usize;
    if !super::super::vram::texture_is_known_unaliased(raw) { return; }
    let ptr = raw as *mut c_void;
    let Some(tex) = ID3D12Resource::from_raw_borrowed(&ptr) else { return };
    if !discard_color_supported(&tex.GetDesc()) { return; }
    super::note_list_named_use(list as usize, raw, super::super::late_release::list_use::RTV);
    static MODE: OnceLock<u8> = OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("UCL_RT_DISCARD").as_deref() {
        Ok("0" | "off") => 0,
        Ok("zero") => 2,
        _ => 1,
    });
    if mode == 0 { return; }
    type Discard = unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3D12_DISCARD_REGION);
    type Clear = unsafe extern "system" fn(*mut c_void, usize, *const [f32; 4], u32, *const c_void);
    let cleared = mode == 2 && zero_discard_rt(tex, |h| {
        pc::<Clear>(list, 48)(list, h.ptr, &[0.0; 4], 0, std::ptr::null());
    });
    if !cleared {
        pc::<Discard>(list, 51)(list, ptr, std::ptr::null());
    }
    super::super::bind::mark_rt_ds_dirty(list);
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let n = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: explicit RT discard x{n} (zeroed last={cleared})");
    }
}

pub(super) fn discard_color_supported(d: &D3D12_RESOURCE_DESC) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.MipLevels == 1
        && d.DepthOrArraySize == 1 && d.SampleDesc.Count == 1
        && d.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
        && !d.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
        && matches!(d.Format, DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM
            | DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R11G11B10_FLOAT)
}

// Zero is a diagnostic policy only. The API does not specify the discarded value.
// The CPU RTV descriptor is consumed synchronously while recording the clear.
pub(super) unsafe fn zero_discard_rt(tex: &ID3D12Resource, clear: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE)) -> bool {
    let mut device: Option<ID3D12Device> = None;
    if tex.GetDevice(&mut device).is_err() { return false; }
    let Some(device) = device else { return false };
    let Ok(heap) = device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default()
    }) else { return false };
    let handle = heap.GetCPUDescriptorHandleForHeapStart();
    device.CreateRenderTargetView(tex, None, handle);
    clear(handle);
    true
}

unsafe fn emit_slot146_plan(
    this: *mut c_void, n: u32, barriers: *const c_void, ty: D3D12_COMMAND_LIST_TYPE,
    elide_clean: bool, plan: &super::super::barrier_groups::BarrierPlan,
) {
    let direct = ty == D3D12_COMMAND_LIST_TYPE_DIRECT;
    let is_copy = ty == D3D12_COMMAND_LIST_TYPE_COPY;
    let supports_enhanced_ty = direct || ty == D3D12_COMMAND_LIST_TYPE_COMPUTE || is_copy;
    let use_enhanced = enhanced_barriers::enabled() && supports_enhanced_ty;
    let need_tex_uav_sync = plan.has_texture_uav_transition || !plan.scoped_uav.is_empty();
    let plan_global = || {
        if is_copy {
            enhanced_barriers::copy_queue_global_barrier()
        } else if plan.had_same_layout_rt_ds {
            enhanced_barriers::full_global_barrier()
        } else {
            enhanced_barriers::slot146_global_for_plan(plan.enhanced_global, need_tex_uav_sync, direct)
        }
    };
    let mut emitted_global = false;
    match super::super::barrier_stats::scoped_barriers_mode() {
        super::super::barrier_stats::ScopedBarriersMode::Off => {
            if plan.transitions.is_empty() {
                if elide_clean {
                    super::super::barrier_stats::note_uav_null_elided_clean(1);
                } else {
                    emitted_global = emit_slot146_global_or_legacy(this, ty, Some(plan_global()));
                }
                if plan.tex_only_no_uav && emitted_global {
                    super::super::barrier_stats::note_slot146_tex_only_no_uav();
                }
                return;
            }
            if use_enhanced {
                let gb = plan_global();
                let res = resource_barrier_x_inner(
                    this,
                    plan.transitions.len() as u32,
                    plan.transitions.as_ptr(),
                    true,
                    plan.has_undefined_or_uav_texture,
                    Some(gb),
                    ScopedBufferPlan::new(),
                    None,
                    false,
                    false,
                );
                if plan.tex_only_no_uav && res.emitted_global {
                    super::super::barrier_stats::note_slot146_tex_only_no_uav();
                }
                return;
            }
            let upfront_legacy_uav = !elide_clean && !is_copy;
            if elide_clean {
                super::super::barrier_stats::note_uav_null_elided_clean(1);
            } else if !is_copy {
                emit_uav_barrier_pc(this, super::super::barrier_stats::UavNullOrigin::Slot146);
                emitted_global = true;
            }
            if !plan.transitions.is_empty() {
                let res = resource_barrier_x_inner(
                    this,
                    plan.transitions.len() as u32,
                    plan.transitions.as_ptr(),
                    false,
                    false,
                    None,
                    ScopedBufferPlan::new(),
                    None,
                    false,
                    false,
                );
                emitted_global |= res.emitted_global;
                if upfront_legacy_uav
                    && res.fell_back_to_global
                    && !super::super::barrier_stats::elide_clean_uav_barriers_enabled()
                {
                    super::super::barrier_stats::note_slot146_double_uav_null();
                }
            }
            if plan.tex_only_no_uav && emitted_global {
                super::super::barrier_stats::note_slot146_tex_only_no_uav();
            }
            return;
        }
        super::super::barrier_stats::ScopedBarriersMode::ElideOnly => {
            if plan.transitions.is_empty() {
                if elide_clean {
                    super::super::barrier_stats::note_uav_null_elided_clean(1);
                } else {
                    emitted_global = emit_slot146_global_or_legacy(this, ty, Some(plan_global()));
                }
                if plan.tex_only_no_uav && emitted_global {
                    super::super::barrier_stats::note_slot146_tex_only_no_uav();
                }
                return;
            }
            if plan.has_texture_uav_transition {
                super::super::barrier_stats::note_uav_null_elided_scoped(1);
            }
            if use_enhanced {
                let gb = plan_global();
                let res = resource_barrier_x_inner(
                    this,
                    plan.transitions.len() as u32,
                    plan.transitions.as_ptr(),
                    true,
                    plan.has_undefined_or_uav_texture,
                    Some(gb),
                    ScopedBufferPlan::new(),
                    None,
                    false,
                    false,
                );
                if plan.tex_only_no_uav && res.emitted_global {
                    super::super::barrier_stats::note_slot146_tex_only_no_uav();
                }
                return;
            }
            // Keep one global UAV(NULL) upfront and coalesce transitions in the same PC
            // ResourceBarrier call so `resource_barrier_x_inner` sets `any_uav = true` (never
            // emitting a second UAV(NULL) for `uav_transition`) and handles clean-list elision +
            // `need_depth_plan` fail-closed accounting in one authoritative place.
            let mut combined = InlineBarriers::with_capacity(plan.transitions.len() + 1);
            if !is_copy {
                combined.push([2, 0, 0, 0, 0, 0, 0, 0]);
            }
            for &b in plan.transitions.as_slice() {
                combined.push(b);
            }
            let res = resource_barrier_x_inner(
                this,
                combined.len() as u32,
                combined.as_ptr(),
                true,
                false,
                None,
                ScopedBufferPlan::new(),
                None,
                false,
                false,
            );
            if plan.tex_only_no_uav && res.emitted_global {
                super::super::barrier_stats::note_slot146_tex_only_no_uav();
            }
            return;
        }
        super::super::barrier_stats::ScopedBarriersMode::Full => {}
    }
    let mut combined = InlineBarriers::with_capacity(plan.transitions.len() + plan.scoped_uav.len() + 1);
    for &b in plan.transitions.as_slice() {
        combined.push(b);
    }
    let mut scoped_bufs = ScopedBufferPlan::new();
    let mut slot146_fallback_gb = None;
    let mut need_global = plan.need_global_uav
        || plan.had_unemitted_undefined_or_uav
        || plan.had_same_layout_rt_ds;
    // Never downgrade to scoped buffer barriers when `barrier_groups::plan_barriers` already
    // escalated to a fail-closed full global sync (e.g., unreadable `pTextureBarriers`, unknown
    // texture layout `state_of == None`, same-layout RT/DS sync, or `ACCESS_UNORDERED_ACCESS` on
    // non-UAV texture layouts).
    let fail_closed_global = plan
        .enhanced_global
        .is_some_and(|gb| enhanced_barriers::is_full_global_sync(&gb));
    if plan.need_global_uav
        && !plan.had_unemitted_undefined_or_uav
        && !plan.had_same_layout_rt_ds
        && !fail_closed_global
        && use_enhanced
        && !is_copy
        && !elide_clean
    {
        if let Some(buf_plan) = try_plan_slot146_scoped_buffers(this, n, barriers, direct) {
            scoped_bufs = buf_plan;
            slot146_fallback_gb = Some(plan_global());
            need_global = false;
        }
    }
    let mut scoped_targets: super::super::barrier_groups::SmallBuf<usize, { super::super::barrier_groups::INLINE_PLAN_ITEMS }> =
        super::super::barrier_groups::SmallBuf::new();
    let mut need_tex_alias_global = false;
    let mut slot146_fb_alias = false;
    for &r in plan.scoped_uav.as_slice() {
        if need_global {
            break;
        }
        match resolve_scoped_uav_outcome(r) {
            ScopedUavOutcome::Unaliased(targets) => {
                for &t in targets.as_slice() {
                    scoped_targets.push(t);
                }
            }
            ScopedUavOutcome::TextureOnlyAlias if use_enhanced && !is_copy => {
                need_tex_alias_global = true;
                super::super::barrier_stats::note_uav_scoped_tex_alias(1);
            }
            ScopedUavOutcome::UnaliasedNonUavTex if use_enhanced && !is_copy => {
                need_tex_alias_global = true;
                super::super::barrier_stats::note_uav_scoped_tex_alias(1);
                note_fb_alias_scoped(1);
            }
            ScopedUavOutcome::UnaliasedNonUavTex
            | ScopedUavOutcome::TextureOnlyAlias
            | ScopedUavOutcome::MayAliasBuffer => {
                need_global = true;
                scoped_bufs.clear();
                slot146_fb_alias = true;
                super::super::barrier_stats::note_uav_scoped_fallback_aliased(1);
            }
        }
    }
    let mut enhanced_slot146 = None;
    if need_global {
        scoped_bufs.clear();
        need_tex_alias_global = false;
        let gb = plan_global();
        if combined.is_empty() {
            let emitted_g = if elide_clean {
                super::super::barrier_stats::note_uav_null_elided_clean(1);
                if slot146_fb_alias {
                    note_fb_alias_deduped(1);
                }
                false
            } else {
                let emitted = emit_slot146_global_or_legacy(this, ty, Some(gb));
                if slot146_fb_alias {
                    if emitted {
                        note_fb_alias_global(1);
                    } else if direct || ty == D3D12_COMMAND_LIST_TYPE_COMPUTE {
                        note_fb_alias_deduped(1);
                    }
                }
                emitted
            };
            if plan.tex_only_no_uav && emitted_g {
                super::super::barrier_stats::note_slot146_tex_only_no_uav();
            }
            return;
        }
        if use_enhanced {
            enhanced_slot146 = Some(gb);
        } else if !is_copy {
            // Let `resource_barrier_x_inner` own clean-list elision and `need_depth_plan` fail-closed
            // restoration so `elided_clean` is always counted accurately once (never double-counted on
            // aliased texture UAV transitions or overcounted when `depth_uav` restores `UAV(NULL)`).
            combined.push([2, 0, 0, 0, 0, 0, 0, 0]);
        }
    } else if !is_copy {
        for &t in scoped_targets.as_slice() {
            combined.push([2, 0, t as u32, (t as u64 >> 32) as u32, 0, 0, 0, 0]);
        }
        if need_tex_alias_global && combined.is_empty() && scoped_bufs.is_empty() {
            let tex_gb = tex_alias_global_for_list(this, ty);
            let elide_tex = elide_clean
                && !(enhanced_barriers::global_barrier_requires_rt_ds_sync(&tex_gb)
                    && super::super::bind::is_uav_dirty(this));
            let emitted_g = if elide_tex {
                super::super::barrier_stats::note_uav_null_elided_clean(1);
                false
            } else {
                emit_slot146_global_or_legacy(this, ty, Some(tex_gb))
            };
            if plan.tex_only_no_uav && emitted_g {
                super::super::barrier_stats::note_slot146_tex_only_no_uav();
            }
            return;
        }
    }
    let emitted_any = !combined.is_empty()
        || enhanced_slot146.is_some()
        || !scoped_bufs.is_empty()
        || need_tex_alias_global;
    let res = if emitted_any {
        resource_barrier_x_inner(
            this,
            combined.len() as u32,
            combined.as_ptr(),
            true,
            plan.has_undefined_or_uav_texture,
            enhanced_slot146,
            scoped_bufs,
            slot146_fallback_gb,
            need_tex_alias_global,
            false,
        )
    } else {
        BarrierExecResult::default()
    };
    if slot146_fb_alias && !res.fb_alias_accounted {
        if res.emitted_global {
            note_fb_alias_global(1);
        } else if res.elided_global {
            note_fb_alias_deduped(1);
        }
    }
    if plan.tex_only_no_uav && res.emitted_global {
        super::super::barrier_stats::note_slot146_tex_only_no_uav();
    }
    if !need_global && !need_tex_alias_global && emitted_any && !res.fell_back_to_global {
        super::super::barrier_stats::note_uav_null_elided_scoped(1);
    }
}

/// A UAV barrier for all resources on `list`, where a list takes one (a copy list and a bundle
/// do not). On `COMPUTE` lists with Enhanced Barriers enabled, emits a scoped compute
/// `D3D12_GLOBAL_BARRIER(COMPUTE_SHADING -> COMPUTE_SHADING | EXECUTE_INDIRECT)`.
unsafe fn flush_barrier(list: *mut c_void, origin: super::super::barrier_stats::UavNullOrigin) {
    let ty = tracked_list_type(list).unwrap_or_else(|| list_type(list));
    if ty == D3D12_COMMAND_LIST_TYPE_COMPUTE {
        if enhanced_barriers::emit_compute_flush_barrier(list) {
            let gb = enhanced_barriers::compute_flush_barrier();
            apply_enhanced_global_clean_state(list, &gb, false, true);
            return;
        }
        emit_uav_barrier_pc(list, origin);
    } else if ty == D3D12_COMMAND_LIST_TYPE_DIRECT {
        emit_uav_barrier_pc(list, origin);
    }
}

/// command list #131 FlushGpuCacheRangeX / #132 FlushShaderCacheRangeX (cache flags, wait flags,
/// address, bytes), the newer layout's: the console writes its caches back (or drops what they
/// hold) for a range of memory and waits for the work before it. It is how a title orders a pass
/// behind the one that wrote what it reads – a retail title calls them thousands of times a minute,
/// and answered with nothing its passes had no order there. The PC has no ranges of caches: a UAV
/// barrier for everything (or compute flush barrier on compute queues) so distinct console buffers
/// and committed/title-heap textures outside `placements::REGISTRY` are never missed.
pub(in crate::hle::d3d12x) unsafe extern "system" fn flush_cache_range_x(this: *mut c_void, flags: u32, wait: u32, _va: u64, bytes: u64) {
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListBarrier);
    if (flags != 0 || wait != 0) && bytes != 0 {
        flush_barrier(this, super::super::barrier_stats::UavNullOrigin::FlushRange);
    }
}

/// command list #67 (newer layout: #69) FlushPipelineX(flags, address, bytes)
pub(in crate::hle::d3d12x) unsafe extern "system" fn flush_pipeline_x(this: *mut c_void, _flags: u32, _va: u64, _bytes: u64) {
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListBarrier);
    flush_barrier(this, super::super::barrier_stats::UavNullOrigin::FlushPipe);
}

/// command list #84 CopyResourceX(destination, source, flags); in place (the console's
/// compression operations) there is nothing to do on PC
pub(in crate::hle::d3d12x) unsafe extern "system" fn copy_resource_flags_x(this: *mut c_void, dst: usize, src: usize, _flags: u32) {
    if dst != src {
        copy_resource_x(this, dst, src);
    }
}

/// the D3D12_RESOURCE_STATES bits the PC knows
const PC_STATES: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x100 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0xF_0000 | 0x20_0000 | 0x40_0000 | 0x80_0000 | 0x100_0000;

/// Inline stack capacity for [`InlineBarriers`] before overflowing to a heap `Vec`.
pub(super) const INLINE_BARRIERS: usize = 8;

/// 32-byte raw `D3D12_RESOURCE_BARRIER` word image with guaranteed 8-byte alignment
/// (`D3D12_RESOURCE_BARRIER` contains 64-bit `ID3D12Resource*` pointers and requires
/// `align_of::<D3D12_RESOURCE_BARRIER>() == 8`).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AlignedBarrier(pub(super) [u32; 8]);

const _: () = assert!(std::mem::size_of::<AlignedBarrier>() == std::mem::size_of::<D3D12_RESOURCE_BARRIER>());
const _: () = assert!(std::mem::align_of::<AlignedBarrier>() >= std::mem::align_of::<D3D12_RESOURCE_BARRIER>());
const _: () = assert!(std::mem::size_of::<AlignedBarrier>() == std::mem::size_of::<[u32; 8]>());

/// Stack-backed barrier scratch buffer for `resource_barrier_x_inner`: keeps the common `<= 8`
/// barrier batch on the stack with zero heap allocation and overflows transparently to a heap
/// `Vec<AlignedBarrier>` for larger batches. Both variants guarantee 8-byte alignment matching
/// `D3D12_RESOURCE_BARRIER`.
#[derive(Clone, Debug)]
pub(super) enum InlineBarriers {
    Inline { items: [AlignedBarrier; INLINE_BARRIERS], len: u8 },
    Heap(Vec<AlignedBarrier>),
}

impl InlineBarriers {
    #[inline]
    pub(super) fn with_capacity(cap: usize) -> Self {
        if cap <= INLINE_BARRIERS {
            Self::Inline { items: [AlignedBarrier([0; 8]); INLINE_BARRIERS], len: 0 }
        } else {
            Self::Heap(Vec::with_capacity(cap))
        }
    }

    #[inline]
    pub(super) fn from_vec(v: Vec<[u32; 8]>) -> Self {
        let mut out = Self::with_capacity(v.len());
        for item in v {
            out.push(item);
        }
        out
    }

    #[inline]
    pub(super) fn push(&mut self, item: [u32; 8]) {
        match self {
            Self::Inline { items, len } if (*len as usize) < INLINE_BARRIERS => {
                items[*len as usize] = AlignedBarrier(item);
                *len += 1;
            }
            Self::Inline { items, len } => {
                let mut v = Vec::with_capacity(INLINE_BARRIERS * 2);
                v.extend_from_slice(&items[..*len as usize]);
                v.push(AlignedBarrier(item));
                *self = Self::Heap(v);
            }
            Self::Heap(v) => v.push(AlignedBarrier(item)),
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[[u32; 8]] {
        let s: &[AlignedBarrier] = match self {
            Self::Inline { items, len } => &items[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        };
        // SAFETY: `AlignedBarrier` is `#[repr(C, align(8))]` wrapping `[u32; 8]` at offset 0 with
        // identical size (32 bytes, zero padding) and strictly stronger alignment (8 >= 4).
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<[u32; 8]>(), s.len()) }
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [[u32; 8]] {
        let s: &mut [AlignedBarrier] = match self {
            Self::Inline { items, len } => &mut items[..*len as usize],
            Self::Heap(v) => v.as_mut_slice(),
        };
        // SAFETY: `AlignedBarrier` is `#[repr(C, align(8))]` wrapping `[u32; 8]` at offset 0 with
        // identical size (32 bytes, zero padding) and strictly stronger alignment (8 >= 4).
        unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<[u32; 8]>(), s.len()) }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len as usize,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub(super) fn as_ptr(&self) -> *const [u32; 8] {
        self.as_slice().as_ptr()
    }

    #[inline]
    pub(super) fn into_vec(self) -> Vec<[u32; 8]> {
        match self {
            Self::Inline { items, len } => items[..len as usize].iter().map(|b| b.0).collect(),
            Self::Heap(v) => v.into_iter().map(|b| b.0).collect(),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_inline(&self) -> bool {
        matches!(self, Self::Inline { .. })
    }
}

impl std::ops::Deref for InlineBarriers {
    type Target = [[u32; 8]];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl std::ops::DerefMut for InlineBarriers {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

/// Cause breakdown for `castable_force_full_sync = true` escalations during barrier reconciliation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CastableForceFullSyncCause {
    AliasCollapse = 0,
    SkipFallback = 1,
    EmitFallback = 2,
    EmitManyFallback = 3,
    BatchConflict = 4,
}

static CASTABLE_FORCE_FULL_SYNC_COUNT: AtomicU64 = AtomicU64::new(0);
static CASTABLE_FORCE_FULL_SYNC_BY_CAUSE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[cfg(test)]
std::thread_local! {
    static THREAD_CASTABLE_FORCE_FULL_SYNC: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static THREAD_CASTABLE_FORCE_FULL_SYNC_BY_CAUSE: std::cell::Cell<[u64; 5]> =
        const { std::cell::Cell::new([0; 5]) };
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CastableFullSyncSnap {
    total: u64,
    causes: [u64; 5],
}

impl CastableFullSyncSnap {
    fn read() -> Self {
        Self {
            total: CASTABLE_FORCE_FULL_SYNC_COUNT.load(Ordering::Relaxed),
            causes: std::array::from_fn(|i| CASTABLE_FORCE_FULL_SYNC_BY_CAUSE[i].load(Ordering::Relaxed)),
        }
    }

    fn delta_since(self, prev: Self) -> Self {
        Self {
            total: self.total.saturating_sub(prev.total),
            causes: std::array::from_fn(|i| self.causes[i].saturating_sub(prev.causes[i])),
        }
    }
}

fn castable_force_full_sync_logging_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("UCL_BARRIER_STATS").is_ok_and(|v| v.trim() != "0")
            || super::super::memory_report::enabled()
    })
}

fn format_castable_force_full_sync_line(dt_s: f64, delta: CastableFullSyncSnap, total: u64) -> String {
    let rate = if dt_s > 0.0 { delta.total as f64 / dt_s } else { 0.0 };
    format!(
        "D3D12.X: barrier_stats castable_force_full_sync: +{} ({:.1}/s over {:.2}s, total={}) [skip={} emit={} emit_many={} conflict={} alias_collapse={}]",
        delta.total,
        rate,
        dt_s,
        total,
        delta.causes[CastableForceFullSyncCause::SkipFallback as usize],
        delta.causes[CastableForceFullSyncCause::EmitFallback as usize],
        delta.causes[CastableForceFullSyncCause::EmitManyFallback as usize],
        delta.causes[CastableForceFullSyncCause::BatchConflict as usize],
        delta.causes[CastableForceFullSyncCause::AliasCollapse as usize],
    )
}

/// Rate-limited (~2 s interval, matching `barrier_stats::on_present`) per-interval logger for
/// `CASTABLE_FORCE_FULL_SYNC_COUNT`: strictly non-blocking (`try_lock`) and only runs when
/// `UCL_BARRIER_STATS` or `UCL_ACTIVITY` is enabled and `castable_force_full_sync` actually fired.
fn maybe_log_castable_force_full_sync_interval() {
    const INTERVAL_MS: u64 = 2000;
    static T0: OnceLock<Instant> = OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static PREV: Mutex<Option<(u64, CastableFullSyncSnap)>> = Mutex::new(None);

    let now_ms = T0.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1;
    let prev_ms = LAST_MS.load(Ordering::Relaxed);
    if prev_ms != 0 && now_ms.saturating_sub(prev_ms) < INTERVAL_MS {
        return;
    }
    let Ok(mut guard) = PREV.try_lock() else {
        return;
    };
    let cur = CastableFullSyncSnap::read();
    match guard.as_mut() {
        None => {
            *guard = Some((now_ms, CastableFullSyncSnap::default()));
            LAST_MS.store(now_ms, Ordering::Release);
        }
        Some((last_ms, prev_snap)) => {
            let elapsed_ms = now_ms.saturating_sub(*last_ms);
            if elapsed_ms < INTERVAL_MS {
                return;
            }
            let delta = cur.delta_since(*prev_snap);
            *last_ms = now_ms;
            *prev_snap = cur;
            LAST_MS.store(now_ms, Ordering::Release);
            drop(guard);
            if delta.total > 0 {
                crate::xlog_info!(
                    "{}",
                    format_castable_force_full_sync_line(elapsed_ms as f64 / 1000.0, delta, cur.total)
                );
            }
        }
    }
}

#[inline]
fn note_castable_force_full_sync(cause: CastableForceFullSyncCause) {
    CASTABLE_FORCE_FULL_SYNC_COUNT.fetch_add(1, Ordering::Relaxed);
    CASTABLE_FORCE_FULL_SYNC_BY_CAUSE[cause as usize].fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    {
        THREAD_CASTABLE_FORCE_FULL_SYNC.with(|c| c.set(c.get().wrapping_add(1)));
        THREAD_CASTABLE_FORCE_FULL_SYNC_BY_CAUSE.with(|c| {
            let mut counts = c.get();
            counts[cause as usize] = counts[cause as usize].wrapping_add(1);
            c.set(counts);
        });
    }
    if castable_force_full_sync_logging_enabled() {
        maybe_log_castable_force_full_sync_interval();
    }
}

#[cfg(test)]
fn castable_force_full_sync_thread_snapshot() -> CastableFullSyncSnap {
    CastableFullSyncSnap {
        total: THREAD_CASTABLE_FORCE_FULL_SYNC.with(|c| c.get()),
        causes: THREAD_CASTABLE_FORCE_FULL_SYNC_BY_CAUSE.with(|c| c.get()),
    }
}

/// Resolution breakdown for `fb_alias` / castable alias barriers:
/// - `global`: fell back to an emitted global barrier (enhanced global or legacy `UAV(NULL)`),
/// - `scoped`: lowered to a per-resource transition, `UAV(Some(res))`, unaliased read-only no-op,
///   or narrow `TextureOnlyAlias` barrier instead of a full global fallback,
/// - `deduped`: `fb_alias` global barrier coalesced/elided because an equal-or-stronger global
///   barrier already executed on the same command list with zero intervening GPU work.
static FB_ALIAS_GLOBAL_COUNT: AtomicU64 = AtomicU64::new(0);
static FB_ALIAS_SCOPED_COUNT: AtomicU64 = AtomicU64::new(0);
static FB_ALIAS_DEDUPED_COUNT: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
std::thread_local! {
    static THREAD_FB_ALIAS_GLOBAL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static THREAD_FB_ALIAS_SCOPED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static THREAD_FB_ALIAS_DEDUPED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FbAliasStatsSnap {
    global: u64,
    scoped: u64,
    deduped: u64,
}

impl FbAliasStatsSnap {
    fn read() -> Self {
        Self {
            global: FB_ALIAS_GLOBAL_COUNT.load(Ordering::Relaxed),
            scoped: FB_ALIAS_SCOPED_COUNT.load(Ordering::Relaxed),
            deduped: FB_ALIAS_DEDUPED_COUNT.load(Ordering::Relaxed),
        }
    }

    fn delta_since(self, prev: Self) -> Self {
        Self {
            global: self.global.saturating_sub(prev.global),
            scoped: self.scoped.saturating_sub(prev.scoped),
            deduped: self.deduped.saturating_sub(prev.deduped),
        }
    }

    fn total(self) -> u64 {
        self.global.saturating_add(self.scoped).saturating_add(self.deduped)
    }
}

fn format_fb_alias_breakdown_line(dt_s: f64, delta: FbAliasStatsSnap) -> String {
    let total = delta.total();
    let rate = if dt_s > 0.0 { total as f64 / dt_s } else { 0.0 };
    format!(
        "D3D12.X: barrier_stats fb_alias_breakdown: +{total} ({rate:.1}/s over {dt_s:.2}s) [fb_alias_global={} fb_alias_scoped={} fb_alias_deduped={}]",
        delta.global,
        delta.scoped,
        delta.deduped,
    )
}

/// Rate-limited (~2 s interval) per-interval logger for `fb_alias_global` / `fb_alias_scoped` /
/// `fb_alias_deduped` when `UCL_BARRIER_STATS` or `UCL_ACTIVITY` is active.
fn maybe_log_fb_alias_breakdown_interval() {
    const INTERVAL_MS: u64 = 2000;
    static T0: OnceLock<Instant> = OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static PREV: Mutex<Option<(u64, FbAliasStatsSnap)>> = Mutex::new(None);

    let now_ms = T0.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1;
    let prev_ms = LAST_MS.load(Ordering::Relaxed);
    if prev_ms != 0 && now_ms.saturating_sub(prev_ms) < INTERVAL_MS {
        return;
    }
    let Ok(mut guard) = PREV.try_lock() else {
        return;
    };
    let cur = FbAliasStatsSnap::read();
    match guard.as_mut() {
        None => {
            *guard = Some((now_ms, FbAliasStatsSnap::default()));
            LAST_MS.store(now_ms, Ordering::Release);
        }
        Some((last_ms, prev_snap)) => {
            let elapsed_ms = now_ms.saturating_sub(*last_ms);
            if elapsed_ms < INTERVAL_MS {
                return;
            }
            let delta = cur.delta_since(*prev_snap);
            *last_ms = now_ms;
            *prev_snap = cur;
            LAST_MS.store(now_ms, Ordering::Release);
            drop(guard);
            if delta.total() > 0 {
                crate::xlog_info!(
                    "{}",
                    format_fb_alias_breakdown_line(elapsed_ms as f64 / 1000.0, delta)
                );
            }
        }
    }
}

#[inline]
fn note_fb_alias_global(n: u64) {
    if n == 0 {
        return;
    }
    FB_ALIAS_GLOBAL_COUNT.fetch_add(n, Ordering::Relaxed);
    #[cfg(test)]
    THREAD_FB_ALIAS_GLOBAL.with(|c| c.set(c.get().wrapping_add(n)));
    if castable_force_full_sync_logging_enabled() {
        maybe_log_fb_alias_breakdown_interval();
    }
}

#[inline]
fn note_fb_alias_scoped(n: u64) {
    if n == 0 {
        return;
    }
    FB_ALIAS_SCOPED_COUNT.fetch_add(n, Ordering::Relaxed);
    #[cfg(test)]
    THREAD_FB_ALIAS_SCOPED.with(|c| c.set(c.get().wrapping_add(n)));
    if castable_force_full_sync_logging_enabled() {
        maybe_log_fb_alias_breakdown_interval();
    }
}

#[inline]
fn note_fb_alias_deduped(n: u64) {
    if n == 0 {
        return;
    }
    FB_ALIAS_DEDUPED_COUNT.fetch_add(n, Ordering::Relaxed);
    #[cfg(test)]
    THREAD_FB_ALIAS_DEDUPED.with(|c| c.set(c.get().wrapping_add(n)));
    if castable_force_full_sync_logging_enabled() {
        maybe_log_fb_alias_breakdown_interval();
    }
}

#[cfg(test)]
fn fb_alias_stats_thread_snapshot() -> FbAliasStatsSnap {
    FbAliasStatsSnap {
        global: THREAD_FB_ALIAS_GLOBAL.with(|c| c.get()),
        scoped: THREAD_FB_ALIAS_SCOPED.with(|c| c.get()),
        deduped: THREAD_FB_ALIAS_DEDUPED.with(|c| c.get()),
    }
}

/// Per-primary subresource-aware same-batch UAV+SRV conflict tracker for castable aliases.
/// Disjoint concrete subresources (e.g. mip 0 -> UAV, mip 1 -> SRV) do not conflict; the same
/// concrete subresource or any overlap with `D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES` does.
#[derive(Default)]
struct PrimaryBatchUse {
    all_bits: u32,
    any_sub_bits: u32,
    per_sub: HashMap<u32, u32>,
}

#[derive(Default)]
pub(super) struct CastableBatchConflictTracker {
    by_primary: HashMap<usize, PrimaryBatchUse>,
}

impl CastableBatchConflictTracker {
    pub(super) fn record(&mut self, primary: usize, sub: u32, after: u32) -> bool {
        const UAV_SRV_MASK: u32 = UNORDERED_ACCESS | 0xC0;
        let bits = after & UAV_SRV_MASK;
        if bits == 0 {
            return false;
        }
        let entry = self.by_primary.entry(primary).or_default();
        let combined = if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
            entry.all_bits |= bits;
            entry.all_bits | entry.any_sub_bits
        } else {
            entry.any_sub_bits |= bits;
            let slot = entry.per_sub.entry(sub).or_insert(0);
            *slot |= bits;
            entry.all_bits | *slot
        };
        (combined & UNORDERED_ACCESS) != 0 && (combined & 0xC0) != 0
    }
}

/// Whether `resource_barrier_x_inner` itself should record `note_uav_null_elided_scoped(1)` for
/// unaliased texture UAV transitions whose implicit global sync was elided.
///
/// For `#146` (`from_enhanced == true`), `uav_barrier_x` already owns the single batch-level
/// `note_uav_null_elided_scoped(1)` count (`!need_global && emitted_any && !fell_back_to_global`),
/// so counting again inside `resource_barrier_x_inner` would double-count under `Full` mode.
/// For direct `#26` calls (`from_enhanced == false`), count once per batch only when no global
/// UAV barrier (`any_uav`) or aliased fallback (`uav_transition`) was emitted.
#[inline]
pub(super) const fn should_count_scoped_uav_trans_elided(
    from_enhanced: bool,
    scoped_uav_trans_elided: bool,
    uav_transition: bool,
    any_uav: bool,
) -> bool {
    !from_enhanced && scoped_uav_trans_elided && !uav_transition && !any_uav
}

/// Widen an already-planned `#146` `D3D12_GLOBAL_BARRIER` after `resource_barrier_x_inner`
/// discovers post-plan UAV synchronization needs (e.g., `reconcile_castable_transition_expanded_with_target`
/// returning `need_uav_flush == true` on a castable alias whose upfront `need_tex_uav_sync` was
/// `false`, a collapsed castable aliasing barrier, or an empty fail-closed skip).
pub(super) fn widen_enhanced_slot146_after_reconcile(
    gb: D3D12_GLOBAL_BARRIER,
    force_full_sync: bool,
    direct: bool,
) -> D3D12_GLOBAL_BARRIER {
    if force_full_sync {
        return enhanced_barriers::full_global_barrier();
    }
    enhanced_barriers::slot146_global_for_plan(Some(gb), true, direct)
}

#[inline]
unsafe fn widen_slot146_for_uav_transition(
    this: *mut c_void,
    ty: D3D12_COMMAND_LIST_TYPE,
    gb: D3D12_GLOBAL_BARRIER,
    force_full: bool,
) -> D3D12_GLOBAL_BARRIER {
    if ty == D3D12_COMMAND_LIST_TYPE_COPY {
        return enhanced_barriers::copy_queue_global_barrier();
    }
    let direct = ty == D3D12_COMMAND_LIST_TYPE_DIRECT;
    if scoped_alias_barriers_enabled() && !force_full {
        let rt_ds_dirty = direct
            && (super::super::bind::is_rt_ds_dirty(this)
                || super::super::bind::is_legacy_uav_only(this));
        if rt_ds_dirty {
            enhanced_barriers::full_global_barrier()
        } else {
            enhanced_barriers::merge_global_barriers(
                gb,
                enhanced_barriers::slot146_fallback_global_barrier(direct),
            )
        }
    } else {
        widen_enhanced_slot146_after_reconcile(gb, force_full, direct)
    }
}

#[derive(Clone, Copy, Default)]
struct BarrierExecResult {
    fell_back_to_global: bool,
    emitted_global: bool,
    elided_global: bool,
    fb_alias_accounted: bool,
}

/// #26 ResourceBarrier(count, barriers): console barriers (D3D12_RESOURCE_BARRIER, 32 bytes) as
/// PC ones – state bits the PC does not know are dropped (logged: the console's own), a
/// transition left with nothing to do goes, aliasing barriers name placed textures
pub(in crate::hle::d3d12x) unsafe extern "system" fn resource_barrier_x(this: *mut c_void, n: u32, barriers: *const [u32; 8]) {
    let _ = resource_barrier_x_inner(this, n, barriers, false, false, None, ScopedBufferPlan::new(), None, false, false);
}

#[allow(clippy::too_many_arguments)]
unsafe fn resource_barrier_x_inner(
    this: *mut c_void,
    n: u32,
    barriers: *const [u32; 8],
    from_enhanced: bool,
    fail_closed_on_skip: bool,
    mut enhanced_slot146_global: Option<D3D12_GLOBAL_BARRIER>,
    mut scoped_bufs: ScopedBufferPlan,
    slot146_fallback_global: Option<D3D12_GLOBAL_BARRIER>,
    mut need_tex_alias_global: bool,
    slot146_copy_barrier_handled: bool,
) -> BarrierExecResult {
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::Barrier);
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBarrier);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListBarrier);
    static N: AtomicU64 = AtomicU64::new(0);
    if (barriers.is_null() || n == 0)
        && enhanced_slot146_global.is_none()
        && scoped_bufs.is_empty()
        && !need_tex_alias_global
    {
        return BarrierExecResult::default();
    }
    let scoped = super::super::barrier_stats::scoped_barriers_enabled();
    let capture = super::super::capture::op(this, || Some(super::super::capture::barrier(&(0..n as usize).map(|k| barriers.add(k).read_unaligned()).collect::<Vec<_>>())));
    let mut out = InlineBarriers::with_capacity(if (n as usize) <= INLINE_BARRIERS {
        n as usize
    } else {
        n as usize + 1
    });
    // a UAV barrier for all resources is in `out` / a transition from or to UNORDERED_ACCESS
    let (mut any_uav, mut uav_transition, mut scoped_uav_trans_elided) = (
        enhanced_slot146_global.is_some() || slot146_copy_barrier_handled,
        false,
        false,
    );
    let mut castable_force_full_sync = false;
    let mut castable_skip_uav_flush = false;
    let alias_opt = scoped_alias_barriers_enabled();
    let mut had_fb_alias = false;
    let mut force_non_dedup = false;
    let mut scoped_skip_handled = false;
    let mut unhandled_skip = false;
    let mut elided_any_global = false;
    let use_enhanced = enhanced_barriers::enabled();
    let can_elide_clean = super::super::barrier_stats::elide_clean_uav_barriers_enabled()
        && !(use_enhanced && super::super::bind::is_legacy_uav_only(this))
        && if enhanced_slot146_global
            .as_ref()
            .is_none_or(enhanced_barriers::global_barrier_requires_rt_ds_sync)
        {
            !super::super::bind::is_uav_dirty(this)
        } else {
            !super::super::bind::is_uma_uav_dirty(this)
        };
    let mut elided_global_uav: Option<super::super::barrier_stats::UavNullOrigin> =
        if enhanced_slot146_global.is_some() && can_elide_clean {
            Some(super::super::barrier_stats::UavNullOrigin::Slot146)
        } else {
            None
        };
    let mut emit_enhanced_global: Option<(D3D12_GLOBAL_BARRIER, super::super::barrier_stats::UavNullOrigin)> =
        if can_elide_clean {
            None
        } else {
            enhanced_slot146_global.map(|gb| (gb, super::super::barrier_stats::UavNullOrigin::Slot146))
        };
    let any_castable_primary = super::super::vram::any_castable_primary();
    let any_castable = any_castable_primary && super::super::vram::any_castable_alias();
    let mut list_ty_cached: Option<D3D12_COMMAND_LIST_TYPE> = None;
    let mut castable: Option<(
        HashMap<usize, u32>,
        HashMap<usize, super::super::vram::CastableSplitState>,
        Vec<super::super::vram::CastableListTransition>,
        usize,
    )> = None;
    let mut took_castable_from_lists = false;
    let mut castable_batch_conflicts: Option<CastableBatchConflictTracker> = None;
    for k in 0..n as usize {
        let mut b = barriers.add(k).read_unaligned();
        let (ty, flags) = (b[0], b[1]);
        if super::super::present::trace_frame() && ty == 0 {
            let r = (b[2] as u64 | (b[3] as u64) << 32) as usize;
            if super::super::present::is_watched(r) {
                static W: AtomicU64 = AtomicU64::new(0);
                if W.fetch_add(1, Ordering::Relaxed) < 24 {
                    crate::xlog_info!("frame trace: ResourceBarrier on a watched target {r:#x}: subresource {:#x}, {:#x} → {:#x}, flags {flags:#x}", b[4], b[5], b[6]);
                }
            }
        }
        if ty > 2 {
            if N.fetch_add(1, Ordering::Relaxed) < 16 {
                crate::xlog_warn!("D3D12.X: ResourceBarrier: console barrier type {ty} flags {flags:#x} dropped ({:x?})", b);
            }
            continue;
        }
        // Console cache hints must not discard the transition or memory ordering itself.
        // Keep the PC split-barrier bits and let the PC perform its normal synchronization.
        const PC_FLAGS: u32 = (D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY.0 | D3D12_RESOURCE_BARRIER_FLAG_END_ONLY.0) as u32;
        if flags & !PC_FLAGS != 0 {
            if N.fetch_add(1, Ordering::Relaxed) < 16 {
                crate::xlog_warn!("D3D12.X: ResourceBarrier: console flag bits {:#x} dropped", flags & !PC_FLAGS);
            }
            b[1] &= PC_FLAGS;
        }
        if ty == 1 {
            if any_castable {
                let r_before = (b[2] as u64 | (b[3] as u64) << 32) as usize;
                let r_after = (b[4] as u64 | (b[5] as u64) << 32) as usize;
                let p_before = super::super::barrier_groups::cached_castable_barrier_info(r_before)
                    .canonical_or(r_before);
                let p_after = super::super::barrier_groups::cached_castable_barrier_info(r_after)
                    .canonical_or(r_after);
                if p_before != 0 && p_before == p_after && (r_before != p_before || r_after != p_after) {
                    // Alias and primary are the exact same single PC resource now: drop the
                    // redundant ALIASING barrier and force a full non-elidable UAV/memory flush.
                    uav_transition = true;
                    castable_force_full_sync = true;
                    castable_skip_uav_flush = true;
                    force_non_dedup = true;
                    note_castable_force_full_sync(CastableForceFullSyncCause::AliasCollapse);
                    continue;
                }
            }
            // Keep the identity of textures that really share placed GPU memory.
            // Committed resources still need the wildcard form on the PC.
            for words in b[2..6].chunks_exact_mut(2) {
                let resource = (words[0] as u64 | (words[1] as u64) << 32) as usize;
                if resource != 0 {
                    let resolved = if any_castable {
                        super::super::barrier_groups::cached_castable_barrier_info(resource)
                            .canonical_or(resource)
                    } else {
                        resource
                    };
                    if super::super::vram::is_placed_texture(resolved) {
                        if resolved != resource {
                            words[0] = resolved as u32;
                            words[1] = (resolved as u64 >> 32) as u32;
                        }
                        if super::super::memory_report::tile_telemetry_enabled() {
                            super::super::vram::note_touch(resolved, super::super::vram::TOUCH_BARRIER);
                        }
                    } else {
                        words.fill(0);
                    }
                }
            }
        }
        if ty == 2 {
            // UAV (resource +8): translated shaders reach title memory through UCL's memory
            // window buffers – other resources over the same memory – which a UAV barrier for
            // the title's resource alone does not order (AMD drivers wait and flush for any UAV
            // barrier, NVIDIA's need not): a UAV barrier for all resources, once per batch.
            // Under `UCL_SCOPED_BARRIERS=1`, known-unaliased textures keep scoped `UAV(Some(res))`.
            let r = (b[2] as u64 | (b[3] as u64) << 32) as usize;
            if super::super::memory_report::tile_telemetry_enabled() {
                super::super::vram::note_touch(r, super::super::vram::TOUCH_BARRIER | super::super::vram::TOUCH_WRITE);
            }
            if scoped && r != 0 {
                if from_enhanced {
                    // Already validated by `uav_barrier_x::resolve_scoped_uav_outcome`.
                    super::super::barrier_stats::note_uav_scoped_title(1);
                    out.push(b);
                    continue;
                }
                if !is_buffer(r) {
                    let resolved = if any_castable {
                        super::super::barrier_groups::cached_castable_barrier_info(r).canonical_or(r)
                    } else {
                        r
                    };
                    match resolve_scoped_uav_outcome(resolved) {
                        ScopedUavOutcome::Unaliased(targets) => {
                            super::super::barrier_stats::note_uav_scoped_title(targets.as_slice().len() as u64);
                            super::super::barrier_stats::note_uav_null_elided_scoped(1);
                            for &t in targets.as_slice() {
                                out.push([2, 0, t as u32, (t as u64 >> 32) as u32, 0, 0, 0, 0]);
                            }
                            continue;
                        }
                        ScopedUavOutcome::TextureOnlyAlias if use_enhanced => {
                            need_tex_alias_global = true;
                            super::super::barrier_stats::note_uav_scoped_tex_alias(1);
                            continue;
                        }
                        ScopedUavOutcome::UnaliasedNonUavTex if use_enhanced => {
                            need_tex_alias_global = true;
                            super::super::barrier_stats::note_uav_scoped_tex_alias(1);
                            note_fb_alias_scoped(1);
                            continue;
                        }
                        ScopedUavOutcome::UnaliasedNonUavTex
                        | ScopedUavOutcome::TextureOnlyAlias
                        | ScopedUavOutcome::MayAliasBuffer => {
                            had_fb_alias = true;
                            super::super::barrier_stats::note_uav_scoped_fallback_aliased(1);
                        }
                    }
                } else if use_enhanced
                    && scoped_uma_buf_barriers_enabled()
                    && !can_elide_clean
                    && !has_pending_direct_console_buf_write_to(this, r)
                {
                    let list_ty = *list_ty_cached.get_or_insert_with(|| {
                        tracked_list_type(this).unwrap_or_else(|| list_type(this))
                    });
                    if list_ty != D3D12_COMMAND_LIST_TYPE_COPY {
                        if let Some((win_raw, has_uav)) = resolve_scoped_uma_buffer_target(r) {
                            if has_uav && scoped_bufs.try_push(win_raw) {
                                scoped_uav_trans_elided = true;
                                // Preserve `UAV(console_buf)` in-place in `out` so relative
                                // ordering with any sibling `Transition(console_buf)` is exact.
                                out.push(b);
                                continue;
                            }
                        }
                    }
                }
            }
            b[2..4].fill(0);
            if any_uav {
                continue;
            }
            any_uav = true;
            let origin = if from_enhanced {
                super::super::barrier_stats::UavNullOrigin::Slot146
            } else {
                super::super::barrier_stats::UavNullOrigin::LegacyUav
            };
            if can_elide_clean {
                elided_global_uav = Some(origin);
                continue;
            }
            if use_enhanced {
                let ty = *list_ty_cached.get_or_insert_with(|| {
                    tracked_list_type(this).unwrap_or_else(|| list_type(this))
                });
                let rt_ds_dirty = ty == D3D12_COMMAND_LIST_TYPE_DIRECT
                    && (super::super::bind::is_rt_ds_dirty(this)
                        || super::super::bind::is_legacy_uav_only(this));
                if let Some(gb) = fallback_global_for_reconcile(ty, rt_ds_dirty) {
                    emit_enhanced_global = Some((gb, origin));
                    continue;
                }
            }
            super::super::barrier_stats::note_uav_null(origin);
        }
        if ty == 0 {
            // transition: resource (+8), subresource (+16), before (+20), after (+24)
            let orig_res = (b[2] as u64 | (b[3] as u64) << 32) as usize;
            if super::super::memory_report::tile_telemetry_enabled() {
                super::super::vram::note_touch(orig_res, super::super::vram::TOUCH_BARRIER);
            }
            let (before, after) = (b[5], b[6]);
            if (before | after) & !PC_STATES != 0 && N.fetch_add(1, Ordering::Relaxed) < 16 {
                crate::xlog_warn!("D3D12.X: ResourceBarrier: console state bits {:#x} → {:#x} dropped", before & !PC_STATES, after & !PC_STATES);
            }
            b[5] &= PC_STATES;
            b[6] &= PC_STATES;
            // VERTEX_AND_CONSTANT_BUFFER / INDEX_BUFFER are buffer states on the PC; the console
            // takes them for textures too (game A moves a texture to a generic-read
            // combination) – the PC list then fails to close
            if (b[5] | b[6]) & BUFFER_ONLY_STATES != 0 && !is_buffer(orig_res) {
                b[5] &= !BUFFER_ONLY_STATES;
                b[6] &= !BUFFER_ONLY_STATES;
            }
            let c_info = if any_castable_primary {
                super::super::barrier_groups::cached_castable_barrier_info(orig_res)
            } else {
                super::super::vram::CastableBarrierInfo::default()
            };
            let castable_target = if any_castable && c_info.needs_barrier_target {
                super::super::vram::castable_barrier_target(orig_res)
            } else {
                None
            };
            if let Some(target) = castable_target {
                let (castable_state, castable_pending_splits, castable_transitions, _) =
                    castable.get_or_insert_with(|| {
                        if LISTS.has_castable_ops(this as usize) {
                            took_castable_from_lists = true;
                            let (st, ps, tr, tracked_ty) = LISTS.with(this as usize, |entry| {
                                (
                                    std::mem::take(&mut entry.castable_state),
                                    std::mem::take(&mut entry.castable_pending_splits),
                                    std::mem::take(&mut entry.castable_transitions),
                                    entry.list_type,
                                )
                            });
                            if list_ty_cached.is_none() {
                                list_ty_cached = Some(tracked_ty.unwrap_or_else(|| list_type(this)));
                            }
                            let start = tr.len();
                            (st, ps, tr, start)
                        } else {
                            if list_ty_cached.is_none() {
                                list_ty_cached =
                                    Some(tracked_list_type(this).unwrap_or_else(|| list_type(this)));
                            }
                            (HashMap::new(), HashMap::new(), Vec::new(), 0)
                        }
                    });
                let direct = list_ty_cached.unwrap() == D3D12_COMMAND_LIST_TYPE_DIRECT;
                let (orig_before_pc, orig_after_pc) = (b[5], b[6]);
                match super::super::vram::reconcile_castable_transition_expanded_with_target(
                    target,
                    b[4],
                    b[5],
                    b[6],
                    b[1],
                    direct,
                    castable_state,
                    castable_pending_splits,
                    castable_transitions,
                ) {
                    super::super::vram::CastableBarrierExpandedAction::Unchanged => {
                        if b[5] == b[6] {
                            unhandled_skip = true;
                            continue;
                        }
                        if (b[5] | b[6]) & UNORDERED_ACCESS != 0 {
                            if scoped && !is_buffer(orig_res) {
                                let canon = c_info.canonical_or(orig_res);
                                match super::super::vram::texture_alias_scope(canon) {
                                    super::super::vram::TexAliasScope::Unaliased => {
                                        scoped_uav_trans_elided = true;
                                    }
                                    super::super::vram::TexAliasScope::TextureOnlyAlias if use_enhanced => {
                                        need_tex_alias_global = true;
                                        super::super::barrier_stats::note_uav_scoped_tex_alias(1);
                                    }
                                    super::super::vram::TexAliasScope::TextureOnlyAlias
                                    | super::super::vram::TexAliasScope::MayAliasBuffer => {
                                        uav_transition = true;
                                        had_fb_alias = true;
                                        super::super::barrier_stats::note_uav_scoped_fallback_aliased(1);
                                    }
                                }
                            } else {
                                uav_transition = true;
                                if !scoped && (from_enhanced || super::super::real::console_buffer(orig_res).is_none()) {
                                    super::super::barrier_stats::note_legacy_uav_trans_tex_only();
                                }
                            }
                        }
                        if c_info.needs_state_note {
                            super::super::vram::note_castable_primary_subresource_state(orig_res, b[4], b[1], b[6]);
                        }
                        super::super::barrier_groups::note_legacy_transition(orig_res, b[4], b[1], b[6]);
                    }
                    super::super::vram::CastableBarrierExpandedAction::Skip { need_uav_flush } => {
                        // On `#146` batches with `LayoutBefore == UNDEFINED` or UAV involvement,
                        // multi-subresource castables retain `w[5] == w[6]` through `barrier_groups`
                        // via `force_keep_noop`; if per-subresource reconciliation then hits `Skip`,
                        // scope to `UAV(Some(primary))` when the canonical primary is provably
                        // unaliased and already in `UNORDERED_ACCESS`, lower `TextureOnlyAlias` /
                        // unaliased read-only no-ops under `UCL_SCOPED_ALIAS_BARRIERS=1`, or fail
                        // closed to a global sync so we never drop a memory hazard.
                        let p = c_info.canonical_or(orig_res);
                        if need_uav_flush || fail_closed_on_skip {
                            let list_ty = list_ty_cached.unwrap_or_else(|| list_type(this));
                            let touches_rt_ds = ((b[5] | b[6]) & RT_DS_RESOLVE_STATES) != 0;
                            let mut handled = false;
                            if scoped
                                && list_ty != D3D12_COMMAND_LIST_TYPE_COPY
                                && b[6] == UNORDERED_ACCESS
                                && (if alias_opt { (b[1] & 1) == 0 } else { (b[1] & (1 | 2)) == 0 })
                            {
                                if let ScopedUavOutcome::Unaliased(targets) = resolve_scoped_uav_outcome(orig_res) {
                                    let mut pushed = 0u64;
                                    for &t in targets.as_slice() {
                                        let uav_b = [2, 0, t as u32, (t as u64 >> 32) as u32, 0, 0, 0, 0];
                                        if !out.as_slice().contains(&uav_b) {
                                            out.push(uav_b);
                                            pushed += 1;
                                        }
                                    }
                                    if pushed > 0 {
                                        super::super::barrier_stats::note_uav_scoped_title(pushed);
                                    }
                                    if alias_opt && (b[1] & 2) != 0 {
                                        note_fb_alias_scoped(1);
                                    }
                                    scoped_uav_trans_elided = true;
                                    scoped_skip_handled = true;
                                    handled = true;
                                }
                            }
                            if !handled
                                && alias_opt
                                && scoped
                                && list_ty != D3D12_COMMAND_LIST_TYPE_COPY
                                && !touches_rt_ds
                                && !is_buffer(orig_res)
                            {
                                match super::super::vram::texture_alias_scope(p) {
                                    super::super::vram::TexAliasScope::Unaliased
                                        if b[1] == 0 && b[6] != UNORDERED_ACCESS =>
                                    {
                                        if let Some(cached) = super::super::barrier_groups::resolve_tex_desc(
                                            p,
                                            || real::is_adopted(p as *mut c_void),
                                            || {
                                                let r = p as *mut c_void;
                                                Some(ID3D12Resource::from_raw_borrowed(&r)?.GetDesc())
                                            },
                                        ) {
                                            let total_subs = (cached.mips.max(1) as u32)
                                                .checked_mul(cached.array.max(1) as u32);
                                            let sub_ok = b[4] == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES
                                                || total_subs.is_some_and(|cnt| b[4] < cnt);
                                            let ro_legal = super::super::barrier_groups::legal(b[6], cached.flags, direct)
                                                .is_some_and(|s| s != 0 && (s & !READ_ONLY_TEX_STATES) == 0);
                                            if sub_ok && ro_legal {
                                                scoped_uav_trans_elided = true;
                                                scoped_skip_handled = true;
                                                note_fb_alias_scoped(1);
                                                handled = true;
                                            }
                                        }
                                    }
                                    super::super::vram::TexAliasScope::TextureOnlyAlias if use_enhanced => {
                                        need_tex_alias_global = true;
                                        scoped_skip_handled = true;
                                        super::super::barrier_stats::note_uav_scoped_tex_alias(1);
                                        note_fb_alias_scoped(1);
                                        handled = true;
                                    }
                                    _ => {}
                                }
                            }
                            if !handled {
                                unhandled_skip = true;
                                uav_transition = true;
                                castable_skip_uav_flush = true;
                                let pure_tex_uav_srv = alias_opt
                                    && use_enhanced
                                    && !touches_rt_ds
                                    && !fail_closed_on_skip
                                    && (b[1] & 1) == 0
                                    && b[6] != 0
                                    && (b[6] & !PURE_TEX_UAV_SRV_STATES) == 0
                                    && (b[5] == 0 || (b[5] & !PURE_TEX_UAV_SRV_STATES) == 0);
                                if !pure_tex_uav_srv {
                                    castable_force_full_sync = true;
                                    note_castable_force_full_sync(CastableForceFullSyncCause::SkipFallback);
                                }
                                if scoped && !is_buffer(orig_res) {
                                    had_fb_alias = true;
                                    super::super::barrier_stats::note_uav_scoped_fallback_aliased(1);
                                }
                            }
                        } else {
                            unhandled_skip = true;
                        }
                        if castable_batch_conflicts
                            .get_or_insert_with(CastableBatchConflictTracker::default)
                            .record(p, b[4], b[6])
                        {
                            super::super::vram::note_same_batch_uav_srv_conflict(p);
                            uav_transition = true;
                            castable_force_full_sync = true;
                            castable_skip_uav_flush = true;
                            force_non_dedup = true;
                            note_castable_force_full_sync(CastableForceFullSyncCause::BatchConflict);
                        }
                        continue;
                    }
                    super::super::vram::CastableBarrierExpandedAction::Emit {
                        primary_raw,
                        before: new_before,
                        after: new_after,
                        need_uav_flush,
                    } => {
                        b[2] = primary_raw as u32;
                        b[3] = (primary_raw as u64 >> 32) as u32;
                        b[5] = new_before;
                        b[6] = new_after;
                        if need_uav_flush {
                            let list_ty = list_ty_cached.unwrap_or_else(|| list_type(this));
                            let touches_rt_ds = ((new_before | new_after | orig_before_pc | orig_after_pc)
                                & RT_DS_RESOLVE_STATES)
                                != 0;
                            let mut handled = false;
                            if scoped && (b[1] & 1) == 0 {
                                match super::super::vram::texture_alias_scope(primary_raw) {
                                    super::super::vram::TexAliasScope::Unaliased => {
                                        if ((new_before | new_after) & UNORDERED_ACCESS) != 0 {
                                            // Single unaliased PC `ID3D12Resource` (`primary_raw`) transitioning
                                            // into or out of `UNORDERED_ACCESS`: the PC transition itself
                                            // flushes its UAV caches without needing a global barrier.
                                            scoped_uav_trans_elided = true;
                                            handled = true;
                                        } else if alias_opt && list_ty != D3D12_COMMAND_LIST_TYPE_COPY {
                                            // `Unaliased` single-PC primary already left `UNORDERED_ACCESS`
                                            // earlier (`orig_before_pc` was stale UAV from alias tracking);
                                            // the emitted PC transition already orders `primary_raw`.
                                            scoped_uav_trans_elided = true;
                                            note_fb_alias_scoped(1);
                                            handled = true;
                                        }
                                    }
                                    super::super::vram::TexAliasScope::TextureOnlyAlias
                                        if alias_opt
                                            && use_enhanced
                                            && list_ty != D3D12_COMMAND_LIST_TYPE_COPY
                                            && !touches_rt_ds =>
                                    {
                                        need_tex_alias_global = true;
                                        super::super::barrier_stats::note_uav_scoped_tex_alias(1);
                                        note_fb_alias_scoped(1);
                                        handled = true;
                                    }
                                    _ => {}
                                }
                            }
                            if !handled {
                                uav_transition = true;
                                castable_skip_uav_flush = true;
                                let pure_tex_uav_srv = alias_opt
                                    && use_enhanced
                                    && (b[1] & 1) == 0
                                    && !touches_rt_ds
                                    && new_before != 0
                                    && new_after != 0
                                    && ((new_before | new_after | orig_before_pc | orig_after_pc)
                                        & !PURE_TEX_UAV_SRV_STATES)
                                        == 0;
                                if !pure_tex_uav_srv {
                                    castable_force_full_sync = true;
                                    note_castable_force_full_sync(CastableForceFullSyncCause::EmitFallback);
                                }
                                if scoped && !is_buffer(orig_res) {
                                    had_fb_alias = true;
                                    super::super::barrier_stats::note_uav_scoped_fallback_aliased(1);
                                }
                            }
                        }
                        if castable_batch_conflicts
                            .get_or_insert_with(CastableBatchConflictTracker::default)
                            .record(primary_raw, b[4], new_after)
                        {
                            super::super::vram::note_same_batch_uav_srv_conflict(primary_raw);
                            uav_transition = true;
                            castable_force_full_sync = true;
                            castable_skip_uav_flush = true;
                            force_non_dedup = true;
                            note_castable_force_full_sync(CastableForceFullSyncCause::BatchConflict);
                        }
                        super::super::barrier_groups::note_legacy_transition(primary_raw, b[4], b[1], new_after);
                    }
                    super::super::vram::CastableBarrierExpandedAction::EmitMany {
                        primary_raw,
                        transitions,
                        need_uav_flush,
                    } => {
                        let list_ty = list_ty_cached.unwrap_or_else(|| list_type(this));
                        let tracker = castable_batch_conflicts
                            .get_or_insert_with(CastableBatchConflictTracker::default);
                        let lo = primary_raw as u32;
                        let hi = (primary_raw as u64 >> 32) as u32;
                        let all_after_uav = !transitions.is_empty()
                            && transitions.iter().all(|&(_, _, new_after)| new_after == UNORDERED_ACCESS);
                        let all_after_non_uav = !transitions.is_empty()
                            && transitions.iter().all(|&(_, _, new_after)| (new_after & UNORDERED_ACCESS) == 0);
                        let touches_rt_ds = ((orig_before_pc | orig_after_pc) & RT_DS_RESOLVE_STATES) != 0
                            || transitions.iter().any(|&(_, nb, na)| ((nb | na) & RT_DS_RESOLVE_STATES) != 0);
                        let all_pure_uav_srv = !transitions.is_empty()
                            && ((orig_before_pc | orig_after_pc) & !PURE_TEX_UAV_SRV_STATES) == 0
                            && transitions.iter().all(|&(_, nb, na)| {
                                nb != 0
                                    && na != 0
                                    && ((nb | na) & !PURE_TEX_UAV_SRV_STATES) == 0
                            });
                        for (sub, new_before, new_after) in transitions {
                            if tracker.record(primary_raw, sub, new_after) {
                                super::super::vram::note_same_batch_uav_srv_conflict(primary_raw);
                                uav_transition = true;
                                castable_force_full_sync = true;
                                castable_skip_uav_flush = true;
                                force_non_dedup = true;
                                note_castable_force_full_sync(CastableForceFullSyncCause::BatchConflict);
                            }
                            out.push([0, b[1], lo, hi, sub, new_before, new_after, 0]);
                            super::super::barrier_groups::note_legacy_transition(primary_raw, sub, b[1], new_after);
                        }
                        if need_uav_flush {
                            let mut handled = false;
                            if scoped
                                && list_ty != D3D12_COMMAND_LIST_TYPE_COPY
                                && all_after_uav
                                && (if alias_opt { (b[1] & 1) == 0 } else { (b[1] & (1 | 2)) == 0 })
                            {
                                if let ScopedUavOutcome::Unaliased(targets) = resolve_scoped_uav_outcome(primary_raw) {
                                    let mut pushed = 0u64;
                                    for &t in targets.as_slice() {
                                        let uav_b = [2, 0, t as u32, (t as u64 >> 32) as u32, 0, 0, 0, 0];
                                        if !out.as_slice().contains(&uav_b) {
                                            out.push(uav_b);
                                            pushed += 1;
                                        }
                                    }
                                    if pushed > 0 {
                                        super::super::barrier_stats::note_uav_scoped_title(pushed);
                                    }
                                    if alias_opt && (b[1] & 2) != 0 {
                                        note_fb_alias_scoped(1);
                                    }
                                    scoped_uav_trans_elided = true;
                                    handled = true;
                                }
                            }
                            if !handled
                                && alias_opt
                                && scoped
                                && list_ty != D3D12_COMMAND_LIST_TYPE_COPY
                                && (b[1] & 1) == 0
                            {
                                match super::super::vram::texture_alias_scope(primary_raw) {
                                    super::super::vram::TexAliasScope::Unaliased if all_after_non_uav => {
                                        // Every subresource leaving `UNORDERED_ACCESS` received its own
                                        // per-subresource transition in `out` above.
                                        scoped_uav_trans_elided = true;
                                        note_fb_alias_scoped(1);
                                        handled = true;
                                    }
                                    super::super::vram::TexAliasScope::TextureOnlyAlias
                                        if use_enhanced && !touches_rt_ds =>
                                    {
                                        need_tex_alias_global = true;
                                        super::super::barrier_stats::note_uav_scoped_tex_alias(1);
                                        note_fb_alias_scoped(1);
                                        handled = true;
                                    }
                                    _ => {}
                                }
                            }
                            if !handled {
                                uav_transition = true;
                                castable_skip_uav_flush = true;
                                let pure_tex_uav_srv = alias_opt
                                    && use_enhanced
                                    && (b[1] & 1) == 0
                                    && !touches_rt_ds
                                    && all_pure_uav_srv;
                                if !pure_tex_uav_srv {
                                    castable_force_full_sync = true;
                                    note_castable_force_full_sync(CastableForceFullSyncCause::EmitManyFallback);
                                }
                                if scoped && !is_buffer(orig_res) {
                                    had_fb_alias = true;
                                    super::super::barrier_stats::note_uav_scoped_fallback_aliased(1);
                                }
                            }
                        }
                        continue;
                    }
                }
            } else {
                if b[5] == b[6] {
                    unhandled_skip = true;
                    continue;
                }
                // UAV writes before (or after) the transition: the same holds for the window buffers
                if (b[5] | b[6]) & UNORDERED_ACCESS != 0 {
                    if scoped && !is_buffer(orig_res) {
                        let canon = c_info.canonical_or(orig_res);
                        match super::super::vram::texture_alias_scope(canon) {
                            super::super::vram::TexAliasScope::Unaliased => {
                                scoped_uav_trans_elided = true;
                            }
                            super::super::vram::TexAliasScope::TextureOnlyAlias if use_enhanced => {
                                need_tex_alias_global = true;
                                super::super::barrier_stats::note_uav_scoped_tex_alias(1);
                            }
                            super::super::vram::TexAliasScope::TextureOnlyAlias
                            | super::super::vram::TexAliasScope::MayAliasBuffer => {
                                uav_transition = true;
                                had_fb_alias = true;
                                super::super::barrier_stats::note_uav_scoped_fallback_aliased(1);
                            }
                        }
                    } else if scoped
                        && use_enhanced
                        && scoped_uma_buf_barriers_enabled()
                        && !can_elide_clean
                        && !has_pending_direct_console_buf_write_to(this, orig_res)
                        && b[5] != 0
                        && b[6] != 0
                        && (b[5] & !PURE_UMA_BUFFER_STATES) == 0
                        && (b[6] & !PURE_UMA_BUFFER_STATES) == 0
                    {
                        let list_ty = *list_ty_cached.get_or_insert_with(|| {
                            tracked_list_type(this).unwrap_or_else(|| list_type(this))
                        });
                        if list_ty != D3D12_COMMAND_LIST_TYPE_COPY {
                            if let Some((win_raw, _)) = resolve_scoped_uma_buffer_target(orig_res) {
                                if scoped_bufs.try_push(win_raw) {
                                    scoped_uav_trans_elided = true;
                                } else {
                                    uav_transition = true;
                                }
                            } else {
                                uav_transition = true;
                            }
                        } else {
                            uav_transition = true;
                        }
                    } else {
                        uav_transition = true;
                        if !scoped && (from_enhanced || super::super::real::console_buffer(orig_res).is_none()) {
                            super::super::barrier_stats::note_legacy_uav_trans_tex_only();
                        }
                    }
                }
                if c_info.needs_state_note {
                    super::super::vram::note_castable_primary_subresource_state(orig_res, b[4], b[1], b[6]);
                }
                super::super::barrier_groups::note_legacy_transition(orig_res, b[4], b[1], b[6]);
            }
        }
        out.push(b);
    }
    let empty_fail_closed = fail_closed_on_skip
        && out.is_empty()
        && !(alias_opt
            && (scoped_skip_handled || need_tex_alias_global)
            && !unhandled_skip
            && !uav_transition);
    if empty_fail_closed {
        uav_transition = true;
    }
    let force_no_elide = castable_skip_uav_flush || empty_fail_closed;
    // `uav_barrier_x` computed `need_tex_uav_sync` BEFORE `reconcile_castable_transition_expanded_with_target`
    // resolved live per-subresource states. Whenever post-plan reconciliation (castable `need_uav_flush`,
    // collapsed castable aliasing, or empty fail-closed skip) requires UAV sync while a narrow
    // `enhanced_slot146_global` was already planned (`any_uav == true`), widen that enhanced global
    // barrier now so the UAV->SRV / UAV->UAV sync is never silently dropped.
    if uav_transition {
        if let Some(gb) = enhanced_slot146_global {
            let ty = *list_ty_cached.get_or_insert_with(|| {
                tracked_list_type(this).unwrap_or_else(|| list_type(this))
            });
            let widened = widen_slot146_for_uav_transition(
                this,
                ty,
                gb,
                castable_force_full_sync || empty_fail_closed,
            );
            enhanced_slot146_global = Some(widened);
            if let Some((ref mut cur_gb, _)) = emit_enhanced_global {
                *cur_gb = widened;
            } else if force_no_elide {
                let origin = elided_global_uav
                    .take()
                    .unwrap_or(super::super::barrier_stats::UavNullOrigin::Slot146);
                emit_enhanced_global = Some((widened, origin));
            }
        }
    }
    if should_count_scoped_uav_trans_elided(
        from_enhanced,
        scoped_uav_trans_elided,
        uav_transition,
        any_uav,
    ) {
        super::super::barrier_stats::note_uav_null_elided_scoped(1);
    }
    let mut fell_back_to_global = uav_transition && !any_uav;
    if fell_back_to_global {
        let origin = if from_enhanced {
            super::super::barrier_stats::UavNullOrigin::Slot146
        } else {
            super::super::barrier_stats::UavNullOrigin::LegacyUavTrans
        };
        if can_elide_clean && !force_no_elide {
            elided_global_uav = Some(origin);
        } else {
            let ty = *list_ty_cached.get_or_insert_with(|| {
                tracked_list_type(this).unwrap_or_else(|| list_type(this))
            });
            let force_full = castable_force_full_sync || empty_fail_closed;
            let gb_opt = if use_enhanced {
                if let Some(fb) = slot146_fallback_global {
                    Some(widen_slot146_for_uav_transition(this, ty, fb, force_full))
                } else {
                    fallback_global_for_reconcile(
                        ty,
                        force_full
                            || (ty == D3D12_COMMAND_LIST_TYPE_DIRECT
                                && (super::super::bind::is_rt_ds_dirty(this)
                                    || super::super::bind::is_legacy_uav_only(this))),
                    )
                }
            } else {
                None
            };
            if let Some(gb) = gb_opt {
                emit_enhanced_global = Some((gb, origin));
            } else if ty != D3D12_COMMAND_LIST_TYPE_COPY {
                out.push([2, 0, 0, 0, 0, 0, 0, 0]);
                super::super::barrier_stats::note_uav_null(origin);
            }
        }
    }
    let need_depth_plan = super::super::depth_uav::barriers_may_need_plan(out.as_slice());
    let tex_alias_gb = if need_tex_alias_global {
        let ty = *list_ty_cached.get_or_insert_with(|| {
            tracked_list_type(this).unwrap_or_else(|| list_type(this))
        });
        Some(tex_alias_global_for_list(this, ty))
    } else {
        None
    };
    let tex_alias_blocks_elide = tex_alias_gb.as_ref().is_some_and(|gb| {
        enhanced_barriers::global_barrier_requires_rt_ds_sync(gb)
            && super::super::bind::is_uav_dirty(this)
    });
    if let Some(origin) = elided_global_uav {
        if need_depth_plan || force_no_elide || tex_alias_blocks_elide {
            // Fail closed when `depth_uav` may inject pre-barrier plane copies or when castable
            // reconciliation requires a non-elidable flush.
            let ty = *list_ty_cached.get_or_insert_with(|| {
                tracked_list_type(this).unwrap_or_else(|| list_type(this))
            });
            let force_full = castable_force_full_sync || empty_fail_closed;
            if let Some(gb) = enhanced_slot146_global {
                let gb = if ty == D3D12_COMMAND_LIST_TYPE_COPY {
                    enhanced_barriers::copy_queue_global_barrier()
                } else {
                    gb
                };
                emit_enhanced_global = Some((gb, origin));
            } else if let Some(gb) = use_enhanced
                .then(|| {
                    if let Some(fb) = slot146_fallback_global {
                        Some(widen_slot146_for_uav_transition(this, ty, fb, force_full))
                    } else {
                        fallback_global_for_reconcile(
                            ty,
                            force_full
                                || (ty == D3D12_COMMAND_LIST_TYPE_DIRECT
                                    && (super::super::bind::is_rt_ds_dirty(this)
                                        || super::super::bind::is_legacy_uav_only(this))),
                        )
                    }
                })
                .flatten()
            {
                emit_enhanced_global = Some((gb, origin));
            } else if ty != D3D12_COMMAND_LIST_TYPE_COPY {
                out.push([2, 0, 0, 0, 0, 0, 0, 0]);
                super::super::barrier_stats::note_uav_null(origin);
            }
        } else {
            super::super::barrier_stats::note_uav_null_elided_clean(1);
            elided_any_global = true;
        }
    }
    if any_uav || fell_back_to_global || emit_enhanced_global.is_some() {
        // A full/UMA global barrier (or clean elision thereof) subsumes any tentative scoped buffer barriers.
        scoped_bufs.clear();
        // If `need_tex_alias_global` is also set alongside a narrower enhanced global (e.g. a
        // buffer-only `#146` global), merge the texture-only alias scope in so co-aliasing textures
        // are always synchronized too.
        if need_tex_alias_global {
            if let Some((ref mut gb, _)) = emit_enhanced_global {
                let tex_gb = tex_alias_gb.unwrap_or_else(|| {
                    let ty = *list_ty_cached.get_or_insert_with(|| {
                        tracked_list_type(this).unwrap_or_else(|| list_type(this))
                    });
                    tex_alias_global_for_list(this, ty)
                });
                if !enhanced_barriers::global_barrier_subsumes(gb, &tex_gb) {
                    *gb = enhanced_barriers::merge_global_barriers(*gb, tex_gb);
                }
            }
            need_tex_alias_global = false;
        }
    } else if need_tex_alias_global && scoped_bufs.is_empty() {
        let origin = if from_enhanced {
            super::super::barrier_stats::UavNullOrigin::Slot146
        } else {
            super::super::barrier_stats::UavNullOrigin::LegacyUavTrans
        };
        if can_elide_clean && !force_no_elide && !need_depth_plan && !tex_alias_blocks_elide {
            super::super::barrier_stats::note_uav_null_elided_clean(1);
            elided_any_global = true;
        } else {
            let tex_gb = tex_alias_gb.unwrap_or_else(|| {
                let ty = *list_ty_cached.get_or_insert_with(|| {
                    tracked_list_type(this).unwrap_or_else(|| list_type(this))
                });
                tex_alias_global_for_list(this, ty)
            });
            emit_enhanced_global = Some((tex_gb, origin));
        }
        need_tex_alias_global = false;
    }
    let mut depth_in_step: Option<Vec<u64>> = None;
    let castable_dirty = match &castable {
        Some((st, ps, tr, _)) => {
            took_castable_from_lists || !st.is_empty() || !ps.is_empty() || !tr.is_empty()
        }
        None => false,
    };
    if castable_dirty || need_depth_plan {
        type CastableSnapshot = (
            HashMap<usize, u32>,
            HashMap<usize, super::super::vram::CastableSplitState>,
            Vec<super::super::vram::CastableListTransition>,
            usize,
        );
        fn restore_into_list(
            entry: &mut ListState,
            save_castable: bool,
            castable: &mut Option<CastableSnapshot>,
            new_primaries: &mut Vec<ID3D12Resource>,
            redundant: &mut Vec<ID3D12Resource>,
        ) {
            if save_castable {
                if let Some((st, ps, tr, _)) = castable.take() {
                    entry.castable_state = st;
                    entry.castable_pending_splits = ps;
                    entry.castable_transitions = tr;
                }
            }
            for r in std::mem::take(new_primaries) {
                if let Some(dup) = entry.retain_depth_uav(r) {
                    redundant.push(dup);
                }
            }
        }
        let mut new_primaries: Vec<ID3D12Resource> = match &castable {
            Some((_, _, tr, start)) if tr.len() > *start => {
                tr[*start..].iter().map(|t| t.primary_res.clone()).collect()
            }
            _ => Vec::new(),
        };
        let mut redundant = Vec::new();
        let tracked_ty = if need_depth_plan {
            LISTS.with(this as usize, |entry| {
                restore_into_list(entry, castable_dirty, &mut castable, &mut new_primaries, &mut redundant);
                depth_in_step = Some(std::mem::take(&mut entry.depth_in_step));
                entry.list_type
            })
        } else {
            if took_castable_from_lists {
                if LISTS
                    .with_if_present(this as usize, |s| {
                        restore_into_list(s, true, &mut castable, &mut new_primaries, &mut redundant);
                    })
                    .is_none()
                {
                    redundant = std::mem::take(&mut new_primaries);
                }
            } else {
                LISTS.with(this as usize, |s| {
                    restore_into_list(s, true, &mut castable, &mut new_primaries, &mut redundant);
                });
            }
            None
        };
        // Drop any unused/redundant COM references strictly outside `LISTS`.
        drop(castable.take());
        drop(new_primaries);
        drop(redundant);
        if need_depth_plan && list_ty_cached.is_none() {
            list_ty_cached = Some(tracked_ty.unwrap_or_else(|| list_type(this)));
        }
    } else {
        drop(castable.take());
    }
    // depth buffers whose depth plane can have a twin: in PARK where the title has them in
    // UNORDERED_ACCESS, the twin copied around the transitions (`depth_uav`)
    let plane_copies = depth_in_step.map(|mut in_step| {
        let direct = list_ty_cached.unwrap_or_else(|| list_type(this)) == D3D12_COMMAND_LIST_TYPE_DIRECT;
        let mut out_vec = std::mem::replace(&mut out, InlineBarriers::with_capacity(0)).into_vec();
        let plan = super::super::depth_uav::plan_barriers(&mut out_vec, direct, &mut in_step);
        out = InlineBarriers::from_vec(out_vec);
        LISTS.with_if_present(this as usize, |s| {
            s.depth_in_step = in_step;
        });
        plan
    });
    // Resolve deferred resources in `out` BEFORE recording `note_texture_transitions` (and keeping
    // owned refs alive until after `PC_RESOURCE_BARRIER`), skipping transitions/aliasing whose
    // materialization fails and downgrading failed UAV barriers to global UAV barriers.
    let mut kept_deferred: Vec<ID3D12Resource> = Vec::new();
    let mut named_barriers: Vec<usize> = Vec::new();
    let mut orig_trans_targets: Vec<(usize, u32, D3D12_RESOURCE_STATES)> = Vec::new();
    let track_trans = super::super::title_textures::any()
        || super::super::lut3d::on()
        || super::super::tiny_uav_probe::enabled()
        || super::super::hdr_target_scan::enabled();
    if super::super::vram::any_deferred() && !out.is_empty() {
        let mut filtered = InlineBarriers::with_capacity(out.len());
        for mut b in out.as_slice().iter().copied() {
            match b[0] {
                0 => {
                    let orig_r = (b[2] as u64 | (b[3] as u64) << 32) as usize;
                    if orig_r != 0 {
                        named_barriers.push(orig_r);
                    }
                    if orig_r != 0 && super::super::vram::is_deferred(orig_r) {
                        let map_all = (b[5] | b[6]) & super::super::vram::DEFERRED_WRITE_STATES != 0;
                        let why = super::super::vram::barrier_why(b[1], b[4], b[5], b[6]);
                        match super::super::vram::materialize_deferred(orig_r, map_all, why) {
                            Some(real) => {
                                let real_raw = real.as_raw() as usize;
                                named_barriers.push(real_raw);
                                b[2] = real_raw as u32;
                                b[3] = (real_raw as u64 >> 32) as u32;
                                kept_deferred.push(real);
                                orig_trans_targets.push((orig_r, b[4], D3D12_RESOURCE_STATES(b[6] as i32)));
                                filtered.push(b);
                            }
                            None => {
                                note_deferred_barrier_skipped("transition", orig_r);
                            }
                        }
                    } else {
                        orig_trans_targets.push((orig_r, b[4], D3D12_RESOURCE_STATES(b[6] as i32)));
                        filtered.push(b);
                    }
                }
                1 => {
                    let mut ok = true;
                    for words in b[2..6].chunks_exact_mut(2) {
                        let orig_r = (words[0] as u64 | (words[1] as u64) << 32) as usize;
                        if orig_r != 0 {
                            named_barriers.push(orig_r);
                        }
                        if orig_r != 0 && super::super::vram::is_deferred(orig_r) {
                            match super::super::vram::materialize_deferred(orig_r, false, super::super::vram::MaterializeWhy::Barrier) {
                                Some(real) => {
                                    let real_raw = real.as_raw() as usize;
                                    named_barriers.push(real_raw);
                                    words[0] = real_raw as u32;
                                    words[1] = (real_raw as u64 >> 32) as u32;
                                    kept_deferred.push(real);
                                }
                                None => {
                                    note_deferred_barrier_skipped("aliasing", orig_r);
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if ok {
                        filtered.push(b);
                    }
                }
                2 => {
                    let orig_r = (b[2] as u64 | (b[3] as u64) << 32) as usize;
                    if orig_r != 0 {
                        named_barriers.push(orig_r);
                    }
                    if orig_r != 0 && super::super::vram::is_deferred(orig_r) {
                        match super::super::vram::materialize_deferred(orig_r, true, super::super::vram::MaterializeWhy::Barrier) {
                            Some(real) => {
                                let real_raw = real.as_raw() as usize;
                                named_barriers.push(real_raw);
                                b[2] = real_raw as u32;
                                b[3] = (real_raw as u64 >> 32) as u32;
                                kept_deferred.push(real);
                            }
                            None => {
                                b[2] = 0;
                                b[3] = 0;
                                note_deferred_barrier_skipped("uav", orig_r);
                            }
                        }
                    }
                    filtered.push(b);
                }
                _ => filtered.push(b),
            }
        }
        out = filtered;
    } else if !out.is_empty() {
        for b in out.as_slice() {
            match b[0] {
                0 => {
                    let r = (b[2] as u64 | (b[3] as u64) << 32) as usize;
                    if r != 0 {
                        named_barriers.push(r);
                    }
                    orig_trans_targets.push((r, b[4], D3D12_RESOURCE_STATES(b[6] as i32)));
                }
                1 => {
                    let r0 = (b[2] as u64 | (b[3] as u64) << 32) as usize;
                    let r1 = (b[4] as u64 | (b[5] as u64) << 32) as usize;
                    if r0 != 0 { named_barriers.push(r0); }
                    if r1 != 0 { named_barriers.push(r1); }
                }
                2 => {
                    let r = (b[2] as u64 | (b[3] as u64) << 32) as usize;
                    if r != 0 { named_barriers.push(r); }
                }
                _ => {}
            }
        }
    }
    if !named_barriers.is_empty() {
        super::note_list_named_many_use(this as usize, &named_barriers, super::super::late_release::list_use::BARRIER);
    }
    // the states uploads into textures kept in step start from once this list has run
    if track_trans && !orig_trans_targets.is_empty() {
        let t = orig_trans_targets.as_slice();
        note_texture_transitions(this as usize, t);
        super::super::lut3d::note_transitions(this as usize, t);
        super::super::tiny_uav_probe::note_transitions(this as usize, t);
        super::super::hdr_target_scan::note_transitions(this as usize, t);
    }
    // (a superseded target the title moves is used again: `placements`; always use original
    // title handles and skip barriers whose deferred materialization failed)
    let mut barrier_targets: Vec<usize> = Vec::new();
    for &(r, _, _) in &orig_trans_targets {
        let c = super::super::barrier_groups::cached_castable_barrier_info(r).canonical_or(r);
        barrier_targets.push(c);
        super::super::placements::note_use(c);
    }
    if !barrier_targets.is_empty() {
        super::record_target_uses_with_kind(this as usize, &barrier_targets, super::super::late_release::list_use::BARRIER);
    }
    capture.amend(|op| {
        if let super::super::capture::Op::Barrier { sent, plane_copies: copies, .. } = op {
            sent.clear();
            sent.extend_from_slice(out.as_slice());
            *copies = plane_copies.as_ref().map_or(0, |p| p.to_plane.len() + p.to_twin.len());
        }
    });
    // Drain `#146` / `#26` enhanced global barriers BEFORE `stencil_copies_on` / `plane_copies_on`
    // (matching legacy `ENH=0` ordering at `uav_barrier_x`) so depth-twin plane copies never read
    // in-flight compute depth-UAV writes.
    let mut emitted_enhanced_slot146_global = false;
    let mut emitted_any_global = false;
    if let Some((gb, origin)) = emit_enhanced_global {
        let ty = *list_ty_cached.get_or_insert_with(|| {
            tracked_list_type(this).unwrap_or_else(|| list_type(this))
        });
        let direct = ty == D3D12_COMMAND_LIST_TYPE_DIRECT;
        let allow_subsumed_dedup = !force_no_elide
            || (alias_opt && !empty_fail_closed && !force_non_dedup);
        if allow_subsumed_dedup
            && !need_depth_plan
            && can_elide_subsumed_global_barrier(this, &gb, direct)
        {
            super::super::barrier_stats::note_uav_null_elided_clean(1);
            elided_any_global = true;
        } else if enhanced_barriers::emit_global_barrier(this, gb) {
            if from_enhanced {
                emitted_enhanced_slot146_global = true;
            }
            emitted_any_global = true;
            let has_pre_copies = plane_copies
                .as_ref()
                .is_some_and(|p| !p.to_plane.is_empty() || !p.stencil_to_plane.is_empty());
            if ty != D3D12_COMMAND_LIST_TYPE_COPY {
                apply_enhanced_global_clean_state(this, &gb, direct, !has_pre_copies);
            }
        } else {
            if ty != D3D12_COMMAND_LIST_TYPE_COPY {
                if plane_copies.is_some() {
                    emit_uav_barrier_pc(this, origin);
                    emitted_any_global = true;
                } else {
                    out.push([2, 0, 0, 0, 0, 0, 0, 0]);
                    super::super::barrier_stats::note_uav_null(origin);
                }
            }
        }
    }
    if let Some(p) = &plane_copies {
        stencil_copies_on(this, &p.stencil_to_plane, false);
        plane_copies_on(this, &p.to_plane, false);
    }
    if emit_enhanced_global.is_none() && !scoped_bufs.is_empty() {
        let ty = *list_ty_cached.get_or_insert_with(|| {
            tracked_list_type(this).unwrap_or_else(|| list_type(this))
        });
        let direct = ty == D3D12_COMMAND_LIST_TYPE_DIRECT;
        let params = enhanced_barriers::two_pass_uav_buffer_params(direct);
        let win_slice = scoped_bufs.uma_windows.as_slice();
        let count = win_slice.len().min(SCOPED_ENHANCED_BUF_CAP);
        let mut ptrs = [std::ptr::null_mut::<c_void>(); SCOPED_ENHANCED_BUF_CAP];
        for (dst, &win_raw) in ptrs[..count].iter_mut().zip(win_slice[..count].iter()) {
            *dst = win_raw as *mut c_void;
        }
        let mut specs: [std::mem::MaybeUninit<(
            &ID3D12Resource,
            enhanced_barriers::BufferBarrierParams,
        )>; SCOPED_ENHANCED_BUF_CAP] =
            [const { std::mem::MaybeUninit::uninit() }; SCOPED_ENHANCED_BUF_CAP];
        let mut all_borrowed = count > 0 && count == win_slice.len();
        let mut built = 0usize;
        if all_borrowed {
            for ptr in &ptrs[..count] {
                if let Some(res) = ID3D12Resource::from_raw_borrowed(ptr) {
                    specs[built].write((res, params));
                    built += 1;
                } else {
                    all_borrowed = false;
                    break;
                }
            }
        }
        let mut emitted_tex_gb: Option<D3D12_GLOBAL_BARRIER> = None;
        let emitted_bufs = if all_borrowed && built == count {
            let spec_slice = std::slice::from_raw_parts(
                specs.as_ptr().cast::<(&ID3D12Resource, enhanced_barriers::BufferBarrierParams)>(),
                built,
            );
            if need_tex_alias_global {
                let tex_gb = tex_alias_global_for_list(this, ty);
                if alias_opt
                    && !force_no_elide
                    && !need_depth_plan
                    && can_elide_subsumed_global_barrier(this, &tex_gb, direct)
                {
                    if enhanced_barriers::emit_buffer_barriers(this, spec_slice) {
                        elided_any_global = true;
                        super::super::barrier_stats::note_uav_null_elided_clean(1);
                        true
                    } else {
                        false
                    }
                } else if enhanced_barriers::emit_buffers_and_global_barrier(this, spec_slice, tex_gb) {
                    emitted_tex_gb = Some(tex_gb);
                    true
                } else {
                    false
                }
            } else {
                enhanced_barriers::emit_buffer_barriers(this, spec_slice)
            }
        } else {
            false
        };
        if emitted_bufs {
            super::super::barrier_stats::note_uav_scoped_title(built as u64);
            if let Some(tex_gb) = emitted_tex_gb {
                emitted_any_global = true;
                if ty != D3D12_COMMAND_LIST_TYPE_COPY {
                    apply_enhanced_global_clean_state(this, &tex_gb, direct, true);
                }
            }
        } else {
            // Fail closed if `ID3D12GraphicsCommandList7::Barrier` declined emission or a UMA window
            // borrow failed: emit global sync so UMA window visibility is never dropped.
            fell_back_to_global = true;
            let origin = if from_enhanced {
                super::super::barrier_stats::UavNullOrigin::Slot146
            } else {
                super::super::barrier_stats::UavNullOrigin::LegacyUav
            };
            if ty != D3D12_COMMAND_LIST_TYPE_COPY {
                out.push([2, 0, 0, 0, 0, 0, 0, 0]);
                super::super::barrier_stats::note_uav_null(origin);
            }
        }
    }
    if !out.is_empty() {
        let mut trans_n = 0u64;
        let mut alias_n = 0u64;
        let mut emitted_global_uav = false;
        for b in out.as_slice() {
            if b[0] == 0 {
                trans_n += 1;
            } else if b[0] == 1 {
                alias_n += 1;
            } else if b[0] == 2 && b[2] == 0 && b[3] == 0 {
                emitted_global_uav = true;
            }
        }
        super::super::barrier_stats::note_pc_barrier_batch(trans_n, alias_n);
        debug_assert_eq!(
            (out.as_ptr() as usize) % std::mem::align_of::<D3D12_RESOURCE_BARRIER>(),
            0,
            "D3D12_RESOURCE_BARRIER buffer must be 8-byte aligned",
        );
        if super::super::hdr_target_scan::recording() {
            super::super::hdr_target_scan::before_transitions(this, out.as_slice());
        }
        if super::super::vram::check_deferred_placeholder_enabled() {
            let ltype = list_type(this).0;
            for b in out.as_slice() {
                if b[0] == 0 {
                    let r = (b[2] as u64 | (b[3] as u64) << 32) as usize;
                    super::super::vram::check_pc_resource_not_placeholder("list_x::resource_barrier_x", ltype, "transition", r);
                } else if b[0] == 1 {
                    let r0 = (b[2] as u64 | (b[3] as u64) << 32) as usize;
                    let r1 = (b[4] as u64 | (b[5] as u64) << 32) as usize;
                    super::super::vram::check_pc_resource_not_placeholder("list_x::resource_barrier_x", ltype, "alias_before", r0);
                    super::super::vram::check_pc_resource_not_placeholder("list_x::resource_barrier_x", ltype, "alias_after", r1);
                } else if b[0] == 2 {
                    let r = (b[2] as u64 | (b[3] as u64) << 32) as usize;
                    super::super::vram::check_pc_resource_not_placeholder("list_x::resource_barrier_x", ltype, "uav", r);
                }
            }
        }
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const [u32; 8])>(this, PC_RESOURCE_BARRIER)(this, out.len() as u32, out.as_ptr());
        drop(kept_deferred);
        if emitted_enhanced_slot146_global && emitted_global_uav {
            super::super::barrier_stats::note_slot146_double_uav_null();
        }
        if emitted_global_uav {
            emitted_any_global = true;
            let has_post_copies = plane_copies
                .as_ref()
                .is_some_and(|p| !p.to_twin.is_empty() || !p.stencil_to_twin.is_empty());
            if !has_post_copies {
                super::super::bind::clear_after_legacy_uav_barrier(this);
            }
            clear_pending_direct_console_buf_write(this);
        }
    }
    if let Some(p) = &plane_copies {
        plane_copies_on(this, &p.to_twin, true);
        stencil_copies_on(this, &p.stencil_to_twin, true);
    }
    if let Some(p) = plane_copies {
        retain_depth_uav_resources(this as usize, p.into_retained_resources());
    }
    let fb_alias_accounted = if had_fb_alias {
        if emitted_any_global {
            note_fb_alias_global(1);
            true
        } else if elided_any_global {
            note_fb_alias_deduped(1);
            true
        } else {
            false
        }
    } else {
        false
    };
    BarrierExecResult {
        fell_back_to_global,
        emitted_global: emitted_any_global,
        elided_global: elided_any_global,
        fb_alias_accounted,
    }
}

/// The copies between stencil planes and their twins around a title's barriers
/// (`depth_uav::plan_barriers`) on `list`, through each twin's buffer: into the twins
/// (`to_twin`) or into the planes. The depth buffer rests in `depth_uav::PARK` (COPY_SOURCE)
/// before and after, the twin in UNORDERED_ACCESS, the buffer in COPY_DEST. Whole subresources
/// (a D3D12 copy of a stencil plane takes the whole of it).
unsafe fn stencil_copies_on(list: *mut c_void, copies: &[super::super::depth_uav::StencilCopy], to_twin: bool) {
    if copies.is_empty() {
        return;
    }
    super::super::bind::mark_rt_ds_dirty(list);
    let barriers = |b: &[[u32; 8]]| pc::<unsafe extern "system" fn(*mut c_void, u32, *const [u32; 8])>(list, PC_RESOURCE_BARRIER)(list, b.len() as u32, b.as_ptr());
    let tr = |res: usize, sub: u32, before: u32, after: u32| [0, 0, res as u32, (res as u64 >> 32) as u32, sub, before, after, 0];
    let all = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    let at = |res: usize, k: u32| D3D12_TEXTURE_COPY_LOCATION { pResource: transmute_copy(&res), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: k } };
    let copy = pc::<unsafe extern "system" fn(*mut c_void, *const D3D12_TEXTURE_COPY_LOCATION, u32, u32, u32, *const D3D12_TEXTURE_COPY_LOCATION, *const D3D12_BOX)>(list, PC_COPY_TEXTURE_REGION);
    let (copy_src, copy_dst) = (D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32);
    for c in copies {
        let (twin, through) = (c.twin.as_raw() as usize, c.through.as_raw() as usize);
        let mips = c.mips.max(1) as u32;
        for &k in &c.subs {
            let m = k % mips;
            let (w, h) = ((c.width >> m).max(1), (c.height >> m).max(1));
            let placed = D3D12_TEXTURE_COPY_LOCATION {
                pResource: transmute_copy(&through),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8_TYPELESS, Width: w, Height: h, Depth: 1, RowPitch: super::super::depth_uav::stencil_pitch(w) },
                    },
                },
            };
            let plane = c.first + k;
            if to_twin {
                // plane → buffer → twin
                copy(list, &placed, 0, 0, 0, &at(c.depth, plane), std::ptr::null());
                barriers(&[tr(through, all, copy_dst, copy_src), tr(twin, k, UNORDERED_ACCESS, copy_dst)]);
                copy(list, &at(twin, k), 0, 0, 0, &placed, std::ptr::null());
                barriers(&[tr(twin, k, copy_dst, UNORDERED_ACCESS), tr(through, all, copy_src, copy_dst)]);
            } else {
                // twin → buffer → plane
                barriers(&[tr(twin, k, UNORDERED_ACCESS, copy_src)]);
                copy(list, &placed, 0, 0, 0, &at(twin, k), std::ptr::null());
                barriers(&[tr(twin, k, copy_src, UNORDERED_ACCESS), tr(through, all, copy_dst, copy_src), tr(c.depth, plane, super::super::depth_uav::PARK, copy_dst)]);
                copy(list, &at(c.depth, plane), 0, 0, 0, &placed, std::ptr::null());
                barriers(&[tr(c.depth, plane, copy_dst, super::super::depth_uav::PARK), tr(through, all, copy_src, copy_dst)]);
            }
        }
    }
}

/// Tracks skipped R24G8 depth-UAV plane copies (logs the first 8 immediately and a 1/min summary).
#[derive(Default)]
struct D24CopyStats {
    done_to_twin: u64,
    done_to_plane: u64,
    skip_to_twin: u64,
    skip_to_plane: u64,
    logged_first_skip: u64,
    last_summary_total: u64,
    last_summary_at: Option<std::time::Instant>,
    last_skip_reason: Option<&'static str>,
}

const D24_SKIP_FIRST_LIMIT: u64 = 8;
const D24_SUMMARY_EVERY: std::time::Duration = std::time::Duration::from_secs(60);

struct D24Summary {
    done_total: u64,
    done_to_twin: u64,
    done_to_plane: u64,
    skip_total: u64,
    skip_to_twin: u64,
    skip_to_plane: u64,
    last_reason: &'static str,
}

impl D24CopyStats {
    fn maybe_summary(&mut self, now: std::time::Instant) -> Option<D24Summary> {
        let done_total = self.done_to_twin + self.done_to_plane;
        let skip_total = self.skip_to_twin + self.skip_to_plane;
        let total = done_total + skip_total;
        match self.last_summary_at {
            None => {
                self.last_summary_at = Some(now);
                None
            }
            Some(prev) if now.duration_since(prev) >= D24_SUMMARY_EVERY && total > self.last_summary_total => {
                self.last_summary_at = Some(now);
                self.last_summary_total = total;
                Some(D24Summary {
                    done_total,
                    done_to_twin: self.done_to_twin,
                    done_to_plane: self.done_to_plane,
                    skip_total,
                    skip_to_twin: self.skip_to_twin,
                    skip_to_plane: self.skip_to_plane,
                    last_reason: self.last_skip_reason.unwrap_or("none"),
                })
            }
            _ => None,
        }
    }

    fn record_skip(
        &mut self,
        now: std::time::Instant,
        to_twin: bool,
        reason: &'static str,
    ) -> (bool, Option<D24Summary>, u64) {
        if to_twin {
            self.skip_to_twin += 1;
        } else {
            self.skip_to_plane += 1;
        }
        self.last_skip_reason = Some(reason);
        let skip_total = self.skip_to_twin + self.skip_to_plane;
        let log_single = if self.logged_first_skip < D24_SKIP_FIRST_LIMIT {
            self.logged_first_skip += 1;
            true
        } else {
            false
        };
        let summary = self.maybe_summary(now);
        (log_single, summary, skip_total)
    }

    fn record_done(
        &mut self,
        now: std::time::Instant,
        to_twin: bool,
    ) -> Option<D24Summary> {
        if to_twin {
            self.done_to_twin += 1;
        } else {
            self.done_to_plane += 1;
        }
        self.maybe_summary(now)
    }
}

fn d24_copy_stats() -> &'static std::sync::Mutex<D24CopyStats> {
    static STATE: std::sync::Mutex<D24CopyStats> = std::sync::Mutex::new(D24CopyStats {
        done_to_twin: 0,
        done_to_plane: 0,
        skip_to_twin: 0,
        skip_to_plane: 0,
        logged_first_skip: 0,
        last_summary_total: 0,
        last_summary_at: None,
        last_skip_reason: None,
    });
    &STATE
}

fn emit_d24_summary(s: D24Summary) {
    if s.skip_total > 0 {
        crate::xlog_warn!(
            "D3D12.X: R24G8 depth UAV copies summary: done={} (to_twin={}, to_plane={}), skipped={} (to_twin={}, to_plane={}, last_reason={})",
            s.done_total, s.done_to_twin, s.done_to_plane,
            s.skip_total, s.skip_to_twin, s.skip_to_plane, s.last_reason
        );
    } else {
        crate::xlog_info!(
            "D3D12.X: R24G8 depth UAV copies summary: done={} (to_twin={}, to_plane={}), skipped=0",
            s.done_total, s.done_to_twin, s.done_to_plane
        );
    }
}

fn record_d24_skip(to_twin: bool, width: u32, height: u32, r16: bool, reason: &'static str) {
    let (log_single, summary, skip_total) = d24_copy_stats()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .record_skip(std::time::Instant::now(), to_twin, reason);
    let dir = if to_twin { "to_twin" } else { "to_plane" };
    let fmt = if r16 { "R16" } else { "R32" };
    if log_single {
        crate::xlog_warn!(
            "D3D12.X: R24G8 depth UAV copy SKIPPED (#{skip_total}, {dir}, {width}x{height}, {fmt}, reason={reason})"
        );
    }
    if let Some(s) = summary {
        emit_d24_summary(s);
    }
}

fn record_d24_done(to_twin: bool) {
    let summary = d24_copy_stats()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .record_done(std::time::Instant::now(), to_twin);
    if let Some(s) = summary {
        emit_d24_summary(s);
    }
}

#[cfg(test)]
#[test]
fn d24_skip_state_logs_first_eight_and_rate_limits_summary() {
    let t0 = std::time::Instant::now();
    let mut s = D24CopyStats::default();
    assert!(s.record_done(t0, true).is_none());
    assert!(s.record_done(t0 + std::time::Duration::from_secs(5), false).is_none());
    assert!(s.record_done(t0 + std::time::Duration::from_secs(10), true).is_none());

    // Done-only summary after 60 s.
    let done_sum = s.record_done(t0 + std::time::Duration::from_secs(61), false).unwrap();
    assert_eq!((done_sum.done_total, done_sum.done_to_twin, done_sum.done_to_plane), (4, 2, 2));
    assert_eq!(done_sum.skip_total, 0);
    assert_eq!(done_sum.last_reason, "none");

    // First 8 skips log individually; none trigger an early summary.
    for i in 1..=8 {
        let (single, summary, skip_total) = s.record_skip(t0 + std::time::Duration::from_secs(65), i % 2 == 1, "pass_unavailable");
        assert!(single, "expected first 8 to log individually (i={i})");
        assert!(summary.is_none());
        assert_eq!(skip_total, i);
    }
    let (single, summary, skip_total) = s.record_skip(t0 + std::time::Duration::from_secs(70), true, "through_va_zero");
    assert!(!single);
    assert!(summary.is_none());
    assert_eq!(skip_total, 9);

    // Combined summary after next 60 s reports both done and skipped per direction.
    let (single, summary, skip_total) = s.record_skip(t0 + std::time::Duration::from_secs(122), false, "through_va_zero");
    assert!(!single);
    let sum = summary.unwrap();
    assert_eq!(skip_total, 10);
    assert_eq!((sum.done_total, sum.done_to_twin, sum.done_to_plane), (4, 2, 2));
    assert_eq!((sum.skip_total, sum.skip_to_twin, sum.skip_to_plane), (10, 5, 5));
    assert_eq!(sum.last_reason, "through_va_zero");

    // Rate-limited within 60 s.
    let (_, summary_again, _) = s.record_skip(t0 + std::time::Duration::from_secs(125), false, "through_va_zero");
    assert!(summary_again.is_none());
}

/// The copies between depth planes and their twins around a title's barriers
/// (`depth_uav::plan_barriers`) on `list`: into the twins (`to_twin`, after the barriers: the
/// buffer rests in `depth_uav::PARK`, COPY_SOURCE) or into the planes (before them: the buffer
/// goes PARK → COPY_DEST for direct formats, or PARK → DEPTH_WRITE for `R24G8_TYPELESS`, where
/// the title's transition out of UNORDERED_ACCESS takes it on). The twin rests in
/// UNORDERED_ACCESS. Formats `19 | 39 | 53` copy directly; `R24G8_TYPELESS` (`44`) unpacks via
/// `depth_uav::D24Convert` compute (`to_twin`) and writes via a hardware `SV_Depth` fullscreen
/// draw (`to_plane`, keeping stencil untouched and matching GPU float->D24 quantization
/// bit-for-bit), restoring the list's tracked pipeline and graphics bindings.
unsafe fn plane_copies_on(list: *mut c_void, copies: &[super::super::depth_uav::PlaneCopy], to_twin: bool) {
    if copies.is_empty() {
        return;
    }
    super::super::bind::mark_rt_ds_dirty(list);
    let barriers = |b: &[[u32; 8]]| pc::<unsafe extern "system" fn(*mut c_void, u32, *const [u32; 8])>(list, PC_RESOURCE_BARRIER)(list, b.len() as u32, b.as_ptr());
    let tr = |res: usize, sub: u32, before: u32, after: u32| [0, 0, res as u32, (res as u64 >> 32) as u32, sub, before, after, 0];
    let all = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    let at = |res: usize, k: u32| D3D12_TEXTURE_COPY_LOCATION { pResource: transmute_copy(&res), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: k } };
    let copy = pc::<unsafe extern "system" fn(*mut c_void, *const D3D12_TEXTURE_COPY_LOCATION, u32, u32, u32, *const D3D12_TEXTURE_COPY_LOCATION, *const D3D12_BOX)>(list, PC_COPY_TEXTURE_REGION);
    let (copy_src, copy_dst) = (D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32);
    let (depth_write, ps_srv) = (D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32);
    let mut touched_pso = false;
    let mut touched_gfx = false;
    for c in copies {
        let twin = c.twin.as_raw() as usize;
        let Some(d24) = &c.d24 else {
            let twin_in = if to_twin { copy_dst } else { copy_src };
            if to_twin {
                barriers(&[tr(twin, all, UNORDERED_ACCESS, twin_in)]);
            } else {
                barriers(&[tr(twin, all, UNORDERED_ACCESS, twin_in), tr(c.depth, c.sub, super::super::depth_uav::PARK, copy_dst)]);
            }
            for &k in &c.subs {
                let (dst, src) = if to_twin { (at(twin, k), at(c.depth, k)) } else { (at(c.depth, k), at(twin, k)) };
                copy(list, &dst, 0, 0, 0, &src, std::ptr::null());
            }
            super::super::bind::mark_rt_ds_dirty(list);
            barriers(&[tr(twin, all, twin_in, UNORDERED_ACCESS)]);
            continue;
        };

        // Keep the depth buffer state machine consistent with `plan_barriers` (`before = DEPTH_WRITE`)
        // even if `D24Convert` is unavailable.
        if !to_twin {
            barriers(&[tr(c.depth, c.sub, super::super::depth_uav::PARK, depth_write)]);
        }
        let Some(dev) = device_of(list) else {
            record_d24_skip(to_twin, d24.width, d24.height, d24.r16, "no_device");
            continue;
        };
        let Some(pass) = super::super::depth_uav::D24Convert::of(&dev) else {
            record_d24_skip(to_twin, d24.width, d24.height, d24.r16, "pass_unavailable");
            continue;
        };
        let through_raw = d24.through.as_raw() as usize;
        let through_va = d24.through.GetGPUVirtualAddress();
        if through_va == 0 {
            record_d24_skip(to_twin, d24.width, d24.height, d24.r16, "through_va_zero");
            continue;
        }
        let set_pso = pc::<unsafe extern "system" fn(*mut c_void, *mut c_void)>(list, PC_SET_PIPELINE_STATE);
        let mips = d24.mips.max(1) as u32;
        let twin_fmt = if d24.r16 { DXGI_FORMAT_R16_TYPELESS } else { DXGI_FORMAT_R32_TYPELESS };

        if to_twin {
            let set_rs = pc::<unsafe extern "system" fn(*mut c_void, *mut c_void)>(list, PC_SET_COMPUTE_ROOT_SIGNATURE);
            let set_consts = pc::<unsafe extern "system" fn(*mut c_void, u32, u32, *const u32, u32)>(list, PC_SET_COMPUTE_ROOT_32BIT_CONSTANTS);
            let set_uav = pc::<unsafe extern "system" fn(*mut c_void, u32, u64)>(list, PC_SET_COMPUTE_ROOT_UAV);
            let dispatch = pc::<unsafe extern "system" fn(*mut c_void, u32, u32, u32)>(list, PC_DISPATCH);
            let mode = super::super::depth_uav::D24UnpackMode::select(d24.r16);
            for &k in &c.subs {
                let m = k % mips;
                let (w, h) = ((d24.width >> m).max(1), (d24.height >> m).max(1));
                let (plane_pitch, twin_pitch, twin_off, _) = super::super::depth_uav::d24_staging_layout(w, h, d24.r16);
                let plane_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: transmute_copy(&through_raw),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R32_TYPELESS,
                                Width: w,
                                Height: h,
                                Depth: 1,
                                RowPitch: plane_pitch,
                            },
                        },
                    },
                };
                let twin_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: transmute_copy(&through_raw),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: twin_off,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: twin_fmt,
                                Width: w,
                                Height: h,
                                Depth: 1,
                                RowPitch: twin_pitch,
                            },
                        },
                    },
                };
                let consts = [w, h, plane_pitch, twin_pitch, 0u32, twin_off as u32, mode as u32];
                let (gx, gy) = mode.groups(w, h);
                // plane 0 (PARK=COPY_SOURCE) -> through@0 -> unpack -> through@twin_off -> twin
                copy(list, &plane_loc, 0, 0, 0, &at(c.depth, k), std::ptr::null());
                barriers(&[tr(through_raw, all, copy_dst, UNORDERED_ACCESS)]);
                set_rs(list, pass.unpack_rs_raw());
                super::super::bind::invalidate_pc_root_cache(list, false);
                set_pso(list, pass.unpack_pso_raw());
                set_consts(list, 0, consts.len() as u32, consts.as_ptr(), 0);
                set_uav(list, 1, through_va);
                dispatch(list, gx, gy, 1);
                super::super::bind::mark_uav_dirty(list);
                touched_pso = true;
                barriers(&[tr(through_raw, all, UNORDERED_ACCESS, copy_src), tr(twin, k, UNORDERED_ACCESS, copy_dst)]);
                copy(list, &at(twin, k), 0, 0, 0, &twin_loc, std::ptr::null());
                barriers(&[tr(twin, k, copy_dst, UNORDERED_ACCESS), tr(through_raw, all, copy_src, copy_dst)]);
                record_d24_done(true);
            }
        } else {
            let set_gfx_rs = pc::<unsafe extern "system" fn(*mut c_void, *mut c_void)>(list, PC_SET_GRAPHICS_ROOT_SIGNATURE);
            let set_gfx_consts = pc::<unsafe extern "system" fn(*mut c_void, u32, u32, *const u32, u32)>(list, PC_SET_GRAPHICS_ROOT_32BIT_CONSTANTS);
            let set_gfx_srv = pc::<unsafe extern "system" fn(*mut c_void, u32, u64)>(list, PC_SET_GRAPHICS_ROOT_SRV);
            let set_topo = pc::<unsafe extern "system" fn(*mut c_void, u32)>(list, PC_IA_SET_PRIMITIVE_TOPOLOGY);
            let set_vp = pc::<unsafe extern "system" fn(*mut c_void, u32, *const D3D12_VIEWPORT)>(list, PC_RS_SET_VIEWPORTS);
            let set_sc = pc::<unsafe extern "system" fn(*mut c_void, u32, *const windows::Win32::Foundation::RECT)>(list, PC_RS_SET_SCISSOR_RECTS);
            let set_rt = pc::<unsafe extern "system" fn(*mut c_void, u32, *const usize, i32, *const usize)>(list, PC_OM_SET_RENDER_TARGETS);
            let draw = pc::<unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32)>(list, PC_DRAW_INSTANCED);
            for &k in &c.subs {
                let m = k % mips;
                let (w, h) = ((d24.width >> m).max(1), (d24.height >> m).max(1));
                let (_, twin_pitch, twin_off, _) = super::super::depth_uav::d24_staging_layout(w, h, d24.r16);
                let twin_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: transmute_copy(&through_raw),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: twin_off,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: twin_fmt,
                                Width: w,
                                Height: h,
                                Depth: 1,
                                RowPitch: twin_pitch,
                            },
                        },
                    },
                };
                // twin -> through@twin_off -> fullscreen SV_Depth draw into plane 0 (DEPTH_WRITE)
                barriers(&[tr(twin, k, UNORDERED_ACCESS, copy_src)]);
                copy(list, &twin_loc, 0, 0, 0, &at(twin, k), std::ptr::null());
                barriers(&[tr(twin, k, copy_src, UNORDERED_ACCESS), tr(through_raw, all, copy_dst, ps_srv)]);
                let dsv = pass.create_dsv_slot(&dev, c.depth, k, d24.mips, d24.array);
                let vp = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: w as f32, Height: h as f32, MinDepth: 0.0, MaxDepth: 1.0 };
                let sc = windows::Win32::Foundation::RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 };
                let consts = [twin_pitch, u32::from(d24.r16)];
                set_gfx_rs(list, pass.write_rs_raw());
                super::super::bind::invalidate_pc_root_cache(list, true);
                set_pso(list, pass.write_pso_raw());
                set_gfx_consts(list, 0, consts.len() as u32, consts.as_ptr(), 0);
                set_gfx_srv(list, 1, through_va + twin_off);
                // D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST = 4
                set_topo(list, 4);
                set_vp(list, 1, &vp);
                set_sc(list, 1, &sc);
                set_rt(list, 0, std::ptr::null(), 0, &dsv);
                draw(list, 3, 1, 0, 0);
                super::super::bind::mark_uav_dirty(list);
                if super::super::tiny_uav_probe::follow_recording() {
                    super::super::tiny_uav_probe::after_d24_to_plane(list, c.depth, twin, k, w, h, d24.r16);
                }
                touched_pso = true;
                touched_gfx = true;
                barriers(&[tr(through_raw, all, ps_srv, copy_dst)]);
                record_d24_done(false);
            }
        }
    }
    restore_after_d24_convert(list, touched_pso, touched_gfx);
}

/// Restore title graphics/pipeline state after internal `D24Convert` helper passes and invalidate
/// viewport/scissor/topology dedup cache bits since the helper wrote native RS/IA state directly.
pub(super) unsafe fn restore_after_d24_convert(list: *mut c_void, touched_pso: bool, touched_gfx: bool) {
    if !touched_pso && !touched_gfx {
        return;
    }
    let (restore_pso, bindings) = LISTS
        .with_if_present(list as usize, |s| {
            if touched_pso && s.using_fallback_pso {
                s.pso_dirty = true;
                s.using_fallback_pso = false;
            }
            if touched_gfx {
                s.bindings.fixed_dedup_valid &= !(DEDUP_VIEWPORTS | DEDUP_SCISSORS | DEDUP_TOPOLOGY);
            }
            (
                (touched_pso && s.bound_pso != 0).then_some(s.bound_pso),
                touched_gfx.then(|| s.bindings.clone()),
            )
        })
        .unwrap_or((None, None));
    if touched_gfx {
        if let Some(b) = &bindings {
            if let Some(t) = b.topology {
                pc::<unsafe extern "system" fn(*mut c_void, u32)>(list, PC_IA_SET_PRIMITIVE_TOPOLOGY)(list, t);
            }
            if !b.viewports.is_empty() {
                pc::<unsafe extern "system" fn(*mut c_void, u32, *const D3D12_VIEWPORT)>(list, PC_RS_SET_VIEWPORTS)(list, b.viewports.len() as u32, b.viewports.as_slice().as_ptr());
            }
            if !b.scissors.is_empty() {
                pc::<unsafe extern "system" fn(*mut c_void, u32, *const windows::Win32::Foundation::RECT)>(list, PC_RS_SET_SCISSOR_RECTS)(list, b.scissors.len() as u32, b.scissors.as_slice().as_ptr());
            }
            if let Some(rt) = &b.render_targets {
                let d = rt.dsv.unwrap_or(0);
                let (n, rts_ptr) = if rt.handles.is_empty() { (0, std::ptr::null()) } else { (rt.num_targets, rt.handles.as_ptr()) };
                pc::<unsafe extern "system" fn(*mut c_void, u32, *const usize, i32, *const usize)>(list, PC_OM_SET_RENDER_TARGETS)(
                    list,
                    n,
                    rts_ptr,
                    rt.single,
                    if rt.dsv.is_some() { &d } else { std::ptr::null() },
                );
            } else {
                pc::<unsafe extern "system" fn(*mut c_void, u32, *const usize, i32, *const usize)>(list, PC_OM_SET_RENDER_TARGETS)(
                    list, 0, std::ptr::null(), 0, std::ptr::null(),
                );
            }
        } else {
            pc::<unsafe extern "system" fn(*mut c_void, u32, *const usize, i32, *const usize)>(list, PC_OM_SET_RENDER_TARGETS)(
                list, 0, std::ptr::null(), 0, std::ptr::null(),
            );
        }
    }
    if let Some(bound_pso) = restore_pso {
        let resolved = resolve_and_record_pipeline_lazy(list as usize, bound_pso);
        if resolved != 0 {
            pc::<unsafe extern "system" fn(*mut c_void, usize)>(list, PC_SET_PIPELINE_STATE)(list, resolved);
            super::super::bind::set_pc_bound_pso_if_present(list, resolved);
        }
    }
}

/// D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | INDEX_BUFFER: valid for buffers only
const BUFFER_ONLY_STATES: u32 = 0x1 | 0x2;

/// D3D12_RESOURCE_STATE_UNORDERED_ACCESS
const UNORDERED_ACCESS: u32 = 0x8;

/// Whether `res` is a buffer (null / unknown: taken as one – its states are left alone).
/// Hits `barrier_groups::BARRIER_TLS_CACHE` + `DESC_CACHE` for adopted resources so repeat
/// barriers avoid COM `ID3D12Resource::GetDesc()`.
unsafe fn is_buffer(res: usize) -> bool {
    if res == 0 {
        return true;
    }
    super::super::barrier_groups::resolve_is_buffer(
        res,
        || real::is_adopted_known_readable(res as *mut c_void),
        || {
            if !crate::gpu::shader::readable(res, 8) {
                return None;
            }
            let r = res as *mut c_void;
            Some(ID3D12Resource::from_raw_borrowed(&r)?.GetDesc())
        },
    )
    .unwrap_or(true)
}

/// DMA list #9 Close: as on the PC; a failure is logged (the title stops on it)
pub(in crate::hle::d3d12x) unsafe extern "system" fn dma_close_x(this: *mut c_void) -> i32 {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailListLifecycle);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListLifecycle);
    super::super::submit_markers::end_list(this);
    let ext = *(this as *const usize);
    let hr = pc::<unsafe extern "system" fn(*mut c_void) -> i32>(this, 9)(this);
    real::preserve_vtable(this, ext);
    if hr >= 0 {
        clear_pending_direct_console_buf_write(this);
    }
    if hr >= 0
        && !super::super::title_textures::is_own_work()
        && !super::super::present::presenting()
        && super::super::title_list::wrapper_of(this).is_none()
        && !super::super::console_list::is_backing(this)
    {
        super::super::title_textures::note_list_closed(this as usize);
    }
    if hr < 0 {
        let ty = pc::<unsafe extern "system" fn(*mut c_void) -> i32>(this, PC_GET_TYPE)(this);
        note_close_failure_detail("dma_list", this as usize, ty, hr);
        crate::xlog_warn!("D3D12.X: DMA list Close → {:#x} (PC list type {ty})", hr as u32);
    }
    hr
}

/// a copy location with the offset of a buffer placed below its console address added
unsafe fn pc_location(l: *const D3D12_TEXTURE_COPY_LOCATION) -> Option<D3D12_TEXTURE_COPY_LOCATION> {
    let mut l = std::ptr::read(l.as_ref()?);
    if l.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
        l.Anonymous.PlacedFootprint.Offset += real::buffer_delta(transmute_copy::<_, usize>(&l.pResource));
    }
    Some(l)
}

/// CopyBufferRegion(dst, dst offset, src, src offset, bytes) (PC #15; DMA list #11)
/// `UCL_TRACE_FRAME`: a GPU copy into title memory that a texture kept in step lies in (the
/// texture does not see GPU writes)
pub(super) fn note_gpu_write(what: &str, va: usize, n: u64) {
    if !super::super::present::trace_frame() {
        return;
    }
    let hit = super::super::title_textures::overlapping(va, n as usize);
    if hit.is_empty() {
        return;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    let k = N.fetch_add(1, Ordering::Relaxed);
    if k < 16 || k.is_power_of_two() {
        crate::xlog_info!("frame trace: {what} #{k} writes {n:#x} bytes at {va:#x} – into title textures {hit:x?}");
    }
}

pub(in crate::hle::d3d12x) unsafe extern "system" fn copy_buffer_region_x(this: *mut c_void, dst: usize, dst_off: u64, src: usize, src_off: u64, n: u64) {
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::Copy);
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailCopy);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListCopy);
    let _c = super::super::capture::op(this, || {
        use super::super::capture as c;
        Some(c::Op::Copy { kind: "buffer_region", dst: c::buffer(dst, dst_off), src: c::buffer(src, src_off), at: [0; 3], bx: None, bytes: Some(n), refused: false })
    });
    copy_buffer_region_inner(this, dst, dst_off, src, src_off, n)
}

unsafe fn copy_buffer_region_inner(this: *mut c_void, dst: usize, dst_off: u64, src: usize, src_off: u64, n: u64) {
    if super::super::present::trace_frame() || super::super::memory_report::tile_telemetry_enabled() {
        if let Some(a) = real::title_address(dst) {
            let va = a.saturating_add(dst_off as usize);
            if super::super::present::trace_frame() {
                note_gpu_write("CopyBufferRegion", va, n);
            }
            super::super::sparse::note_tile_write_range(va, usize::try_from(n).unwrap_or(usize::MAX));
        }
    }
    note_copy_into(this as usize, dst, dst_off, n);
    super::note_list_named_many_use(this as usize, &[dst, src], super::super::late_release::list_use::COPY);
    super::super::unbound_write_check::note_copy_dst(this, dst, dst_off, n, super::super::unbound_write_check::Kind::CopyBuffer);
    if super::super::title_textures::hot_looks_enabled() {
        if let Some((base, size)) = real::console_buffer(src) {
            let off = usize::try_from(src_off).unwrap_or(usize::MAX).min(size);
            let len = usize::try_from(n).unwrap_or(usize::MAX).min(size.saturating_sub(off));
            record_sparse_read(this, base.saturating_add(off), len);
        }
    }
    note_pending_direct_console_buf_write(this, dst);
    super::super::sparse::note_buffer_use(this as usize, src);
    super::super::bind::mark_uav_dirty(this);
    pc::<unsafe extern "system" fn(*mut c_void, usize, u64, usize, u64, u64)>(this, PC_COPY_BUFFER_REGION)(this, dst, dst_off + real::buffer_delta(dst), src, src_off + real::buffer_delta(src), n)
}

/// `UCL_TRACE_FRAME` with a watched target (`present::watch_rt`): copies out of it – that
/// object, or another at its title address (the first 16)
unsafe fn trace_watched_copy(what: &str, dst: usize, src: usize) {
    let Some(w) = super::super::present::watched_rt() else { return };
    let addr = |r: usize| real::title_address(r).or_else(|| super::super::title_textures::address(r));
    if !super::super::present::is_watched(src) && (addr(src).is_none() || addr(src) != addr(w)) {
        return;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) >= 16 {
        return;
    }
    if !super::super::present::is_presented(dst) {
        super::super::present::follow(dst);
    }
    let d = |r: usize| ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map(|x| { let d = x.GetDesc(); (d.Dimension.0, d.Width, d.Height, d.Format.0, d.Flags.0) });
    crate::xlog_info!(
        "frame trace: {what} out of a watched target {src:#x} {:?} into {dst:#x} {:?}{}",
        d(src),
        d(dst),
        if super::super::present::is_presented(dst) { " (presented)" } else { "" }
    );
}

/// One buffer copy between a title buffer and the copy scratch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RowCopy {
    pub(super) buffer: u64,
    pub(super) scratch: u64,
    pub(super) bytes: u64,
}

/// Which side of a CopyTextureRegion is the placed footprint, with what the plan needs to know.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum FootprintSide {
    /// buffer -> texture: the rows (in blocks) and slices the source box covers, read up to the
    /// end of the buffer (`buffer_bytes`)
    Source { buffer_bytes: u64, rows: std::ops::Range<u32>, slices: std::ops::Range<u32> },
    /// texture -> buffer: only the bytes the copy writes go back, so the bytes between rows and
    /// outside the box stay as they are. Rows and slices in blocks, bytes within a row.
    Destination { rows: std::ops::Range<u32>, slices: std::ops::Range<u32>, bytes: std::ops::Range<u64> },
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum FootprintPlan {
    /// PC D3D12 takes the footprint as it is
    PassThrough,
    /// copy through a scratch buffer at offset 0 with `row_pitch` (a multiple of 256)
    ViaScratch { row_pitch: u32, scratch_bytes: u64, copies: Vec<RowCopy> },
}

/// rows of blocks of a DXGI format (block-compressed formats: 4 texels high)
fn block_height(format: u32) -> u32 {
    match format {
        70..=84 | 94..=99 => 4,
        _ => 1,
    }
}

/// How to issue a CopyTextureRegion whose placed footprint is at `offset` with `row_pitch`.
/// PC D3D12 requires `Offset` % 512 (D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT) and `RowPitch` %
/// 256 (D3D12_TEXTURE_DATA_PITCH_ALIGNMENT), in both directions; console footprints may be packed
/// tighter. With `OPTIONS13.UnrestrictedBufferTextureCopyPitchSupported`, both only need to be
/// multiples of the format's unit (texel or block) size: `unrestricted_unit` is that size when the
/// device reports it. Rows are rows of blocks; `height` is in texels.
pub(super) fn footprint_plan(offset: u64, row_pitch: u32, format: u32, height: u32, depth: u32, unrestricted_unit: Option<u64>, side: &FootprintSide) -> FootprintPlan {
    let align = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as u64;
    if offset.is_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64) && (row_pitch as u64).is_multiple_of(align) {
        return FootprintPlan::PassThrough;
    }
    if unrestricted_unit.is_some_and(|u| u > 0 && offset.is_multiple_of(u) && (row_pitch as u64).is_multiple_of(u)) {
        return FootprintPlan::PassThrough;
    }
    if row_pitch == 0 || height == 0 || depth == 0 {
        return FootprintPlan::PassThrough;
    }
    let (p, q) = (row_pitch as u64, (row_pitch as u64).next_multiple_of(align));
    let rows = height.div_ceil(block_height(format)) as u64;
    let scratch_bytes = rows * depth as u64 * q;
    let mut copies = Vec::new();
    match side {
        FootprintSide::Source { buffer_bytes, rows: ys, slices: zs } => {
            let (ys, zs) = (ys.start..ys.end.min(rows as u32), zs.start..zs.end.min(depth));
            if ys.is_empty() || zs.is_empty() {
                return FootprintPlan::ViaScratch { row_pitch: q as u32, scratch_bytes, copies };
            }
            if p == q {
                // only the offset is off: from the box's first row to its last in one copy
                let (r0, r1) = (zs.start as u64 * rows + ys.start as u64, (zs.end - 1) as u64 * rows + ys.end as u64);
                let at = offset + r0 * p;
                let span = ((r1 - r0) * p).min(buffer_bytes.saturating_sub(at));
                if span > 0 {
                    copies.push(RowCopy { buffer: at, scratch: r0 * q, bytes: span });
                }
            } else {
                'rows: for z in zs {
                    for y in ys.clone() {
                        let r = z as u64 * rows + y as u64;
                        let at = offset + r * p;
                        let bytes = p.min(buffer_bytes.saturating_sub(at));
                        if bytes == 0 {
                            break 'rows;
                        }
                        copies.push(RowCopy { buffer: at, scratch: r * q, bytes });
                    }
                }
            }
        }
        FootprintSide::Destination { rows: ys, slices: zs, bytes: xs } => {
            let n = xs.end.saturating_sub(xs.start).min(p.saturating_sub(xs.start));
            if n > 0 {
                for z in zs.clone() {
                    for y in ys.clone() {
                        let r = z as u64 * rows + y as u64;
                        copies.push(RowCopy { buffer: offset + r * p + xs.start, scratch: r * q + xs.start, bytes: n });
                    }
                }
            }
        }
    }
    FootprintPlan::ViaScratch { row_pitch: q as u32, scratch_bytes, copies }
}

/// `OPTIONS13.UnrestrictedBufferTextureCopyPitchSupported`, probed once (-1: not yet; a failed
/// query counts as unsupported)
static UNRESTRICTED_COPY_PITCH: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

unsafe fn unrestricted_copy_pitch(dev: &ID3D12Device) -> bool {
    match UNRESTRICTED_COPY_PITCH.load(Ordering::Acquire) {
        -1 => {}
        v => return v == 1,
    }
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS13::default();
    let yes = dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS13, &mut o as *mut _ as *mut c_void, std::mem::size_of_val(&o) as u32).is_ok() && o.UnrestrictedBufferTextureCopyPitchSupported.as_bool();
    UNRESTRICTED_COPY_PITCH.store(yes as i8, Ordering::Release);
    crate::xlog_info!("D3D12.X: unrestricted buffer-texture copy pitch (OPTIONS13): {yes}");
    yes
}

/// A CopyTextureRegion with a placed footprint PC D3D12 does not take, through an aligned copy
/// scratch of the list. `false`: not such a copy, or no scratch (the call goes as it is).
pub(in crate::hle::d3d12x) unsafe fn copy_texture_region_realigned(this: *mut c_void, d: &D3D12_TEXTURE_COPY_LOCATION, x: u32, y: u32, z: u32, s: &D3D12_TEXTURE_COPY_LOCATION, bx: *const D3D12_BOX) -> bool {
    let placed = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    let to_texture = s.Type == placed;
    if to_texture == (d.Type == placed) {
        return false;
    }
    let loc = if to_texture { s } else { d };
    let f = loc.Anonymous.PlacedFootprint;
    let fp = f.Footprint;
    if f.Offset.is_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64) && fp.RowPitch.is_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) {
        return false;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    const W: &str = "CopyTextureRegion through an aligned scratch";
    let Some(buffer) = loc.pResource.as_ref() else { return false };
    let buf = buffer.as_raw() as usize;
    let Some(dev) = device_of(this) else { return false };
    let bw = block_height(fp.Format.0 as u32);
    // the texture side's subresource as the PC lays it out, and its bytes per block
    let tex_loc = if to_texture { d } else { s };
    let unit = || {
        let tex = tex_loc.pResource.as_ref()?;
        let (mut rows, mut row_size) = (0u32, 0u64);
        let mut sub = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        dev.GetCopyableFootprints(&tex.GetDesc(), tex_loc.Anonymous.SubresourceIndex, 1, 0, Some(&mut sub), Some(&mut rows), Some(&mut row_size), None);
        Some((row_size / sub.Footprint.Width.div_ceil(bw).max(1) as u64, sub.Footprint))
    };
    let unrestricted = if unrestricted_copy_pitch(&dev) { unit().map(|(u, _)| u) } else { None };
    let side = if to_texture {
        let (rows, slices) = match bx.as_ref() {
            Some(b) => (b.top / bw..b.bottom.div_ceil(bw), b.front..b.back),
            None => (0..fp.Height.div_ceil(bw), 0..fp.Depth),
        };
        FootprintSide::Source { buffer_bytes: buffer.GetDesc().Width, rows, slices }
    } else {
        let Some((per_block, sub)) = unit() else { return false };
        // the extent written into the footprint: the box, or the whole subresource
        let (w, h, dz) = match bx.as_ref() {
            Some(b) => (b.right.saturating_sub(b.left), b.bottom.saturating_sub(b.top), b.back.saturating_sub(b.front)),
            None => (sub.Width, sub.Height, sub.Depth),
        };
        let bx0 = (x / bw) as u64 * per_block;
        FootprintSide::Destination {
            rows: y / bw..(y + h).div_ceil(bw),
            slices: z..z + dz,
            bytes: bx0..bx0 + w.div_ceil(bw) as u64 * per_block,
        }
    };
    let FootprintPlan::ViaScratch { row_pitch, scratch_bytes, copies } = footprint_plan(f.Offset, fp.RowPitch, fp.Format.0 as u32, fp.Height, fp.Depth, unrestricted, &side) else {
        return false;
    };
    // a scratch already used in this recording keeps its size: too small -> the call as it is
    let Some((t, _)) = copy_scratch(this, scratch_bytes).filter(|&(_, c)| c >= scratch_bytes) else {
        warn(&N, W, format_args!("no scratch of {scratch_bytes:#x} bytes for a footprint at {:#x} with row pitch {}", f.Offset, fp.RowPitch));
        return false;
    };
    let mut scratch: D3D12_TEXTURE_COPY_LOCATION = std::ptr::read(loc);
    std::ptr::write(&mut scratch.pResource as *mut _ as *mut usize, t);
    scratch.Anonymous.PlacedFootprint.Offset = 0;
    scratch.Anonymous.PlacedFootprint.Footprint.RowPitch = row_pitch;
    let copy = |dl: &D3D12_TEXTURE_COPY_LOCATION, sl: &D3D12_TEXTURE_COPY_LOCATION| {
        if super::super::vram::check_deferred_placeholder_enabled() {
            let ltype = list_type(this).0;
            super::super::vram::check_pc_resource_not_placeholder("list_x::copy_texture_region_realigned", ltype, "dst", transmute_copy(&dl.pResource));
            super::super::vram::check_pc_resource_not_placeholder("list_x::copy_texture_region_realigned", ltype, "src", transmute_copy(&sl.pResource));
        }
        pc::<unsafe extern "system" fn(*mut c_void, *const D3D12_TEXTURE_COPY_LOCATION, u32, u32, u32, *const D3D12_TEXTURE_COPY_LOCATION, *const D3D12_BOX)>(this, PC_COPY_TEXTURE_REGION)(this, dl, x, y, z, sl, bx)
    };
    if to_texture {
        as_copy_dest(this, t, || copies.iter().for_each(|c| copy_buffer_region(this, t, c.scratch, buf, c.buffer, c.bytes)));
        transition(this, t, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
        copy(d, &scratch);
    } else {
        as_copy_dest(this, t, || copy(&scratch, s));
        transition(this, t, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
        copies.iter().for_each(|c| copy_buffer_region(this, buf, c.buffer, t, c.scratch, c.bytes));
    }
    transition(this, t, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    std::mem::forget(scratch); // borrowed resource pointers
    static DONE: AtomicU64 = AtomicU64::new(0);
    let k = DONE.fetch_add(1, Ordering::Relaxed) + 1;
    if k.is_power_of_two() {
        crate::xlog_info!("D3D12.X: {W}: {k} copies (last: offset {:#x}, row pitch {} -> {row_pitch}, {} buffer copies)", f.Offset, fp.RowPitch, copies.len());
    }
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SelfSubresourceCopy {
    /// Different resource, different subresource, null resource, or placed footprint.
    No,
    /// Exact identity copy (same resource, same subresource, and destination origin
    /// matches source origin: `(x, y, z) == (0, 0, 0)` when `bx` is null, or
    /// `(x, y, z) == (bx.left, bx.top, bx.front)` when `bx` is non-null).
    IdentityNoop,
    /// Same resource and same subresource, but shifted origin (`(x, y, z) != src origin`).
    /// Real work on console — must NOT be silently dropped.
    Shifted,
}

pub(super) static SELF_COPY_NOOP: AtomicU64 = AtomicU64::new(0);
pub(super) static SELF_COPY_SHIFTED: AtomicU64 = AtomicU64::new(0);
static DEFERRED_COPY_SKIPPED: AtomicU64 = AtomicU64::new(0);
static DEFERRED_BARRIER_SKIPPED: AtomicU64 = AtomicU64::new(0);

pub(in crate::hle::d3d12x) fn deferred_skip_counts() -> (u64, u64) {
    (
        DEFERRED_COPY_SKIPPED.load(Ordering::Relaxed),
        DEFERRED_BARRIER_SKIPPED.load(Ordering::Relaxed),
    )
}

fn note_deferred_copy_skipped(op: &'static str, dst: usize, src: usize, failed: &'static str) {
    let n = DEFERRED_COPY_SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 {
        crate::xlog_warn!(
            "D3D12.X: {op} skipped (#{n}): failed to materialize deferred {failed} (dst={dst:#x}, src={src:#x})"
        );
    }
}

fn note_deferred_barrier_skipped(kind: &'static str, res: usize) {
    let n = DEFERRED_BARRIER_SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 {
        crate::xlog_warn!(
            "D3D12.X: resource_barrier_x {kind} skipped (#{n}): failed to materialize deferred {res:#x}"
        );
    }
}

pub(super) unsafe fn classify_self_subresource_copy(
    dst: &D3D12_TEXTURE_COPY_LOCATION,
    x: u32,
    y: u32,
    z: u32,
    src: &D3D12_TEXTURE_COPY_LOCATION,
    bx: Option<&D3D12_BOX>,
) -> SelfSubresourceCopy {
    if dst.Type != D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX
        || src.Type != D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX
    {
        return SelfSubresourceCopy::No;
    }
    let dst_res: usize = transmute_copy(&dst.pResource);
    let src_res: usize = transmute_copy(&src.pResource);
    if dst_res == 0 || dst_res != src_res || dst.Anonymous.SubresourceIndex != src.Anonymous.SubresourceIndex {
        return SelfSubresourceCopy::No;
    }
    let src_origin = match bx {
        None => (0, 0, 0),
        Some(b) => (b.left, b.top, b.front),
    };
    if (x, y, z) == src_origin {
        SelfSubresourceCopy::IdentityNoop
    } else {
        SelfSubresourceCopy::Shifted
    }
}

fn note_self_subresource_copy(
    kind: SelfSubresourceCopy,
    sub: u32,
    x: u32,
    y: u32,
    z: u32,
    bx: Option<&D3D12_BOX>,
) {
    match kind {
        SelfSubresourceCopy::IdentityNoop => {
            if SELF_COPY_NOOP.fetch_add(1, Ordering::Relaxed) == 0 {
                crate::xlog_info!(
                    "D3D12.X: CopyTextureRegion identity self-subresource copy skipped (sub {sub}, at=({x},{y},{z}))"
                );
            }
        }
        SelfSubresourceCopy::Shifted => {
            if SELF_COPY_SHIFTED.fetch_add(1, Ordering::Relaxed) == 0 {
                let (sx, sy, sz) = bx.map_or((0, 0, 0), |b| (b.left, b.top, b.front));
                crate::xlog_warn!(
                    "D3D12.X: CopyTextureRegion same-subresource shifted copy (sub {sub}, dst=({x},{y},{z}), src_origin=({sx},{sy},{sz})) — forwarding"
                );
            }
        }
        SelfSubresourceCopy::No => {}
    }
}

/// Whether `ClearDepthStencilView` specifies at least one D3D12 clear flag (depth=1 or stencil=2).
pub(super) const fn has_dsv_clear_flags(flags: u32) -> bool {
    flags & ((D3D12_CLEAR_FLAG_DEPTH.0 | D3D12_CLEAR_FLAG_STENCIL.0) as u32) != 0
}

/// CopyTextureRegion(dst, x, y, z, src, box) (PC #16; DMA list #12)
pub(in crate::hle::d3d12x) unsafe extern "system" fn copy_texture_region_x(this: *mut c_void, dst: *const D3D12_TEXTURE_COPY_LOCATION, x: u32, y: u32, z: u32, src: *const D3D12_TEXTURE_COPY_LOCATION, bx: *const D3D12_BOX) {
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::Copy);
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailCopy);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListCopy);
    let bx_ref = bx.as_ref();
    let (self_copy, self_sub) = match (dst.as_ref(), src.as_ref()) {
        (Some(d), Some(s)) => {
            let kind = classify_self_subresource_copy(d, x, y, z, s, bx_ref);
            let sub = if kind != SelfSubresourceCopy::No { d.Anonymous.SubresourceIndex } else { 0 };
            (kind, sub)
        }
        _ => (SelfSubresourceCopy::No, 0),
    };
    let is_identity_noop = self_copy == SelfSubresourceCopy::IdentityNoop;
    let capture = super::super::capture::op(this, || {
        use super::super::capture as c;
        let b = bx_ref.map(|b| [b.left, b.top, b.front, b.right, b.bottom, b.back]);
        Some(c::Op::Copy { kind: "texture_region", dst: c::location(dst), src: c::location(src), at: [x, y, z], bx: b, bytes: None, refused: dst.is_null() || src.is_null() || is_identity_noop })
    });
    if self_copy != SelfSubresourceCopy::No {
        note_self_subresource_copy(self_copy, self_sub, x, y, z, bx_ref);
        if is_identity_noop {
            return;
        }
    }
    if let Some(d) = dst.as_ref() {
        let r: usize = transmute_copy(&d.pResource);
        super::super::present::note_use(r, super::super::present::USE_COPY);
        let rc = super::super::barrier_groups::cached_castable_barrier_info(r).canonical_or(r);
        super::record_target_use_with_kind(this as usize, rc, super::super::late_release::list_use::COPY);
        super::super::placements::note_use(rc);
        if d.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
            let f = &d.Anonymous.PlacedFootprint;
            let n = f.Footprint.RowPitch as u64 * f.Footprint.Height.max(1) as u64 * f.Footprint.Depth.max(1) as u64;
            super::super::unbound_write_check::note_copy_dst(this, r, f.Offset, n, super::super::unbound_write_check::Kind::CopyTexFootprint);
        } else if super::super::unbound_write_check::on() {
            let sub_idx = d.Anonymous.SubresourceIndex;
            // Limit: for `sub_idx > 0`, `note_copy_tex_sub` still checks `[tex_base, tex_base + extent)`
            // anchored at the texture's base VA (right subresource byte length, base-anchored start).
            let extent = {
                let mut fp_bytes: Option<u64> = None;
                let rp = r as *mut c_void;
                if let Some(res) = ID3D12Resource::from_raw_borrowed(&rp) {
                    let mut dev: Option<ID3D12Device> = None;
                    if res.GetDevice(&mut dev).is_ok() {
                        if let Some(dev) = dev {
                            let desc = res.GetDesc();
                            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                            let mut total = 0u64;
                            dev.GetCopyableFootprints(&desc, sub_idx, 1, 0, Some(&mut fp), None, None, Some(&mut total));
                            if total > 0 {
                                fp_bytes = Some(total);
                            }
                        }
                    }
                }
                fp_bytes.or_else(|| super::super::title_textures::source_range(r).map(|(_, sz)| sz as u64))
            };
            super::super::unbound_write_check::note_copy_tex_sub(this, r, sub_idx, extent);
        }
        if super::super::memory_report::tile_telemetry_enabled() {
            super::super::vram::note_touch(r, super::super::vram::TOUCH_COPY | super::super::vram::TOUCH_WRITE);
            if d.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
                let f = &d.Anonymous.PlacedFootprint;
                let n = f.Footprint.RowPitch as u64 * f.Footprint.Height.max(1) as u64 * f.Footprint.Depth.max(1) as u64;
                if let Some(a) = real::title_address(r) {
                    super::super::sparse::note_tile_write_range(a.saturating_add(f.Offset as usize), usize::try_from(n).unwrap_or(usize::MAX));
                }
            } else if let Some((p, bytes)) = super::super::vram::target_va_bytes(r) {
                super::super::sparse::note_tile_write_range(p, bytes);
            }
        }
        if let Some(s) = src.as_ref() {
            let sr: usize = transmute_copy(&s.pResource);
            let sc = super::super::barrier_groups::cached_castable_barrier_info(sr).canonical_or(sr);
            super::record_target_use_with_kind(this as usize, sc, super::super::late_release::list_use::COPY);
            super::super::placements::note_use(sc);
            if super::super::memory_report::tile_telemetry_enabled() {
                super::super::vram::note_touch(sr, super::super::vram::TOUCH_COPY);
            }
        }
        super::super::lut3d::wrote(r, true, || {
            let from = src.as_ref().map_or("nothing".to_string(), |sl| {
                let sr: usize = transmute_copy(&sl.pResource);
                if sl.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
                    let f = sl.Anonymous.PlacedFootprint;
                    format!("buffer {sr:#x} (title address {:?}) at {:#x}, footprint format {} {}x{}x{} row pitch {}", real::title_address(sr).map(|a| format!("{a:#x}")), f.Offset, f.Footprint.Format.0, f.Footprint.Width, f.Footprint.Height, f.Footprint.Depth, f.Footprint.RowPitch)
                } else {
                    format!("subresource {} of {sr:#x}", sl.Anonymous.SubresourceIndex)
                }
            });
            let b = bx.as_ref().map(|b| (b.left, b.top, b.front, b.right, b.bottom, b.back));
            format!("CopyTextureRegion into subresource {} at ({x}, {y}, {z}) from {from}, box {b:?}", d.Anonymous.SubresourceIndex)
        });
        if super::super::present::trace_frame() {
            if let Some(va) = super::super::title_textures::address(r) {
                static N: AtomicU64 = AtomicU64::new(0);
                let k = N.fetch_add(1, Ordering::Relaxed);
                if k < 8 || k.is_power_of_two() {
                    // the source: a buffer footprint – where its bytes are for the CPU, and whether
                    // there is anything there
                    let src_info = src.as_ref().map(|sl| {
                        let sr: usize = transmute_copy(&sl.pResource);
                        let rr = sr as *mut c_void;
                        let heap = ID3D12Resource::from_raw_borrowed(&rr).and_then(|x| {
                            let mut hp = D3D12_HEAP_PROPERTIES::default();
                            let mut hf = D3D12_HEAP_FLAGS::default();
                            x.GetHeapProperties(Some(&mut hp), Some(&mut hf)).ok().map(|_| hp.Type.0)
                        });
                        let (ty, fp) = (sl.Type.0, if sl.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT { Some(sl.Anonymous.PlacedFootprint) } else { None });
                        let cpu = real::title_address(sr);
                        let nonzero = match (cpu, fp) {
                            (Some(a), Some(f)) => {
                                let at = a + f.Offset as usize;
                                let n = (f.Footprint.RowPitch as usize * 4).min(4096);
                                if crate::gpu::shader::readable(at, n) { Some(std::slice::from_raw_parts(at as *const u8, n).iter().filter(|&&b| b != 0).count()) } else { None }
                            }
                            _ => None,
                        };
                        format!("src {sr:#x} type {ty} heap {heap:?} title address {:?} delta {:#x} footprint {:?} nonzero in the first rows {nonzero:?}", cpu.map(|a| format!("{a:#x}")), real::buffer_delta(sr), fp.map(|f| (f.Offset, f.Footprint.Format.0, f.Footprint.Width, f.Footprint.Height, f.Footprint.RowPitch)))
                    });
                    crate::xlog_info!("frame trace: CopyTextureRegion #{k} into title texture {r:#x} (at {va:#x}), subresource {}; {src_info:?}", d.Anonymous.SubresourceIndex);
                }
            }
        }
    }
    if super::super::present::trace_frame() {
        if let (Some(d), Some(sl)) = (dst.as_ref(), src.as_ref()) {
            trace_watched_copy("CopyTextureRegion", transmute_copy(&d.pResource), transmute_copy(&sl.pResource));
            // footprints the PC's copy rules do not allow (row pitch: 256 bytes, offset: 512)
            if sl.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
                let f = sl.Anonymous.PlacedFootprint;
                if f.Footprint.RowPitch % 256 != 0 || f.Offset % 512 != 0 {
                    // each (format, pitch alignment, offset alignment) once
                    static SEEN: Mutex<Vec<(i32, u32, u64)>> = Mutex::new(Vec::new());
                    let key = (f.Footprint.Format.0, f.Footprint.RowPitch % 256, f.Offset % 512);
                    let new = {
                        let mut g = SEEN.lock().unwrap();
                        let n = !g.contains(&key) && g.len() < 24;
                        if n {
                            g.push(key);
                        }
                        n
                    };
                    if new {
                        crate::xlog_info!(
                            "frame trace: CopyTextureRegion from a footprint the PC does not take: offset {:#x}, format {}, {}x{}x{}, row pitch {} (box {:?}, to ({x}, {y}, {z}))",
                            f.Offset,
                            f.Footprint.Format.0,
                            f.Footprint.Width,
                            f.Footprint.Height,
                            f.Footprint.Depth,
                            f.Footprint.RowPitch,
                            bx.as_ref().map(|b| (b.left, b.top, b.right, b.bottom))
                        );
                    }
                }
            }
        }
    }
    if let Some(l) = src.as_ref().filter(|l| l.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) {
        super::super::sparse::note_buffer_use(this as usize, transmute_copy(&l.pResource));
    }
    if super::super::title_textures::hot_looks_enabled() {
        if let Some(l) = src.as_ref().filter(|l| l.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) {
            let f = &l.Anonymous.PlacedFootprint;
            let src_raw: usize = transmute_copy(&l.pResource);
            if let Some((base, size)) = real::console_buffer(src_raw) {
                let n = (f.Footprint.RowPitch as u64)
                    .saturating_mul(f.Footprint.Height.max(1) as u64)
                    .saturating_mul(f.Footprint.Depth.max(1) as u64);
                let off = usize::try_from(f.Offset).unwrap_or(usize::MAX).min(size);
                let len = usize::try_from(n).unwrap_or(usize::MAX).min(size.saturating_sub(off));
                record_sparse_read(this, base.saturating_add(off), len);
            }
        }
    }
    let (Some(mut d), Some(mut s)) = (pc_location(dst), pc_location(src)) else { return };
    let orig_dst_res: usize = transmute_copy(&d.pResource);
    let orig_src_res: usize = transmute_copy(&s.pResource);
    let mut kept_dst: Option<ID3D12Resource> = None;
    let mut kept_src: Option<ID3D12Resource> = None;
    // Materialize `src` BEFORE `dst` (`rev#4200` §1d): if `src` fails, `dst` stays untouched on
    // its placeholder with zero uncleared tiles allocated.
    if s.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX {
        super::super::vram::note_copy_source_read(orig_src_res, Some(s.Anonymous.SubresourceIndex));
    }
    if super::super::vram::any_deferred()
        && s.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX
        && super::super::vram::is_deferred(orig_src_res)
    {
        let castable_primary_fmt = super::super::vram::castable_alias_primary_format(orig_src_res);
        let Some(real) = super::super::vram::materialize_deferred(orig_src_res, false, super::super::vram::MaterializeWhy::Copy) else {
            note_deferred_copy_skipped("CopyTextureRegion", orig_dst_res, orig_src_res, "src");
            capture.amend(|op| if let super::super::capture::Op::Copy { refused, .. } = op { *refused = true });
            std::mem::forget((d, s));
            return;
        };
        std::ptr::write(&mut s.pResource as *mut _ as *mut usize, real.as_raw() as usize);
        super::note_list_named_use(this as usize, real.as_raw() as usize, super::super::late_release::list_use::COPY);
        kept_src = Some(real);
        if let Some(pfmt) = castable_primary_fmt {
            if d.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
                d.Anonymous.PlacedFootprint.Footprint.Format = pfmt;
            }
        }
    }
    let dst_desc_for_copy = if d.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX {
        super::super::vram::deferred_desc(orig_dst_res).or_else(|| {
            let p = orig_dst_res as *mut c_void;
            ID3D12Resource::from_raw_borrowed(&p).map(|r| r.GetDesc())
        })
    } else {
        None
    };
    let partial_on_sub = dst_desc_for_copy.as_ref().map_or(true, |dd| {
        copy_texture_region_is_partial(dd, d.Anonymous.SubresourceIndex, x, y, z, &s, orig_src_res, bx_ref)
    });
    let dst_multi_sub = dst_desc_for_copy
        .as_ref()
        .is_some_and(|dd| super::super::vram::desc_subresource_count(dd) > 1);
    if super::super::vram::any_deferred()
        && d.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX
        && super::super::vram::is_deferred(orig_dst_res)
    {
        let castable_primary_fmt = super::super::vram::castable_alias_primary_format(orig_dst_res);
        let partial_for_stats = partial_on_sub || dst_multi_sub;
        let Some(real) = super::super::vram::materialize_deferred_gpu_write(orig_dst_res, partial_for_stats) else {
            note_deferred_copy_skipped("CopyTextureRegion", orig_dst_res, orig_src_res, "dst");
            capture.amend(|op| if let super::super::capture::Op::Copy { refused, .. } = op { *refused = true });
            drop((kept_dst, kept_src));
            std::mem::forget((d, s));
            return;
        };
        std::ptr::write(&mut d.pResource as *mut _ as *mut usize, real.as_raw() as usize);
        super::note_list_named_use(this as usize, real.as_raw() as usize, super::super::late_release::list_use::COPY);
        kept_dst = Some(real);
        if let Some(pfmt) = castable_primary_fmt {
            if s.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
                s.Anonymous.PlacedFootprint.Footprint.Format = pfmt;
            }
        }
    }
    if self_copy == SelfSubresourceCopy::No {
        let post = classify_self_subresource_copy(&d, x, y, z, &s, bx_ref);
        if post != SelfSubresourceCopy::No {
            note_self_subresource_copy(post, d.Anonymous.SubresourceIndex, x, y, z, bx_ref);
            if post == SelfSubresourceCopy::IdentityNoop {
                capture.amend(|op| if let super::super::capture::Op::Copy { refused, .. } = op { *refused = true });
                drop((kept_dst, kept_src));
                std::mem::forget((d, s)); // borrowed resource pointers
                return;
            }
        }
    }
    if let Some(l) = dst.as_ref().filter(|l| l.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) {
        // (the rows of the footprint: at most what the copy writes)
        let f = &l.Anonymous.PlacedFootprint;
        let n = f.Footprint.RowPitch as u64 * f.Footprint.Height.max(1) as u64 * f.Footprint.Depth.max(1) as u64;
        let dst_raw: usize = transmute_copy(&l.pResource);
        note_copy_into(this as usize, dst_raw, f.Offset, n);
        note_pending_direct_console_buf_write(this, dst_raw);
    }
    let sub = if d.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX {
        d.Anonymous.SubresourceIndex
    } else {
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES
    };
    let overwrites_whole = d.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX && !partial_on_sub;
    note_texture_write_with_whole(this as usize, orig_dst_res, sub, overwrites_whole);
    if super::super::vram::check_deferred_placeholder_enabled() {
        let ltype = list_type(this).0;
        super::super::vram::check_pc_resource_not_placeholder("list_x::copy_texture_region_x", ltype, "dst", transmute_copy(&d.pResource));
        super::super::vram::check_pc_resource_not_placeholder("list_x::copy_texture_region_x", ltype, "src", transmute_copy(&s.pResource));
    }
    super::super::bind::mark_uav_dirty(this);
    if copy_texture_region_realigned(this, &d, x, y, z, &s, bx) {
        drop((kept_dst, kept_src));
        std::mem::forget((d, s)); // borrowed resource pointers
        return;
    }
    pc::<unsafe extern "system" fn(*mut c_void, *const D3D12_TEXTURE_COPY_LOCATION, u32, u32, u32, *const D3D12_TEXTURE_COPY_LOCATION, *const D3D12_BOX)>(this, PC_COPY_TEXTURE_REGION)(this, &d, x, y, z, &s, bx);
    drop((kept_dst, kept_src));
    std::mem::forget((d, s)); // borrowed resource pointers
}

/// command list #83 CopyTextureRegionX(dst, x, y, z, src, box, flags): CopyTextureRegion with
/// console copy flags (the title's texture streaming calls it where the DMA list gets #12)
pub(in crate::hle::d3d12x) unsafe extern "system" fn copy_texture_region_flags_x(this: *mut c_void, dst: *const D3D12_TEXTURE_COPY_LOCATION, x: u32, y: u32, z: u32, src: *const D3D12_TEXTURE_COPY_LOCATION, bx: *const D3D12_BOX, _flags: u32) {
    copy_texture_region_x(this, dst, x, y, z, src, bx)
}

pub(super) const PC_CLEAR_DEPTH_STENCIL_VIEW: usize = 47;

/// command list #51 ClearDepthStencilView(dsv, flags, depth, stencil, rects, rect list) (PC #47)
pub(in crate::hle::d3d12x) unsafe extern "system" fn clear_depth_stencil_x(this: *mut c_void, dsv: usize, flags: u32, depth: f32, stencil: u8, n: u32, rects: *const windows::Win32::Foundation::RECT) {
    if !has_dsv_clear_flags(flags) {
        return;
    }
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::Clear);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListCopy);
    let _c = super::super::capture::op(this, || Some(super::super::capture::clear("dsv", dsv as u64, None, [depth.to_bits(), stencil as u32, 0, 0], flags, n)));
    if super::super::present::trace_frame() {
        static N: AtomicU64 = AtomicU64::new(0);
        static W: AtomicU64 = AtomicU64::new(0);
        let k = N.fetch_add(1, Ordering::Relaxed);
        let watched = WATCHED_DSVS.lock().unwrap().contains(&dsv);
        if k < 8 || k.is_power_of_two() || (watched && W.fetch_add(1, Ordering::Relaxed) < 12) {
            crate::xlog_info!(
                "frame trace: ClearDepthStencilView #{k} {dsv:#x}{}: flags {flags:#x} (1 depth, 2 stencil), depth {depth}, stencil {stencil}, {n} rects",
                if watched { " (bound by a draw reading a watched target)" } else { "" }
            );
        }
    }
    if flags & 1 != 0 && super::super::depth_uav::any_kept() {
        if let Some(id) = super::super::depth_uav::cell_id_of_dsv(dsv) {
            LISTS.with_if_present(this as usize, |s| {
                s.depth_in_step.retain(|&c| c != id);
            });
        }
    }
    super::super::bind::mark_rt_ds_dirty(this);
    super::super::target_uses::note_dsv_on(this, dsv, super::super::target_uses::By::Clear);
    pc::<unsafe extern "system" fn(*mut c_void, usize, u32, f32, u8, u32, *const windows::Win32::Foundation::RECT)>(this, PC_CLEAR_DEPTH_STENCIL_VIEW)(this, dsv, flags, depth, stencil, n, rects)
}

const PC_CLEAR_UAV_UINT: usize = 49;

const PC_CLEAR_UAV_FLOAT: usize = 50;

/// The handles a ClearUnorderedAccessView* of console code goes to the PC with.
#[derive(Debug, PartialEq)]
pub(super) enum UavClearHandles {
    /// both are console slots: their PC UAVs (GPU: in the heap lists bind; CPU: in the
    /// title's CPU-only heap)
    Console { gpu: u64, cpu: u64 },
    /// neither is a console slot: PC handles already
    Pc,
    /// one console slot and one not, or a slot with no shader-visible UAV
    Unusable,
}

pub(super) fn uav_clear_handles(gpu: Option<super::super::console_heap::Slot>, cpu: Option<super::super::console_heap::Slot>) -> UavClearHandles {
    match (gpu, cpu) {
        (None, None) => UavClearHandles::Pc,
        (Some(g), Some(c)) if !g.sampler && !c.sampler && g.pc_gpu_uav != 0 => UavClearHandles::Console { gpu: g.pc_gpu_uav, cpu: c.pc_uav },
        _ => UavClearHandles::Unusable,
    }
}

/// Outcome of resolving the resource for a `ClearUnorderedAccessView*` call.
pub(in crate::hle::d3d12x) enum UavClearTarget {
    /// Proceed with the PC clear on this resource (either the title's resource or a retained twin).
    Resource(usize),
    /// Bit-zero clear on an unbacked lazy reserved twin: elide the PC clear as a clean no-op.
    SkipZeroUnbacked,
    /// Cannot safely clear (unknown slot target or null/unbacked failure).
    NotDone,
}

/// The resource a ClearUnorderedAccessView* of `res` through the GPU slot `gpu` goes to the PC
/// with: `res`, or the twin of a depth buffer the slot's view names (`depth_uav`), retained on
/// `list` until reset and GPU completion. Elides bit-zero clears of unbacked lazy depth twins.
/// Also used for the clears of console-recorded lists.
pub(in crate::hle::d3d12x) fn uav_clear_target(
    list: usize,
    res: usize,
    gpu: Option<super::super::console_heap::Slot>,
    values: Option<[u32; 4]>,
    is_float: bool,
) -> UavClearTarget {
    real::trace_buffer_uav_clear(list, res, gpu, values, is_float);
    if !super::super::depth_uav::any() {
        return UavClearTarget::Resource(res);
    }
    let named = gpu.filter(|s| s.shared_srv != 0).map(|s| super::super::console_heap::names_of(&s).1);
    match super::super::depth_uav::clear_target_retained_with_values(res, named, values, is_float) {
        super::super::depth_uav::ClearRetained::AsIs => UavClearTarget::Resource(res),
        super::super::depth_uav::ClearRetained::Twin(twin) => {
            let raw = twin.as_raw() as usize;
            retain_depth_uav_resource(list, twin);
            UavClearTarget::Resource(raw)
        }
        super::super::depth_uav::ClearRetained::SkippedZeroUnbacked => UavClearTarget::SkipZeroUnbacked,
        super::super::depth_uav::ClearRetained::NotDone => UavClearTarget::NotDone,
    }
}

/// command list #53 / #54 ClearUnorderedAccessViewUint / Float(GPU handle, CPU handle,
/// resource, values[4], rects, rect list) (PC #49 / #50): console handles are addresses of
/// console heap slots (heap #9 / #10), not PC descriptors. A depth buffer whose UAV views are
/// views of its twin (`depth_uav`) is cleared through the twin the GPU slot's view names.
unsafe fn clear_uav(this: *mut c_void, slot: usize, gpu: u64, cpu: u64, res: usize, values: *const c_void, n: u32, rects: *const windows::Win32::Foundation::RECT) {
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::Clear);
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailCopy);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListCopy);
    let raw_values = values.cast::<[u32; 4]>().as_ref().copied();
    let is_float = slot == PC_CLEAR_UAV_FLOAT;
    let capture = super::super::capture::op(this, || {
        let v = raw_values.unwrap_or_default();
        Some(super::super::capture::clear(if slot == PC_CLEAR_UAV_UINT { "uav_uint" } else { "uav_float" }, gpu, Some(res), v, 0, n))
    });
    let refused = || capture.amend(|op| if let super::super::capture::Op::Clear { refused, .. } = op { *refused = true });
    let gpu_slot = super::super::console_heap::slot(gpu);
    let (gpu, cpu) = match uav_clear_handles(gpu_slot, super::super::console_heap::slot(cpu)) {
        UavClearHandles::Console { gpu, cpu } => (gpu, cpu),
        UavClearHandles::Pc => (gpu, cpu),
        UavClearHandles::Unusable => {
            static N: AtomicU64 = AtomicU64::new(0);
            if once(&N, 1) {
                crate::xlog_warn!("D3D12.X: ClearUnorderedAccessView with GPU handle {gpu:#x} / CPU handle {cpu:#x}: not both a console slot with a shader-visible UAV – not done");
            }
            return refused();
        }
    };
    let orig_res = super::super::barrier_groups::cached_castable_barrier_info(res).canonical_or(res);
    super::super::target_uses::note_on(this, orig_res, super::super::target_uses::By::Clear);
    let res = match uav_clear_target(this as usize, orig_res, gpu_slot, raw_values, is_float) {
        UavClearTarget::Resource(r) => r,
        UavClearTarget::SkipZeroUnbacked => return,
        UavClearTarget::NotDone => return refused(),
    };
    if res != orig_res {
        super::super::target_uses::note_on(this, res, super::super::target_uses::By::Clear);
    }
    super::super::unbound_write_check::note_res_dst(this, res, super::super::unbound_write_check::Kind::ClearUav);
    if super::super::memory_report::tile_telemetry_enabled() {
        super::super::vram::note_touch(res, super::super::vram::TOUCH_WRITE);
        if let Some((p, bytes)) = real::console_buffer(res).or_else(|| super::super::vram::target_va_bytes(res)) {
            super::super::sparse::note_tile_write_range(p, bytes);
        }
    }
    note_pending_direct_console_buf_write(this, res);
    super::super::bind::mark_uav_dirty(this);
    pc::<unsafe extern "system" fn(*mut c_void, u64, u64, usize, *const c_void, u32, *const windows::Win32::Foundation::RECT)>(this, slot)(this, gpu, cpu, res, values, n, rects)
}

pub(in crate::hle::d3d12x) unsafe extern "system" fn clear_uav_uint_x(this: *mut c_void, gpu: u64, cpu: u64, res: usize, values: *const u32, n: u32, rects: *const windows::Win32::Foundation::RECT) {
    clear_uav(this, PC_CLEAR_UAV_UINT, gpu, cpu, res, values as *const c_void, n, rects)
}

pub(in crate::hle::d3d12x) unsafe extern "system" fn clear_uav_float_x(this: *mut c_void, gpu: u64, cpu: u64, res: usize, values: *const f32, n: u32, rects: *const windows::Win32::Foundation::RECT) {
    clear_uav(this, PC_CLEAR_UAV_FLOAT, gpu, cpu, res, values as *const c_void, n, rects)
}

const PC_RESOLVE_SUBRESOURCE: usize = 19;

const PC_RESOLVE_SUBRESOURCE_REGION: usize = 64;

/// `UCL_TRACE_FRAME`: a resolve (first 12 and powers of two) – what goes where
unsafe fn trace_resolve(what: &str, dst: usize, src: usize, format: i32, extra: &str) {
    if !super::super::present::trace_frame() {
        return;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    let k = N.fetch_add(1, Ordering::Relaxed);
    if k >= 12 && !k.is_power_of_two() {
        return;
    }
    let desc = |r: usize| {
        let p = r as *mut c_void;
        ID3D12Resource::from_raw_borrowed(&p).map(|x| {
            let d = x.GetDesc();
            (d.Width, d.Height, d.Format.0, d.SampleDesc.Count)
        })
    };
    crate::xlog_info!(
        "frame trace: {what} #{k} {src:#x} {:?} → {dst:#x} {:?}{} format {format}{extra}",
        desc(src),
        desc(dst),
        if super::super::present::is_presented(dst) { " (presented)" } else { "" }
    );
}

#[inline]
fn format_block_dims(fmt: i32) -> (u64, u32) {
    match fmt {
        70..=84 | 94..=99 => (4, 4), // BC1..=BC7 block-compressed formats
        _ => (1, 1),
    }
}

/// True when a `CopyTextureRegion` into `dst_desc`/`dst_sub` does not overwrite the entire
/// destination subresource (offset non-zero, or effective copy box smaller than mip dimensions).
/// Converts block-compressed source dimensions into destination texel units.
/// Fails closed to `true` when source dimensions cannot be queried.
pub(in crate::hle::d3d12x) unsafe fn copy_texture_region_is_partial(
    dst_desc: &D3D12_RESOURCE_DESC,
    dst_sub: u32,
    x: u32,
    y: u32,
    z: u32,
    src: &D3D12_TEXTURE_COPY_LOCATION,
    orig_src_res: usize,
    bx: Option<&D3D12_BOX>,
) -> bool {
    if x != 0 || y != 0 || z != 0 {
        return true;
    }
    let mips = dst_desc.MipLevels.max(1) as u32;
    let mip = dst_sub % mips;
    let mip_w = (dst_desc.Width >> mip).max(1);
    let mip_h = (dst_desc.Height >> mip).max(1);
    let mip_d = if dst_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        ((dst_desc.DepthOrArraySize as u32) >> mip).max(1)
    } else {
        1
    };
    let (dst_bw, dst_bh) = format_block_dims(dst_desc.Format.0);
    let (copy_w, copy_h, copy_d) = if let Some(b) = bx {
        (
            b.right.saturating_sub(b.left) as u64,
            b.bottom.saturating_sub(b.top),
            b.back.saturating_sub(b.front),
        )
    } else if src.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
        let fp = src.Anonymous.PlacedFootprint.Footprint;
        let (src_bw, src_bh) = format_block_dims(fp.Format.0);
        let cw = (fp.Width as u64).div_ceil(src_bw).saturating_mul(dst_bw);
        let ch = fp.Height.div_ceil(src_bh).saturating_mul(dst_bh);
        (cw, ch, fp.Depth.max(1))
    } else {
        let src_desc = super::super::vram::deferred_desc(orig_src_res).or_else(|| {
            let p = orig_src_res as *mut c_void;
            ID3D12Resource::from_raw_borrowed(&p).map(|r| r.GetDesc())
        });
        let Some(sd) = src_desc else {
            return true;
        };
        let smip = src.Anonymous.SubresourceIndex % sd.MipLevels.max(1) as u32;
        let sw = (sd.Width >> smip).max(1);
        let sh = (sd.Height >> smip).max(1);
        let (src_bw, src_bh) = format_block_dims(sd.Format.0);
        let cw = sw.div_ceil(src_bw).saturating_mul(dst_bw);
        let ch = sh.div_ceil(src_bh).saturating_mul(dst_bh);
        let sd_depth = if sd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            ((sd.DepthOrArraySize as u32) >> smip).max(1)
        } else {
            1
        };
        (cw, ch, sd_depth)
    };
    !(copy_w >= mip_w && copy_h >= mip_h && copy_d >= mip_d)
}

/// command list #19 ResolveSubresource(dst, dst sub, src, src sub, format) (PC #19)
pub(in crate::hle::d3d12x) unsafe extern "system" fn resolve_subresource_x(this: *mut c_void, dst: usize, dst_sub: u32, src: usize, src_sub: u32, format: i32) {
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::Resolve);
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailCopy);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListCopy);
    let _c = super::super::capture::op(this, || {
        use super::super::capture as c;
        Some(c::Op::Resolve { dst: c::describe(dst), dst_sub, src: c::describe(src), src_sub, format, region: None })
    });
    super::super::present::note_use(dst, super::super::present::USE_COPY);
    trace_resolve("ResolveSubresource", dst, src, format, "");
    super::super::target_uses::note_on(this, dst, super::super::target_uses::By::Resolve);
    super::super::target_uses::note_on(this, src, super::super::target_uses::By::Resolve);
    super::super::unbound_write_check::note_res_dst(this, dst, super::super::unbound_write_check::Kind::Resolve);
    let mut kept_dst: Option<ID3D12Resource> = None;
    let mut kept_src: Option<ID3D12Resource> = None;
    super::super::vram::note_copy_source_read(src, Some(src_sub));
    let pc_src = if super::super::vram::is_deferred(src) {
        let Some(real) = super::super::vram::materialize_deferred(src, false, super::super::vram::MaterializeWhy::Copy) else {
            note_deferred_copy_skipped("ResolveSubresource", dst, src, "src");
            return;
        };
        let raw = real.as_raw() as usize;
        kept_src = Some(real);
        raw
    } else {
        src
    };
    let dst_multi_sub = super::super::vram::deferred_desc(dst)
        .is_some_and(|dd| super::super::vram::desc_subresource_count(&dd) > 1);
    let pc_dst = if super::super::vram::is_deferred(dst) {
        let Some(real) = super::super::vram::materialize_deferred_gpu_write(dst, dst_multi_sub) else {
            note_deferred_copy_skipped("ResolveSubresource", dst, src, "dst");
            return;
        };
        let raw = real.as_raw() as usize;
        kept_dst = Some(real);
        raw
    } else {
        dst
    };
    super::note_list_named_many_use(this as usize, &[dst, src, pc_dst, pc_src], super::super::late_release::list_use::COPY);
    note_texture_write_with_whole(this as usize, dst, dst_sub, true);
    if super::super::vram::check_deferred_placeholder_enabled() {
        let ltype = list_type(this).0;
        super::super::vram::check_pc_resource_not_placeholder("list_x::resolve_subresource_x", ltype, "dst", pc_dst);
        super::super::vram::check_pc_resource_not_placeholder("list_x::resolve_subresource_x", ltype, "src", pc_src);
    }
    super::super::bind::mark_rt_ds_dirty(this);
    pc::<unsafe extern "system" fn(*mut c_void, usize, u32, usize, u32, i32)>(this, PC_RESOLVE_SUBRESOURCE)(this, pc_dst, dst_sub, pc_src, src_sub, format);
    drop((kept_dst, kept_src));
}

/// command list #108 ResolveSubresourceRegion(dst, dst sub, x, y, src, src sub, rect, format,
/// mode) (PC #64)
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe extern "system" fn resolve_subresource_region_x(this: *mut c_void, dst: usize, dst_sub: u32, x: u32, y: u32, src: usize, src_sub: u32, rect: *const windows::Win32::Foundation::RECT, format: i32, mode: i32) {
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::Resolve);
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailCopy);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListCopy);
    let _c = super::super::capture::op(this, || {
        use super::super::capture as c;
        let r = rect.as_ref().map(|r| [r.left, r.top, r.right, r.bottom]);
        Some(c::Op::Resolve { dst: c::describe(dst), dst_sub, src: c::describe(src), src_sub, format, region: Some((x, y, r, mode)) })
    });
    super::super::present::note_use(dst, super::super::present::USE_COPY);
    if super::super::present::trace_frame() {
        trace_resolve("ResolveSubresourceRegion", dst, src, format, &format!(" mode {mode} at ({x}, {y}) rect {:?}", rect.as_ref().map(|r| (r.left, r.top, r.right, r.bottom))));
    }
    super::super::target_uses::note_on(this, dst, super::super::target_uses::By::Resolve);
    super::super::target_uses::note_on(this, src, super::super::target_uses::By::Resolve);
    super::super::unbound_write_check::note_res_dst(this, dst, super::super::unbound_write_check::Kind::Resolve);
    let mut kept_dst: Option<ID3D12Resource> = None;
    let mut kept_src: Option<ID3D12Resource> = None;
    super::super::vram::note_copy_source_read(src, Some(src_sub));
    let pc_src = if super::super::vram::is_deferred(src) {
        let Some(real) = super::super::vram::materialize_deferred(src, false, super::super::vram::MaterializeWhy::Copy) else {
            note_deferred_copy_skipped("ResolveSubresourceRegion", dst, src, "src");
            return;
        };
        let raw = real.as_raw() as usize;
        kept_src = Some(real);
        raw
    } else {
        src
    };
    let dst_desc = super::super::vram::deferred_desc(dst);
    let src_desc_for_resolve = super::super::vram::deferred_desc(src).or_else(|| {
        let p = src as *mut c_void;
        ID3D12Resource::from_raw_borrowed(&p).map(|r| r.GetDesc())
    });
    let partial_on_sub = if x != 0 || y != 0 {
        true
    } else if let Some(r) = rect.as_ref() {
        dst_desc.as_ref().map_or(true, |dd| {
            let mip = dst_sub % dd.MipLevels.max(1) as u32;
            let mip_w = (dd.Width >> mip).max(1);
            let mip_h = (dd.Height >> mip).max(1);
            let rw = r.right.saturating_sub(r.left).max(0) as u64;
            let rh = r.bottom.saturating_sub(r.top).max(0) as u32;
            !(rw >= mip_w && rh >= mip_h)
        })
    } else {
        // `rev#4207` #10: without a rect at (0, 0), still treat as partial if `src` mip is smaller than `dst` mip.
        match (dst_desc.as_ref(), src_desc_for_resolve.as_ref()) {
            (Some(dd), Some(sd)) => {
                let d_mip = dst_sub % dd.MipLevels.max(1) as u32;
                let s_mip = src_sub % sd.MipLevels.max(1) as u32;
                let dw = (dd.Width >> d_mip).max(1);
                let dh = (dd.Height >> d_mip).max(1);
                let sw = (sd.Width >> s_mip).max(1);
                let sh = (sd.Height >> s_mip).max(1);
                !(sw >= dw && sh >= dh)
            }
            _ => true,
        }
    };
    let dst_multi_sub = dst_desc
        .as_ref()
        .is_some_and(|dd| super::super::vram::desc_subresource_count(dd) > 1);
    let pc_dst = if super::super::vram::is_deferred(dst) {
        let Some(real) = super::super::vram::materialize_deferred_gpu_write(dst, partial_on_sub || dst_multi_sub) else {
            note_deferred_copy_skipped("ResolveSubresourceRegion", dst, src, "dst");
            return;
        };
        let raw = real.as_raw() as usize;
        kept_dst = Some(real);
        raw
    } else {
        dst
    };
    super::note_list_named_many_use(this as usize, &[dst, src, pc_dst, pc_src], super::super::late_release::list_use::COPY);
    note_texture_write_with_whole(this as usize, dst, dst_sub, !partial_on_sub);
    if super::super::vram::check_deferred_placeholder_enabled() {
        let ltype = list_type(this).0;
        super::super::vram::check_pc_resource_not_placeholder("list_x::resolve_subresource_region_x", ltype, "dst", pc_dst);
        super::super::vram::check_pc_resource_not_placeholder("list_x::resolve_subresource_region_x", ltype, "src", pc_src);
    }
    super::super::bind::mark_rt_ds_dirty(this);
    pc::<unsafe extern "system" fn(*mut c_void, usize, u32, u32, u32, usize, u32, *const windows::Win32::Foundation::RECT, i32, i32)>(this, PC_RESOLVE_SUBRESOURCE_REGION)(this, pc_dst, dst_sub, x, y, pc_src, src_sub, rect, format, mode);
    drop((kept_dst, kept_src));
}

/// CopyResource(dst, src) (PC #17; DMA list #13): buffers placed below their console address
/// are copied as their own bytes (the PC resources also hold what lies before them)
pub(in crate::hle::d3d12x) unsafe extern "system" fn copy_resource_x(this: *mut c_void, dst: usize, src: usize) {
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::Copy);
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailCopy);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListCopy);
    let self_copy = dst != 0 && dst == src;
    let _c = super::super::capture::op(this, || {
        use super::super::capture as c;
        Some(c::Op::Copy { kind: "resource", dst: c::buffer(dst, 0), src: c::buffer(src, 0), at: [0; 3], bx: None, bytes: None, refused: self_copy })
    });
    if self_copy {
        return;
    }
    super::super::present::note_use(dst, super::super::present::USE_COPY);
    let cd = super::super::barrier_groups::cached_castable_barrier_info(dst).canonical_or(dst);
    let cs = super::super::barrier_groups::cached_castable_barrier_info(src).canonical_or(src);
    super::record_target_uses_with_kind(this as usize, &[cd, cs], super::super::late_release::list_use::COPY);
    super::super::placements::note_use(cd);
    super::super::placements::note_use(cs);
    if super::super::memory_report::tile_telemetry_enabled() {
        super::super::vram::note_touch(dst, super::super::vram::TOUCH_COPY | super::super::vram::TOUCH_WRITE);
        super::super::vram::note_touch(src, super::super::vram::TOUCH_COPY);
        if let Some((p, bytes)) = real::console_buffer(dst).or_else(|| super::super::vram::target_va_bytes(dst)) {
            super::super::sparse::note_tile_write_range(p, bytes);
        }
    }
    super::super::lut3d::wrote(dst, true, || format!("CopyResource from {src:#x}"));
    if super::super::present::trace_frame() {
        trace_watched_copy("CopyResource", dst, src);
    }
    let (dd, sd) = (real::buffer_delta(dst), real::buffer_delta(src));
    if dd == 0 && sd == 0 {
        super::super::unbound_write_check::note_res_dst(this, dst, super::super::unbound_write_check::Kind::CopyResource);
        if super::super::title_textures::hot_looks_enabled() {
            if let Some((base, size)) = real::console_buffer(src) {
                record_sparse_read(this, base, size);
            }
        }
        let mut kept_dst: Option<ID3D12Resource> = None;
        let mut kept_src: Option<ID3D12Resource> = None;
        super::super::vram::note_copy_source_read(src, None);
        let pc_src = if super::super::vram::is_deferred(src) {
            let Some(real) = super::super::vram::materialize_deferred(src, false, super::super::vram::MaterializeWhy::Copy) else {
                note_deferred_copy_skipped("CopyResource", dst, src, "src");
                return;
            };
            let raw = real.as_raw() as usize;
            kept_src = Some(real);
            raw
        } else {
            src
        };
        let pc_dst = if super::super::vram::is_deferred(dst) {
            let Some(real) = super::super::vram::materialize_deferred_gpu_write(dst, false) else {
                note_deferred_copy_skipped("CopyResource", dst, src, "dst");
                return;
            };
            let raw = real.as_raw() as usize;
            kept_dst = Some(real);
            raw
        } else {
            dst
        };
        if pc_dst != 0 && pc_dst == pc_src {
            return;
        }
        note_copy_into(this as usize, dst, 0, u64::MAX);
        super::note_list_named_many_use(this as usize, &[dst, src, pc_dst, pc_src], super::super::late_release::list_use::COPY);
        note_texture_write_with_whole(this as usize, dst, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, true);
        note_pending_direct_console_buf_write(this, pc_dst);
        super::super::sparse::note_buffer_use(this as usize, pc_src);
        if super::super::vram::check_deferred_placeholder_enabled() {
            let ltype = list_type(this).0;
            super::super::vram::check_pc_resource_not_placeholder("list_x::copy_resource_x", ltype, "dst", pc_dst);
            super::super::vram::check_pc_resource_not_placeholder("list_x::copy_resource_x", ltype, "src", pc_src);
        }
        super::super::bind::mark_uav_dirty(this);
        pc::<unsafe extern "system" fn(*mut c_void, usize, usize)>(this, PC_COPY_RESOURCE)(this, pc_dst, pc_src);
        drop((kept_dst, kept_src));
        return;
    }
    let n = real::console_buffer(dst).or(real::console_buffer(src)).map_or(0, |b| b.1 as u64);
    copy_buffer_region_inner(this, dst, 0, src, 0, n);
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;
    use crate::hle::d3d12x::{barrier_stats, bind, vram};
    use std::sync::{Arc, Mutex};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

    #[test]
    fn widen_enhanced_slot146_after_reconcile_covers_copy_uav_and_force_full() {
        // 1. Narrow COPY-only barrier widened after castable UAV flush -> fails closed to SYNC_ALL / COMMON.
        let copy_gb = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COPY,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
        };
        let widened_copy = widen_enhanced_slot146_after_reconcile(copy_gb, false, true);
        assert!(enhanced_barriers::is_full_global_sync(&widened_copy));

        // 2. Narrow COMPUTE UAV -> COMPUTE UAV barrier widened after castable UAV->SRV flush ->
        //    widens to ALL_SHADING | CLEAR_UAV and adds SHADER_RESOURCE on both access sides.
        let cs_uav = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        };
        let widened_uav = widen_enhanced_slot146_after_reconcile(cs_uav, false, true);
        let req_sync = D3D12_BARRIER_SYNC_ALL_SHADING.0
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0;
        let req_access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
            | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0;
        assert_eq!(widened_uav.SyncBefore.0 & req_sync, req_sync);
        assert_eq!(widened_uav.SyncAfter.0 & req_sync, req_sync);
        assert_eq!(widened_uav.AccessBefore.0 & req_access, req_access);
        assert_eq!(widened_uav.AccessAfter.0 & req_access, req_access);

        // 3. `force_full_sync = true` (e.g., skipped castable transition to COPY_SOURCE/RT/COMMON
        //    or empty fail-closed batch) always escalates to full SYNC_ALL / ACCESS_COMMON.
        let forced = widen_enhanced_slot146_after_reconcile(cs_uav, true, true);
        assert!(enhanced_barriers::is_full_global_sync(&forced));
    }

    /// Regression test for the castable UAV flush gap:
    /// When `#146` plans a narrow enhanced global barrier (`COPY`-only or `COMPUTE UAV`-only)
    /// alongside a castable alias texture transition whose upfront `need_tex_uav_sync` is `false`
    /// (`LayoutBefore = UNDEFINED -> LayoutAfter = SHADER_RESOURCE`), and
    /// `reconcile_castable_transition_expanded_with_target` subsequently discovers the castable
    /// primary is in `UNORDERED_ACCESS` and sets `need_uav_flush = true`, the emitted
    /// `D3D12_GLOBAL_BARRIER` MUST be widened instead of silently dropping the UAV->SRV sync.
    #[test]
    fn castable_reconcile_uav_flush_widens_narrow_enhanced_slot146_global_barrier() {
        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no GPU for castable alias test");
            return;
        };

        #[repr(C)]
        struct FakeList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }

        unsafe extern "system" fn fake_reset(_: *mut c_void, _: usize, _: usize) -> i32 {
            0 // S_OK
        }

        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESET] = fake_reset as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);

        let mut list = FakeList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let list_ptr = (&mut list as *mut FakeList).cast::<c_void>();

        // Create a real 128x128x6 fmt 42 (R32_UINT) UAV texture primary + fmt 67 (R9G9B9E5)
        // castable alias (the exact castable pair that triggers post-plan `need_uav_flush = true`).
        let primary_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 128,
            Height: 128,
            DepthOrArraySize: 6,
            MipLevels: 1,
            Format: DXGI_FORMAT(42), // R32_UINT
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let placeholder_desc = D3D12_RESOURCE_DESC {
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            Format: DXGI_FORMAT(67), // R9G9B9E5_SHAREDEXP
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..primary_desc
        };

        unsafe {
            let mut primary_opt: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &primary_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut primary_opt,
            )
            .expect("create castable primary");
            let primary = primary_opt.unwrap();
            let primary_raw = primary.as_raw() as usize;

            let mut alias_opt: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &placeholder_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut alias_opt,
            )
            .expect("create castable alias placeholder");
            let alias = alias_opt.unwrap();
            let alias_raw = alias.as_raw() as usize;

            let _vram_lock = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _guard = vram::register_test_castable_alias(
                alias_raw,
                primary_raw,
                &primary_desc,
                DXGI_FORMAT(67),
                0x7A57_CA57_0000usize,
            );

            on_create(list_ptr, 0xC457_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

            #[repr(C)]
            struct ConsoleBufferBarrier {
                sync_before: u32,
                sync_after: u32,
                access_before: u32,
                access_after: u32,
                resource: usize,
                offset: u64,
                size: u64,
            }
            #[repr(C)]
            struct ConsoleBarrierGroup {
                ty: u32,
                num: u32,
                ptr: *const c_void,
            }

            let recorded: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
            let rec_cb = recorded.clone();
            let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
                let mut out = rec_cb.lock().unwrap();
                for g in groups {
                    if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                        out.push(*g.Anonymous.pGlobalBarriers);
                    }
                }
                true
            });
            let _on = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
            let _mode = barrier_stats::set_scoped_barriers_mode_for_test(
                barrier_stats::ScopedBarriersMode::Full,
            );

            // Transition primary into UNORDERED_ACCESS on this list first so castable
            // reconciliation observes live UAV state when the alias requests UNDEFINED -> SRV.
            let to_uav = [[
                0u32,
                0,
                primary_raw as u32,
                (primary_raw as u64 >> 32) as u32,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                0, // COMMON
                UNORDERED_ACCESS,
                0,
            ]];
            resource_barrier_x(list_ptr, 1, to_uav.as_ptr());
            recorded.lock().unwrap().clear();

            // Build `#146` with:
            //   Group 0: narrow COPY-only BUFFER barrier (so `plan.enhanced_global` is COPY-only),
            //   Group 1: castable alias texture barrier `LayoutBefore=UNDEFINED -> LayoutAfter=SHADER_RESOURCE`
            //            so upfront `need_tex_uav_sync` is `false`, while castable reconciliation sees
            //            the primary in `UNORDERED_ACCESS` and sets `need_uav_flush = true`.
            let copy_buf = ConsoleBufferBarrier {
                sync_before: D3D12_BARRIER_SYNC_COPY.0 as u32,
                sync_after: D3D12_BARRIER_SYNC_COPY.0 as u32,
                access_before: D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
                access_after: D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32,
                resource: 0xDEAD_CA57,
                offset: 0,
                size: u64::MAX,
            };
            let tex_alias = D3D12_TEXTURE_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_NONE,
                SyncAfter: D3D12_BARRIER_SYNC_PIXEL_SHADING,
                AccessBefore: D3D12_BARRIER_ACCESS_NO_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                LayoutBefore: D3D12_BARRIER_LAYOUT(-1), // UNDEFINED
                LayoutAfter: D3D12_BARRIER_LAYOUT(5),   // SHADER_RESOURCE
                pResource: std::mem::ManuallyDrop::new(Some(alias.clone())),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    NumMipLevels: 0,
                    FirstArraySlice: 0,
                    NumArraySlices: 0,
                    FirstPlane: 0,
                    NumPlanes: 0,
                },
                Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            };
            let groups = [
                ConsoleBarrierGroup {
                    ty: 2, // BUFFER
                    num: 1,
                    ptr: (&copy_buf as *const ConsoleBufferBarrier).cast::<c_void>(),
                },
                ConsoleBarrierGroup {
                    ty: 1, // TEXTURE
                    num: 1,
                    ptr: (&tex_alias as *const D3D12_TEXTURE_BARRIER).cast::<c_void>(),
                },
            ];
            bind::mark_uav_dirty(list_ptr);
            uav_barrier_x(list_ptr, groups.len() as u32, groups.as_ptr().cast::<c_void>());
            let events = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(events.len(), 1, "expected 1 widened enhanced global barrier");
            assert!(
                enhanced_barriers::is_full_global_sync(&events[0]),
                "castable need_uav_flush after narrow COPY-only #146 plan must widen to full global sync, got {:?}",
                events[0]
            );

            // Second case: narrow COMPUTE UAV buffer group + castable alias transition ->
            // must widen Sync to ALL_SHADING | CLEAR_UAV and Access to include SHADER_RESOURCE.
            let back_to_uav = [[
                0u32,
                0,
                primary_raw as u32,
                (primary_raw as u64 >> 32) as u32,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                0xC0,
                UNORDERED_ACCESS,
                0,
            ]];
            resource_barrier_x(list_ptr, 1, back_to_uav.as_ptr());
            recorded.lock().unwrap().clear();

            let cs_buf = ConsoleBufferBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                resource: 0xDEAD_CA58,
                offset: 0,
                size: u64::MAX,
            };
            let groups2 = [
                ConsoleBarrierGroup {
                    ty: 2, // BUFFER
                    num: 1,
                    ptr: (&cs_buf as *const ConsoleBufferBarrier).cast::<c_void>(),
                },
                ConsoleBarrierGroup {
                    ty: 1, // TEXTURE
                    num: 1,
                    ptr: (&tex_alias as *const D3D12_TEXTURE_BARRIER).cast::<c_void>(),
                },
            ];
            bind::mark_uav_dirty(list_ptr);
            uav_barrier_x(list_ptr, groups2.len() as u32, groups2.as_ptr().cast::<c_void>());
            let events2 = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(events2.len(), 1, "expected 1 widened enhanced global barrier on compute+castable");
            let gb2 = events2[0];
            let req_sync = D3D12_BARRIER_SYNC_ALL_SHADING.0
                | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0;
            let req_access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0;
            assert!(
                enhanced_barriers::is_full_global_sync(&gb2)
                    || ((gb2.SyncBefore.0 & req_sync) == req_sync
                        && (gb2.SyncAfter.0 & req_sync) == req_sync
                        && (gb2.AccessBefore.0 & req_access) == req_access
                        && (gb2.AccessAfter.0 & req_access) == req_access),
                "castable need_uav_flush after narrow COMPUTE UAV #146 plan must widen to cover ALL_SHADING|CLEAR_UAV + UAV|SRV, got {gb2:?}"
            );

            // Third case: clean list (`is_uav_dirty == false`, `can_elide_clean == true`) with
            // castable `Emit { need_uav_flush: true }` on a narrow COMPUTE UAV `#146` plan ->
            // MUST NOT be elided and MUST widen to full global sync (`SYNC_ALL / ACCESS_COMMON`).
            resource_barrier_x(list_ptr, 1, back_to_uav.as_ptr());
            recorded.lock().unwrap().clear();
            bind::clear_uav_dirty(list_ptr);
            assert!(!bind::is_uav_dirty(list_ptr));
            uav_barrier_x(list_ptr, groups2.len() as u32, groups2.as_ptr().cast::<c_void>());
            let events3 = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(
                events3.len(),
                1,
                "castable Emit(need_uav_flush=true) must NOT be elided on a clean list"
            );
            assert!(
                enhanced_barriers::is_full_global_sync(&events3[0]),
                "castable Emit(need_uav_flush=true) must widen to full global sync, got {:?}",
                events3[0]
            );

            // Fourth case: `ty == 1` castable aliasing collapse (`primary_raw -> alias_raw`) on a
            // clean list (`is_uav_dirty == false`) with a narrow COMPUTE UAV `#146` plan ->
            // collapses the aliasing barrier (zero legacy `ty == 1`), is NOT elided, and widens
            // to full global sync (`SYNC_ALL / ACCESS_COMMON`).
            list.legacy_barriers.lock().unwrap().clear();
            recorded.lock().unwrap().clear();
            bind::clear_uav_dirty(list_ptr);
            let aliasing = [[
                1u32, // D3D12_RESOURCE_BARRIER_TYPE_ALIASING
                0,
                primary_raw as u32,
                (primary_raw as u64 >> 32) as u32,
                alias_raw as u32,
                (alias_raw as u64 >> 32) as u32,
                0,
                0,
            ]];
            let narrow_cs = D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            };
            let _ = resource_barrier_x_inner(
                list_ptr,
                1,
                aliasing.as_ptr(),
                true,
                false,
                Some(narrow_cs),
                ScopedBufferPlan::new(),
                None,
                false,
                false,
            );
            assert!(
                list.legacy_barriers.lock().unwrap().is_empty(),
                "collapsed castable ty==1 aliasing barrier must not emit legacy aliasing barrier"
            );
            let events4 = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(
                events4.len(),
                1,
                "collapsed castable ty==1 aliasing barrier must NOT be elided on a clean list"
            );
            assert!(
                enhanced_barriers::is_full_global_sync(&events4[0]),
                "collapsed castable ty==1 aliasing barrier must widen to full global sync, got {:?}",
                events4[0]
            );

            // Clean up ManuallyDrop resource + test state.
            let mut tex_alias = tex_alias;
            std::mem::ManuallyDrop::drop(&mut tex_alias.pResource);
            on_release(list_ptr as usize);
            bind::forget(list_ptr);
        }
    }

    #[test]
    fn copy_command_list_never_emits_compute_shading_or_rt_enhanced_barriers() {
        #[repr(C)]
        struct FakeCopyList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeCopyList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeCopyList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }

        unsafe extern "system" fn fake_reset(_: *mut c_void, _: usize, _: usize) -> i32 {
            0 // S_OK
        }

        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESET] = fake_reset as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);

        let mut copy_list = FakeCopyList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_COPY,
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let list_ptr = (&mut copy_list as *mut FakeCopyList).cast::<c_void>();

        #[repr(C)]
        struct ConsoleBufferBarrier {
            sync_before: u32,
            sync_after: u32,
            access_before: u32,
            access_after: u32,
            resource: usize,
            offset: u64,
            size: u64,
        }
        #[repr(C)]
        struct ConsoleBarrierGroup {
            ty: u32,
            num: u32,
            ptr: *const c_void,
        }

        let recorded: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
        let rec_cb = recorded.clone();
        let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
            let mut out = rec_cb.lock().unwrap();
            for g in groups {
                if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                    out.push(unsafe { *g.Anonymous.pGlobalBarriers });
                }
            }
            true
        });

        unsafe {
            on_create(list_ptr, 0xC091_0001, 0, D3D12_COMMAND_LIST_TYPE_COPY);
            let cs_buf = ConsoleBufferBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
                resource: 0xDEAD_C091,
                offset: 0,
                size: u64::MAX,
            };
            let group = ConsoleBarrierGroup {
                ty: 2, // BUFFER
                num: 1,
                ptr: (&cs_buf as *const ConsoleBufferBarrier).cast::<c_void>(),
            };
            let legacy_uav = [[2u32, 0, 0, 0, 0, 0, 0, 0]];

            // 1. Enhanced barriers ON on a COPY list: emits strictly copy_queue_global_barrier
            //    (SYNC_COPY + COPY_DEST|COPY_SOURCE) with ZERO compute/shading/RT bits.
            {
                let _on = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
                bind::mark_uav_dirty(list_ptr);
                uav_barrier_x(list_ptr, 1, (&group as *const ConsoleBarrierGroup).cast::<c_void>());
                bind::mark_uav_dirty(list_ptr);
                resource_barrier_x(list_ptr, 1, legacy_uav.as_ptr());
                let events = std::mem::take(&mut *recorded.lock().unwrap());
                assert_eq!(events.len(), 2);
                for gb in events {
                    assert_eq!(gb, enhanced_barriers::copy_queue_global_barrier());
                }
                assert!(copy_list.legacy_barriers.lock().unwrap().is_empty());
            }

            // 2. Enhanced barriers OFF on a COPY list: never emits illegal legacy UAV(NULL).
            {
                let _off = enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
                bind::mark_uav_dirty(list_ptr);
                uav_barrier_x(list_ptr, 1, (&group as *const ConsoleBarrierGroup).cast::<c_void>());
                assert!(recorded.lock().unwrap().is_empty());
                assert!(copy_list.legacy_barriers.lock().unwrap().is_empty());
            }

            on_release(list_ptr as usize);
            bind::forget(list_ptr);
        }
    }

    #[test]
    fn slot146_and_legacy26_scoped_uma_buffer_barriers_emit_scoped_and_fail_closed() {
        // The resolver must fall back to a global barrier when a shared registry
        // is busy. Parallel tests can own these locks even under VRAM_TEST_LOCK.
        // Exercise the uncontended contract, including all negative cases, alone.
        const CHILD: &str = "UCL_TEST_SCOPED_UMA_BARRIERS_CHILD";
        if std::env::var_os(CHILD).is_none() {
            crate::gpu::recomp::runner::run_child_test(
                "hle::d3d12x::list_x::barriers_and_copies::tests::slot146_and_legacy26_scoped_uma_buffer_barriers_emit_scoped_and_fail_closed",
                CHILD,
                "scoped UMA buffer barriers",
            );
            return;
        }
        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            // Start the marker on its own line even with a serial libtest prefix.
            println!();
            crate::gpu::recomp::runner::child_skip("no GPU for scoped UMA buffer barrier test");
        };

        #[repr(C)]
        struct FakeDirectList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeDirectList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeDirectList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }

        unsafe extern "system" fn fake_reset(_: *mut c_void, _: usize, _: usize) -> i32 {
            0 // S_OK
        }

        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESET] = fake_reset as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);

        let mut list_obj = FakeDirectList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let list_ptr = (&mut list_obj as *mut FakeDirectList).cast::<c_void>();

        let make_buf = |flags: D3D12_RESOURCE_FLAGS| -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 4096,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let hp = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            unsafe {
                dev.CreateCommittedResource(
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut out,
                )
                .unwrap();
            }
            out.unwrap()
        };

        let win_buf = make_buf(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let console_buf_a = make_buf(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let console_buf_b = make_buf(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let console_buf_overlap = make_buf(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let win_raw = win_buf.as_raw() as usize;
        let raw_a = console_buf_a.as_raw() as usize;
        let raw_b = console_buf_b.as_raw() as usize;
        let raw_ov = console_buf_overlap.as_raw() as usize;

        const VA_BASE: usize = 0x5A00_0000;
        const VA_A: usize = VA_BASE + 0x1000;
        const VA_B: usize = VA_BASE + 0x4000;

        #[derive(Debug, Clone, PartialEq)]
        enum Ev {
            Buf(usize, D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS),
            Global(D3D12_GLOBAL_BARRIER),
        }
        let recorded: Arc<Mutex<Vec<Ev>>> = Arc::new(Mutex::new(Vec::new()));
        let rec_cb = recorded.clone();
        let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
            let mut out = rec_cb.lock().unwrap();
            for g in groups {
                match g.Type {
                    D3D12_BARRIER_TYPE_BUFFER => unsafe {
                        for bb in std::slice::from_raw_parts(
                            g.Anonymous.pBufferBarriers,
                            g.NumBarriers as usize,
                        ) {
                            let p: usize = transmute_copy(&bb.pResource);
                            out.push(Ev::Buf(
                                p,
                                bb.SyncBefore,
                                bb.SyncAfter,
                                bb.AccessBefore,
                                bb.AccessAfter,
                            ));
                        }
                    },
                    D3D12_BARRIER_TYPE_GLOBAL => unsafe {
                        for gb in std::slice::from_raw_parts(
                            g.Anonymous.pGlobalBarriers,
                            g.NumBarriers as usize,
                        ) {
                            out.push(Ev::Global(*gb));
                        }
                    },
                    _ => {}
                }
            }
            true
        });
        let _mode = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Full,
        );
        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
        let _win = set_scoped_uma_window_for_test(move |va, len| {
            (va >= VA_BASE && va.saturating_add(len) <= VA_BASE + 0x10000).then_some(win_raw)
        });

        #[repr(C)]
        struct ConsoleBufferBarrier {
            sync_before: u32,
            sync_after: u32,
            access_before: u32,
            access_after: u32,
            resource: usize,
            offset: u64,
            size: u64,
        }
        #[repr(C)]
        struct ConsoleBarrierGroup {
            ty: u32,
            num: u32,
            ptr: *const c_void,
        }

        // Verify `fallback_global_for_reconcile` full-sync escalation & COPY preservation.
        let full_gb = fallback_global_for_reconcile(D3D12_COMMAND_LIST_TYPE_DIRECT, true).unwrap();
        assert!(enhanced_barriers::is_full_global_sync(&full_gb));
        assert_eq!(
            fallback_global_for_reconcile(D3D12_COMMAND_LIST_TYPE_COPY, true),
            Some(enhanced_barriers::copy_queue_global_barrier())
        );

        unsafe {
            let _vram_lock = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            on_create(list_ptr, 0x5C09_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
            real::set_test_console_buffer(raw_a, Some((VA_A, 4096)));
            real::set_test_console_buffer(raw_b, Some((VA_B, 4096)));

            // 1. Clean #146 BUFFER (two unaliased console buffers in one UMA window):
            //    deduplicates to 1 scoped D3D12_BUFFER_BARRIER(win_raw, SYNC_ALL/ACCESS_COMMON),
            //    0 global barriers, 0 legacy barriers, and keeps uav_dirty = true.
            let bbs = [
                ConsoleBufferBarrier {
                    sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                    access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
                    resource: raw_a,
                    offset: 0,
                    size: u64::MAX,
                },
                ConsoleBufferBarrier {
                    sync_before: D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
                    sync_after: D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32,
                    access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                    access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
                    resource: raw_b,
                    offset: 0,
                    size: u64::MAX,
                },
            ];
            let grp = ConsoleBarrierGroup {
                ty: 2,
                num: 2,
                ptr: bbs.as_ptr().cast::<c_void>(),
            };
            let exp_uav = enhanced_barriers::two_pass_uav_buffer_params(true);
            bind::mark_uav_dirty(list_ptr);
            uav_barrier_x(list_ptr, 1, (&grp as *const ConsoleBarrierGroup).cast::<c_void>());
            assert_eq!(
                std::mem::take(&mut *recorded.lock().unwrap()),
                vec![Ev::Buf(win_raw, exp_uav.0, exp_uav.1, exp_uav.2, exp_uav.3)],
                "#146 clean UMA buffers must emit deduplicated scoped D3D12_BUFFER_BARRIER"
            );
            assert!(list_obj.legacy_barriers.lock().unwrap().is_empty());
            assert!(bind::is_uav_dirty(list_ptr), "scoped buffer barrier must not clear uav_dirty");

            // 2. Clean list (!is_uav_dirty): #146 BUFFER is elided cleanly (0 barriers).
            bind::clear_uav_dirty(list_ptr);
            uav_barrier_x(list_ptr, 1, (&grp as *const ConsoleBarrierGroup).cast::<c_void>());
            assert!(recorded.lock().unwrap().is_empty());
            assert!(list_obj.legacy_barriers.lock().unwrap().is_empty());

            // 3. #146 BUFFER with EXECUTE_INDIRECT / COPY_SOURCE / COPY_DEST consumers MUST fail
            //    closed to D3D12_GLOBAL_BARRIER (console_buf != win_raw), alongside COPY/CLEAR_UAV
            //    producers, ACCESS_COMMON, and NULL.
            for (label, sa, aa) in [
                (
                    "EXECUTE_INDIRECT consumer",
                    D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32,
                    D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32,
                ),
                (
                    "COPY_SOURCE consumer",
                    D3D12_BARRIER_SYNC_COPY.0 as u32,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32,
                ),
                (
                    "COPY_DEST consumer",
                    D3D12_BARRIER_SYNC_COPY.0 as u32,
                    D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
                ),
            ] {
                let bb = ConsoleBufferBarrier {
                    sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    sync_after: sa,
                    access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                    access_after: aa,
                    resource: raw_a,
                    offset: 0,
                    size: u64::MAX,
                };
                let g = ConsoleBarrierGroup {
                    ty: 2,
                    num: 1,
                    ptr: (&bb as *const ConsoleBufferBarrier).cast::<c_void>(),
                };
                bind::mark_uav_dirty(list_ptr);
                uav_barrier_x(list_ptr, 1, (&g as *const ConsoleBarrierGroup).cast::<c_void>());
                let evs = std::mem::take(&mut *recorded.lock().unwrap());
                assert!(
                    evs.len() == 1 && matches!(evs[0], Ev::Global(_)),
                    "#146 {label} must fail closed to D3D12_GLOBAL_BARRIER, got {evs:?}"
                );
            }
            for (label, sb, sa, ab, aa, res) in [
                (
                    "COPY_DEST_BEFORE",
                    D3D12_BARRIER_SYNC_COPY.0 as u32,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                    raw_a,
                ),
                (
                    "COPY_SOURCE_BEFORE",
                    D3D12_BARRIER_SYNC_COPY.0 as u32,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                    raw_a,
                ),
                (
                    "CLEAR_UAV_BEFORE",
                    D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
                    raw_a,
                ),
                (
                    "ACCESS_COMMON_BEFORE",
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    D3D12_BARRIER_ACCESS_COMMON.0 as u32,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
                    raw_a,
                ),
                (
                    "ACCESS_COMMON_AFTER",
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                    D3D12_BARRIER_ACCESS_COMMON.0 as u32,
                    raw_a,
                ),
                (
                    "NULL_RES",
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
                    0,
                ),
            ] {
                let bb = ConsoleBufferBarrier {
                    sync_before: sb,
                    sync_after: sa,
                    access_before: ab,
                    access_after: aa,
                    resource: res,
                    offset: 0,
                    size: u64::MAX,
                };
                let g = ConsoleBarrierGroup {
                    ty: 2,
                    num: 1,
                    ptr: (&bb as *const ConsoleBufferBarrier).cast::<c_void>(),
                };
                bind::mark_uav_dirty(list_ptr);
                uav_barrier_x(list_ptr, 1, (&g as *const ConsoleBarrierGroup).cast::<c_void>());
                let evs = std::mem::take(&mut *recorded.lock().unwrap());
                assert!(
                    evs.len() == 1 && matches!(evs[0], Ev::Global(_)),
                    "#146 {label} must fail closed to D3D12_GLOBAL_BARRIER, got {evs:?}"
                );
            }

            // 4. Overlapping console buffer aliases fail closed to D3D12_GLOBAL_BARRIER.
            real::set_test_console_buffer(raw_ov, Some((VA_A + 256, 512)));
            bind::mark_uav_dirty(list_ptr);
            uav_barrier_x(list_ptr, 1, (&grp as *const ConsoleBarrierGroup).cast::<c_void>());
            let ov_evs = std::mem::take(&mut *recorded.lock().unwrap());
            assert!(
                ov_evs.len() == 1 && matches!(ov_evs[0], Ev::Global(_)),
                "overlapping console buffer must fail closed to D3D12_GLOBAL_BARRIER, got {ov_evs:?}"
            );
            real::set_test_console_buffer(raw_ov, None);

            // 5. Per-resource pending direct console-buffer write isolation:
            //    writing `raw_a` fails closed for `#146` / `#26` touching `raw_a`, while an
            //    unrelated buffer `raw_b` STILL scopes cleanly!
            bind::mark_uav_dirty(list_ptr);
            note_pending_direct_console_buf_write(list_ptr, raw_a);
            assert!(has_pending_direct_console_buf_write_to(list_ptr, raw_a));
            assert!(!has_pending_direct_console_buf_write_to(list_ptr, raw_b));
            assert!(has_pending_direct_console_buf_write_to(list_ptr, 0), "null res must fail closed");
            let grp_b_only = ConsoleBarrierGroup {
                ty: 2,
                num: 1,
                ptr: (&bbs[1] as *const ConsoleBufferBarrier).cast::<c_void>(),
            };
            uav_barrier_x(list_ptr, 1, (&grp_b_only as *const ConsoleBarrierGroup).cast::<c_void>());
            assert_eq!(
                std::mem::take(&mut *recorded.lock().unwrap()),
                vec![Ev::Buf(win_raw, exp_uav.0, exp_uav.1, exp_uav.2, exp_uav.3)],
                "pending direct write to raw_a must NOT block scoping unrelated raw_b"
            );
            uav_barrier_x(list_ptr, 1, (&grp as *const ConsoleBarrierGroup).cast::<c_void>());
            let dir_evs = std::mem::take(&mut *recorded.lock().unwrap());
            assert!(
                dir_evs.len() == 1 && matches!(dir_evs[0], Ev::Global(_)),
                "pending direct console-buffer write to raw_a must fail closed to D3D12_GLOBAL_BARRIER"
            );
            clear_pending_direct_console_buf_write(list_ptr);

            // 5b. Overflow (> PENDING_DIRECT_BUF_CAP distinct console buffers) fails closed for ALL
            //     buffers on that list until cleared; narrow pre_compute_helper_global_barrier does
            //     NOT count as flushing pending direct writes.
            assert!(!global_barrier_flushes_direct_buf_writes(
                &enhanced_barriers::pre_compute_helper_global_barrier(),
                true
            ));
            assert!(global_barrier_flushes_direct_buf_writes(
                &enhanced_barriers::slot146_fallback_global_barrier(true),
                true
            ));
            let overflow_bufs: Vec<ID3D12Resource> = (0..=PENDING_DIRECT_BUF_CAP)
                .map(|_| make_buf(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
                .collect();
            bind::mark_uav_dirty(list_ptr);
            for (i, b) in overflow_bufs.iter().enumerate() {
                let raw = b.as_raw() as usize;
                real::set_test_console_buffer(raw, Some((VA_A + 0x20_000 + i * 0x2000, 4096)));
                note_pending_direct_console_buf_write(list_ptr, raw);
            }
            assert!(
                has_pending_direct_console_buf_write_to(list_ptr, raw_b),
                "overflow (>8 distinct pending buffers) must fail closed for unrelated raw_b too"
            );
            clear_pending_direct_console_buf_write(list_ptr);
            for b in &overflow_bufs {
                real::set_test_console_buffer(b.as_raw() as usize, None);
            }

            // 5c. Raised SCOPED_ENHANCED_BUF_CAP (32): 16 and 32 active #146 buffer barriers scope
            //     cleanly onto the UMA window, while 33 active buffer barriers fail closed to global.
            let bb_33: Vec<ConsoleBufferBarrier> = (0..33)
                .map(|i| ConsoleBufferBarrier {
                    sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                    access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                    access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
                    resource: if i % 2 == 0 { raw_a } else { raw_b },
                    offset: 0,
                    size: u64::MAX,
                })
                .collect();
            for n_active in [16u32, 32u32] {
                let g_many = ConsoleBarrierGroup {
                    ty: 2,
                    num: n_active,
                    ptr: bb_33.as_ptr().cast::<c_void>(),
                };
                bind::mark_uav_dirty(list_ptr);
                uav_barrier_x(list_ptr, 1, (&g_many as *const ConsoleBarrierGroup).cast::<c_void>());
                assert_eq!(
                    std::mem::take(&mut *recorded.lock().unwrap()),
                    vec![Ev::Buf(win_raw, exp_uav.0, exp_uav.1, exp_uav.2, exp_uav.3)],
                    "#146 with {n_active} buffers (<= 32) must scope cleanly"
                );
            }
            let g_33 = ConsoleBarrierGroup {
                ty: 2,
                num: 33,
                ptr: bb_33.as_ptr().cast::<c_void>(),
            };
            bind::mark_uav_dirty(list_ptr);
            uav_barrier_x(list_ptr, 1, (&g_33 as *const ConsoleBarrierGroup).cast::<c_void>());
            let evs_33 = std::mem::take(&mut *recorded.lock().unwrap());
            assert!(
                evs_33.len() == 1 && matches!(evs_33[0], Ev::Global(_)),
                "#146 with 33 active buffers (> 32) must fail closed to D3D12_GLOBAL_BARRIER"
            );

            // 6. Legacy #26 [UAV(console_buf_a), Transition(console_buf_a, UAV -> SRV)]:
            //    emits scoped D3D12_BUFFER_BARRIER(win_raw) and preserves exact in-place
            //    order [UAV(a), Transition(a, UAV -> SRV)] in legacy ResourceBarrier.
            let lo_a = raw_a as u32;
            let hi_a = (raw_a as u64 >> 32) as u32;
            let legacy_pair = [
                [2u32, 0, lo_a, hi_a, 0, 0, 0, 0],
                [0u32, 0, lo_a, hi_a, 0, UNORDERED_ACCESS, 0x40, 0],
            ];
            bind::mark_uav_dirty(list_ptr);
            resource_barrier_x(list_ptr, 2, legacy_pair.as_ptr());
            assert_eq!(
                std::mem::take(&mut *recorded.lock().unwrap()),
                vec![Ev::Buf(win_raw, exp_uav.0, exp_uav.1, exp_uav.2, exp_uav.3)]
            );
            let leg_out = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());
            assert_eq!(leg_out.len(), 2);
            assert_eq!(leg_out[0][0], 2, "UAV(a) must stay before Transition(a, UAV->SRV)");
            assert_eq!(leg_out[1][0], 0);
            assert_eq!(leg_out[1][5], UNORDERED_ACCESS);
            assert_eq!(leg_out[1][6], 0x40);

            // 6a. `UCL_SCOPED_UMA_BUF_BARRIERS=0` disables all three UMA `scoped_bufs` sites
            //     (`#146` buffer barriers, `#26 UAV(console_buf)`, `#26 Transition(console_buf)`),
            //     keeping UMA window buffers on `D3D12_GLOBAL_BARRIER` cleanly.
            assert!(parse_env_scoped_uma_buf_barriers(None));
            assert!(parse_env_scoped_uma_buf_barriers(Some("1")));
            assert!(!parse_env_scoped_uma_buf_barriers(Some("0")));
            assert!(!parse_env_scoped_uma_buf_barriers(Some("off")));
            {
                let _uma_off = set_scoped_uma_buf_barriers_for_test(Some(false));
                bind::mark_uav_dirty(list_ptr);
                uav_barrier_x(list_ptr, 1, (&grp as *const ConsoleBarrierGroup).cast::<c_void>());
                let evs_146 = std::mem::take(&mut *recorded.lock().unwrap());
                assert!(
                    evs_146.len() == 1 && matches!(evs_146[0], Ev::Global(_)),
                    "UCL_SCOPED_UMA_BUF_BARRIERS=0 must keep #146 UMA buffers on D3D12_GLOBAL_BARRIER, got {evs_146:?}"
                );
                let _ = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());

                bind::mark_uav_dirty(list_ptr);
                resource_barrier_x(list_ptr, 2, legacy_pair.as_ptr());
                let evs_26 = std::mem::take(&mut *recorded.lock().unwrap());
                assert!(
                    evs_26.len() == 1 && matches!(evs_26[0], Ev::Global(_)),
                    "UCL_SCOPED_UMA_BUF_BARRIERS=0 must keep #26 UMA buffers on D3D12_GLOBAL_BARRIER, got {evs_26:?}"
                );
                let _ = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());
            }

            // 6b. Legacy #26 non-pure states (GENERIC_READ, COPY_SOURCE, INDIRECT_ARGUMENT,
            //     COPY_DEST, COMMON) touch console_buf directly and MUST fail closed to
            //     D3D12_GLOBAL_BARRIER while preserving the legacy Transition(console_buf_a).
            for (label, before, after) in [
                ("UAV -> GENERIC_READ", UNORDERED_ACCESS, 0xAC3),
                ("GENERIC_READ -> UAV", 0xAC3, UNORDERED_ACCESS),
                ("UAV -> COPY_SOURCE", UNORDERED_ACCESS, 0x800),
                ("COPY_SOURCE -> UAV", 0x800, UNORDERED_ACCESS),
                ("UAV -> INDIRECT_ARGUMENT", UNORDERED_ACCESS, 0x200),
                ("INDIRECT_ARGUMENT -> UAV", 0x200, UNORDERED_ACCESS),
                ("UAV -> COPY_DEST", UNORDERED_ACCESS, 0x400),
                ("UAV -> COMMON", UNORDERED_ACCESS, 0),
            ] {
                let tr = [[0u32, 0, lo_a, hi_a, 0, before, after, 0]];
                bind::mark_uav_dirty(list_ptr);
                resource_barrier_x(list_ptr, 1, tr.as_ptr());
                let evs = std::mem::take(&mut *recorded.lock().unwrap());
                assert!(
                    evs.len() == 1 && matches!(evs[0], Ev::Global(_)),
                    "#26 {label} must fail closed to D3D12_GLOBAL_BARRIER, got {evs:?}"
                );
                let out_tr = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());
                assert_eq!(out_tr.len(), 1, "#26 {label} must preserve legacy Transition in out");
                assert_eq!((out_tr[0][5], out_tr[0][6]), (before, after));
            }

            // 7. Legacy #26 Transition(console_buf_a, COPY_DEST -> UAV) and COMMON -> UAV MUST
            //    still fail closed to global (either could hide a direct write to console_buf_a)!
            for (label, before) in [("COPY_DEST -> UAV", 0x400u32), ("COMMON -> UAV", 0u32)] {
                let tr = [[0u32, 0, lo_a, hi_a, 0, before, UNORDERED_ACCESS, 0]];
                bind::mark_uav_dirty(list_ptr);
                resource_barrier_x(list_ptr, 1, tr.as_ptr());
                let evs = std::mem::take(&mut *recorded.lock().unwrap());
                assert!(
                    evs.len() == 1 && matches!(evs[0], Ev::Global(_)),
                    "#26 {label} must fail closed to D3D12_GLOBAL_BARRIER, got {evs:?}"
                );
                let _ = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());
            }

            // 8. Mixed #146 batch: eligible unaliased `console_buf_a` BUFFER barrier PLUS a
            //    D3D12_BARRIER_TYPE_TEXTURE that triggers fail-closed global sync (`RT -> SRV`
            //    with `ACCESS_UNORDERED_ACCESS`, unknown texture layout, or unreadable
            //    `pTextureBarriers`) MUST fail closed to a full `SYNC_ALL / ACCESS_COMMON`
            //    `D3D12_GLOBAL_BARRIER` (never dropping global UAV sync into scoped buffers!).
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 16,
                Height: 16,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(28), // R8G8B8A8_UNORM
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut tex_res: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut tex_res,
            )
            .unwrap();
            let tex_res = tex_res.unwrap();
            let mut tex_rt_to_srv_uav = D3D12_TEXTURE_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_RENDER_TARGET,
                SyncAfter: D3D12_BARRIER_SYNC_PIXEL_SHADING,
                AccessBefore: D3D12_BARRIER_ACCESS(
                    D3D12_BARRIER_ACCESS_RENDER_TARGET.0 | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                ),
                AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                LayoutBefore: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                LayoutAfter: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                pResource: std::mem::ManuallyDrop::new(Some(tex_res.clone())),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    IndexOrFirstMipLevel: u32::MAX,
                    ..Default::default()
                },
                Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            };
            let mut tex_unknown_layout = D3D12_TEXTURE_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_ALL_SHADING,
                AccessBefore: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                LayoutBefore: D3D12_BARRIER_LAYOUT(0x7FFF_1234),
                LayoutAfter: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                pResource: std::mem::ManuallyDrop::new(Some(tex_res.clone())),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    IndexOrFirstMipLevel: u32::MAX,
                    ..Default::default()
                },
                Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            };
            let mixed_cases: [(&str, ConsoleBarrierGroup); 3] = [
                (
                    "RT->SRV with ACCESS_UNORDERED_ACCESS",
                    ConsoleBarrierGroup {
                        ty: 1, // TEXTURE
                        num: 1,
                        ptr: (&tex_rt_to_srv_uav as *const D3D12_TEXTURE_BARRIER).cast::<c_void>(),
                    },
                ),
                (
                    "unknown texture layout",
                    ConsoleBarrierGroup {
                        ty: 1, // TEXTURE
                        num: 1,
                        ptr: (&tex_unknown_layout as *const D3D12_TEXTURE_BARRIER).cast::<c_void>(),
                    },
                ),
                (
                    "unreadable pTextureBarriers",
                    ConsoleBarrierGroup {
                        ty: 1, // TEXTURE
                        num: 1,
                        ptr: 0x1000usize as *const c_void,
                    },
                ),
            ];
            for (label, tex_grp) in mixed_cases {
                let groups = [
                    ConsoleBarrierGroup {
                        ty: 2, // BUFFER (eligible unaliased console_buf_a)
                        num: 1,
                        ptr: bbs.as_ptr().cast::<c_void>(),
                    },
                    tex_grp,
                ];
                bind::mark_uav_dirty(list_ptr);
                uav_barrier_x(list_ptr, 2, groups.as_ptr().cast::<c_void>());
                let evs = std::mem::take(&mut *recorded.lock().unwrap());
                assert!(
                    evs.len() == 1
                        && matches!(evs[0], Ev::Global(gb) if enhanced_barriers::is_full_global_sync(&gb)),
                    "mixed #146 buffer + texture ({label}) must fail closed to full SYNC_ALL/ACCESS_COMMON D3D12_GLOBAL_BARRIER, got {evs:?}"
                );
                let _ = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());
            }
            std::mem::ManuallyDrop::drop(&mut tex_rt_to_srv_uav.pResource);
            std::mem::ManuallyDrop::drop(&mut tex_unknown_layout.pResource);

            // 8b. Mixed #146 BUFFER group combining an eligible COMPUTE UAV -> SRV entry (A) and an
            //     execution-only COPY NO_ACCESS -> COMPUTE NO_ACCESS entry (B) in BOTH orders
            //     `[A, B]` and `[B, A]` MUST NOT drop B via scoped conversion: `uav_barrier_x`
            //     must fail closed to a `D3D12_GLOBAL_BARRIER` covering both COPY and COMPUTE.
            let mk_eligible = || ConsoleBufferBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
                resource: raw_a,
                offset: 0,
                size: u64::MAX,
            };
            let mk_copy_no_access = || ConsoleBufferBarrier {
                sync_before: D3D12_BARRIER_SYNC_COPY.0 as u32,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                access_before: D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32,
                access_after: D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32,
                resource: raw_b,
                offset: 0,
                size: u64::MAX,
            };
            for (label, pair) in [
                ("[A, B]", [mk_eligible(), mk_copy_no_access()]),
                ("[B, A]", [mk_copy_no_access(), mk_eligible()]),
            ] {
                let mixed_grp = ConsoleBarrierGroup {
                    ty: D3D12_BARRIER_TYPE_BUFFER.0 as u32,
                    num: 2,
                    ptr: pair.as_ptr().cast::<c_void>(),
                };
                bind::mark_uav_dirty(list_ptr);
                uav_barrier_x(list_ptr, 1, (&mixed_grp as *const ConsoleBarrierGroup).cast::<c_void>());
                let evs = std::mem::take(&mut *recorded.lock().unwrap());
                assert_eq!(
                    evs.len(),
                    1,
                    "mixed NO_ACCESS buffer group ({label}) must emit 1 global barrier, got {evs:?}"
                );
                match &evs[0] {
                    Ev::Global(gb) => {
                        let covers_copy = gb.SyncBefore == D3D12_BARRIER_SYNC_ALL
                            || (gb.SyncBefore.0 & D3D12_BARRIER_SYNC_COPY.0) != 0;
                        let covers_cs_after = gb.SyncAfter == D3D12_BARRIER_SYNC_ALL
                            || (gb.SyncAfter.0 & D3D12_BARRIER_SYNC_COMPUTE_SHADING.0) != 0;
                        assert!(
                            covers_copy && covers_cs_after,
                            "mixed NO_ACCESS buffer group ({label}) global barrier must cover COPY -> COMPUTE, got {gb:?}"
                        );
                    }
                    other => panic!(
                        "mixed NO_ACCESS buffer group ({label}) must fail closed to Global barrier, got {other:?}"
                    ),
                }
            }

            // 9. Lifecycle cleanup: `note_pending_direct_console_buf_write` forces fail-closed
            //    while active, and `clear_segment_state`, `reset_pc_inner` (`PC_RESET` S_OK),
            //    and `on_release` each remove the list pointer from `PENDING_DIRECT_BUF_WRITE_LISTS`
            //    so stale entries never accumulate or leak across address reuse.
            bind::mark_uav_dirty(list_ptr);
            note_pending_direct_console_buf_write(list_ptr, raw_a);
            assert!(has_pending_direct_console_buf_write(list_ptr));
            clear_segment_state(list_ptr as usize);
            bind::mark_uav_dirty(list_ptr);
            assert!(
                !has_pending_direct_console_buf_write(list_ptr),
                "clear_segment_state must remove list from PENDING_DIRECT_BUF_WRITE_LISTS"
            );

            note_pending_direct_console_buf_write(list_ptr, raw_a);
            assert!(has_pending_direct_console_buf_write(list_ptr));
            assert_eq!(reset_pc_inner(list_ptr, 0x5C09_0001, 0), 0);
            bind::mark_uav_dirty(list_ptr);
            assert!(
                !has_pending_direct_console_buf_write(list_ptr),
                "reset_pc_inner must remove list from PENDING_DIRECT_BUF_WRITE_LISTS on S_OK"
            );
            // Re-recording on the same address after reset must resume scoped buffer barriers.
            uav_barrier_x(list_ptr, 1, (&grp as *const ConsoleBarrierGroup).cast::<c_void>());
            assert_eq!(
                std::mem::take(&mut *recorded.lock().unwrap()),
                vec![Ev::Buf(win_raw, exp_uav.0, exp_uav.1, exp_uav.2, exp_uav.3)],
                "after reset clears pending direct write, clean #146 BUFFER must emit scoped D3D12_BUFFER_BARRIER again"
            );

            note_pending_direct_console_buf_write(list_ptr, raw_a);
            assert!(has_pending_direct_console_buf_write(list_ptr));
            on_release(list_ptr as usize);
            bind::mark_uav_dirty(list_ptr);
            assert!(
                !has_pending_direct_console_buf_write(list_ptr),
                "on_release must remove list from PENDING_DIRECT_BUF_WRITE_LISTS"
            );

            real::set_test_console_buffer(raw_a, None);
            real::set_test_console_buffer(raw_b, None);
            bind::forget(list_ptr);
        }
    }

    #[test]
    fn fallback_global_barrier_preserves_uav_dirty_while_full_global_enables_clean_elision() {
        #[repr(C)]
        struct FakeDirectList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeDirectList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeDirectList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }
        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);
        let mut list_obj = FakeDirectList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let list_ptr = (&mut list_obj as *mut FakeDirectList).cast::<c_void>();

        let recorded: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
        let rec_cb = recorded.clone();
        let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
            let mut out = rec_cb.lock().unwrap();
            for g in groups {
                if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                    out.push(unsafe { *g.Anonymous.pGlobalBarriers });
                }
            }
            true
        });
        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(true);
        let _mode = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Off,
        );

        unsafe {
            on_create(list_ptr, 0xE11D_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

            // 1a. Legacy #26 UAV(NULL) with `uma_uav_dirty == true && rt_ds_dirty == false` emits
            //     `slot146_fallback_global_barrier(true)`, clears `uma_uav_dirty`, and lets the
            //     immediately following #26 UAV(NULL) elide cleanly.
            bind::clear_uav_dirty(list_ptr);
            bind::mark_uav_dirty(list_ptr);
            let uav_null = [[2u32, 0, 0, 0, 0, 0, 0, 0]];
            let elide_before = barrier_stats::uav_null_elided_clean_thread_total();
            resource_barrier_x(list_ptr, 1, uav_null.as_ptr());
            assert_eq!(
                std::mem::take(&mut *recorded.lock().unwrap()),
                vec![enhanced_barriers::slot146_fallback_global_barrier(true)]
            );
            assert!(!bind::is_uav_dirty(list_ptr));
            resource_barrier_x(list_ptr, 1, uav_null.as_ptr());
            assert!(
                recorded.lock().unwrap().is_empty(),
                "follow-up #26 UAV(NULL) on genuinely clean list must elide"
            );
            assert_eq!(
                barrier_stats::uav_null_elided_clean_thread_total() - elide_before,
                1
            );

            // 1b. Blocking regression guard: when `uma_uav_dirty == false && rt_ds_dirty == true`
            //     (e.g. RT/DS work followed by a narrow UMA-only #146 sync), legacy #26 UAV(NULL)
            //     MUST NOT be elided (`can_elide_clean` checks `is_uav_dirty`) AND MUST emit a full
            //     SYNC_ALL / ACCESS_COMMON global barrier (not partial `slot146_fallback_global_barrier(true)`),
            //     clearing both `uma_uav_dirty` and `rt_ds_dirty`.
            bind::mark_rt_ds_dirty(list_ptr);
            bind::clear_uma_uav_dirty(list_ptr);
            assert!(
                !bind::is_uma_uav_dirty(list_ptr)
                    && bind::is_rt_ds_dirty(list_ptr)
                    && bind::is_uav_dirty(list_ptr)
            );
            let elide_rt_before = barrier_stats::uav_null_elided_clean_thread_total();
            resource_barrier_x(list_ptr, 1, uav_null.as_ptr());
            assert_eq!(
                barrier_stats::uav_null_elided_clean_thread_total(),
                elide_rt_before,
                "#26 UAV(NULL) MUST NOT elide when uma_uav_dirty == false && rt_ds_dirty == true"
            );
            let emitted_rt = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(emitted_rt.len(), 1);
            assert!(
                enhanced_barriers::is_full_global_sync(&emitted_rt[0]),
                "#26 UAV(NULL) with rt_ds_dirty on DIRECT must emit full SYNC_ALL/ACCESS_COMMON, got {emitted_rt:?}"
            );
            assert!(
                !bind::is_uav_dirty(list_ptr),
                "full SYNC_ALL/ACCESS_COMMON #26 fallback must clear both uma_uav_dirty and rt_ds_dirty"
            );

            // 1c. Narrow #146 UMA/shader global barrier (`slot146_fallback_global_barrier(true)`)
            //     clears `uma_uav_dirty` while preserving `rt_ds_dirty`, so a follow-up RT/DS #146
            //     barrier is NEVER elided until full SYNC_ALL / explicit RT+DS global sync.
            bind::mark_rt_ds_dirty(list_ptr);
            bind::clear_uma_uav_dirty(list_ptr);
            let rt_gb = D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_RENDER_TARGET,
                SyncAfter: D3D12_BARRIER_SYNC_PIXEL_SHADING,
                AccessBefore: D3D12_BARRIER_ACCESS_RENDER_TARGET,
                AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            };
            let rt_grp = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &rt_gb },
            };
            uav_barrier_x(list_ptr, 1, (&rt_grp as *const D3D12_BARRIER_GROUP).cast::<c_void>());
            let expected_rt_gb = D3D12_GLOBAL_BARRIER {
                SyncBefore: rt_gb.SyncBefore,
                SyncAfter: rt_gb.SyncAfter,
                AccessBefore: rt_gb.AccessBefore,
                AccessAfter: D3D12_BARRIER_ACCESS(
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                        | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                ),
            };
            assert_eq!(
                std::mem::take(&mut *recorded.lock().unwrap()),
                vec![expected_rt_gb],
                "follow-up RT/DS #146 barrier must NOT elide while rt_ds_dirty is true"
            );

            // 2. True full SYNC_ALL / ACCESS_COMMON #146 global barrier clears BOTH `uma_uav_dirty`
            //    and `rt_ds_dirty`, enabling clean-list elision of all subsequent global barriers.
            let full_gb = D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            };
            let full_grp = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &full_gb },
            };
            uav_barrier_x(list_ptr, 1, (&full_grp as *const D3D12_BARRIER_GROUP).cast::<c_void>());
            assert_eq!(std::mem::take(&mut *recorded.lock().unwrap()), vec![full_gb]);
            assert!(
                !bind::is_uav_dirty(list_ptr),
                "full SYNC_ALL/ACCESS_COMMON global barrier must clear uav_dirty"
            );
            resource_barrier_x(list_ptr, 1, uav_null.as_ptr());
            assert!(
                recorded.lock().unwrap().is_empty(),
                "redundant global barrier on genuinely clean list must be elided"
            );
            assert!(list_obj.legacy_barriers.lock().unwrap().is_empty());

            // Verify `fast_readable_slice` accepts valid stack pointers and rejects null/misaligned/unmapped.
            let stack_val = [0u64; 4];
            assert!(fast_readable_slice(stack_val.as_ptr(), stack_val.len()));
            assert!(!fast_readable_slice(std::ptr::null::<u64>(), 1));
            assert!(!fast_readable_slice(1usize as *const u64, 1));
            assert!(!fast_readable_slice(0x1000usize as *const u64, 1));

            on_release(list_ptr as usize);
            bind::forget(list_ptr);
        }
    }

    #[test]
    fn pending_direct_buf_va_overlap_bundle_overflow_and_partial_global_fail_closed() {
        use crate::hle::d3d12x::{bind, vram};

        let _vram_lock = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let list_ptr = 0x7E57_B0D1_0001usize as *mut c_void;
        let b1 = 0x7E57_B0D1_0010usize;
        let b2_alias = 0x7E57_B0D1_0020usize;
        let b3_other = 0x7E57_B0D1_0030usize;
        real::set_test_console_buffer(b1, Some((0x6100_0000, 4096)));
        real::set_test_console_buffer(b2_alias, Some((0x6100_0800, 4096)));
        real::set_test_console_buffer(b3_other, Some((0x6200_0000, 4096)));

        bind::mark_uav_dirty(list_ptr);
        // 1. Direct write on `b2_alias`, then `b2_alias` is released while `list_ptr` is still open:
        //    `b1` overlaps `b2_alias`'s saved VA range and MUST still report pending; `b3_other` stays clean.
        note_pending_direct_console_buf_write(list_ptr, b2_alias);
        real::set_test_console_buffer(b2_alias, None);
        assert!(has_pending_direct_console_buf_write_to(list_ptr, b1));
        assert!(!has_pending_direct_console_buf_write_to(list_ptr, b3_other));

        // 2. Partial global barrier missing CBV/PREDICATION/CLEAR_UAV consumer coverage MUST NOT flush.
        let partial_gb = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COPY | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
            SyncAfter: D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT | D3D12_BARRIER_SYNC_COPY,
            AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
                | D3D12_BARRIER_ACCESS_COPY_SOURCE
                | D3D12_BARRIER_ACCESS_COPY_DEST,
        };
        assert!(!global_barrier_flushes_direct_buf_writes(&partial_gb, true));
        assert!(global_barrier_flushes_direct_buf_writes(&enhanced_barriers::slot146_fallback_global_barrier(true), true));

        // 3. `ExecuteBundle` overflow marker MUST fail closed for all buffers on `list_ptr`.
        clear_pending_direct_console_buf_write(list_ptr);
        assert!(!has_pending_direct_console_buf_write_to(list_ptr, b3_other));
        super::on_execute_bundle(list_ptr as usize, 0x7E57_B0D1_9999);
        assert!(has_pending_direct_console_buf_write_to(list_ptr, b3_other));

        clear_pending_direct_console_buf_write(list_ptr);
        real::set_test_console_buffer(b1, None);
        real::set_test_console_buffer(b3_other, None);
        bind::forget(list_ptr);
    }

    #[test]
    fn pending_direct_buf_va_remap_and_mirror_alias_fail_closed_until_full_barrier() {
        #[repr(C)]
        struct FakeDirectList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeDirectList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeDirectList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }
        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);
        let mut list_obj = FakeDirectList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let list_ptr = (&mut list_obj as *mut FakeDirectList).cast::<c_void>();

        let recorded: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
        let rec_cb = recorded.clone();
        let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
            let mut out = rec_cb.lock().unwrap();
            for g in groups {
                if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                    out.push(unsafe { *g.Anonymous.pGlobalBarriers });
                }
            }
            true
        });
        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
        let _mode = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Off,
        );

        let buf_a = 0x7E57_1820_0010usize;
        let buf_b = 0x7E57_1820_0020usize;
        let buf_c = 0x7E57_1820_0030usize;
        let buf_d = 0x7E57_1820_0040usize;
        const VA_A: usize = 0x7182_0000_0000;
        const VA_B: usize = 0x7182_0010_0000;
        const VA_C: usize = 0x7182_0020_0000;
        // Unique 64 KiB-aligned size so parallel tests never pair against this synthetic view.
        const PAIR_SIZE: usize = 0x0182_0000;
        const CPU_VIEW: usize = 0x7184_0000_0000;
        const GPU_VIEW: usize = 0x7186_0000_0000;

        unsafe {
            let _vram_lock = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            on_create(list_ptr, 0x1820_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

            // 1. Direct PC write to console buffer A -> VA remap of B's range -> indirect draw /
            //    barrier reading console buffer B pointing to the remapped VA before a full barrier.
            real::set_test_console_buffer(buf_a, Some((VA_A, 4096)));
            real::set_test_console_buffer(buf_b, Some((VA_B, 4096)));
            real::set_test_console_buffer(buf_c, Some((VA_C, 4096)));

            bind::mark_uav_dirty(list_ptr);
            note_pending_direct_console_buf_write(list_ptr, buf_a);
            assert!(has_pending_direct_console_buf_write_to(list_ptr, buf_a));
            assert!(!has_pending_direct_console_buf_write_to(list_ptr, buf_b));
            assert!(!has_pending_direct_console_buf_write_to(list_ptr, buf_c));

            // Simulate VA mapping change remapping B's page to alias A's backing physical page.
            vram::note_physical_remap_ranges(&[(VA_B, VA_B + 0x1_0000)]);
            assert!(
                has_pending_direct_console_buf_write_to(list_ptr, buf_b),
                "VA remap of B after direct write to A must fail closed before a full barrier"
            );
            assert!(
                !has_pending_direct_console_buf_write_to(list_ptr, buf_c),
                "unrelated buffer C outside remapped range must remain isolated"
            );

            // 2. Partial #146 global barrier (compute-only UAV->SRV) MUST clear NEITHER `uma_uav_dirty`
            //    nor the pending direct-write set (nor `rt_ds_dirty`).
            bind::mark_rt_ds_dirty(list_ptr);
            let partial_gb = D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            };
            let partial_grp = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &partial_gb },
            };
            uav_barrier_x(list_ptr, 1, (&partial_grp as *const D3D12_BARRIER_GROUP).cast::<c_void>());
            let _ = std::mem::take(&mut *recorded.lock().unwrap());
            assert!(
                bind::is_uma_uav_dirty(list_ptr) && bind::is_rt_ds_dirty(list_ptr),
                "partial compute global barrier must NOT clear uma_uav_dirty or rt_ds_dirty"
            );
            assert!(
                has_pending_direct_console_buf_write_to(list_ptr, buf_b),
                "partial global barrier must NOT clear pending direct-write set for remapped B"
            );

            // 3. Full SYNC_ALL / ACCESS_COMMON #146 global barrier clears BOTH `uav_dirty` and the
            //    pending direct-write set.
            let full_gb = D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            };
            let full_grp = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &full_gb },
            };
            uav_barrier_x(list_ptr, 1, (&full_grp as *const D3D12_BARRIER_GROUP).cast::<c_void>());
            assert_eq!(std::mem::take(&mut *recorded.lock().unwrap()), vec![full_gb]);
            assert!(!bind::is_uav_dirty(list_ptr), "full global barrier must clear uav_dirty");
            assert!(
                !has_pending_direct_console_buf_write_to(list_ptr, buf_b),
                "full global barrier must clear pending direct-write set"
            );

            // 4. VA remap touching source buffer A itself fails closed for any consumer handle B.
            bind::mark_uav_dirty(list_ptr);
            note_pending_direct_console_buf_write(list_ptr, buf_a);
            vram::note_physical_remap_ranges(&[(VA_A, VA_A + 0x1_0000)]);
            assert!(
                has_pending_direct_console_buf_write_to(list_ptr, buf_c),
                "VA remap touching written source A must fail closed for any queried buffer"
            );
            clear_pending_direct_console_buf_write(list_ptr);

            // 5. Paired GPU-view alias (`mirrors::reserved`): direct PC write to CPU-view buffer A
            //    must be detected when an indirect draw queries GPU-view alias handle B at the
            //    paired offset, while non-overlapping GPU-view handle D stays isolated.
            assert!(!crate::hle::kernelx::mirrors::reserved(CPU_VIEW, PAIR_SIZE, 0x2040_2000, 0x04));
            assert!(crate::hle::kernelx::mirrors::reserved(GPU_VIEW, PAIR_SIZE, 0x2040_2000, 0x801));
            real::set_test_console_buffer(buf_a, Some((CPU_VIEW + 0x1_0000, 4096)));
            real::set_test_console_buffer(buf_b, Some((GPU_VIEW + 0x1_0000, 4096)));
            real::set_test_console_buffer(buf_d, Some((GPU_VIEW + 0x3_0000, 4096)));

            bind::mark_uav_dirty(list_ptr);
            note_pending_direct_console_buf_write(list_ptr, buf_a);
            assert!(
                has_pending_direct_console_buf_write_to(list_ptr, buf_b),
                "paired GPU-view alias B must detect pending direct write to CPU-view A"
            );
            assert!(
                !has_pending_direct_console_buf_write_to(list_ptr, buf_d),
                "non-overlapping offset D in paired GPU view must stay isolated"
            );

            crate::hle::kernelx::mirrors::released(GPU_VIEW);
            crate::hle::kernelx::mirrors::released(CPU_VIEW);
            clear_pending_direct_console_buf_write(list_ptr);
            real::set_test_console_buffer(buf_a, None);
            real::set_test_console_buffer(buf_b, None);
            real::set_test_console_buffer(buf_c, None);
            real::set_test_console_buffer(buf_d, None);
            on_release(list_ptr as usize);
            bind::forget(list_ptr);
        }
    }

    // texture_alias_scope deliberately returns MayAliasBuffer on contention in any
    // of several independent registries. VRAM_TEST_LOCK alone cannot guarantee
    // uncontended access for a fixture asserting an exact alias classification.
    fn isolated_alias_fixture() -> bool {
        const CHILD: &str = "UCL_TEST_ISOLATED_ALIAS_FIXTURE";
        if std::env::var_os(CHILD).is_some() { return false; }
        let current = std::thread::current();
        let name = current.name().expect("libtest worker name");
        crate::gpu::recomp::runner::run_child_test(name, CHILD, "scoped texture alias fixture");
        true
    }

    #[test]
    fn castable_primary_unaliased_scopes_transition_and_skip_uav_barriers() {
        if isolated_alias_fixture() { return; }
        use std::sync::Arc;
        use crate::hle::d3d12x::{barrier_stats, bind, vram};

        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no GPU for castable primary scoping test");
            return;
        };

        #[repr(C)]
        struct FakeList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }
        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);
        let mut list_obj = FakeList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let list_ptr = (&mut list_obj as *mut FakeList).cast::<c_void>();

        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(28),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut primary: Option<ID3D12Resource> = None;
        let mut alias: Option<ID3D12Resource> = None;
        unsafe {
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut primary,
            )
            .unwrap();
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut alias,
            )
            .unwrap();
        }
        let primary = primary.unwrap();
        let alias = alias.unwrap();
        let primary_raw = primary.as_raw() as usize;
        let alias_raw = alias.as_raw() as usize;
        let va = 0x7E57_F200_0000usize;

        let globals: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
        let g_cb = globals.clone();
        let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
            let mut out = g_cb.lock().unwrap();
            for g in groups {
                if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                    out.push(unsafe { *g.Anonymous.pGlobalBarriers });
                }
            }
            true
        });
        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
        let _mode = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Full,
        );
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(false);

        unsafe {
            let _vram_lock = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _pages_guard = vram::register_test_page_target_for_unaliased(primary_raw, va, 1);
            let _alias_guard = vram::register_test_castable_alias(
                alias_raw,
                primary_raw,
                &tex_desc,
                DXGI_FORMAT(29),
                va,
            );
            on_create(list_ptr, 0xCA57_5001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

            // 1. Canonicalized single-PC CastablePrimary with exclusive PAGES backing scopes
            //    `Emit(COMMON -> UAV)` without emitting a global barrier (`0` globals).
            let lo_a = alias_raw as u32;
            let hi_a = (alias_raw as u64 >> 32) as u32;
            let lo_p = primary_raw as u32;
            let hi_p = (primary_raw as u64 >> 32) as u32;
            let tr_to_uav = [[0u32, 0, lo_a, hi_a, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, UNORDERED_ACCESS, 0]];
            bind::mark_uav_dirty(list_ptr);
            resource_barrier_x(list_ptr, 1, tr_to_uav.as_ptr());
            assert!(
                std::mem::take(&mut *globals.lock().unwrap()).is_empty(),
                "single-PC CastablePrimary Emit(COMMON -> UAV) must scope without global barrier"
            );
            let out1 = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());
            assert_eq!(out1.len(), 1);
            assert_eq!(out1[0], [0, 0, lo_p, hi_p, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, UNORDERED_ACCESS, 0]);

            // 2. Same-state alias UAV -> UAV (`CastableBarrierExpandedAction::Skip { need_uav_flush: true }`)
            //    emits scoped `UAV(Some(primary_raw))` instead of global sync.
            let tr_uav_noop = [[
                0u32,
                0,
                lo_a,
                hi_a,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                UNORDERED_ACCESS,
                UNORDERED_ACCESS,
                0,
            ]];
            let ffs_before_skip_scoped = castable_force_full_sync_thread_snapshot();
            bind::mark_uav_dirty(list_ptr);
            resource_barrier_x(list_ptr, 1, tr_uav_noop.as_ptr());
            assert!(
                std::mem::take(&mut *globals.lock().unwrap()).is_empty(),
                "single-PC CastablePrimary Skip(UAV -> UAV) must scope to UAV(Some(primary)) without global barrier"
            );
            assert_eq!(
                std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap()),
                vec![[2, 0, lo_p, hi_p, 0, 0, 0, 0]]
            );
            assert_eq!(
                castable_force_full_sync_thread_snapshot().delta_since(ffs_before_skip_scoped).total,
                0,
                "scoped unaliased CastablePrimary Skip must NOT increment castable_force_full_sync"
            );

            // 3. Adding an overlapping external placement at `va` MUST fail closed to global sync.
            let ext_raw = 0xCA57_50E0usize;
            let _ = super::super::super::placements::placed_with_raw(
                ext_raw,
                va,
                va,
                (va, va + 0x1_0000),
                super::super::super::placements::Backing::Pages(0xCA57_5000),
                super::super::super::placements::Kind::Sampled,
                &tex_desc,
            );
            let ffs_before_skip_fallback = castable_force_full_sync_thread_snapshot();
            bind::mark_uav_dirty(list_ptr);
            resource_barrier_x(list_ptr, 1, tr_uav_noop.as_ptr());
            assert!(
                !std::mem::take(&mut *globals.lock().unwrap()).is_empty(),
                "externally aliased CastablePrimary must fail closed to global barrier"
            );
            assert!(list_obj.legacy_barriers.lock().unwrap().is_empty());
            let ffs_skip_delta =
                castable_force_full_sync_thread_snapshot().delta_since(ffs_before_skip_fallback);
            assert_eq!(ffs_skip_delta.total, 1);
            assert_eq!(ffs_skip_delta.causes[CastableForceFullSyncCause::SkipFallback as usize], 1);
            super::super::super::placements::gone(ext_raw);

            on_release(list_ptr as usize);
            bind::forget(list_ptr);
        }
    }

    #[test]
    fn post_barrier_plane_copy_to_twin_preserves_uav_dirty_and_blocks_clean_elision() {
        #[repr(C)]
        struct FakeDirectList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
            copies: AtomicUsize,
            dispatches: AtomicUsize,
            draws: AtomicUsize,
            dev_ptr: usize,
        }
        unsafe extern "system" fn fake_add_ref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn fake_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn fake_get_device(
            this: *mut c_void,
            _riid: *const windows::core::GUID,
            out: *mut *mut c_void,
        ) -> i32 {
            let dev_ptr = (*(this as *const FakeDirectList)).dev_ptr;
            if dev_ptr == 0 || out.is_null() {
                return 0x8000_4005u32 as i32;
            }
            let raw = dev_ptr as *mut c_void;
            if let Some(d) = ID3D12Device::from_raw_borrowed(&raw) {
                std::mem::forget(d.clone());
                *out = raw;
                0
            } else {
                0x8000_4005u32 as i32
            }
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeDirectList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeDirectList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }
        unsafe extern "system" fn fake_copy_tex(
            this: *mut c_void,
            _: *const D3D12_TEXTURE_COPY_LOCATION,
            _: u32,
            _: u32,
            _: u32,
            _: *const D3D12_TEXTURE_COPY_LOCATION,
            _: *const D3D12_BOX,
        ) {
            (*(this as *const FakeDirectList)).copies.fetch_add(1, Ordering::Relaxed);
        }
        unsafe extern "system" fn fake_dispatch(this: *mut c_void, _: u32, _: u32, _: u32) {
            (*(this as *const FakeDirectList)).dispatches.fetch_add(1, Ordering::Relaxed);
        }
        unsafe extern "system" fn fake_draw(this: *mut c_void, _: u32, _: u32, _: u32, _: u32) {
            (*(this as *const FakeDirectList)).draws.fetch_add(1, Ordering::Relaxed);
        }
        unsafe extern "system" fn fake_noop_ptr(_: *mut c_void, _: *mut c_void) {}
        unsafe extern "system" fn fake_noop_u32(_: *mut c_void, _: u32) {}
        unsafe extern "system" fn fake_noop_u32_ptr(_: *mut c_void, _: u32, _: *const c_void) {}
        unsafe extern "system" fn fake_noop_consts(
            _: *mut c_void, _: u32, _: u32, _: *const u32, _: u32,
        ) {}
        unsafe extern "system" fn fake_noop_uav(_: *mut c_void, _: u32, _: u64) {}
        unsafe extern "system" fn fake_noop_rt(
            _: *mut c_void, _: u32, _: *const usize, _: i32, _: *const usize,
        ) {}
        unsafe extern "system" fn get_depth_desc(
            _: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(20),
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                ..Default::default()
            });
            out
        }
        #[repr(C)]
        struct FakeTwin {
            vt: *const usize,
            refs: AtomicUsize,
        }
        unsafe extern "system" fn twin_add_ref(this: *mut c_void) -> u32 {
            (*(this as *const FakeTwin)).refs.fetch_add(1, Ordering::Relaxed) as u32 + 1
        }
        unsafe extern "system" fn twin_release(this: *mut c_void) -> u32 {
            (*(this as *const FakeTwin)).refs.fetch_sub(1, Ordering::Relaxed) as u32 - 1
        }

        let mut orig_vt = [0usize; 64];
        orig_vt[1] = fake_add_ref as usize;
        orig_vt[2] = fake_release as usize;
        orig_vt[7] = fake_get_device as usize;
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_DRAW_INSTANCED] = fake_draw as usize;
        orig_vt[PC_DISPATCH] = fake_dispatch as usize;
        orig_vt[PC_COPY_TEXTURE_REGION] = fake_copy_tex as usize;
        orig_vt[PC_IA_SET_PRIMITIVE_TOPOLOGY] = fake_noop_u32 as usize;
        orig_vt[21] = fake_noop_u32_ptr as usize; // RSSetViewports
        orig_vt[22] = fake_noop_u32_ptr as usize; // RSSetScissorRects
        orig_vt[PC_SET_PIPELINE_STATE] = fake_noop_ptr as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        orig_vt[PC_SET_COMPUTE_ROOT_SIGNATURE] = fake_noop_ptr as usize;
        orig_vt[PC_SET_GRAPHICS_ROOT_SIGNATURE] = fake_noop_ptr as usize;
        orig_vt[PC_SET_COMPUTE_ROOT_32BIT_CONSTANTS] = fake_noop_consts as usize;
        orig_vt[PC_SET_GRAPHICS_ROOT_32BIT_CONSTANTS] = fake_noop_consts as usize;
        orig_vt[PC_SET_GRAPHICS_ROOT_SRV] = fake_noop_uav as usize;
        orig_vt[PC_SET_COMPUTE_ROOT_UAV] = fake_noop_uav as usize;
        orig_vt[46] = fake_noop_rt as usize; // OMSetRenderTargets
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);
        let mut list_obj = FakeDirectList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
            copies: AtomicUsize::new(0),
            dispatches: AtomicUsize::new(0),
            draws: AtomicUsize::new(0),
            dev_ptr: 0,
        };
        let list_ptr = (&mut list_obj as *mut FakeDirectList).cast::<c_void>();

        let mut depth_vt = [0usize; 16];
        depth_vt[1] = fake_add_ref as usize;
        depth_vt[2] = fake_release as usize;
        depth_vt[10] = get_depth_desc as usize;
        let depth_obj = depth_vt.as_ptr();
        let depth_raw = (&depth_obj as *const *const usize) as usize;

        let twin_vt = Box::leak(Box::new([0usize; 16]));
        twin_vt[1] = twin_add_ref as usize;
        twin_vt[2] = twin_release as usize;
        let twin_obj = Box::leak(Box::new(FakeTwin {
            vt: twin_vt.as_ptr(),
            refs: AtomicUsize::new(1),
        }));
        let twin_res = unsafe {
            ID3D12Resource::from_raw((twin_obj as *mut FakeTwin).cast::<c_void>())
        };

        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(true);
        let _scoped = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Off,
        );

        let _vram_lock = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let registered = super::super::super::depth_uav::register_with_twins_for_test(
            depth_raw,
            64,
            64,
            20,
            0x10,
            Some(twin_res.clone()),
            None,
        );
        assert!(registered);

        unsafe {
            on_create(list_ptr, 0xD24C_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

            // 1. Emit transition `DEPTH_WRITE -> UNORDERED_ACCESS` + global `UAV(NULL)` in one
            //    `#26` batch: `UAV(NULL)` runs BEFORE post-barrier `to_twin` `plane_copies_on`.
            //    Even though `emitted_global_uav == true`, `uav_dirty` MUST remain `true` so a
            //    following `#146` global barrier is NEVER falsely elided.
            let uav_null = [2u32, 0, 0, 0, 0, 0, 0, 0];
            let barriers = [
                [
                    0,
                    0,
                    depth_raw as u32,
                    (depth_raw as u64 >> 32) as u32,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    0x10,
                    UNORDERED_ACCESS,
                    0,
                ],
                uav_null,
            ];
            resource_barrier_x(list_ptr, barriers.len() as u32, barriers.as_ptr());
            assert!(
                list_obj.copies.load(Ordering::Relaxed) >= 1,
                "to_twin plane_copies_on must execute"
            );
            assert!(
                bind::is_uav_dirty(list_ptr),
                "post-barrier to_twin copy must leave uav_dirty = true after emitted_global_uav"
            );

            let _ = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());
            let elided_before = barrier_stats::uav_null_elided_clean_thread_total();
            uav_barrier_x(list_ptr, 0, std::ptr::null());
            assert_eq!(
                barrier_stats::uav_null_elided_clean_thread_total(),
                elided_before,
                "subsequent #146 barrier must NOT elide after post-barrier plane_copies_on"
            );
            assert_eq!(
                std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap()),
                vec![uav_null]
            );
            assert!(!bind::is_uav_dirty(list_ptr));

            // Next back-to-back #146 barrier on the now genuinely clean list IS elided.
            uav_barrier_x(list_ptr, 0, std::ptr::null());
            assert!(barrier_stats::uav_null_elided_clean_thread_total() > elided_before);
            assert!(list_obj.legacy_barriers.lock().unwrap().is_empty());

            // 2. Direct call to `plane_copies_on` immediately after `clear_uav_dirty` must mark dirty.
            bind::clear_uav_dirty(list_ptr);
            assert!(!bind::is_uav_dirty(list_ptr));
            let direct_copy = super::super::super::depth_uav::PlaneCopy {
                depth: depth_raw,
                sub: 0,
                subs: vec![0],
                twin: twin_res.clone(),
                d24: None,
            };
            plane_copies_on(list_ptr, &[direct_copy], true);
            assert!(
                bind::is_uav_dirty(list_ptr),
                "plane_copies_on after clear_uav_dirty must set uav_dirty = true"
            );

            // 3. When a GPU device + D24Convert is available, verify D24Convert compute `PC_DISPATCH`
            //    (`to_twin`) and fullscreen `PC_DRAW_INSTANCED` (`to_plane`) both leave `uav_dirty = true`.
            if let Ok(dev) = crate::gpu::recomp::runner::device() {
                if super::super::super::depth_uav::D24Convert::of(&dev).is_some() {
                    let make_res = |desc: &D3D12_RESOURCE_DESC,
                                    state: D3D12_RESOURCE_STATES|
                     -> ID3D12Resource {
                        let mut out: Option<ID3D12Resource> = None;
                        dev.CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES {
                                Type: D3D12_HEAP_TYPE_DEFAULT,
                                ..Default::default()
                            },
                            D3D12_HEAP_FLAG_NONE,
                            desc,
                            state,
                            None,
                            &mut out,
                        )
                        .unwrap();
                        out.unwrap()
                    };
                    let (_, _, _, through_bytes) =
                        super::super::super::depth_uav::d24_staging_layout(64, 64, false);
                    let through = make_res(
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: through_bytes,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                    );
                    let d24_depth = make_res(
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 64,
                            Height: 64,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_R24G8_TYPELESS,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_DEPTH_WRITE,
                    );
                    let d24_twin = make_res(
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 64,
                            Height: 64,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_R32_TYPELESS,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                    );
                    list_obj.dev_ptr = dev.as_raw() as usize;
                    let d24_copy = super::super::super::depth_uav::PlaneCopy {
                        depth: d24_depth.as_raw() as usize,
                        sub: 0,
                        subs: vec![0],
                        twin: d24_twin.clone(),
                        d24: Some(super::super::super::depth_uav::D24Staging {
                            through,
                            r16: false,
                            width: 64,
                            height: 64,
                            mips: 1,
                            array: 1,
                        }),
                    };
                    let slice = std::slice::from_ref(&d24_copy);
                    bind::clear_uav_dirty(list_ptr);
                    plane_copies_on(list_ptr, slice, true);
                    assert!(list_obj.dispatches.load(Ordering::Relaxed) >= 1);
                    assert!(
                        bind::is_uav_dirty(list_ptr),
                        "D24Convert compute dispatch in plane_copies_on must set uav_dirty = true"
                    );

                    bind::clear_uav_dirty(list_ptr);
                    plane_copies_on(list_ptr, slice, false);
                    assert!(list_obj.draws.load(Ordering::Relaxed) >= 1);
                    assert!(
                        bind::is_uav_dirty(list_ptr),
                        "D24Convert fullscreen draw in plane_copies_on must set uav_dirty = true"
                    );
                    list_obj.dev_ptr = 0;
                    drop(d24_copy);
                    drop(d24_twin);
                    drop(d24_depth);
                }
            }

            super::super::super::depth_uav::forget(depth_raw);
            super::super::super::barrier_groups::forget(depth_raw);
            on_release(list_ptr as usize);
            bind::forget(list_ptr);
        }
    }

    #[test]
    fn uav_barrier_x_pre_discard_invalidates_clean_elision() {
        if isolated_alias_fixture() { return; }
        #[repr(C)]
        struct FakeDirectList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
            discards: AtomicUsize,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeDirectList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeDirectList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }
        unsafe extern "system" fn fake_discard(
            this: *mut c_void,
            _: *mut c_void,
            _: *const D3D12_DISCARD_REGION,
        ) {
            (*(this as *const FakeDirectList)).discards.fetch_add(1, Ordering::Relaxed);
        }
        #[repr(C)]
        struct FakeRtTex {
            vt: *const usize,
        }
        unsafe extern "system" fn fake_rt_add_ref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn fake_rt_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn fake_rt_get_desc(
            _: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            });
            out
        }

        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        orig_vt[51] = fake_discard as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);
        let mut list_obj = FakeDirectList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
            discards: AtomicUsize::new(0),
        };
        let list_ptr = (&mut list_obj as *mut FakeDirectList).cast::<c_void>();

        let mut tex_vt = Box::new([0usize; 16]);
        tex_vt[1] = fake_rt_add_ref as usize;
        tex_vt[2] = fake_rt_release as usize;
        tex_vt[10] = fake_rt_get_desc as usize;
        let tex_obj = Box::new(FakeRtTex { vt: tex_vt.as_ptr() });
        let tex_raw = &*tex_obj as *const FakeRtTex as usize;
        let tex_ptr = tex_raw as *mut c_void;

        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(true);
        let _scoped = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Off,
        );

        unsafe {
            let _vram_lock = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _pages_guard = vram::register_test_page_target_for_unaliased(
                tex_raw,
                0x7E57_D15C_0000,
                1,
            );
            super::super::super::barrier_groups::forget(tex_raw);
            on_create(list_ptr, 0xD15C_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

            // Seed `barrier_groups` LAST state for `tex_raw` to RENDER_TARGET (`4`).
            let mut to_rt = D3D12_TEXTURE_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC(0x100),
                SyncAfter: D3D12_BARRIER_SYNC(0x100),
                AccessBefore: D3D12_BARRIER_ACCESS(0),
                AccessAfter: D3D12_BARRIER_ACCESS(0x4),
                LayoutBefore: D3D12_BARRIER_LAYOUT(1), // COMMON
                LayoutAfter: D3D12_BARRIER_LAYOUT(2),  // RENDER_TARGET
                pResource: std::mem::ManuallyDrop::new(ID3D12Resource::from_raw_borrowed(&tex_ptr).cloned()),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    ..Default::default()
                },
                Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
            };
            let grp_to_rt = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &to_rt },
            };
            uav_barrier_x(list_ptr, 1, (&grp_to_rt as *const D3D12_BARRIER_GROUP).cast::<c_void>());
            let _ = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());
            std::mem::ManuallyDrop::drop(&mut to_rt.pResource);

            // Mark list genuinely clean, then issue an UNDEFINED -> SHADER_RESOURCE barrier with
            // explicit `DISCARD`: pre-barrier `discard_exclusive_rt` dirties the list, so
            // `emit_slot146_plan` MUST NOT elide `UAV(NULL)` with a stale `elide_clean`.
            bind::clear_uav_dirty(list_ptr);
            assert!(!bind::is_uav_dirty(list_ptr));
            let mut discard_to_srv = D3D12_TEXTURE_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC(0x100),
                SyncAfter: D3D12_BARRIER_SYNC(0x100),
                AccessBefore: D3D12_BARRIER_ACCESS(0x8000_0000u32 as i32), // NO_ACCESS
                AccessAfter: D3D12_BARRIER_ACCESS(0x80),                    // SHADER_RESOURCE
                LayoutBefore: D3D12_BARRIER_LAYOUT(-1),                     // UNDEFINED -> need_global_uav
                LayoutAfter: D3D12_BARRIER_LAYOUT(6),                       // SHADER_RESOURCE
                pResource: std::mem::ManuallyDrop::new(ID3D12Resource::from_raw_borrowed(&tex_ptr).cloned()),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    ..Default::default()
                },
                Flags: D3D12_TEXTURE_BARRIER_FLAGS(1), // D3D12_TEXTURE_BARRIER_FLAG_DISCARD
            };
            let grp_discard = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &discard_to_srv },
            };
            let elided_before = barrier_stats::uav_null_elided_clean_thread_total();
            uav_barrier_x(list_ptr, 1, (&grp_discard as *const D3D12_BARRIER_GROUP).cast::<c_void>());
            std::mem::ManuallyDrop::drop(&mut discard_to_srv.pResource);

            assert_eq!(
                list_obj.discards.load(Ordering::Relaxed),
                1,
                "pre-barrier RT discard must fire on tracked RENDER_TARGET state"
            );
            assert_eq!(
                barrier_stats::uav_null_elided_clean_thread_total(),
                elided_before,
                "uav_barrier_x must recompute elide_clean after discard_exclusive_rt dirties list"
            );
            let sent = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());
            assert!(
                sent.contains(&[2, 0, 0, 0, 0, 0, 0, 0]),
                "legacy global UAV(NULL) must emit after pre-barrier discard (got {sent:x?})"
            );

            super::super::super::barrier_groups::forget(tex_raw);
            on_release(list_ptr as usize);
            bind::forget(list_ptr);
        }
    }

    #[test]
    fn slot146_double_uav_null_counts_only_when_enhanced_global_and_uav_transition_coemit() {
        if isolated_alias_fixture() { return; }
        #[repr(C)]
        struct FakeDirectList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeDirectList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeDirectList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }
        #[repr(C)]
        struct FakeTex {
            vt: *const usize,
        }
        unsafe extern "system" fn fake_addref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn fake_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn fake_get_desc(
            _: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            });
            out
        }

        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);
        let mut list_obj = FakeDirectList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let list_ptr = (&mut list_obj as *mut FakeDirectList).cast::<c_void>();

        let mut tex_vt = Box::new([0usize; 16]);
        tex_vt[1] = fake_addref as usize;
        tex_vt[2] = fake_release as usize;
        tex_vt[10] = fake_get_desc as usize;
        let tex_obj = Box::new(FakeTex { vt: tex_vt.as_ptr() });
        let tex_raw = &*tex_obj as *const FakeTex as usize;
        let tex_ptr = tex_raw as *mut c_void;

        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(true);
        let _spy = enhanced_barriers::set_barrier_spy_for_test(|_list, _groups| true);

        unsafe {
            let _vram_lock = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            on_create(list_ptr, 0x146D_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

            let make_uav_to_srv = || {
                let tb = D3D12_TEXTURE_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    SyncAfter: D3D12_BARRIER_SYNC_PIXEL_SHADING,
                    AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    LayoutBefore: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                    LayoutAfter: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                    pResource: std::mem::ManuallyDrop::new(
                        ID3D12Resource::from_raw_borrowed(&tex_ptr).cloned(),
                    ),
                    Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                        IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        ..Default::default()
                    },
                    Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
                };
                let gb = D3D12_GLOBAL_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    SyncAfter: D3D12_BARRIER_SYNC_ALL_SHADING,
                    AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                };
                (tb, gb)
            };

            // 1. Full scoped mode on unaliased texture (TEXTURE-only UAV->SRV): scopes without
            //    emitting any enhanced global barrier -> 0 `146_dbl`.
            {
                let _scoped = barrier_stats::set_scoped_barriers_mode_for_test(
                    barrier_stats::ScopedBarriersMode::Full,
                );
                let _pages = vram::register_test_page_target_for_unaliased(
                    tex_raw,
                    0x7E57_D810_0000,
                    1,
                );
                let (mut tb, gb) = make_uav_to_srv();
                let grps = [
                    D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_GLOBAL,
                        NumBarriers: 1,
                        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &gb },
                    },
                    D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_TEXTURE,
                        NumBarriers: 1,
                        Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb },
                    },
                ];
                let before = barrier_stats::slot146_double_uav_null_thread_total();
                bind::mark_uav_dirty(list_ptr);
                super::super::super::barrier_groups::forget(tex_raw);
                uav_barrier_x(list_ptr, 1, grps[1..].as_ptr().cast::<c_void>());
                std::mem::ManuallyDrop::drop(&mut tb.pResource);
                assert_eq!(
                    barrier_stats::slot146_double_uav_null_thread_total(),
                    before,
                    "scoped texture UAV transition without enhanced global must NOT count 146_dbl"
                );
            }

            // 2. Clean list in Off mode (global elided, only texture transition runs) -> 0 `146_dbl`.
            {
                let _scoped = barrier_stats::set_scoped_barriers_mode_for_test(
                    barrier_stats::ScopedBarriersMode::Off,
                );
                let (mut tb, gb) = make_uav_to_srv();
                let grps = [
                    D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_GLOBAL,
                        NumBarriers: 1,
                        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &gb },
                    },
                    D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_TEXTURE,
                        NumBarriers: 1,
                        Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb },
                    },
                ];
                let before = barrier_stats::slot146_double_uav_null_thread_total();
                bind::clear_uma_uav_dirty(list_ptr);
                super::super::super::barrier_groups::forget(tex_raw);
                uav_barrier_x(list_ptr, grps.len() as u32, grps.as_ptr().cast::<c_void>());
                assert_eq!(
                    barrier_stats::slot146_double_uav_null_thread_total(),
                    before,
                    "clean-elided enhanced global + UAV transition must NOT count 146_dbl"
                );

                // 3. Dirty list under ENH=1 (both Off and Full) emitting ONE D3D12_GLOBAL_BARRIER
                //    + legacy texture UAV transition WITHOUT a second legacy UAV(NULL) must NOT
                //    falsely increment `146_dbl`.
                list_obj.legacy_barriers.lock().unwrap().clear();
                bind::mark_uav_dirty(list_ptr);
                uav_barrier_x(list_ptr, grps.len() as u32, grps.as_ptr().cast::<c_void>());
                assert_eq!(
                    barrier_stats::slot146_double_uav_null_thread_total(),
                    before,
                    "ENH=1 single D3D12_GLOBAL_BARRIER + legacy texture transition (no second UAV(NULL)) must NOT count 146_dbl"
                );
                assert!(
                    !list_obj
                        .legacy_barriers
                        .lock()
                        .unwrap()
                        .iter()
                        .any(|b| b[0] == 2 && b[2] == 0 && b[3] == 0),
                    "ENH=1 #146 path must not emit a legacy UAV(NULL) alongside D3D12_GLOBAL_BARRIER"
                );

                // 3b. Same under ENH=1 + SCOPED=Full (global + texture UAV transition -> 1 enhanced
                //     global + 1 legacy texture transition, 0 legacy UAV(NULL), 0 `146_dbl`).
                {
                    let _scoped_full = barrier_stats::set_scoped_barriers_mode_for_test(
                        barrier_stats::ScopedBarriersMode::Full,
                    );
                    list_obj.legacy_barriers.lock().unwrap().clear();
                    bind::mark_uav_dirty(list_ptr);
                    super::super::super::barrier_groups::forget(tex_raw);
                    uav_barrier_x(list_ptr, grps.len() as u32, grps.as_ptr().cast::<c_void>());
                    assert_eq!(
                        barrier_stats::slot146_double_uav_null_thread_total(),
                        before,
                        "ENH=1 + SCOPED=1 global + texture transition without second UAV(NULL) must NOT count 146_dbl"
                    );
                }

                // 4. Immediately repeating a subsumed `#146` global+UAV barrier with ZERO intervening GPU
                //    work elides the duplicate enhanced global barrier (no `146_dbl`, +1 `elided_clean`).
                let dbl_before_repeat = barrier_stats::slot146_double_uav_null_thread_total();
                let elided_before_repeat = barrier_stats::uav_null_elided_clean_thread_total();
                super::super::super::barrier_groups::forget(tex_raw);
                uav_barrier_x(list_ptr, grps.len() as u32, grps.as_ptr().cast::<c_void>());
                assert_eq!(
                    barrier_stats::slot146_double_uav_null_thread_total(),
                    dbl_before_repeat,
                    "subsumed back-to-back #146 global barrier must be elided without counting 146_dbl"
                );
                assert_eq!(
                    barrier_stats::uav_null_elided_clean_thread_total() - elided_before_repeat,
                    1,
                    "subsumed back-to-back #146 global barrier must increment elided_clean once"
                );

                // 5. Legacy ENH=0 + SCOPED=Off with elide_clean OFF genuinely emits upfront UAV(NULL)
                //    plus a second fallback UAV(NULL) on the UAV texture transition -> +1 `146_dbl`.
                {
                    let _enh_off = enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
                    let _elide_off = barrier_stats::set_elide_clean_uav_barriers_for_test(false);
                    let dbl_before_leg = barrier_stats::slot146_double_uav_null_thread_total();
                    bind::mark_uav_dirty(list_ptr);
                    super::super::super::barrier_groups::forget(tex_raw);
                    uav_barrier_x(list_ptr, grps.len() as u32, grps.as_ptr().cast::<c_void>());
                    assert_eq!(
                        barrier_stats::slot146_double_uav_null_thread_total() - dbl_before_leg,
                        1,
                        "legacy ENH=0 upfront UAV(NULL) + second UAV(NULL) must still count 146_dbl once"
                    );
                }
                std::mem::ManuallyDrop::drop(&mut tb.pResource);
            }

            super::super::super::barrier_groups::forget(tex_raw);
            on_release(list_ptr as usize);
            bind::forget(list_ptr);
        }
    }

    #[test]
    fn slot146_copy_and_rt_to_srv_not_elided_after_legacy_uav_barrier() {
        #[repr(C)]
        struct FakeDirectList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeDirectList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeDirectList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }

        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);
        let mut list_obj = FakeDirectList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let list_ptr = (&mut list_obj as *mut FakeDirectList).cast::<c_void>();

        let recorded: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
        let rec_cb = recorded.clone();
        let spy_allow = Arc::new(AtomicBool::new(true));
        let spy_allow_cb = spy_allow.clone();
        let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
            if !spy_allow_cb.load(Ordering::Acquire) {
                return false;
            }
            let mut out = rec_cb.lock().unwrap();
            for g in groups {
                if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                    out.push(unsafe { *g.Anonymous.pGlobalBarriers });
                }
            }
            true
        });
        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(true);

        let copy_to_srv = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COPY,
            SyncAfter: D3D12_BARRIER_SYNC_ALL_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
            AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        };
        let copy_grp = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &copy_to_srv },
        };
        let rt_to_srv = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_RENDER_TARGET,
            SyncAfter: D3D12_BARRIER_SYNC_PIXEL_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_RENDER_TARGET,
            AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        };
        let rt_grp = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &rt_to_srv },
        };
        let uav_null = [2u32, 0, 0, 0, 0, 0, 0, 0];

        unsafe {
            on_create(list_ptr, 0x1469_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

            // 1. After `emit_uav_barrier_pc` (`flush_pipeline_x` on DIRECT), cached global barrier
            //    must be invalidated (NOT recorded as `SYNC_ALL / ACCESS_COMMON`) and BOTH `#146`
            //    `COPY -> SRV` and `RT -> SRV` must emit without elision across Off/ElideOnly/Full.
            for mode in [
                barrier_stats::ScopedBarriersMode::Off,
                barrier_stats::ScopedBarriersMode::ElideOnly,
                barrier_stats::ScopedBarriersMode::Full,
            ] {
                let _mode = barrier_stats::set_scoped_barriers_mode_for_test(mode);
                bind::mark_rt_ds_dirty(list_ptr);
                flush_pipeline_x(list_ptr, 0, 0, 0);
                assert_eq!(std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap()), vec![uav_null]);
                assert!(
                    bind::last_global_barrier(list_ptr).is_none(),
                    "legacy null UAV barrier must invalidate cached last_global_barrier"
                );
                assert!(bind::is_legacy_uav_only(list_ptr));

                let elided_before = barrier_stats::uav_null_elided_clean_thread_total();
                uav_barrier_x(list_ptr, 1, (&copy_grp as *const D3D12_BARRIER_GROUP).cast::<c_void>());
                assert_eq!(
                    barrier_stats::uav_null_elided_clean_thread_total(),
                    elided_before,
                    "#146 COPY -> SRV must NOT be elided after legacy null UAV ({mode:?})"
                );
                let g_copy = std::mem::take(&mut *recorded.lock().unwrap());
                assert_eq!(g_copy.len(), 1);
                assert_ne!(g_copy[0].AccessBefore.0 & D3D12_BARRIER_ACCESS_COPY_DEST.0, 0);

                // Follow-up #146 RT -> SRV immediately after COPY -> SRV (with no full global sync
                // since legacy UAV(NULL)) must ALSO NOT be elided!
                uav_barrier_x(list_ptr, 1, (&rt_grp as *const D3D12_BARRIER_GROUP).cast::<c_void>());
                assert_eq!(
                    barrier_stats::uav_null_elided_clean_thread_total(),
                    elided_before,
                    "#146 RT -> SRV must NOT be elided after legacy null UAV ({mode:?})"
                );
                let g_rt = std::mem::take(&mut *recorded.lock().unwrap());
                assert_eq!(g_rt.len(), 1);
                assert_ne!(g_rt[0].AccessBefore.0 & D3D12_BARRIER_ACCESS_RENDER_TARGET.0, 0);
            }

            // 2. Same guarantee via `resource_barrier_x` legacy `[2, 0, 0, 0]` (`emitted_global_uav`)
            //    fallback path (`barriers_and_copies.rs:2267`): must NOT record `SYNC_ALL / ACCESS_COMMON`.
            let _mode = barrier_stats::set_scoped_barriers_mode_for_test(
                barrier_stats::ScopedBarriersMode::Full,
            );
            bind::mark_uav_dirty(list_ptr);
            spy_allow.store(false, Ordering::Release);
            resource_barrier_x(list_ptr, 1, &uav_null);
            spy_allow.store(true, Ordering::Release);
            assert_eq!(std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap()), vec![uav_null]);
            assert!(bind::last_global_barrier(list_ptr).is_none());

            let elided_before = barrier_stats::uav_null_elided_clean_thread_total();
            uav_barrier_x(list_ptr, 1, (&copy_grp as *const D3D12_BARRIER_GROUP).cast::<c_void>());
            assert_eq!(barrier_stats::uav_null_elided_clean_thread_total(), elided_before);
            assert_eq!(std::mem::take(&mut *recorded.lock().unwrap()).len(), 1);

            on_release(list_ptr as usize);
            bind::forget(list_ptr);
        }
    }

    /// Regression test for `#2154` `CopyDest` `GpuWrite` materialization:
    /// `CopyResource`, `CopyTextureRegion`, `ResolveSubresource`, and `ResolveSubresourceRegion`
    /// materializing a deferred destination texture MUST use `MaterializeWhy::GpuWrite` so neither
    /// `whole_upload_due` nor `pending = true` is set even when `level_pages` is off (ensuring a
    /// subsequent `refresh` never overwrites copy/resolve results with stale CPU memory), while a
    /// control deferred texture materialized with `MaterializeWhy::Copy` (`map_all = true`) DOES
    /// set `whole_upload_due` and requeue `pending = true`.
    #[test]
    fn copy_resource_destination_materializes_as_gpu_write_without_requeue_when_level_pages_off() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };

        let _vram_guard = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        #[repr(C)]
        struct FakeCopyList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            copied: Mutex<Vec<(usize, usize)>>,
            regions: Mutex<Vec<(usize, usize)>>,
            resolves: Mutex<Vec<(usize, usize)>>,
            resolve_regions: Mutex<Vec<(usize, usize)>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeCopyList)).ty
        }
        unsafe extern "system" fn fake_copy_resource(this: *mut c_void, dst: usize, src: usize) {
            (*(this as *const FakeCopyList)).copied.lock().unwrap().push((dst, src));
        }
        unsafe extern "system" fn fake_copy_texture_region(
            this: *mut c_void,
            dst: *const D3D12_TEXTURE_COPY_LOCATION,
            _x: u32,
            _y: u32,
            _z: u32,
            src: *const D3D12_TEXTURE_COPY_LOCATION,
            _bx: *const D3D12_BOX,
        ) {
            let d: usize = transmute_copy(&(*dst).pResource);
            let s: usize = transmute_copy(&(*src).pResource);
            (*(this as *const FakeCopyList)).regions.lock().unwrap().push((d, s));
        }
        unsafe extern "system" fn fake_resolve_subresource(
            this: *mut c_void,
            dst: usize,
            _dst_sub: u32,
            src: usize,
            _src_sub: u32,
            _fmt: i32,
        ) {
            (*(this as *const FakeCopyList)).resolves.lock().unwrap().push((dst, src));
        }
        unsafe extern "system" fn fake_resolve_subresource_region(
            this: *mut c_void,
            dst: usize,
            _dst_sub: u32,
            _x: u32,
            _y: u32,
            src: usize,
            _src_sub: u32,
            _rect: *const windows::Win32::Foundation::RECT,
            _fmt: i32,
            _mode: i32,
        ) {
            (*(this as *const FakeCopyList)).resolve_regions.lock().unwrap().push((dst, src));
        }

        let mut orig_vt = [0usize; 72];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_COPY_RESOURCE] = fake_copy_resource as usize;
        orig_vt[PC_COPY_TEXTURE_REGION] = fake_copy_texture_region as usize;
        orig_vt[PC_RESOLVE_SUBRESOURCE] = fake_resolve_subresource as usize;
        orig_vt[PC_RESOLVE_SUBRESOURCE_REGION] = fake_resolve_subresource_region as usize;
        let mut ext_vt = [0usize; 73];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);

        let mut list_obj = FakeCopyList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            copied: Mutex::new(Vec::new()),
            regions: Mutex::new(Vec::new()),
            resolves: Mutex::new(Vec::new()),
            resolve_regions: Mutex::new(Vec::new()),
        };
        let list_ptr = (&mut list_obj as *mut FakeCopyList).cast::<c_void>();

        let prev_level = vram::LEVEL_PAGES_FOR_TEST.swap(true, Ordering::SeqCst);
        let prev_deferred = vram::DEFERRED_LAZY_FOR_TEST.swap(true, Ordering::SeqCst);
        struct Reset(bool, bool);
        impl Drop for Reset {
            fn drop(&mut self) {
                vram::LEVEL_PAGES_FOR_TEST.store(self.0, Ordering::SeqCst);
                vram::DEFERRED_LAZY_FOR_TEST.store(self.1, Ordering::SeqCst);
            }
        }
        let _reset = Reset(prev_level, prev_deferred);

        unsafe {
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
                return crate::gpu::recomp::runner::skip_test("no DXGI factory");
            };
            let Some(adapter) = crate::gpu::adapter::for_test(&factory) else {
                return crate::gpu::recomp::runner::skip_test("no adapter");
            };
            if adapter
                .GetDesc1()
                .is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0)
            {
                return crate::gpu::recomp::runner::skip_test("software adapter");
            }
            let mut dev: Option<ID3D12Device> = None;
            let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
            let Some(dev) = dev else {
                return crate::gpu::recomp::runner::skip_test("no D3D12 device");
            };
            let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            if dev
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS,
                    &mut opts as *mut _ as *mut c_void,
                    std::mem::size_of_val(&opts) as u32,
                )
                .is_err()
                || opts.ResourceHeapTier.0 < 2
                || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
            {
                return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
            }
            real::adopt(dev.as_raw(), real::Kind::Device);
            vram::sweep_idle_pages_for_test(dev.as_raw() as usize);

            // 512x512 RGBA8, 10 mips, 64 KiB tiled blocks.
            let mut d = [0u8; 56];
            d[0..4].copy_from_slice(&3u32.to_le_bytes()); // Texture2D
            d[16..24].copy_from_slice(&512u64.to_le_bytes());
            d[24..28].copy_from_slice(&512u32.to_le_bytes());
            d[28..30].copy_from_slice(&1u16.to_le_bytes());
            d[30..32].copy_from_slice(&10u16.to_le_bytes());
            d[32..36].copy_from_slice(&28u32.to_le_bytes()); // R8G8B8A8_UNORM
            d[36..40].copy_from_slice(&1u32.to_le_bytes()); // SampleDesc.Count = 1
            d[44..48].copy_from_slice(&0x109u32.to_le_bytes());
            let tex = crate::hle::xg::Texture::new(&d).unwrap();
            let span = (tex.size() as usize).next_multiple_of(0x1_0000);
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;

            let mut allocs = Vec::new();
            let mut make_deferred = || -> ID3D12Resource {
                let mem = VirtualAlloc(std::ptr::null(), span, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
                assert_ne!(mem, 0);
                allocs.push(mem);
                let mut raw = std::ptr::null_mut();
                let hr = crate::hle::d3d12x::device_x::create_placed_resource_x(
                    dev.as_raw(),
                    mem as u64,
                    d.as_ptr(),
                    D3D12_RESOURCE_STATE_COMMON.0 as u32,
                    std::ptr::null(),
                    riid,
                    &mut raw,
                );
                assert!(hr >= 0 && !raw.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
                let res = ID3D12Resource::from_raw(raw);
                let key = res.as_raw() as usize;
                assert!(vram::is_deferred(key), "texture must start deferred");
                crate::hle::d3d12x::title_textures::clear_pending_for_test(key);
                assert!(!crate::hle::d3d12x::title_textures::is_pending_for_test(key));
                res
            };

            let dst_copy_res = make_deferred();
            let dst_copy_region = make_deferred();
            let dst_resolve = make_deferred();
            let dst_resolve_region = make_deferred();
            let src_res = make_deferred();
            let ctrl_copy_why = make_deferred();

            let dst_copy_res_k = dst_copy_res.as_raw() as usize;
            let dst_copy_region_k = dst_copy_region.as_raw() as usize;
            let dst_resolve_k = dst_resolve.as_raw() as usize;
            let dst_resolve_region_k = dst_resolve_region.as_raw() as usize;
            let src_k = src_res.as_raw() as usize;
            let ctrl_k = ctrl_copy_why.as_raw() as usize;

            // Turn `level_pages` OFF before copy/resolve calls materialize the deferred targets.
            vram::LEVEL_PAGES_FOR_TEST.store(false, Ordering::SeqCst);
            on_create(list_ptr, 0xC091_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

            copy_resource_x(list_ptr, dst_copy_res_k, src_k);
            let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: transmute_copy(&dst_copy_region),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: transmute_copy(&src_res),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            copy_texture_region_x(list_ptr, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
            std::mem::forget((dst_loc, src_loc));
            resolve_subresource_x(list_ptr, dst_resolve_k, 0, src_k, 0, 28);
            resolve_subresource_region_x(list_ptr, dst_resolve_region_k, 0, 0, 0, src_k, 0, std::ptr::null(), 28, 0);

            assert_ne!(list_obj.copied.lock().unwrap()[0].0, dst_copy_res_k);
            assert_ne!(list_obj.regions.lock().unwrap()[0].0, dst_copy_region_k);
            assert_ne!(list_obj.resolves.lock().unwrap()[0].0, dst_resolve_k);
            assert_ne!(list_obj.resolve_regions.lock().unwrap()[0].0, dst_resolve_region_k);

            // All 4 copy/resolve destinations use `MaterializeWhy::GpuWrite`: MUST NOT set
            // `whole_upload_due` or requeue `pending = true` even when `level_pages` is off!
            for (label, k) in [
                ("CopyResource dst", dst_copy_res_k),
                ("CopyTextureRegion dst", dst_copy_region_k),
                ("ResolveSubresource dst", dst_resolve_k),
                ("ResolveSubresourceRegion dst", dst_resolve_region_k),
            ] {
                assert!(!vram::deferred_upload_whole(k), "{label} must NOT set whole_upload_due");
                assert!(
                    !crate::hle::d3d12x::title_textures::is_pending_for_test(k),
                    "{label} must NOT requeue pending upload"
                );
            }

            // Control: `MaterializeWhy::Copy` with `map_all = true` DOES set `whole_upload_due`
            // and requeue `pending = true` (proving the regression test discriminates `Copy` vs `GpuWrite`).
            let ctrl_real = vram::materialize_deferred_raw_or_self(ctrl_k, true, vram::MaterializeWhy::Copy);
            assert_ne!(ctrl_real, ctrl_k);
            assert!(vram::deferred_upload_whole(ctrl_k));
            assert!(crate::hle::d3d12x::title_textures::is_pending_for_test(ctrl_k));

            on_release(list_ptr as usize);
            bind::forget(list_ptr);
            let look = crate::hle::d3d12x::title_textures::hold_refresh_for_test();
            drop((dst_copy_res, dst_copy_region, dst_resolve, dst_resolve_region, src_res, ctrl_copy_why));
            drop(look);
            vram::sweep_idle_pages_for_test(dev.as_raw() as usize);
            for p in allocs {
                VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
            }
        }
    }

    /// Item 3 (P6): Under `UCL_SCOPED_BARRIERS=1` + Enhanced Barriers, a texture UAV transition
    /// whose `TexAliasScope` is `TextureOnlyAlias` (e.g. shared `PAGES` `users > 1` with zero
    /// overlapping console buffers) emits `texture_only_alias_global_barrier` (omitting
    /// `INDEX_INPUT`, `VERTEX_BUFFER`, `CONSTANT_BUFFER`, `INDIRECT`, and `RAYTRACING`) and
    /// increments `tex_alias` instead of emitting a full UMA global barrier, whereas adding an
    /// overlapping console buffer (`MayAliasBuffer`) fails closed to a full UMA global barrier.
    #[test]
    fn scoped_texture_only_alias_emits_narrow_texture_global_and_fails_closed_on_buffer_overlap() {
        if isolated_alias_fixture() { return; }
        use std::sync::{Arc, Mutex};
        use crate::hle::d3d12x::{barrier_stats, bind, vram};
        use super::enhanced_barriers;

        #[repr(C)]
        struct FakeDirectList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeDirectList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeDirectList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }

        unsafe {
            let _vram_lock = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return;
            }
            let Some(dev) = dev else { return };
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut tex_opt: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut tex_opt,
            )
            .expect("create test 2D UAV texture");
            let tex = tex_opt.unwrap();
            let tex_raw = tex.as_raw() as usize;

            let mut orig_vt = [0usize; 64];
            orig_vt[PC_GET_TYPE] = fake_get_type as usize;
            orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
            let mut ext_vt = [0usize; 65];
            ext_vt[0] = orig_vt.as_ptr() as usize;
            ext_vt[1..].copy_from_slice(&orig_vt);
            let mut list_obj = FakeDirectList {
                vt: ext_vt.as_ptr().add(1),
                ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                legacy_barriers: Mutex::new(Vec::new()),
            };
            let list_ptr = (&mut list_obj as *mut FakeDirectList).cast::<c_void>();
            on_create(list_ptr, 0x7E41_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

            let tex_va = 0x7E41_0000_0000usize;
            let _pages_guard = vram::register_test_page_target_for_unaliased(tex_raw, tex_va, 2);
            assert_eq!(vram::texture_alias_scope(tex_raw), vram::TexAliasScope::TextureOnlyAlias);

            let recorded: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
            let rec_cb = recorded.clone();
            let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
                let mut out = rec_cb.lock().unwrap();
                for g in groups {
                    if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                        out.push(*g.Anonymous.pGlobalBarriers);
                    }
                }
                true
            });
            let _on = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
            let _mode = barrier_stats::set_scoped_barriers_mode_for_test(
                barrier_stats::ScopedBarriersMode::Full,
            );
            let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(false);

            let uav_to_srv = [[
                0u32,
                0,
                tex_raw as u32,
                (tex_raw as u64 >> 32) as u32,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                UNORDERED_ACCESS,
                0x80, // PIXEL_SHADER_RESOURCE
                0,
            ]];

            // 1. Clean RT/DS on DIRECT (`rt_ds_dirty == false`, compute/UAV work dirty) ->
            //    emits narrow `texture_only_alias_global_barrier(true)` (no UMA buffer stages).
            bind::reset_uav_dirty(list_ptr);
            bind::clear_rt_ds_dirty(list_ptr);
            let tex_alias_before = barrier_stats::uav_scoped_tex_alias_total();
            resource_barrier_x(list_ptr, 1, uav_to_srv.as_ptr());
            let tex_alias_after = barrier_stats::uav_scoped_tex_alias_total();
            assert!(
                tex_alias_after > tex_alias_before,
                "TextureOnlyAlias transition must increment tex_alias counter"
            );
            let gbs = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(gbs.len(), 1, "expected 1 narrow texture-only global barrier");
            let expected = enhanced_barriers::texture_only_alias_global_barrier(true);
            assert_eq!(gbs[0], expected);
            assert!(
                !enhanced_barriers::flushes_uma_buffer_scopes(&gbs[0], true),
                "texture-only barrier must NOT flush UMA buffer stages (INDEX_INPUT/VB/IB/CB/INDIRECT/RT)"
            );

            // 2. Dirty RT/DS on DIRECT -> TextureOnlyAlias promotes legally to `full_global_barrier()`
            //    so aliased RT/DS writes are always flushed without illegal layout-exclusive mixing.
            bind::mark_rt_ds_dirty(list_ptr);
            resource_barrier_x(list_ptr, 1, uav_to_srv.as_ptr());
            let gbs_rt = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(gbs_rt.len(), 1);
            assert!(
                enhanced_barriers::is_full_global_sync(&gbs_rt[0]),
                "TextureOnlyAlias with rt_ds_dirty on DIRECT must promote to full_global_barrier(), got {:?}",
                gbs_rt[0]
            );
            assert!(!bind::is_rt_ds_dirty(list_ptr));

            // 2b. Slot #146 regression (`#2204`): with clean elision ON, `rt_ds_dirty == true` and
            //     `uma_uav_dirty == false` (RT write followed by UMA-only flush), a scoped-only
            //     #146 TextureOnlyAlias UAV texture barrier MUST NOT be elided — it must emit the
            //     promoted `full_global_barrier()` and clear `rt_ds_dirty`.
            {
                let _elide_on = barrier_stats::set_elide_clean_uav_barriers_for_test(true);
                let uav_tex_barrier = D3D12_TEXTURE_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    LayoutBefore: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                    LayoutAfter: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                    pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
                    Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                        IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        NumMipLevels: 0,
                        FirstArraySlice: 0,
                        NumArraySlices: 0,
                        FirstPlane: 0,
                        NumPlanes: 0,
                    },
                    Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
                };
                let grp_uav = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_TEXTURE,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pTextureBarriers: &uav_tex_barrier,
                    },
                };
                bind::mark_rt_ds_dirty(list_ptr);
                bind::clear_uma_uav_dirty(list_ptr);
                assert!(bind::is_rt_ds_dirty(list_ptr) && !bind::is_uma_uav_dirty(list_ptr));
                let elide_before = barrier_stats::uav_null_elided_clean_thread_total();
                uav_barrier_x(list_ptr, 1, (&grp_uav as *const D3D12_BARRIER_GROUP).cast::<c_void>());
                assert_eq!(
                    barrier_stats::uav_null_elided_clean_thread_total(),
                    elide_before,
                    "#146 TextureOnlyAlias MUST NOT elide promoted full_global_barrier when rt_ds_dirty && !uma_uav_dirty"
                );
                let gbs_146 = std::mem::take(&mut *recorded.lock().unwrap());
                assert_eq!(gbs_146.len(), 1, "expected promoted full_global_barrier from #146");
                assert!(
                    enhanced_barriers::is_full_global_sync(&gbs_146[0]),
                    "#146 TextureOnlyAlias with rt_ds_dirty && !uma_uav_dirty must emit full_global_barrier(), got {:?}",
                    gbs_146[0]
                );
                assert!(!bind::is_rt_ds_dirty(list_ptr));
                let mut drop_uav = uav_tex_barrier;
                std::mem::ManuallyDrop::drop(&mut drop_uav.pResource);
            }

            // 3. Adding an overlapping console buffer flips scope to `MayAliasBuffer` -> fails closed
            //    to a UMA-buffer-covering global barrier even with `rt_ds_dirty == false`.
            bind::reset_uav_dirty(list_ptr);
            bind::clear_rt_ds_dirty(list_ptr);
            let fake_buf = 0x7E41_B0FF_0001usize;
            crate::hle::d3d12x::real::note_test_late_release_uma_buffer(fake_buf, tex_va, 0x1_0000);
            assert_eq!(vram::texture_alias_scope(tex_raw), vram::TexAliasScope::MayAliasBuffer);
            resource_barrier_x(list_ptr, 1, uav_to_srv.as_ptr());
            let gbs2 = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(gbs2.len(), 1, "MayAliasBuffer must emit full UMA global barrier");
            assert!(
                enhanced_barriers::flushes_uma_buffer_scopes(&gbs2[0], true),
                "MayAliasBuffer fallback barrier MUST flush all UMA buffer scopes, got {:?}",
                gbs2[0]
            );
            crate::hle::d3d12x::real::forget_late_release_uma_buffer(fake_buf);

            on_release(list_ptr as usize);
            bind::forget(list_ptr);
        }
    }

    /// Regression A: a fresh, reset, or split `DIRECT` command list must fail closed with
    /// `rt_ds_dirty == true` across command-list boundaries so the first `TextureOnlyAlias` or
    /// `#26 UAV(NULL)` barrier promotes to `full_global_barrier()` (clearing `rt_ds_dirty`),
    /// after which subsequent `TextureOnlyAlias` barriers emit the narrow texture-only global.
    #[test]
    fn fresh_reset_and_split_direct_list_fails_closed_rt_ds_dirty_across_cl_boundaries() {
        if isolated_alias_fixture() { return; }
        use std::sync::{Arc, Mutex};
        use crate::hle::d3d12x::{barrier_stats, bind, vram};
        use super::enhanced_barriers;

        #[repr(C)]
        struct FakeDirectList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeDirectList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeDirectList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }
        #[repr(C)]
        struct FakeTex {
            vt: *const usize,
        }
        unsafe extern "system" fn fake_addref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn fake_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn fake_get_desc(
            _: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            });
            out
        }

        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);
        let mut list_a = FakeDirectList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let mut list_b = FakeDirectList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let ptr_a = (&mut list_a as *mut FakeDirectList).cast::<c_void>();
        let ptr_b = (&mut list_b as *mut FakeDirectList).cast::<c_void>();

        let mut tex_vt = Box::new([0usize; 16]);
        tex_vt[1] = fake_addref as usize;
        tex_vt[2] = fake_release as usize;
        tex_vt[10] = fake_get_desc as usize;
        let tex_obj = Box::new(FakeTex { vt: tex_vt.as_ptr() });
        let tex_raw = &*tex_obj as *const FakeTex as usize;

        let recorded: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
        let rec_cb = recorded.clone();
        let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
            let mut out = rec_cb.lock().unwrap();
            for g in groups {
                if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                    out.push(unsafe { *g.Anonymous.pGlobalBarriers });
                }
            }
            true
        });
        let _on = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
        let _mode = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Full,
        );
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(false);

        let uav_to_srv = [[
            0u32,
            0,
            tex_raw as u32,
            (tex_raw as u64 >> 32) as u32,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            UNORDERED_ACCESS,
            0x80, // PIXEL_SHADER_RESOURCE
            0,
        ]];
        let uav_null = [[2u32, 0, 0, 0, 0, 0, 0, 0]];

        unsafe {
            let _vram_lock = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _pages_guard =
                vram::register_test_page_target_for_unaliased(tex_raw, 0x7E42_0000_0000, 2);
            assert_eq!(vram::texture_alias_scope(tex_raw), vram::TexAliasScope::TextureOnlyAlias);

            // 1. Fresh DIRECT list (`on_create` + `bind::reset`): starts with `rt_ds_dirty == true`.
            on_create(ptr_a, 0x7E42_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
            bind::reset(ptr_a, 0, 0);
            assert!(
                bind::is_rt_ds_dirty(ptr_a),
                "fresh DIRECT list must start fail-closed with rt_ds_dirty == true"
            );

            // First TextureOnlyAlias promotes to `full_global_barrier()` and clears `rt_ds_dirty`.
            resource_barrier_x(ptr_a, 1, uav_to_srv.as_ptr());
            let first = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(first.len(), 1);
            assert!(
                enhanced_barriers::is_full_global_sync(&first[0]),
                "first TextureOnlyAlias on fresh DIRECT list must promote to full_global_barrier(), got {:?}",
                first[0]
            );
            assert!(
                !bind::is_rt_ds_dirty(ptr_a),
                "promoted full_global_barrier() must clear rt_ds_dirty"
            );

            // Second TextureOnlyAlias (with only compute/UAV dirty) emits narrow texture-only global.
            bind::mark_uav_dirty(ptr_a);
            assert!(!bind::is_rt_ds_dirty(ptr_a));
            resource_barrier_x(ptr_a, 1, uav_to_srv.as_ptr());
            let second = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(second, vec![enhanced_barriers::texture_only_alias_global_barrier(true)]);

            // 2. Resetting the DIRECT list restores `rt_ds_dirty == true` fail-closed.
            bind::reset(ptr_a, 0, 0);
            assert!(
                bind::is_rt_ds_dirty(ptr_a),
                "reset DIRECT list must restore rt_ds_dirty == true"
            );

            // 3. Splitting onto a destination DIRECT list (`prepare_split` + `install_prepared_split`)
            //    leaves `rt_ds_dirty == true` even if cleared in between.
            on_create(ptr_b, 0x7E42_0002, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
            bind::reset(ptr_b, 0, 0);
            bind::clear_uav_dirty(ptr_b);
            assert!(!bind::is_rt_ds_dirty(ptr_b));
            let prepared = bind::prepare_split(ptr_a, ptr_b, 0);
            assert!(
                bind::is_rt_ds_dirty(ptr_b),
                "prepare_split must reset destination rt_ds_dirty == true"
            );
            bind::clear_rt_ds_dirty(ptr_b);
            bind::install_prepared_split(prepared);
            assert!(
                bind::is_rt_ds_dirty(ptr_b),
                "install_prepared_split must store destination rt_ds_dirty == true"
            );

            // 4. Fresh `#26 UAV(NULL)` after create/reset on DIRECT promotes to `full_global_barrier()`.
            bind::reset(ptr_b, 0, 0);
            resource_barrier_x(ptr_b, 1, uav_null.as_ptr());
            let uav_gbs = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(uav_gbs.len(), 1);
            assert!(
                enhanced_barriers::is_full_global_sync(&uav_gbs[0]),
                "#26 UAV(NULL) on fresh DIRECT list must emit full_global_barrier(), got {:?}",
                uav_gbs[0]
            );
            assert!(!bind::is_rt_ds_dirty(ptr_b));

            super::super::super::barrier_groups::forget(tex_raw);
            on_release(ptr_a as usize);
            on_release(ptr_b as usize);
            bind::forget(ptr_a);
            bind::forget(ptr_b);
        }
    }

    #[test]
    fn castable_force_full_sync_counter_tracks_causes_and_formats_interval_delta() {
        let before_thread = castable_force_full_sync_thread_snapshot();
        let before_global = CASTABLE_FORCE_FULL_SYNC_COUNT.load(Ordering::Relaxed);

        note_castable_force_full_sync(CastableForceFullSyncCause::SkipFallback);
        note_castable_force_full_sync(CastableForceFullSyncCause::SkipFallback);
        note_castable_force_full_sync(CastableForceFullSyncCause::BatchConflict);
        note_castable_force_full_sync(CastableForceFullSyncCause::EmitFallback);
        note_castable_force_full_sync(CastableForceFullSyncCause::EmitManyFallback);
        note_castable_force_full_sync(CastableForceFullSyncCause::AliasCollapse);

        let after_thread = castable_force_full_sync_thread_snapshot();
        let after_global = CASTABLE_FORCE_FULL_SYNC_COUNT.load(Ordering::Relaxed);
        assert!(after_global >= before_global + 6);

        let delta = after_thread.delta_since(before_thread);
        assert_eq!(delta.total, 6);
        assert_eq!(delta.causes[CastableForceFullSyncCause::SkipFallback as usize], 2);
        assert_eq!(delta.causes[CastableForceFullSyncCause::BatchConflict as usize], 1);
        assert_eq!(delta.causes[CastableForceFullSyncCause::EmitFallback as usize], 1);
        assert_eq!(delta.causes[CastableForceFullSyncCause::EmitManyFallback as usize], 1);
        assert_eq!(delta.causes[CastableForceFullSyncCause::AliasCollapse as usize], 1);

        let line = format_castable_force_full_sync_line(2.0, delta, 42);
        assert_eq!(
            line,
            "D3D12.X: barrier_stats castable_force_full_sync: +6 (3.0/s over 2.00s, total=42) [skip=2 emit=1 emit_many=1 conflict=1 alias_collapse=1]"
        );
    }

    #[test]
    fn scoped_alias_barriers_env_and_fb_alias_breakdown_counter_format() {
        assert!(!parse_env_scoped_alias_barriers(None));
        assert!(!parse_env_scoped_alias_barriers(Some("")));
        assert!(!parse_env_scoped_alias_barriers(Some("0")));
        assert!(!parse_env_scoped_alias_barriers(Some("false")));
        assert!(!parse_env_scoped_alias_barriers(Some("off")));
        assert!(parse_env_scoped_alias_barriers(Some("1")));
        assert!(parse_env_scoped_alias_barriers(Some("true")));
        assert!(parse_env_scoped_alias_barriers(Some("ON")));
        assert!(parse_env_scoped_alias_barriers(Some("  True  ")));

        let before_thread = fb_alias_stats_thread_snapshot();
        let before_global = FbAliasStatsSnap::read();

        note_fb_alias_global(2);
        note_fb_alias_scoped(3);
        note_fb_alias_deduped(5);

        let after_thread = fb_alias_stats_thread_snapshot();
        let after_global = FbAliasStatsSnap::read();
        assert!(after_global.global >= before_global.global + 2);
        assert!(after_global.scoped >= before_global.scoped + 3);
        assert!(after_global.deduped >= before_global.deduped + 5);

        let delta = after_thread.delta_since(before_thread);
        assert_eq!(delta, FbAliasStatsSnap { global: 2, scoped: 3, deduped: 5 });
        assert_eq!(delta.total(), 10);
        assert_eq!(
            format_fb_alias_breakdown_line(2.0, delta),
            "D3D12.X: barrier_stats fb_alias_breakdown: +10 (5.0/s over 2.00s) [fb_alias_global=2 fb_alias_scoped=3 fb_alias_deduped=5]"
        );
    }

    #[test]
    fn scoped_alias_barriers_castable_emit_and_skip_scope_unaliased_and_tex_alias_while_preserving_rt_ds_hazards() {
        if isolated_alias_fixture() { return; }
        #[repr(C)]
        struct FakeDirectList {
            _vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeDirectList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeDirectList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }
        #[repr(C)]
        struct FakeTex {
            _vt: *const usize,
        }
        unsafe extern "system" fn fake_addref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn fake_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn fake_get_desc(
            _: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(28),
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            });
            out
        }

        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);
        let mut list_obj = FakeDirectList {
            _vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let list_ptr = (&mut list_obj as *mut FakeDirectList).cast::<c_void>();

        let mut tex_vt = Box::new([0usize; 16]);
        tex_vt[1] = fake_addref as usize;
        tex_vt[2] = fake_release as usize;
        tex_vt[10] = fake_get_desc as usize;
        let primary_obj = Box::new(FakeTex { _vt: tex_vt.as_ptr() });
        let alias_obj = Box::new(FakeTex { _vt: tex_vt.as_ptr() });
        let primary_raw = &*primary_obj as *const FakeTex as usize;
        let alias_raw = &*alias_obj as *const FakeTex as usize;
        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(28),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let va = 0x7E4A_0000_0000usize;

        let globals: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
        let g_cb = globals.clone();
        let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
            let mut out = g_cb.lock().unwrap();
            for g in groups {
                if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                    out.push(unsafe { *g.Anonymous.pGlobalBarriers });
                }
            }
            true
        });
        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
        let _mode = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Full,
        );
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(false);
        let _alias_opt = set_scoped_alias_barriers_for_test(Some(true));

        let lo_p = primary_raw as u32;
        let hi_p = (primary_raw as u64 >> 32) as u32;
        let lo_a = alias_raw as u32;
        let hi_a = (alias_raw as u64 >> 32) as u32;
        let all = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

        unsafe {
            let _vram_lock = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let pages_guard = vram::register_test_page_target_for_unaliased(primary_raw, va, 1);
            let alias_guard = vram::register_test_castable_alias(
                alias_raw,
                primary_raw,
                &tex_desc,
                DXGI_FORMAT(29),
                va,
            );
            super::super::super::barrier_groups::forget(primary_raw);
            super::super::super::barrier_groups::forget(alias_raw);
            on_create(list_ptr, 0x7E4A_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
            bind::clear_rt_ds_dirty(list_ptr);

            // 1. Move Unaliased primary COMMON -> PS_SRV, then transition alias with stale
            //    orig_before=UAV -> COPY_SOURCE: emits only PC transition (0 globals, 0 full syncs).
            let tr_init = [[0u32, 0, lo_p, hi_p, all, 0, 0x80, 0]];
            resource_barrier_x(list_ptr, 1, tr_init.as_ptr());
            let _ = std::mem::take(&mut *globals.lock().unwrap());
            let _ = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());

            let tr_stale_uav_to_copy = [[0u32, 0, lo_a, hi_a, all, UNORDERED_ACCESS, 0x800, 0]];
            let ffs_before = castable_force_full_sync_thread_snapshot();
            let fb_before = fb_alias_stats_thread_snapshot();
            bind::mark_uav_dirty(list_ptr);
            resource_barrier_x(list_ptr, 1, tr_stale_uav_to_copy.as_ptr());
            assert!(
                std::mem::take(&mut *globals.lock().unwrap()).is_empty(),
                "Unaliased non-UAV castable Emit must scope without global barrier"
            );
            assert_eq!(
                std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap()),
                vec![[0, 0, lo_p, hi_p, all, 0x80, 0x800, 0]]
            );
            assert_eq!(castable_force_full_sync_thread_snapshot().delta_since(ffs_before).total, 0);
            assert_eq!(
                fb_alias_stats_thread_snapshot().delta_since(fb_before),
                FbAliasStatsSnap { global: 0, scoped: 1, deduped: 0 }
            );

            // 2. Same read-only COPY_SOURCE target again (`Skip { need_uav_flush: true }`):
            //    Unaliased read-only Skip elides cleanly with 0 global and 0 legacy barriers.
            let ffs_before = castable_force_full_sync_thread_snapshot();
            let fb_before = fb_alias_stats_thread_snapshot();
            bind::mark_uav_dirty(list_ptr);
            resource_barrier_x(list_ptr, 1, tr_stale_uav_to_copy.as_ptr());
            assert!(std::mem::take(&mut *globals.lock().unwrap()).is_empty());
            assert!(std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap()).is_empty());
            assert_eq!(castable_force_full_sync_thread_snapshot().delta_since(ffs_before).total, 0);
            assert_eq!(
                fb_alias_stats_thread_snapshot().delta_since(fb_before),
                FbAliasStatsSnap { global: 0, scoped: 1, deduped: 0 }
            );

            // 3. Add an overlapping texture placement -> `TextureOnlyAlias`. Non-RT/DS castable
            //    Emit (UAV -> SRV) and Skip (UAV -> UAV) lower to narrow texture_only_alias global.
            let ext_raw = 0x7E4A_50E0usize;
            let _ = super::super::super::placements::placed_with_raw(
                ext_raw,
                va,
                va,
                (va, va + 0x1_0000),
                super::super::super::placements::Backing::Pages(0x7E4A_1000),
                super::super::super::placements::Kind::Sampled,
                &tex_desc,
            );
            assert_eq!(vram::texture_alias_scope(primary_raw), vram::TexAliasScope::TextureOnlyAlias);

            let tr_copy_to_uav = [[0u32, 0, lo_a, hi_a, all, 0x800, UNORDERED_ACCESS, 0]];
            resource_barrier_x(list_ptr, 1, tr_copy_to_uav.as_ptr());
            let _ = std::mem::take(&mut *globals.lock().unwrap());
            let _ = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());

            let tr_uav_to_srv = [[0u32, 0, lo_a, hi_a, all, UNORDERED_ACCESS, 0x80, 0]];
            let ffs_before = castable_force_full_sync_thread_snapshot();
            let fb_before = fb_alias_stats_thread_snapshot();
            bind::mark_uav_dirty(list_ptr);
            resource_barrier_x(list_ptr, 1, tr_uav_to_srv.as_ptr());
            assert_eq!(
                std::mem::take(&mut *globals.lock().unwrap()),
                vec![enhanced_barriers::texture_only_alias_global_barrier(true)]
            );
            assert_eq!(
                std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap()),
                vec![[0, 0, lo_p, hi_p, all, UNORDERED_ACCESS, 0x80, 0]]
            );
            assert_eq!(castable_force_full_sync_thread_snapshot().delta_since(ffs_before).total, 0);
            assert_eq!(
                fb_alias_stats_thread_snapshot().delta_since(fb_before),
                FbAliasStatsSnap { global: 0, scoped: 1, deduped: 0 }
            );

            let tr_srv_to_uav = [[0u32, 0, lo_a, hi_a, all, 0x80, UNORDERED_ACCESS, 0]];
            resource_barrier_x(list_ptr, 1, tr_srv_to_uav.as_ptr());
            let _ = std::mem::take(&mut *globals.lock().unwrap());
            let _ = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());

            let tr_uav_noop = [[0u32, 0, lo_a, hi_a, all, UNORDERED_ACCESS, UNORDERED_ACCESS, 0]];
            let ffs_before = castable_force_full_sync_thread_snapshot();
            let fb_before = fb_alias_stats_thread_snapshot();
            bind::mark_uav_dirty(list_ptr);
            resource_barrier_x(list_ptr, 1, tr_uav_noop.as_ptr());
            assert_eq!(
                std::mem::take(&mut *globals.lock().unwrap()),
                vec![enhanced_barriers::texture_only_alias_global_barrier(true)]
            );
            assert!(std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap()).is_empty());
            assert_eq!(castable_force_full_sync_thread_snapshot().delta_since(ffs_before).total, 0);
            assert_eq!(
                fb_alias_stats_thread_snapshot().delta_since(fb_before),
                FbAliasStatsSnap { global: 0, scoped: 1, deduped: 0 }
            );

            // 4. RT/DS hazard preservation: TextureOnlyAlias UAV -> RENDER_TARGET MUST escalate
            //    to `full_global_barrier()` (`castable_force_full_sync` EmitFallback).
            let tr_uav_to_rt = [[0u32, 0, lo_a, hi_a, all, UNORDERED_ACCESS, 0x4, 0]];
            let ffs_before = castable_force_full_sync_thread_snapshot();
            let fb_before = fb_alias_stats_thread_snapshot();
            bind::mark_uav_dirty(list_ptr);
            resource_barrier_x(list_ptr, 1, tr_uav_to_rt.as_ptr());
            let rt_gbs = std::mem::take(&mut *globals.lock().unwrap());
            assert_eq!(rt_gbs.len(), 1);
            assert!(
                enhanced_barriers::is_full_global_sync(&rt_gbs[0]),
                "TextureOnlyAlias UAV -> RT must emit full_global_barrier(), got {:?}",
                rt_gbs[0]
            );
            assert_eq!(
                std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap()),
                vec![[0, 0, lo_p, hi_p, all, UNORDERED_ACCESS, 0x4, 0]]
            );
            let ffs_delta = castable_force_full_sync_thread_snapshot().delta_since(ffs_before);
            assert_eq!(ffs_delta.causes[CastableForceFullSyncCause::EmitFallback as usize], 1);
            assert_eq!(
                fb_alias_stats_thread_snapshot().delta_since(fb_before),
                FbAliasStatsSnap { global: 1, scoped: 0, deduped: 0 }
            );

            // 5. `rt_ds_dirty == true` promotes even non-RT TextureOnlyAlias UAV -> SRV to full sync.
            let tr_rt_to_uav = [[0u32, 0, lo_a, hi_a, all, 0x4, UNORDERED_ACCESS, 0]];
            resource_barrier_x(list_ptr, 1, tr_rt_to_uav.as_ptr());
            let _ = std::mem::take(&mut *globals.lock().unwrap());
            let _ = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());
            bind::mark_rt_ds_dirty(list_ptr);
            resource_barrier_x(list_ptr, 1, tr_uav_to_srv.as_ptr());
            let promoted = std::mem::take(&mut *globals.lock().unwrap());
            assert_eq!(promoted.len(), 1);
            assert!(
                enhanced_barriers::is_full_global_sync(&promoted[0]),
                "rt_ds_dirty TextureOnlyAlias must promote to full_global_barrier(), got {:?}",
                promoted[0]
            );

            super::super::super::placements::gone(ext_raw);
            on_release(list_ptr as usize);
            bind::forget(list_ptr);
            super::super::super::barrier_groups::forget(primary_raw);
            super::super::super::barrier_groups::forget(alias_raw);
            drop(alias_guard);
            drop(pages_guard);
        }
    }

    #[test]
    fn scoped_alias_barriers_dedups_consecutive_redundant_alias_flushes_and_preserves_intervening_write_hazard() {
        if isolated_alias_fixture() { return; }
        #[repr(C)]
        struct FakeDirectList {
            _vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeDirectList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeDirectList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }
        #[repr(C)]
        struct FakeTex {
            _vt: *const usize,
        }
        unsafe extern "system" fn fake_addref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn fake_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn fake_get_desc(
            _: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(28),
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            });
            out
        }

        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);
        let mut list_obj = FakeDirectList {
            _vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let list_ptr = (&mut list_obj as *mut FakeDirectList).cast::<c_void>();

        let mut tex_vt = Box::new([0usize; 16]);
        tex_vt[1] = fake_addref as usize;
        tex_vt[2] = fake_release as usize;
        tex_vt[10] = fake_get_desc as usize;
        let primary_obj = Box::new(FakeTex { _vt: tex_vt.as_ptr() });
        let alias_obj = Box::new(FakeTex { _vt: tex_vt.as_ptr() });
        let primary_raw = &*primary_obj as *const FakeTex as usize;
        let alias_raw = &*alias_obj as *const FakeTex as usize;
        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(28),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let va = 0x7E4B_0000_0000usize;
        let fake_buf = 0x7E4B_B0FF_0001usize;

        let globals: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
        let g_cb = globals.clone();
        let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
            let mut out = g_cb.lock().unwrap();
            for g in groups {
                if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                    out.push(unsafe { *g.Anonymous.pGlobalBarriers });
                }
            }
            true
        });
        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
        let _mode = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Full,
        );
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(true);
        let _alias_opt = set_scoped_alias_barriers_for_test(Some(true));

        let lo_p = primary_raw as u32;
        let hi_p = (primary_raw as u64 >> 32) as u32;
        let lo_a = alias_raw as u32;
        let hi_a = (alias_raw as u64 >> 32) as u32;
        let all = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

        unsafe {
            let _vram_lock = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let pages_guard = vram::register_test_page_target_for_unaliased(primary_raw, va, 1);
            let alias_guard = vram::register_test_castable_alias(
                alias_raw,
                primary_raw,
                &tex_desc,
                DXGI_FORMAT(29),
                va,
            );
            super::super::super::barrier_groups::forget(primary_raw);
            super::super::super::barrier_groups::forget(alias_raw);
            real::note_test_late_release_uma_buffer(fake_buf, va, 0x1_0000);
            assert_eq!(vram::texture_alias_scope(primary_raw), vram::TexAliasScope::MayAliasBuffer);

            on_create(list_ptr, 0x7E4B_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
            bind::clear_rt_ds_dirty(list_ptr);

            // 1. Initial COMMON -> UAV on MayAliasBuffer emits full_global_barrier() and sets
            //    `last_global_barrier`.
            let tr_init_uav = [[0u32, 0, lo_a, hi_a, all, 0, UNORDERED_ACCESS, 0]];
            let fb_before = fb_alias_stats_thread_snapshot();
            bind::mark_uav_dirty(list_ptr);
            resource_barrier_x(list_ptr, 1, tr_init_uav.as_ptr());
            let g1 = std::mem::take(&mut *globals.lock().unwrap());
            assert_eq!(g1.len(), 1);
            assert!(enhanced_barriers::is_full_global_sync(&g1[0]));
            let _ = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());
            assert_eq!(
                fb_alias_stats_thread_snapshot().delta_since(fb_before),
                FbAliasStatsSnap { global: 1, scoped: 0, deduped: 0 }
            );

            // 2. Back-to-back redundant alias flush (UAV -> UAV Skip, then UAV -> SRV Emit) with
            //    ZERO intervening GPU work dedups cleanly while still emitting the legacy transition.
            let tr_uav_noop = [[0u32, 0, lo_a, hi_a, all, UNORDERED_ACCESS, UNORDERED_ACCESS, 0]];
            let fb_before = fb_alias_stats_thread_snapshot();
            resource_barrier_x(list_ptr, 1, tr_uav_noop.as_ptr());
            assert!(std::mem::take(&mut *globals.lock().unwrap()).is_empty());
            assert!(std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap()).is_empty());
            assert_eq!(
                fb_alias_stats_thread_snapshot().delta_since(fb_before),
                FbAliasStatsSnap { global: 0, scoped: 0, deduped: 1 }
            );

            let tr_uav_to_srv = [[0u32, 0, lo_a, hi_a, all, UNORDERED_ACCESS, 0x80, 0]];
            let fb_before = fb_alias_stats_thread_snapshot();
            resource_barrier_x(list_ptr, 1, tr_uav_to_srv.as_ptr());
            assert!(std::mem::take(&mut *globals.lock().unwrap()).is_empty());
            assert_eq!(
                std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap()),
                vec![[0, 0, lo_p, hi_p, all, UNORDERED_ACCESS, 0x80, 0]]
            );
            assert_eq!(
                fb_alias_stats_thread_snapshot().delta_since(fb_before),
                FbAliasStatsSnap { global: 0, scoped: 0, deduped: 1 }
            );

            // 3. Intervening GPU write invalidates `last_global_barrier`: pure UAV/SRV Emit MUST
            //    emit a fresh UMA global barrier (without forcing SYNC_ALL when !rt_ds_dirty).
            let tr_srv_to_uav = [[0u32, 0, lo_a, hi_a, all, 0x80, UNORDERED_ACCESS, 0]];
            let ffs_before = castable_force_full_sync_thread_snapshot();
            let fb_before = fb_alias_stats_thread_snapshot();
            bind::mark_uav_dirty(list_ptr);
            resource_barrier_x(list_ptr, 1, tr_srv_to_uav.as_ptr());
            let g3 = std::mem::take(&mut *globals.lock().unwrap());
            assert_eq!(g3.len(), 1);
            assert!(enhanced_barriers::flushes_uma_buffer_scopes(&g3[0], true));
            assert!(!enhanced_barriers::is_full_global_sync(&g3[0]));
            let _ = std::mem::take(&mut *list_obj.legacy_barriers.lock().unwrap());
            assert_eq!(castable_force_full_sync_thread_snapshot().delta_since(ffs_before).total, 0);
            assert_eq!(
                fb_alias_stats_thread_snapshot().delta_since(fb_before),
                FbAliasStatsSnap { global: 1, scoped: 0, deduped: 0 }
            );

            // 4. Weaker prior UMA global barrier MUST NOT dedup a subsequent stronger RT/DS
            //    `full_global_barrier()` even with zero intervening GPU work.
            let tr_uav_to_rt = [[0u32, 0, lo_a, hi_a, all, UNORDERED_ACCESS, 0x4, 0]];
            let ffs_before = castable_force_full_sync_thread_snapshot();
            let fb_before = fb_alias_stats_thread_snapshot();
            resource_barrier_x(list_ptr, 1, tr_uav_to_rt.as_ptr());
            let g4 = std::mem::take(&mut *globals.lock().unwrap());
            assert_eq!(g4.len(), 1);
            assert!(
                enhanced_barriers::is_full_global_sync(&g4[0]),
                "stronger RT/DS barrier must not be deduped by weaker UMA global barrier, got {:?}",
                g4[0]
            );
            assert_eq!(
                castable_force_full_sync_thread_snapshot()
                    .delta_since(ffs_before)
                    .causes[CastableForceFullSyncCause::EmitFallback as usize],
                1
            );
            assert_eq!(
                fb_alias_stats_thread_snapshot().delta_since(fb_before),
                FbAliasStatsSnap { global: 1, scoped: 0, deduped: 0 }
            );

            real::forget_late_release_uma_buffer(fake_buf);
            on_release(list_ptr as usize);
            bind::forget(list_ptr);
            super::super::super::barrier_groups::forget(primary_raw);
            super::super::super::barrier_groups::forget(alias_raw);
            drop(alias_guard);
            drop(pages_guard);
        }
    }

    #[test]
    fn scoped_alias_barriers_unknown_resource_fails_closed_and_unaliased_non_uav_tex_scopes() {
        if isolated_alias_fixture() { return; }
        #[repr(C)]
        struct FakeDirectList {
            _vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy_barriers: Mutex<Vec<[u32; 8]>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeDirectList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeDirectList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }
        #[repr(C)]
        struct FakeTex {
            _vt: *const usize,
        }
        unsafe extern "system" fn fake_addref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn fake_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn fake_get_desc_non_uav(
            _: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            });
            out
        }
        unsafe extern "system" fn fake_get_desc_uav(
            _: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            });
            out
        }

        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);
        let mut list_a = FakeDirectList {
            _vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let mut list_b = FakeDirectList {
            _vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let ptr_a = (&mut list_a as *mut FakeDirectList).cast::<c_void>();
        let ptr_b = (&mut list_b as *mut FakeDirectList).cast::<c_void>();

        let mut non_uav_vt = Box::new([0usize; 16]);
        non_uav_vt[1] = fake_addref as usize;
        non_uav_vt[2] = fake_release as usize;
        non_uav_vt[10] = fake_get_desc_non_uav as usize;
        let non_uav_obj = Box::new(FakeTex { _vt: non_uav_vt.as_ptr() });
        let non_uav_raw = &*non_uav_obj as *const FakeTex as usize;

        let mut uav_vt = Box::new([0usize; 16]);
        uav_vt[1] = fake_addref as usize;
        uav_vt[2] = fake_release as usize;
        uav_vt[10] = fake_get_desc_uav as usize;
        let unknown_obj = Box::new(FakeTex { _vt: uav_vt.as_ptr() });
        let unknown_raw = &*unknown_obj as *const FakeTex as usize;

        let globals: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
        let g_cb = globals.clone();
        let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
            let mut out = g_cb.lock().unwrap();
            for g in groups {
                if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                    out.push(unsafe { *g.Anonymous.pGlobalBarriers });
                }
            }
            true
        });
        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
        let _mode = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Full,
        );
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(true);
        let _alias_opt = set_scoped_alias_barriers_for_test(Some(true));

        let non_uav_bar = [[2u32, 0, non_uav_raw as u32, (non_uav_raw as u64 >> 32) as u32, 0, 0, 0, 0]];
        let unk_uav_bar = [[2u32, 0, unknown_raw as u32, (unknown_raw as u64 >> 32) as u32, 0, 0, 0, 0]];
        let unk_tr_bar = [[
            0u32,
            0,
            unknown_raw as u32,
            (unknown_raw as u64 >> 32) as u32,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            UNORDERED_ACCESS,
            0x80,
            0,
        ]];
        let other_buf = 0x7E4C_B0FF_0001usize;

        unsafe {
            let _vram_lock = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let pages_guard =
                vram::register_test_page_target_for_unaliased(non_uav_raw, 0x7E4C_0000_0000, 1);
            super::super::super::barrier_groups::forget(non_uav_raw);
            super::super::super::barrier_groups::forget(unknown_raw);
            assert_eq!(vram::texture_alias_scope(non_uav_raw), vram::TexAliasScope::Unaliased);
            assert_eq!(vram::texture_alias_scope(unknown_raw), vram::TexAliasScope::MayAliasBuffer);

            on_create(ptr_a, 0x7E4C_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
            on_create(ptr_b, 0x7E4C_0002, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
            bind::clear_rt_ds_dirty(ptr_a);
            bind::mark_uav_dirty(ptr_a);

            // 1. Unaliased non-UAV/non-RT/non-DS texture lowers to narrow texture_only_alias
            //    global barrier instead of failing closed to full UMA/global sync.
            let fb_before = fb_alias_stats_thread_snapshot();
            resource_barrier_x(ptr_a, 1, non_uav_bar.as_ptr());
            let tex_gb = enhanced_barriers::texture_only_alias_global_barrier(true);
            assert_eq!(std::mem::take(&mut *globals.lock().unwrap()), vec![tex_gb]);
            assert_eq!(
                fb_alias_stats_thread_snapshot().delta_since(fb_before),
                FbAliasStatsSnap { global: 0, scoped: 1, deduped: 0 }
            );

            // 2. A pending direct console-buffer write on an UNRELATED command list (`ptr_b`)
            //    must not block subsumed global dedup on `ptr_a`, while a pending write on `ptr_a`
            //    itself must block dedup.
            real::set_test_console_buffer(other_buf, Some((0x7E4C_1000_0000, 4096)));
            bind::mark_uav_dirty(ptr_b);
            note_pending_direct_console_buf_write(ptr_b, other_buf);
            resource_barrier_x(ptr_a, 1, non_uav_bar.as_ptr());
            assert!(
                std::mem::take(&mut *globals.lock().unwrap()).is_empty(),
                "unrelated list pending direct buf write must not block subsumed dedup on ptr_a"
            );
            note_pending_direct_console_buf_write(ptr_a, other_buf);
            assert!(
                !can_elide_subsumed_global_barrier(ptr_a, &tex_gb, true),
                "pending direct buf write on ptr_a itself must block subsumed dedup"
            );
            clear_pending_direct_console_buf_write(ptr_a);
            clear_pending_direct_console_buf_write(ptr_b);
            real::set_test_console_buffer(other_buf, None);

            // 3. Unknown texture resource MUST fail closed to global sync on both UAV and transition.
            bind::mark_rt_ds_dirty(ptr_a);
            let fb_before = fb_alias_stats_thread_snapshot();
            resource_barrier_x(ptr_a, 1, unk_uav_bar.as_ptr());
            let unk_g1 = std::mem::take(&mut *globals.lock().unwrap());
            assert_eq!(unk_g1.len(), 1);
            assert!(
                enhanced_barriers::is_full_global_sync(&unk_g1[0]),
                "unknown resource with rt_ds_dirty must fail closed to full_global_barrier(), got {:?}",
                unk_g1[0]
            );
            assert_eq!(
                fb_alias_stats_thread_snapshot().delta_since(fb_before),
                FbAliasStatsSnap { global: 1, scoped: 0, deduped: 0 }
            );

            bind::mark_uav_dirty(ptr_a);
            let fb_before = fb_alias_stats_thread_snapshot();
            resource_barrier_x(ptr_a, 1, unk_tr_bar.as_ptr());
            let unk_g2 = std::mem::take(&mut *globals.lock().unwrap());
            assert_eq!(unk_g2.len(), 1);
            assert!(enhanced_barriers::flushes_uma_buffer_scopes(&unk_g2[0], true));
            assert_eq!(std::mem::take(&mut *list_a.legacy_barriers.lock().unwrap()).len(), 1);
            assert_eq!(
                fb_alias_stats_thread_snapshot().delta_since(fb_before),
                FbAliasStatsSnap { global: 1, scoped: 0, deduped: 0 }
            );

            on_release(ptr_a as usize);
            on_release(ptr_b as usize);
            bind::forget(ptr_a);
            bind::forget(ptr_b);
            super::super::super::barrier_groups::forget(non_uav_raw);
            super::super::super::barrier_groups::forget(unknown_raw);
            drop(pages_guard);
        }
    }

    #[test]
    fn slot146_copy_barriers_direct_and_compute_with_device_support() {
        #[derive(Debug, Clone, PartialEq)]
        enum Ev {
            Global(D3D12_GLOBAL_BARRIER),
            Legacy([u32; 8]),
            Copy,
        }
        #[repr(C)]
        struct FakeList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            timeline: Arc<Mutex<Vec<Ev>>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeList)).timeline.lock().unwrap();
            for i in 0..n as usize {
                out.push(Ev::Legacy(p.add(i).read_unaligned()));
            }
        }
        unsafe extern "system" fn fake_copy_buffer_region(
            this: *mut c_void,
            _dst: usize,
            _dst_off: u64,
            _src: usize,
            _src_off: u64,
            _n: u64,
        ) {
            (*(this as *const FakeList)).timeline.lock().unwrap().push(Ev::Copy);
        }

        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        orig_vt[PC_COPY_BUFFER_REGION] = fake_copy_buffer_region as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);

        let timeline: Arc<Mutex<Vec<Ev>>> = Arc::new(Mutex::new(Vec::new()));
        let tl_spy = timeline.clone();
        let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
            let mut out = tl_spy.lock().unwrap();
            for g in groups {
                if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                    out.push(Ev::Global(unsafe { *g.Anonymous.pGlobalBarriers }));
                }
            }
            true
        });
        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
        let _dev = enhanced_barriers::set_device_enhanced_barriers_for_test(Some(true));
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(true);
        let _scoped = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Off,
        );

        let mk_buf_grp = |sb: D3D12_BARRIER_SYNC,
                          sa: D3D12_BARRIER_SYNC,
                          ab: D3D12_BARRIER_ACCESS,
                          aa: D3D12_BARRIER_ACCESS,
                          res: usize| {
            let bb = D3D12_BUFFER_BARRIER {
                SyncBefore: sb,
                SyncAfter: sa,
                AccessBefore: ab,
                AccessAfter: aa,
                pResource: unsafe { std::mem::transmute_copy(&res) },
                Offset: 0,
                Size: u64::MAX,
            };
            bb
        };
        let uav_to_uav = mk_buf_grp(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            0xDEAD_1001,
        );
        let uav_to_copy_src = mk_buf_grp(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_COPY_SOURCE,
            0xDEAD_1001,
        );
        let wrap_buf = |bb: &D3D12_BUFFER_BARRIER| D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: bb },
        };
        let is_legacy_uav_null = |ev: &Ev| matches!(ev, Ev::Legacy(w) if w[0] == 2 && w[2] == 0 && w[3] == 0);
        let direct_only_sync = (D3D12_BARRIER_SYNC_DRAW.0
            | D3D12_BARRIER_SYNC_INDEX_INPUT.0
            | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
            | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
            | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0
            | D3D12_BARRIER_SYNC_RENDER_TARGET.0
            | D3D12_BARRIER_SYNC_RESOLVE.0
            | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0) as u32;
        let direct_only_access = (D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
            | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
            | D3D12_BARRIER_ACCESS_RENDER_TARGET.0
            | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
            | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
            | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0
            | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0
            | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0
            | D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0) as u32;

        for ty in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            let mut list_obj = FakeList {
                vt: unsafe { ext_vt.as_ptr().add(1) },
                ty,
                timeline: timeline.clone(),
            };
            let list_ptr = (&mut list_obj as *mut FakeList).cast::<c_void>();
            let label = if ty == D3D12_COMMAND_LIST_TYPE_DIRECT { "DIRECT" } else { "COMPUTE" };

            unsafe {
                on_create(list_ptr, 0xCB01_0000 | (ty.0 as usize), 0, ty);

                // A. UCL_COPY_BARRIERS=1: write -> #146 UAV->UAV -> #146 UAV->COPY_SOURCE -> copy
                {
                    let _cb = barrier_stats::set_copy_barriers_for_test(Some(true));
                    let (em0, we0) = barrier_stats::copy_barriers_thread_totals();
                    timeline.lock().unwrap().clear();
                    bind::mark_uav_dirty(list_ptr);
                    let g1 = wrap_buf(&uav_to_uav);
                    let g2 = wrap_buf(&uav_to_copy_src);
                    uav_barrier_x(list_ptr, 1, (&g1 as *const D3D12_BARRIER_GROUP).cast());
                    uav_barrier_x(list_ptr, 1, (&g2 as *const D3D12_BARRIER_GROUP).cast());
                    copy_buffer_region_x(list_ptr, 0, 0, 0, 0, 16);
                    let evs = std::mem::take(&mut *timeline.lock().unwrap());
                    assert_eq!(evs.len(), 3, "{label}: expected [UAV(NULL), Global, Copy], got {evs:?}");
                    assert!(is_legacy_uav_null(&evs[0]), "{label}: first barrier must be UAV(NULL)");
                    let Ev::Global(gb) = evs[1] else {
                        panic!("{label}: second event must be D3D12_GLOBAL_BARRIER, got {:?}", evs[1]);
                    };
                    assert_eq!(evs[2], Ev::Copy, "{label}: copy-covering barrier must stand before copy");
                    assert!(
                        enhanced_barriers::is_full_global_sync(&gb)
                            || (((gb.SyncBefore.0 as u32)
                                & (D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
                                    | D3D12_BARRIER_SYNC_ALL_SHADING.0) as u32)
                                != 0
                                && ((gb.SyncAfter.0 as u32) & D3D12_BARRIER_SYNC_COPY.0 as u32) != 0
                                && ((gb.AccessBefore.0 as u32) & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32) != 0
                                && ((gb.AccessAfter.0 as u32) & D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32) != 0),
                        "{label}: global barrier must cover COMPUTE/UAV -> COPY/COPY_SOURCE, got {gb:?}"
                    );
                    if ty == D3D12_COMMAND_LIST_TYPE_COMPUTE {
                        assert_eq!(
                            (gb.SyncBefore.0 | gb.SyncAfter.0) as u32 & direct_only_sync,
                            0,
                            "COMPUTE list barrier must not contain direct-only sync bits: {gb:?}"
                        );
                        assert_eq!(
                            (gb.AccessBefore.0 | gb.AccessAfter.0) as u32 & direct_only_access,
                            0,
                            "COMPUTE list barrier must not contain direct-only access bits: {gb:?}"
                        );
                    }
                    let (em1, we1) = barrier_stats::copy_barriers_thread_totals();
                    assert_eq!((em1 - em0, we1 - we0), (1, 1), "{label}: emitted/would_elide mismatch");
                }

                // B. UCL_COPY_BARRIERS=0: exact same sequence elides the barrier (fails without fix).
                {
                    let _cb = barrier_stats::set_copy_barriers_for_test(Some(false));
                    let (em0, we0) = barrier_stats::copy_barriers_thread_totals();
                    let el0 = barrier_stats::uav_null_elided_clean_thread_total();
                    timeline.lock().unwrap().clear();
                    bind::mark_uav_dirty(list_ptr);
                    let g1 = wrap_buf(&uav_to_uav);
                    let g2 = wrap_buf(&uav_to_copy_src);
                    uav_barrier_x(list_ptr, 1, (&g1 as *const D3D12_BARRIER_GROUP).cast());
                    uav_barrier_x(list_ptr, 1, (&g2 as *const D3D12_BARRIER_GROUP).cast());
                    copy_buffer_region_x(list_ptr, 0, 0, 0, 0, 16);
                    let evs = std::mem::take(&mut *timeline.lock().unwrap());
                    assert_eq!(evs.len(), 2, "{label}: UCL_COPY_BARRIERS=0 must elide copy barrier, got {evs:?}");
                    assert!(is_legacy_uav_null(&evs[0]));
                    assert_eq!(evs[1], Ev::Copy);
                    let (em1, we1) = barrier_stats::copy_barriers_thread_totals();
                    assert_eq!((em1 - em0, we1 - we0), (0, 1));
                    assert_eq!(barrier_stats::uav_null_elided_clean_thread_total() - el0, 1);
                }

                // C. UCL_COPY_BARRIERS=1: UAV->UAV followed by UAV->UAV is STILL elided.
                {
                    let _cb = barrier_stats::set_copy_barriers_for_test(Some(true));
                    let (em0, we0) = barrier_stats::copy_barriers_thread_totals();
                    let el0 = barrier_stats::uav_null_elided_clean_thread_total();
                    timeline.lock().unwrap().clear();
                    bind::mark_uav_dirty(list_ptr);
                    let g1 = wrap_buf(&uav_to_uav);
                    uav_barrier_x(list_ptr, 1, (&g1 as *const D3D12_BARRIER_GROUP).cast());
                    uav_barrier_x(list_ptr, 1, (&g1 as *const D3D12_BARRIER_GROUP).cast());
                    let evs = std::mem::take(&mut *timeline.lock().unwrap());
                    assert_eq!(evs.len(), 1, "{label}: repeat UAV->UAV must stay elided, got {evs:?}");
                    assert!(is_legacy_uav_null(&evs[0]));
                    let (em1, we1) = barrier_stats::copy_barriers_thread_totals();
                    assert_eq!((em1 - em0, we1 - we0), (0, 0));
                    assert_eq!(barrier_stats::uav_null_elided_clean_thread_total() - el0, 1);
                }

                // D. Non-UAV / unknown scopes all emit a real global barrier after UAV(NULL).
                {
                    let _cb = barrier_stats::set_copy_barriers_for_test(Some(true));
                    let non_uav_entries = [
                        (
                            "UAV->COPY_DEST",
                            mk_buf_grp(
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_SYNC_COPY,
                                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                D3D12_BARRIER_ACCESS_COPY_DEST,
                                0xDEAD_1001,
                            ),
                        ),
                        (
                            "COPY_DEST->UAV",
                            mk_buf_grp(
                                D3D12_BARRIER_SYNC_COPY,
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_ACCESS_COPY_DEST,
                                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                0xDEAD_1001,
                            ),
                        ),
                        (
                            "UAV->INDIRECT_ARGUMENT",
                            mk_buf_grp(
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                                0xDEAD_1001,
                            ),
                        ),
                        (
                            "ACCESS_COMMON",
                            mk_buf_grp(
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_ACCESS_COMMON,
                                D3D12_BARRIER_ACCESS_COMMON,
                                0xDEAD_1001,
                            ),
                        ),
                        (
                            "unknown sync bit",
                            mk_buf_grp(
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_SYNC(0x0400_0000),
                                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                0xDEAD_1001,
                            ),
                        ),
                        (
                            "unknown access bit",
                            mk_buf_grp(
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                D3D12_BARRIER_ACCESS(0x0100_0000),
                                0xDEAD_1001,
                            ),
                        ),
                    ];
                    for (case, bb) in non_uav_entries {
                        let (em0, we0) = barrier_stats::copy_barriers_thread_totals();
                        timeline.lock().unwrap().clear();
                        bind::mark_uav_dirty(list_ptr);
                        let g1 = wrap_buf(&uav_to_uav);
                        let g2 = wrap_buf(&bb);
                        uav_barrier_x(list_ptr, 1, (&g1 as *const D3D12_BARRIER_GROUP).cast());
                        uav_barrier_x(list_ptr, 1, (&g2 as *const D3D12_BARRIER_GROUP).cast());
                        let evs = std::mem::take(&mut *timeline.lock().unwrap());
                        assert!(
                            evs.len() == 2 && is_legacy_uav_null(&evs[0]) && matches!(evs[1], Ev::Global(_)),
                            "{label} {case}: expected [UAV(NULL), Global], got {evs:?}"
                        );
                        let (em1, we1) = barrier_stats::copy_barriers_thread_totals();
                        assert_eq!((em1 - em0, we1 - we0), (1, 1), "{label} {case}: counter mismatch");
                    }
                    for (case, g2) in [
                        (
                            "unknown group type",
                            D3D12_BARRIER_GROUP {
                                Type: D3D12_BARRIER_TYPE(99),
                                NumBarriers: 1,
                                Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: std::ptr::null() },
                            },
                        ),
                        (
                            "unreadable pBufferBarriers",
                            D3D12_BARRIER_GROUP {
                                Type: D3D12_BARRIER_TYPE_BUFFER,
                                NumBarriers: 1,
                                Anonymous: D3D12_BARRIER_GROUP_0 {
                                    pBufferBarriers: 0x1000usize as *const D3D12_BUFFER_BARRIER,
                                },
                            },
                        ),
                    ] {
                        let (em0, we0) = barrier_stats::copy_barriers_thread_totals();
                        timeline.lock().unwrap().clear();
                        bind::mark_uav_dirty(list_ptr);
                        let g1 = wrap_buf(&uav_to_uav);
                        uav_barrier_x(list_ptr, 1, (&g1 as *const D3D12_BARRIER_GROUP).cast());
                        uav_barrier_x(list_ptr, 1, (&g2 as *const D3D12_BARRIER_GROUP).cast());
                        let evs = std::mem::take(&mut *timeline.lock().unwrap());
                        assert!(
                            evs.len() == 2 && is_legacy_uav_null(&evs[0]) && matches!(evs[1], Ev::Global(_)),
                            "{label} {case}: expected [UAV(NULL), Global], got {evs:?}"
                        );
                        let (em1, we1) = barrier_stats::copy_barriers_thread_totals();
                        assert_eq!((em1 - em0, we1 - we0), (1, 1), "{label} {case}: counter mismatch");
                    }
                }

                // E. Dirty list without prior UAV(NULL): emits once, duplicate is subsumed-elided.
                {
                    let _cb = barrier_stats::set_copy_barriers_for_test(Some(true));
                    let (em0, we0) = barrier_stats::copy_barriers_thread_totals();
                    let el0 = barrier_stats::uav_null_elided_clean_thread_total();
                    timeline.lock().unwrap().clear();
                    bind::mark_uav_dirty(list_ptr);
                    let g2 = wrap_buf(&uav_to_copy_src);
                    uav_barrier_x(list_ptr, 1, (&g2 as *const D3D12_BARRIER_GROUP).cast());
                    uav_barrier_x(list_ptr, 1, (&g2 as *const D3D12_BARRIER_GROUP).cast());
                    let evs = std::mem::take(&mut *timeline.lock().unwrap());
                    assert!(
                        evs.len() == 1 && matches!(evs[0], Ev::Global(_)),
                        "{label}: duplicate UAV->COPY_SOURCE after global barrier must subsume-elide, got {evs:?}"
                    );
                    let (em1, we1) = barrier_stats::copy_barriers_thread_totals();
                    assert_eq!((em1 - em0, we1 - we0), (1, 0));
                    assert_eq!(barrier_stats::uav_null_elided_clean_thread_total() - el0, 1);
                }

                on_release(list_ptr as usize);
                bind::forget(list_ptr);
            }
        }
    }

    #[test]
    fn slot146_copy_barriers_without_device_support_uses_real_buffer_transition() {
        #[derive(Debug, Clone, PartialEq)]
        enum Ev {
            Global,
            Legacy([u32; 8]),
            Copy,
        }
        #[repr(C)]
        struct FakeList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            timeline: Arc<Mutex<Vec<Ev>>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeList)).timeline.lock().unwrap();
            for i in 0..n as usize {
                out.push(Ev::Legacy(p.add(i).read_unaligned()));
            }
        }
        unsafe extern "system" fn fake_copy_buffer_region(
            this: *mut c_void,
            _dst: usize,
            _dst_off: u64,
            _src: usize,
            _src_off: u64,
            _n: u64,
        ) {
            (*(this as *const FakeList)).timeline.lock().unwrap().push(Ev::Copy);
        }
        #[repr(C)]
        struct FakeUavBuf {
            vt: *const usize,
        }
        unsafe extern "system" fn fake_get_desc(
            _this: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 4096,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            });
            out
        }

        let mut list_orig_vt = [0usize; 64];
        list_orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        list_orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        list_orig_vt[PC_COPY_BUFFER_REGION] = fake_copy_buffer_region as usize;
        let mut list_ext_vt = [0usize; 65];
        list_ext_vt[0] = list_orig_vt.as_ptr() as usize;
        list_ext_vt[1..].copy_from_slice(&list_orig_vt);

        let mut buf_vt = [0usize; 16];
        buf_vt[10] = fake_get_desc as usize;
        let fake_buf = FakeUavBuf { vt: buf_vt.as_ptr() };
        let fake_win = FakeUavBuf { vt: buf_vt.as_ptr() };
        let buf_raw = (&fake_buf as *const FakeUavBuf) as usize;
        let win_raw = (&fake_win as *const FakeUavBuf) as usize;
        const VA_BASE: usize = 0x5B00_0000;
        const VA_BUF: usize = VA_BASE + 0x1000;

        let timeline: Arc<Mutex<Vec<Ev>>> = Arc::new(Mutex::new(Vec::new()));
        let tl_spy = timeline.clone();
        let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, _groups| {
            tl_spy.lock().unwrap().push(Ev::Global);
            true
        });
        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
        let _dev = enhanced_barriers::set_device_enhanced_barriers_for_test(Some(false));
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(true);
        let _scoped = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Off,
        );
        let _win = set_scoped_uma_window_for_test(move |va, len| {
            (va >= VA_BASE && va.saturating_add(len) <= VA_BASE + 0x10000).then_some(win_raw)
        });

        let mk_buf_grp = |sb: D3D12_BARRIER_SYNC,
                          sa: D3D12_BARRIER_SYNC,
                          ab: D3D12_BARRIER_ACCESS,
                          aa: D3D12_BARRIER_ACCESS,
                          res: usize| D3D12_BUFFER_BARRIER {
            SyncBefore: sb,
            SyncAfter: sa,
            AccessBefore: ab,
            AccessAfter: aa,
            pResource: unsafe { std::mem::transmute_copy(&res) },
            Offset: 0,
            Size: u64::MAX,
        };
        let wrap_buf = |bb: &D3D12_BUFFER_BARRIER| D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: bb },
        };
        let is_legacy_uav_null = |ev: &Ev| matches!(ev, Ev::Legacy(w) if w[0] == 2 && w[2] == 0 && w[3] == 0);
        let tr_res = |w: &[u32; 8]| (w[2] as u64 | (w[3] as u64) << 32) as usize;

        for ty in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            let mut list_obj = FakeList {
                vt: unsafe { list_ext_vt.as_ptr().add(1) },
                ty,
                timeline: timeline.clone(),
            };
            let list_ptr = (&mut list_obj as *mut FakeList).cast::<c_void>();
            let label = if ty == D3D12_COMMAND_LIST_TYPE_DIRECT { "DIRECT" } else { "COMPUTE" };

            unsafe {
                on_create(list_ptr, 0xCB02_0000 | (ty.0 as usize), 0, ty);
                // Ensure the list has a `bind::STATES` entry (matching real draws/dispatches).
                bind::clear_uav_dirty(list_ptr);
                real::set_test_console_buffer(buf_raw, Some((VA_BUF, 4096)));
                let uav_to_uav = mk_buf_grp(
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    buf_raw,
                );

                // Check COPY_SOURCE (via UMA window), INDIRECT_ARGUMENT, and COPY_DEST.
                for (case, sa, aa, expected_state) in [
                    (
                        "COPY_SOURCE",
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32,
                    ),
                    (
                        "INDIRECT_ARGUMENT",
                        D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                        D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0 as u32,
                    ),
                    (
                        "COPY_DEST",
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_ACCESS_COPY_DEST,
                        D3D12_RESOURCE_STATE_COPY_DEST.0 as u32,
                    ),
                ] {
                    let _cb = barrier_stats::set_copy_barriers_for_test(Some(true));
                    timeline.lock().unwrap().clear();
                    bind::mark_uav_dirty(list_ptr);
                    let g1 = wrap_buf(&uav_to_uav);
                    let bb2 = mk_buf_grp(
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        sa,
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        aa,
                        buf_raw,
                    );
                    let g2 = wrap_buf(&bb2);
                    uav_barrier_x(list_ptr, 1, (&g1 as *const D3D12_BARRIER_GROUP).cast());
                    uav_barrier_x(list_ptr, 1, (&g2 as *const D3D12_BARRIER_GROUP).cast());
                    copy_buffer_region_x(list_ptr, 0, 0, 0, 0, 16);
                    let evs = std::mem::take(&mut *timeline.lock().unwrap());
                    assert_eq!(evs.len(), 5, "{label} {case}: expected [UAV(NULL), Tr(UAV->state), UAV(NULL), Tr(state->COMMON), Copy], got {evs:?}");
                    assert!(is_legacy_uav_null(&evs[0]));
                    assert!(!matches!(evs[1], Ev::Global) && !matches!(evs[3], Ev::Global));
                    let (Ev::Legacy(pre), Ev::Legacy(post)) = (&evs[1], &evs[3]) else {
                        panic!("{label} {case}: expected legacy transitions, got {evs:?}");
                    };
                    assert_eq!(pre[0], 0, "{label} {case}: pre barrier must be Transition");
                    assert!(is_legacy_uav_null(&evs[2]), "{label} {case}: first batch must pair UAV(NULL) with transitions");
                    assert_eq!(post[0], 0, "{label} {case}: post barrier must be Transition");
                    assert_eq!(tr_res(pre), win_raw);
                    assert_eq!(tr_res(post), win_raw);
                    assert_eq!((pre[5], pre[6]), (D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, expected_state));
                    assert_eq!((post[5], post[6]), (expected_state, D3D12_RESOURCE_STATE_COMMON.0 as u32));
                    assert_eq!(evs[4], Ev::Copy);
                }

                // Direct non-UMA UAV buffer resolves directly via GetDesc().
                {
                    real::set_test_console_buffer(buf_raw, None);
                    let _cb = barrier_stats::set_copy_barriers_for_test(Some(true));
                    timeline.lock().unwrap().clear();
                    bind::mark_uav_dirty(list_ptr);
                    let g1 = wrap_buf(&uav_to_uav);
                    let bb2 = mk_buf_grp(
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        buf_raw,
                    );
                    let g2 = wrap_buf(&bb2);
                    uav_barrier_x(list_ptr, 1, (&g1 as *const D3D12_BARRIER_GROUP).cast());
                    uav_barrier_x(list_ptr, 1, (&g2 as *const D3D12_BARRIER_GROUP).cast());
                    copy_buffer_region_x(list_ptr, 0, 0, 0, 0, 16);
                    let evs = std::mem::take(&mut *timeline.lock().unwrap());
                    assert_eq!(evs.len(), 5, "{label} direct-buf: got {evs:?}");
                    let (Ev::Legacy(pre), Ev::Legacy(post)) = (&evs[1], &evs[3]) else {
                        panic!("{label} direct-buf: expected legacy transitions");
                    };
                    assert!(is_legacy_uav_null(&evs[2]), "{label} direct-buf: first batch must pair UAV(NULL) with transitions");
                    assert_eq!(tr_res(pre), buf_raw);
                    assert_eq!(tr_res(post), buf_raw);
                    assert_eq!((pre[5], pre[6]), (D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32));
                    assert_eq!((post[5], post[6]), (D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32, D3D12_RESOURCE_STATE_COMMON.0 as u32));
                    assert_eq!(evs[4], Ev::Copy);
                }

                // UCL_COPY_BARRIERS=0 elides the fallback transition (proves test fails without fix).
                {
                    let _cb = barrier_stats::set_copy_barriers_for_test(Some(false));
                    timeline.lock().unwrap().clear();
                    bind::mark_uav_dirty(list_ptr);
                    let g1 = wrap_buf(&uav_to_uav);
                    let bb2 = mk_buf_grp(
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        buf_raw,
                    );
                    let g2 = wrap_buf(&bb2);
                    uav_barrier_x(list_ptr, 1, (&g1 as *const D3D12_BARRIER_GROUP).cast());
                    uav_barrier_x(list_ptr, 1, (&g2 as *const D3D12_BARRIER_GROUP).cast());
                    copy_buffer_region_x(list_ptr, 0, 0, 0, 0, 16);
                    let evs = std::mem::take(&mut *timeline.lock().unwrap());
                    assert_eq!(evs.len(), 2, "{label}: UCL_COPY_BARRIERS=0 must elide fallback transition, got {evs:?}");
                    assert!(is_legacy_uav_null(&evs[0]));
                    assert_eq!(evs[1], Ev::Copy);
                }

                real::set_test_console_buffer(buf_raw, None);
                on_release(list_ptr as usize);
                bind::forget(list_ptr);
            }
        }

        // Real D3D12 Close() validation smoke check on DIRECT and COMPUTE lists (if GPU/WARP available).
        if let Ok(dev) = crate::gpu::recomp::runner::device() {
            let mk_buf = |heap_ty: D3D12_HEAP_TYPE, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: 256,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: flags,
                    ..Default::default()
                };
                let mut out: Option<ID3D12Resource> = None;
                unsafe {
                    dev.CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: heap_ty, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut out,
                    )
                    .unwrap();
                }
                out.unwrap()
            };
            let src = mk_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            let dst = mk_buf(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let bb = mk_buf_grp(
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                src.as_raw() as usize,
            );
            let grp = wrap_buf(&bb);
            // Forward `ResourceBarrier` from an adopted-style shim (`ext_vt[0]` pointing to
            // `orig_vt`) to the real D3D12 command list's native `ResourceBarrier` slot, since
            // `pc()` expects `real::orig_fn(this, slot)` on `this`.
            #[repr(C)]
            struct RealForwardList {
                vt: *const usize,
                ty: D3D12_COMMAND_LIST_TYPE,
                inner: *mut c_void,
                forwarded: usize,
            }
            unsafe extern "system" fn fwd_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
                (*(this as *const RealForwardList)).ty
            }
            unsafe extern "system" fn fwd_resource_barrier(
                this: *mut c_void,
                n: u32,
                p: *const [u32; 8],
            ) {
                let shim = &mut *(this as *mut RealForwardList);
                shim.forwarded += n as usize;
                let inner = shim.inner;
                let native_vt = *(inner as *const *const usize);
                let f: unsafe extern "system" fn(*mut c_void, u32, *const [u32; 8]) =
                    std::mem::transmute(*native_vt.add(PC_RESOURCE_BARRIER));
                f(inner, n, p);
            }
            let mut fwd_orig_vt = [0usize; 64];
            fwd_orig_vt[PC_GET_TYPE] = fwd_get_type as usize;
            fwd_orig_vt[PC_RESOURCE_BARRIER] = fwd_resource_barrier as usize;
            let mut fwd_ext_vt = [0usize; 65];
            fwd_ext_vt[0] = fwd_orig_vt.as_ptr() as usize;
            fwd_ext_vt[1..].copy_from_slice(&fwd_orig_vt);

            let _cb = barrier_stats::set_copy_barriers_for_test(Some(true));
            for ty in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
                unsafe {
                    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
                    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
                    let mut shim = RealForwardList {
                        vt: fwd_ext_vt.as_ptr().add(1),
                        ty,
                        inner: list.as_raw(),
                        forwarded: 0,
                    };
                    let shim_ptr = (&mut shim as *mut RealForwardList).cast::<c_void>();
                    on_create(shim_ptr, 0xCB03_0000 | (ty.0 as usize), 0, ty);
                    uav_barrier_x(shim_ptr, 1, (&grp as *const D3D12_BARRIER_GROUP).cast());
                    on_release(shim_ptr as usize);
                    bind::forget(shim_ptr);
                    assert!(
                        shim.forwarded >= 2,
                        "expected at least 2 legacy transition barriers on real {:?} list, got {}",
                        ty,
                        shim.forwarded
                    );
                    list.CopyBufferRegion(&dst, 0, &src, 0, 16);
                    list.Close().expect("fallback buffer transitions must close cleanly on real D3D12 list");
                }
            }
        }
    }

    #[test]
    fn slot146_copy_barriers_fallback_tex_uav_and_copy_buf_preserves_subsequent_copy_and_elides_uav_repeat() {
        #[repr(C)]
        struct FakeList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            batches: Arc<Mutex<Vec<Vec<[u32; 8]>>>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut batch = Vec::with_capacity(n as usize);
            for i in 0..n as usize {
                batch.push(p.add(i).read_unaligned());
            }
            (*(this as *const FakeList)).batches.lock().unwrap().push(batch);
        }
        #[repr(C)]
        struct FakeTex {
            vt: *const usize,
        }
        unsafe extern "system" fn fake_tex_desc(
            _this: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 16,
                Height: 16,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            });
            out
        }
        #[repr(C)]
        struct FakeBuf {
            vt: *const usize,
        }
        unsafe extern "system" fn fake_buf_desc(
            _this: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 4096,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            });
            out
        }

        let mut list_orig_vt = [0usize; 64];
        list_orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        list_orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut list_ext_vt = [0usize; 65];
        list_ext_vt[0] = list_orig_vt.as_ptr() as usize;
        list_ext_vt[1..].copy_from_slice(&list_orig_vt);

        let mut tex_vt = [0usize; 16];
        tex_vt[10] = fake_tex_desc as usize;
        let fake_tex = FakeTex { vt: tex_vt.as_ptr() };
        let tex_raw = (&fake_tex as *const FakeTex) as usize;

        let mut buf_vt = [0usize; 16];
        buf_vt[10] = fake_buf_desc as usize;
        let fake_buf = FakeBuf { vt: buf_vt.as_ptr() };
        let fake_win = FakeBuf { vt: buf_vt.as_ptr() };
        let buf_raw = (&fake_buf as *const FakeBuf) as usize;
        let win_raw = (&fake_win as *const FakeBuf) as usize;
        const VA_BASE: usize = 0x5C00_0000;
        const VA_BUF: usize = VA_BASE + 0x1000;

        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
        let _dev = enhanced_barriers::set_device_enhanced_barriers_for_test(Some(false));
        let _cb = barrier_stats::set_copy_barriers_for_test(Some(true));
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(true);
        let _scoped = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Off,
        );
        let _win = set_scoped_uma_window_for_test(move |va, len| {
            (va >= VA_BASE && va.saturating_add(len) <= VA_BASE + 0x10000).then_some(win_raw)
        });

        let tex_uav = D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            LayoutBefore: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            LayoutAfter: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            pResource: unsafe { std::mem::transmute_copy(&tex_raw) },
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: u32::MAX,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        };
        let buf_copy = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            pResource: unsafe { std::mem::transmute_copy(&buf_raw) },
            Offset: 0,
            Size: u64::MAX,
        };
        let groups = [
            D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tex_uav },
            },
            D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &buf_copy },
            },
        ];
        let uav_null = [2u32, 0, 0, 0, 0, 0, 0, 0];
        let tr_res = |w: &[u32; 8]| (w[2] as u64 | (w[3] as u64) << 32) as usize;

        for ty in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            let batches: Arc<Mutex<Vec<Vec<[u32; 8]>>>> = Arc::new(Mutex::new(Vec::new()));
            let mut list_obj = FakeList {
                vt: unsafe { list_ext_vt.as_ptr().add(1) },
                ty,
                batches: batches.clone(),
            };
            let list_ptr = (&mut list_obj as *mut FakeList).cast::<c_void>();
            let label = if ty == D3D12_COMMAND_LIST_TYPE_DIRECT { "DIRECT" } else { "COMPUTE" };

            unsafe {
                super::super::super::barrier_groups::forget(tex_raw);
                on_create(list_ptr, 0xCB21_0000 | (ty.0 as usize), 0, ty);
                real::set_test_console_buffer(buf_raw, Some((VA_BUF, 4096)));
                bind::clear_uav_dirty(list_ptr);
                bind::mark_uav_dirty(list_ptr);

                let el0 = barrier_stats::uav_null_elided_clean_thread_total();
                uav_barrier_x(list_ptr, groups.len() as u32, groups.as_ptr().cast());
                let sent = std::mem::take(&mut *batches.lock().unwrap());
                assert_eq!(sent.len(), 2, "{label}: expected [pre_batch, post_batch], got {sent:?}");
                assert_eq!(sent[0].len(), 2, "{label}: first batch must hold [Tr(win_raw), UAV(NULL)], got {:?}", sent[0]);
                assert_eq!(sent[0][0][0], 0, "{label}: first entry must be Transition");
                assert_eq!(tr_res(&sent[0][0]), win_raw, "{label}: transition must target win_raw");
                assert_eq!(
                    (sent[0][0][5], sent[0][0][6]),
                    (D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32),
                    "{label}: expected UNORDERED_ACCESS->COPY_SOURCE pre-transition"
                );
                assert_eq!(sent[0][1], uav_null, "{label}: first batch must include UAV(NULL) for texture UAV ordering");
                assert_eq!(sent[1].len(), 1, "{label}: post_batch must restore win_raw to COMMON");
                assert_eq!(sent[1][0][0], 0);
                assert_eq!(tr_res(&sent[1][0]), win_raw);
                assert_eq!(
                    (sent[1][0][5], sent[1][0][6]),
                    (D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32, D3D12_RESOURCE_STATE_COMMON.0 as u32)
                );
                assert!(!bind::is_uav_dirty(list_ptr), "{label}: fallback must clear uav_dirty (incl. rt_ds_dirty)");
                assert!(bind::is_legacy_uav_only(list_ptr), "{label}: fallback with named buffers must set legacy_uav_only=true");
                assert!(bind::has_list_uav_write(list_ptr), "{label}: fallback with named buffers must preserve list_uav_written");
                assert_eq!(barrier_stats::uav_null_elided_clean_thread_total(), el0);

                // Second identical call right after MUST send again.
                uav_barrier_x(list_ptr, groups.len() as u32, groups.as_ptr().cast());
                let sent2 = std::mem::take(&mut *batches.lock().unwrap());
                assert_eq!(sent2.len(), 2, "{label}: repeat copy barrier after fallback must send again, got {sent2:?}");
                assert_eq!(sent2[0].len(), 2);
                assert_eq!(
                    (sent2[0][0][5], sent2[0][0][6]),
                    (D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32)
                );
                assert_eq!(sent2[0][1], uav_null);
                assert_eq!(
                    (sent2[1][0][5], sent2[1][0][6]),
                    (D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32, D3D12_RESOURCE_STATE_COMMON.0 as u32)
                );
                assert_eq!(barrier_stats::uav_null_elided_clean_thread_total(), el0);

                // Pure UAV-to-UAV repeat right after fallback IS dropped.
                let pure_uav_bb = D3D12_BUFFER_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    pResource: std::mem::transmute_copy(&buf_raw),
                    Offset: 0,
                    Size: u64::MAX,
                };
                let pure_uav_grp = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_BUFFER,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &pure_uav_bb },
                };
                uav_barrier_x(list_ptr, 1, (&pure_uav_grp as *const D3D12_BARRIER_GROUP).cast());
                assert!(batches.lock().unwrap().is_empty(), "{label}: pure UAV-to-UAV repeat after fallback must be dropped");
                assert_eq!(barrier_stats::uav_null_elided_clean_thread_total() - el0, 1);

                real::set_test_console_buffer(buf_raw, None);
                on_release(list_ptr as usize);
                bind::forget(list_ptr);
                super::super::super::barrier_groups::forget(tex_raw);
            }
        }
    }

    #[test]
    fn slot146_copy_barriers_fallback_two_windows_a_and_b_both_transition_from_uav() {
        #[repr(C)]
        struct FakeList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            batches: Arc<Mutex<Vec<Vec<[u32; 8]>>>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut batch = Vec::with_capacity(n as usize);
            for i in 0..n as usize {
                batch.push(p.add(i).read_unaligned());
            }
            (*(this as *const FakeList)).batches.lock().unwrap().push(batch);
        }
        #[repr(C)]
        struct FakeBuf {
            vt: *const usize,
        }
        unsafe extern "system" fn fake_buf_desc(
            _this: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 4096,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            });
            out
        }

        let mut list_orig_vt = [0usize; 64];
        list_orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        list_orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut list_ext_vt = [0usize; 65];
        list_ext_vt[0] = list_orig_vt.as_ptr() as usize;
        list_ext_vt[1..].copy_from_slice(&list_orig_vt);

        let mut buf_vt = [0usize; 16];
        buf_vt[10] = fake_buf_desc as usize;
        let fake_buf_a = FakeBuf { vt: buf_vt.as_ptr() };
        let fake_buf_b = FakeBuf { vt: buf_vt.as_ptr() };
        let fake_win_a = FakeBuf { vt: buf_vt.as_ptr() };
        let fake_win_b = FakeBuf { vt: buf_vt.as_ptr() };
        let buf_a = (&fake_buf_a as *const FakeBuf) as usize;
        let buf_b = (&fake_buf_b as *const FakeBuf) as usize;
        let win_a = (&fake_win_a as *const FakeBuf) as usize;
        let win_b = (&fake_win_b as *const FakeBuf) as usize;
        const VA_A: usize = 0x5D00_0000;
        const VA_B: usize = 0x5E00_0000;

        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
        let _dev = enhanced_barriers::set_device_enhanced_barriers_for_test(Some(false));
        let _cb = barrier_stats::set_copy_barriers_for_test(Some(true));
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(true);
        let _scoped = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Off,
        );
        let _win = set_scoped_uma_window_for_test(move |va, len| {
            if va >= VA_A && va.saturating_add(len) <= VA_A + 0x10000 {
                Some(win_a)
            } else if va >= VA_B && va.saturating_add(len) <= VA_B + 0x10000 {
                Some(win_b)
            } else {
                None
            }
        });

        let bb_a = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            pResource: unsafe { std::mem::transmute_copy(&buf_a) },
            Offset: 0,
            Size: u64::MAX,
        };
        let bb_b = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            pResource: unsafe { std::mem::transmute_copy(&buf_b) },
            Offset: 0,
            Size: u64::MAX,
        };
        let grp_a = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &bb_a },
        };
        let grp_b = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &bb_b },
        };
        let uav_null = [2u32, 0, 0, 0, 0, 0, 0, 0];
        let tr_res = |w: &[u32; 8]| (w[2] as u64 | (w[3] as u64) << 32) as usize;

        for ty in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            let batches: Arc<Mutex<Vec<Vec<[u32; 8]>>>> = Arc::new(Mutex::new(Vec::new()));
            let mut list_obj = FakeList {
                vt: unsafe { list_ext_vt.as_ptr().add(1) },
                ty,
                batches: batches.clone(),
            };
            let list_ptr = (&mut list_obj as *mut FakeList).cast::<c_void>();
            let label = if ty == D3D12_COMMAND_LIST_TYPE_DIRECT { "DIRECT" } else { "COMPUTE" };

            unsafe {
                on_create(list_ptr, 0xCB22_0000 | (ty.0 as usize), 0, ty);
                real::set_test_console_buffer(buf_a, Some((VA_A + 0x1000, 4096)));
                real::set_test_console_buffer(buf_b, Some((VA_B + 0x1000, 4096)));
                bind::clear_uav_dirty(list_ptr);
                bind::mark_uav_dirty(list_ptr);

                let el0 = barrier_stats::uav_null_elided_clean_thread_total();
                uav_barrier_x(list_ptr, 1, (&grp_a as *const D3D12_BARRIER_GROUP).cast());
                uav_barrier_x(list_ptr, 1, (&grp_b as *const D3D12_BARRIER_GROUP).cast());
                let sent = std::mem::take(&mut *batches.lock().unwrap());
                assert_eq!(sent.len(), 4, "{label}: expected 4 batches (A pre/post + B pre/post), got {sent:?}");
                assert_eq!(sent[0].len(), 2);
                assert_eq!(tr_res(&sent[0][0]), win_a);
                assert_eq!(
                    (sent[0][0][5], sent[0][0][6]),
                    (D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32)
                );
                assert_eq!(sent[0][1], uav_null);
                assert_eq!(sent[1].len(), 1);
                assert_eq!(tr_res(&sent[1][0]), win_a);
                assert_eq!(
                    (sent[1][0][5], sent[1][0][6]),
                    (D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32, D3D12_RESOURCE_STATE_COMMON.0 as u32)
                );
                assert_eq!(sent[2].len(), 2);
                assert_eq!(tr_res(&sent[2][0]), win_b);
                assert_eq!(
                    sent[2][0][5],
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32,
                    "{label}: window B MUST still transition from UNORDERED_ACCESS after barrier A"
                );
                assert_eq!(sent[2][0][6], D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
                assert_eq!(sent[2][1], uav_null);
                assert_eq!(sent[3].len(), 1);
                assert_eq!(tr_res(&sent[3][0]), win_b);
                assert_eq!(
                    (sent[3][0][5], sent[3][0][6]),
                    (D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32, D3D12_RESOURCE_STATE_COMMON.0 as u32)
                );
                assert_eq!(barrier_stats::uav_null_elided_clean_thread_total(), el0);

                real::set_test_console_buffer(buf_a, None);
                real::set_test_console_buffer(buf_b, None);
                on_release(list_ptr as usize);
                bind::forget(list_ptr);
            }
        }
    }

    #[test]
    fn slot146_copy_barriers_dirty_list_copy_only_group_still_covers_shader_writes() {
        #[repr(C)]
        struct FakeList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(_: *mut c_void, _: u32, _: *const [u32; 8]) {}

        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);

        let globals: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
        let g_cb = globals.clone();
        let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
            let mut out = g_cb.lock().unwrap();
            for g in groups {
                if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                    out.push(unsafe { *g.Anonymous.pGlobalBarriers });
                }
            }
            true
        });
        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
        let _dev = enhanced_barriers::set_device_enhanced_barriers_for_test(Some(true));
        let _cb = barrier_stats::set_copy_barriers_for_test(Some(true));
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(true);
        let _scoped = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Off,
        );

        let res = 0xDEAD_2001usize;
        let copy_only = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COPY,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            pResource: unsafe { std::mem::transmute_copy(&res) },
            Offset: 0,
            Size: u64::MAX,
        };
        let copy_grp = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &copy_only },
        };

        for ty in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            let direct = ty == D3D12_COMMAND_LIST_TYPE_DIRECT;
            let mut list_obj = FakeList { vt: unsafe { ext_vt.as_ptr().add(1) }, ty };
            let list_ptr = (&mut list_obj as *mut FakeList).cast::<c_void>();
            unsafe {
                on_create(list_ptr, 0xCB11_0000 | (ty.0 as usize), 0, ty);
                bind::mark_uav_dirty(list_ptr);
                globals.lock().unwrap().clear();
                uav_barrier_x(list_ptr, 1, (&copy_grp as *const D3D12_BARRIER_GROUP).cast());
                let emitted = std::mem::take(&mut *globals.lock().unwrap());
                assert_eq!(
                    emitted,
                    vec![enhanced_barriers::slot146_fallback_global_barrier(direct)],
                    "dirty list with copy-only group must emit full queue-legal fallback covering shader writes"
                );
                assert!(
                    !bind::is_uma_uav_dirty(list_ptr),
                    "wide fallback barrier must clear uma_uav_dirty"
                );
                // Follow-up copy-only barrier with no intervening write must be elided.
                let el0 = barrier_stats::uav_null_elided_clean_thread_total();
                uav_barrier_x(list_ptr, 1, (&copy_grp as *const D3D12_BARRIER_GROUP).cast());
                assert!(globals.lock().unwrap().is_empty(), "repeat copy barrier after wide fallback must elide");
                assert_eq!(barrier_stats::uav_null_elided_clean_thread_total() - el0, 1);

                on_release(list_ptr as usize);
                bind::forget(list_ptr);
            }
        }
    }

    #[test]
    fn slot146_copy_barriers_emitted_rt_to_srv_texture_adds_no_global_barrier() {
        #[repr(C)]
        struct FakeList {
            vt: *const usize,
            ty: D3D12_COMMAND_LIST_TYPE,
            legacy: Mutex<Vec<[u32; 8]>>,
        }
        unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            (*(this as *const FakeList)).ty
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            p: *const [u32; 8],
        ) {
            let mut out = (*(this as *const FakeList)).legacy.lock().unwrap();
            for i in 0..n as usize {
                out.push(p.add(i).read_unaligned());
            }
        }
        #[repr(C)]
        struct FakeTex {
            vt: *const usize,
        }
        unsafe extern "system" fn fake_tex_desc(
            _this: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 16,
                Height: 16,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            });
            out
        }

        let mut orig_vt = [0usize; 64];
        orig_vt[PC_GET_TYPE] = fake_get_type as usize;
        orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);

        let mut tex_vt = [0usize; 16];
        tex_vt[10] = fake_tex_desc as usize;
        let fake_tex = FakeTex { vt: tex_vt.as_ptr() };
        let tex_raw = (&fake_tex as *const FakeTex) as usize;

        let globals: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
        let g_cb = globals.clone();
        let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
            let mut out = g_cb.lock().unwrap();
            for g in groups {
                if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                    out.push(unsafe { *g.Anonymous.pGlobalBarriers });
                }
            }
            true
        });
        let _enh = enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
        let _dev = enhanced_barriers::set_device_enhanced_barriers_for_test(Some(true));
        let _cb = barrier_stats::set_copy_barriers_for_test(Some(true));
        let _elide = barrier_stats::set_elide_clean_uav_barriers_for_test(true);
        let _scoped = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Off,
        );

        let buf_res = 0xDEAD_2002usize;
        let uav_to_uav = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            pResource: unsafe { std::mem::transmute_copy(&buf_res) },
            Offset: 0,
            Size: u64::MAX,
        };
        let uav_grp = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &uav_to_uav },
        };
        let rt_to_srv = D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_RENDER_TARGET,
            SyncAfter: D3D12_BARRIER_SYNC_PIXEL_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_RENDER_TARGET,
            AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            LayoutBefore: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            LayoutAfter: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            pResource: unsafe { std::mem::transmute_copy(&tex_raw) },
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: u32::MAX,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        };
        let rt_srv_grp = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &rt_to_srv },
        };
        let rt_to_rt = D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_RENDER_TARGET,
            SyncAfter: D3D12_BARRIER_SYNC_RENDER_TARGET,
            AccessBefore: D3D12_BARRIER_ACCESS_RENDER_TARGET,
            AccessAfter: D3D12_BARRIER_ACCESS_RENDER_TARGET,
            LayoutBefore: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            LayoutAfter: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            pResource: unsafe { std::mem::transmute_copy(&tex_raw) },
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: u32::MAX,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        };
        let rt_rt_grp = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &rt_to_rt },
        };

        let mut list_obj = FakeList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            legacy: Mutex::new(Vec::new()),
        };
        let list_ptr = (&mut list_obj as *mut FakeList).cast::<c_void>();
        unsafe {
            super::super::super::barrier_groups::forget(tex_raw);
            on_create(list_ptr, 0xCB12_0001, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

            // Emitted RT -> SRV texture transition adds NO global barrier.
            bind::mark_uav_dirty(list_ptr);
            let (em0, we0) = barrier_stats::copy_barriers_thread_totals();
            uav_barrier_x(list_ptr, 1, (&uav_grp as *const D3D12_BARRIER_GROUP).cast());
            list_obj.legacy.lock().unwrap().clear();
            globals.lock().unwrap().clear();
            uav_barrier_x(list_ptr, 1, (&rt_srv_grp as *const D3D12_BARRIER_GROUP).cast());
            assert!(
                globals.lock().unwrap().is_empty(),
                "emitted RT->SRV texture transition must NOT emit a global copy barrier"
            );
            let leg = std::mem::take(&mut *list_obj.legacy.lock().unwrap());
            assert_eq!(leg.len(), 1, "expected emitted legacy Transition(RT->SRV), got {leg:?}");
            assert_eq!(leg[0][0], 0);
            assert_eq!(
                (leg[0][5], leg[0][6]),
                (
                    D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32,
                    (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
                        | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0) as u32
                )
            );
            assert_eq!(barrier_stats::copy_barriers_thread_totals(), (em0, we0));

            // Dropped same-layout RT -> RT texture barrier MUST emit full_global_barrier().
            bind::mark_uav_dirty(list_ptr);
            uav_barrier_x(list_ptr, 1, (&uav_grp as *const D3D12_BARRIER_GROUP).cast());
            globals.lock().unwrap().clear();
            let (em1, we1) = barrier_stats::copy_barriers_thread_totals();
            uav_barrier_x(list_ptr, 1, (&rt_rt_grp as *const D3D12_BARRIER_GROUP).cast());
            assert_eq!(
                std::mem::take(&mut *globals.lock().unwrap()),
                vec![enhanced_barriers::full_global_barrier()],
                "dropped same-layout RT->RT texture barrier must emit full_global_barrier()"
            );
            assert_eq!(barrier_stats::copy_barriers_thread_totals(), (em1 + 1, we1 + 1));

            on_release(list_ptr as usize);
            bind::forget(list_ptr);
            super::super::super::barrier_groups::forget(tex_raw);
        }
    }

    #[test]
    fn slot146_copy_barriers_off_preserves_old_plan_for_unknown_bits() {
        let res = 0xDEAD_2003usize;
        let unk_bb = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS(0x0100_0000),
            AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            pResource: unsafe { std::mem::transmute_copy(&res) },
            Offset: 0,
            Size: u64::MAX,
        };
        let grp = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &unk_bb },
        };

        unsafe {
            {
                let _cb = barrier_stats::set_copy_barriers_for_test(Some(false));
                let plan = super::super::super::barrier_groups::plan_barriers(
                    1,
                    (&grp as *const D3D12_BARRIER_GROUP).cast(),
                    true,
                );
                assert!(!plan.need_global_uav, "switch OFF must preserve need_global_uav=false for unknown bits");
                assert!(plan.enhanced_global.is_none(), "switch OFF must preserve enhanced_global=None for unknown bits");
            }
            {
                let _cb = barrier_stats::set_copy_barriers_for_test(Some(true));
                let plan = super::super::super::barrier_groups::plan_barriers(
                    1,
                    (&grp as *const D3D12_BARRIER_GROUP).cast(),
                    true,
                );
                assert!(plan.need_global_uav, "switch ON must set need_global_uav=true for unknown bits");
                assert!(plan.needs_non_uav_scope, "switch ON must set needs_non_uav_scope=true for unknown bits");
                assert_eq!(
                    plan.enhanced_global,
                    Some(enhanced_barriers::full_global_barrier()),
                    "switch ON must escalate unknown bits to full_global_barrier()"
                );
            }
        }
    }

    #[test]
    #[ignore = "live NVIDIA adapter repro: UAV(NULL) vs enhanced global barrier before CopyBufferRegion; run alone, never beside a title run"]
    fn nvidia_custom_wb_heap_aliased_uav_null_vs_copy_barrier_repro() {
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4, DXGI_ADAPTER_FLAG_SOFTWARE,
        };

        let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory4>() }) else {
            eprintln!("[repro] SKIP: no DXGI factory");
            return;
        };
        let mut nv_adapter: Option<IDXGIAdapter1> = None;
        for i in 0..16 {
            let Ok(ad) = (unsafe { factory.EnumAdapters1(i) }) else { break };
            let Ok(desc) = (unsafe { ad.GetDesc1() }) else { continue };
            if desc.VendorId == 0x10DE && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0 {
                nv_adapter = Some(ad);
                break;
            }
        }
        let Some(adapter) = nv_adapter else {
            eprintln!("[repro] SKIP: no hardware NVIDIA adapter");
            return;
        };
        let mut dev: Option<ID3D12Device> = None;
        if unsafe {
            D3D12CreateDevice(
                &adapter,
                windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
                &mut dev,
            )
        }
        .is_err()
        {
            eprintln!("[repro] SKIP: D3D12CreateDevice failed");
            return;
        }
        let dev = dev.unwrap();
        let mut opt12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        let has_enh = unsafe {
            dev.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&mut opt12 as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS12).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
            .is_ok()
                && opt12.EnhancedBarriersSupported.as_bool()
        };
        if !has_enh {
            eprintln!("[repro] SKIP: EnhancedBarriersSupported=false");
            return;
        }

        const HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=3, b0), UAV(u0)"
cbuffer C : register(b0) { uint val_lo; uint val_hi; uint spin; };
RWByteAddressBuffer winBuf : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint acc = val_lo ^ (tid.x * 0x9e3779b9u);
    [loop]
    for (uint i = 0; i < spin; ++i) {
        acc = acc * 1664525u + 1013904223u;
        acc ^= (acc >> 13);
    }
    if (tid.x < 64u) {
        winBuf.Store(256u + tid.x * 4u, acc);
    }
    if (tid.x == 0u) {
        // Keep Store2 data-dependent on loop output without risk of false offset hit.
        uint off = (acc == 0xDEADBEEFu && val_hi == 0xFFFFFFFFu) ? 64u : 0u;
        winBuf.Store2(off, uint2(val_lo, val_hi));
    }
}
"#;
        let dxil = crate::gpu::recomp::dxc::compile(HLSL, "main", "cs_6_0", &[]).expect("dxc compile");

        const BATCHES: u32 = 64;
        const ITERS: usize = 64;
        const SPIN: u32 = 4096;
        const MAX_MODE_SECS: f64 = 15.0;

        unsafe {
            let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &dxil).expect("rs");
            let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: dxil.as_ptr().cast(),
                    BytecodeLength: dxil.len(),
                },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = dev.CreateComputePipelineState(&pso_desc).expect("pso");
            drop(std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature));

            let heap_desc = D3D12_HEAP_DESC {
                SizeInBytes: 0x1_0000,
                Properties: D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_CUSTOM,
                    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                    MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                    ..Default::default()
                },
                Alignment: 0x1_0000,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            };
            let mut heap: Option<ID3D12Heap> = None;
            dev.CreateHeap(&heap_desc, &mut heap).expect("CUSTOM WB heap");
            let heap = heap.unwrap();

            let buf_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 4096,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut win_buf: Option<ID3D12Resource> = None;
            let mut console_buf: Option<ID3D12Resource> = None;
            dev.CreatePlacedResource(&heap, 0, &buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut win_buf).expect("win_buf");
            dev.CreatePlacedResource(&heap, 0, &buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut console_buf).expect("console_buf");
            let win_buf = win_buf.unwrap();
            let console_buf = console_buf.unwrap();

            let rb_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: (ITERS * 8) as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            };
            let mut rb_buf: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &rb_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut rb_buf,
            )
            .expect("readback");
            let rb_buf = rb_buf.unwrap();

            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("queue");
            let alloc: ID3D12CommandAllocator = dev
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("alloc");
            let list: ID3D12GraphicsCommandList = dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("list");
            let cl7: ID3D12GraphicsCommandList7 = list.cast().expect("CL7");
            list.Close().unwrap();
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let mut fence_val = 0u64;
            let mut seq = 1u32;
            let mut prev_expected = 0u64;
            let gb = enhanced_barriers::slot146_fallback_global_barrier(true);
            let mut stale_by_mode = [0u64; 4];

            for (mode_idx, mode_name) in ["uav_null", "enhanced_global", "none", "fwd_legacy_win_buf_trans"].into_iter().enumerate() {
                let t0 = std::time::Instant::now();
                let (mut total, mut stale, mut prev_hits, mut other_hits) = (0u64, 0u64, 0u64, 0u64);
                for _batch in 0..BATCHES {
                    if t0.elapsed().as_secs_f64() >= MAX_MODE_SECS {
                        break;
                    }
                    alloc.Reset().unwrap();
                    list.Reset(&alloc, &pso).unwrap();
                    list.SetComputeRootSignature(&rs);
                    list.SetComputeRootUnorderedAccessView(1, win_buf.GetGPUVirtualAddress());
                    let mut expected = [0u64; ITERS];
                    for exp in &mut expected {
                        let lo = 0xCAFE_0000u32 | (seq & 0xFFFF);
                        let hi = 0xBEEF_0000u32 | ((seq ^ 0xA5A5) & 0xFFFF);
                        *exp = (lo as u64) | ((hi as u64) << 32);
                        seq = seq.wrapping_add(1);
                    }
                    for (i, &exp) in expected.iter().enumerate() {
                        let consts = [exp as u32, (exp >> 32) as u32, SPIN];
                        list.SetComputeRoot32BitConstants(0, 3, consts.as_ptr().cast(), 0);
                        list.Dispatch(64, 1, 1);
                        match mode_idx {
                            0 => {
                                let mut b: D3D12_RESOURCE_BARRIER = std::mem::zeroed();
                                b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                                list.ResourceBarrier(&[b]);
                            }
                            1 => {
                                let grp = D3D12_BARRIER_GROUP {
                                    Type: D3D12_BARRIER_TYPE_GLOBAL,
                                    NumBarriers: 1,
                                    Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &gb },
                                };
                                cl7.Barrier(&[grp]);
                            }
                            3 => {
                                let tr = |res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| -> D3D12_RESOURCE_BARRIER {
                                    let mut b: D3D12_RESOURCE_BARRIER = std::mem::zeroed();
                                    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                                    b.Anonymous.Transition = std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: before,
                                        StateAfter: after,
                                    });
                                    b
                                };
                                let mut uav_b: D3D12_RESOURCE_BARRIER = std::mem::zeroed();
                                uav_b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                                let mut pre = [
                                    tr(&win_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                                    uav_b,
                                ];
                                list.ResourceBarrier(&pre);
                                std::mem::ManuallyDrop::drop(&mut (*pre[0].Anonymous.Transition).pResource);
                                let mut post = [
                                    tr(&win_buf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
                                ];
                                list.ResourceBarrier(&post);
                                std::mem::ManuallyDrop::drop(&mut (*post[0].Anonymous.Transition).pResource);
                            }
                            _ => {}
                        }
                        list.CopyBufferRegion(&rb_buf, (i as u64) * 8, &console_buf, 0, 8);
                        if mode_idx == 1 {
                            let grp = D3D12_BARRIER_GROUP {
                                Type: D3D12_BARRIER_TYPE_GLOBAL,
                                NumBarriers: 1,
                                Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &gb },
                            };
                            cl7.Barrier(&[grp]);
                        } else if mode_idx == 3 {
                            let mut b: D3D12_RESOURCE_BARRIER = std::mem::zeroed();
                            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                            b.Anonymous.Transition = std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(Some(console_buf.clone())),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                StateAfter: D3D12_RESOURCE_STATE_COMMON,
                            });
                            let mut after_copy = [b];
                            list.ResourceBarrier(&after_copy);
                            std::mem::ManuallyDrop::drop(&mut (*after_copy[0].Anonymous.Transition).pResource);
                        }
                    }
                    list.Close().unwrap();
                    let cl: ID3D12CommandList = list.cast().unwrap();
                    queue.ExecuteCommandLists(&[Some(cl)]);
                    fence_val += 1;
                    queue.Signal(&fence, fence_val).unwrap();
                    crate::gpu::fence::wait(&fence, fence_val, &dev, None, 15_000).expect("fence wait");

                    let mut mapped: *mut c_void = std::ptr::null_mut();
                    rb_buf.Map(0, Some(&D3D12_RANGE { Begin: 0, End: ITERS * 8 }), Some(&mut mapped)).unwrap();
                    let got_slice = std::slice::from_raw_parts(mapped.cast::<u64>(), ITERS);
                    for (i, &got) in got_slice.iter().enumerate() {
                        total += 1;
                        if got != expected[i] {
                            stale += 1;
                            if got == prev_expected {
                                prev_hits += 1;
                            } else {
                                other_hits += 1;
                            }
                        }
                        prev_expected = expected[i];
                    }
                    rb_buf.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
                }
                stale_by_mode[mode_idx] = stale;
                eprintln!(
                    "[repro] mode={mode_name} total={total} stale={stale} prev={prev_hits} other={other_hits} elapsed_ms={}",
                    t0.elapsed().as_millis()
                );
            }
            assert_eq!(
                stale_by_mode[1], 0,
                "enhanced_global barrier must produce zero stale copies, got {}",
                stale_by_mode[1]
            );
            assert_eq!(
                stale_by_mode[3], 0,
                "fwd_legacy_win_buf_trans fallback must produce zero stale copies, got {}",
                stale_by_mode[3]
            );
        }
    }
}

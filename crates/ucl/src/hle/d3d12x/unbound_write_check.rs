//! `UCL_UNBOUND_WRITE_CHECK=1` (default OFF): submit-time check for GPU writes whose 64 KiB tiles
//! are not bound to committed backing memory in sparse or GPU-view windows (or VRAM targets whose
//! lazy levels are unmapped).
//!
//! Phase 1 covers:
//! - root UAVs by address (`RootUavGfx`, `RootUavCs`), explicitly distinguishing whether the first
//!   64 KiB tile is bound while trailing tiles are unbound (`Scope::AfterFirst64k` when buffer size
//!   is unknown, or `Scope::PastAskedInReach` when a buffer/BLAS extent is known);
//! - copy, clear, and resolve destinations (`CopyBuffer`, `CopyResource`, `CopyTexFootprint`,
//!   `CopyTexSub`, `ClearUav`, `Resolve`).
//!
//! Overhead when OFF is one relaxed `OnceLock` check per hook and zero bytes on command-list or
//! bind state structs.

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use super::bind::{self, RootUavExtent, RootUavExtentSource};
use super::sharded::Sharded;
use super::sparse::{self, TileBoundState};

const TILE: u64 = 64 << 10;
const TILE_MASK: u64 = !(TILE - 1);
/// When a root UAV's true buffer size is unknown, probe the first 512 KiB (8 x 64 KiB tiles) so
/// writes past the default 64 KiB demand are surfaced explicitly.
pub(super) const UNKNOWN_ROOT_UAV_PROBE_BYTES: u64 = 512 << 10;
/// Safety cap on per-use byte span scanned at submit time.
const MAX_CHECK_BYTES: u64 = 16 << 20;
const MAX_USES_PER_LIST: usize = 4096;
const MAX_DEDUP: usize = 8192;
const MAX_TABLE_UAV_DEDUP: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Kind {
    RootUavGfx,
    RootUavCs,
    CopyBuffer,
    CopyResource,
    CopyTexFootprint,
    CopyTexSub,
    ClearUav,
    Resolve,
    OwnUpload,
}

impl Kind {
    fn as_str(self) -> &'static str {
        match self {
            Self::RootUavGfx => "root_uav_gfx",
            Self::RootUavCs => "root_uav_cs",
            Self::CopyBuffer => "copy_buffer",
            Self::CopyResource => "copy_resource",
            Self::CopyTexFootprint => "copy_tex_footprint",
            Self::CopyTexSub => "copy_tex_sub",
            Self::ClearUav => "clear_uav",
            Self::Resolve => "resolve",
            Self::OwnUpload => "own_upload",
        }
    }

    fn is_root_uav(self) -> bool {
        matches!(self, Self::RootUavGfx | Self::RootUavCs)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum ReachSource {
    Bvh,
    KnownBuf,
    UnknownProbe,
    Exact,
}

impl ReachSource {
    fn as_str(self) -> &'static str {
        match self {
            Self::Bvh => "bvh",
            Self::KnownBuf => "buf",
            Self::UnknownProbe => "probe",
            Self::Exact => "exact",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Scope {
    InAsked,
    PastAskedInReach,
    AfterFirst64k,
    VramTarget,
}

impl Scope {
    fn as_str(self) -> &'static str {
        match self {
            Self::InAsked => "in_asked",
            Self::PastAskedInReach => "past_asked",
            Self::AfterFirst64k => "after_first_64k",
            Self::VramTarget => "vram_target",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WriteUse {
    pub(super) res: u64,
    pub(super) va: u64,
    pub(super) asked_bytes: u64,
    pub(super) reach_bytes: u64,
    pub(super) reach_src: ReachSource,
    pub(super) kind: Kind,
    pub(super) shader_key: u64,
    pub(super) sub: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DedupKey {
    res: u64,
    tile_start: u64,
    tile_end: u64,
    kind: Kind,
    scope: Scope,
    state: TileBoundState,
    shader_key: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TableUavUse {
    pub(super) list: usize,
    pub(super) res: usize,
    pub(super) slot: u32,
    pub(super) mip: Option<u32>,
    pub(super) shader_key: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TableUavDedupKey {
    res: usize,
    slot: u32,
    mip: Option<u32>,
    state: &'static str,
    shader_key: u64,
}

#[derive(Default)]
struct Dedup {
    seen: HashSet<DedupKey>,
    seen_table_uavs: HashSet<TableUavDedupKey>,
    capped_logged: bool,
    table_uav_capped_logged: bool,
}

static PENDING: Sharded<Vec<WriteUse>> = Sharded::new();
static PENDING_TABLE_UAVS: Sharded<Vec<TableUavUse>> = Sharded::new();
static SEEN: Mutex<Option<Dedup>> = Mutex::new(None);
static UNKNOWN_COPY_SIZE_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Number of `copy_tex_sub` (or other title-address-only) calls whose destination byte extent was
/// unknown and therefore NOT VA-checked (never expanded to `MAX_CHECK_BYTES`).
pub fn unknown_copy_size_skipped() -> u64 {
    UNKNOWN_COPY_SIZE_SKIPPED.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
static TEST_ENABLED_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline]
pub fn on() -> bool {
    #[cfg(test)]
    match TEST_ENABLED_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = matches!(
            std::env::var("UCL_UNBOUND_WRITE_CHECK").as_deref().map(str::trim),
            Ok("1" | "true" | "on")
        );
        if on {
            crate::xlog_info!(
                "D3D12.X: UCL_UNBOUND_WRITE_CHECK: checking submit-time root UAVs and copy/clear/resolve destinations for unbound 64 KiB tiles"
            );
        }
        on
    })
}

fn push_use(list: usize, item: WriteUse) {
    if list == 0 {
        return;
    }
    PENDING.with(list, |v| {
        if v.len() < MAX_USES_PER_LIST {
            v.push(item);
        }
    });
}

/// Remove recorded write uses when a command list is reset or destroyed.
pub(super) fn forget_list(list: usize) {
    if !on() || list == 0 {
        return;
    }
    let _ = PENDING.remove(list);
    let _ = PENDING_TABLE_UAVS.remove(list);
}

/// Phase-2 diagnostic hook: record a texture descriptor referenced by a descriptor table slot
/// during draw/dispatch (`UCL_UNBOUND_WRITE_CHECK=1`, default OFF).
pub(super) fn note_table_uav(
    list: *mut c_void,
    res: usize,
    slot: u32,
    mip: Option<u32>,
    pso: usize,
) {
    if !on() || list.is_null() || res == 0 {
        return;
    }
    let shader_key = if pso != 0 { super::va_checks::pso_label(pso) } else { 0 };
    let list_key = list as usize;
    PENDING_TABLE_UAVS.with(list_key, |v| {
        if v.len() >= MAX_USES_PER_LIST {
            return;
        }
        let item = TableUavUse {
            list: list_key,
            res,
            slot,
            mip,
            shader_key,
        };
        if !v.last().is_some_and(|last| last == &item) && !v.contains(&item) {
            v.push(item);
        }
    });
}

fn classify_table_uav_with(
    is_unbacked_twin: bool,
    target_diag: Option<(super::vram::TargetDiagState, String)>,
    is_superseded: bool,
) -> Option<(&'static str, String)> {
    if is_unbacked_twin {
        return Some(("lazy_zero_depth_uav", "depth_twin=0B".to_string()));
    }
    match target_diag {
        Some((super::vram::TargetDiagState::HeldBound, _)) => None,
        Some((st, desc)) => Some((st.as_str(), desc)),
        None if is_superseded => Some(("superseded", "placement=superseded".to_string())),
        None => None,
    }
}

fn evaluate_table_uavs(
    uses: &[TableUavUse],
    dedup: &mut Dedup,
    frame: u64,
    mut classify_target: impl FnMut(usize, Option<u32>) -> Option<(&'static str, String)>,
    mut emit: impl FnMut(String),
) {
    for u in uses {
        let Some((state, desc)) = classify_target(u.res, u.mip) else {
            continue;
        };
        let key = TableUavDedupKey {
            res: u.res,
            slot: u.slot,
            mip: u.mip,
            state,
            shader_key: u.shader_key,
        };
        if dedup.seen_table_uavs.contains(&key) {
            continue;
        }
        if dedup.seen_table_uavs.len() >= MAX_TABLE_UAV_DEDUP {
            if !dedup.table_uav_capped_logged {
                dedup.table_uav_capped_logged = true;
                emit(format!(
                    "D3D12.X: unbound-write table_uav dedup cap reached ({MAX_TABLE_UAV_DEDUP}); further unique table_uav entries suppressed"
                ));
            }
            return;
        }
        dedup.seen_table_uavs.insert(key);
        let mip_str = match u.mip {
            Some(m) => m.to_string(),
            None => "-".to_string(),
        };
        emit(format!(
            "D3D12.X: unbound-write kind=table_uav res={:#x} desc={desc} mip={mip_str} state={state} slot={} shader={:#x} list={:#x} frame={frame}",
            u.res, u.slot, u.shader_key, u.list,
        ));
    }
}

/// Stamp the newly bound PSO's shader key onto any preceding root-UAV uses that were recorded
/// before `SetPipelineState` (when `shader_key == 0`).
pub(super) fn stamp_pso(list: usize, pso: usize) {
    if !on() || list == 0 || pso == 0 {
        return;
    }
    let label = super::va_checks::pso_label(pso);
    if label == 0 {
        return;
    }
    PENDING.modify_if_present(list, |v| {
        for item in v.iter_mut().rev() {
            if item.kind.is_root_uav() && item.shader_key == 0 {
                item.shader_key = label;
            } else {
                break;
            }
        }
        false
    });
}

fn resolve_root_uav_spans(va: u64) -> (u64, u64, ReachSource) {
    let mode = bind::root_uav_extent();
    let in_view = bind::in_views(va);
    let asked = if in_view {
        if mode == RootUavExtent::Tile {
            bind::ROOT_VIEW_BYTES
        } else {
            bind::resolve_root_uav_extent(va, mode).bytes.max(bind::ROOT_VIEW_BYTES)
        }
    } else {
        super::real::console_buffer_room_at_va(va)
            .unwrap_or(bind::ROOT_VIEW_BYTES)
            .min(bind::ROOT_UAV_MAX_EXTENT_BYTES)
    };
    let whole = bind::resolve_root_uav_extent(va, RootUavExtent::Whole);
    let (reach, src) = match whole.source {
        RootUavExtentSource::CompressedBvh => (whole.bytes.min(MAX_CHECK_BYTES), ReachSource::Bvh),
        RootUavExtentSource::OtherResource => (whole.bytes.min(MAX_CHECK_BYTES), ReachSource::KnownBuf),
        RootUavExtentSource::Default64K => (
            asked.max(UNKNOWN_ROOT_UAV_PROBE_BYTES).min(MAX_CHECK_BYTES),
            ReachSource::UnknownProbe,
        ),
    };
    (asked.max(1).min(MAX_CHECK_BYTES), reach.max(asked).min(MAX_CHECK_BYTES), src)
}

/// Record a root UAV binding (`SetGraphicsRootUnorderedAccessView` / `SetComputeRootUnorderedAccessView`).
pub(super) fn note_root_uav(list: *mut c_void, va: u64, gfx: bool, pso: usize) {
    if !on() || va == 0 {
        return;
    }
    let (asked_bytes, reach_bytes, reach_src) = resolve_root_uav_spans(va);
    let shader_key = if pso != 0 { super::va_checks::pso_label(pso) } else { 0 };
    push_use(
        list as usize,
        WriteUse {
            res: 0,
            va,
            asked_bytes,
            reach_bytes,
            reach_src,
            kind: if gfx { Kind::RootUavGfx } else { Kind::RootUavCs },
            shader_key,
            sub: None,
        },
    );
}

/// Record a copy destination with an optional byte offset and byte length.
pub(super) fn note_copy_dst(list: *mut c_void, res: usize, off: u64, len: u64, kind: Kind) {
    note_copy_dst_with_sub(list, res, off, len, kind, None);
}

pub(super) fn note_copy_tex_sub(list: *mut c_void, res: usize, sub: u32, len: Option<u64>) {
    note_copy_dst_with_sub(list, res, 0, len.unwrap_or(u64::MAX), Kind::CopyTexSub, Some(sub));
}

/// Resolve `(va, check_len)` for a copy destination. Never expands unknown `len == u64::MAX` on a
/// `title_address`-only resource to `MAX_CHECK_BYTES` (returns `Err(true)` so the caller counts it
/// as skipped instead of walking past neighboring allocations).
fn resolve_copy_va_span(
    console_buf: Option<(usize, usize)>,
    target_va: Option<(usize, usize)>,
    title_addr: Option<usize>,
    off: u64,
    len: u64,
) -> Result<(u64, u64), bool> {
    if let Some((base, size)) = console_buf {
        let base = base as u64;
        let size = size as u64;
        let off = off.min(size);
        let n = len.min(size.saturating_sub(off)).min(MAX_CHECK_BYTES);
        if n == 0 {
            return Err(false);
        }
        Ok((base.saturating_add(off), n))
    } else if let Some((base, size)) = target_va {
        let base = base as u64;
        let size = size as u64;
        let off = off.min(size);
        let n = len.min(size.saturating_sub(off)).min(MAX_CHECK_BYTES);
        if n == 0 {
            return Err(false);
        }
        Ok((base.saturating_add(off), n))
    } else if let Some(base) = title_addr {
        if len == u64::MAX {
            UNKNOWN_COPY_SIZE_SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Err(true);
        }
        Ok(((base as u64).saturating_add(off), len.min(MAX_CHECK_BYTES).max(1)))
    } else {
        Ok((0, 0))
    }
}

fn note_copy_dst_with_sub(list: *mut c_void, res: usize, off: u64, len: u64, kind: Kind, sub: Option<u32>) {
    if !on() || res == 0 || len == 0 {
        return;
    }
    let (va, check_len) = match resolve_copy_va_span(
        super::real::console_buffer(res),
        super::vram::target_va_bytes(res),
        super::real::title_address(res),
        off,
        len,
    ) {
        Ok(span) => span,
        Err(false) => return,
        Err(true) => (0, 0),
    };
    push_use(
        list as usize,
        WriteUse {
            res: res as u64,
            va,
            asked_bytes: check_len,
            reach_bytes: check_len,
            reach_src: ReachSource::Exact,
            kind,
            shader_key: 0,
            sub,
        },
    );
}

/// Record a whole-resource copy/clear/resolve destination.
pub(super) fn note_res_dst(list: *mut c_void, res: usize, kind: Kind) {
    note_copy_dst(list, res, 0, u64::MAX, kind);
}

#[inline]
fn align_up_tile(addr: u64) -> u64 {
    addr.saturating_add(TILE - 1) & TILE_MASK
}

/// Classify one unbound tile run relative to a `WriteUse`'s `asked_bytes` and `reach_src`.
/// Splits a single run at `asked_end` when it spans both the asked range and the tail past it.
fn split_run_by_scope(
    u: &WriteUse,
    run_start: u64,
    run_end: u64,
) -> [(Option<(u64, u64, Scope)>, ()); 2] {
    if !u.kind.is_root_uav() {
        return [(Some((run_start, run_end, Scope::InAsked)), ()), (None, ())];
    }
    let asked_end = align_up_tile(u.va.saturating_add(u.asked_bytes.max(1)));
    let tail_scope = if u.reach_src == ReachSource::UnknownProbe {
        Scope::AfterFirst64k
    } else {
        Scope::PastAskedInReach
    };
    if run_end <= asked_end {
        [(Some((run_start, run_end, Scope::InAsked)), ()), (None, ())]
    } else if run_start >= asked_end {
        [(Some((run_start, run_end, tail_scope)), ()), (None, ())]
    } else {
        [
            (Some((run_start, asked_end, Scope::InAsked)), ()),
            (Some((asked_end, run_end, tail_scope)), ()),
        ]
    }
}

fn record_and_log(
    dedup: &mut Dedup,
    u: &WriteUse,
    run_start: u64,
    run_end: u64,
    scope: Scope,
    state: TileBoundState,
    first64k_bound: bool,
    frame: u64,
    emit: &mut impl FnMut(String),
) {
    let key = DedupKey {
        res: u.res,
        tile_start: run_start,
        tile_end: run_end,
        kind: u.kind,
        scope,
        state,
        shader_key: u.shader_key,
    };
    if dedup.seen.contains(&key) {
        return;
    }
    if dedup.seen.len() >= MAX_DEDUP {
        if !dedup.capped_logged {
            dedup.capped_logged = true;
            emit(format!("D3D12.X: unbound-write dedup cap reached ({MAX_DEDUP}); further unique entries suppressed"));
        }
        return;
    }
    dedup.seen.insert(key);
    let tiles = run_end.saturating_sub(run_start) / TILE;
    let sub_str = match u.sub {
        Some(s) => format!(" sub={s}"),
        None => String::new(),
    };
    emit(format!(
        "D3D12.X: unbound-write kind={} scope={} state={} res={:#x}{sub_str} va={:#x} asked={} reach={}({}) first64k={} tiles={:#x}..{:#x} ({tiles}x64K) shader={:#x} frame={frame}",
        u.kind.as_str(),
        scope.as_str(),
        state.as_str(),
        u.res,
        u.va,
        u.asked_bytes,
        u.reach_bytes,
        u.reach_src.as_str(),
        first64k_bound,
        run_start,
        run_end,
        u.shader_key,
    ));
}

/// Evaluate collected `WriteUse`s using a pluggable tile checker (used by both production submit
/// checks and pure-Rust unit tests).
#[allow(clippy::too_many_arguments)]
fn evaluate_uses(
    uses: &[WriteUse],
    dedup: &mut Dedup,
    frame: u64,
    mut check_va_ranges: impl FnMut(&[(u64, u64)], &mut dyn FnMut(usize, u64, u64, TileBoundState, bool)),
    mut check_target_levels: impl FnMut(usize, Option<u32>) -> Option<(u32, u32, bool)>,
    mut emit: impl FnMut(String),
) {
    let mut va_ranges: Vec<(u64, u64)> = Vec::new();
    let mut va_to_use: Vec<usize> = Vec::new();
    for (idx, u) in uses.iter().enumerate() {
        if u.va != 0 && u.reach_bytes != 0 {
            va_ranges.push((u.va, u.reach_bytes));
            va_to_use.push(idx);
        }
        // Check VRAM target level/tile residency independently of `u.va` so placed/deferred
        // textures with a known console VA are never skipped.
        if u.res != 0 {
            if let Some((mapped_tiles, total_tiles, target_mapped)) = check_target_levels(u.res as usize, u.sub) {
                let state = if !target_mapped || mapped_tiles == 0 {
                    TileBoundState::Unmapped
                } else {
                    TileBoundState::PartialHoles(0)
                };
                let (tile_start, tile_end) = match u.sub {
                    Some(s) => (s as u64 * TILE, (s as u64 + 1) * TILE),
                    None => (0, total_tiles as u64 * TILE),
                };
                record_and_log(
                    dedup,
                    u,
                    tile_start,
                    tile_end,
                    Scope::VramTarget,
                    state,
                    mapped_tiles > 0,
                    frame,
                    &mut emit,
                );
            }
        }
    }
    if !va_ranges.is_empty() {
        check_va_ranges(&va_ranges, &mut |range_idx, run_start, run_end, state, first64k_bound| {
            let u = &uses[va_to_use[range_idx]];
            for (part, ()) in split_run_by_scope(u, run_start, run_end) {
                if let Some((ps, pe, scope)) = part {
                    record_and_log(dedup, u, ps, pe, scope, state, first64k_bound, frame, &mut emit);
                }
            }
        });
    }
}

/// Submit-time check over all lists in a submission (slice form).
pub(super) fn check_submission(lists: &[*mut c_void]) {
    if !on() || lists.is_empty() {
        return;
    }
    check_submission_iter(lists.iter().copied());
}

/// Submit-time check over an iterator of command lists (does not clear per-list uses so
/// re-executed lists remain checked until Reset/Destroy).
pub(super) fn check_submission_iter(lists: impl IntoIterator<Item = *mut c_void>) {
    if !on() {
        return;
    }
    let mut uses: Vec<WriteUse> = Vec::new();
    let mut table_uavs: Vec<TableUavUse> = Vec::new();
    for list in lists {
        if list.is_null() {
            continue;
        }
        let key = list as usize;
        PENDING.read(key, |v| uses.extend_from_slice(v));
        PENDING_TABLE_UAVS.read(key, |v| table_uavs.extend_from_slice(v));
    }
    if uses.is_empty() && table_uavs.is_empty() {
        return;
    }
    let frame = super::present::frames();
    let mut guard = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let dedup = guard.get_or_insert_with(Dedup::default);
    if !uses.is_empty() {
        evaluate_uses(
            &uses,
            dedup,
            frame,
            |ranges, cb| {
                sparse::check_write_tile_runs(ranges, |i, s, e, st, first_bound| cb(i, s, e, st, first_bound));
            },
            super::vram::check_target_subresource_bound,
            |line| crate::xlog_warn!("{line}"),
        );
    }
    if !table_uavs.is_empty() {
        evaluate_table_uavs(
            &table_uavs,
            dedup,
            frame,
            |res, mip| {
                classify_table_uav_with(
                    super::depth_uav::is_unbacked_twin(res),
                    super::vram::check_target_diag(res, mip),
                    super::placements::is_superseded(res),
                )
            },
            |line| crate::xlog_warn!("{line}"),
        );
    }
}

/// Check UCL's own `CopyTextureRegion` upload pieces `(res, sub)` immediately before
/// `ExecuteCommandLists` on the upload queue.
pub(super) fn check_own_upload(uses: &[(usize, u32)]) {
    if !on() || uses.is_empty() {
        return;
    }
    let mut uniq = HashSet::with_capacity(uses.len().min(256));
    let mut items = Vec::with_capacity(uses.len().min(256));
    for &(res, sub) in uses {
        if res != 0 && uniq.insert((res, sub)) {
            items.push(WriteUse {
                res: res as u64,
                va: 0,
                asked_bytes: 0,
                reach_bytes: 0,
                reach_src: ReachSource::Exact,
                kind: Kind::OwnUpload,
                shader_key: 0,
                sub: Some(sub),
            });
        }
    }
    if items.is_empty() {
        return;
    }
    let frame = super::present::frames();
    let mut guard = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let dedup = guard.get_or_insert_with(Dedup::default);
    evaluate_uses(
        &items,
        dedup,
        frame,
        |_, _| {},
        super::vram::check_target_subresource_bound,
        |line| crate::xlog_warn!("{line}"),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_eval(
        uses: &[WriteUse],
        tile_states: impl Fn(u64) -> TileBoundState,
    ) -> (Vec<String>, Dedup) {
        let mut dedup = Dedup::default();
        let mut lines = Vec::new();
        evaluate_uses(
            uses,
            &mut dedup,
            42,
            |ranges, cb| {
                for (idx, &(va, len)) in ranges.iter().enumerate() {
                    let first_tile = va & TILE_MASK;
                    let end_tile = align_up_tile(va.saturating_add(len));
                    let first_bound = tile_states(first_tile) == TileBoundState::Bound;
                    let mut cur_start = None;
                    let mut cur_state = TileBoundState::Bound;
                    let mut t = first_tile;
                    while t < end_tile {
                        let st = tile_states(t);
                        if st == TileBoundState::Bound {
                            if let Some(s) = cur_start.take() {
                                cb(idx, s, t, cur_state, first_bound);
                            }
                        } else if cur_start.is_none() {
                            cur_start = Some(t);
                            cur_state = st;
                        } else if cur_state != st {
                            let s = cur_start.unwrap();
                            cb(idx, s, t, cur_state, first_bound);
                            cur_start = Some(t);
                            cur_state = st;
                        }
                        t = t.saturating_add(TILE);
                    }
                    if let Some(s) = cur_start {
                        cb(idx, s, end_tile, cur_state, first_bound);
                    }
                }
            },
            |res, sub| match (res, sub) {
                (0xB00B, _) => Some((0, 4, false)),
                (0xC00C, Some(0)) => Some((2, 8, true)),
                (0xC00C, Some(1)) => Some((2, 8, true)),
                (0xD00D, _) => Some((1, 4, true)),
                _ => None,
            },
            |line| lines.push(line),
        );
        (lines, dedup)
    }

    #[test]
    fn root_uav_first_64k_bound_tail_unbound_unknown_size() {
        let base = 0x40_0000_0000u64;
        let uses = [WriteUse {
            res: 0,
            va: base,
            asked_bytes: 64 << 10,
            reach_bytes: 512 << 10,
            reach_src: ReachSource::UnknownProbe,
            kind: Kind::RootUavCs,
            shader_key: 0xDEAD_BEEF,
            sub: None,
        }];
        let (lines, _) = run_eval(&uses, |t| {
            if t == base { TileBoundState::Bound } else { TileBoundState::Unmapped }
        });
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("kind=root_uav_cs"), "{}", lines[0]);
        assert!(lines[0].contains("scope=after_first_64k"), "{}", lines[0]);
        assert!(lines[0].contains("first64k=true"), "{}", lines[0]);
        assert!(lines[0].contains("(7x64K)"), "{}", lines[0]);
        assert!(lines[0].contains("reach=524288(probe)"), "{}", lines[0]);
        assert!(lines[0].contains("shader=0xdeadbeef"), "{}", lines[0]);
    }

    #[test]
    fn root_uav_known_buf_past_asked_reports_past_asked_scope() {
        let base = 0x41_0000_0000u64;
        let uses = [WriteUse {
            res: 0,
            va: base,
            asked_bytes: 64 << 10,
            reach_bytes: 512 << 10,
            reach_src: ReachSource::KnownBuf,
            kind: Kind::RootUavGfx,
            shader_key: 0x1234,
            sub: None,
        }];
        let (lines, _) = run_eval(&uses, |t| {
            if t == base { TileBoundState::Bound } else { TileBoundState::Unmapped }
        });
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("scope=past_asked"), "{}", lines[0]);
        assert!(lines[0].contains("first64k=true"), "{}", lines[0]);
        assert!(lines[0].contains("(7x64K)"), "{}", lines[0]);
        assert!(lines[0].contains("reach=524288(buf)"), "{}", lines[0]);
    }

    #[test]
    fn root_uav_first_tile_unbound_splits_asked_and_tail() {
        let base = 0x42_0000_0000u64;
        let uses = [WriteUse {
            res: 0,
            va: base,
            asked_bytes: 64 << 10,
            reach_bytes: 512 << 10,
            reach_src: ReachSource::UnknownProbe,
            kind: Kind::RootUavCs,
            shader_key: 0x55,
            sub: None,
        }];
        let (lines, _) = run_eval(&uses, |_| TileBoundState::Unmapped);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("scope=in_asked") && lines[0].contains("first64k=false") && lines[0].contains("(1x64K)"), "{}", lines[0]);
        assert!(lines[1].contains("scope=after_first_64k") && lines[1].contains("first64k=false") && lines[1].contains("(7x64K)"), "{}", lines[1]);
    }

    #[test]
    fn copy_clear_states_dedup_and_vram_target() {
        let base = 0x43_0000_0000u64;
        let uses = [
            WriteUse {
                res: 0xA001,
                va: base,
                asked_bytes: 192 << 10,
                reach_bytes: 192 << 10,
                reach_src: ReachSource::Exact,
                kind: Kind::CopyBuffer,
                shader_key: 0,
                sub: None,
            },
            WriteUse {
                res: 0xA001,
                va: base,
                asked_bytes: 192 << 10,
                reach_bytes: 192 << 10,
                reach_src: ReachSource::Exact,
                kind: Kind::CopyBuffer,
                shader_key: 0,
                sub: None,
            },
            WriteUse {
                res: 0xB00B,
                va: 0,
                asked_bytes: 0,
                reach_bytes: 0,
                reach_src: ReachSource::Exact,
                kind: Kind::ClearUav,
                shader_key: 0,
                sub: None,
            },
        ];
        let (lines, dedup) = run_eval(&uses, |t| match (t - base) / TILE {
            0 => TileBoundState::Lazy,
            1 => TileBoundState::PartialHoles(0x00FF),
            _ => TileBoundState::PartNotReady,
        });
        assert_eq!(lines.len(), 4);
        assert!(lines[0].contains("scope=vram_target") && lines[0].contains("kind=clear_uav"), "{}", lines[0]);
        assert!(lines[1].contains("state=lazy"), "{}", lines[1]);
        assert!(lines[2].contains("state=holes(0x00ff)"), "{}", lines[2]);
        assert!(lines[3].contains("state=part_not_ready"), "{}", lines[3]);
        assert_eq!(dedup.seen.len(), 4);
    }

    #[test]
    fn placed_vram_target_checked_even_when_va_present_and_own_upload_dedups_by_sub() {
        let base = 0x45_0000_0000u64;
        let uses = [
            // Placed VRAM texture with BOTH `va != 0` and `res != 0` must still run `check_target_levels`.
            WriteUse {
                res: 0xD00D,
                va: base,
                asked_bytes: 64 << 10,
                reach_bytes: 64 << 10,
                reach_src: ReachSource::Exact,
                kind: Kind::CopyTexSub,
                shader_key: 0,
                sub: Some(0),
            },
            // OwnUpload checks per `(res, sub)` and dedups repeats.
            WriteUse {
                res: 0xC00C,
                va: 0,
                asked_bytes: 0,
                reach_bytes: 0,
                reach_src: ReachSource::Exact,
                kind: Kind::OwnUpload,
                shader_key: 0,
                sub: Some(0),
            },
            WriteUse {
                res: 0xC00C,
                va: 0,
                asked_bytes: 0,
                reach_bytes: 0,
                reach_src: ReachSource::Exact,
                kind: Kind::OwnUpload,
                shader_key: 0,
                sub: Some(0),
            },
            WriteUse {
                res: 0xC00C,
                va: 0,
                asked_bytes: 0,
                reach_bytes: 0,
                reach_src: ReachSource::Exact,
                kind: Kind::OwnUpload,
                shader_key: 0,
                sub: Some(1),
            },
        ];
        let (lines, dedup) = run_eval(&uses, |_| TileBoundState::Bound);
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert!(lines[0].contains("kind=copy_tex_sub") && lines[0].contains("scope=vram_target") && lines[0].contains("sub=0"), "{}", lines[0]);
        assert!(lines[1].contains("kind=own_upload") && lines[1].contains("scope=vram_target") && lines[1].contains("sub=0"), "{}", lines[1]);
        assert!(lines[2].contains("kind=own_upload") && lines[2].contains("scope=vram_target") && lines[2].contains("sub=1"), "{}", lines[2]);
        assert_eq!(dedup.seen.len(), 3);
    }

    #[test]
    fn pending_list_stamp_pso_and_forget() {
        let prev = TEST_ENABLED_OVERRIDE.swap(2, std::sync::atomic::Ordering::Relaxed);
        let list = 0x7E57_0001usize;
        let _ = PENDING.remove(list);
        push_use(
            list,
            WriteUse {
                res: 0,
                va: 0x44_0000_0000,
                asked_bytes: 64 << 10,
                reach_bytes: 512 << 10,
                reach_src: ReachSource::UnknownProbe,
                kind: Kind::RootUavCs,
                shader_key: 0,
                sub: None,
            },
        );
        stamp_pso(list, 0xABCD);
        let mut got = Vec::new();
        PENDING.read(list, |v| got.extend_from_slice(v));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].shader_key, 0xABCD);
        forget_list(list);
        let mut after = Vec::new();
        PENDING.read(list, |v| after.extend_from_slice(v));
        assert!(after.is_empty());
        TEST_ENABLED_OVERRIDE.store(prev, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn table_uav_off_gate_records_nothing() {
        let prev = TEST_ENABLED_OVERRIDE.swap(1, std::sync::atomic::Ordering::Relaxed);
        let list = 0x7E57_1001usize;
        let _ = PENDING_TABLE_UAVS.remove(list);
        note_table_uav(list as *mut c_void, 0xAAAA_0001, 3, Some(1), 0);
        let mut got = Vec::new();
        PENDING_TABLE_UAVS.read(list, |v| got.extend_from_slice(v));
        assert!(got.is_empty());
        TEST_ENABLED_OVERRIDE.store(prev, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn table_uav_emits_all_five_states_and_dedups() {
        let uses = [
            TableUavUse { list: 0x100, res: 0x1, slot: 0, mip: None, shader_key: 0xA1 },
            TableUavUse { list: 0x100, res: 0x2, slot: 1, mip: None, shader_key: 0xA2 },
            TableUavUse { list: 0x100, res: 0x3, slot: 2, mip: None, shader_key: 0xA3 },
            TableUavUse { list: 0x100, res: 0x4, slot: 3, mip: Some(2), shader_key: 0xA4 },
            TableUavUse { list: 0x100, res: 0x5, slot: 4, mip: None, shader_key: 0xA5 },
            // duplicate of res=0x1
            TableUavUse { list: 0x100, res: 0x1, slot: 0, mip: None, shader_key: 0xA1 },
        ];
        let mut dedup = Dedup::default();
        let mut lines = Vec::new();
        evaluate_table_uavs(
            &uses,
            &mut dedup,
            99,
            |res, _| match res {
                0x1 => Some(("unmapped", "tiles=0/4".to_string())),
                0x2 => Some(("superseded", "placement=superseded".to_string())),
                0x3 => Some(("held_unmap_past_hold", "tiles=0/8".to_string())),
                0x4 => Some(("unbacked_level", "mips=4 tiles=2/8".to_string())),
                0x5 => Some(("lazy_zero_depth_uav", "depth_twin=0B".to_string())),
                _ => None,
            },
            |line| lines.push(line),
        );
        assert_eq!(lines.len(), 5, "{lines:?}");
        assert!(lines[0].contains("kind=table_uav res=0x1 desc=tiles=0/4 mip=- state=unmapped slot=0 shader=0xa1 list=0x100 frame=99"), "{}", lines[0]);
        assert!(lines[1].contains("state=superseded slot=1"), "{}", lines[1]);
        assert!(lines[2].contains("state=held_unmap_past_hold slot=2"), "{}", lines[2]);
        assert!(lines[3].contains("mip=2 state=unbacked_level slot=3"), "{}", lines[3]);
        assert!(lines[4].contains("state=lazy_zero_depth_uav slot=4"), "{}", lines[4]);
        assert_eq!(dedup.seen_table_uavs.len(), 5);
    }

    #[test]
    fn table_uav_held_bound_stops_before_superseded_and_caps_are_independent() {
        assert_eq!(
            classify_table_uav_with(
                false,
                Some((super::super::vram::TargetDiagState::HeldBound, String::new())),
                true,
            ),
            None,
            "active HeldUnmap must NOT fall through to placements::is_superseded"
        );
        assert_eq!(
            classify_table_uav_with(false, None, true),
            Some(("superseded", "placement=superseded".to_string()))
        );
        assert_eq!(
            classify_table_uav_with(true, Some((super::super::vram::TargetDiagState::HeldBound, String::new())), false),
            Some(("lazy_zero_depth_uav", "depth_twin=0B".to_string()))
        );

        let mut dedup = Dedup::default();
        for i in 0..MAX_TABLE_UAV_DEDUP {
            dedup.seen_table_uavs.insert(TableUavDedupKey {
                res: i + 1,
                slot: 0,
                mip: None,
                state: "unmapped",
                shader_key: 0,
            });
        }
        let mut p2_lines = Vec::new();
        evaluate_table_uavs(
            &[TableUavUse { list: 1, res: 0xDEAD, slot: 0, mip: None, shader_key: 0 }],
            &mut dedup,
            10,
            |_, _| Some(("unmapped", "tiles=0/1".into())),
            |l| p2_lines.push(l),
        );
        assert_eq!(p2_lines.len(), 1);
        assert!(p2_lines[0].contains("table_uav dedup cap reached"), "{}", p2_lines[0]);

        // Phase 1 must NOT be silenced by a full table_uav dedup table.
        let mut p1_lines = Vec::new();
        evaluate_uses(
            &[WriteUse {
                res: 0xB00B,
                va: 0,
                asked_bytes: 0,
                reach_bytes: 0,
                reach_src: ReachSource::Exact,
                kind: Kind::ClearUav,
                shader_key: 0,
                sub: None,
            }],
            &mut dedup,
            10,
            |_, _| {},
            |_, _| Some((0, 4, false)),
            |l| p1_lines.push(l),
        );
        assert_eq!(p1_lines.len(), 1, "phase 1 must still emit when table_uav cap is full");
        assert!(p1_lines[0].contains("kind=clear_uav"), "{}", p1_lines[0]);
    }

    #[test]
    fn copy_tex_sub_unknown_size_does_not_expand_to_16mb_and_counts_skipped() {
        let before = unknown_copy_size_skipped();
        let err = resolve_copy_va_span(None, None, Some(0x24a0_bf0000), 0, u64::MAX);
        assert_eq!(err, Err(true), "unknown size must NOT expand to MAX_CHECK_BYTES (16 MiB)");
        assert_eq!(unknown_copy_size_skipped(), before + 1);
        let ok = resolve_copy_va_span(None, None, Some(0x24a0_bf0000), 0, 24 * 1024);
        assert_eq!(ok, Ok((0x24a0_bf0000, 24 * 1024)));
        assert_eq!(unknown_copy_size_skipped(), before + 1);
    }
}

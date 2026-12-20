//! What a ray traversal of the title's acceleration structures reads, asked of the GPU views.
//!
//! The title's shaders walk a top level from its root, jump through each instance node into a
//! bottom level by address and read parent pointers on the way back (`bvh`); only the view of
//! the top level is ever made. So the structures are walked on the CPU side of the views
//! (`bvh::walk_scene`) and every tile reached is asked for (`gpu_view_demand::want`): when the view is
//! made, and again – once a frame at most – after the CPU wrote a tile a walk read.

use super::gpu_view_demand::{self, Path};
use crate::gpu::bvh;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, LazyLock, Mutex};
use std::time::Instant;

/// top levels kept (the one walked least lately goes)
const TOPS: usize = 64;
/// bottom levels kept: past it all are forgotten (walked again with the next top level)
const BOTTOMS: usize = 1 << 16;
/// top levels walked again a frame
const A_FRAME: usize = 2;
/// Maximum backoff shift (`1 << 6 = 64` frames) for repeated transient-incomplete walks.
const MAX_RETRY_SHIFT: u8 = 6;
/// Cap on per-tile CPU write entries tracked during an active walk; exceeding it fails closed.
const IN_FLIGHT_TILES_CAP: usize = 65_536;
/// Padding (in 64 KiB tiles = 4 MiB each side) around registered BVH tile runs so growing
/// TLAS/BLAS structures and neighbor BLASes in the same BVH pool still track mid-walk writes
/// without letting unrelated process-wide CPU writes overflow `in_flight_tiles`.
const BVH_SPAN_PAD_TILES: u64 = 64;
/// Threshold (microseconds) for explicit slow-walk phase-breakdown logging (10 ms).
const SLOW_WALK_LOG_US: u64 = 10_000;
const TILE: u64 = bvh::WALK_TILE;

struct Top {
    va: u64,
    /// tiles of its own walk, and the CPU tiles they show (including unreadable watched tiles)
    tiles: Vec<(u64, u64)>,
    cpu: Vec<u64>,
    referenced: Vec<u64>,
    nodes: u64,
    stale: bool,
    /// a watched tile (top or referenced bottom) was written since the last walk
    dirty_write: bool,
    /// exponential backoff shift for consecutive transient-incomplete walks without progress
    retry_shift: u8,
    /// earliest `Reg::frame` eligible for a backoff retry when `!dirty_write`
    next_retry_frame: u64,
    walking: bool,
    /// the frame of its last walk, and `gpu_view_demand::generation` then
    frame: u64,
    gen: (u64, u64),
    /// Per-TLAS-VA diagnostic telemetry.
    first_valid_frame: Option<u64>,
    dirty_hits: u64,
    attempts: u64,
    invalidations: u64,
    published_ranges: usize,
    last_lag_us: u64,
}

/// Pre-suppression per-top walk outcome, invalidation-predicate, stale-cause, cut-reason,
/// unreadable-tile, and cache statistics (Codex #2474). Updated on every `finish_walk_checked` /
/// `abort_walk` BEFORE parity log suppression (`should_emit_parity_log`).
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct TopWalkCounters {
    // Outcome counters (sum == attempts across completed/aborted walks):
    valid: u64,
    invalidated: u64,
    top_and_blas_stale: u64,
    top_stale: u64,
    blas_stale: u64,
    dirty_write_stale: u64,
    aborted: u64,
    // Individual invalidation-predicate counters:
    inv_va_remap: u64,
    inv_asks_forgotten: u64,
    inv_overflow: u64,
    inv_top_dirty: u64,
    inv_top_in_flight: u64,
    inv_top_tile_write: u64,
    inv_top_tile_filtered: u64,
    inv_bottom_in_flight: u64,
    inv_bottom_tile_write: u64,
    inv_bottom_tile_filtered: u64,
    // Non-invalidation stale causes:
    stale_top_zero_hdr: u64,
    stale_top_unreadable: u64,
    stale_blas_unreadable: u64,
    stale_bottoms_cleared: u64,
    // Parity suppression counter:
    parity_suppressed: u64,
    // Cut reason counts:
    cut_header_unreadable: u64,
    cut_node_unreadable: u64,
    cut_bad_node_id: u64,
    cut_parent_oob: u64,
    cut_caps: u64,
    cut_other: u64,
    // Cumulative walk cache and unreadable-tile diagnostics:
    cache_hits: u64,
    cache_misses: u64,
    neg_cache_hits: u64,
    unreadable_tiles: u64,
}

impl TopWalkCounters {
    #[cfg(test)]
    fn outcome_sum(self) -> u64 {
        self.valid
            .saturating_add(self.invalidated)
            .saturating_add(self.top_and_blas_stale)
            .saturating_add(self.top_stale)
            .saturating_add(self.blas_stale)
            .saturating_add(self.dirty_write_stale)
            .saturating_add(self.aborted)
    }

    fn record_scene_diag(&mut self, s: &bvh::Scene) {
        match s.cut {
            None => {}
            Some("header unreadable") => {
                self.cut_header_unreadable = self.cut_header_unreadable.saturating_add(1);
            }
            Some("node unreadable") => {
                self.cut_node_unreadable = self.cut_node_unreadable.saturating_add(1);
            }
            Some("bad node id") => {
                self.cut_bad_node_id = self.cut_bad_node_id.saturating_add(1);
            }
            Some("parent pointer out of range") => {
                self.cut_parent_oob = self.cut_parent_oob.saturating_add(1);
            }
            Some("node cap" | "byte cap" | "bottom-level cap") => {
                self.cut_caps = self.cut_caps.saturating_add(1);
            }
            Some(_) => {
                self.cut_other = self.cut_other.saturating_add(1);
            }
        }
        self.cache_hits = self.cache_hits.saturating_add(s.stats.cache_hits);
        self.cache_misses = self.cache_misses.saturating_add(s.stats.cache_misses);
        self.neg_cache_hits = self.neg_cache_hits.saturating_add(s.stats.neg_cache_hits);
        let unr: u64 = s
            .top
            .unreadable_tiles
            .iter()
            .chain(s.bottoms.iter().flat_map(|b| &b.unreadable_tiles))
            .map(|&(_, len)| len / TILE)
            .sum();
        self.unreadable_tiles = self.unreadable_tiles.saturating_add(unr);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TopTelemetry {
    va: u64,
    frame: u64,
    nodes: u64,
    first_valid_frame: Option<u64>,
    dirty_hits: u64,
    gen: (u64, u64),
    attempts: u64,
    invalidations: u64,
    published_ranges: usize,
    lag_us: u64,
    just_became_valid: bool,
    just_hit_max_backoff: bool,
    counters: TopWalkCounters,
}

fn format_top_telemetry_line(t: &TopTelemetry) -> String {
    let first_valid = match t.first_valid_frame {
        Some(f) => f.to_string(),
        None => "none".to_string(),
    };
    let c = t.counters;
    format!(
        "D3D12.X: bvh_want top va={:#x} first_valid_frame={} dirty_hits={} gen=({},{}) attempts={} invalidations={} published_ranges={} lag_us={} outcomes(valid={} inv={} top_blas={} top={} blas={} dirty={} abort={}) suppressed={}",
        t.va,
        first_valid,
        t.dirty_hits,
        t.gen.0,
        t.gen.1,
        t.attempts,
        t.invalidations,
        t.published_ranges,
        t.lag_us,
        c.valid,
        c.invalidated,
        c.top_and_blas_stale,
        c.top_stale,
        c.blas_stale,
        c.dirty_write_stale,
        c.aborted,
        c.parity_suppressed,
    )
}

fn format_max_backoff_line(t: &TopTelemetry, cut: Option<&str>) -> String {
    format!(
        "D3D12.X: bvh_want top reached max retry backoff ({} frames): va={:#x} frame={} attempts={} nodes={} cut={}",
        1u64 << MAX_RETRY_SHIFT,
        t.va,
        t.frame,
        t.attempts,
        t.nodes,
        cut.unwrap_or("none"),
    )
}

/// Parse `UCL_BVH_PARITY_LOG`: opt-in canonical BVH parity capture (defaults to `false`; enabled
/// only when explicitly set to `1`, `true`, or `on`).
fn parse_parity_log_enabled(env: Option<&str>) -> bool {
    env.map(str::trim)
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on"))
}

fn parity_log_enabled() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let raw = std::env::var("UCL_BVH_PARITY_LOG").ok();
        let on = parse_parity_log_enabled(raw.as_deref());
        if on {
            crate::xlog_info!(
                "D3D12.X: UCL_BVH_PARITY_LOG=1: canonical BVH sync/async parity capture enabled"
            );
        }
        on
    });
    *ON
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WalkMode {
    Sync,
    Async,
}

impl WalkMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Sync => "sync",
            Self::Async => "async",
        }
    }
}

const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;
/// Number of canonical BLAS entries emitted per `bvh_parity` log line so large scenes (`> 512`
/// BLAS) chunk losslessly across `part=1/K..K/K` continuation lines with zero truncation.
const PARITY_LOG_BLASES_PER_LINE: usize = 128;
const PARITY_LOG_HEARTBEAT_FRAMES: u64 = 60;

#[inline]
fn fnv1a_u64(mut h: u64, v: u64) -> u64 {
    for b in v.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(FNV1A_PRIME);
    }
    h
}

fn canonicalize_rel_tiles(base: u64, raw: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut merged = raw.to_vec();
    coalesce_tile_runs_in_place(&mut merged);
    let mut rel: Vec<(u64, u64)> = merged
        .into_iter()
        .map(|(at, len)| (at.wrapping_sub(base), len))
        .collect();
    rel.sort_unstable();
    rel
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CanonicalBlasParity {
    /// BLAS base VA normalized relative to `reloc_base` (`blas_va.wrapping_sub(reloc_base)`).
    rel_va: u64,
    /// Walked or cached node count of this BLAS.
    nodes: u64,
    /// Whether this BLAS is currently marked stale.
    stale: bool,
    /// `true` when this BLAS came from the cached `Reg::bottoms` map rather than freshly walked.
    cached: bool,
    /// Coalesced, sorted tile runs normalized relative to `blas_va`: `(tile_start - blas_va, len)`.
    rel_tiles: Vec<(u64, u64)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CanonicalBvhParity {
    mode: WalkMode,
    frame: u64,
    present_seq: u64,
    walk_seq: u64,
    gen: (u64, u64),
    reloc_base: u64,
    tlas_rel: u64,
    top_nodes: u64,
    total_nodes: u64,
    /// `true` iff the walk completed without invalidation and neither the top nor any referenced
    /// BLAS remains stale.
    valid: bool,
    /// Machine-readable reason when `!valid` (`"none"` when `valid == true`).
    stale_reason: &'static str,
    invalidated: bool,
    /// Cumulative invalidation count recorded on this top (`Top::invalidations`).
    invalidations: u64,
    /// Coalesced, sorted top tile runs normalized relative to `tlas_va`.
    top_rel_tiles: Vec<(u64, u64)>,
    /// Canonical sorted referenced BLAS entries (including cached bottoms).
    blases: Vec<CanonicalBlasParity>,
    /// Deterministic 64-bit FNV-1a digest over canonical TLAS + sorted reloc-normalized BLAS
    /// identities + per-BLAS sorted tile runs (independent of mode, seq, cache hit, and order).
    digest: u64,
    /// Deterministic 64-bit FNV-1a digest over address-agnostic sorted BLAS `(nodes, rel_tiles)`
    /// + top `(top_nodes, top_rel_tiles)` for cross-run heap-layout parity.
    layout_digest: u64,
    /// Pre-suppression cumulative counters for this top level.
    counters: TopWalkCounters,
}

/// Select relocation base for canonical parity matching `(reloc_base, tlas_rel)`:
/// - inside GPU view windows -> `view_base`,
/// - else inside UMA aperture (e.g. Window 3 committed coherent) -> `uma_base`,
/// - else fallback -> `va`.
fn resolve_reloc_base(va: u64, view_span: (u64, u64), uma_span: Option<(u64, u64)>) -> u64 {
    let (view_base, view_len) = view_span;
    if view_len != 0 && va >= view_base && va < view_base.saturating_add(view_len) {
        return view_base;
    }
    if let Some((uma_base, uma_len)) = uma_span {
        if uma_len != 0 && va >= uma_base && va < uma_base.saturating_add(uma_len) {
            return uma_base;
        }
    }
    va
}

#[allow(clippy::too_many_arguments)]
fn capture_canonical_parity(
    r: &Reg,
    va: u64,
    mode: WalkMode,
    frame: u64,
    present_seq: u64,
    walk_seq: u64,
    gen: (u64, u64),
    reloc_base: u64,
    walked_bottoms: &HashSet<u64>,
    invalidated: bool,
) -> Option<CanonicalBvhParity> {
    let t = r.tops.iter().find(|t| t.va == va)?;
    let tlas_rel = va.wrapping_sub(reloc_base);
    let top_rel_tiles = canonicalize_rel_tiles(va, &t.tiles);
    let mut refs = t.referenced.clone();
    refs.sort_unstable();
    refs.dedup();
    let mut blases: Vec<CanonicalBlasParity> = Vec::with_capacity(refs.len());
    for blas_va in refs {
        let bottom = r
            .bottom_map_gen
            .get(&blas_va)
            .is_none_or(|&mg| mg == gen.0)
            .then(|| r.bottoms.get(&blas_va))
            .flatten();
        let rel_tiles = bottom.map_or_else(Vec::new, |b| canonicalize_rel_tiles(blas_va, &b.tiles));
        let nodes = bottom.map_or(0, |b| b.nodes);
        let settled = r
            .bottom_backoff
            .get(&blas_va)
            .is_some_and(|bb| bb.settled_incomplete);
        let stale = bottom.is_none_or(|b| b.stale && (b.dirty_write || !settled));
        let cached = !walked_bottoms.contains(&blas_va);
        blases.push(CanonicalBlasParity {
            rel_va: blas_va.wrapping_sub(reloc_base),
            nodes,
            stale,
            cached,
            rel_tiles,
        });
    }
    blases.sort_by(|a, b| {
        a.rel_va
            .cmp(&b.rel_va)
            .then(a.nodes.cmp(&b.nodes))
            .then(a.rel_tiles.cmp(&b.rel_tiles))
    });

    let bottom_nodes: u64 = blases.iter().map(|b| b.nodes).sum();
    let top_nodes = t.nodes.saturating_sub(bottom_nodes);

    let mut digest = FNV1A_OFFSET;
    digest = fnv1a_u64(digest, tlas_rel);
    digest = fnv1a_u64(digest, top_nodes);
    digest = fnv1a_u64(digest, top_rel_tiles.len() as u64);
    for &(off, len) in &top_rel_tiles {
        digest = fnv1a_u64(digest, off);
        digest = fnv1a_u64(digest, len);
    }
    digest = fnv1a_u64(digest, blases.len() as u64);
    for b in &blases {
        digest = fnv1a_u64(digest, b.rel_va);
        digest = fnv1a_u64(digest, b.nodes);
        digest = fnv1a_u64(digest, b.rel_tiles.len() as u64);
        for &(off, len) in &b.rel_tiles {
            digest = fnv1a_u64(digest, off);
            digest = fnv1a_u64(digest, len);
        }
    }

    let mut layout_items: Vec<(u64, &[(u64, u64)])> =
        blases.iter().map(|b| (b.nodes, b.rel_tiles.as_slice())).collect();
    layout_items.sort_unstable();
    let mut layout_digest = FNV1A_OFFSET;
    layout_digest = fnv1a_u64(layout_digest, top_nodes);
    layout_digest = fnv1a_u64(layout_digest, top_rel_tiles.len() as u64);
    for &(off, len) in &top_rel_tiles {
        layout_digest = fnv1a_u64(layout_digest, off);
        layout_digest = fnv1a_u64(layout_digest, len);
    }
    layout_digest = fnv1a_u64(layout_digest, layout_items.len() as u64);
    for (nodes, runs) in layout_items {
        layout_digest = fnv1a_u64(layout_digest, nodes);
        layout_digest = fnv1a_u64(layout_digest, runs.len() as u64);
        for &(off, len) in runs {
            layout_digest = fnv1a_u64(layout_digest, off);
            layout_digest = fnv1a_u64(layout_digest, len);
        }
    }

    let any_blas_stale = blases.iter().any(|b| b.stale);
    let valid = !invalidated && !t.stale && !any_blas_stale;
    let stale_reason = if valid {
        "none"
    } else if invalidated {
        "invalidated"
    } else if t.dirty_write {
        "dirty_write"
    } else if t.stale && any_blas_stale {
        "top_and_blas_stale"
    } else if t.stale {
        "top_stale"
    } else {
        "blas_stale"
    };

    let counters = r.top_counters.get(&va).copied().unwrap_or_default();
    Some(CanonicalBvhParity {
        mode,
        frame,
        present_seq,
        walk_seq,
        gen,
        reloc_base,
        tlas_rel,
        top_nodes,
        total_nodes: t.nodes,
        valid,
        stale_reason,
        invalidated,
        invalidations: t.invalidations,
        top_rel_tiles,
        blases,
        digest,
        layout_digest,
        counters,
    })
}

fn format_tile_runs(runs: &[(u64, u64)]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for (i, &(off, len)) in runs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(&mut out, "{off:#x}+{len:#x}");
    }
    out
}

fn append_blas_entries(out: &mut String, entries: &[CanonicalBlasParity]) {
    use std::fmt::Write as _;
    for (i, b) in entries.iter().enumerate() {
        if i > 0 {
            out.push(';');
        }
        let src_tag = if b.cached { 'c' } else { 'w' };
        let stale_tag = if b.stale { "!" } else { "" };
        let _ = write!(
            out,
            "{:#x}:{}:{}{}:({})",
            b.rel_va,
            b.nodes,
            src_tag,
            stale_tag,
            format_tile_runs(&b.rel_tiles),
        );
    }
}

fn format_parity_log_lines(p: &CanonicalBvhParity) -> Vec<String> {
    let cached_count = p.blases.iter().filter(|b| b.cached).count();
    let total_parts = p.blases.len().div_ceil(PARITY_LOG_BLASES_PER_LINE).max(1);
    let mut lines = Vec::with_capacity(total_parts);

    let first_len = p.blases.len().min(PARITY_LOG_BLASES_PER_LINE);
    let c = p.counters;
    let mut first = format!(
        "D3D12.X: bvh_parity mode={} frame={} present={} walk={} gen=({},{}) tlas_rel={:#x} reloc_base={:#x} valid={} stale_reason={} invalidated={} invalidations={} blas_count={} cached_blas={} top_nodes={} total_nodes={} digest={:016x} layout_digest={:016x} pre_sup=(v={},i={},tb={},t={},b={},d={},a={},sup={}) part=1/{} top_tiles=[{}] blases=[",
        p.mode.as_str(),
        p.frame,
        p.present_seq,
        p.walk_seq,
        p.gen.0,
        p.gen.1,
        p.tlas_rel,
        p.reloc_base,
        p.valid,
        p.stale_reason,
        p.invalidated,
        p.invalidations,
        p.blases.len(),
        cached_count,
        p.top_nodes,
        p.total_nodes,
        p.digest,
        p.layout_digest,
        c.valid,
        c.invalidated,
        c.top_and_blas_stale,
        c.top_stale,
        c.blas_stale,
        c.dirty_write_stale,
        c.aborted,
        c.parity_suppressed,
        total_parts,
        format_tile_runs(&p.top_rel_tiles),
    );
    append_blas_entries(&mut first, &p.blases[..first_len]);
    first.push(']');
    lines.push(first);

    for (chunk_idx, chunk) in p.blases[first_len..]
        .chunks(PARITY_LOG_BLASES_PER_LINE)
        .enumerate()
    {
        let part_num = chunk_idx + 2;
        let mut line = format!(
            "D3D12.X: bvh_parity mode={} frame={} present={} walk={} tlas_rel={:#x} reloc_base={:#x} valid={} blas_count={} digest={:016x} part={}/{} blases=[",
            p.mode.as_str(),
            p.frame,
            p.present_seq,
            p.walk_seq,
            p.tlas_rel,
            p.reloc_base,
            p.valid,
            p.blases.len(),
            p.digest,
            part_num,
            total_parts,
        );
        append_blas_entries(&mut line, chunk);
        line.push(']');
        lines.push(line);
    }

    lines
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ParityEmitState {
    frame: u64,
    digest: u64,
    valid: bool,
    stale_reason: &'static str,
}

fn should_emit_parity_log<K: Eq + std::hash::Hash>(
    last_by_tlas: &mut HashMap<K, ParityEmitState>,
    tlas_key: K,
    frame: u64,
    digest: u64,
    valid: bool,
    stale_reason: &'static str,
) -> bool {
    match last_by_tlas.get(&tlas_key).copied() {
        Some(last)
            if last.digest == digest
                && last.valid == valid
                && last.stale_reason == stale_reason
                && frame.saturating_sub(last.frame) < PARITY_LOG_HEARTBEAT_FRAMES =>
        {
            false
        }
        _ => {
            if last_by_tlas.len() >= TOPS * 2 && !last_by_tlas.contains_key(&tlas_key) {
                last_by_tlas.clear();
            }
            last_by_tlas.insert(
                tlas_key,
                ParityEmitState { frame, digest, valid, stale_reason },
            );
            true
        }
    }
}

struct Bottom {
    tiles: Vec<(u64, u64)>,
    cpu: Vec<u64>,
    nodes: u64,
    stale: bool,
    dirty_write: bool,
}

/// Per-BLAS exponential retry backoff and settled-incomplete state (stored in `Reg::bottom_backoff`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BottomBackoff {
    retry_shift: u8,
    next_retry_frame: u64,
    settled_incomplete: bool,
}

#[derive(Default)]
struct Reg {
    tops: Vec<Top>,
    bottoms: HashMap<u64, Bottom>,
    /// `kernelx::gpu_view_map_gen()` at which each cached `Bottom` in `bottoms` was walked.
    bottom_map_gen: HashMap<u64, u64>,
    /// Per-BLAS exponential backoff and settled-incomplete state (keyed by BLAS base VA).
    bottom_backoff: HashMap<u64, BottomBackoff>,
    /// Pre-suppression per-top walk counters (keyed by TLAS VA).
    top_counters: HashMap<u64, TopWalkCounters>,
    /// CPU tile (index) → the structures walked there (top level: address, bottom level: | 1)
    watch: HashMap<u64, Vec<u64>>,
    frame: u64,
    bottoms_stale: bool,
    /// Monotonic write sequence incremented when `mark_written` hits a watched structure or
    /// records a dirty tile while `active_walks > 0`.
    writes: u64,
    /// Number of walks currently in flight (`begin_walk` .. `finish_walk`).
    active_walks: usize,
    /// While `active_walks > 0`, CPU tile indices written by `mark_written` → latest `writes`
    /// sequence (including brand-new tiles not yet in `watch`). Cleared once `active_walks == 0`.
    in_flight_tiles: HashMap<u64, u64>,
    /// While `active_walks > 0`, watched top VAs written → latest `writes` sequence.
    in_flight_tops: HashMap<u64, u64>,
    /// While `active_walks > 0`, watched bottom VAs written → latest `writes` sequence.
    in_flight_bottoms: HashMap<u64, u64>,
    /// Fail-closed sequence stamped if `in_flight_tiles` exceeds `IN_FLIGHT_TILES_CAP`.
    in_flight_overflow_seq: u64,
    /// Sorted, coalesced, padded CPU tile index spans `[start, end)` covering all registered
    /// top/bottom BVH tiles while `active_walks > 0` (monotonically extended across concurrent
    /// walks so no active walk's starting spans ever shrink) so unrelated process-wide writes
    /// skip `in_flight_tiles`. Cleared once `active_walks == 0`.
    bvh_tile_spans: Vec<(u64, u64)>,
    /// Monotonic sequence incremented whenever `mark_written` skips a dirty tile outside
    /// `bvh_tile_spans` while `active_walks > 0` so warm walks discovering a brand-new
    /// out-of-span BLAS/tile can detect mid-walk writes without overflowing `in_flight_tiles`.
    in_flight_filtered_writes: u64,
    /// Per-walking-top snapshot captured at `begin_walk`: `(in_flight_filtered_writes, bvh_tile_spans)`.
    /// Removed on `finish_walk_checked` / `abort_walk` (and cleared once `active_walks == 0`).
    walk_start_state: HashMap<u64, (u64, Vec<(u64, u64)>)>,
    /// Top VAs for which the one-shot max-backoff diagnostic warning has already been logged
    /// since the last `retry_shift = 0` reset or forward walk progress.
    max_backoff_logged: HashSet<u64>,
}

static REG: LazyLock<Mutex<Reg>> = LazyLock::new(Default::default);
/// whether `Reg::watch` has a tile
static WATCHING: AtomicBool = AtomicBool::new(false);
/// monotonic generation bumped when BVH watched tiles or tile spans change
static WATCH_GEN: AtomicU64 = AtomicU64::new(0);
/// whether any top-level acceleration structure has been registered (`view_made`)
static HAS_TOPS: AtomicBool = AtomicBool::new(false);
/// number of global `walk()` calls currently in flight so `written()` tracks new tiles too
static ACTIVE_WALKS: AtomicUsize = AtomicUsize::new(0);
/// monotonic frame sequence fed to the background walker on each `PresentX`
static FRAME_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline]
fn seq_after(seq: u64, since: u64) -> bool {
    let diff = seq.wrapping_sub(since);
    diff != 0 && diff <= (u64::MAX / 2)
}

/// Parse `UCL_BVH_WALK_SYNC` / `UCL_BVH_WALK_ASYNC`: defaults to `true` (safe synchronous
/// reference on `PresentX`) unless explicitly opted into async via `UCL_BVH_WALK_SYNC=0`
/// (`false`/`off`) or `UCL_BVH_WALK_ASYNC=1` (`true`/`on`).
fn parse_sync_walk_enabled(sync_env: Option<&str>, async_env: Option<&str>) -> bool {
    if let Some(v) = sync_env.map(str::trim).filter(|s| !s.is_empty()) {
        if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") {
            return false;
        }
        if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") {
            return true;
        }
    }
    if let Some(v) = async_env.map(str::trim).filter(|s| !s.is_empty()) {
        if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") {
            return false;
        }
        if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") {
            return true;
        }
    }
    true
}

/// Safe default `true`: run `bvh_tile_demand::frame()` synchronously on `PresentX` until the background
/// async worker is verified. Opt into async via `UCL_BVH_WALK_SYNC=0` or `UCL_BVH_WALK_ASYNC=1`.
fn sync_walk_enabled() -> bool {
    static SYNC: LazyLock<bool> = LazyLock::new(|| {
        let sync_env = std::env::var("UCL_BVH_WALK_SYNC").ok();
        let async_env = std::env::var("UCL_BVH_WALK_ASYNC").ok();
        let sync = parse_sync_walk_enabled(sync_env.as_deref(), async_env.as_deref());
        if sync {
            crate::xlog_info!(
                "D3D12.X: BVH frame re-walks running synchronously on PresentX (default safe mode; set UCL_BVH_WALK_SYNC=0 or UCL_BVH_WALK_ASYNC=1 to opt into async worker)"
            );
        } else {
            crate::xlog_info!(
                "D3D12.X: BVH async background worker opted in (ucl-bvh-walk)"
            );
        }
        sync
    });
    *SYNC
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkerStatus {
    Idle,
    Running,
    Failed,
    Exited,
}

struct FrameWakeState {
    pending: bool,
    latest_frame: u64,
    enqueued_at: Option<Instant>,
    status: WorkerStatus,
    #[cfg(test)]
    stop: bool,
}

impl FrameWakeState {
    const fn new() -> Self {
        Self {
            pending: false,
            latest_frame: 0,
            enqueued_at: None,
            status: WorkerStatus::Idle,
            #[cfg(test)]
            stop: false,
        }
    }
}

/// Bounded single-slot coalescing wake state for the background BVH walk worker.
/// `PresentX` only updates `latest_frame` + sets `pending = true` and notifies the condvar (<1 µs);
/// multiple frames arriving while a walk is in flight coalesce into one wake carrying the newest
/// frame number and queue-wait lag.
struct FrameWorker {
    state: Mutex<FrameWakeState>,
    cv: Condvar,
}

impl FrameWorker {
    const fn new() -> Self {
        Self {
            state: Mutex::new(FrameWakeState::new()),
            cv: Condvar::new(),
        }
    }

    /// Ensure the background worker is running and enqueue `frame`, returning `true` if handed off
    /// to an active worker. Returns `false` (without enqueuing any wake) if spawning fails or the
    /// worker has already failed/exited so the caller falls back synchronously on this frame.
    fn enqueue_or_start(
        &self,
        frame: u64,
        spawn: impl FnOnce() -> std::io::Result<std::thread::JoinHandle<()>>,
    ) -> bool {
        let mut spawn_err = None;
        let enqueued = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match st.status {
                WorkerStatus::Running => {
                    st.latest_frame = st.latest_frame.max(frame);
                    if !st.pending {
                        st.pending = true;
                        st.enqueued_at = Some(Instant::now());
                    }
                    true
                }
                WorkerStatus::Idle => match spawn() {
                    Ok(_handle) => {
                        st.status = WorkerStatus::Running;
                        st.latest_frame = st.latest_frame.max(frame);
                        st.pending = true;
                        st.enqueued_at = Some(Instant::now());
                        true
                    }
                    Err(err) => {
                        st.status = WorkerStatus::Failed;
                        st.pending = false;
                        st.enqueued_at = None;
                        spawn_err = Some(err);
                        false
                    }
                },
                WorkerStatus::Failed | WorkerStatus::Exited => false,
            }
        };
        if let Some(err) = spawn_err {
            crate::xlog_warn!(
                "D3D12.X: failed to spawn ucl-bvh-walk worker ({err}); falling back to synchronous BVH walks"
            );
        }
        if enqueued {
            self.cv.notify_one();
        }
        enqueued
    }

    #[cfg(test)]
    fn notify_frame(&self, frame: u64) {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.latest_frame = st.latest_frame.max(frame);
            if !st.pending {
                st.pending = true;
                st.enqueued_at = Some(Instant::now());
            }
        }
        self.cv.notify_one();
    }

    fn take_pending_blocking(&self) -> Option<(u64, u64)> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if st.pending {
                st.pending = false;
                let frame = st.latest_frame;
                let lag_us = st
                    .enqueued_at
                    .take()
                    .map_or(0, |t| u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX));
                return Some((frame, lag_us));
            }
            #[cfg(test)]
            if st.stop {
                return None;
            }
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn has_pending(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).pending
    }

    fn mark_exited(&self) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.status = WorkerStatus::Exited;
        st.pending = false;
        st.enqueued_at = None;
        #[cfg(test)]
        {
            st.stop
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    #[cfg(test)]
    fn status(&self) -> WorkerStatus {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).status
    }

    #[cfg(test)]
    fn shutdown(&self) {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.stop = true;
        }
        self.cv.notify_all();
    }
}

struct WorkerExitGuard<'a>(&'a FrameWorker);

impl Drop for WorkerExitGuard<'_> {
    fn drop(&mut self) {
        let panicking = std::thread::panicking();
        let expected_stop = self.0.mark_exited();
        if panicking {
            crate::xlog_warn!(
                "D3D12.X: ucl-bvh-walk worker panicked; falling back to synchronous BVH walks"
            );
        } else if !expected_stop {
            crate::xlog_warn!(
                "D3D12.X: ucl-bvh-walk worker exited unexpectedly; falling back to synchronous BVH walks"
            );
        }
    }
}

#[cfg(test)]
thread_local! {
    static FORCE_WORKER_SPAWN_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn spawn_worker_thread(
    name: &str,
    f: impl FnOnce() + Send + 'static,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    #[cfg(test)]
    if FORCE_WORKER_SPAWN_FAILURE.with(|flag| flag.get()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::WouldBlock,
            "forced ucl-bvh-walk worker spawn failure",
        ));
    }
    std::thread::Builder::new().name(name.into()).spawn(f)
}

static FRAME_WORKER: FrameWorker = FrameWorker::new();

fn spawn_bg_worker() -> std::io::Result<std::thread::JoinHandle<()>> {
    spawn_worker_thread("ucl-bvh-walk", || {
        let _exit_guard = WorkerExitGuard(&FRAME_WORKER);
        while let Some((target_frame, lag_us)) = FRAME_WORKER.take_pending_blocking() {
            let any_invalidated = run_due_walks_at(target_frame, lag_us, WalkMode::Async, false);
            // One bounded immediate retry if a concurrent write/remap invalidated a walk
            // and no newer PresentX frame has already queued another wakeup.
            // `is_retry = true` keeps `Reg::frame` anchored so retries never drift ahead of `FRAME_SEQ`.
            if any_invalidated && !FRAME_WORKER.has_pending() {
                let _ = run_due_walks_at(target_frame, 0, WalkMode::Async, true);
            }
            bvh::trim_walk_scratch_if_idle(target_frame);
        }
    })
}

fn walk_sync(target_frame: u64) {
    let _ = run_due_walks_at(target_frame, 0, WalkMode::Sync, false);
    bvh::trim_walk_scratch_if_idle(target_frame);
}

fn dispatch_frame(
    worker: &FrameWorker,
    frame: u64,
    sync_enabled: bool,
    spawn: impl FnOnce() -> std::io::Result<std::thread::JoinHandle<()>>,
    walk_sync_fn: impl FnOnce(u64),
) {
    if sync_enabled || !worker.enqueue_or_start(frame, spawn) {
        walk_sync_fn(frame);
    }
}

fn with<R>(f: impl FnOnce(&mut Reg) -> R) -> R {
    f(&mut REG.lock().unwrap_or_else(|e| e.into_inner()))
}

/// `UCL_BVH_WALK=0`: no walk, only the 64 KiB at a structure's address (as before)
fn on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let on = std::env::var("UCL_BVH_WALK").map_or(true, |v| v.trim() != "0");
        if !on {
            crate::xlog_info!("D3D12.X: UCL_BVH_WALK=0: acceleration structures are asked for 64 KiB from their address only");
        }
        on
    });
    *ON && super::bind::view_span().1 != 0
}

/// The title's bytes behind GPU address `va` (its CPU view), false when any cannot be read (a
/// page not committed, protected `PAGE_NOACCESS`/`PAGE_GUARD`, or decommitted while read: the
/// kernel's copy fails, nothing faults).
///
/// Fast-paths committed coherent UMA windows by bypassing `kernelx::mirrors::STATE` (committed
/// windows are never GPU views), while still reading through `dstorage::read_own` so a guest
/// `VirtualProtect(PAGE_NOACCESS|PAGE_GUARD)` on any page fails closed instead of faulting.
fn read_title(va: u64, out: &mut [u8]) -> bool {
    let is_view = gpu_view_demand::is_view(va);
    if !out.is_empty() && !is_view {
        if let (Ok(at), Some(u)) = (usize::try_from(va), crate::gpu::uma::existing()) {
            if u.in_committed_window(at, out.len()) {
                return unsafe { crate::hle::dstorage::read_own(at, out.as_mut_ptr(), out.len()) };
            }
        }
    }
    let Some(c) = gpu_view_demand::cpu_run(va, out.len() as u64) else { return false };
    // Inside a `PAGE_NOACCESS` view window, `cpu_run` returning `va` itself means `Shows::Nothing`
    // or `Shows::NoView`: guaranteed unreadable without invoking `ReadProcessMemory`.
    if is_view && c == va {
        return false;
    }
    let Ok(at) = usize::try_from(c) else { return false };
    unsafe { crate::hle::dstorage::read_own(at, out.as_mut_ptr(), out.len()) }
}

/// Whole-64 KiB-tile read fast path for `bvh::walk_scene_tiled`:
/// - committed coherent UMA -> `dstorage::read_own` directly on the coherent address (bypasses
///   `mirrors::STATE`, returns `TileRead::Whole` on success or `TileRead::Partial` if a sibling
///   4 KiB page was marked `PAGE_NOACCESS`/`PAGE_GUARD` via `VirtualProtect`),
/// - unmapped `PAGE_NOACCESS` GPU-view tile (`cpu == tile_va`) -> `TileRead::Unreadable` (0 syscalls,
///   negative-cached for the whole 64 KiB tile),
/// - mapped GPU-view or sparse/plain tile -> `read_own` (`Whole` or `Partial`).
fn read_title_tile(tile_va: u64, out: &mut [u8]) -> bvh::TileRead {
    let is_view = gpu_view_demand::is_view(tile_va);
    if !out.is_empty() && !is_view {
        if let (Ok(at), Some(u)) = (usize::try_from(tile_va), crate::gpu::uma::existing()) {
            if u.in_committed_window(at, out.len()) {
                return if unsafe { crate::hle::dstorage::read_own(at, out.as_mut_ptr(), out.len()) } {
                    bvh::TileRead::Whole
                } else {
                    bvh::TileRead::Partial
                };
            }
        }
    }
    if is_view {
        let c = gpu_view_demand::cpu(tile_va);
        if c == tile_va {
            return bvh::TileRead::Unreadable;
        }
        let Ok(at) = usize::try_from(c) else { return bvh::TileRead::Unreadable };
        return if unsafe { crate::hle::dstorage::read_own(at, out.as_mut_ptr(), out.len()) } {
            bvh::TileRead::Whole
        } else {
            bvh::TileRead::Partial
        };
    }
    if read_title(tile_va, out) {
        bvh::TileRead::Whole
    } else {
        bvh::TileRead::Partial
    }
}

fn ask(tiles: &[(u64, u64)]) {
    for &(at, len) in tiles {
        gpu_view_demand::want(Path::Bvh, at, len);
    }
}

/// Whether a readable structure header is freshly allocated / all-zero (uninitialized root
/// `node == 0`, `h52 == 0`, `h56 == 0` at `level_va == va` with `nodes == 0`). Distinct from a
/// permanently malformed nonzero root (`node != 0`), which must not retry.
fn is_uninitialized_zero_header(r: &bvh::Reach, va: u64) -> bool {
    r.nodes == 0
        && r.cut == Some("bad node id")
        && r.cut_info.is_some_and(|c| {
            c.reason == "bad node id"
                && c.node == 0
                && c.h52 == 0
                && c.h56 == 0
                && c.level_va == va
        })
}

/// Whether a walk result represents a transient incomplete read (unwritten all-zero header or
/// unreadable tile that may become populated later) as opposed to a permanently malformed nonzero
/// header (`bad node id` with nonzero root / `parent pointer out of range`) or a complete/limit-capped walk.
///
/// `!r.unreadable_tiles.is_empty()` is independent transient-incomplete evidence so a box mixing a
/// malformed sibling (which records the first cut as `"bad node id"`) with an unreadable child tile
/// still retries without masking the first-cut diagnostic.
fn is_transient_incomplete(r: &bvh::Reach, va: u64) -> bool {
    !r.unreadable_tiles.is_empty()
        || matches!(r.cut, Some("node unreadable" | "header unreadable"))
        || is_uninitialized_zero_header(r, va)
        || (r.nodes == 0 && !matches!(r.cut, Some("bad node id" | "parent pointer out of range")))
}

/// The CPU tiles (indices) the GPU tiles a walk of the structure at `base` reached or failed to
/// read show (its header's when both are empty: a write there makes it worth another walk).
/// `unreadable` tiles are watched ONLY in `Reg::watch`, never passed to `gpu_view_demand::want`.
fn cpu_tiles_with(
    base: u64,
    tiles: &[(u64, u64)],
    unreadable: &[(u64, u64)],
    to_cpu: impl Fn(u64) -> u64,
) -> Vec<u64> {
    let header = [(base & !(TILE - 1), TILE)];
    let readable = if tiles.is_empty() && unreadable.is_empty() { &header[..] } else { tiles };
    let mut out: Vec<u64> = readable
        .iter()
        .chain(unreadable.iter())
        .flat_map(|&(at, len)| (0..len / TILE).map(move |k| at + k * TILE))
        .flat_map(|t| {
            let c = to_cpu(t);
            [c / TILE, (c + TILE - 1) / TILE]
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn cpu_tiles(base: u64, tiles: &[(u64, u64)], unreadable: &[(u64, u64)]) -> Vec<u64> {
    let uma = crate::gpu::uma::existing();
    cpu_tiles_with(base, tiles, unreadable, |t| {
        if !gpu_view_demand::is_view(t)
            && usize::try_from(t)
                .ok()
                .is_some_and(|at| uma.is_some_and(|u| u.is_committed(at)))
        {
            t
        } else {
            gpu_view_demand::cpu(t)
        }
    })
}

fn watch(w: &mut HashMap<u64, Vec<u64>>, cpu: &[u64], key: u64, on: bool) {
    for t in cpu {
        let keys = w.entry(*t).or_default();
        keys.retain(|&k| k != key);
        if on {
            keys.push(key);
        } else if keys.is_empty() {
            w.remove(t);
        }
    }
}

fn propagate_bottoms_stale(r: &mut Reg) {
    if !std::mem::take(&mut r.bottoms_stale) {
        return;
    }
    let Reg { tops, bottoms, bottom_backoff, max_backoff_logged, .. } = r;
    for t in tops.iter_mut() {
        let mut any_stale = false;
        let mut any_written = false;
        for a in &t.referenced {
            if let Some(b) = bottoms.get(a) {
                let settled = bottom_backoff
                    .get(a)
                    .is_some_and(|bb| bb.settled_incomplete);
                if b.stale && (b.dirty_write || !settled) {
                    any_stale = true;
                }
                if b.dirty_write {
                    any_written = true;
                }
                if any_stale && any_written {
                    break;
                }
            }
        }
        if any_stale {
            t.stale = true;
        }
        if any_written {
            t.dirty_write = true;
            t.dirty_hits = t.dirty_hits.saturating_add(1);
            t.retry_shift = 0;
            t.next_retry_frame = 0;
            max_backoff_logged.remove(&t.va);
        }
    }
}

fn coalesce_tile_runs_in_place(tiles: &mut Vec<(u64, u64)>) {
    tiles.retain(|&(_, len)| len > 0);
    if tiles.len() <= 1 {
        return;
    }
    tiles.sort_unstable_by_key(|&(at, len)| (at, at.saturating_add(len)));
    let mut write = 0usize;
    for read in 1..tiles.len() {
        let (prev_at, prev_len) = tiles[write];
        let (cur_at, cur_len) = tiles[read];
        let prev_end = prev_at.saturating_add(prev_len);
        if prev_end >= cur_at {
            let merged_end = prev_end.max(cur_at.saturating_add(cur_len));
            tiles[write].1 = merged_end - prev_at;
        } else {
            write += 1;
            tiles[write] = (cur_at, cur_len);
        }
    }
    tiles.truncate(write + 1);
}

fn merge_tile_runs(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    coalesce_tile_runs_in_place(&mut out);
    out
}

fn merge_sorted_u64(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out.sort_unstable();
    out.dedup();
    out
}

/// Compute coalesced intervals in `after` not already covered by `before`. Both inputs must be
/// sorted, non-overlapping `(at, len)` runs (as produced by `coalesce_tile_runs_in_place`).
fn subtract_tile_runs(after: &[(u64, u64)], before: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut j = 0usize;
    for &(a_start, a_len) in after {
        if a_len == 0 {
            continue;
        }
        let a_end = a_start.saturating_add(a_len);
        let mut cur = a_start;
        while j < before.len() && before[j].0.saturating_add(before[j].1) <= cur {
            j += 1;
        }
        let mut k = j;
        while k < before.len() && cur < a_end {
            let (b_start, b_len) = before[k];
            if b_len == 0 {
                k += 1;
                continue;
            }
            let b_end = b_start.saturating_add(b_len);
            if b_start >= a_end {
                break;
            }
            if b_start > cur {
                out.push((cur, b_start - cur));
            }
            cur = cur.max(b_end);
            if b_end <= a_end {
                k += 1;
            } else {
                break;
            }
        }
        if cur < a_end {
            out.push((cur, a_end - cur));
        }
    }
    out
}

fn extend_bvh_tile_spans(r: &mut Reg) {
    if r.watch.is_empty() {
        return;
    }
    let mut spans = std::mem::take(&mut r.bvh_tile_spans);
    spans.reserve(r.watch.len());
    for &tile in r.watch.keys() {
        let lo = tile.saturating_sub(BVH_SPAN_PAD_TILES);
        let hi = tile.saturating_add(1).saturating_add(BVH_SPAN_PAD_TILES);
        spans.push((lo, hi));
    }
    spans.sort_unstable();
    let mut write = 0usize;
    for read in 1..spans.len() {
        let (lo, hi) = spans[read];
        if lo <= spans[write].1 {
            spans[write].1 = spans[write].1.max(hi);
        } else {
            write += 1;
            spans[write] = (lo, hi);
        }
    }
    spans.truncate(write + 1);
    r.bvh_tile_spans = spans;
    WATCH_GEN.fetch_add(1, Ordering::Release);
}

#[inline]
fn overlaps_tile_spans(spans: &[(u64, u64)], tile: u64) -> bool {
    let idx = spans.partition_point(|&(_, end)| end <= tile);
    spans.get(idx).is_some_and(|&(start, end)| tile >= start && tile < end)
}

fn known_tiles(
    t: &Top,
    bottoms: &HashMap<u64, Bottom>,
    bottom_map_gen: &HashMap<u64, u64>,
    map_gen: u64,
) -> Vec<(u64, u64)> {
    let mut tiles = t.tiles.clone();
    tiles.extend(
        t.referenced
            .iter()
            .filter(|a| bottom_map_gen.get(a).is_none_or(|&mg| mg == map_gen))
            .filter_map(|a| bottoms.get(a))
            .flat_map(|b| b.tiles.iter().copied()),
    );
    coalesce_tile_runs_in_place(&mut tiles);
    tiles
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GenChange {
    /// Neither GPU-view VA mappings nor ask-forget generation changed during the walk.
    None,
    /// `sparse::mirror_asks_forgotten()` advanced during the walk while `gpu_view_map_gen()`
    /// stayed unchanged (ask-forget without VA remap).
    AsksForgotten,
    /// `kernelx::gpu_view_map_gen()` changed during the walk (actual VA remap/unmap).
    VaRemap,
}

impl GenChange {
    fn between(before: (u64, u64), after: (u64, u64)) -> Self {
        if after.0 != before.0 {
            Self::VaRemap
        } else if after.1 != before.1 {
            Self::AsksForgotten
        } else {
            Self::None
        }
    }
}

fn view_made_lookup(r: &mut Reg, va: u64, gen: (u64, u64)) -> Option<Vec<(u64, u64)>> {
    let frame = r.frame;
    propagate_bottoms_stale(r);
    let idx = r.tops.iter().position(|t| t.va == va)?;
    let has_prior = !r.tops[idx].tiles.is_empty() || !r.tops[idx].referenced.is_empty();
    let map_changed = r.tops[idx].gen.0 != gen.0;
    let asks_forgotten = r.tops[idx].gen.0 == gen.0 && r.tops[idx].gen.1 != gen.1;

    if r.tops[idx].walking {
        // Ask-forget without VA remap while a walk is in flight: immediately reissue prior
        // known valid coverage ranges on the same mapping instead of returning empty.
        // For an actual VA remap, do NOT reissue stale ranges from the old mapping.
        if has_prior && asks_forgotten {
            let Reg { tops, bottoms, bottom_map_gen, .. } = r;
            return Some(known_tiles(&tops[idx], bottoms, bottom_map_gen, gen.0));
        }
        return Some(Vec::new());
    }

    // Actual VA remap since last walk: never reissue stale ranges from the old mapping;
    // mark referenced bottoms stale and force immediate revalidation before publishing.
    if map_changed {
        let refs = r.tops[idx].referenced.clone();
        for a in refs {
            if let Some(b) = r.bottoms.get_mut(&a) {
                b.stale = true;
                b.dirty_write = true;
                r.bottom_backoff.remove(&a);
                r.bottoms_stale = true;
            }
        }
        let t = &mut r.tops[idx];
        t.stale = true;
        t.dirty_write = true;
        t.retry_shift = 0;
        t.next_retry_frame = 0;
        r.max_backoff_logged.remove(&va);
        return None;
    }

    if r.tops[idx].stale {
        if r.tops[idx].dirty_write || (r.tops[idx].frame != frame && frame >= r.tops[idx].next_retry_frame) {
            return None;
        }
        if r.tops[idx].gen == gen {
            return Some(Vec::new());
        }
        let next_retry = r.tops[idx].next_retry_frame.min(frame.saturating_add(1));
        r.tops[idx].gen = gen;
        r.tops[idx].retry_shift = 0;
        r.tops[idx].next_retry_frame = next_retry;
        r.max_backoff_logged.remove(&va);
        let Reg { tops, bottoms, bottom_map_gen, .. } = r;
        return Some(known_tiles(&tops[idx], bottoms, bottom_map_gen, gen.0));
    }

    // Same VA mapping: reissue prior valid coverage only when asks were forgotten since, and
    // schedule async revalidation on the next frame.
    if r.tops[idx].gen == gen {
        return Some(Vec::new());
    }
    r.tops[idx].gen = gen;
    if asks_forgotten {
        r.tops[idx].stale = true;
        r.tops[idx].retry_shift = 0;
        r.tops[idx].next_retry_frame = frame.saturating_add(1);
        r.max_backoff_logged.remove(&va);
    }
    let Reg { tops, bottoms, bottom_map_gen, .. } = r;
    Some(known_tiles(&tops[idx], bottoms, bottom_map_gen, gen.0))
}

/// An acceleration-structure view of the top level at `va` was made: what rays can read of it
/// and of its bottom levels is asked for; walked again only when the CPU wrote there since or
/// a transient-incomplete read is eligible for retry.
pub fn view_made(va: u64) {
    if !on() {
        return;
    }
    HAS_TOPS.store(true, Ordering::Relaxed);
    let gen = gpu_view_demand::generation();
    let known = with(|r| view_made_lookup(r, va, gen));
    match known {
        Some(tiles) => ask(&tiles),
        None => {
            let _ = walk(va, 0, WalkMode::Sync);
        }
    }
}

/// Once a frame (`PresentX`): run stale top-level re-walks synchronously by default (safe
/// reference mode), or hand off to the coalesced background `ucl-bvh-walk` worker when opted in
/// via `UCL_BVH_WALK_SYNC=0` / `UCL_BVH_WALK_ASYNC=1` (falling back synchronously if the worker
/// failed to spawn or exited).
pub fn frame() {
    if !on() {
        return;
    }
    let frame = FRAME_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    if !HAS_TOPS.load(Ordering::Relaxed) {
        return;
    }
    dispatch_frame(&FRAME_WORKER, frame, sync_walk_enabled(), spawn_bg_worker, walk_sync);
    bvh::trim_walk_scratch_if_idle(frame);
}

fn run_due_walks_at(target_frame: u64, lag_us: u64, mode: WalkMode, is_retry: bool) -> bool {
    let mut any_invalidated = false;
    let gen = gpu_view_demand::generation();
    for (idx, va) in with(|r| due_at_with_retry(r, target_frame, gen, is_retry))
        .into_iter()
        .enumerate()
    {
        let lag = if idx == 0 { lag_us } else { 0 };
        if walk(va, lag, mode) {
            any_invalidated = true;
        }
    }
    any_invalidated
}

fn due_select(r: &mut Reg, gen: (u64, u64)) -> Vec<u64> {
    {
        let Reg { tops, bottoms, bottom_backoff, bottoms_stale, max_backoff_logged, .. } = r;
        for t in tops.iter_mut() {
            if t.walking {
                continue;
            }
            match GenChange::between(t.gen, gen) {
                GenChange::VaRemap => {
                    for a in &t.referenced {
                        if let Some(b) = bottoms.get_mut(a) {
                            b.stale = true;
                            b.dirty_write = true;
                            bottom_backoff.remove(a);
                            *bottoms_stale = true;
                        }
                    }
                    t.stale = true;
                    t.dirty_write = true;
                    t.retry_shift = 0;
                    t.next_retry_frame = 0;
                    max_backoff_logged.remove(&t.va);
                }
                GenChange::AsksForgotten => {
                    t.stale = true;
                    t.retry_shift = 0;
                    t.next_retry_frame = 0;
                    max_backoff_logged.remove(&t.va);
                }
                GenChange::None => {}
            }
        }
    }
    propagate_bottoms_stale(r);
    let frame = r.frame;
    let mut due: Vec<(u64, u64)> = r
        .tops
        .iter()
        .filter(|t| t.stale && !t.walking && (t.dirty_write || frame >= t.next_retry_frame))
        .map(|t| (t.frame, t.va))
        .collect();
    due.sort_unstable();
    due.into_iter().take(A_FRAME).map(|d| d.1).collect()
}

/// `frame` with the registry locked and explicit generation: the top levels to walk again.
#[cfg(test)]
fn due_with_gen(r: &mut Reg, gen: (u64, u64)) -> Vec<u64> {
    r.frame += 1;
    due_select(r, gen)
}

/// `frame` with the registry locked (preserving existing tops' generation): the top levels to walk again.
#[cfg(test)]
fn due(r: &mut Reg) -> Vec<u64> {
    let gen = r.tops.iter().map(|t| t.gen).max().unwrap_or((0, 0));
    due_with_gen(r, gen)
}

fn due_at_with_retry(r: &mut Reg, target_frame: u64, gen: (u64, u64), is_retry: bool) -> Vec<u64> {
    if target_frame > r.frame {
        r.frame = target_frame;
    } else if !is_retry {
        r.frame = r.frame.saturating_add(1);
    }
    due_select(r, gen)
}

#[cfg(test)]
fn due_at(r: &mut Reg, target_frame: u64, gen: (u64, u64)) -> Vec<u64> {
    due_at_with_retry(r, target_frame, gen, false)
}

/// Monotonic generation bumped when BVH watched tiles or tile spans change.
pub fn watched_gen() -> u64 {
    WATCH_GEN.load(Ordering::Acquire)
}

/// Sorted, disjoint half-open `[start, end)` byte spans of all currently watched BVH tiles
/// and padded BVH tile spans (empty without locking when no BVH demand is active).
pub fn watched_ranges() -> Vec<(usize, usize)> {
    if !WATCHING.load(Ordering::Acquire) && ACTIVE_WALKS.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    with(|r| {
        let mut spans: Vec<(usize, usize)> =
            Vec::with_capacity(r.watch.len() + r.bvh_tile_spans.len());
        for &t in r.watch.keys() {
            if let (Ok(lo), Ok(hi)) = (
                usize::try_from(t.saturating_mul(TILE)),
                usize::try_from(t.saturating_add(1).saturating_mul(TILE)),
            ) {
                if lo < hi {
                    spans.push((lo, hi));
                }
            }
        }
        for &(s, e) in &r.bvh_tile_spans {
            if let (Ok(lo), Ok(hi)) = (
                usize::try_from(s.saturating_mul(TILE)),
                usize::try_from(e.saturating_mul(TILE)),
            ) {
                if lo < hi {
                    spans.push((lo, hi));
                }
            }
        }
        spans.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
        for (a, b) in spans {
            match merged.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        merged
    })
}

/// Before a submit, the CPU pages written (`page` bytes each): the structures walked there are
/// walked again (`frame`).
pub fn written(dirty: &[usize], page: usize) {
    if (!WATCHING.load(Ordering::Relaxed) && ACTIVE_WALKS.load(Ordering::Acquire) == 0) || dirty.is_empty() {
        return;
    }
    with(|r| mark_written(r, dirty, page as u64));
}

fn mark_written(r: &mut Reg, dirty: &[usize], page: u64) {
    let mut keys = Vec::new();
    let mut last = u64::MAX;
    let track_in_flight = r.active_walks > 0;
    let track_unfiltered_cold = track_in_flight
        && r.tops
            .iter()
            .any(|t| t.walking && t.tiles.is_empty() && t.referenced.is_empty());
    let mut any_dirty_tile = false;
    let mut any_filtered_tile = false;
    let next_seq = r.writes.wrapping_add(1);
    for &a in dirty {
        for t in a as u64 / TILE..=(a as u64 + page.max(1) - 1) / TILE {
            if t != last {
                last = t;
                let watched = r.watch.get(&t);
                if track_in_flight {
                    if watched.is_some()
                        || track_unfiltered_cold
                        || overlaps_tile_spans(&r.bvh_tile_spans, t)
                    {
                        any_dirty_tile = true;
                        if r.in_flight_tiles.contains_key(&t) || r.in_flight_tiles.len() < IN_FLIGHT_TILES_CAP {
                            r.in_flight_tiles.insert(t, next_seq);
                        } else {
                            r.in_flight_overflow_seq = next_seq;
                        }
                    } else {
                        any_filtered_tile = true;
                    }
                }
                if let Some(ks) = watched {
                    keys.extend(ks.iter().copied());
                }
            }
        }
    }
    if any_filtered_tile {
        r.in_flight_filtered_writes = r.in_flight_filtered_writes.wrapping_add(1);
    }
    keys.sort_unstable();
    keys.dedup();
    if !keys.is_empty() || any_dirty_tile {
        r.writes = next_seq;
    }
    let mut any_bottom_written = false;
    for k in keys {
        if k & 1 != 0 {
            let b_addr = k & !1;
            if track_in_flight {
                r.in_flight_bottoms.insert(b_addr, next_seq);
            }
            if let Some(b) = r.bottoms.get_mut(&b_addr) {
                b.stale = true;
                b.dirty_write = true;
                r.bottom_backoff.remove(&b_addr);
                r.bottoms_stale = true;
                any_bottom_written = true;
            }
        } else {
            if track_in_flight {
                r.in_flight_tops.insert(k, next_seq);
            }
            if let Some(t) = r.tops.iter_mut().find(|t| t.va == k) {
                t.stale = true;
                t.dirty_write = true;
                t.dirty_hits = t.dirty_hits.saturating_add(1);
                t.retry_shift = 0;
                t.next_retry_frame = 0;
                r.max_backoff_logged.remove(&k);
            }
        }
    }
    if any_bottom_written {
        propagate_bottoms_stale(r);
    }
}

fn begin_walk(r: &mut Reg, va: u64) -> Option<(u64, u64)> {
    if r.tops.iter().any(|t| t.va == va && t.walking) {
        return None;
    }
    if !r.tops.iter().any(|t| t.va == va) {
        if r.tops.len() >= TOPS {
            if let Some(i) = (0..r.tops.len()).filter(|&i| !r.tops[i].walking).min_by_key(|&i| r.tops[i].frame) {
                let t = r.tops.swap_remove(i);
                watch(&mut r.watch, &t.cpu, t.va, false);
                r.max_backoff_logged.remove(&t.va);
                r.top_counters.remove(&t.va);
            }
        }
        r.tops.push(Top {
            va,
            tiles: Vec::new(),
            cpu: Vec::new(),
            referenced: Vec::new(),
            nodes: 0,
            stale: true,
            dirty_write: false,
            retry_shift: 0,
            next_retry_frame: 0,
            walking: false,
            frame: 0,
            gen: (0, 0),
            first_valid_frame: None,
            dirty_hits: 0,
            attempts: 0,
            invalidations: 0,
            published_ranges: 0,
            last_lag_us: 0,
        });
    }
    let (frame, writes) = {
        let t = r.tops.iter_mut().find(|t| t.va == va)?;
        t.walking = true;
        t.dirty_write = false;
        t.attempts = t.attempts.saturating_add(1);
        r.active_walks = r.active_walks.saturating_add(1);
        (r.frame, r.writes)
    };
    extend_bvh_tile_spans(r);
    let filtered_writes = r.in_flight_filtered_writes;
    let start_spans = r.bvh_tile_spans.clone();
    r.walk_start_state.insert(va, (filtered_writes, start_spans));
    Some((frame, writes))
}

fn begin_walk_with_fresh(r: &mut Reg, va: u64, map_gen: u64) -> Option<(u64, u64, HashSet<u64>)> {
    let (frame, write_seq) = begin_walk(r, va)?;
    let Reg { bottoms, bottom_map_gen, bottom_backoff, .. } = r;
    let fresh_bottoms: HashSet<u64> = bottoms
        .iter()
        .filter_map(|(&addr, b)| {
            let same_map = bottom_map_gen.get(&addr).is_none_or(|&mg| mg == map_gen);
            if !same_map {
                return None;
            }
            if !b.stale {
                return Some(addr);
            }
            if b.dirty_write {
                return None;
            }
            let bb = bottom_backoff.get(&addr).copied().unwrap_or_default();
            // Skip unchanged stale BLASes whose exponential backoff hasn't expired (or that have
            // settled as permanently incomplete with no intervening CPU write or VA remap).
            (bb.settled_incomplete || frame < bb.next_retry_frame).then_some(addr)
        })
        .collect();
    Some((frame, write_seq, fresh_bottoms))
}

fn end_active_walk(r: &mut Reg) {
    r.active_walks = r.active_walks.saturating_sub(1);
    if r.active_walks == 0 {
        r.in_flight_tiles.clear();
        r.in_flight_tops.clear();
        r.in_flight_bottoms.clear();
        r.bvh_tile_spans.clear();
        WATCH_GEN.fetch_add(1, Ordering::Release);
        r.walk_start_state.clear();
    } else {
        extend_bvh_tile_spans(r);
    }
}

fn abort_walk(r: &mut Reg, va: u64) {
    r.walk_start_state.remove(&va);
    if let Some(t) = r.tops.iter_mut().find(|t| t.va == va) {
        t.walking = false;
        t.stale = true;
        t.dirty_write = true;
        t.invalidations = t.invalidations.saturating_add(1);
        t.retry_shift = 0;
        t.next_retry_frame = 0;
        r.max_backoff_logged.remove(&va);
        let c = r.top_counters.entry(va).or_default();
        c.aborted = c.aborted.saturating_add(1);
    }
    end_active_walk(r);
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn finish_walk(
    r: &mut Reg,
    va: u64,
    frame: u64,
    writes: u64,
    gen: (u64, u64),
    s: &bvh::Scene,
    top_cpu: Vec<u64>,
    bottoms_cpu: Vec<Vec<u64>>,
    tiles: &mut Vec<(u64, u64)>,
    bottoms_cap: usize,
) -> (u64, u64) {
    let (nodes, bottom_bytes, _, _) = finish_walk_checked(
        r,
        va,
        frame,
        writes,
        gen,
        GenChange::None,
        0,
        s,
        top_cpu,
        bottoms_cpu,
        tiles,
        bottoms_cap,
    );
    (nodes, bottom_bytes)
}

#[derive(Clone, Copy, Default)]
struct InvalidationPredicates {
    overflow: bool,
    top_dirty: bool,
    top_in_flight: bool,
    top_tile_write: bool,
    top_tile_filtered: bool,
    bottom_in_flight: bool,
    bottom_tile_write: bool,
    bottom_tile_filtered: bool,
}

impl InvalidationPredicates {
    fn record_into(self, c: &mut TopWalkCounters) {
        c.invalidated = c.invalidated.saturating_add(1);
        if self.overflow {
            c.inv_overflow = c.inv_overflow.saturating_add(1);
        }
        if self.top_dirty {
            c.inv_top_dirty = c.inv_top_dirty.saturating_add(1);
        }
        if self.top_in_flight {
            c.inv_top_in_flight = c.inv_top_in_flight.saturating_add(1);
        }
        if self.top_tile_write {
            c.inv_top_tile_write = c.inv_top_tile_write.saturating_add(1);
        }
        if self.top_tile_filtered {
            c.inv_top_tile_filtered = c.inv_top_tile_filtered.saturating_add(1);
        }
        if self.bottom_in_flight {
            c.inv_bottom_in_flight = c.inv_bottom_in_flight.saturating_add(1);
        }
        if self.bottom_tile_write {
            c.inv_bottom_tile_write = c.inv_bottom_tile_write.saturating_add(1);
        }
        if self.bottom_tile_filtered {
            c.inv_bottom_tile_filtered = c.inv_bottom_tile_filtered.saturating_add(1);
        }
    }
}

/// Advance per-BLAS exponential backoff after an incomplete walk with zero progress.
/// Returns `true` if the BLAS remains actively stale (`!settled_incomplete`), or `false` once
/// it has reached `MAX_RETRY_SHIFT` and settled (retaining watches so any write re-arms it).
fn advance_bottom_backoff(bb: &mut BottomBackoff, frame: u64) -> bool {
    let shift = bb.retry_shift;
    if shift >= MAX_RETRY_SHIFT {
        bb.retry_shift = MAX_RETRY_SHIFT;
        bb.next_retry_frame = u64::MAX;
        bb.settled_incomplete = true;
    } else {
        let delay = 1u64 << shift;
        bb.retry_shift = shift.saturating_add(1);
        bb.next_retry_frame = frame.saturating_add(delay);
        bb.settled_incomplete = false;
    }
    !bb.settled_incomplete
}

#[allow(clippy::too_many_arguments)]
fn finish_walk_checked(
    r: &mut Reg,
    va: u64,
    frame: u64,
    writes: u64,
    gen: (u64, u64),
    gen_change: GenChange,
    queue_lag_us: u64,
    s: &bvh::Scene,
    top_cpu: Vec<u64>,
    bottoms_cpu: Vec<Vec<u64>>,
    tiles: &mut Vec<(u64, u64)>,
    bottoms_cap: usize,
) -> (u64, u64, bool, Option<TopTelemetry>) {
    let walk_start = r.walk_start_state.remove(&va);
    match gen_change {
        GenChange::VaRemap => {
            // Actual GPU-view VA remap mid-walk: do NOT publish torn/remapped tiles and do NOT
            // reissue stale ranges from the old mapping. Mark top + its referenced bottoms stale
            // for an immediate clean retry.
            let mut prior_nodes = 0;
            let mut prior_bottom_bytes = 0;
            let mut telemetry = None;
            {
                let Reg {
                    tops,
                    bottoms,
                    bottom_backoff,
                    bottoms_stale,
                    max_backoff_logged,
                    top_counters,
                    ..
                } = r;
                if let Some(t) = tops.iter_mut().find(|t| t.va == va) {
                    t.walking = false;
                    t.stale = true;
                    t.dirty_write = true;
                    t.invalidations = t.invalidations.saturating_add(1);
                    t.last_lag_us = queue_lag_us;
                    t.retry_shift = 0;
                    t.next_retry_frame = 0;
                    max_backoff_logged.remove(&va);
                    let c = top_counters.entry(va).or_default();
                    c.invalidated = c.invalidated.saturating_add(1);
                    c.inv_va_remap = c.inv_va_remap.saturating_add(1);
                    c.record_scene_diag(s);
                    let counters = *c;
                    prior_nodes = t.nodes;
                    for a in &t.referenced {
                        if let Some(b) = bottoms.get_mut(a) {
                            b.stale = true;
                            b.dirty_write = true;
                            bottom_backoff.remove(a);
                            *bottoms_stale = true;
                        }
                    }
                    prior_bottom_bytes = t
                        .referenced
                        .iter()
                        .filter_map(|a| bottoms.get(a))
                        .flat_map(|b| &b.tiles)
                        .map(|x| x.1)
                        .sum();
                    telemetry = Some(TopTelemetry {
                        va: t.va,
                        frame,
                        nodes: prior_nodes,
                        first_valid_frame: t.first_valid_frame,
                        dirty_hits: t.dirty_hits,
                        gen: t.gen,
                        attempts: t.attempts,
                        invalidations: t.invalidations,
                        published_ranges: t.published_ranges,
                        lag_us: t.last_lag_us,
                        just_became_valid: false,
                        just_hit_max_backoff: false,
                        counters,
                    });
                }
            }
            tiles.clear();
            end_active_walk(r);
            WATCHING.store(!r.watch.is_empty(), Ordering::Relaxed);
            WATCH_GEN.fetch_add(1, Ordering::Release);
            return (prior_nodes, prior_bottom_bytes, true, telemetry);
        }
        GenChange::AsksForgotten => {
            // Ask-forget occurred mid-walk WITHOUT a VA remap: retain prior metadata, schedule
            // immediate clean revalidation, AND immediately reissue prior known valid coverage
            // ranges from the same mapping (never returning an empty asked set when valid prior
            // coverage exists).
            let mut prior_nodes = 0;
            let mut prior_bottom_bytes = 0;
            let mut telemetry = None;
            {
                let Reg {
                    tops,
                    bottoms,
                    bottom_map_gen,
                    max_backoff_logged,
                    top_counters,
                    ..
                } = r;
                if let Some(t) = tops.iter_mut().find(|t| t.va == va) {
                    let has_prior = !t.tiles.is_empty() || !t.referenced.is_empty();
                    let same_mapping = t.gen.0 == gen.0;
                    t.walking = false;
                    t.stale = true;
                    t.dirty_write = true;
                    t.invalidations = t.invalidations.saturating_add(1);
                    t.last_lag_us = queue_lag_us;
                    t.retry_shift = 0;
                    t.next_retry_frame = 0;
                    max_backoff_logged.remove(&va);
                    let c = top_counters.entry(va).or_default();
                    c.invalidated = c.invalidated.saturating_add(1);
                    c.inv_asks_forgotten = c.inv_asks_forgotten.saturating_add(1);
                    c.record_scene_diag(s);
                    let counters = *c;
                    prior_nodes = t.nodes;
                    prior_bottom_bytes = t
                        .referenced
                        .iter()
                        .filter_map(|a| bottoms.get(a))
                        .flat_map(|b| &b.tiles)
                        .map(|x| x.1)
                        .sum();
                    if has_prior && same_mapping {
                        *tiles = known_tiles(t, bottoms, bottom_map_gen, gen.0);
                    } else if has_prior {
                        // Prior coverage belonged to an older VA mapping: do NOT reissue stale ranges.
                        tiles.clear();
                    } else {
                        // First walk of this TLAS on the current mapping: keep readable tiles
                        // discovered so initial asks are not dropped, while retrying cleanly.
                        coalesce_tile_runs_in_place(tiles);
                    }
                    if !tiles.is_empty() {
                        t.published_ranges = tiles.len();
                    }
                    telemetry = Some(TopTelemetry {
                        va: t.va,
                        frame,
                        nodes: prior_nodes,
                        first_valid_frame: t.first_valid_frame,
                        dirty_hits: t.dirty_hits,
                        gen: t.gen,
                        attempts: t.attempts,
                        invalidations: t.invalidations,
                        published_ranges: t.published_ranges,
                        lag_us: t.last_lag_us,
                        just_became_valid: false,
                        just_hit_max_backoff: false,
                        counters,
                    });
                } else {
                    tiles.clear();
                }
            }
            end_active_walk(r);
            WATCHING.store(!r.watch.is_empty(), Ordering::Relaxed);
            WATCH_GEN.fetch_add(1, Ordering::Release);
            return (prior_nodes, prior_bottom_bytes, true, telemetry);
        }
        GenChange::None => {}
    }

    // Per-TLAS / shared-BLAS / newly-discovered-tile write invalidation since `begin_walk`:
    // unrelated writes to other TLASes or unreferenced BLASes do NOT mark this walk stale.
    // If any out-of-span write was filtered during a warm walk, newly discovered tiles outside
    // `start_spans` cannot rely on `in_flight_tiles` alone: publish them immediately while
    // keeping `stale = true` for one fast rewalk once their tiles are registered in `watch`.
    let overflow = seq_after(r.in_flight_overflow_seq, writes);
    let (filtered_writes_occurred, start_spans) = match walk_start {
        Some((start_filtered, spans)) => (
            seq_after(r.in_flight_filtered_writes, start_filtered),
            spans,
        ),
        None => (false, Vec::new()),
    };
    let top_dirty_flag = r.tops.iter().find(|t| t.va == va).is_some_and(|t| t.dirty_write);
    let top_in_flight_hit = r.in_flight_tops.get(&va).is_some_and(|&seq| seq_after(seq, writes));
    let top_tile_write_hit = top_cpu
        .iter()
        .any(|tile| r.in_flight_tiles.get(tile).is_some_and(|&seq| seq_after(seq, writes)));
    let top_tile_filtered_hit = filtered_writes_occurred
        && top_cpu
            .iter()
            .any(|tile| !overlaps_tile_spans(&start_spans, *tile));
    let top_missed = overflow || top_dirty_flag || top_in_flight_hit || top_tile_write_hit || top_tile_filtered_hit;

    let mut bottom_in_flight_any = s.referenced.iter().any(|a| {
        r.in_flight_bottoms.get(a).is_some_and(|&seq| seq_after(seq, writes))
    });
    let mut bottom_tile_write_any = false;
    let mut bottom_tile_filtered_any = false;
    let bottoms_missed: Vec<bool> = s
        .bottoms
        .iter()
        .zip(&bottoms_cpu)
        .map(|(b, b_cpu)| {
            let b_if = r
                .in_flight_bottoms
                .get(&b.base)
                .is_some_and(|&seq| seq_after(seq, writes));
            let b_tw = b_cpu
                .iter()
                .any(|tile| r.in_flight_tiles.get(tile).is_some_and(|&seq| seq_after(seq, writes)));
            let b_tf = filtered_writes_occurred
                && b_cpu
                    .iter()
                    .any(|tile| !overlaps_tile_spans(&start_spans, *tile));
            bottom_in_flight_any |= b_if;
            bottom_tile_write_any |= b_tw;
            bottom_tile_filtered_any |= b_tf;
            overflow || b_if || b_tw || b_tf
        })
        .collect();
    let ref_bottom_missed = overflow || bottom_in_flight_any || bottoms_missed.iter().any(|&m| m);
    let missed = top_missed || ref_bottom_missed;
    let inv_preds = InvalidationPredicates {
        overflow,
        top_dirty: top_dirty_flag,
        top_in_flight: top_in_flight_hit,
        top_tile_write: top_tile_write_hit,
        top_tile_filtered: top_tile_filtered_hit,
        bottom_in_flight: bottom_in_flight_any,
        bottom_tile_write: bottom_tile_write_any,
        bottom_tile_filtered: bottom_tile_filtered_any,
    };

    // Snapshot prior known coverage for `va` BEFORE updating `r.bottoms` when `missed` fires on
    // the same valid VA mapping, so newly grown bottom tiles are included in the published delta.
    let prior_known_for_missed: Option<Vec<(u64, u64)>> = if missed {
        let Reg { tops, bottoms, bottom_map_gen, .. } = r;
        tops.iter()
            .find(|t| t.va == va)
            .filter(|t| {
                let has_prior_top = !t.tiles.is_empty() || !t.referenced.is_empty();
                has_prior_top && t.gen.0 == gen.0
            })
            .map(|t| known_tiles(t, bottoms, bottom_map_gen, gen.0))
    } else {
        None
    };

    let mut cleared_bottoms = false;
    if !missed && r.bottoms.len() + s.bottoms.len() > bottoms_cap {
        r.bottoms.clear();
        r.bottom_map_gen.clear();
        r.bottom_backoff.clear();
        r.watch.retain(|_, keys| {
            keys.retain(|k| k & 1 == 0);
            !keys.is_empty()
        });
        for other in &mut r.tops {
            if !other.referenced.is_empty() {
                other.stale = true;
                other.retry_shift = 0;
                other.next_retry_frame = 0;
                r.max_backoff_logged.remove(&other.va);
            }
        }
        cleared_bottoms = true;
    }

    let mut any_bottom_stale = false;
    let mut any_bottom_grew = false;
    for ((b, cpu), b_missed) in s.bottoms.iter().zip(bottoms_cpu).zip(bottoms_missed) {
        let b_incomplete = is_transient_incomplete(b, b.base);
        let same_bottom_mapping = r.bottom_map_gen.get(&b.base).is_none_or(|&mg| mg == gen.0);
        let has_prior_bottom = r.bottoms.get(&b.base).is_some_and(|old| !old.tiles.is_empty());

        if b_missed && has_prior_bottom && same_bottom_mapping {
            // Overlapping write mid-walk on the same valid mapping: monotonically merge newly
            // discovered readable BLAS tiles/watches so coverage grows without losing prior tiles,
            // while keeping `stale`/`dirty_write` armed for a clean replacement walk later.
            if let Some(old) = r.bottoms.get_mut(&b.base) {
                let merged_tiles = merge_tile_runs(&old.tiles, &b.tiles);
                let merged_cpu = merge_sorted_u64(&old.cpu, &cpu);
                if merged_tiles != old.tiles || b.nodes > old.nodes {
                    any_bottom_grew = true;
                }
                if merged_cpu != old.cpu {
                    watch(&mut r.watch, &old.cpu, b.base | 1, false);
                    watch(&mut r.watch, &merged_cpu, b.base | 1, true);
                    old.cpu = merged_cpu;
                }
                old.tiles = merged_tiles;
                old.nodes = old.nodes.max(b.nodes);
                old.stale = true;
                old.dirty_write = true;
            }
            r.bottom_backoff.remove(&b.base);
            any_bottom_stale = true;
            continue;
        }

        if b_incomplete && !b_missed && has_prior_bottom && same_bottom_mapping {
            // Partial or empty incomplete BLAS walk on the same valid mapping: preserve prior
            // valid coverage merged with newly discovered valid ranges and keep watches armed
            // for unreadable tiles, while backing off exponentially per BLAS when no progress
            // occurs so unchanged unreadable BLASes do not stall every TLAS frame walk.
            let mut grew = false;
            if let Some(old) = r.bottoms.get_mut(&b.base) {
                let merged_tiles = merge_tile_runs(&old.tiles, &b.tiles);
                let merged_cpu = merge_sorted_u64(&old.cpu, &cpu);
                if merged_tiles != old.tiles || b.nodes > old.nodes {
                    grew = true;
                    any_bottom_grew = true;
                }
                watch(&mut r.watch, &old.cpu, b.base | 1, false);
                watch(&mut r.watch, &merged_cpu, b.base | 1, true);
                old.tiles = merged_tiles;
                old.cpu = merged_cpu;
                old.nodes = old.nodes.max(b.nodes);
                old.stale = true;
                old.dirty_write = false;
            }
            let bb = r.bottom_backoff.entry(b.base).or_default();
            if grew {
                bb.retry_shift = 0;
                bb.settled_incomplete = false;
            }
            if advance_bottom_backoff(bb, frame) {
                any_bottom_stale = true;
            }
            continue;
        }

        let prior_entry = r.bottoms.remove(&b.base);
        if let Some(old) = prior_entry.as_ref() {
            watch(&mut r.watch, &old.cpu, b.base | 1, false);
        }
        watch(&mut r.watch, &cpu, b.base | 1, true);
        let b_stale = b_incomplete || b_missed;
        if !b_stale {
            r.bottom_backoff.remove(&b.base);
        } else if b_missed || !same_bottom_mapping {
            r.bottom_backoff.remove(&b.base);
            any_bottom_stale = true;
        } else {
            // Incomplete bottom with no prior readable tiles (first encounter, or still empty on
            // the same mapping): advance backoff when unchanged; reset on first encounter/growth.
            let prior_unchanged = prior_entry
                .as_ref()
                .is_some_and(|old| old.tiles == b.tiles && b.nodes <= old.nodes);
            let bb = r.bottom_backoff.entry(b.base).or_default();
            if !prior_unchanged {
                if prior_entry.is_some() && (!b.tiles.is_empty() || b.nodes > 0) {
                    any_bottom_grew = true;
                }
                bb.retry_shift = 0;
                bb.settled_incomplete = false;
            }
            if advance_bottom_backoff(bb, frame) {
                any_bottom_stale = true;
            }
        }
        r.bottom_map_gen.insert(b.base, gen.0);
        r.bottoms.insert(
            b.base,
            Bottom {
                tiles: b.tiles.clone(),
                cpu,
                nodes: b.nodes,
                stale: b_stale,
                dirty_write: b_missed,
            },
        );
    }

    let top_incomplete = is_transient_incomplete(&s.top, va);
    let result = {
        let Reg {
            tops,
            bottoms,
            bottom_map_gen,
            bottom_backoff,
            watch: w,
            bottoms_stale,
            max_backoff_logged,
            top_counters,
            ..
        } = r;
        if let Some(t) = tops.iter_mut().find(|t| t.va == va) {
            let has_prior_top = !t.tiles.is_empty() || !t.referenced.is_empty();
            let same_top_mapping = !has_prior_top || t.gen.0 == gen.0;
            if missed && has_prior_top && same_top_mapping {
                // Overlapping write mid-walk on the same valid mapping (NO VA remap): monotonically
                // merge newly discovered readable top/bottom coverage into `t` so dynamic writes
                // never freeze `published_ranges` below the active BLAS set, publish ONLY the newly
                // added tile delta via `ask()` (or full coverage if asks were forgotten), and keep
                // `t.stale = true` so a clean replacement walk prunes obsolete tiles once writes
                // quiet down.
                let merged_tiles = merge_tile_runs(&t.tiles, &s.top.tiles);
                let merged_cpu = merge_sorted_u64(&t.cpu, &top_cpu);
                let merged_referenced = merge_sorted_u64(&t.referenced, &s.referenced);
                if merged_cpu != t.cpu {
                    watch(w, &t.cpu, va, false);
                    watch(w, &merged_cpu, va, true);
                    t.cpu = merged_cpu;
                }
                t.tiles = merged_tiles;
                t.referenced = merged_referenced;

                let known_after = known_tiles(t, bottoms, bottom_map_gen, gen.0);
                let known_after_len = known_after.len();
                let walked_nodes = s.top.nodes
                    + t.referenced
                        .iter()
                        .filter(|a| bottom_map_gen.get(a).is_none_or(|&mg| mg == gen.0))
                        .filter_map(|a| bottoms.get(a))
                        .map(|b| b.nodes)
                        .sum::<u64>();
                t.nodes = t.nodes.max(walked_nodes);
                let just_became_valid = t.first_valid_frame.is_none() && t.nodes > 0;
                if just_became_valid {
                    t.first_valid_frame = Some(frame);
                }

                if t.gen.1 != gen.1 {
                    *tiles = known_after;
                } else {
                    *tiles = subtract_tile_runs(
                        &known_after,
                        prior_known_for_missed.as_deref().unwrap_or(&[]),
                    );
                }
                t.stale = true;
                t.dirty_write = true;
                t.invalidations = t.invalidations.saturating_add(1);
                t.last_lag_us = queue_lag_us;
                if !tiles.is_empty() {
                    t.published_ranges = known_after_len;
                }
                t.retry_shift = 0;
                t.next_retry_frame = 0;
                max_backoff_logged.remove(&va);
                t.walking = false;
                t.frame = frame;
                if any_bottom_stale {
                    *bottoms_stale = true;
                }
                let c = top_counters.entry(va).or_default();
                inv_preds.record_into(c);
                c.record_scene_diag(s);
                let counters = *c;
                let merged_bottom_bytes = t
                    .referenced
                    .iter()
                    .filter(|a| bottom_map_gen.get(a).is_none_or(|&mg| mg == gen.0))
                    .filter_map(|a| bottoms.get(a))
                    .flat_map(|b| &b.tiles)
                    .map(|x| x.1)
                    .sum();
                let telemetry = TopTelemetry {
                    va: t.va,
                    frame: t.frame,
                    nodes: t.nodes,
                    first_valid_frame: t.first_valid_frame,
                    dirty_hits: t.dirty_hits,
                    gen: t.gen,
                    attempts: t.attempts,
                    invalidations: t.invalidations,
                    published_ranges: t.published_ranges,
                    lag_us: t.last_lag_us,
                    just_became_valid,
                    just_hit_max_backoff: false,
                    counters,
                };
                (t.nodes, merged_bottom_bytes, true, Some(telemetry))
            } else if missed && has_prior_top && !same_top_mapping {
                // Overlapping write after a VA remap: do NOT reissue stale old-mapping ranges
                // and do not publish torn tiles; retry cleanly.
                tiles.clear();
                t.stale = true;
                t.dirty_write = true;
                t.invalidations = t.invalidations.saturating_add(1);
                t.last_lag_us = queue_lag_us;
                t.retry_shift = 0;
                t.next_retry_frame = 0;
                max_backoff_logged.remove(&va);
                t.walking = false;
                t.frame = frame;
                if any_bottom_stale {
                    *bottoms_stale = true;
                }
                let c = top_counters.entry(va).or_default();
                inv_preds.record_into(c);
                c.record_scene_diag(s);
                let counters = *c;
                let telemetry = TopTelemetry {
                    va: t.va,
                    frame: t.frame,
                    nodes: 0,
                    first_valid_frame: t.first_valid_frame,
                    dirty_hits: t.dirty_hits,
                    gen: t.gen,
                    attempts: t.attempts,
                    invalidations: t.invalidations,
                    published_ranges: t.published_ranges,
                    lag_us: t.last_lag_us,
                    just_became_valid: false,
                    just_hit_max_backoff: false,
                    counters,
                };
                (0, 0, true, Some(telemetry))
            } else {
                // Partial or empty incomplete top walk on the same valid mapping: merge prior
                // valid tiles/references with newly discovered ones and keep retry watches armed
                // for unreadable tiles. Only replace/prune once a complete walk succeeds (or
                // after a VA remap).
                let merge_prior_top = top_incomplete && !missed && has_prior_top && same_top_mapping;
                let (next_tiles, next_cpu, next_referenced) = if merge_prior_top {
                    (
                        merge_tile_runs(&t.tiles, &s.top.tiles),
                        merge_sorted_u64(&t.cpu, &top_cpu),
                        merge_sorted_u64(&t.referenced, &s.referenced),
                    )
                } else {
                    (s.top.tiles.clone(), top_cpu, s.referenced.clone())
                };
                watch(w, &t.cpu, va, false);
                watch(w, &next_cpu, va, true);
                let known: Vec<(u64, &Bottom)> = next_referenced
                    .iter()
                    .copied()
                    .filter(|a| bottom_map_gen.get(a).is_none_or(|&mg| mg == gen.0))
                    .filter_map(|a| bottoms.get(&a).map(|b| (a, b)))
                    .collect();
                let any_ref_bottom_stale = any_bottom_stale
                    || known.iter().any(|&(a, b)| {
                        b.stale
                            && (b.dirty_write
                                || !bottom_backoff.get(&a).is_some_and(|bb| bb.settled_incomplete))
                    });
                if any_ref_bottom_stale {
                    *bottoms_stale = true;
                }
                let min_blas_retry = known
                    .iter()
                    .filter_map(|&(a, b)| {
                        if !b.stale {
                            return None;
                        }
                        if b.dirty_write {
                            return Some(frame);
                        }
                        let bb = bottom_backoff.get(&a).copied().unwrap_or_default();
                        (!bb.settled_incomplete).then_some(bb.next_retry_frame)
                    })
                    .min();
                // Reissue retained/cached tiles whenever asks were forgotten since `t.gen` (or on
                // first walk referencing already-cached bottoms).
                if t.gen != gen {
                    tiles.extend_from_slice(&next_tiles);
                    tiles.extend(known.iter().flat_map(|&(_, b)| b.tiles.iter().copied()));
                    coalesce_tile_runs_in_place(tiles);
                }
                let dropped_cached_bottoms = cleared_bottoms && s.referenced.len() > s.bottoms.len();
                let walked_nodes = s.top.nodes + known.iter().map(|&(_, b)| b.nodes).sum::<u64>();
                let total_nodes = if merge_prior_top { t.nodes.max(walked_nodes) } else { walked_nodes };
                let made_progress = total_nodes > t.nodes
                    || next_tiles != t.tiles
                    || next_referenced != t.referenced
                    || any_bottom_grew;
                let (stale, dirty_write, retry_shift, next_retry_frame) = if missed || dropped_cached_bottoms {
                    (true, missed, 0, 0)
                } else if top_incomplete || any_ref_bottom_stale {
                    let shift = if made_progress { 0 } else { t.retry_shift };
                    let delay = 1u64 << shift;
                    let next = if top_incomplete {
                        frame.saturating_add(delay)
                    } else {
                        min_blas_retry
                            .map_or(frame.saturating_add(delay), |m| m.max(frame.saturating_add(1)))
                    };
                    (true, false, shift.saturating_add(1).min(MAX_RETRY_SHIFT), next)
                } else {
                    (false, false, 0, 0)
                };
                let just_hit_max_backoff = if retry_shift == 0 || made_progress {
                    max_backoff_logged.remove(&va);
                    false
                } else if retry_shift >= MAX_RETRY_SHIFT {
                    max_backoff_logged.insert(va)
                } else {
                    false
                };
                let just_became_valid = t.first_valid_frame.is_none() && total_nodes > 0;
                let first_valid_frame = t.first_valid_frame.or_else(|| (total_nodes > 0).then_some(frame));
                let invalidations = if missed {
                    t.invalidations.saturating_add(1)
                } else {
                    t.invalidations
                };
                let published_ranges = if !tiles.is_empty() {
                    tiles.len()
                } else {
                    t.published_ranges
                };
                let dirty_hits = t.dirty_hits;
                let attempts = t.attempts;
                *t = Top {
                    va,
                    tiles: next_tiles,
                    cpu: next_cpu,
                    referenced: next_referenced,
                    nodes: total_nodes,
                    stale,
                    dirty_write,
                    retry_shift,
                    next_retry_frame,
                    walking: false,
                    frame,
                    gen,
                    first_valid_frame,
                    dirty_hits,
                    attempts,
                    invalidations,
                    published_ranges,
                    last_lag_us: queue_lag_us,
                };
                let c = top_counters.entry(va).or_default();
                if missed {
                    inv_preds.record_into(c);
                } else {
                    if is_uninitialized_zero_header(&s.top, va) {
                        c.stale_top_zero_hdr = c.stale_top_zero_hdr.saturating_add(1);
                    }
                    if !s.top.unreadable_tiles.is_empty()
                        || matches!(s.top.cut, Some("node unreadable" | "header unreadable"))
                    {
                        c.stale_top_unreadable = c.stale_top_unreadable.saturating_add(1);
                    }
                    if s.bottoms.iter().any(|b| {
                        !b.unreadable_tiles.is_empty()
                            || matches!(b.cut, Some("node unreadable" | "header unreadable"))
                    }) {
                        c.stale_blas_unreadable = c.stale_blas_unreadable.saturating_add(1);
                    }
                    if dropped_cached_bottoms {
                        c.stale_bottoms_cleared = c.stale_bottoms_cleared.saturating_add(1);
                    }
                    if !stale && !any_ref_bottom_stale {
                        c.valid = c.valid.saturating_add(1);
                    } else if dirty_write {
                        c.dirty_write_stale = c.dirty_write_stale.saturating_add(1);
                    } else if stale && any_ref_bottom_stale {
                        c.top_and_blas_stale = c.top_and_blas_stale.saturating_add(1);
                    } else if stale {
                        c.top_stale = c.top_stale.saturating_add(1);
                    } else {
                        c.blas_stale = c.blas_stale.saturating_add(1);
                    }
                }
                c.record_scene_diag(s);
                let counters = *c;
                let bottom_bytes = known.iter().flat_map(|&(_, b)| &b.tiles).map(|x| x.1).sum::<u64>();
                let telemetry = TopTelemetry {
                    va: t.va,
                    frame: t.frame,
                    nodes: t.nodes,
                    first_valid_frame: t.first_valid_frame,
                    dirty_hits: t.dirty_hits,
                    gen: t.gen,
                    attempts: t.attempts,
                    invalidations: t.invalidations,
                    published_ranges: t.published_ranges,
                    lag_us: t.last_lag_us,
                    just_became_valid,
                    just_hit_max_backoff,
                    counters,
                };
                (total_nodes, bottom_bytes, missed, Some(telemetry))
            }
        } else {
            if any_bottom_stale {
                *bottoms_stale = true;
            }
            (0, 0, missed, None)
        }
    };
    end_active_walk(r);
    WATCHING.store(!r.watch.is_empty(), Ordering::Relaxed);
    WATCH_GEN.fetch_add(1, Ordering::Release);
    result
}

struct WalkGuard {
    va: u64,
    finished: bool,
}

impl Drop for WalkGuard {
    fn drop(&mut self) {
        if !self.finished {
            with(|r| abort_walk(r, self.va));
        }
        ACTIVE_WALKS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Returns `true` if the walk was invalidated mid-flight by a concurrent write or remap/generation
/// change so the background worker may schedule a bounded retry.
fn walk(va: u64, queue_lag_us: u64, mode: WalkMode) -> bool {
    let total_t0 = Instant::now();
    ACTIVE_WALKS.fetch_add(1, Ordering::AcqRel);
    let gen_before = gpu_view_demand::generation();
    let Some((frame, writes, fresh_bottoms)) = with(|r| begin_walk_with_fresh(r, va, gen_before.0)) else {
        ACTIVE_WALKS.fetch_sub(1, Ordering::AcqRel);
        // Another thread beat us to `begin_walk` while `va` is already walking. If asks were
        // forgotten on the same VA mapping, still reissue prior known valid coverage immediately
        // instead of returning with an empty asked set.
        let reissue = with(|r| {
            let Reg { tops, bottoms, bottom_map_gen, .. } = r;
            tops.iter()
                .find(|t| t.va == va && t.walking && t.gen.0 == gen_before.0 && t.gen.1 != gen_before.1)
                .map(|t| known_tiles(t, bottoms, bottom_map_gen, gen_before.0))
                .unwrap_or_default()
        });
        ask(&reissue);
        return false;
    };
    let mut guard = WalkGuard { va, finished: false };

    let walk_t0 = Instant::now();
    let s = bvh::walk_scene_tiled(
        &mut read_title_tile,
        &mut read_title,
        va,
        &bvh::Limits::default(),
        &mut |b| !fresh_bottoms.contains(&b),
    );
    let walk_us = u64::try_from(walk_t0.elapsed().as_micros()).unwrap_or(u64::MAX);

    let cpu_t0 = Instant::now();
    let mut tiles: Vec<(u64, u64)> = s.top.tiles.iter().chain(s.bottoms.iter().flat_map(|b| &b.tiles)).copied().collect();
    let top_cpu = cpu_tiles(va, &s.top.tiles, &s.top.unreadable_tiles);
    let bottoms_cpu: Vec<Vec<u64>> = s.bottoms.iter().map(|b| cpu_tiles(b.base, &b.tiles, &b.unreadable_tiles)).collect();
    let gen_after = gpu_view_demand::generation();
    let gen_change = GenChange::between(gen_before, gen_after);
    let cpu_tiles_us = u64::try_from(cpu_t0.elapsed().as_micros()).unwrap_or(u64::MAX);

    static WALKS: AtomicU64 = AtomicU64::new(0);
    let n = WALKS.fetch_add(1, Ordering::Relaxed) + 1;
    let parity_on = parity_log_enabled();
    let walked_bottoms: HashSet<u64> = if parity_on {
        s.bottoms.iter().map(|b| b.base).collect()
    } else {
        HashSet::new()
    };
    let reloc_base = if parity_on {
        let uma_span = crate::gpu::uma::existing().map(|u| {
            let (b, l) = u.span();
            (b as u64, l as u64)
        });
        resolve_reloc_base(va, super::bind::view_span(), uma_span)
    } else {
        0
    };
    let present_seq = if parity_on { FRAME_SEQ.load(Ordering::Relaxed) } else { 0 };

    let finish_t0 = Instant::now();
    let ((nodes, bottom_bytes, invalidated, top_telemetry), parity_snap) = with(|r| {
        let res = finish_walk_checked(
            r,
            va,
            frame,
            writes,
            gen_after,
            gen_change,
            queue_lag_us,
            &s,
            top_cpu,
            bottoms_cpu,
            &mut tiles,
            BOTTOMS,
        );
        let parity = if parity_on {
            capture_canonical_parity(
                r,
                va,
                mode,
                frame,
                present_seq,
                n,
                gen_after,
                reloc_base,
                &walked_bottoms,
                res.2,
            )
        } else {
            None
        };
        (res, parity)
    });
    guard.finished = true;
    drop(guard);
    let finish_us = u64::try_from(finish_t0.elapsed().as_micros()).unwrap_or(u64::MAX);

    let ask_t0 = Instant::now();
    ask(&tiles);
    let ask_us = u64::try_from(ask_t0.elapsed().as_micros()).unwrap_or(u64::MAX);
    let total_us = u64::try_from(total_t0.elapsed().as_micros()).unwrap_or(u64::MAX);

    if let Some(parity) = parity_snap {
        static LAST_PARITY: LazyLock<Mutex<HashMap<(u64, u64), ParityEmitState>>> =
            LazyLock::new(Default::default);
        let emit = {
            let mut g = LAST_PARITY.lock().unwrap_or_else(|e| e.into_inner());
            should_emit_parity_log(
                &mut g,
                (parity.reloc_base, parity.tlas_rel),
                parity.frame,
                parity.digest,
                parity.valid,
                parity.stale_reason,
            )
        };
        if emit {
            for line in format_parity_log_lines(&parity) {
                crate::xlog_info!("{}", line);
            }
        } else {
            with(|r| {
                let c = r.top_counters.entry(va).or_default();
                c.parity_suppressed = c.parity_suppressed.saturating_add(1);
            });
        }
    }

    if let Some(tt) = top_telemetry {
        if tt.just_became_valid || tt.attempts == 1 || tt.attempts.is_power_of_two() {
            crate::xlog_info!("{}", format_top_telemetry_line(&tt));
        }
        if tt.just_hit_max_backoff {
            crate::xlog_warn!("{}", format_max_backoff_line(&tt, s.cut));
        }
    }

    if let Some(c) = s.cut_info {
        static SEEN_CUTS: LazyLock<Mutex<HashSet<(u64, u64, u32, u32, u32, u64, &'static str)>>> =
            LazyLock::new(Default::default);
        let first = {
            let mut g = SEEN_CUTS.lock().unwrap_or_else(|e| e.into_inner());
            g.len() < 32 && g.insert((va, c.level_va, c.node, c.h52, c.h56, c.missing_tile, c.reason))
        };
        if first {
            crate::xlog_warn!(
                "D3D12.X: acceleration structure walk cut (frame={frame}, tlas={va:#x}, level={:#x}, node={:#x}, h52={:#x}, h56={:#x}, hdr_w0={:#x}, compressed={}, parent={:#x}, children=[{:#x},{:#x},{:#x},{:#x}], missing_tile={:#x}, reason={})",
                c.level_va,
                c.node,
                c.h52,
                c.h56,
                c.hdr_w0,
                c.compressed_hdr,
                c.parent_node,
                c.parent_children[0],
                c.parent_children[1],
                c.parent_children[2],
                c.parent_children[3],
                c.missing_tile,
                c.reason,
            );
        }
    }
    if let Some(rej) = s.compressed_reject {
        static SEEN_COMPRESSED_REJECT: LazyLock<
            Mutex<HashSet<(&'static str, u32, u32, u32, u32, u32, u32, u32)>>,
        > = LazyLock::new(Default::default);
        let first = {
            let mut g = SEEN_COMPRESSED_REJECT.lock().unwrap_or_else(|e| e.into_inner());
            g.len() < 16
                && g.insert((
                    rej.reject_reason,
                    rej.w0,
                    rej.w4,
                    rej.w12,
                    rej.w40,
                    rej.w48,
                    rej.w52,
                    rej.w56,
                ))
        };
        if first {
            crate::xlog_warn!(
                "D3D12.X: bvh compressed header rejected (frame={frame}, tlas={va:#x}, level={:#x}, reason={}, w0={:#x}, w4={:#x}, w12={:#x}, w40={:#x}, w48={:#x}, w52={:#x}, w56={:#x})",
                rej.level_va,
                rej.reject_reason,
                rej.w0,
                rej.w4,
                rej.w12,
                rej.w40,
                rej.w48,
                rej.w52,
                rej.w56,
            );
        }
    }
    if let Some(f) = s.far_node_diag {
        let same_as_cut = s
            .cut_info
            .is_some_and(|c| c.level_va == f.level_va && c.node == f.node);
        if !same_as_cut {
            static SEEN_FAR_DIAG: LazyLock<Mutex<HashSet<(u64, u64, u32)>>> =
                LazyLock::new(Default::default);
            let first = {
                let mut g = SEEN_FAR_DIAG.lock().unwrap_or_else(|e| e.into_inner());
                g.len() < 8 && g.insert((va, f.level_va, f.node))
            };
            if first {
                crate::xlog_info!(
                    "D3D12.X: bvh far-node diag (frame={frame}, tlas={va:#x}, level={:#x}, node={:#x}, off={:#x}, h52={:#x}, h56={:#x}, hdr_w0={:#x}, compressed={}, parent={:#x}, children=[{:#x},{:#x},{:#x},{:#x}], tile={:#x})",
                    f.level_va,
                    f.node,
                    ((f.node & !7) as u64) << 3,
                    f.h52,
                    f.h56,
                    f.hdr_w0,
                    f.compressed_hdr,
                    f.parent_node,
                    f.parent_children[0],
                    f.parent_children[1],
                    f.parent_children[2],
                    f.parent_children[3],
                    f.missing_tile,
                );
            }
        }
    }
    if total_us >= SLOW_WALK_LOG_US {
        static SLOW_WALKS: AtomicU64 = AtomicU64::new(0);
        let sn = SLOW_WALKS.fetch_add(1, Ordering::Relaxed) + 1;
        if sn <= 8 || sn.is_power_of_two() {
            let top_kib = s.top.tiles.iter().map(|x| x.1).sum::<u64>() >> 10;
            crate::xlog_info!(
                "D3D12.X: slow acceleration structure walk at {va:#x} (frame={frame}, slow #{sn}): total={total_us} µs (walk={walk_us} cpu_tiles={cpu_tiles_us} finish={finish_us} ask={ask_us} queue_lag={queue_lag_us} µs), {nodes} nodes, {top_kib} KiB top, {} BLAS ({} walked, {} KiB), invalidated={invalidated}",
                s.referenced.len(),
                s.bottoms.len(),
                bottom_bytes >> 10,
            );
        }
    }
    if n.is_power_of_two() {
        let top_kib = s.top.tiles.iter().map(|x| x.1).sum::<u64>() >> 10;
        let cut = s.cut.map_or(String::new(), |c| format!(", truncated: {c}"));
        let parents = if s.top.nodes != 0 && s.top.parents.is_none() { ", no parent array" } else { "" };
        crate::xlog_info!(
            "D3D12.X: acceleration structure at {va:#x}: {nodes} nodes, {top_kib} KiB of top level, {} bottom levels ({} KiB) asked for; total {total_us} µs (walk={walk_us} cpu_tiles={cpu_tiles_us} finish={finish_us} ask={ask_us} lag={queue_lag_us} µs){cut}{parents} (walk {n})",
            s.referenced.len(),
            bottom_bytes >> 10
        );
    }
    invalidated
}

fn cache_hit_pct(hits: u64, misses: u64, neg_hits: u64) -> f64 {
    let total = hits.saturating_add(misses).saturating_add(neg_hits);
    if total == 0 {
        0.0
    } else {
        (hits.saturating_add(neg_hits) as f64) * 100.0 / (total as f64)
    }
}

fn format_summary_lines(r: &Reg, present_seq: u64, walk_cache_peak_bytes: u64) -> Vec<String> {
    if r.tops.is_empty() {
        return Vec::new();
    }
    let mut tops: Vec<&Top> = r.tops.iter().collect();
    tops.sort_by_key(|t| t.va);
    let settled_bottoms = r
        .bottom_backoff
        .values()
        .filter(|bb| bb.settled_incomplete)
        .count();

    let mut tot_attempts = 0u64;
    let mut tot = TopWalkCounters::default();
    for t in &tops {
        tot_attempts = tot_attempts.saturating_add(t.attempts);
        let c = r.top_counters.get(&t.va).copied().unwrap_or_default();
        tot.valid = tot.valid.saturating_add(c.valid);
        tot.invalidated = tot.invalidated.saturating_add(c.invalidated);
        tot.top_and_blas_stale = tot.top_and_blas_stale.saturating_add(c.top_and_blas_stale);
        tot.top_stale = tot.top_stale.saturating_add(c.top_stale);
        tot.blas_stale = tot.blas_stale.saturating_add(c.blas_stale);
        tot.dirty_write_stale = tot.dirty_write_stale.saturating_add(c.dirty_write_stale);
        tot.aborted = tot.aborted.saturating_add(c.aborted);
        tot.parity_suppressed = tot.parity_suppressed.saturating_add(c.parity_suppressed);
        tot.cache_hits = tot.cache_hits.saturating_add(c.cache_hits);
        tot.cache_misses = tot.cache_misses.saturating_add(c.cache_misses);
        tot.neg_cache_hits = tot.neg_cache_hits.saturating_add(c.neg_cache_hits);
        tot.unreadable_tiles = tot.unreadable_tiles.saturating_add(c.unreadable_tiles);
    }

    let mut lines = Vec::with_capacity(tops.len() + 1);
    lines.push(format!(
        "D3D12.X: bvh_want summary: tops={} bottoms={} settled_bottoms={} frame={} present={} attempts={} outcomes(valid={} inv={} top_blas={} top={} blas={} dirty={} abort={}) parity_suppressed={} cache(hits={} misses={} neg_hits={} hit_pct={:.1}%) unreadable_tiles={} walk_cache_peak_mb={:.1}",
        tops.len(),
        r.bottoms.len(),
        settled_bottoms,
        r.frame,
        present_seq,
        tot_attempts,
        tot.valid,
        tot.invalidated,
        tot.top_and_blas_stale,
        tot.top_stale,
        tot.blas_stale,
        tot.dirty_write_stale,
        tot.aborted,
        tot.parity_suppressed,
        tot.cache_hits,
        tot.cache_misses,
        tot.neg_cache_hits,
        cache_hit_pct(tot.cache_hits, tot.cache_misses, tot.neg_cache_hits),
        tot.unreadable_tiles,
        walk_cache_peak_bytes as f64 / (1024.0 * 1024.0),
    ));

    for t in tops {
        let c = r.top_counters.get(&t.va).copied().unwrap_or_default();
        let settled_refs = t
            .referenced
            .iter()
            .filter(|a| r.bottom_backoff.get(a).is_some_and(|bb| bb.settled_incomplete))
            .count();
        lines.push(format!(
            "D3D12.X: bvh_want summary top va={:#x} attempts={} outcomes(valid={} inv={} top_blas={} top={} blas={} dirty={} abort={}) suppressed={} inv_pred(remap={} forget={} ovf={} t_dirty={} t_if={} t_tw={} t_tf={} b_if={} b_tw={} b_tf={}) stale_cause(zero_hdr={} t_unr={} b_unr={} cleared={}) cuts(hdr_unr={} node_unr={} bad_id={} parent_oob={} caps={} other={}) cache(hits={} misses={} neg_hits={} hit_pct={:.1}%) unreadable_tiles={} refs={} settled_refs={} nodes={} stale={}",
            t.va,
            t.attempts,
            c.valid,
            c.invalidated,
            c.top_and_blas_stale,
            c.top_stale,
            c.blas_stale,
            c.dirty_write_stale,
            c.aborted,
            c.parity_suppressed,
            c.inv_va_remap,
            c.inv_asks_forgotten,
            c.inv_overflow,
            c.inv_top_dirty,
            c.inv_top_in_flight,
            c.inv_top_tile_write,
            c.inv_top_tile_filtered,
            c.inv_bottom_in_flight,
            c.inv_bottom_tile_write,
            c.inv_bottom_tile_filtered,
            c.stale_top_zero_hdr,
            c.stale_top_unreadable,
            c.stale_blas_unreadable,
            c.stale_bottoms_cleared,
            c.cut_header_unreadable,
            c.cut_node_unreadable,
            c.cut_bad_node_id,
            c.cut_parent_oob,
            c.cut_caps,
            c.cut_other,
            c.cache_hits,
            c.cache_misses,
            c.neg_cache_hits,
            cache_hit_pct(c.cache_hits, c.cache_misses, c.neg_cache_hits),
            c.unreadable_tiles,
            t.referenced.len(),
            settled_refs,
            t.nodes,
            t.stale,
        ));
    }
    lines
}

/// Emit shutdown summary of pre-suppression per-top BVH walk counters, cut reasons, unreadable-tile
/// counts, settled-incomplete BLAS counts, and walk tile cache hit rates.
pub fn log_summary() {
    let present_seq = FRAME_SEQ.load(Ordering::Relaxed);
    let peak_bytes = bvh::walk_cache_peak_bytes();
    let lines = with(|r| format_summary_lines(r, present_seq, peak_bytes));
    for line in lines {
        crate::xlog_info!("{line}");
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod bg_walk_tests {
    #![cfg(feature = "t-d3d12x-vram")]
    use super::*;
    use std::sync::{mpsc, Arc};
    use std::time::Duration;

    struct ForceSpawnFailureGuard(bool);

    impl ForceSpawnFailureGuard {
        fn new(fail: bool) -> Self {
            let prev = FORCE_WORKER_SPAWN_FAILURE.with(|f| f.replace(fail));
            Self(prev)
        }
    }

    impl Drop for ForceSpawnFailureGuard {
        fn drop(&mut self) {
            FORCE_WORKER_SPAWN_FAILURE.with(|f| f.set(self.0));
        }
    }

    fn put_u32(buf: &mut [u8], at: usize, words: &[u32]) {
        for (k, w) in words.iter().enumerate() {
            buf[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    fn covers_tile(tiles: &[(u64, u64)], tile_va: u64) -> bool {
        tiles
            .iter()
            .any(|&(at, len)| tile_va >= at && tile_va.saturating_add(TILE) <= at.saturating_add(len))
    }

    fn build_two_tile_blas() -> (Vec<u8>, Vec<u8>, u32) {
        let mut tile0 = vec![0u8; TILE as usize];
        let root = (bvh::HEADER_BYTES / 8) as u32 | bvh::BOX32;
        let leaf0_off = bvh::HEADER_BYTES + 128;
        let leaf0_id = (leaf0_off / 8) as u32;
        let leaf1_id = (TILE / 8) as u32;
        put_u32(&mut tile0, bvh::ROOT_AT, &[root]);
        put_u32(&mut tile0, bvh::HEADER_BYTES, &[leaf0_id, leaf1_id, bvh::INVALID, bvh::INVALID]);
        put_u32(&mut tile0, leaf0_off + 48, &[1, 0, bvh::INVALID, 0x89]);

        let mut tile1 = vec![0u8; TILE as usize];
        put_u32(&mut tile1, 48, &[1, 1, bvh::INVALID, 0x89]);
        (tile0, tile1, root)
    }

    fn build_two_tile_tlas(blas_a: (u64, u32), blas_b: (u64, u32)) -> (Vec<u8>, Vec<u8>) {
        let mut tile0 = vec![0u8; TILE as usize];
        let root = (bvh::HEADER_BYTES / 8) as u32 | bvh::BOX32;
        let inst0_off = bvh::HEADER_BYTES + 128;
        let inst0_id = (inst0_off / 8) as u32 | bvh::INSTANCE;
        let inst1_id = (TILE / 8) as u32 | bvh::INSTANCE;
        put_u32(&mut tile0, bvh::ROOT_AT, &[root]);
        put_u32(&mut tile0, bvh::HEADER_BYTES, &[inst0_id, inst1_id, bvh::INVALID, bvh::INVALID]);
        put_u32(&mut tile0, inst0_off + 56, &[blas_a.1, (blas_a.0 >> 8) as u32]);

        let mut tile1 = vec![0u8; TILE as usize];
        put_u32(&mut tile1, 56, &[blas_b.1, (blas_b.0 >> 8) as u32]);
        (tile0, tile1)
    }

    fn build_tlas_two_blases(blas_a: (u64, u32), blas_b: (u64, u32)) -> Vec<u8> {
        let mut tile0 = vec![0u8; TILE as usize];
        let root = (bvh::HEADER_BYTES / 8) as u32 | bvh::BOX32;
        let inst0_off = bvh::HEADER_BYTES + 128;
        let inst1_off = bvh::HEADER_BYTES + 256;
        let inst0_id = (inst0_off / 8) as u32 | bvh::INSTANCE;
        let inst1_id = (inst1_off / 8) as u32 | bvh::INSTANCE;
        put_u32(&mut tile0, bvh::ROOT_AT, &[root]);
        put_u32(&mut tile0, bvh::HEADER_BYTES, &[inst0_id, inst1_id, bvh::INVALID, bvh::INVALID]);
        put_u32(&mut tile0, inst0_off + 56, &[blas_a.1, (blas_a.0 >> 8) as u32]);
        put_u32(&mut tile0, inst1_off + 56, &[blas_b.1, (blas_b.0 >> 8) as u32]);
        tile0
    }

    fn build_tlas_and_blas(blas_va: u64) -> (Vec<u8>, Vec<u8>) {
        let blas = bvh::build(&[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], 0);
        let inst = bvh::Instance {
            transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            id: 1,
            mask: 0xFF,
            contribution: 0,
            flags: 0,
            blas_address: blas_va,
            blas_root: blas.root,
            blas_bounds: blas.bounds(),
        };
        let mut tlas_mem = bvh::build_top(&[inst]).data;
        tlas_mem.resize(TILE as usize, 0);
        let mut blas_mem = blas.data;
        blas_mem.resize(TILE as usize, 0);
        (tlas_mem, blas_mem)
    }

    fn walk_with_mid_hook(
        r: &mut Reg,
        va: u64,
        gen_before: (u64, u64),
        gen_after: (u64, u64),
        read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
        during_walk: impl FnOnce(&mut Reg),
    ) -> (Vec<(u64, u64)>, bool) {
        let (frame, writes, fresh) = begin_walk_with_fresh(r, va, gen_before.0).expect("begin_walk_with_fresh");
        let s = bvh::walk_scene(read, va, &bvh::Limits::default(), &mut |b| !fresh.contains(&b));
        during_walk(r);
        let mut tiles: Vec<(u64, u64)> = s
            .top
            .tiles
            .iter()
            .chain(s.bottoms.iter().flat_map(|b| &b.tiles))
            .copied()
            .collect();
        let top_cpu = cpu_tiles_with(va, &s.top.tiles, &s.top.unreadable_tiles, |a| a);
        let bottoms_cpu: Vec<Vec<u64>> = s
            .bottoms
            .iter()
            .map(|b| cpu_tiles_with(b.base, &b.tiles, &b.unreadable_tiles, |a| a))
            .collect();
        let gen_change = GenChange::between(gen_before, gen_after);
        let (_, _, invalidated, _) = finish_walk_checked(
            r,
            va,
            frame,
            writes,
            gen_after,
            gen_change,
            0,
            &s,
            top_cpu,
            bottoms_cpu,
            &mut tiles,
            BOTTOMS,
        );
        (tiles, invalidated)
    }

    #[test]
    fn unrelated_write_during_walk_does_not_force_rewalk_while_overlapping_write_invalidates() {
        const TLAS_A: u64 = 0x1000_0000;
        const BLAS_1: u64 = 0x2000_0000;
        const TLAS_B: u64 = 0x3000_0000;
        const BLAS_2: u64 = 0x4000_0000;
        const UNRELATED_PAGE: u64 = 0x5000_0000;

        let (t_a, b_1) = build_tlas_and_blas(BLAS_1);
        let (t_b, b_2) = build_tlas_and_blas(BLAS_2);
        let mut read = |a: u64, out: &mut [u8]| {
            for (base, data) in [(TLAS_A, &t_a), (BLAS_1, &b_1), (TLAS_B, &t_b), (BLAS_2, &b_2)] {
                if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                    out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                    return true;
                }
            }
            false
        };

        let mut r = Reg::default();
        // 1. Initial walk of TLAS_B -> BLAS_2 so it is watched.
        let (_, inv_b) = walk_with_mid_hook(&mut r, TLAS_B, (1, 1), (1, 1), &mut read, |_| {});
        assert!(!inv_b);
        assert!(!r.tops.iter().find(|t| t.va == TLAS_B).unwrap().stale);

        // 2. Walk TLAS_A -> BLAS_1 while UNRELATED writes hit TLAS_B, BLAS_2, and an unwatched page.
        // Previously `r.writes != writes` forced an infinite every-frame re-walk of TLAS_A!
        let (tiles_a, inv_a) = walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (1, 1), &mut read, |reg| {
            mark_written(reg, &[TLAS_B as usize, BLAS_2 as usize, UNRELATED_PAGE as usize], 0x1000);
        });
        assert!(!inv_a, "unrelated writes outside TLAS_A/BLAS_1 must NOT invalidate TLAS_A");
        assert!(tiles_a.contains(&(TLAS_A, TILE)) && tiles_a.contains(&(BLAS_1, TILE)));
        let top_a = r.tops.iter().find(|t| t.va == TLAS_A).unwrap();
        assert!(!top_a.stale && !top_a.dirty_write, "TLAS_A must commit clean despite unrelated writes");
        assert_eq!(due(&mut r), vec![TLAS_B], "only TLAS_B (actually written) should be due");
        assert_eq!(r.active_walks, 0);
        assert!(r.in_flight_tiles.is_empty() && r.in_flight_tops.is_empty() && r.in_flight_bottoms.is_empty());

        // 3. Overlapping write to TLAS_A during a walk MUST invalidate, retain prior coverage, and
        // schedule TLAS_A for immediate retry.
        let (tiles_overlap, inv_overlap) =
            walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (1, 1), &mut read, |reg| {
                mark_written(reg, &[TLAS_A as usize], 0x1000);
            });
        assert!(inv_overlap, "overlapping write to TLAS_A during walk must invalidate");
        assert!(tiles_overlap.is_empty(), "torn walk must not emit replacement asks while prior coverage is retained");
        let top_a = r.tops.iter().find(|t| t.va == TLAS_A).unwrap();
        assert!(top_a.stale && top_a.dirty_write);
        assert_eq!(top_a.tiles, vec![(TLAS_A, TILE)], "prior valid TLAS coverage must be retained");
        assert_eq!(top_a.referenced, vec![BLAS_1], "prior referenced BLAS list must be retained");
        assert!(due(&mut r).contains(&TLAS_A));

        // 4. Overlapping write to a cached/shared BLAS referenced by TLAS_A (even when BLAS_1 was
        // skipped by `fresh_bottoms` during walk_scene) MUST invalidate TLAS_A.
        let (_, inv_shared_blas) = walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (1, 1), &mut read, |reg| {
            mark_written(reg, &[BLAS_1 as usize], 0x1000);
        });
        assert!(inv_shared_blas, "write to shared referenced BLAS during walk must invalidate TLAS_A");
        assert!(r.bottoms[&BLAS_1].stale && r.bottoms[&BLAS_1].dirty_write);
        assert!(r.tops.iter().find(|t| t.va == TLAS_A).unwrap().stale);

        // 4b. Subsequent clean re-walk after the pre-existing BLAS_1 write must re-walk BLAS_1
        // and clear both BLAS_1 and TLAS_A stale/dirty_write flags (no self-invalidation loop).
        let (tiles_clean, inv_clean) = walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (1, 1), &mut read, |_| {});
        assert!(!inv_clean, "clean re-walk after pre-existing BLAS write must succeed");
        assert!(tiles_clean.contains(&(TLAS_A, TILE)) && tiles_clean.contains(&(BLAS_1, TILE)));
        assert!(!r.bottoms[&BLAS_1].stale && !r.bottoms[&BLAS_1].dirty_write);
        let top_a = r.tops.iter().find(|t| t.va == TLAS_A).unwrap();
        assert!(!top_a.stale && !top_a.dirty_write);

        // 5. Write to a BRAND-NEW tile discovered for the first time during a walk (not yet in
        // `r.watch` when `begin_walk` started) MUST also invalidate.
        const TLAS_NEW: u64 = 0x6000_0000;
        const BLAS_NEW: u64 = 0x7000_0000;
        let (t_new, b_new) = build_tlas_and_blas(BLAS_NEW);
        let mut read_new = |a: u64, out: &mut [u8]| {
            for (base, data) in [(TLAS_NEW, &t_new), (BLAS_NEW, &b_new)] {
                if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                    out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                    return true;
                }
            }
            false
        };
        let (_, inv_new) = walk_with_mid_hook(&mut r, TLAS_NEW, (1, 1), (1, 1), &mut read_new, |reg| {
            assert!(!reg.watch.contains_key(&(BLAS_NEW / TILE)));
            mark_written(reg, &[BLAS_NEW as usize], 0x1000);
        });
        assert!(inv_new, "write to newly discovered unwatched BLAS tile during walk must invalidate");
        assert!(r.tops.iter().find(|t| t.va == TLAS_NEW).unwrap().stale);
    }

    #[test]
    fn generation_change_during_walk_retains_prior_coverage_and_schedules_retry() {
        const TLAS_A: u64 = 0x1200_0000;
        const BLAS_1: u64 = 0x2200_0000;
        let (t_a, b_1) = build_tlas_and_blas(BLAS_1);
        let mut read = |a: u64, out: &mut [u8]| {
            for (base, data) in [(TLAS_A, &t_a), (BLAS_1, &b_1)] {
                if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                    out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                    return true;
                }
            }
            false
        };

        let mut r = Reg::default();
        let (_, inv1) = walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (1, 1), &mut read, |_| {});
        assert!(!inv1);
        let prior_tiles = r.tops[0].tiles.clone();
        let prior_refs = r.tops[0].referenced.clone();
        assert!(!prior_tiles.is_empty() && prior_refs == vec![BLAS_1]);

        // Second walk sees an actual VA remap mid-walk (`map_gen`: 1 -> 2) and unreadable memory.
        let mut unreadable = |_a: u64, _out: &mut [u8]| false;
        let (tiles2, inv2) = walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (2, 1), &mut unreadable, |_| {});
        assert!(inv2, "VA remap mid-walk must invalidate");
        assert!(tiles2.is_empty(), "remapped walk must not ask torn or stale old-mapping tiles");
        assert_eq!(r.tops[0].tiles, prior_tiles, "prior TLAS metadata must be retained across aborted remap walk");
        assert_eq!(r.tops[0].referenced, prior_refs, "prior BLAS refs must be retained across aborted remap walk");
        assert!(r.tops[0].stale && r.tops[0].dirty_write && !r.tops[0].walking);
        assert!(r.bottoms[&BLAS_1].stale, "referenced BLAS must be marked stale on VA remap");
        assert_eq!(due(&mut r), vec![TLAS_A]);
    }

    #[test]
    fn background_worker_coalesces_bursts_and_returns_without_blocking_caller() {
        let worker = Arc::new(FrameWorker::new());
        let (entered1_tx, entered1_rx) = mpsc::channel();
        let (release1_tx, release1_rx) = mpsc::channel();
        let (frames_tx, frames_rx) = mpsc::channel();
        let w = worker.clone();
        let handle = std::thread::spawn(move || {
            let mut first = true;
            while let Some((frame, _lag_us)) = w.take_pending_blocking() {
                frames_tx.send(frame).unwrap();
                if first {
                    first = false;
                    entered1_tx.send(()).unwrap();
                    let _ = release1_rx.recv_timeout(Duration::from_secs(2));
                }
            }
        });

        // Kick off walk #1 and wait until worker is actively inside it.
        worker.notify_frame(1);
        entered1_rx.recv_timeout(Duration::from_secs(2)).expect("worker started frame 1");

        // Burst frames 2..=10 while walk #1 is blocked: caller must NOT block, and all 9 frames
        // must coalesce into a single wakeup delivering `latest_frame == 10`.
        let t0 = Instant::now();
        for f in 2..=10 {
            worker.notify_frame(f);
        }
        assert!(
            t0.elapsed() < Duration::from_millis(100),
            "notify_frame must not block on in-flight walk (took {:?})",
            t0.elapsed()
        );

        release1_tx.send(()).unwrap();
        assert_eq!(frames_rx.recv_timeout(Duration::from_secs(2)).unwrap(), 1);
        assert_eq!(frames_rx.recv_timeout(Duration::from_secs(2)).unwrap(), 10);
        assert!(
            frames_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "burst frames 2..=10 must coalesce into one follow-up walk"
        );
        worker.shutdown();
        handle.join().unwrap();
    }

    #[test]
    fn worker_spawn_failure_and_exit_fall_back_synchronously_and_publish_coverage() {
        const TLAS: u64 = 0x1400_0000;
        const BLAS: u64 = 0x2400_0000;

        let (t_mem, b_mem) = build_tlas_and_blas(BLAS);
        let mut read = |a: u64, out: &mut [u8]| {
            for (base, data) in [(TLAS, &t_mem), (BLAS, &b_mem)] {
                if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                    out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                    return true;
                }
            }
            false
        };

        let mut r = Reg::default();
        let (_, inv0) = walk_with_mid_hook(&mut r, TLAS, (1, 1), (1, 1), &mut read, |_| {});
        assert!(!inv0);

        // 1. Forced worker spawn failure: `dispatch_frame` MUST NOT enqueue wakes to nobody and
        // MUST fall back synchronously on that frame and publish full coverage cleanly.
        mark_written(&mut r, &[TLAS as usize, BLAS as usize], 0x1000);
        let worker = FrameWorker::new();
        let mut published1 = Vec::new();
        {
            let _force_fail = ForceSpawnFailureGuard::new(true);
            dispatch_frame(
                &worker,
                1,
                false,
                || spawn_worker_thread("ucl-bvh-walk-test", || {}),
                |target_frame| {
                    for va in due_at(&mut r, target_frame, (1, 1)) {
                        let (tiles, inv) = walk_with_mid_hook(&mut r, va, (1, 1), (1, 1), &mut read, |_| {});
                        assert!(!inv);
                        published1.extend(tiles);
                    }
                },
            );
        }
        assert_eq!(worker.status(), WorkerStatus::Failed);
        assert!(!worker.has_pending(), "failed worker startup must not leave pending wake");
        assert!(covers_tile(&published1, TLAS) && covers_tile(&published1, BLAS));
        assert!(!r.tops[0].stale && !r.tops[0].dirty_write);

        // Subsequent frame on a Failed worker also runs sync fallback without enqueuing.
        mark_written(&mut r, &[BLAS as usize], 0x1000);
        let mut published2 = Vec::new();
        dispatch_frame(
            &worker,
            2,
            false,
            || panic!("failed worker must stay safely in sync fallback"),
            |target_frame| {
                for va in due_at(&mut r, target_frame, (1, 1)) {
                    let (tiles, inv) = walk_with_mid_hook(&mut r, va, (1, 1), (1, 1), &mut read, |_| {});
                    assert!(!inv);
                    published2.extend(tiles);
                }
            },
        );
        assert_eq!(worker.status(), WorkerStatus::Failed);
        assert!(!worker.has_pending());
        assert!(covers_tile(&published2, TLAS) && covers_tile(&published2, BLAS));
        assert!(!r.tops[0].stale && !r.bottoms[&BLAS].stale);

        // 2. Worker thread exits unexpectedly: `WorkerExitGuard` marks `Exited` and clears pending,
        // and the next frame falls back synchronously and publishes coverage cleanly.
        struct NotifyOnDrop(Option<mpsc::Sender<()>>);
        impl Drop for NotifyOnDrop {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }

        let worker2 = Arc::new(FrameWorker::new());
        let (exited_tx, exited_rx) = mpsc::channel();
        let w2 = worker2.clone();
        let mut ran_sync_on_live_worker = false;
        dispatch_frame(
            &worker2,
            3,
            false,
            move || {
                spawn_worker_thread("ucl-bvh-walk-exit-test", move || {
                    // Drop order is reverse of declaration: `_exit_guard` marks Exited BEFORE
                    // `_notify_after_exit` signals the test thread.
                    let _notify_after_exit = NotifyOnDrop(Some(exited_tx));
                    let _exit_guard = WorkerExitGuard(&w2);
                    let _ = w2.take_pending_blocking();
                })
            },
            |_| ran_sync_on_live_worker = true,
        );
        assert!(!ran_sync_on_live_worker, "live worker spawn should hand off asynchronously");
        exited_rx.recv_timeout(Duration::from_secs(2)).expect("worker exit guard ran");
        assert_eq!(worker2.status(), WorkerStatus::Exited);
        assert!(!worker2.has_pending());

        mark_written(&mut r, &[TLAS as usize, BLAS as usize], 0x1000);
        let mut published3 = Vec::new();
        dispatch_frame(
            &worker2,
            4,
            false,
            || panic!("exited worker must fall back synchronously instead of enqueuing"),
            |target_frame| {
                for va in due_at(&mut r, target_frame, (1, 1)) {
                    let (tiles, inv) = walk_with_mid_hook(&mut r, va, (1, 1), (1, 1), &mut read, |_| {});
                    assert!(!inv);
                    published3.extend(tiles);
                }
            },
        );
        assert!(!worker2.has_pending());
        assert!(covers_tile(&published3, TLAS) && covers_tile(&published3, BLAS));
        assert!(!r.tops[0].stale && !r.tops[0].dirty_write);
    }

    #[test]
    fn partial_incomplete_walk_preserves_prior_coverage_and_keeps_retry_watch_armed() {
        const TLAS: u64 = 0x1600_0000;
        const TLAS_TILE1: u64 = TLAS + TILE;
        const BLAS_A: u64 = 0x2600_0000;
        const BLAS_B: u64 = 0x2700_0000;
        const BLAS_B_TILE1: u64 = BLAS_B + TILE;

        let blas_a = bvh::build(&[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], 0);
        let mut blas_a_mem = blas_a.data.clone();
        blas_a_mem.resize(TILE as usize, 0);
        let (blas_b_tile0, blas_b_tile1, blas_b_root) = build_two_tile_blas();
        let (mut tlas_tile0, tlas_tile1) = build_two_tile_tlas((BLAS_A, blas_a.root), (BLAS_B, blas_b_root));

        let try_region = |a: u64, out: &mut [u8], base: u64, data: &[u8]| {
            if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                true
            } else {
                false
            }
        };

        let mut r = Reg::default();

        // 1. Initial complete walk establishes full coverage {TLAS_0, TLAS_1, BLAS_A, BLAS_B_0, BLAS_B_1}.
        {
            let mut read_all = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS, &tlas_tile0)
                    || try_region(a, out, TLAS_TILE1, &tlas_tile1)
                    || try_region(a, out, BLAS_A, &blas_a_mem)
                    || try_region(a, out, BLAS_B, &blas_b_tile0)
                    || try_region(a, out, BLAS_B_TILE1, &blas_b_tile1)
            };
            let (_, inv) = walk_with_mid_hook(&mut r, TLAS, (1, 1), (1, 1), &mut read_all, |_| {});
            assert!(!inv);
        }
        assert_eq!(r.tops[0].tiles, vec![(TLAS, 2 * TILE)]);
        assert_eq!(r.tops[0].referenced, vec![BLAS_A, BLAS_B]);
        assert_eq!(r.bottoms[&BLAS_A].tiles, vec![(BLAS_A, TILE)]);
        assert_eq!(r.bottoms[&BLAS_B].tiles, vec![(BLAS_B, 2 * TILE)]);
        assert!(!r.tops[0].stale);

        // 2. Partial incomplete TLAS walk on the SAME mapping: TLAS_0 + BLAS_A readable,
        // TLAS_1 (referencing BLAS_B) unreadable. Must preserve {A, B} (NOT shrink to {A}) and
        // keep retry watch armed on TLAS_1.
        mark_written(&mut r, &[TLAS as usize], 0x1000);
        {
            let mut read_partial_top = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS, &tlas_tile0)
                    || try_region(a, out, BLAS_A, &blas_a_mem)
                    || try_region(a, out, BLAS_B, &blas_b_tile0)
                    || try_region(a, out, BLAS_B_TILE1, &blas_b_tile1)
            };
            let (_, inv) = walk_with_mid_hook(&mut r, TLAS, (1, 1), (1, 1), &mut read_partial_top, |_| {});
            assert!(!inv);
        }
        assert_eq!(
            r.tops[0].tiles,
            vec![(TLAS, 2 * TILE)],
            "partial incomplete TLAS walk must preserve prior TLAS_1 coverage"
        );
        assert_eq!(
            r.tops[0].referenced,
            vec![BLAS_A, BLAS_B],
            "partial incomplete TLAS walk must preserve prior BLAS_B reference"
        );
        assert!(r.tops[0].stale, "partial incomplete TLAS walk must stay stale for retry");
        assert!(
            r.watch.contains_key(&(TLAS_TILE1 / TILE)),
            "retry watch must remain armed for unreadable TLAS_1 tile"
        );
        // Reissuing after an ask-forget on the same mapping must cover BOTH A and B.
        let reissued = view_made_lookup(&mut r, TLAS, (1, 2)).expect("reissue during backoff");
        assert!(covers_tile(&reissued, TLAS) && covers_tile(&reissued, TLAS_TILE1));
        assert!(covers_tile(&reissued, BLAS_A));
        assert!(covers_tile(&reissued, BLAS_B) && covers_tile(&reissued, BLAS_B_TILE1));

        // 3. Partial incomplete BLAS_B walk on the SAME mapping: TLAS complete, BLAS_A readable,
        // BLAS_B tile 0 readable, BLAS_B tile 1 unreadable. Must preserve {BLAS_B_0, BLAS_B_1}.
        mark_written(&mut r, &[BLAS_B as usize], 0x1000);
        {
            let mut read_partial_blas = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS, &tlas_tile0)
                    || try_region(a, out, TLAS_TILE1, &tlas_tile1)
                    || try_region(a, out, BLAS_A, &blas_a_mem)
                    || try_region(a, out, BLAS_B, &blas_b_tile0)
            };
            let (_, inv) = walk_with_mid_hook(&mut r, TLAS, (1, 2), (1, 2), &mut read_partial_blas, |_| {});
            assert!(!inv);
        }
        assert_eq!(
            r.bottoms[&BLAS_B].tiles,
            vec![(BLAS_B, 2 * TILE)],
            "partial incomplete BLAS walk must NOT shrink prior 2-tile BLAS coverage to 1 tile"
        );
        assert!(r.bottoms[&BLAS_B].stale && r.tops[0].stale);
        assert!(
            r.watch.contains_key(&(BLAS_B_TILE1 / TILE)),
            "retry watch must remain armed for unreadable BLAS_B tile 1"
        );

        // 4. Complete walk cleanly prunes removed references/tiles once all reads succeed.
        let inst0_id = ((bvh::HEADER_BYTES + 128) / 8) as u32 | bvh::INSTANCE;
        put_u32(&mut tlas_tile0, bvh::HEADER_BYTES, &[inst0_id, bvh::INVALID, bvh::INVALID, bvh::INVALID]);
        mark_written(&mut r, &[TLAS as usize], 0x1000);
        {
            let mut read_pruned = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS, &tlas_tile0) || try_region(a, out, BLAS_A, &blas_a_mem)
            };
            let (_, inv) = walk_with_mid_hook(&mut r, TLAS, (1, 2), (1, 2), &mut read_pruned, |_| {});
            assert!(!inv);
        }
        assert_eq!(r.tops[0].tiles, vec![(TLAS, TILE)]);
        assert_eq!(r.tops[0].referenced, vec![BLAS_A]);
        assert!(!r.tops[0].stale, "complete walk clears stale and commits pruned coverage");

        // 5. After a VA remap (`map_gen`: 1 -> 2), an incomplete walk must NOT merge stale ranges
        // from the old mapping.
        let inst1_id = (TILE / 8) as u32 | bvh::INSTANCE;
        put_u32(&mut tlas_tile0, bvh::HEADER_BYTES, &[inst0_id, inst1_id, bvh::INVALID, bvh::INVALID]);
        {
            let mut read_all = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS, &tlas_tile0)
                    || try_region(a, out, TLAS_TILE1, &tlas_tile1)
                    || try_region(a, out, BLAS_A, &blas_a_mem)
                    || try_region(a, out, BLAS_B, &blas_b_tile0)
                    || try_region(a, out, BLAS_B_TILE1, &blas_b_tile1)
            };
            let _ = walk_with_mid_hook(&mut r, TLAS, (1, 2), (1, 2), &mut read_all, |_| {});
        }
        assert_eq!(r.tops[0].referenced, vec![BLAS_A, BLAS_B]);
        {
            let mut read_partial_remapped = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS, &tlas_tile0) || try_region(a, out, BLAS_A, &blas_a_mem)
            };
            let (tiles_remap, inv) =
                walk_with_mid_hook(&mut r, TLAS, (2, 2), (2, 2), &mut read_partial_remapped, |_| {});
            assert!(!inv);
            assert!(covers_tile(&tiles_remap, TLAS) && covers_tile(&tiles_remap, BLAS_A));
            assert!(!covers_tile(&tiles_remap, TLAS_TILE1) && !covers_tile(&tiles_remap, BLAS_B));
        }
        assert_eq!(r.tops[0].tiles, vec![(TLAS, TILE)], "VA remap must not merge old-mapping TLAS_1");
        assert_eq!(r.tops[0].referenced, vec![BLAS_A], "VA remap must not merge old-mapping BLAS_B");
        assert!(r.tops[0].stale);
    }

    #[test]
    fn shared_blas_referenced_by_multiple_tlases_stays_covered_across_updates() {
        const TLAS_1: u64 = 0x1800_0000;
        const TLAS_2: u64 = 0x1900_0000;
        const BLAS_SHARED: u64 = 0x2800_0000;
        const BLAS_SHARED_TILE1: u64 = BLAS_SHARED + TILE;
        const BLAS_ONLY_1: u64 = 0x2900_0000;
        const BLAS_ONLY_2: u64 = 0x2A00_0000;

        let (shared_t0, shared_t1, shared_root) = build_two_tile_blas();
        let b_only1 = bvh::build(&[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], 0);
        let mut b_only1_mem = b_only1.data.clone();
        b_only1_mem.resize(TILE as usize, 0);
        let b_only2 = bvh::build(&[[[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]]], 0);
        let mut b_only2_mem = b_only2.data.clone();
        b_only2_mem.resize(TILE as usize, 0);

        let mut tlas1_mem = build_tlas_two_blases((BLAS_SHARED, shared_root), (BLAS_ONLY_1, b_only1.root));
        let tlas2_mem = build_tlas_two_blases((BLAS_SHARED, shared_root), (BLAS_ONLY_2, b_only2.root));

        let try_region = |a: u64, out: &mut [u8], base: u64, data: &[u8]| {
            if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                true
            } else {
                false
            }
        };

        let mut r = Reg::default();
        // 1. Both TLAS_1 and TLAS_2 walk cleanly and share 2-tile BLAS_SHARED.
        {
            let mut read_all = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS_1, &tlas1_mem)
                    || try_region(a, out, TLAS_2, &tlas2_mem)
                    || try_region(a, out, BLAS_SHARED, &shared_t0)
                    || try_region(a, out, BLAS_SHARED_TILE1, &shared_t1)
                    || try_region(a, out, BLAS_ONLY_1, &b_only1_mem)
                    || try_region(a, out, BLAS_ONLY_2, &b_only2_mem)
            };
            let (t1, inv1) = walk_with_mid_hook(&mut r, TLAS_1, (1, 1), (1, 1), &mut read_all, |_| {});
            let (t2, inv2) = walk_with_mid_hook(&mut r, TLAS_2, (1, 1), (1, 1), &mut read_all, |_| {});
            assert!(!inv1 && !inv2);
            assert!(covers_tile(&t1, BLAS_SHARED) && covers_tile(&t1, BLAS_SHARED_TILE1));
            assert!(covers_tile(&t2, BLAS_SHARED) && covers_tile(&t2, BLAS_SHARED_TILE1));
        }

        // 2. Write to BLAS_SHARED marks BOTH TLAS_1 and TLAS_2 stale.
        mark_written(&mut r, &[BLAS_SHARED as usize], 0x1000);
        assert!(r.bottoms[&BLAS_SHARED].stale);
        assert!(r.tops.iter().find(|t| t.va == TLAS_1).unwrap().stale);
        assert!(r.tops.iter().find(|t| t.va == TLAS_2).unwrap().stale);

        // 3. TLAS_1 re-walks while BLAS_SHARED tile 1 is transiently unreadable: shared BLAS MUST
        // preserve both tiles for BOTH TLAS_1 and TLAS_2 instead of shrinking to 1 tile.
        {
            let mut read_partial_shared = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS_1, &tlas1_mem)
                    || try_region(a, out, TLAS_2, &tlas2_mem)
                    || try_region(a, out, BLAS_SHARED, &shared_t0)
                    || try_region(a, out, BLAS_ONLY_1, &b_only1_mem)
                    || try_region(a, out, BLAS_ONLY_2, &b_only2_mem)
            };
            let (_, inv) = walk_with_mid_hook(&mut r, TLAS_1, (1, 1), (1, 1), &mut read_partial_shared, |_| {});
            assert!(!inv);
        }
        assert_eq!(r.bottoms[&BLAS_SHARED].tiles, vec![(BLAS_SHARED, 2 * TILE)]);
        assert!(r.bottoms[&BLAS_SHARED].stale);
        assert!(r.watch.contains_key(&(BLAS_SHARED_TILE1 / TILE)));
        let t1_known = known_tiles(
            r.tops.iter().find(|t| t.va == TLAS_1).unwrap(),
            &r.bottoms,
            &r.bottom_map_gen,
            1,
        );
        let t2_known = known_tiles(
            r.tops.iter().find(|t| t.va == TLAS_2).unwrap(),
            &r.bottoms,
            &r.bottom_map_gen,
            1,
        );
        assert!(covers_tile(&t1_known, BLAS_SHARED) && covers_tile(&t1_known, BLAS_SHARED_TILE1));
        assert!(covers_tile(&t2_known, BLAS_SHARED) && covers_tile(&t2_known, BLAS_SHARED_TILE1));

        // 4. Shared BLAS tile 1 becomes readable again: TLAS_1 completes it, then TLAS_2 reuses
        // the freshly validated shared BLAS cleanly.
        mark_written(&mut r, &[BLAS_SHARED_TILE1 as usize], 0x1000);
        {
            let mut read_all = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS_1, &tlas1_mem)
                    || try_region(a, out, TLAS_2, &tlas2_mem)
                    || try_region(a, out, BLAS_SHARED, &shared_t0)
                    || try_region(a, out, BLAS_SHARED_TILE1, &shared_t1)
                    || try_region(a, out, BLAS_ONLY_1, &b_only1_mem)
                    || try_region(a, out, BLAS_ONLY_2, &b_only2_mem)
            };
            let (_, inv1) = walk_with_mid_hook(&mut r, TLAS_1, (1, 1), (1, 1), &mut read_all, |_| {});
            assert!(!inv1);
            assert!(!r.bottoms[&BLAS_SHARED].stale);
            assert!(!r.tops.iter().find(|t| t.va == TLAS_1).unwrap().stale);

            let (_, inv2) = walk_with_mid_hook(&mut r, TLAS_2, (1, 1), (1, 1), &mut read_all, |_| {});
            assert!(!inv2);
            assert!(!r.tops.iter().find(|t| t.va == TLAS_2).unwrap().stale);
        }

        // 5. Updating TLAS_1 to drop BLAS_SHARED leaves BLAS_SHARED covered and valid for TLAS_2.
        let inst1_only_id = ((bvh::HEADER_BYTES + 256) / 8) as u32 | bvh::INSTANCE;
        put_u32(&mut tlas1_mem, bvh::HEADER_BYTES, &[inst1_only_id, bvh::INVALID, bvh::INVALID, bvh::INVALID]);
        mark_written(&mut r, &[TLAS_1 as usize], 0x1000);
        {
            let mut read_all = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS_1, &tlas1_mem)
                    || try_region(a, out, TLAS_2, &tlas2_mem)
                    || try_region(a, out, BLAS_SHARED, &shared_t0)
                    || try_region(a, out, BLAS_SHARED_TILE1, &shared_t1)
                    || try_region(a, out, BLAS_ONLY_1, &b_only1_mem)
                    || try_region(a, out, BLAS_ONLY_2, &b_only2_mem)
            };
            let (_, inv1) = walk_with_mid_hook(&mut r, TLAS_1, (1, 1), (1, 1), &mut read_all, |_| {});
            assert!(!inv1);
        }
        assert_eq!(r.tops.iter().find(|t| t.va == TLAS_1).unwrap().referenced, vec![BLAS_ONLY_1]);
        assert_eq!(r.tops.iter().find(|t| t.va == TLAS_2).unwrap().referenced, vec![BLAS_SHARED, BLAS_ONLY_2]);
        let t2_after_forget = view_made_lookup(&mut r, TLAS_2, (1, 2)).expect("TLAS_2 reissue after ask-forget");
        assert!(covers_tile(&t2_after_forget, TLAS_2));
        assert!(covers_tile(&t2_after_forget, BLAS_SHARED) && covers_tile(&t2_after_forget, BLAS_SHARED_TILE1));
        assert!(covers_tile(&t2_after_forget, BLAS_ONLY_2));

        // Subsequent write to BLAS_SHARED marks TLAS_2 stale + dirty_write and leaves TLAS_1 clean.
        mark_written(&mut r, &[BLAS_SHARED as usize], 0x1000);
        assert!(!r.tops.iter().find(|t| t.va == TLAS_1).unwrap().stale);
        let t2_after_write = r.tops.iter().find(|t| t.va == TLAS_2).unwrap();
        assert!(t2_after_write.stale && t2_after_write.dirty_write);
    }

    #[test]
    fn ask_forget_without_va_remap_reissues_prior_coverage_while_va_remap_revalidates() {
        const TLAS_A: u64 = 0x1C00_0000;
        const BLAS_1: u64 = 0x2C00_0000;

        let (t_a, b_1) = build_tlas_and_blas(BLAS_1);
        let mut read = |a: u64, out: &mut [u8]| {
            for (base, data) in [(TLAS_A, &t_a), (BLAS_1, &b_1)] {
                if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                    out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                    return true;
                }
            }
            false
        };

        let mut r = Reg::default();
        let (_, inv0) = walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (1, 1), &mut read, |_| {});
        assert!(!inv0);

        // 1. Ask-forget WITHOUT VA remap (`(1, 1) -> (1, 2)`) during an in-flight walk:
        //    - `view_made_lookup` while `walking == true` MUST reissue prior valid coverage
        //      (never returning empty!).
        //    - `finish_walk_checked` with `GenChange::AsksForgotten` MUST also reissue prior
        //      valid coverage while scheduling immediate clean revalidation.
        let mut mid_same_gen = None;
        let mut mid_after_forget = None;
        let mut mid_after_remap = None;
        let (finish_tiles, inv_forget) =
            walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (1, 2), &mut read, |reg| {
                assert!(reg.tops[0].walking);
                mid_same_gen = view_made_lookup(reg, TLAS_A, (1, 1));
                mid_after_forget = view_made_lookup(reg, TLAS_A, (1, 2));
                mid_after_remap = view_made_lookup(reg, TLAS_A, (2, 2));
            });
        assert_eq!(mid_same_gen, Some(Vec::new()), "same gen while walking needs no duplicate ask");
        let mid_reissued = mid_after_forget.expect("in-flight lookup must return Some");
        assert!(
            covers_tile(&mid_reissued, TLAS_A) && covers_tile(&mid_reissued, BLAS_1),
            "ask-forget during in-flight walk must reissue prior valid coverage instead of empty: {mid_reissued:x?}"
        );
        assert_eq!(
            mid_after_remap,
            Some(Vec::new()),
            "actual VA remap while walking must NOT reissue stale old-mapping ranges"
        );
        assert!(inv_forget, "mid-walk ask-forget must schedule clean revalidation");
        assert!(
            covers_tile(&finish_tiles, TLAS_A) && covers_tile(&finish_tiles, BLAS_1),
            "finish_walk_checked on ask-forget without VA remap must reissue prior valid coverage: {finish_tiles:x?}"
        );
        assert!(r.tops[0].stale && r.tops[0].dirty_write && !r.tops[0].walking);
        assert_eq!(due(&mut r), vec![TLAS_A]);

        // Clean retry walk completes at (1, 2).
        let (_, inv_retry) = walk_with_mid_hook(&mut r, TLAS_A, (1, 2), (1, 2), &mut read, |_| {});
        assert!(!inv_retry);
        assert!(!r.tops[0].stale && r.tops[0].gen == (1, 2));

        // 2. Ask-forget WITHOUT VA remap on rebind (`!walking`, `(1, 2) -> (1, 3)`):
        //    immediately reissues prior valid coverage AND schedules async revalidation on the
        //    next frame (without sync-walking on duplicate same-frame calls).
        let rebind_tiles = view_made_lookup(&mut r, TLAS_A, (1, 3))
            .expect("ask-forget without VA remap must immediately reissue prior valid coverage");
        assert!(covers_tile(&rebind_tiles, TLAS_A) && covers_tile(&rebind_tiles, BLAS_1));
        assert!(r.tops[0].stale, "ask-forget rebind must schedule async revalidation");
        assert_eq!(
            view_made_lookup(&mut r, TLAS_A, (1, 3)),
            Some(Vec::new()),
            "duplicate same-frame view_made after reissue must not block or duplicate asks"
        );
        assert_eq!(due(&mut r), vec![TLAS_A], "next frame must run scheduled async revalidation");

        // Complete async revalidation at (1, 3).
        let (_, inv_reval) = walk_with_mid_hook(&mut r, TLAS_A, (1, 3), (1, 3), &mut read, |_| {});
        assert!(!inv_reval);
        assert!(!r.tops[0].stale && r.tops[0].gen == (1, 3));

        // 3. Actual VA remap (`map_gen`: 1 -> 2) when NOT walking: MUST NOT reissue stale ranges
        //    from the old mapping; returns `None` to force revalidation before publishing and
        //    invalidates cached referenced BLASes.
        assert_eq!(
            view_made_lookup(&mut r, TLAS_A, (2, 3)),
            None,
            "actual VA remap must force revalidation instead of reissuing stale old-mapping ranges"
        );
        assert!(r.tops[0].stale && r.tops[0].dirty_write);
        assert!(r.bottoms[&BLAS_1].stale, "cached referenced BLAS must be invalidated on VA remap");
    }

    #[test]
    fn zero_root_tlas_recovers_via_coalesced_frame_worker_backoff_without_dirty_notification() {
        const TLAS_VA: u64 = 0x1E00_0000;
        const BLAS_VA: u64 = 0x2E00_0000;
        let (valid_tlas, blas_mem) = build_tlas_and_blas(BLAS_VA);

        struct SharedMem {
            reg: Reg,
            tlas: Vec<u8>,
            blas: Vec<u8>,
        }
        fn run_one_walk(sm: &mut SharedMem, va: u64, lag_us: u64) -> (Vec<(u64, u64)>, Option<TopTelemetry>) {
            let (frame, writes, fresh) = begin_walk_with_fresh(&mut sm.reg, va, 1).expect("begin_walk");
            let tlas_copy = sm.tlas.clone();
            let blas_copy = sm.blas.clone();
            let mut read = |a: u64, out: &mut [u8]| {
                for (base, data) in [(TLAS_VA, &tlas_copy), (BLAS_VA, &blas_copy)] {
                    if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                        out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                        return true;
                    }
                }
                false
            };
            let s = bvh::walk_scene(&mut read, va, &bvh::Limits::default(), &mut |b| !fresh.contains(&b));
            let mut tiles: Vec<(u64, u64)> = s
                .top
                .tiles
                .iter()
                .chain(s.bottoms.iter().flat_map(|b| &b.tiles))
                .copied()
                .collect();
            let top_cpu = cpu_tiles_with(va, &s.top.tiles, &s.top.unreadable_tiles, |a| a);
            let bottoms_cpu: Vec<Vec<u64>> = s
                .bottoms
                .iter()
                .map(|b| cpu_tiles_with(b.base, &b.tiles, &b.unreadable_tiles, |a| a))
                .collect();
            let (_, _, _, tt) = finish_walk_checked(
                &mut sm.reg,
                va,
                frame,
                writes,
                (1, 1),
                GenChange::None,
                lag_us,
                &s,
                top_cpu,
                bottoms_cpu,
                &mut tiles,
                BOTTOMS,
            );
            (tiles, tt)
        }

        let shared = Arc::new(Mutex::new(SharedMem {
            reg: Reg::default(),
            tlas: vec![0u8; TILE as usize],
            blas: blas_mem,
        }));

        // 1. Initial walk on frame 0 sees readable all-zero TLAS header: MUST be transient-incomplete
        //    with backoff scheduled for frame 1 (`first_valid_frame == None`, `dirty_write == false`).
        {
            let mut sm = shared.lock().unwrap();
            let (tiles0, tt0) = run_one_walk(&mut sm, TLAS_VA, 0);
            assert!(covers_tile(&tiles0, TLAS_VA));
            assert!(!covers_tile(&tiles0, BLAS_VA));
            let top = sm.reg.tops.iter().find(|t| t.va == TLAS_VA).unwrap();
            assert!(top.stale && !top.dirty_write, "all-zero header must arm timed retry without dirty_write");
            assert_eq!(top.retry_shift, 1);
            assert_eq!(top.next_retry_frame, 1);
            assert_eq!(top.first_valid_frame, None);
            let tt0 = tt0.expect("telemetry emitted");
            assert!(!tt0.just_became_valid);
            assert_eq!(tt0.attempts, 1);
            assert!(format_top_telemetry_line(&tt0).contains("first_valid_frame=none"));
        }

        // 2. Drive timed backoff retries through `FrameWorker` with NO dirty notification.
        let worker = Arc::new(FrameWorker::new());
        let (done_tx, done_rx) = mpsc::channel::<(u64, Vec<(u64, u64)>, Option<TopTelemetry>)>();
        let w_bg = worker.clone();
        let s_bg = shared.clone();
        let handle = std::thread::spawn(move || {
            while let Some((target_frame, lag_us)) = w_bg.take_pending_blocking() {
                let mut sm = s_bg.lock().unwrap();
                let due_vas = due_at(&mut sm.reg, target_frame, (1, 1));
                let mut asked = Vec::new();
                let mut last_tt = None;
                for va in due_vas {
                    let (t, tt) = run_one_walk(&mut sm, va, lag_us);
                    asked.extend(t);
                    last_tt = tt;
                }
                done_tx.send((target_frame, asked, last_tt)).unwrap();
            }
        });

        // Frame 1: still all-zero -> retries once and backs off (`retry_shift == 2`, `next_retry_frame == 3`).
        worker.notify_frame(1);
        let (f1, asked1, _) = done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(f1, 1);
        assert!(!covers_tile(&asked1, BLAS_VA));
        {
            let sm = shared.lock().unwrap();
            let top = sm.reg.tops.iter().find(|t| t.va == TLAS_VA).unwrap();
            assert!(top.stale && !top.dirty_write);
            assert_eq!(top.retry_shift, 2);
            assert_eq!(top.next_retry_frame, 3);
            assert_eq!(top.attempts, 2);
            assert_eq!(top.first_valid_frame, None);
        }

        // Frame 2: backoff skips walk.
        worker.notify_frame(2);
        let (f2, asked2, tt2) = done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(f2, 2);
        assert!(asked2.is_empty() && tt2.is_none(), "backoff must skip frame 2");

        // Populate valid TLAS+BLAS on the same mapping with NO `mark_written` call!
        shared.lock().unwrap().tlas = valid_tlas;

        // Frame 3 (backoff eligible): worker wakes, discovers valid TLAS + BLAS, publishes both!
        worker.notify_frame(3);
        let (f3, asked3, tt3) = done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(f3, 3);
        assert!(covers_tile(&asked3, TLAS_VA), "TLAS tile must be published");
        assert!(covers_tile(&asked3, BLAS_VA), "BLAS tile must be asked on first valid retry");
        let tt3 = tt3.expect("telemetry on recovery");
        assert!(tt3.just_became_valid);
        assert_eq!(tt3.first_valid_frame, Some(3));
        assert_eq!(tt3.dirty_hits, 0);
        assert_eq!(tt3.attempts, 3);
        assert_eq!(tt3.invalidations, 0);
        assert!(tt3.published_ranges >= 2);
        let line = format_top_telemetry_line(&tt3);
        assert!(line.contains("first_valid_frame=3") && line.contains("dirty_hits=0") && line.contains("gen=(1,1)"));

        {
            let mut sm = shared.lock().unwrap();
            let top = sm.reg.tops.iter().find(|t| t.va == TLAS_VA).unwrap();
            assert!(!top.stale && !top.dirty_write && top.retry_shift == 0);
            assert!(due_at(&mut sm.reg, 4, (1, 1)).is_empty(), "clean top must not retry further");
        }

        worker.shutdown();
        handle.join().unwrap();
    }

    #[test]
    fn due_select_rearms_on_va_remap_and_ask_forget_without_second_view_made() {
        const TLAS_VA: u64 = 0x1F00_0000;
        const BLAS_VA: u64 = 0x2F00_0000;
        let (t_mem, b_mem) = build_tlas_and_blas(BLAS_VA);
        let mut read = |a: u64, out: &mut [u8]| {
            for (base, data) in [(TLAS_VA, &t_mem), (BLAS_VA, &b_mem)] {
                if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                    out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                    return true;
                }
            }
            false
        };

        let mut r = Reg::default();
        let (_, inv0) = walk_with_mid_hook(&mut r, TLAS_VA, (1, 1), (1, 1), &mut read, |_| {});
        assert!(!inv0);
        assert!(!r.tops[0].stale && !r.bottoms[&BLAS_VA].stale);
        assert!(due_with_gen(&mut r, (1, 1)).is_empty(), "same generation needs no re-walk");

        // 1. Ask-forget (`gen.1`: 1 -> 2) WITHOUT calling `view_made`: `due_select` MUST re-arm
        //    the top so the walk reissues both TLAS and cached BLAS ranges cleanly.
        let scheduled_forget = due_with_gen(&mut r, (1, 2));
        assert_eq!(scheduled_forget, vec![TLAS_VA], "ask-forget must re-arm top in due_select");
        assert!(r.tops[0].stale);
        assert!(!r.bottoms[&BLAS_VA].stale, "ask-forget without VA remap keeps cached BLAS valid");

        let (tiles_forget, inv_forget) =
            walk_with_mid_hook(&mut r, TLAS_VA, (1, 2), (1, 2), &mut read, |_| {});
        assert!(!inv_forget);
        assert!(covers_tile(&tiles_forget, TLAS_VA) && covers_tile(&tiles_forget, BLAS_VA));
        assert!(!r.tops[0].stale && r.tops[0].gen == (1, 2));
        assert!(due_with_gen(&mut r, (1, 2)).is_empty());

        // 2. VA remap (`gen.0`: 1 -> 2) WITHOUT calling `view_made`: `due_select` MUST mark
        //    referenced bottoms stale + dirty_write and re-arm top for immediate clean revalidation.
        let scheduled_remap = due_with_gen(&mut r, (2, 2));
        assert_eq!(scheduled_remap, vec![TLAS_VA], "VA remap must re-arm top in due_select");
        assert!(r.tops[0].stale && r.tops[0].dirty_write);
        assert!(r.bottoms[&BLAS_VA].stale && r.bottoms[&BLAS_VA].dirty_write);

        let (tiles_remap, inv_remap) =
            walk_with_mid_hook(&mut r, TLAS_VA, (2, 2), (2, 2), &mut read, |_| {});
        assert!(!inv_remap);
        assert!(covers_tile(&tiles_remap, TLAS_VA) && covers_tile(&tiles_remap, BLAS_VA));
        assert!(!r.tops[0].stale && !r.bottoms[&BLAS_VA].stale && r.tops[0].gen == (2, 2));
        assert!(due_with_gen(&mut r, (2, 2)).is_empty());
    }

    #[test]
    fn sync_walk_defaults_true_and_async_opt_in_env_works() {
        assert!(parse_sync_walk_enabled(None, None), "default must be safe synchronous mode");
        assert!(parse_sync_walk_enabled(Some("1"), None));
        assert!(parse_sync_walk_enabled(Some("true"), Some("1")), "explicit SYNC=true wins");
        assert!(!parse_sync_walk_enabled(Some("0"), None), "UCL_BVH_WALK_SYNC=0 opts into async");
        assert!(!parse_sync_walk_enabled(Some("off"), None));
        assert!(!parse_sync_walk_enabled(None, Some("1")), "UCL_BVH_WALK_ASYNC=1 opts into async");
        assert!(!parse_sync_walk_enabled(None, Some("true")));
        assert!(parse_sync_walk_enabled(None, Some("0")));
    }

    #[test]
    fn permanently_empty_tlas_logs_max_backoff_once_and_resets_on_dirty_or_progress() {
        const TLAS_VA: u64 = 0x3100_0000;
        const BLAS_VA: u64 = 0x3200_0000;
        let (valid_tlas, valid_blas) = build_tlas_and_blas(BLAS_VA);
        let empty_tlas = vec![0u8; TILE as usize];

        let mut r = Reg::default();
        let walk_once = |r: &mut Reg, tlas: &[u8], blas: &[u8]| -> Option<TopTelemetry> {
            let (frame, writes, fresh) = begin_walk_with_fresh(r, TLAS_VA, 1).expect("begin_walk");
            let mut read = |a: u64, out: &mut [u8]| {
                for (base, data) in [(TLAS_VA, tlas), (BLAS_VA, blas)] {
                    if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                        out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                        return true;
                    }
                }
                false
            };
            let s = bvh::walk_scene(&mut read, TLAS_VA, &bvh::Limits::default(), &mut |b| !fresh.contains(&b));
            let mut tiles: Vec<(u64, u64)> =
                s.top.tiles.iter().chain(s.bottoms.iter().flat_map(|b| &b.tiles)).copied().collect();
            let top_cpu = cpu_tiles_with(TLAS_VA, &s.top.tiles, &s.top.unreadable_tiles, |a| a);
            let bottoms_cpu: Vec<Vec<u64>> = s
                .bottoms
                .iter()
                .map(|b| cpu_tiles_with(b.base, &b.tiles, &b.unreadable_tiles, |a| a))
                .collect();
            let (_, _, _, tt) = finish_walk_checked(
                r,
                TLAS_VA,
                frame,
                writes,
                (1, 1),
                GenChange::None,
                0,
                &s,
                top_cpu,
                bottoms_cpu,
                &mut tiles,
                BOTTOMS,
            );
            tt
        };

        // Initial walk at frame 0: retry_shift becomes 1 (below MAX_RETRY_SHIFT).
        let tt0 = walk_once(&mut r, &empty_tlas, &valid_blas).expect("telemetry on attempt 1");
        assert!(!tt0.just_hit_max_backoff);
        assert_eq!(r.tops[0].retry_shift, 1);

        // Drive consecutive empty retries until retry_shift reaches MAX_RETRY_SHIFT (6) and beyond.
        let mut hit_frames: Vec<u64> = Vec::new();
        let mut last_hit_tt: Option<TopTelemetry> = None;
        for f in 1..=200 {
            if due_at(&mut r, f, (1, 1)).contains(&TLAS_VA) {
                let tt = walk_once(&mut r, &empty_tlas, &valid_blas).expect("telemetry");
                if tt.just_hit_max_backoff {
                    hit_frames.push(f);
                    last_hit_tt = Some(tt);
                }
            }
        }
        assert_eq!(hit_frames.len(), 1, "max-backoff warning must fire exactly ONCE while stalled");
        assert_eq!(r.tops[0].retry_shift, MAX_RETRY_SHIFT);
        assert!(r.max_backoff_logged.contains(&TLAS_VA));
        let hit_tt = last_hit_tt.expect("hit telemetry");
        assert_eq!(hit_tt.va, TLAS_VA);
        assert_eq!(hit_tt.nodes, 0);
        assert_eq!(hit_tt.attempts, MAX_RETRY_SHIFT as u64);
        let msg = format_max_backoff_line(&hit_tt, Some("all-zero"));
        assert!(msg.contains("va=0x31000000"));
        assert!(msg.contains(&format!("frame={}", hit_tt.frame)));
        assert!(msg.contains(&format!("attempts={}", hit_tt.attempts)));
        assert!(msg.contains("nodes=0"));
        assert!(msg.contains("cut=all-zero"));

        // Dirty write resets retry_shift to 0 AND clears max_backoff_logged so a fresh stall logs once again.
        mark_written(&mut r, &[TLAS_VA as usize], 4096);
        assert_eq!(r.tops[0].retry_shift, 0);
        assert!(!r.max_backoff_logged.contains(&TLAS_VA));

        let mut hit_after_dirty = 0usize;
        for f in 201..=400 {
            if due_at(&mut r, f, (1, 1)).contains(&TLAS_VA) {
                let tt = walk_once(&mut r, &empty_tlas, &valid_blas).expect("telemetry");
                if tt.just_hit_max_backoff {
                    hit_after_dirty += 1;
                }
            }
        }
        assert_eq!(hit_after_dirty, 1, "after dirty reset, max-backoff must fire once again if stalled");
        assert!(r.max_backoff_logged.contains(&TLAS_VA));

        // Making progress on a subsequent retry clears max_backoff_logged and retry_shift cleanly.
        let next_f = r.tops[0].next_retry_frame;
        assert!(due_at(&mut r, next_f, (1, 1)).contains(&TLAS_VA));
        let tt_ok = walk_once(&mut r, &valid_tlas, &valid_blas).expect("valid telemetry");
        assert!(!tt_ok.just_hit_max_backoff);
        assert!(tt_ok.nodes > 0);
        assert_eq!(r.tops[0].retry_shift, 0);
        assert!(!r.max_backoff_logged.contains(&TLAS_VA));
    }

    #[test]
    fn same_mapping_missed_walk_monotonically_merges_and_publishes_delta_while_va_remap_discards() {
        const TLAS: u64 = 0x3400_0000;
        const TLAS_TILE1: u64 = TLAS + TILE;
        const BLAS_A: u64 = 0x4400_0000;
        const BLAS_A_TILE1: u64 = BLAS_A + TILE;
        const BLAS_B: u64 = 0x4500_0000;

        let (mut blas_a_t0, blas_a_t1, blas_a_root) = build_two_tile_blas();
        // Start BLAS_A with only leaf 0 (1 tile) so walk 1 covers only BLAS_A_0.
        let leaf0_id = ((bvh::HEADER_BYTES + 128) / 8) as u32;
        let leaf1_id = (TILE / 8) as u32;
        put_u32(&mut blas_a_t0, bvh::HEADER_BYTES, &[leaf0_id, bvh::INVALID, bvh::INVALID, bvh::INVALID]);

        let blas_b = bvh::build(&[[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]]], 0);
        let mut blas_b_mem = blas_b.data.clone();
        blas_b_mem.resize(TILE as usize, 0);

        let (mut tlas_t0, tlas_t1) = build_two_tile_tlas((BLAS_A, blas_a_root), (BLAS_B, blas_b.root));
        // Start TLAS with only inst 0 (TLAS_0 -> BLAS_A).
        let inst0_id = ((bvh::HEADER_BYTES + 128) / 8) as u32 | bvh::INSTANCE;
        let inst1_id = (TILE / 8) as u32 | bvh::INSTANCE;
        put_u32(&mut tlas_t0, bvh::HEADER_BYTES, &[inst0_id, bvh::INVALID, bvh::INVALID, bvh::INVALID]);

        let try_region = |a: u64, out: &mut [u8], base: u64, data: &[u8]| {
            if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                true
            } else {
                false
            }
        };

        let mut r = Reg::default();
        // 1. Clean initial walk covers {TLAS_0, BLAS_A_0}.
        {
            let mut read = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS, &tlas_t0) || try_region(a, out, BLAS_A, &blas_a_t0)
            };
            let (tiles1, inv1) = walk_with_mid_hook(&mut r, TLAS, (1, 1), (1, 1), &mut read, |_| {});
            assert!(!inv1);
            assert!(covers_tile(&tiles1, TLAS) && covers_tile(&tiles1, BLAS_A));
        }
        assert_eq!(r.tops[0].tiles, vec![(TLAS, TILE)]);
        assert_eq!(r.tops[0].referenced, vec![BLAS_A]);
        assert_eq!(r.tops[0].published_ranges, 2);

        // 2. TLAS expands to TLAS_1 -> BLAS_B and BLAS_A expands to 2 tiles; a dynamic write hits
        //    BLAS_A mid-walk (`missed == true`, SAME VA mapping `(1, 1)`).
        //    Must monotonically merge all newly discovered readable tiles/BLASes, publish ONLY the
        //    newly added tile delta `{TLAS_1, BLAS_A_1, BLAS_B}`, grow `published_ranges`, and keep
        //    `stale = true` for a later clean pruning walk.
        put_u32(&mut tlas_t0, bvh::HEADER_BYTES, &[inst0_id, inst1_id, bvh::INVALID, bvh::INVALID]);
        put_u32(&mut blas_a_t0, bvh::HEADER_BYTES, &[leaf0_id, leaf1_id, bvh::INVALID, bvh::INVALID]);
        mark_written(&mut r, &[TLAS as usize, BLAS_A as usize], 0x1000);
        {
            let mut read = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS, &tlas_t0)
                    || try_region(a, out, TLAS_TILE1, &tlas_t1)
                    || try_region(a, out, BLAS_A, &blas_a_t0)
                    || try_region(a, out, BLAS_A_TILE1, &blas_a_t1)
                    || try_region(a, out, BLAS_B, &blas_b_mem)
            };
            let (delta, inv2) = walk_with_mid_hook(&mut r, TLAS, (1, 1), (1, 1), &mut read, |reg| {
                mark_written(reg, &[BLAS_A as usize], 0x1000);
            });
            assert!(inv2, "overlapping write to BLAS_A must still report invalidated");
            assert!(
                covers_tile(&delta, TLAS_TILE1)
                    && covers_tile(&delta, BLAS_A_TILE1)
                    && covers_tile(&delta, BLAS_B),
                "same-mapping missed walk must publish all newly discovered tiles: {delta:x?}"
            );
            assert!(
                !covers_tile(&delta, TLAS) && !covers_tile(&delta, BLAS_A),
                "same-mapping missed walk must publish ONLY the newly added tile delta: {delta:x?}"
            );
        }
        assert_eq!(r.tops[0].tiles, vec![(TLAS, 2 * TILE)]);
        assert_eq!(r.tops[0].referenced, vec![BLAS_A, BLAS_B]);
        assert_eq!(r.bottoms[&BLAS_A].tiles, vec![(BLAS_A, 2 * TILE)]);
        assert_eq!(r.bottoms[&BLAS_B].tiles, vec![(BLAS_B, TILE)]);
        assert_eq!(r.tops[0].published_ranges, 3, "published_ranges must reflect full coalesced union");
        assert!(r.tops[0].stale && r.tops[0].dirty_write, "top must stay stale until clean walk");

        // 3. Once writes quiet down and TLAS drops inst 1, a clean replacement walk prunes obsolete
        //    TLAS_1 and BLAS_B and clears stale.
        put_u32(&mut tlas_t0, bvh::HEADER_BYTES, &[inst0_id, bvh::INVALID, bvh::INVALID, bvh::INVALID]);
        {
            let mut read = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS, &tlas_t0)
                    || try_region(a, out, BLAS_A, &blas_a_t0)
                    || try_region(a, out, BLAS_A_TILE1, &blas_a_t1)
            };
            let (_, inv3) = walk_with_mid_hook(&mut r, TLAS, (1, 1), (1, 1), &mut read, |_| {});
            assert!(!inv3);
        }
        assert_eq!(r.tops[0].tiles, vec![(TLAS, TILE)]);
        assert_eq!(r.tops[0].referenced, vec![BLAS_A]);
        assert!(!r.tops[0].stale && !r.tops[0].dirty_write);

        // 4. After a VA remap (`!same_top_mapping` with mid-walk write, or `GenChange::VaRemap`),
        //    discard MUST remain strict (empty asks, no merge of old/new ranges).
        put_u32(&mut tlas_t0, bvh::HEADER_BYTES, &[inst0_id, inst1_id, bvh::INVALID, bvh::INVALID]);
        {
            let mut read = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS, &tlas_t0)
                    || try_region(a, out, TLAS_TILE1, &tlas_t1)
                    || try_region(a, out, BLAS_A, &blas_a_t0)
                    || try_region(a, out, BLAS_A_TILE1, &blas_a_t1)
                    || try_region(a, out, BLAS_B, &blas_b_mem)
            };
            let (tiles_remap_mid, inv_remap_mid) =
                walk_with_mid_hook(&mut r, TLAS, (1, 1), (2, 1), &mut read, |_| {});
            assert!(inv_remap_mid && tiles_remap_mid.is_empty(), "GenChange::VaRemap must discard");

            let (tiles_remap_miss, inv_remap_miss) =
                walk_with_mid_hook(&mut r, TLAS, (2, 1), (2, 1), &mut read, |reg| {
                    mark_written(reg, &[TLAS as usize], 0x1000);
                });
            assert!(
                inv_remap_miss && tiles_remap_miss.is_empty(),
                "missed walk on !same_top_mapping must strictly discard"
            );
            assert_eq!(r.tops[0].tiles, vec![(TLAS, TILE)], "must not merge across VA remap");
            assert_eq!(r.tops[0].referenced, vec![BLAS_A], "must not merge refs across VA remap");
        }
    }

    #[test]
    fn unrelated_process_writes_do_not_overflow_in_flight_tiles_during_warm_walk() {
        const TLAS_A: u64 = 0x3600_0000;
        const BLAS_1: u64 = 0x4600_0000;
        const BLAS_1_TILE1: u64 = BLAS_1 + TILE;
        const UNRELATED_BASE: usize = 0x2_0000_0000;

        let (mut blas_t0, blas_t1, blas_root) = build_two_tile_blas();
        let leaf0_id = ((bvh::HEADER_BYTES + 128) / 8) as u32;
        let leaf1_id = (TILE / 8) as u32;
        put_u32(&mut blas_t0, bvh::HEADER_BYTES, &[leaf0_id, bvh::INVALID, bvh::INVALID, bvh::INVALID]);

        let inst = bvh::Instance {
            transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            id: 1,
            mask: 0xFF,
            contribution: 0,
            flags: 0,
            blas_address: BLAS_1,
            blas_root,
            blas_bounds: ([-1.0; 3], [1.0; 3]),
        };
        let mut tlas_mem = bvh::build_top(&[inst]).data;
        tlas_mem.resize(TILE as usize, 0);

        let try_region = |a: u64, out: &mut [u8], base: u64, data: &[u8]| {
            if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                true
            } else {
                false
            }
        };

        let mut r = Reg::default();
        // 1. Initial walk establishes warm coverage for TLAS_A -> BLAS_1.
        {
            let mut read = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS_A, &tlas_mem) || try_region(a, out, BLAS_1, &blas_t0)
            };
            let (_, inv0) = walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (1, 1), &mut read, |_| {});
            assert!(!inv0);
        }

        // 2. Flood > IN_FLIGHT_TILES_CAP unrelated non-BVH CPU writes during a warm walk:
        //    must NOT populate `in_flight_tiles`, must NOT trip `in_flight_overflow_seq`, and
        //    must NOT invalidate the walk.
        let unrelated_dirty: Vec<usize> = (0..(IN_FLIGHT_TILES_CAP + 2048))
            .map(|i| UNRELATED_BASE + i * (TILE as usize))
            .collect();
        let mut mid_len = usize::MAX;
        let mut mid_overflow = u64::MAX;
        {
            let mut read = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS_A, &tlas_mem) || try_region(a, out, BLAS_1, &blas_t0)
            };
            let (_, inv1) = walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (1, 1), &mut read, |reg| {
                mark_written(reg, &unrelated_dirty, 0x1000);
                mid_len = reg.in_flight_tiles.len();
                mid_overflow = reg.in_flight_overflow_seq;
            });
            assert!(!inv1, "unrelated writes outside BVH spans must NOT invalidate warm walk");
        }
        assert_eq!(mid_len, 0, "unrelated non-BVH writes must be filtered out of in_flight_tiles");
        assert_eq!(mid_overflow, 0, "unrelated writes must never trip in_flight_overflow_seq");
        assert!(!r.tops[0].stale);

        // 3. An unwatched tile adjacent to BLAS_1 (`BLAS_1 + TILE`, within BVH_SPAN_PAD_TILES)
        //    STILL enters `in_flight_tiles`, invalidates the walk, and monotonically publishes its
        //    new tile delta.
        put_u32(&mut blas_t0, bvh::HEADER_BYTES, &[leaf0_id, leaf1_id, bvh::INVALID, bvh::INVALID]);
        mark_written(&mut r, &[BLAS_1 as usize], 0x1000);
        let mut tracked_adj = false;
        {
            let mut read = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS_A, &tlas_mem)
                    || try_region(a, out, BLAS_1, &blas_t0)
                    || try_region(a, out, BLAS_1_TILE1, &blas_t1)
            };
            let (delta, inv2) = walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (1, 1), &mut read, |reg| {
                mark_written(reg, &[BLAS_1_TILE1 as usize], 0x1000);
                tracked_adj = reg.in_flight_tiles.contains_key(&(BLAS_1_TILE1 / TILE));
            });
            assert!(tracked_adj, "adjacent unwatched BVH growth tile must still be tracked in_flight");
            assert!(inv2, "write to newly discovered adjacent BLAS tile must invalidate");
            assert_eq!(delta, vec![(BLAS_1_TILE1, TILE)]);
        }
    }

    #[test]
    fn warm_walk_newly_discovered_far_blas_write_mid_walk_stays_stale_and_rewalks() {
        const TLAS_A: u64 = 0x3800_0000;
        const BLAS_OLD: u64 = 0x4800_0000;
        const BLAS_FAR: u64 = 0x3_0000_0000; // >10 GiB away, far outside old `bvh_tile_spans`
        const BLAS_FAR_TILE1: u64 = BLAS_FAR + TILE;
        const BLAS_FAR2: u64 = 0x4_0000_0000;

        let blas_old = bvh::build(&[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], 0);
        let mut blas_old_mem = blas_old.data.clone();
        blas_old_mem.resize(TILE as usize, 0);

        let (mut blas_far_t0, blas_far_t1, blas_far_root) = build_two_tile_blas();
        let leaf0_id = ((bvh::HEADER_BYTES + 128) / 8) as u32;
        let leaf1_id = (TILE / 8) as u32;
        // Start BLAS_FAR with 1 tile (leaf0 only); mid-walk CPU write will expand it to leaf1 (tile 1).
        put_u32(
            &mut blas_far_t0,
            bvh::HEADER_BYTES,
            &[leaf0_id, bvh::INVALID, bvh::INVALID, bvh::INVALID],
        );

        let blas_far2 = bvh::build(&[[[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]]], 0);
        let mut blas_far2_mem = blas_far2.data.clone();
        blas_far2_mem.resize(TILE as usize, 0);

        let mut tlas_mem =
            build_tlas_two_blases((BLAS_OLD, blas_old.root), (BLAS_FAR, blas_far_root));
        let inst0_id = ((bvh::HEADER_BYTES + 128) / 8) as u32 | bvh::INSTANCE;
        let inst1_id = ((bvh::HEADER_BYTES + 256) / 8) as u32 | bvh::INSTANCE;
        let inst2_off = bvh::HEADER_BYTES + 384;
        let inst2_id = (inst2_off / 8) as u32 | bvh::INSTANCE;
        put_u32(&mut tlas_mem, inst2_off + 56, &[blas_far2.root, (BLAS_FAR2 >> 8) as u32]);
        // Start TLAS referencing ONLY BLAS_OLD.
        put_u32(
            &mut tlas_mem,
            bvh::HEADER_BYTES,
            &[inst0_id, bvh::INVALID, bvh::INVALID, bvh::INVALID],
        );

        let try_region = |a: u64, out: &mut [u8], base: u64, data: &[u8]| {
            if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                true
            } else {
                false
            }
        };

        let mut r = Reg::default();
        // 1. Initial walk establishes warm coverage for TLAS_A -> BLAS_OLD.
        {
            let mut read = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS_A, &tlas_mem) || try_region(a, out, BLAS_OLD, &blas_old_mem)
            };
            let (_, inv0) = walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (1, 1), &mut read, |_| {});
            assert!(!inv0);
        }
        assert!(!r.tops[0].stale);
        assert_eq!(r.tops[0].referenced, vec![BLAS_OLD]);
        assert!(!r.bottoms.contains_key(&BLAS_FAR));

        // 2. Warm walk discovers brand-new BLAS_FAR far outside all old `bvh_tile_spans`;
        //    a CPU write hits BLAS_FAR after worker read and before publish (unchanged VA mapping).
        put_u32(
            &mut tlas_mem,
            bvh::HEADER_BYTES,
            &[inst0_id, inst1_id, bvh::INVALID, bvh::INVALID],
        );
        mark_written(&mut r, &[TLAS_A as usize], 0x1000);
        let mut far_outside_spans = false;
        let mut mid_in_flight_len = usize::MAX;
        let mut mid_overflow = u64::MAX;
        {
            let mut read = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS_A, &tlas_mem)
                    || try_region(a, out, BLAS_OLD, &blas_old_mem)
                    || try_region(a, out, BLAS_FAR, &blas_far_t0)
            };
            let (delta2, inv2) =
                walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (1, 1), &mut read, |reg| {
                    far_outside_spans = !reg.watch.contains_key(&(BLAS_FAR / TILE))
                        && !overlaps_tile_spans(&reg.bvh_tile_spans, BLAS_FAR / TILE);
                    mark_written(reg, &[BLAS_FAR as usize], 0x1000);
                    mid_in_flight_len = reg.in_flight_tiles.len();
                    mid_overflow = reg.in_flight_overflow_seq;
                });
            assert!(far_outside_spans, "BLAS_FAR must lie outside prior bvh_tile_spans");
            assert_eq!(mid_in_flight_len, 0, "out-of-span write must not populate in_flight_tiles");
            assert_eq!(mid_overflow, 0, "out-of-span write must not trip in_flight_overflow_seq");
            // (a) Newly discovered BLAS_FAR tile 0 IS published immediately.
            assert!(
                covers_tile(&delta2, BLAS_FAR),
                "newly discovered BLAS_FAR tile must be published immediately: {delta2:x?}"
            );
            assert!(
                !covers_tile(&delta2, TLAS_A) && !covers_tile(&delta2, BLAS_OLD),
                "must publish only newly added delta: {delta2:x?}"
            );
            // (b) `stale` remains true (NOT marked fresh) so a follow-up rewalk captures the write.
            assert!(inv2, "mid-walk write to newly discovered far BLAS must invalidate");
        }
        assert!(
            r.bottoms[&BLAS_FAR].stale && r.bottoms[&BLAS_FAR].dirty_write,
            "newly discovered far BLAS must stay stale after mid-walk write"
        );
        assert!(
            r.tops[0].stale && r.tops[0].dirty_write,
            "top referencing newly discovered far BLAS must stay stale"
        );
        assert!(
            r.watch.contains_key(&(BLAS_FAR / TILE)),
            "newly discovered far BLAS must now be registered in watch"
        );
        assert_eq!(due(&mut r), vec![TLAS_A], "rewalk must be scheduled immediately");

        // 3. Apply the CPU mutation that expanded BLAS_FAR to tile 1, then run the rewalk:
        //    BLAS_FAR is now covered by `bvh_tile_spans`, the rewalk captures both tiles, and
        //    `stale` clears cleanly.
        put_u32(
            &mut blas_far_t0,
            bvh::HEADER_BYTES,
            &[leaf0_id, leaf1_id, bvh::INVALID, bvh::INVALID],
        );
        let mut far_now_in_spans = false;
        {
            let mut read = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS_A, &tlas_mem)
                    || try_region(a, out, BLAS_OLD, &blas_old_mem)
                    || try_region(a, out, BLAS_FAR, &blas_far_t0)
                    || try_region(a, out, BLAS_FAR_TILE1, &blas_far_t1)
            };
            let (tiles3, inv3) =
                walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (1, 1), &mut read, |reg| {
                    far_now_in_spans = overlaps_tile_spans(&reg.bvh_tile_spans, BLAS_FAR / TILE);
                });
            assert!(far_now_in_spans, "rewalk must now cover BLAS_FAR in bvh_tile_spans");
            assert!(!inv3, "clean rewalk must succeed without invalidation");
            assert!(
                covers_tile(&tiles3, BLAS_FAR) && covers_tile(&tiles3, BLAS_FAR_TILE1),
                "rewalk must publish updated 2-tile BLAS_FAR coverage: {tiles3:x?}"
            );
        }
        assert_eq!(r.bottoms[&BLAS_FAR].tiles, vec![(BLAS_FAR, 2 * TILE)]);
        assert_eq!(r.bottoms[&BLAS_FAR].nodes, 3);
        assert!(!r.bottoms[&BLAS_FAR].stale && !r.bottoms[&BLAS_FAR].dirty_write);
        assert!(!r.tops[0].stale && !r.tops[0].dirty_write);
        assert!(due(&mut r).is_empty(), "clean top needs no further rewalk");

        // 4. Discovering another far BLAS (`BLAS_FAR2`) with ZERO mid-walk writes commits fresh
        //    immediately on the first walk (no unnecessary rewalk).
        put_u32(
            &mut tlas_mem,
            bvh::HEADER_BYTES,
            &[inst0_id, inst1_id, inst2_id, bvh::INVALID],
        );
        mark_written(&mut r, &[TLAS_A as usize], 0x1000);
        {
            let mut read = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS_A, &tlas_mem)
                    || try_region(a, out, BLAS_OLD, &blas_old_mem)
                    || try_region(a, out, BLAS_FAR, &blas_far_t0)
                    || try_region(a, out, BLAS_FAR_TILE1, &blas_far_t1)
                    || try_region(a, out, BLAS_FAR2, &blas_far2_mem)
            };
            let (tiles4, inv4) = walk_with_mid_hook(&mut r, TLAS_A, (1, 1), (1, 1), &mut read, |_| {});
            assert!(!inv4, "far BLAS discovered with zero mid-walk writes must commit clean");
            assert!(covers_tile(&tiles4, BLAS_FAR2));
        }
        assert!(!r.bottoms[&BLAS_FAR2].stale && !r.bottoms[&BLAS_FAR2].dirty_write);
        assert!(!r.tops[0].stale && !r.tops[0].dirty_write);
    }

    #[test]
    fn due_at_retry_does_not_drift_frame_ahead_of_target_frame() {
        const TLAS_DIRTY: u64 = 0x5100_0000;
        const TLAS_BACKOFF: u64 = 0x5200_0000;

        let mut r = Reg { frame: 9, ..Default::default() };
        r.tops.push(Top {
            va: TLAS_DIRTY,
            tiles: Vec::new(),
            cpu: Vec::new(),
            referenced: Vec::new(),
            nodes: 1,
            stale: true,
            dirty_write: true,
            retry_shift: 0,
            next_retry_frame: 0,
            walking: false,
            frame: 9,
            gen: (1, 1),
            first_valid_frame: Some(1),
            dirty_hits: 1,
            attempts: 1,
            invalidations: 1,
            published_ranges: 1,
            last_lag_us: 0,
        });
        r.tops.push(Top {
            va: TLAS_BACKOFF,
            tiles: Vec::new(),
            cpu: Vec::new(),
            referenced: Vec::new(),
            nodes: 0,
            stale: true,
            dirty_write: false,
            retry_shift: 2,
            next_retry_frame: 12,
            walking: false,
            frame: 8,
            gen: (1, 1),
            first_valid_frame: None,
            dirty_hits: 0,
            attempts: 2,
            invalidations: 0,
            published_ranges: 0,
            last_lag_us: 0,
        });

        // Normal PresentX frame 10 advances `r.frame` to 10 and selects only the dirty top.
        assert_eq!(due_at_with_retry(&mut r, 10, (1, 1), false), vec![TLAS_DIRTY]);
        assert_eq!(r.frame, 10);

        // Repeated immediate retries (`is_retry = true`) at target_frame 10 MUST NOT drift
        // `r.frame` past 10 or wake the backoff top scheduled for frame 12.
        for _ in 0..5 {
            assert_eq!(due_at_with_retry(&mut r, 10, (1, 1), true), vec![TLAS_DIRTY]);
            assert_eq!(r.frame, 10, "immediate retry must not inflate Reg::frame");
        }

        // Advancing cleanly to frame 11 still respects frame-12 backoff; frame 12 wakes both.
        r.tops[0].stale = false;
        r.tops[0].dirty_write = false;
        assert!(due_at_with_retry(&mut r, 11, (1, 1), false).is_empty());
        assert_eq!(r.frame, 11);
        assert_eq!(due_at_with_retry(&mut r, 12, (1, 1), false), vec![TLAS_BACKOFF]);
        assert_eq!(r.frame, 12);
    }

    #[test]
    fn reloc_base_selection_and_tuple_parity_key_match_across_coherent_and_view_windows() {
        const UMA_BASE: u64 = 0x10_0000_0000;
        const UMA_LEN: u64 = 0x10_0000_0000; // 16 windows
        const VIEW_BASE: u64 = 0x14_0000_0000;
        const VIEW_LEN: u64 = 0x6_0000_0000; // 6 view windows

        // Window 3 committed coherent TLASes resolve to UMA_BASE (distinct non-zero tlas_rel).
        let tlas_w3_a = 0x13_5c2a_8600u64;
        let tlas_w3_b = 0x13_5c59_5600u64;
        let rb_a = resolve_reloc_base(tlas_w3_a, (VIEW_BASE, VIEW_LEN), Some((UMA_BASE, UMA_LEN)));
        let rb_b = resolve_reloc_base(tlas_w3_b, (VIEW_BASE, VIEW_LEN), Some((UMA_BASE, UMA_LEN)));
        assert_eq!(rb_a, UMA_BASE);
        assert_eq!(rb_b, UMA_BASE);
        assert_eq!(tlas_w3_a.wrapping_sub(rb_a), 0x3_5c2a_8600);
        assert_eq!(tlas_w3_b.wrapping_sub(rb_b), 0x3_5c59_5600);

        // GPU view window TLAS resolves to VIEW_BASE.
        let tlas_view = 0x14_0123_0000u64;
        assert_eq!(
            resolve_reloc_base(tlas_view, (VIEW_BASE, VIEW_LEN), Some((UMA_BASE, UMA_LEN))),
            VIEW_BASE
        );

        // Address outside both UMA and view spans falls back to `va`.
        let outside = 0x7_0000_1000u64;
        assert_eq!(
            resolve_reloc_base(outside, (VIEW_BASE, VIEW_LEN), Some((UMA_BASE, UMA_LEN))),
            outside
        );

        // Multi-part parity output (> PARITY_LOG_BLASES_PER_LINE) includes `reloc_base=` on ALL
        // continuation lines `part=2/K..K/K` and `pre_sup=` on `part=1/K`.
        const BLAS_N: usize = PARITY_LOG_BLASES_PER_LINE + 5;
        let mut r = Reg::default();
        let mut refs = Vec::with_capacity(BLAS_N);
        for i in 0..BLAS_N {
            let blas_va = VIEW_BASE + (i as u64) * TILE;
            refs.push(blas_va);
            r.bottom_map_gen.insert(blas_va, 1);
            r.bottoms.insert(
                blas_va,
                Bottom {
                    tiles: vec![(blas_va, TILE)],
                    cpu: vec![blas_va / TILE],
                    nodes: 2,
                    stale: false,
                    dirty_write: false,
                },
            );
        }
        r.tops.push(Top {
            va: tlas_w3_a,
            tiles: vec![(tlas_w3_a, TILE)],
            cpu: vec![tlas_w3_a / TILE],
            referenced: refs,
            nodes: 10 + 2 * BLAS_N as u64,
            stale: false,
            dirty_write: false,
            retry_shift: 0,
            next_retry_frame: 0,
            walking: false,
            frame: 50,
            gen: (1, 1),
            first_valid_frame: Some(1),
            dirty_hits: 0,
            attempts: 3,
            invalidations: 0,
            published_ranges: BLAS_N + 1,
            last_lag_us: 0,
        });
        let snap = capture_canonical_parity(
            &r,
            tlas_w3_a,
            WalkMode::Async,
            50,
            50,
            9,
            (1, 1),
            rb_a,
            &HashSet::new(),
            false,
        )
        .expect("parity snapshot");
        assert_eq!(snap.reloc_base, UMA_BASE);
        assert_eq!(snap.tlas_rel, 0x3_5c2a_8600);
        // BLASes in Window 4 relative to UMA_BASE do not wrap negative.
        assert_eq!(snap.blases[0].rel_va, VIEW_BASE - UMA_BASE);

        let lines = format_parity_log_lines(&snap);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("reloc_base=0x1000000000"));
        assert!(lines[0].contains("pre_sup=(v=0,i=0,tb=0,t=0,b=0,d=0,a=0,sup=0)"));
        assert!(
            lines[1].contains("tlas_rel=0x35c2a8600 reloc_base=0x1000000000"),
            "continuation line must carry reloc_base for lossless chunk joining: {}",
            lines[1]
        );

        // `(reloc_base, tlas_rel)` tuple keying tracks distinct relocation bases independently.
        let mut last: HashMap<(u64, u64), ParityEmitState> = HashMap::new();
        assert!(should_emit_parity_log(&mut last, (UMA_BASE, 0x1000), 10, 0xDEAD, true, "none"));
        assert!(!should_emit_parity_log(&mut last, (UMA_BASE, 0x1000), 11, 0xDEAD, true, "none"));
        assert!(
            should_emit_parity_log(&mut last, (VIEW_BASE, 0x1000), 11, 0xDEAD, true, "none"),
            "different reloc_base with same tlas_rel must emit independently"
        );
    }

    #[test]
    fn pre_suppression_top_walk_counters_track_every_outcome_predicate_and_summary() {
        const TLAS: u64 = 0x5400_0000;
        const BLAS: u64 = 0x6400_0000;
        let (valid_tlas, valid_blas) = build_tlas_and_blas(BLAS);
        let empty_tlas = vec![0u8; TILE as usize];

        let mut r = Reg::default();

        // 1. All-zero header -> `top_stale`, `stale_top_zero_hdr`, `cut_bad_node_id`.
        {
            let mut read_zero = |a: u64, out: &mut [u8]| {
                if a >= TLAS && a + out.len() as u64 <= TLAS + TILE {
                    out.copy_from_slice(&empty_tlas[(a - TLAS) as usize..][..out.len()]);
                    true
                } else {
                    false
                }
            };
            let (_, inv1) = walk_with_mid_hook(&mut r, TLAS, (1, 1), (1, 1), &mut read_zero, |_| {});
            assert!(!inv1);
        }

        let mut read_valid = |a: u64, out: &mut [u8]| {
            for (base, data) in [(TLAS, &valid_tlas), (BLAS, &valid_blas)] {
                if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                    out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                    return true;
                }
            }
            false
        };

        // 2. Clean valid walk -> `valid`.
        let (_, inv2) = walk_with_mid_hook(&mut r, TLAS, (1, 1), (1, 1), &mut read_valid, |_| {});
        assert!(!inv2);

        // 3. Mid-walk write to TLAS -> `invalidated`, `inv_top_dirty`, `inv_top_in_flight`, `inv_top_tile_write`.
        let (_, inv3) = walk_with_mid_hook(&mut r, TLAS, (1, 1), (1, 1), &mut read_valid, |reg| {
            mark_written(reg, &[TLAS as usize], 0x1000);
        });
        assert!(inv3);

        // 4. Mid-walk VA remap -> `invalidated`, `inv_va_remap`.
        let (_, inv4) = walk_with_mid_hook(&mut r, TLAS, (1, 1), (2, 1), &mut read_valid, |_| {});
        assert!(inv4);

        // 5. Mid-walk ask-forget -> `invalidated`, `inv_asks_forgotten`.
        let (_, inv5) = walk_with_mid_hook(&mut r, TLAS, (2, 1), (2, 2), &mut read_valid, |_| {});
        assert!(inv5);

        // 6. Aborted walk -> `aborted`.
        assert!(begin_walk(&mut r, TLAS).is_some());
        abort_walk(&mut r, TLAS);

        let top = r.tops.iter().find(|t| t.va == TLAS).unwrap();
        let c = r.top_counters[&TLAS];
        assert_eq!(top.attempts, 6);
        assert_eq!(c.outcome_sum(), top.attempts, "pre-suppression outcomes must sum to attempts");
        assert_eq!(c.top_stale, 1);
        assert_eq!(c.stale_top_zero_hdr, 1);
        assert_eq!(c.cut_bad_node_id, 1);
        assert_eq!(c.valid, 1);
        assert_eq!(c.invalidated, 3);
        assert_eq!(c.inv_top_dirty, 1);
        assert_eq!(c.inv_top_in_flight, 1);
        assert_eq!(c.inv_top_tile_write, 1);
        assert_eq!(c.inv_va_remap, 1);
        assert_eq!(c.inv_asks_forgotten, 1);
        assert_eq!(c.aborted, 1);
        assert!(c.cache_misses > 0);

        let lines = format_summary_lines(&r, 42, 2 << 20);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("tops=1") && lines[0].contains("attempts=6") && lines[0].contains("present=42"));
        assert!(lines[1].contains("va=0x54000000"));
        assert!(lines[1].contains("outcomes(valid=1 inv=3 top_blas=0 top=1 blas=0 dirty=0 abort=1)"));
        assert!(lines[1].contains("inv_pred(remap=1 forget=1 ovf=0 t_dirty=1 t_if=1 t_tw=1"));
        assert!(lines[1].contains("stale_cause(zero_hdr=1"));
        assert!(lines[1].contains("cuts(hdr_unr=0 node_unr=0 bad_id=1"));
    }

    #[test]
    fn per_blas_backoff_skips_unchanged_unreadable_blases_settles_valid_and_rearms_on_write() {
        const TLAS: u64 = 0x5800_0000;
        const BLAS_GOOD: u64 = 0x6800_0000;
        const BLAS_BAD: u64 = 0x6900_0000;
        const BLAS_BAD_TILE1: u64 = BLAS_BAD + TILE;

        let blas_good = bvh::build(&[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], 0);
        let mut blas_good_mem = blas_good.data.clone();
        blas_good_mem.resize(TILE as usize, 0);
        let (blas_bad_t0, blas_bad_t1, blas_bad_root) = build_two_tile_blas();
        let tlas_mem = build_tlas_two_blases((BLAS_GOOD, blas_good.root), (BLAS_BAD, blas_bad_root));

        let try_region = |a: u64, out: &mut [u8], base: u64, data: &[u8]| {
            if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                true
            } else {
                false
            }
        };

        let mut r = Reg::default();
        let run_walk = |r: &mut Reg, bad_tile1_mapped: bool| -> (Vec<u64>, Vec<(u64, u64)>) {
            let (frame, writes, fresh) = begin_walk_with_fresh(r, TLAS, 1).expect("begin_walk_with_fresh");
            let mut read = |a: u64, out: &mut [u8]| {
                try_region(a, out, TLAS, &tlas_mem)
                    || try_region(a, out, BLAS_GOOD, &blas_good_mem)
                    || try_region(a, out, BLAS_BAD, &blas_bad_t0)
                    || (bad_tile1_mapped && try_region(a, out, BLAS_BAD_TILE1, &blas_bad_t1))
            };
            let s = bvh::walk_scene(&mut read, TLAS, &bvh::Limits::default(), &mut |b| !fresh.contains(&b));
            let walked: Vec<u64> = s.bottoms.iter().map(|b| b.base).collect();
            let mut tiles: Vec<(u64, u64)> =
                s.top.tiles.iter().chain(s.bottoms.iter().flat_map(|b| &b.tiles)).copied().collect();
            let top_cpu = cpu_tiles_with(TLAS, &s.top.tiles, &s.top.unreadable_tiles, |a| a);
            let bottoms_cpu: Vec<Vec<u64>> = s
                .bottoms
                .iter()
                .map(|b| cpu_tiles_with(b.base, &b.tiles, &b.unreadable_tiles, |a| a))
                .collect();
            let (_, _, inv, _) = finish_walk_checked(
                r,
                TLAS,
                frame,
                writes,
                (1, 1),
                GenChange::None,
                0,
                &s,
                top_cpu,
                bottoms_cpu,
                &mut tiles,
                BOTTOMS,
            );
            assert!(!inv);
            (walked, tiles)
        };

        // Frame 0: cold walk visits BOTH BLASes; BLAS_BAD backs off to frame 1.
        let (walked0, _) = run_walk(&mut r, false);
        assert_eq!(walked0, vec![BLAS_GOOD, BLAS_BAD]);
        assert!(!r.bottoms[&BLAS_GOOD].stale);
        assert!(r.bottoms[&BLAS_BAD].stale);
        assert_eq!(
            r.bottom_backoff[&BLAS_BAD],
            BottomBackoff { retry_shift: 1, next_retry_frame: 1, settled_incomplete: false }
        );
        assert!(r.tops[0].stale && r.tops[0].next_retry_frame == 1);

        // Frame 1: BLAS_BAD is due -> re-walked alone -> zero progress -> next_retry_frame = 3.
        assert_eq!(due_at(&mut r, 1, (1, 1)), vec![TLAS]);
        let (walked1, _) = run_walk(&mut r, false);
        assert_eq!(walked1, vec![BLAS_BAD]);
        assert_eq!(
            r.bottom_backoff[&BLAS_BAD],
            BottomBackoff { retry_shift: 2, next_retry_frame: 3, settled_incomplete: false }
        );

        // Frame 2: TLAS is dirty-written while BLAS_BAD is untouched and in backoff (2 < 3):
        // ONLY the TLAS is walked (ZERO BLASes walked!).
        mark_written(&mut r, &[TLAS as usize], 0x1000);
        assert_eq!(due_at(&mut r, 2, (1, 1)), vec![TLAS]);
        let (walked2, _) = run_walk(&mut r, false);
        assert!(walked2.is_empty(), "unchanged BLAS_BAD in backoff must be skipped on TLAS dirty walk");
        assert_eq!(r.tops[0].next_retry_frame, 3, "top next_retry_frame must align with min BLAS backoff");

        // Frames 3..=100: BLAS_BAD retries strictly on exponential frames [3, 7, 15, 31, 63], then settles.
        let mut bad_walk_frames = Vec::new();
        for f in 3..=100 {
            if due_at(&mut r, f, (1, 1)).contains(&TLAS) {
                let (walked, _) = run_walk(&mut r, false);
                if walked.contains(&BLAS_BAD) {
                    bad_walk_frames.push(f);
                }
            }
        }
        assert_eq!(bad_walk_frames, vec![3, 7, 15, 31, 63]);
        assert!(r.bottom_backoff[&BLAS_BAD].settled_incomplete);
        assert!(!r.tops[0].stale, "settled unreadable BLAS must not keep poisoning Top::stale");
        let parity_settled = capture_canonical_parity(
            &r,
            TLAS,
            WalkMode::Async,
            100,
            100,
            20,
            (1, 1),
            TLAS,
            &HashSet::new(),
            false,
        )
        .expect("settled parity");
        assert!(parity_settled.valid && parity_settled.stale_reason == "none");

        // Dirty TLAS write after BLAS_BAD settled walks ONLY the TLAS and stays valid.
        mark_written(&mut r, &[TLAS as usize], 0x1000);
        assert_eq!(due_at(&mut r, 101, (1, 1)), vec![TLAS]);
        let (walked_settled, _) = run_walk(&mut r, false);
        assert!(walked_settled.is_empty());
        assert!(!r.tops[0].stale);

        // Soundness: if BLAS_BAD's missing watched tile 1 later receives a CPU write and maps in,
        // `mark_written` immediately clears `settled_incomplete` and re-arms BLAS_BAD + Top!
        mark_written(&mut r, &[BLAS_BAD_TILE1 as usize], 0x1000);
        assert!(!r.bottom_backoff.contains_key(&BLAS_BAD));
        assert!(r.bottoms[&BLAS_BAD].stale && r.bottoms[&BLAS_BAD].dirty_write);
        assert!(r.tops[0].stale && r.tops[0].dirty_write);
        assert_eq!(due_at(&mut r, 102, (1, 1)), vec![TLAS]);
        let (walked_recovered, tiles_recovered) = run_walk(&mut r, true);
        assert_eq!(walked_recovered, vec![BLAS_BAD]);
        assert!(covers_tile(&tiles_recovered, BLAS_BAD_TILE1));
        assert_eq!(r.bottoms[&BLAS_BAD].tiles, vec![(BLAS_BAD, 2 * TILE)]);
        assert!(!r.bottoms[&BLAS_BAD].stale && !r.bottoms[&BLAS_BAD].dirty_write);
        assert!(!r.tops[0].stale);
    }

    #[test]
    fn negative_h56_preceding_parent_tile_propagates_through_bvh_want_watch_and_parity() {
        const UMA_BASE: u64 = 0x10_0000_0000;
        const TLAS: u64 = 0x13_5c00_0000;
        const PREV_TILE: u64 = 0x14_042a_0000;
        const BLAS_TILE: u64 = PREV_TILE + TILE;
        const BLAS_VA: u64 = BLAS_TILE + 0x100;

        let blas_root = (bvh::HEADER_BYTES / 8) as u32 | bvh::BOX32;
        let tri_off = bvh::HEADER_BYTES + 128;
        let tri_id = (tri_off / 8) as u32;
        let mut blas_mem = vec![0u8; TILE as usize];
        put_u32(&mut blas_mem, bvh::ROOT_AT, &[blas_root]);
        // Negative signed i32 h56 (-27,584 B) places parent pointers in PREV_TILE.
        put_u32(&mut blas_mem, 52, &[0x100, 0xFFFF_9440]);
        put_u32(&mut blas_mem, bvh::HEADER_BYTES, &[tri_id, bvh::INVALID, bvh::INVALID, bvh::INVALID]);
        put_u32(&mut blas_mem, tri_off + 48, &[1, 0, bvh::INVALID, 0x89]);

        let mut tlas_mem = vec![0u8; TILE as usize];
        let top_root = (bvh::HEADER_BYTES / 8) as u32 | bvh::BOX32;
        let inst_off = bvh::HEADER_BYTES + 128;
        let inst_id = (inst_off / 8) as u32 | bvh::INSTANCE;
        put_u32(&mut tlas_mem, bvh::ROOT_AT, &[top_root]);
        put_u32(&mut tlas_mem, bvh::HEADER_BYTES, &[inst_id, bvh::INVALID, bvh::INVALID, bvh::INVALID]);
        put_u32(&mut tlas_mem, inst_off + 56, &[blas_root, (BLAS_VA >> 8) as u32]);

        let mut read = |a: u64, out: &mut [u8]| {
            for (base, data) in [(TLAS, &tlas_mem), (BLAS_VA, &blas_mem)] {
                if a >= base && a + out.len() as u64 <= base + data.len() as u64 {
                    out.copy_from_slice(&data[(a - base) as usize..][..out.len()]);
                    return true;
                }
            }
            false
        };

        let mut r = Reg::default();
        let (tiles, inv) = walk_with_mid_hook(&mut r, TLAS, (1, 1), (1, 1), &mut read, |_| {});
        assert!(!inv);
        assert!(!r.tops[0].stale && !r.bottoms[&BLAS_VA].stale);
        assert!(
            covers_tile(&tiles, PREV_TILE) && covers_tile(&tiles, BLAS_TILE),
            "preceding 64 KiB parent-pointer tile must be asked in GPU tiles: {tiles:x?}"
        );
        assert!(
            r.watch.contains_key(&(PREV_TILE / TILE)),
            "preceding 64 KiB parent-pointer tile must be watched for CPU writes"
        );
        let parity = capture_canonical_parity(
            &r,
            TLAS,
            WalkMode::Async,
            1,
            1,
            1,
            (1, 1),
            UMA_BASE,
            &HashSet::new(),
            false,
        )
        .expect("parity snapshot");
        assert!(parity.valid && parity.stale_reason == "none");
        assert_eq!(parity.blases.len(), 1);
        assert_eq!(parity.blases[0].rel_tiles, vec![(PREV_TILE.wrapping_sub(BLAS_VA), 2 * TILE)]);
    }

    #[test]
    fn unreadable_sibling_4k_page_falls_back_to_partial_without_fault() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            PAGE_NOACCESS, PAGE_READWRITE,
        };

        // Allocate a real 64 KiB tile and mark the second 4 KiB sibling page PAGE_NOACCESS.
        // Reading the tile via `read_title_tile` (`read_own`) must return `Partial` without
        // faulting, walk the valid BVH header + root on page 0 cleanly, and report unreadable
        // cleanly if a child points into the protected sibling page.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), TILE as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!base.is_null(), "VirtualAlloc 64 KiB tile failed");
            let tile_va = base as usize as u64;
            let mem = std::slice::from_raw_parts_mut(base as *mut u8, TILE as usize);
            let root = (bvh::HEADER_BYTES / 8) as u32 | bvh::BOX32;
            let good_inst_off = bvh::HEADER_BYTES + 128;
            let good_inst_id = (good_inst_off / 8) as u32 | bvh::INSTANCE;
            let bad_inst_off = 0x1000usize; // sits on sibling 4 KiB page 1
            let bad_inst_id = (bad_inst_off / 8) as u32 | bvh::INSTANCE;
            put_u32(mem, bvh::ROOT_AT, &[root]);
            put_u32(mem, bvh::HEADER_BYTES, &[good_inst_id, bad_inst_id, bvh::INVALID, bvh::INVALID]);
            // good_inst_off has zero BLAS addr (skipped cleanly); bad_inst_off sits on PAGE_NOACCESS page 1.

            let mut old = 0u32;
            let ok = VirtualProtect((base as usize + 0x1000) as *const std::ffi::c_void, 0x1000, PAGE_NOACCESS, &mut old);
            assert_ne!(ok, 0, "VirtualProtect(PAGE_NOACCESS) failed");

            let mut scratch = vec![0u8; TILE as usize];
            assert_eq!(read_title_tile(tile_va, &mut scratch), bvh::TileRead::Partial);

            let mut read_sub = |a: u64, out: &mut [u8]| read_title(a, out);
            let mut read_tile = |a: u64, out: &mut [u8]| read_title_tile(a, out);
            let scene = bvh::walk_scene_tiled(
                &mut read_tile,
                &mut read_sub,
                tile_va,
                &bvh::Limits::default(),
                &mut |_| true,
            );
            assert_eq!(scene.top.cut, Some("node unreadable"));
            assert_eq!(scene.top.nodes, 2, "root box + readable sibling instance on page 0 must walk cleanly");
            assert!(scene.stats.unreadable_reads >= 1);

            VirtualFree(base, 0, MEM_RELEASE);
        }
    }
}

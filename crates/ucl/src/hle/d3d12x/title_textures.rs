//! Textures a title places in its own memory (CreatePlacedResourceX): on the console the GPU
//! samples that memory, laid out as the console's layout library says (`hle::xg`, checked
//! against the console's own). Here a PC texture holds a detiled copy: uploaded when the
//! texture is created and again before the title's next ExecuteCommandLists once the CPU wrote
//! any of its pages (unified memory and the title's graphics reservations are write-watched,
//! `gpu::uma`, `kernelx::VirtualAlloc`) – textures streamed in after creation (mips loaded
//! later, physical pages mapped in, DirectStorage) included.
//!
//! The first upload is not done when the texture is made (a title makes thousands while it
//! streams – game B's render thread then spent its time in CreatePlacedResourceX and its
//! render command fences ran late): it is pending until the title's next ExecuteCommandLists,
//! where all pending and rewritten textures go in batches on one list each.
//!
//! The copy waits for the GPU on an UCL queue of the device. Memory that is not readable
//! (reserved, not mapped yet) reads as zero. GPU writes into the title's memory (copies to the
//! address) are not seen; the title's own GPU work on the texture goes to the PC texture.
//!
//! A copy starts and ends in the state the title's submitted work left the texture in: its
//! transitions of these textures are captured in each physical command-list segment's immutable
//! submission effects and applied in submission order – per subresource once one is named.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use super::texture_upload;
use crate::gpu::texture::{self, Subresource};
use crate::hle::xg;

/// GetWriteWatch with atomic reset of the reported writes.
const WRITE_WATCH_FLAG_RESET: u32 = 1;
#[link(name = "kernel32")]
extern "system" {
    fn GetWriteWatch(flags: u32, base: *const c_void, size: usize, addresses: *mut *mut c_void, count: *mut usize, granularity: *mut u32) -> u32;
    fn ResetWriteWatch(base: *const c_void, size: usize) -> u32;
}

/// A texture whose upload is due, or whose memory was written: a reference while that is seen to.
struct Due {
    res: ID3D12Resource,
    device: usize,
    /// where its bytes are read
    src: usize,
    tex: Arc<xg::Texture>,
    states: Vec<D3D12_RESOURCE_STATES>,
    known: texture_upload::Known,
    /// all of it goes up, whatever was written
    whole: bool,
    /// what of it goes up again (`texture_upload::sent`)
    again: texture_upload::Change,
    /// (`Entry::target`)
    target: bool,
    /// where its pages are read (`Entry::paged`)
    pages: Option<Arc<texture_upload::PageMap>>,
    /// registration generation (Entry::generation) when it was picked
    generation: u64,
    /// committed fallback upload diagnostics (`None` = not tracked, `Some(true)` = check
    /// `range_all_zero`, `Some(false)` = already observed non-zero bytes on an earlier upload)
    fallback_upload_diag: Option<bool>,
}

/// One incarnation of a title command queue. The raw address alone can be reused after release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WriterQueueId {
    pub(super) raw: usize,
    pub(super) generation: u64,
}

/// A GPU write captured while a physical command-list segment is recorded. Its registration
/// generation prevents a late/replayed segment from marking a new object at a reused address.
/// When `level_pages_only` is true (captured while shadowed under `vram::level_pages()`),
/// submission only notifies `vram::levels_written` and never records a `GpuWriter` for readback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GpuWrite {
    pub(super) res: usize,
    pub(super) generation: u64,
    pub(super) subresource: u32,
    pub(super) level_pages_only: bool,
    pub(super) overwrites_whole: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GpuWriter {
    epoch: u64,
    queue: WriterQueueId,
}

mod committed_reasons;
use committed_reasons::*;
pub(super) use committed_reasons::CommittedReason;

mod dead_class_report;
pub use dead_class_report::dead_memory_classes_line;

mod texture_table;
use texture_table::*;
pub(in crate::hle::d3d12x) use texture_table::{SmallCoverInfo, SmallNolcDiag, SmallNolcKind};

/// Where the title's memory of a texture is, for the census in `vram::deferred_memory_census`.
pub(super) enum Place {
    /// nothing newer lies over it: its bytes are at (address, length)
    Own(usize, usize),
    /// the same, its pages put there by the queue's page mappings: its (address, length)
    Paged(usize, usize),
    /// a newer texture took its memory; whether its tiles are off already, and whether the newer
    /// ones all lie exactly where it does (the title may use both)
    TakenOver { unmapped: bool, same: bool },
    Unknown,
}

/// The sampled textures (or `only` that one) that a newer one lies over and whose tiles are off:
/// (texture, registration generation, the state the title's work left it in). Not one whose
/// subresources are in several states, or in one that writes. Leaf lock only (`TEXTURES`).
#[cfg(test)]
pub(super) fn covered_and_unmapped(only: Option<usize>) -> Vec<(usize, u64, u32)> {
    covered_for_dead_textures(only, false)
        .into_iter()
        .map(|(res, generation, state, _)| (res, generation, state))
        .collect()
}

/// Like `covered_and_unmapped`, returning `(texture, generation, state, revival_gen)`.
/// When `only` is `None`, iterates only `t.dead_candidates` (large `placed && unmapped` entries);
/// small (`!placed`) entries are drained via `drain_newly_covered_small`. When `only` is `Some`
/// and `include_small_shadowed` is true, also matches non-placed textures shadowed by a different
/// VA range (`dead_since`). Leaf lock only (`TEXTURES`).
pub(super) fn covered_for_dead_textures(only: Option<usize>, include_small_shadowed: bool) -> Vec<(usize, u64, u32, u64)> {
    let t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let of = |(&res, e): (&usize, &Entry)| {
        let state = (e.states.len() == 1).then(|| e.states[0].0 as u32)?;
        let covered = (e.placed && e.unmapped)
            || (include_small_shadowed && !e.placed && t.dead_since(res).is_some());
        let idle = covered && e.cpu_backed && !e.target && state & super::vram::DEFERRED_WRITE_STATES == 0;
        idle.then_some((res, e.generation, state, e.revival_gen))
    };
    match only {
        Some(res) => t.shadowed.get_key_value(&res).and_then(of).into_iter().collect(),
        None => t.dead_candidates.iter().filter_map(|&res| t.shadowed.get_key_value(&res).and_then(of)).collect(),
    }
}

/// Result of checking a single shadowed entry under `TEXTURES` for `dead_textures::end_one`,
/// preserving the exact skip reason for `small_stale_stats` (Claude #4174).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CoveredCheck {
    Ready { state: u32, revival_gen: u64, small_cover: Option<SmallCoverInfo> },
    NoLiveCover,
    GpuWritten,
    GoneOrUncovered,
    Revived,
    StateNotIdle,
    NotEndable,
}

/// Snapshot taken under `TEXTURES` so small-texture end-evidence hashing runs unlocked (`rev#4223`).
pub(super) struct SmallEndCheckSnapshot {
    pub(super) va: usize,
    pub(super) src: usize,
    pub(super) size: usize,
    pub(super) paged: bool,
    pub(super) known: texture_upload::Known,
}

/// Outcome of Phase 1 (`prepare_small_end_check`) under `TEXTURES`.
pub(super) enum SmallEndPrep {
    Ready(SmallEndCheckSnapshot),
    NoLiveCover(SmallNolcDiag),
    GpuWritten,
    GoneOrUncovered,
    Revived,
    StateNotIdle,
    NotEndable,
}

/// Share of non-zero pages changed for a `SmallEndEvidence::Partly` entry (`rev#4383`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum SmallPartShare {
    Lt25 = 0,
    Mid25To75 = 1,
    Gt75 = 2,
}

/// Classify `changed / old` into `<25%`, `25–75%`, or `>75%` using exact integer math.
pub(super) fn classify_part_share(changed: usize, old: usize) -> Option<SmallPartShare> {
    if old == 0 || changed == 0 || changed >= old {
        return None;
    }
    if changed.saturating_mul(4) < old {
        Some(SmallPartShare::Lt25)
    } else if changed.saturating_mul(4) > old.saturating_mul(3) {
        Some(SmallPartShare::Gt75)
    } else {
        Some(SmallPartShare::Mid25To75)
    }
}

/// Outcome of Phase 2 (`evaluate_small_end_evidence`) run strictly outside `TEXTURES` (`rev#4226` #4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SmallEndEvidence {
    Changed,
    AllZero,
    Same,
    Partly,
    UnkNoHashes,
    UnkPartlyKnown,
}

/// Phase 1 of `rev#4223` / `rev#4226` Commit B: verify eligibility, `!gpu_written`, and live
/// different-range cover under `TEXTURES`, returning a compact snapshot so memory reads and
/// hashing run unlocked. For `NoLiveCover` (`rev#4383`), still returns the snapshot so Phase 2
/// can measure whether title memory actually changed.
pub(super) fn prepare_small_end_check(
    res: usize,
    generation: u64,
    seen_rgen: Option<u64>,
) -> SmallEndPrep {
    let t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = t.shadowed.get(&res) else {
        return SmallEndPrep::GoneOrUncovered;
    };
    if e.generation != generation {
        return SmallEndPrep::GoneOrUncovered;
    }
    if seen_rgen.is_some_and(|r| e.revival_gen != r) {
        return SmallEndPrep::Revived;
    }
    if e.placed || t.dead_since(res).is_none() {
        return SmallEndPrep::GoneOrUncovered;
    }
    if !e.cpu_backed || e.target {
        return SmallEndPrep::NotEndable;
    }
    if e.gpu_written {
        return SmallEndPrep::GpuWritten;
    }
    if !e.gpu_writers.is_empty() || fence_downloads::has_scheduled_download(res) {
        return SmallEndPrep::StateNotIdle;
    }
    if e.states.len() != 1 {
        return SmallEndPrep::StateNotIdle;
    }
    let state = e.states[0].0 as u32;
    if (state & super::vram::DEFERRED_WRITE_STATES) != 0 {
        return SmallEndPrep::StateNotIdle;
    }
    let size = e.tex.size() as usize;
    let end = e.va.saturating_add(size);
    if !t.has_live_different_cover(res, e.va, end) {
        return SmallEndPrep::NoLiveCover(t.classify_nolc(res, e.va, end));
    }
    SmallEndPrep::Ready(SmallEndCheckSnapshot {
        va: e.va,
        src: e.src,
        size,
        paged: e.paged,
        known: Arc::clone(&e.known),
    })
}

/// Phase 2 (`rev#4390` §3): compare title memory against last-uploaded page hashes without
/// holding `TEXTURES`. When `full_part_scan` is `false` (the default), stops at the first
/// unchanged non-zero page and returns `None` for `part_share`.
pub(super) unsafe fn evaluate_small_end_evidence_detailed(
    snap: &SmallEndCheckSnapshot,
    full_part_scan: bool,
) -> (SmallEndEvidence, Option<SmallPartShare>, u64) {
    let pages = if snap.paged {
        page_map(snap.va, snap.size, true)
    } else {
        None
    };
    let cmp = texture_upload::compare_known_pages(&snap.known, snap.src, snap.size, pages.as_deref(), !full_part_scan);
    let (ev, share) = if cmp.had_zero_hash {
        (SmallEndEvidence::UnkPartlyKnown, None)
    } else if cmp.expected_pages == 0 || cmp.known_pages != cmp.expected_pages {
        (SmallEndEvidence::UnkNoHashes, None)
    } else if cmp.nonzero_old_pages == 0 {
        (SmallEndEvidence::AllZero, None)
    } else if cmp.nonzero_same == 0 {
        (SmallEndEvidence::Changed, None)
    } else if cmp.nonzero_changed == 0 {
        (SmallEndEvidence::Same, None)
    } else {
        let s = if full_part_scan {
            classify_part_share(cmp.nonzero_changed, cmp.nonzero_old_pages)
        } else {
            None
        };
        (SmallEndEvidence::Partly, s)
    };
    (ev, share, cmp.bytes_hashed)
}

/// Phase 2 helper returning `(evidence, bytes_hashed)` for existing callers/tests.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) unsafe fn evaluate_small_end_evidence(snap: &SmallEndCheckSnapshot) -> (SmallEndEvidence, u64) {
    let (ev, _, bytes) = evaluate_small_end_evidence_detailed(snap, false);
    (ev, bytes)
}

/// Check one shadowed entry under `TEXTURES` for `dead_textures::end_one`, returning why it is
/// not ready when skipped so the one-shot small queue can count reasons and requeue transient
/// `StateNotIdle` entries. Leaf lock only (`TEXTURES`).
pub(super) fn check_covered_for_dead_texture(
    res: usize,
    generation: u64,
    seen_rgen: Option<u64>,
    include_small_shadowed: bool,
) -> CoveredCheck {
    let t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = t.shadowed.get(&res) else {
        return CoveredCheck::GoneOrUncovered;
    };
    if e.generation != generation {
        return CoveredCheck::GoneOrUncovered;
    }
    if seen_rgen.is_some_and(|r| e.revival_gen != r) {
        return CoveredCheck::Revived;
    }
    let covered = (e.placed && e.unmapped)
        || (include_small_shadowed && !e.placed && t.dead_since(res).is_some());
    if !covered {
        return CoveredCheck::GoneOrUncovered;
    }
    if include_small_shadowed && !e.placed {
        if e.gpu_written {
            return CoveredCheck::GpuWritten;
        }
        let end = e.va.saturating_add(e.tex.size() as usize);
        if !t.has_live_different_cover(res, e.va, end) {
            return CoveredCheck::NoLiveCover;
        }
    }
    if !e.cpu_backed || e.target {
        return CoveredCheck::NotEndable;
    }
    if !e.gpu_writers.is_empty() || fence_downloads::has_scheduled_download(res) {
        return CoveredCheck::StateNotIdle;
    }
    if e.states.len() != 1 {
        return CoveredCheck::StateNotIdle;
    }
    let state = e.states[0].0 as u32;
    if (state & super::vram::DEFERRED_WRITE_STATES) != 0 {
        return CoveredCheck::StateNotIdle;
    }
    let small_cover = (!e.placed).then(|| t.small_cover_info(res)).flatten();
    CoveredCheck::Ready { state, revival_gen: e.revival_gen, small_cover }
}

/// Drain newly shadowed/revived small (`!placed`) dead-texture candidates `(res, gen, revival_gen)`.
/// O(delta) since the last tick. Leaf lock only (`TEXTURES`).
pub(super) fn drain_newly_covered_small() -> Vec<(usize, u64, u64)> {
    let mut t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    std::mem::take(&mut t.newly_covered_small)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn register_test_active_entry(
    res: usize,
    va: usize,
    tex: Arc<xg::Texture>,
    placed: bool,
    state: D3D12_RESOURCE_STATES,
) {
    let e = Entry {
        device: 0,
        committed_bytes: 0,
        committed_reason: CommittedReason::None,
        va,
        src: va,
        in_gpu_view: false,
        in_view: false,
        paged: false,
        tex,
        states: vec![state],
        pending: false,
        gpu_written: false,
        written_call: 0,
        gpu_writers: Vec::new(),
        cpu_backed: true,
        placed,
        unmapped: false,
        generation: 0,
        known: Default::default(),
        target: false,
        dead_ended: false,
        revival_gen: 0,
        revived_while_shadowed: false,
        ever_written: false,
        active_order: 0,
        ever_covered: false,
        revive_track: None,
    };
    let mut t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let (delta, _) = t.insert(res, e);
    adjust_pending(delta);
    update_lengths(&t);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn register_test_shadowed_entry(
    res_old: usize,
    res_cover: usize,
    va: usize,
    tex: Arc<xg::Texture>,
    placed: bool,
    _unmapped: bool,
    state: D3D12_RESOURCE_STATES,
) {
    register_test_active_entry(res_old, va, Arc::clone(&tex), placed, state);
    register_test_active_entry(res_cover, va + 0x1000, tex, placed, state);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn remove_test_entry(res: usize) {
    let mut t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let (_, _, delta, _, _) = t.remove_with_pending(res);
    adjust_pending(delta);
    update_lengths(&t);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn test_shadowed_gen_rgen(res: usize) -> Option<(u64, u64)> {
    let t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    t.shadowed.get(&res).map(|e| (e.generation, e.revival_gen))
}

/// Mark a dead-ended texture pending with unknown known-pages so that if a covering placement is
/// later released and uncovers this entry (including non-placed `prefer_committed` entries whose
/// `unmapped` flag stays false), the next `refresh` uploads the whole texture back into its fresh
/// backing resource. Also removes it from `dead_candidates` so future 250 ms ticks skip it.
/// Leaf lock only (`TEXTURES`).
pub(in crate::hle::d3d12x) fn note_dead_ended(placeholder: usize) {
    note_dead_ended_if_revival(placeholder, None);
}

/// Like `note_dead_ended`, but if `seen_rgen` is `Some` and the entry's `revival_gen` has since
/// changed (e.g. a concurrent `note_dead_revived`), skips marking it ended/removing it so the
/// revived candidate is never lost (Claude #4168-3 / #4170 B). Leaf lock only (`TEXTURES`).
pub(in crate::hle::d3d12x) fn note_dead_ended_if_revival(placeholder: usize, seen_rgen: Option<u64>) {
    if placeholder == 0 {
        return;
    }
    let mut t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let remove_cand;
    if let Some(e) = t.shadowed.get_mut(&placeholder) {
        if seen_rgen.is_some_and(|r| e.revival_gen != r) {
            return;
        }
        remove_cand = true;
        e.dead_ended = true;
        if e.cpu_backed && !e.gpu_written {
            e.pending = true;
            texture_upload::unknown(&e.known);
        }
    } else if let Some(e) = t.by_res.get_mut(&placeholder) {
        if seen_rgen.is_some_and(|r| e.revival_gen != r) {
            return;
        }
        remove_cand = true;
        if e.cpu_backed && !e.gpu_written {
            let was_pending = e.pending;
            e.pending = true;
            texture_upload::unknown(&e.known);
            t.pending_res.insert(placeholder);
            if !was_pending {
                adjust_pending(1);
            }
        }
    } else {
        remove_cand = true;
    }
    if remove_cand {
        t.dead_candidates.remove(&placeholder);
    }
}

/// A deferred texture materialized (or came back after being ended): bump `revival_gen`, clear
/// `dead_ended`, and allow `dead_textures::tick()` to consider it again if currently shadowed and
/// covered. Leaf lock only (`TEXTURES`).
pub(in crate::hle::d3d12x) fn note_dead_revived(placeholder: usize) {
    if placeholder == 0 {
        return;
    }
    let mut t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let mut insert_large = false;
    let mut push_small = None;
    if let Some(e) = t.shadowed.get_mut(&placeholder) {
        e.dead_ended = false;
        e.revival_gen = e.revival_gen.wrapping_add(1);
        let (is_placed, is_unmapped, gen, rgen, eligible) = (
            e.placed,
            e.unmapped,
            e.generation,
            e.revival_gen,
            e.cpu_backed && !e.target,
        );
        if eligible {
            if is_placed && is_unmapped {
                insert_large = true;
            } else if !is_placed
                && t.shadowed_since.contains_key(&placeholder)
                && super::vram::dead_textures::small_candidates_active()
            {
                push_small = Some((placeholder, gen, rgen));
            }
        }
    } else if let Some(e) = t.by_res.get_mut(&placeholder) {
        e.dead_ended = false;
        e.revival_gen = e.revival_gen.wrapping_add(1);
    }
    if insert_large {
        t.dead_candidates.insert(placeholder);
    } else if let Some(item) = push_small {
        t.newly_covered_small.push(item);
    }
}

/// Prune never-materialized / non-endable shadowed entries from `dead_candidates` so 250 ms ticks
/// never re-scan them while they remain unmaterialized. Each item carries the `revival_gen`
/// observed during the look; entries revived since then are kept untouched (Claude #4168-3 /
/// #4170 B). Leaf lock only (`TEXTURES`).
pub(in crate::hle::d3d12x) fn prune_dead_candidates(items: &[(usize, u64)]) {
    if items.is_empty() {
        return;
    }
    let mut t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    for &(k, seen_rgen) in items {
        let remove = if let Some(e) = t.shadowed.get_mut(&k) {
            if e.revival_gen == seen_rgen {
                e.dead_ended = true;
                true
            } else {
                false
            }
        } else {
            true
        };
        if remove {
            t.dead_candidates.remove(&k);
        }
    }
}

/// The place of each of `textures` (each by the names it may be known by).
pub(super) fn places(textures: &[[usize; 2]]) -> Vec<Place> {
    let t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let of = |res: usize| {
        if let Some(e) = t.by_res.get(&res) {
            return Some(if e.paged { Place::Paged(e.va, e.tex.size() as usize) } else { Place::Own(e.src, e.tex.size() as usize) });
        }
        t.shadowed.get(&res).map(|e| {
            let (va, end) = (e.va, e.va.saturating_add(e.tex.size() as usize));
            Place::TakenOver { unmapped: e.unmapped, same: t.active_overlaps(va, end).iter().all(|&(a, _, b)| a == va && b == end) }
        })
    };
    textures.iter().map(|[a, b]| of(*a).or_else(|| of(*b)).unwrap_or(Place::Unknown)).collect()
}

/// Outcome of looking up a fallback texture's layout in `TEXTURES` (`rev#4390` §4).
pub(super) enum FallbackTitleLayout {
    Active {
        base: usize,
        paged: bool,
        tex: Arc<xg::Texture>,
    },
    Shadowed {
        tex_bytes: u64,
    },
    Missing,
}

/// Look up live-active vs shadowed vs missing title layout for fallback telemetry without nesting locks.
pub(super) fn fallback_title_layouts(textures: &[[usize; 2]]) -> Vec<FallbackTitleLayout> {
    let t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let of = |res: usize| {
        if let Some(e) = t.by_res.get(&res) {
            Some(FallbackTitleLayout::Active {
                base: if e.paged { e.va } else { e.src },
                paged: e.paged,
                tex: Arc::clone(&e.tex),
            })
        } else {
            t.shadowed.get(&res).map(|e| FallbackTitleLayout::Shadowed {
                tex_bytes: e.tex.size(),
            })
        }
    };
    textures
        .iter()
        .map(|[a, b]| of(*a).or_else(|| of(*b)).unwrap_or(FallbackTitleLayout::Missing))
        .collect()
}

/// PC texture → its place in the title's memory
static TEXTURES: Mutex<Table> = Mutex::new(Table::new());
// The dirty-page scan consumes write-watch state for every submission thread.
// Keep the scan, pending-list update and GPU uploads together.
static REFRESH: Mutex<()> = Mutex::new(());
static TEXTURES_GEN: AtomicU64 = AtomicU64::new(0);
static TEXTURES_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// cached `watch_ranges` and sub-generation wanted blocks keyed by `WatchKey`
static WATCH_CACHE: Mutex<WatchCache> = Mutex::new(WatchCache::new());

static CPU_TEXTURES_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) static SHADOWED_REVIVED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PENDING_REMAPS_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PENDING_LEVEL_RETRIES_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PENDING_SMALL_LEVEL_RETRIES_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static STALE_PENDING_REMAPS_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// the queue uploads go to, per device
static QUEUES: Mutex<BTreeMap<usize, ID3D12CommandQueue>> = Mutex::new(BTreeMap::new());
static UPLOADS: AtomicU64 = AtomicU64::new(0);
static UNSHADOWED_WITH_WRITERS_COUNT: AtomicU64 = AtomicU64::new(0);
static UNSHADOWED_WITH_WRITERS_BYTES: AtomicU64 = AtomicU64::new(0);
static COHERENT_DOWNLOAD_WRITES_COUNT: AtomicU64 = AtomicU64::new(0);
static COHERENT_DOWNLOAD_WRITES_BYTES: AtomicU64 = AtomicU64::new(0);

/// Telemetry for stale-writer unshadowing and coherent-window readback writes (`view-at:` status).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CoherentDownloadStats {
    pub(super) unshadowed_with_writers_count: u64,
    pub(super) unshadowed_with_writers_bytes: u64,
    pub(super) coherent_download_writes_count: u64,
    pub(super) coherent_download_writes_bytes: u64,
}

pub(super) fn note_unshadowed_with_writers(bytes: u64) {
    UNSHADOWED_WITH_WRITERS_COUNT.fetch_add(1, Ordering::Relaxed);
    UNSHADOWED_WITH_WRITERS_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

pub(super) fn note_coherent_download_write(bytes: u64) {
    if bytes == 0 {
        return;
    }
    COHERENT_DOWNLOAD_WRITES_COUNT.fetch_add(1, Ordering::Relaxed);
    COHERENT_DOWNLOAD_WRITES_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

pub(super) fn coherent_download_stats() -> CoherentDownloadStats {
    CoherentDownloadStats {
        unshadowed_with_writers_count: UNSHADOWED_WITH_WRITERS_COUNT.load(Ordering::Relaxed),
        unshadowed_with_writers_bytes: UNSHADOWED_WITH_WRITERS_BYTES.load(Ordering::Relaxed),
        coherent_download_writes_count: COHERENT_DOWNLOAD_WRITES_COUNT.load(Ordering::Relaxed),
        coherent_download_writes_bytes: COHERENT_DOWNLOAD_WRITES_BYTES.load(Ordering::Relaxed),
    }
}
/// Monotonic global placement sequence shared by `Table::active_seq` and `NOT_KEPT_IN_STEP`.
pub(super) static PLACEMENT_SEQ: AtomicU64 = AtomicU64::new(1);
/// `UCL_ACTIVITY=1` diagnostic: live placed textures that could not be kept in step with CPU memory
/// (`res -> (va, byte_size, placement_seq)`), used to attribute zero pages in `coherent_title`
/// allocations and dead MB in `other committed DEFAULT`.
static NOT_KEPT_IN_STEP: Mutex<BTreeMap<usize, (usize, usize, u64)>> = Mutex::new(BTreeMap::new());

pub(super) fn note_not_kept_in_step(res: usize, va: usize, size: usize) {
    if res == 0 || va == 0 || size == 0 || !super::memory_report::enabled() {
        return;
    }
    let seq = PLACEMENT_SEQ.fetch_add(1, Ordering::Relaxed);
    NOT_KEPT_IN_STEP.lock().unwrap().insert(res, (va, size, seq));
}

/// Snapshot of live placed texture title-VA spans `(gpu_owned_or_not_kept, cpu_backed_sampled)`
/// for background zero-page attribution. Takes `TEXTURES` and `NOT_KEPT_IN_STEP` separately.
pub(crate) fn placed_texture_ranges_snapshot() -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let (mut gpu_owned, sampled) = {
        let t = TEXTURES.lock().unwrap();
        let mut gpu = Vec::new();
        let mut cpu = Vec::new();
        for e in t.by_res.values().chain(t.shadowed.values()) {
            let len = usize::try_from(e.tex.size()).unwrap_or(0);
            if e.va == 0 || len == 0 {
                continue;
            }
            if !e.cpu_backed {
                gpu.push((e.va, len));
            } else {
                cpu.push((e.va, len));
            }
        }
        (gpu, cpu)
    };
    {
        let nk = NOT_KEPT_IN_STEP.lock().unwrap();
        gpu_owned.reserve(nk.len());
        for &(va, len, _) in nk.values() {
            if va != 0 && len != 0 {
                gpu_owned.push((va, len));
            }
        }
    }
    (gpu_owned, sampled)
}

/// Number of textures kept in title memory and uploads done so far.
pub fn counts() -> (usize, u64) {
    (TEXTURES_LEN.load(Ordering::Relaxed), UPLOADS.load(Ordering::Relaxed))
}

/// Counters for `rev#4223` / `rev#4226` `view_at` cache-hit revives.
/// `[0]` revived small `!placed` A, `[1]` ended hits, `[2]` revived upload,
/// `[3]` revived unchanged, `[4]` refused `placed` A, `[5]` left active target/gpu/!cpu coverer,
/// `[6]` left active large `placed` sampled coverer, `[7]` displaced small coverer,
/// `[8]` `gpu_written` kept (skipped upload), `[9]` `gpu_written` cleared (CPU page changed).
static VIEW_AT_REVIVE_STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
static VIEW_AT_HIT_LOGGED: AtomicU64 = AtomicU64::new(0);

/// Public snapshot of `VIEW_AT_REVIVE_STATS`.
pub(in crate::hle::d3d12x) fn view_at_revive_stats() -> [u64; 10] {
    std::array::from_fn(|i| VIEW_AT_REVIVE_STATS[i].load(Ordering::Relaxed))
}

/// Revive a shadowed `!placed` texture when `view_at::resource_at_pinned` hits it in the cache
/// (`rev#4223` / `rev#4226` Points 2-3). Hot-path exit is a single atomic Bloom load with zero
/// locks when not covered. Never unmaps anything and never displaces targets or large sampled
/// placements.
pub(in crate::hle::d3d12x) unsafe fn revive_on_view_at_hit(res: usize, desc_bytes: &[u8; 0x38]) {
    if res == 0 {
        return;
    }
    if !maybe_shadowed_fast(res) {
        if maybe_revived_fast(res) {
            note_revived_view_at_hit(res);
        }
        return;
    }
    let promoted = {
        let mut t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        match t.promote_shadowed_to_active(res, std::time::Instant::now()) {
            PromoteOutcome::NotShadowed => {
                drop(t);
                if maybe_revived_fast(res) {
                    note_revived_view_at_hit(res);
                }
                return;
            }
            PromoteOutcome::RefusedPlacedA => {
                VIEW_AT_REVIVE_STATS[4].fetch_add(1, Ordering::Relaxed);
                return;
            }
            PromoteOutcome::Promoted(p) => {
                adjust_pending(p.pending_delta);
                update_lengths(&t);
                p
            }
        }
    };
    TEXTURES_GEN.fetch_add(1, Ordering::Release);
    let is_ended = promoted.was_dead_ended || super::vram::is_deferred_ended(res);
    VIEW_AT_REVIVE_STATS[0].fetch_add(1, Ordering::Relaxed);
    if is_ended {
        VIEW_AT_REVIVE_STATS[1].fetch_add(1, Ordering::Relaxed);
    }
    if promoted.cov_target > 0 {
        VIEW_AT_REVIVE_STATS[5].fetch_add(promoted.cov_target, Ordering::Relaxed);
    }
    if promoted.cov_large_sampled > 0 {
        VIEW_AT_REVIVE_STATS[6].fetch_add(promoted.cov_large_sampled, Ordering::Relaxed);
    }
    if promoted.cov_small > 0 {
        VIEW_AT_REVIVE_STATS[7].fetch_add(promoted.cov_small, Ordering::Relaxed);
    }
    let idx = VIEW_AT_HIT_LOGGED.fetch_add(1, Ordering::Relaxed);
    if idx < 16 {
        let width = u64::from_le_bytes(desc_bytes[0x10..0x18].try_into().unwrap());
        let height = u32::from_le_bytes(desc_bytes[0x18..0x1c].try_into().unwrap());
        let mips = u16::from_le_bytes(desc_bytes[0x1e..0x20].try_into().unwrap());
        let fmt = u32::from_le_bytes(desc_bytes[0x20..0x24].try_into().unwrap());
        crate::xlog_info!(
            "D3D12.X: view_at hit on covered texture #{}: {}x{} mips={} fmt={} ended={is_ended} gpu_wr={} cov(t={} l={} s={})",
            idx + 1,
            width,
            height,
            mips,
            fmt,
            promoted.was_gpu_written,
            promoted.cov_target,
            promoted.cov_large_sampled,
            promoted.cov_small,
        );
    }
    if !promoted.cpu_backed {
        return;
    }
    if promoted.was_gpu_written && !is_ended {
        // Point 3: nobody else touched `!placed` A's memory — preserve good GPU content unless a
        // page actually changed against its last uploaded hashes.
        let pages = if promoted.paged {
            page_map(promoted.va, promoted.size, true)
        } else {
            None
        };
        let cmp = texture_upload::compare_known_pages(
            &promoted.known,
            promoted.src,
            promoted.size,
            pages.as_deref(),
            false,
        );
        let cpu_changed = cmp.expected_pages > 0
            && cmp.known_pages == cmp.expected_pages
            && !cmp.had_zero_hash
            && (cmp.nonzero_changed > 0 || cmp.zero_old_changed > 0);
        if !cpu_changed {
            VIEW_AT_REVIVE_STATS[8].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let mut t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = t.by_res.get_mut(&res).filter(|e| e.generation == promoted.generation && e.cpu_backed) {
            e.gpu_written = false;
            EXACT_TEX_GEN.fetch_add(1, Ordering::Release);
            let was_pending = e.pending;
            e.pending = true;
            t.pending_res.insert(res);
            if !was_pending {
                adjust_pending(1);
            }
            VIEW_AT_REVIVE_STATS[9].fetch_add(1, Ordering::Relaxed);
            VIEW_AT_REVIVE_STATS[2].fetch_add(1, Ordering::Relaxed);
        }
        return;
    }
    if promoted.force_upload {
        VIEW_AT_REVIVE_STATS[2].fetch_add(1, Ordering::Relaxed);
        return;
    }
    if is_ended {
        let mut t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = t.by_res.get_mut(&res).filter(|e| e.generation == promoted.generation && e.cpu_backed && !e.gpu_written) {
            let was_pending = e.pending;
            e.pending = true;
            texture_upload::unknown(&e.known);
            t.pending_res.insert(res);
            if !was_pending {
                adjust_pending(1);
            }
            VIEW_AT_REVIVE_STATS[2].fetch_add(1, Ordering::Relaxed);
        }
        return;
    }
    let pages = if promoted.paged {
        page_map(promoted.va, promoted.size, true)
    } else {
        None
    };
    let cmp = texture_upload::compare_known_pages(
        &promoted.known,
        promoted.src,
        promoted.size,
        pages.as_deref(),
        false,
    );
    if cmp.all_pages_unchanged() {
        VIEW_AT_REVIVE_STATS[3].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let mut t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = t.by_res.get_mut(&res).filter(|e| e.generation == promoted.generation && e.cpu_backed && !e.gpu_written) {
        let was_pending = e.pending;
        e.pending = true;
        if cmp.had_zero_hash || cmp.known_pages != cmp.expected_pages {
            texture_upload::unknown(&e.known);
        }
        t.pending_res.insert(res);
        if !was_pending {
            adjust_pending(1);
        }
        VIEW_AT_REVIVE_STATS[2].fetch_add(1, Ordering::Relaxed);
    }
}

/// Re-queue a deferred placed texture after out-of-band materialization (`MaterializeWhy::View`,
/// `Copy`, `Barrier`, etc.) gave it a fresh uninitialized backing resource, ensuring the next
/// `refresh` uploads its current CPU bytes instead of sampling recycled VRAM garbage.
/// Leaf lock only (`TEXTURES`).
pub(in crate::hle::d3d12x) fn requeue_materialized(placeholder_raw: usize) {
    if placeholder_raw == 0 {
        return;
    }
    let mut t = TEXTURES.lock().unwrap();
    if let Some(e) = t.by_res.get_mut(&placeholder_raw) {
        if e.cpu_backed && !e.gpu_written {
            let was_pending = e.pending;
            e.pending = true;
            texture_upload::unknown(&e.known);
            t.pending_res.insert(placeholder_raw);
            if !was_pending {
                adjust_pending(1);
            }
        }
    } else if t.shadowed.get(&placeholder_raw).is_some_and(|e| e.cpu_backed && !e.gpu_written && !e.unmapped) {
        let (va, end, placed) = {
            let e = &t.shadowed[&placeholder_raw];
            (e.va, e.va.saturating_add(e.tex.size() as usize), e.placed)
        };
        if !t.shares_tiles_with_active(placeholder_raw, va, end, placed) {
            if let Some(e) = t.shadowed.get_mut(&placeholder_raw) {
                e.pending = true;
                e.revived_while_shadowed = true;
                texture_upload::unknown(&e.known);
            }
            t.revived_shadowed_res.insert(placeholder_raw);
            SHADOWED_REVIVED.store(t.revived_shadowed_res.len(), Ordering::Release);
        } else if let Some(e) = t.shadowed.get_mut(&placeholder_raw) {
            // Keep pending/unknown so it uploads whole when uncovered, without retrying while it
            // still shares tiles with the active overlapping texture.
            e.pending = true;
            texture_upload::unknown(&e.known);
        }
    }
}

/// Mark CPU-backed, non-GPU-written textures whose VRAM tiles were swapped by
/// `vram::rebind_target_phys` for re-upload so freshly bound tiles are never left unuploaded.
/// Strictly preserves entries with `e.gpu_written == true` (newer GPU writes are never
/// overwritten by stale CPU bytes).
/// Lock order: acquires `TEXTURES`, drops it, then acquires `AGAIN` (both leaf locks).
pub(in crate::hle::d3d12x) fn note_vram_tiles_rebound(
    notices: &[(usize, super::vram::RebindReupload)],
) {
    if notices.is_empty() {
        return;
    }
    let mut again = Vec::new();
    let mut added = 0isize;
    {
        let mut guard = TEXTURES.lock().unwrap();
        let t = &mut *guard;
        for (placement_key, kind) in notices {
            if let Some(e) = t.by_res.get_mut(placement_key) {
                if !e.cpu_backed || e.gpu_written {
                    continue;
                }
                match kind {
                    super::vram::RebindReupload::WholeSampled => {
                        if e.target {
                            continue;
                        }
                        let was_pending = e.pending;
                        e.pending = true;
                        texture_upload::unknown(&e.known);
                        t.pending_res.insert(*placement_key);
                        if !was_pending {
                            added += 1;
                        }
                    }
                    super::vram::RebindReupload::WholeIncludeTarget => {
                        let was_pending = e.pending;
                        e.pending = true;
                        texture_upload::unknown(&e.known);
                        t.pending_res.insert(*placement_key);
                        if !was_pending {
                            added += 1;
                        }
                    }
                    super::vram::RebindReupload::Levels(levels) => {
                        if e.target || levels.is_empty() {
                            continue;
                        }
                        if e.pending {
                            texture_upload::unknown(&e.known);
                        } else {
                            let parts: Vec<(usize, usize)> =
                                levels.iter().map(|&l| level_part(&e.tex, l)).collect();
                            texture_upload::stale(&e.known, e.src, parts);
                            again.push(*placement_key);
                        }
                    }
                }
            } else if let Some(e) = t.shadowed.get_mut(placement_key) {
                if !e.cpu_backed || e.gpu_written {
                    continue;
                }
                let allow = match kind {
                    super::vram::RebindReupload::WholeIncludeTarget => true,
                    super::vram::RebindReupload::WholeSampled
                    | super::vram::RebindReupload::Levels(_) => !e.target,
                };
                if !allow {
                    continue;
                }
                e.pending = true;
                texture_upload::unknown(&e.known);
            }
        }
        if added != 0 {
            adjust_pending(added);
        }
    }
    if !again.is_empty() {
        AGAIN.lock().unwrap().extend(again);
    }
}

/// Periodic `UCL_ACTIVITY=1` histogram of live tracked committed sampled textures by size and reason.
pub fn committed_histogram_line() -> Option<String> {
    if !super::memory_report::enabled() {
        return None;
    }
    let device = super::real::device_raw() as usize;
    if device == 0 {
        return None;
    }
    let h = TEXTURES.lock().unwrap().committed_histogram_for(device);
    (h.live_count > 0).then(|| h.format_line())
}

mod registration;
use registration::*;
pub(super) use registration::{register_gpu_owned, register_with_reason};
#[cfg(test)]
pub(super) use registration::register;

mod source_rechecks;
use source_rechecks::*;
pub use source_rechecks::{page_counts, rereads};

mod gpu_write_capture;
use gpu_write_capture::*;
pub(super) use gpu_write_capture::{
    Transition, apply_transition, capture_gpu_write, capture_gpu_write_with_whole, capture_transitions,
    forget_pending_remap_locked, has_pending_remaps, has_small_pending_level_retries, level_retry_depth,
    lock_pending_remap_lifetime, prune_stale_pending_remaps, publish_submission_effects,
    retire_overlapping, retry_pending_remaps, retry_small_pending_level_retries,
};
#[cfg(test)]
pub(super) use gpu_write_capture::{
    TestLevelPagesRetryGuard, clear_pending_level_retries_for_test,
    insert_pending_remap_locked_for_test, is_level_retry_pending_for_test,
    is_remap_pending_for_test, is_unmapped_for_test, level_retry_counts_for_test,
    lock_pending_remaps_for_test, lock_stream_recheck_for_test, pending_level_retries_len_for_test,
    pending_remap_gen_for_test, queue_pending_remaps_and_validate_for_test,
    remove_pending_remap_for_test, set_test_after_pending_remap, set_test_before_forget_remap,
    set_test_before_forget_textures_lock, set_test_before_queue_pending_remaps,
    stale_pending_remaps_len_for_test,
};
#[cfg(test)]
pub(in crate::hle::d3d12x) fn is_pending_for_test(res: usize) -> bool {
    let t = TEXTURES.lock().unwrap();
    t.by_res
        .get(&res)
        .or_else(|| t.shadowed.get(&res))
        .is_some_and(|e| e.pending)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn clear_pending_for_test(res: usize) {
    let mut t = TEXTURES.lock().unwrap();
    if let Some(e) = t.by_res.get_mut(&res) {
        if e.pending {
            e.pending = false;
            t.pending_res.remove(&res);
            adjust_pending(-1);
        }
    } else if let Some(e) = t.shadowed.get_mut(&res) {
        e.pending = false;
    }
}

#[cfg(test)]
pub(super) fn pending_upload_count_for_test() -> usize {
    PENDING.load(Ordering::Relaxed)
}
pub use gpu_write_capture::{address, any, forget, overlapping};
pub(super) use gpu_write_capture::source_range;

thread_local! {
    /// UCL's own submits on this thread (texture uploads): they read no title memory on the GPU,
    /// so they do not look for CPU writes first – that look is the title's submits' job
    static BUSY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Reusable `GetWriteWatch` output buffer (avoids 128 KiB alloc+zero+free per submit).
    static WATCH_BUF: std::cell::RefCell<Vec<*mut c_void>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Reusable dirty page list for `refresh_once`.
    static DIRTY_BUF: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Reusable sorted disjoint scanned `GetWriteWatch` spans from the active look pass.
    static SCANNED_RUNS_BUF: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Reusable list of the GPU-view pages the dirty pages are written to (`views_of_written`).
    static TWINS_BUF: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

mod watch_cache;
use watch_cache::*;

/// Run `f` as UCL's own GPU work: ExecuteCommandLists inside it does not refresh.
pub(super) fn own_work<R>(f: impl FnOnce() -> R) -> R {
    let was = BUSY.with(|b| b.replace(true));
    let r = f();
    BUSY.with(|b| b.set(was));
    r
}

/// Whether the current thread is inside UCL's own internal GPU setup/upload/readback work.
pub(super) fn is_own_work() -> bool {
    BUSY.with(|b| b.get())
}

/// Before the title's GPU work: textures whose memory the CPU wrote since the last look are
/// uploaded again.
#[cfg(test)]
pub(super) unsafe fn refresh(queue: *mut c_void) -> super::sparse::PreparationOutcome {
    // the uploads' own ExecuteCommandLists come back here
    if BUSY.with(|b| b.get()) {
        return super::sparse::PreparationOutcome::Ready;
    }
    let measure = super::memory_report::enabled();
    let wait_t0 = measure.then(std::time::Instant::now);
    let _refresh = REFRESH.lock().unwrap();
    let active_t0 = measure.then(std::time::Instant::now);
    let mut look = measure.then(super::sparse::LookSample::default);
    let (outcome, _tracked_guard) = own_work(|| refresh_once(queue, true, look.as_mut(), &[], &[]));
    if let (Some(wait_t0), Some(active_t0), Some(look)) = (wait_t0, active_t0, look) {
        super::sparse::note_look_sample(look, active_t0.elapsed(), active_t0.duration_since(wait_t0));
    }
    outcome
}

mod closed_lists;
use closed_lists::*;
pub(super) use closed_lists::{forget_list_closed, note_list_closed};
#[cfg(test)]
pub(super) use closed_lists::is_list_closed_for_test;

thread_local! {
    /// diagnostic: how long ago the youngest list of this thread's submit was closed (µs)
    static CLOSED_AGO: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

mod write_watch;
use write_watch::*;
pub(super) use write_watch::refresh_for_with_writes;

mod hot_blocks;
use hot_blocks::*;
pub(super) use hot_blocks::{coalesce_sparse_read_into, hot_looks as hot_looks_enabled, sparse_reads_cover_range};

mod page_walks;
use page_walks::*;

mod write_notes;
use write_notes::*;
pub use write_notes::note_known_write;
pub(crate) use write_notes::take_written_for_all;
pub(super) use write_notes::{gpu_wrote, mark_hot};
#[cfg(test)]
pub(crate) use write_notes::{forget_known_in, hold_refresh_for_test, known_in};

mod refresh_passes;
use refresh_passes::*;

#[cfg(feature = "texture-selection-bench")]
mod selection_bench;
#[cfg(all(test, feature = "texture-selection-bench"))]
use selection_bench::*;
#[cfg(feature = "texture-selection-bench")]
pub use selection_bench::{TextureSelectionBench, TextureSelectionScenario};

mod stream_rechecks;
use stream_rechecks::*;

mod queue_uploads;
use queue_uploads::*;
pub(super) use queue_uploads::{
    forget_queue, in_flight_upload_bytes, reclaim_completed_to_free, reclaim_completed_uploads,
};
#[cfg(test)]
pub(super) use queue_uploads::{PlannedUploadItem, apply_rebound_delta_to_plan};

/// Read-only snapshot classification of deferred placeholder textures for the default-off
/// `UCL_DEFERRED_SRV_CENSUS_SECS` diagnostic (`rev#4202` §2 + `rev#4204` §6 + `rev#4207` b).
pub(in crate::hle::d3d12x) struct DeferredCensusTableInfo {
    pub(in crate::hle::d3d12x) has_active_overlap: bool,
    pub(in crate::hle::d3d12x) has_shadowed_overlap: bool,
    pub(in crate::hle::d3d12x) why_not_up: &'static str,
    pub(in crate::hle::d3d12x) va: usize,
    pub(in crate::hle::d3d12x) src: usize,
    pub(in crate::hle::d3d12x) size: usize,
    pub(in crate::hle::d3d12x) cpu_backed: bool,
    pub(in crate::hle::d3d12x) paged: bool,
}

/// Lock-free read-only `PageMap` lookup for paged textures during `ucl-srv-census`.
pub(in crate::hle::d3d12x) fn page_map_for_census(va: usize, size: usize) -> Option<Arc<texture_upload::PageMap>> {
    source_rechecks::page_map(va, size, false)
}

/// Classify deferred candidates without nesting locks (`RETRY` then `TEXTURES`, both released
/// before returning so the caller reads title memory with zero locks held).
pub(in crate::hle::d3d12x) fn census_classify_deferred(items: &[(usize, usize, u64)]) -> Vec<DeferredCensusTableInfo> {
    let retries = upload_rounds::retry_res_set();
    let t = TEXTURES.lock().unwrap();
    let mut out = Vec::with_capacity(items.len());
    for &(res, va, console_bytes) in items {
        let (entry, is_shadowed) = if let Some(e) = t.by_res.get(&res) {
            (Some(e), false)
        } else if let Some(e) = t.shadowed.get(&res) {
            (Some(e), true)
        } else {
            (None, false)
        };
        let Some(e) = entry else {
            out.push(DeferredCensusTableInfo {
                has_active_overlap: false,
                has_shadowed_overlap: false,
                why_not_up: "missing_from_table",
                va,
                src: va,
                size: usize::try_from(console_bytes).unwrap_or(0),
                cpu_backed: false,
                paged: false,
            });
            continue;
        };
        let size = e.tex.size() as usize;
        let end = e.va.saturating_add(size);
        let my_seq = if is_shadowed { 0 } else { t.active_seq.get(&res).copied().unwrap_or(0) };
        let (has_active_overlap, has_shadowed_overlap) = t.newer_overlap_kind(res, e.va, end, e.generation, my_seq);
        let why_not_up = if e.dead_ended {
            "ended"
        } else if is_shadowed {
            "shadowed"
        } else if e.unmapped {
            "unmapped"
        } else if e.gpu_written {
            "gpu_written"
        } else if retries.contains(&res) {
            "retry"
        } else if e.pending {
            "pending"
        } else if e.cpu_backed && texture_upload::held_zeros(&e.known, e.src, size, (0, size)) {
            "known_zero"
        } else {
            "other"
        };
        out.push(DeferredCensusTableInfo {
            has_active_overlap,
            has_shadowed_overlap,
            why_not_up,
            va: e.va,
            src: e.src,
            size,
            cpu_backed: e.cpu_backed,
            paged: e.paged,
        });
    }
    out
}

mod upload_rounds;
use upload_rounds::*;
pub use upload_rounds::{upload_and_wait, upload_queue_timing_summary};
pub(in crate::hle::d3d12x) fn small_committed_gauge_snapshot(entries: &[(usize, u64)]) -> SmallCommittedGauge {
    let now_ms = revive_now_ms();
    let t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    t.small_committed_gauge_snapshot(entries, now_ms)
}
pub(super) use upload_rounds::flush_owed_inits_for_submission;
pub(crate) use upload_rounds::written_still;
#[cfg(test)]
pub(super) use upload_rounds::{reset_owed_residual_backoff_for_test, set_force_owed_init_staging_fail_for_test, set_skip_owed_init_for_test, upload_queue_counts_for_test, reset_upload_queue_counts_for_test};

mod content_probes;
use content_probes::*;
pub use content_probes::probe_gpu_content;
pub(super) use content_probes::{upload_queue, upload_queues};
#[cfg(test)]
pub(super) use content_probes::create_upload_queue_for_test;

mod watch_plans;
use watch_plans::*;

mod committed_reads;
use committed_reads::*;
pub(super) use committed_reads::{copy_or_zeros, read_committed_into, reads_as_zeros, region_scope, with_title_bytes, with_title_bytes_status};
#[cfg(test)]
pub(super) use committed_reads::{reads_for_test, subresources};

mod readback_layouts;
use readback_layouts::*;

mod download_plans;
use download_plans::*;

mod fence_downloads;
#[cfg(test)]
use fence_downloads::*;
pub(super) use fence_downloads::{
    FenceVisibilityWait, PreparedDownloads, SubmitDownloadsError, audit_fence_wait_release,
    begin_fence_wait_shutdown, complete_fence_downloads, download_deferred_stats,
    fence_wait_shutdown_event,
    fence_wait_shutting_down, note_fence_wait_withheld_event,
    note_fence_wait_wrapper_fallback, notify_fence_waiters, poll_fence_downloads,
    prepare_downloads, safe_fence_value, submit_prepared_downloads, tie_downloads,
    wait_safe_fence_value,
};
pub(crate) use fence_downloads::{log_fence_wait_telemetry, log_fence_wait_telemetry_periodic};
#[cfg(test)]
pub(super) use fence_downloads::fence_wait_withheld_count_for_test;


#[cfg(test)]
pub(super) mod tests;

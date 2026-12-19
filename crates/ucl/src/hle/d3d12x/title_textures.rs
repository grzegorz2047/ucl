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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GpuWriter {
    epoch: u64,
    queue: WriterQueueId,
}

mod committed_reasons;
use committed_reasons::*;
pub(super) use committed_reasons::CommittedReason;

mod texture_table;
use texture_table::*;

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
/// `UCL_ACTIVITY=1` diagnostic: live placed textures that could not be kept in step with CPU memory
/// (`res -> (va, byte_size)`), used to attribute zero pages in `coherent_title` allocations.
static NOT_KEPT_IN_STEP: Mutex<BTreeMap<usize, (usize, usize)>> = Mutex::new(BTreeMap::new());

pub(super) fn note_not_kept_in_step(res: usize, va: usize, size: usize) {
    if res == 0 || va == 0 || size == 0 || !super::memory_report::enabled() {
        return;
    }
    NOT_KEPT_IN_STEP.lock().unwrap().insert(res, (va, size));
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
        for &(va, len) in nk.values() {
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
    } else if let Some(e) = t.shadowed.get_mut(&placeholder_raw) {
        if e.cpu_backed && !e.gpu_written {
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
                    super::vram::RebindReupload::Whole => {
                        let was_pending = e.pending;
                        e.pending = true;
                        texture_upload::unknown(&e.known);
                        t.pending_res.insert(*placement_key);
                        if !was_pending {
                            added += 1;
                        }
                    }
                    super::vram::RebindReupload::Levels(levels) => {
                        if levels.is_empty() {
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
    Transition, apply_transition, capture_gpu_write, capture_transitions,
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

mod upload_rounds;
use upload_rounds::*;
pub use upload_rounds::upload_and_wait;

mod content_probes;
use content_probes::*;
pub use content_probes::probe_gpu_content;
pub(super) use content_probes::upload_queues;
#[cfg(test)]
pub(super) use content_probes::create_upload_queue_for_test;

mod watch_plans;
use watch_plans::*;

mod committed_reads;
use committed_reads::*;
pub(super) use committed_reads::{copy_or_zeros, read_committed_into, reads_as_zeros, region_scope, title_bytes_kept_cap, with_title_bytes};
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
    begin_fence_wait_shutdown, complete_fence_downloads, fence_wait_shutdown_event,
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

//! `UCL_PSO_MANIFEST=1`: the order in which a run asks for its pipelines, written as it goes
//! to `pso-manifest.txt` beside `used-pipelines.txt` (a new file each run, one tab-separated
//! event a line). Part of #2088 (workstream 1): which pipelines a title needs before each
//! point of its start, in the order it needs them, and which of them it had to wait for.
//!
//! - `use`: a pipeline's first use (its first bind or draw), with its shader-set key, compute
//!   or graphics, whether it was built by then (`ready`) or not (`cold`), and an exact graphics
//!   recipe identity when one is available.
//! - `build`: a driver compile of a pipeline (`driver_compile`): kind, DXIL bytes, the console
//!   record's hash when known, whether a driver blob was supplied, time in the driver and time
//!   spent waiting for a compile slot. It is written when the driver call returns, so a
//!   compile that is still waiting for a slot or still in the driver has no line yet: a
//!   manifest that ends in a stall cannot tell those two apart.
//! - `present`: the title's presents at milestones (the 1st, 2nd, 4th … 1024th, then every
//!   1024th), so a manifest shows where presents stopped and whether they came back.
//!
//! The `ms` column is the time since the first event. Recording only: nothing is built,
//! ordered or skipped differently.

use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Where a driver-compile attempt obtained its cached pipeline blob (or `Cold` if none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildSource {
    Memory,
    Disk,
    Cold,
    Unknown,
}

impl BuildSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Memory => "memory",
            Self::Disk => "disk",
            Self::Cold => "cold",
            Self::Unknown => "-",
        }
    }
}

/// Why a pipeline build fell through to a cold driver compile (or `None` on a cache hit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildMissReason {
    None,
    Absent,
    Empty,
    IoErr,
    ScopeUnknown,
    DiskDisabled,
    Uncacheable,
    RefusedInvalidArg,
    RefusedAdapter,
    RefusedVersion,
    RefusedOther,
}

impl BuildMissReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "-",
            Self::Absent => "absent",
            Self::Empty => "empty",
            Self::IoErr => "io_err",
            Self::ScopeUnknown => "scope_unknown",
            Self::DiskDisabled => "disk_disabled",
            Self::Uncacheable => "uncacheable",
            Self::RefusedInvalidArg => "refused_invalid_arg",
            Self::RefusedAdapter => "refused_adapter",
            Self::RefusedVersion => "refused_version",
            Self::RefusedOther => "refused_other",
        }
    }
}

/// Outcome of persisting/retaining a compiled driver blob after a build completed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildStoreOutcome {
    Stored,
    StoredMem,
    Reused,
    Skipped,
    Err,
    None,
}

impl BuildStoreOutcome {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stored => "stored",
            Self::StoredMem => "stored_mem",
            Self::Reused => "reused",
            Self::Skipped => "skipped",
            Self::Err => "err",
            Self::None => "-",
        }
    }
}

/// One manifest event.
#[derive(Clone, Copy, Debug)]
pub enum Event<'a> {
    Use { key: u64, compute: bool, ready: bool, recipe: Option<u64> },
    Build {
        kind: &'a str,
        bytes: usize,
        record: Option<u64>,
        cached: bool,
        driver_ms: u128,
        waited_ms: u128,
        cache_key: Option<u64>,
        source: BuildSource,
        miss_reason: BuildMissReason,
        store_outcome: BuildStoreOutcome,
    },
    Present { n: u64 },
}

// Ready compute PSOs have no Pending entry. Keep their keys until first use or release.
// The map stays locked until the first-use line has been written.
struct ReadyCompute {
    key: u64,
    generation: u64,
}

static READY_COMPUTE: Mutex<Option<HashMap<usize, ReadyCompute>>> = Mutex::new(None);

pub(super) fn register_ready_compute(pso: usize, key: u64) {
    static GENERATION: AtomicU64 = AtomicU64::new(0);
    let generation = GENERATION.fetch_add(1, Ordering::Relaxed);
    READY_COMPUTE.lock().unwrap().get_or_insert_with(HashMap::new).insert(pso, ReadyCompute { key, generation });
}

pub(super) fn ready_compute_generation(pso: usize) -> Option<u64> {
    READY_COMPUTE.lock().unwrap().as_ref()?.get(&pso).map(|entry| entry.generation)
}

pub(super) fn note_ready_compute(pso: usize) {
    if enabled() {
        let mut pipelines = READY_COMPUTE.lock().unwrap();
        if let Some(entry) = pipelines.as_mut().and_then(|keys| keys.remove(&pso)) {
            note(Event::Use { key: entry.key, compute: true, ready: true, recipe: None });
        }
    }
}

pub(super) fn forget_ready_compute(pso: usize, generation: u64) {
    if let Some(entries) = READY_COMPUTE.lock().unwrap().as_mut() {
        if entries.get(&pso).is_some_and(|entry| entry.generation == generation) {
            entries.remove(&pso);
        }
    }
}

#[cfg(test)]
thread_local! {
    static TEST_FORCE_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn enabled() -> bool {
    #[cfg(test)]
    if TEST_FORCE_ENABLED.with(std::cell::Cell::get) {
        return true;
    }
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| std::env::var("UCL_PSO_MANIFEST").is_ok_and(|v| v.trim() == "1"))
}

/// The header line: the columns of each event kind.
pub const HEADER: &str = "# ucl pso manifest v1: seq\tms\tuse\tkey\tcompute|graphics\tready|cold\trecipe|- | seq\tms\tbuild\tkind\tdxil_bytes\trecord|-\tblob|cold\tdriver_ms\twaited_ms\tcache_key|-\tsource\tmiss_reason\tstore_outcome | seq\tms\tpresent\tn";

/// The manifest line of event `seq` at `ms` (without the newline).
pub fn line(seq: u64, ms: u128, e: &Event) -> String {
    match *e {
        Event::Use { key, compute, ready, recipe } => {
            let recipe = recipe.map_or_else(|| "-".to_string(), |hash| format!("{hash:016x}"));
            format!("{seq}\t{ms}\tuse\t{key:016x}\t{}\t{}\t{recipe}", if compute { "compute" } else { "graphics" }, if ready { "ready" } else { "cold" })
        }
        Event::Build {
            kind,
            bytes,
            record,
            cached,
            driver_ms,
            waited_ms,
            cache_key,
            source,
            miss_reason,
            store_outcome,
        } => {
            let rec = record.map_or_else(|| "-".to_string(), |hash| format!("{hash:016x}"));
            let blob = if cached { "blob" } else { "cold" };
            let key = cache_key.map_or_else(|| "-".to_string(), |hash| format!("{hash:016x}"));
            format!(
                "{seq}\t{ms}\tbuild\t{kind}\t{bytes}\t{rec}\t{blob}\t{driver_ms}\t{waited_ms}\t{key}\t{}\t{}\t{}",
                source.as_str(),
                miss_reason.as_str(),
                store_outcome.as_str(),
            )
        }
        Event::Present { n } => format!("{seq}\t{ms}\tpresent\t{n}"),
    }
}

/// Whether the `n`th present (1-based) is a milestone: a power of two up to 1024, then every
/// 1024th.
pub fn present_milestone(n: u64) -> bool {
    n != 0 && (n.is_power_of_two() && n <= 1024 || n % 1024 == 0)
}

struct Manifest {
    start: Instant,
    seq: AtomicU64,
    file: Mutex<Option<std::fs::File>>,
}

fn get() -> &'static Manifest {
    static M: OnceLock<Manifest> = OnceLock::new();
    M.get_or_init(|| {
        // (a test writes no file into the user's cache)
        let file = if cfg!(test) {
            None
        } else {
            let path = crate::gpu::recomp::dxc::cache_dir().join("pso-manifest.txt");
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            match std::fs::File::create(&path) {
                Ok(mut f) => {
                    let _ = writeln!(f, "{HEADER}");
                    crate::xlog_info!("D3D12.X: pipeline requests are written to {}", path.display());
                    Some(f)
                }
                Err(e) => {
                    crate::xlog_warn!("D3D12.X: UCL_PSO_MANIFEST: cannot create {}: {e}", path.display());
                    None
                }
            }
        };
        Manifest { start: Instant::now(), seq: AtomicU64::new(0), file: Mutex::new(file) }
    })
}

#[derive(Clone, Copy, Debug, Default)]
struct BuildTraceCtx {
    cache_key: Option<u64>,
    source: Option<BuildSource>,
    miss_reason: Option<BuildMissReason>,
    cacheable_lookup: bool,
}

struct PendingBuild {
    kind: String,
    bytes: usize,
    record: Option<u64>,
    cached: bool,
    driver_ms: u128,
    waited_ms: u128,
    cache_key: Option<u64>,
    source: BuildSource,
    miss_reason: BuildMissReason,
}

struct PendingBuildCell(std::cell::RefCell<Option<PendingBuild>>);

impl Drop for PendingBuildCell {
    fn drop(&mut self) {
        if let Some(pending) = self.0.borrow_mut().take() {
            emit_pending_build(pending, BuildStoreOutcome::Skipped);
        }
    }
}

thread_local! {
    static BUILD_TRACE: std::cell::Cell<BuildTraceCtx> = const {
        std::cell::Cell::new(BuildTraceCtx {
            cache_key: None,
            source: None,
            miss_reason: None,
            cacheable_lookup: false,
        })
    };
    static PENDING_BUILD: PendingBuildCell = const { PendingBuildCell(std::cell::RefCell::new(None)) };
}

fn emit_now(e: &Event) {
    let m = get();
    let mut f = m.file.lock().unwrap_or_else(|p| p.into_inner());
    write_event(m, &mut f, e);
}

fn emit_pending_build(pending: PendingBuild, store_outcome: BuildStoreOutcome) {
    emit_now(&Event::Build {
        kind: &pending.kind,
        bytes: pending.bytes,
        record: pending.record,
        cached: pending.cached,
        driver_ms: pending.driver_ms,
        waited_ms: pending.waited_ms,
        cache_key: pending.cache_key,
        source: pending.source,
        miss_reason: pending.miss_reason,
        store_outcome,
    });
}

fn flush_pending_build() {
    let pending = PENDING_BUILD.with(|cell| cell.0.borrow_mut().take());
    if let Some(pending) = pending {
        emit_pending_build(pending, BuildStoreOutcome::Skipped);
    }
}

/// Record an in-memory driver-blob cache lookup on the current build thread (no-op unless
/// `UCL_PSO_MANIFEST=1`).
pub(super) fn note_ram_lookup(key_hash: u64, hit: bool) {
    if !enabled() {
        return;
    }
    flush_pending_build();
    BUILD_TRACE.with(|c| {
        c.set(BuildTraceCtx {
            cache_key: Some(key_hash),
            source: Some(if hit { BuildSource::Memory } else { BuildSource::Cold }),
            miss_reason: if hit { Some(BuildMissReason::None) } else { None },
            cacheable_lookup: true,
        });
    });
}

/// Record the stable scoped disk cache key hash and optional unavailability reason (e.g.
/// `DiskDisabled` / `ScopeUnknown`) on the current build thread.
pub(super) fn note_disk_key(key_hash: Option<u64>, unavailable_reason: Option<BuildMissReason>) {
    if !enabled() {
        return;
    }
    BUILD_TRACE.with(|c| {
        let mut ctx = c.get();
        if let Some(h) = key_hash {
            ctx.cache_key = Some(h);
            ctx.cacheable_lookup = true;
        }
        if ctx.source != Some(BuildSource::Memory) {
            if let Some(reason) = unavailable_reason {
                ctx.source = Some(BuildSource::Cold);
                ctx.miss_reason = Some(reason);
            }
        }
        c.set(ctx);
    });
}

/// Record the outcome of reading a scoped driver-cache file from disk on the current build thread.
pub(super) fn note_disk_lookup(key_hash: u64, outcome: Result<(), BuildMissReason>) {
    if !enabled() {
        return;
    }
    BUILD_TRACE.with(|c| {
        let mut ctx = c.get();
        ctx.cache_key = Some(key_hash);
        ctx.cacheable_lookup = true;
        match outcome {
            Ok(()) => {
                ctx.source = Some(BuildSource::Disk);
                ctx.miss_reason = Some(BuildMissReason::None);
            }
            Err(reason) => {
                ctx.source = Some(BuildSource::Cold);
                ctx.miss_reason = Some(reason);
            }
        }
        c.set(ctx);
    });
}

/// Record that the driver refused a cached blob so the immediately following cold retry row
/// attributes its miss reason cleanly while preserving the scoped cache key.
pub(super) fn note_blob_refused(reason: BuildMissReason, overwrite: bool) {
    if !enabled() {
        return;
    }
    BUILD_TRACE.with(|c| {
        let mut ctx = c.get();
        if overwrite || ctx.miss_reason.is_none() || ctx.miss_reason == Some(BuildMissReason::None) {
            ctx.miss_reason = Some(reason);
        }
        ctx.source = Some(BuildSource::Cold);
        c.set(ctx);
    });
}

/// Record a completed driver compile from `compile_slots`, attaching the traced cache key, lookup
/// source, miss reason, and store outcome (deferring only successful cacheable cold builds until
/// `note_store_outcome` runs right after `finish_pso`).
#[allow(clippy::too_many_arguments)]
pub(super) fn note_driver_build(
    kind: &str,
    bytes: usize,
    record: Option<u64>,
    cached: bool,
    driver_ms: u128,
    waited_ms: u128,
    succeeded: Option<bool>,
) {
    if !enabled() {
        return;
    }
    flush_pending_build();
    let ctx = BUILD_TRACE.with(|c| {
        let cur = c.get();
        if cached && succeeded == Some(false) {
            // Preserve cache key for the immediately following refusal + cold retry.
            c.set(BuildTraceCtx {
                cache_key: cur.cache_key,
                source: Some(BuildSource::Cold),
                miss_reason: cur.miss_reason,
                cacheable_lookup: cur.cacheable_lookup,
            });
        } else {
            c.set(BuildTraceCtx::default());
        }
        cur
    });
    let source = if cached {
        match ctx.source {
            Some(BuildSource::Memory) => BuildSource::Memory,
            Some(BuildSource::Disk) => BuildSource::Disk,
            _ => BuildSource::Unknown,
        }
    } else {
        BuildSource::Cold
    };
    let miss_reason = if cached {
        BuildMissReason::None
    } else {
        match ctx.miss_reason {
            Some(r) if r != BuildMissReason::None => r,
            _ if !ctx.cacheable_lookup => BuildMissReason::Uncacheable,
            _ => BuildMissReason::Absent,
        }
    };
    let cache_key = ctx.cache_key;
    if succeeded == Some(false) {
        emit_now(&Event::Build {
            kind,
            bytes,
            record,
            cached,
            driver_ms,
            waited_ms,
            cache_key,
            source,
            miss_reason,
            store_outcome: BuildStoreOutcome::Err,
        });
    } else if cached {
        emit_now(&Event::Build {
            kind,
            bytes,
            record,
            cached,
            driver_ms,
            waited_ms,
            cache_key,
            source,
            miss_reason,
            store_outcome: BuildStoreOutcome::Reused,
        });
    } else if !ctx.cacheable_lookup || kind.contains("without") || succeeded.is_none() {
        let store_outcome = if succeeded.is_none() {
            BuildStoreOutcome::None
        } else {
            BuildStoreOutcome::Skipped
        };
        emit_now(&Event::Build {
            kind,
            bytes,
            record,
            cached,
            driver_ms,
            waited_ms,
            cache_key,
            source,
            miss_reason,
            store_outcome,
        });
    } else {
        PENDING_BUILD.with(|cell| {
            *cell.0.borrow_mut() = Some(PendingBuild {
                kind: kind.to_string(),
                bytes,
                record,
                cached,
                driver_ms,
                waited_ms,
                cache_key,
                source,
                miss_reason,
            });
        });
    }
}

/// Complete a pending cold build row with its blob retention/persistence outcome (`keep_driver_blob_at`).
pub(super) fn note_store_outcome(outcome: BuildStoreOutcome) {
    if !enabled() {
        return;
    }
    let pending = PENDING_BUILD.with(|cell| cell.0.borrow_mut().take());
    if let Some(pending) = pending {
        emit_pending_build(pending, outcome);
    }
}

/// Record `e` (nothing unless `UCL_PSO_MANIFEST=1`).
pub fn note(e: Event) {
    if !enabled() {
        return;
    }
    flush_pending_build();
    emit_now(&e);
}

/// `e` as a first use: written only when `first` is still false, and `first` set after the line
/// is in the file, both under the manifest's lock. A second bind of the same pipeline that sees
/// `first` set therefore comes after the line, and so does whatever it records next (a present).
/// Returns whether this call was the first (as `first.swap(true)` does when recording is off).
pub fn note_first(first: &std::sync::atomic::AtomicBool, e: Event) -> bool {
    if !enabled() {
        return !first.swap(true, Ordering::AcqRel);
    }
    flush_pending_build();
    note_first_on(first, e)
}

fn note_first_on(first: &std::sync::atomic::AtomicBool, e: Event) -> bool {
    let m = get();
    let mut f = m.file.lock().unwrap_or_else(|p| p.into_inner());
    if first.load(Ordering::Acquire) {
        return false;
    }
    write_event(m, &mut f, &e);
    first.store(true, Ordering::Release);
    true
}

fn write_event(m: &Manifest, f: &mut Option<std::fs::File>, e: &Event) {
    // (sequence numbers in file order: taken under the file's lock)
    let seq = m.seq.fetch_add(1, Ordering::Relaxed);
    if let Some(f) = f.as_mut() {
        let _ = writeln!(f, "{}", line(seq, m.start.elapsed().as_millis(), e));
    }
    #[cfg(test)]
    tests::RECORDED.lock().unwrap().push(line(seq, 0, e));
}

#[cfg(test)]
mod tests;

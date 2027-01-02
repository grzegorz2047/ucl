//! Non-blocking pipeline creation. Translating a console shader takes milliseconds; compiling
//! the HLSL with DXC takes 0.2 s to seconds, and a title creates thousands of pipelines while
//! it loads. When a pipeline's DXIL is not in the disk cache yet, the title gets a stand-in
//! pipeline (shaders that draw nothing) at once and the real one is built on a worker; binding
//! (`SetPipelineState`, console list replay, the two-pass lookups) uses the real one as soon
//! as it is there. A lazy pipeline (`lazy`) is built at its first use or ahead of it: those
//! of earlier runs in their order (`used_pipelines::rank`), every other one at the lowest priority
//! (`Backlog`). A draw or dispatch with a pipeline still being built waits for it
//! (`resolve_wait`) where it is used, a `Dispatch` at its submit (`waits_for`,
//! `need_by_submit`): both compute dispatches and graphics draws wait until built by default
//! (skipping either leaves out persistent work or geometry) unless `UCL_CS_PSO_WAIT_MS` or
//! `UCL_GFX_PSO_WAIT_MS` explicitly limits that (`gfx_wait_left`) – then late draws draw nothing
//! until built. An ExecuteIndirect whose pipeline is still being built after that is skipped.
//! `UCL_ASYNC_PSO=0` builds every pipeline in the call, as before.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock, Weak};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::ID3D12PipelineState;

use super::build_queue::{BuildQueue, JobHandle, JobStatus, Priority};

const QUEUE_IDLE: u8 = 0;
const QUEUE_ACTIVE: u8 = 1;
const QUEUE_DONE: u8 = 2;

mod build_stats;
use build_stats::*;
pub use build_stats::{ComputeCoalescingStats, PipelinePressureStats, RankedPreloadStats, RetentionStats, compute_coalescing_stats, pipeline_pressure_stats, retention_stats};
pub(in crate::hle::d3d12x) use build_stats::{
    COMPILE_PHASE_BULK_COMPILE, compile_phase, compile_progress_snapshot, compile_progress_token,
    note_build_completion, on_present, watchdog_compile_summary,
};
pub(crate) use build_stats::shader_prep_trace_enabled;
#[cfg(test)]
pub(in crate::hle::d3d12x) use build_stats::build_completions;

struct Pending {
    build: Arc<Build>,
    /// the driver pipeline binds get till then (`shared`); 0: the stand-in is one itself
    driver: AtomicUsize,
    compute: bool,
    /// of its shaders (`used`); 0 = none
    key: u64,
    /// Exact serialized graphics/mesh recipe identity for the first-use manifest; 0 = none.
    manifest_recipe: AtomicU64,
    track_used: bool,
    /// it was used (`used_pipelines::note` is told once)
    used: std::sync::atomic::AtomicBool,
    /// a bind waited for it longer than `wait_budget`: binds go on without it until it is built
    late: std::sync::atomic::AtomicBool,
    /// its dispatches may be left out while it is built (`image_only`): binds do not wait for it
    spared: std::sync::atomic::AtomicBool,
    /// what its first use tells besides `used_pipelines::note` (`on_first_use`)
    on_use: Mutex<Option<OnUse>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PipelineKind {
    Unknown,
    Graphics,
    /// Compute submitted while console-shaped command-list playback owns pipeline binding.
    ConsoleListCompute,
    Compute,
}

impl PipelineKind {
    fn submitted(compute: bool, console_lists: bool) -> Self {
        match (compute, console_lists) {
            (false, _) => Self::Graphics,
            (true, true) => Self::ConsoleListCompute,
            (true, false) => Self::Compute,
        }
    }
}

/// Process-wide monotonic epoch for lock-free per-build timeline timestamps.
static TIMELINE_EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
static NEXT_BUILD_SEQ: AtomicU64 = AtomicU64::new(0);

/// Process-wide monotonic microseconds (`>= 1` so `0` unambiguously means unset).
pub(super) fn timeline_now_us() -> u64 {
    let us = TIMELINE_EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros();
    (us.min((u64::MAX - 1) as u128) as u64) + 1
}

/// Live pipeline build stage recorded lock-free on `BuildTimeline`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BuildStage {
    Unscheduled = 0,
    Queued = 1,
    Translating = 2,
    DriverSlotWait = 3,
    DriverCompiling = 4,
    StoringBlob = 5,
    Done = 6,
    PreDriver = 7,
    RootLookup = 8,
    RootSignature = 9,
    LibraryLookup = 10,
    BlobLookup = 11,
    MemoryProbe = 12,
}

impl BuildStage {
    pub(super) const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Queued,
            2 => Self::Translating,
            3 => Self::DriverSlotWait,
            4 => Self::DriverCompiling,
            5 => Self::StoringBlob,
            6 => Self::Done,
            7 => Self::PreDriver,
            8 => Self::RootLookup,
            9 => Self::RootSignature,
            10 => Self::LibraryLookup,
            11 => Self::BlobLookup,
            12 => Self::MemoryProbe,
            _ => Self::Unscheduled,
        }
    }

    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Unscheduled => "unscheduled",
            Self::Queued => "queued",
            Self::Translating => "translating",
            Self::DriverSlotWait => "driver_slot_wait",
            Self::DriverCompiling => "driver_compiling",
            Self::StoringBlob => "storing_blob",
            Self::Done => "done",
            Self::PreDriver => "pre_driver",
            Self::RootLookup => "root_lookup",
            Self::RootSignature => "root_signature",
            Self::LibraryLookup => "library_lookup",
            Self::BlobLookup => "blob_lookup",
            Self::MemoryProbe => "memory_probe",
        }
    }
}

/// Zero-allocation, lock-free per-build timeline embedded directly in `Build`.
pub(super) struct BuildTimeline {
    build_seq: AtomicU64,
    driver_seq: AtomicU64,
    enqueue_us: AtomicU64,
    dequeue_us: AtomicU64,
    translate_start_us: AtomicU64,
    translate_end_us: AtomicU64,
    /// Start of the translation going on (0: none), and the time of all that ended: a build put
    /// back between two of them is not translating.
    translate_open_us: AtomicU64,
    translate_us: AtomicU64,
    slot_enter_us: AtomicU64,
    slot_exit_us: AtomicU64,
    driver_start_us: AtomicU64,
    driver_end_us: AtomicU64,
    complete_us: AtomicU64,
    live_stage: AtomicU8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TimelineSnapshot {
    pub(super) build_seq: u64,
    pub(super) driver_seq: u64,
    pub(super) enqueue_us: u64,
    pub(super) dequeue_us: u64,
    pub(super) translate_start_us: u64,
    pub(super) translate_end_us: u64,
    /// Translating, all attempts together (`translate_start_us` is the first's, the end the last's).
    pub(super) translate_us: u64,
    pub(super) slot_enter_us: u64,
    pub(super) slot_exit_us: u64,
    pub(super) driver_start_us: u64,
    pub(super) driver_end_us: u64,
    pub(super) complete_us: u64,
    pub(super) live_stage: u8,
}

impl BuildTimeline {
    fn new(build_seq: u64) -> Self {
        Self {
            build_seq: AtomicU64::new(build_seq),
            driver_seq: AtomicU64::new(0),
            enqueue_us: AtomicU64::new(0),
            dequeue_us: AtomicU64::new(0),
            translate_start_us: AtomicU64::new(0),
            translate_end_us: AtomicU64::new(0),
            translate_open_us: AtomicU64::new(0),
            translate_us: AtomicU64::new(0),
            slot_enter_us: AtomicU64::new(0),
            slot_exit_us: AtomicU64::new(0),
            driver_start_us: AtomicU64::new(0),
            driver_end_us: AtomicU64::new(0),
            complete_us: AtomicU64::new(0),
            live_stage: AtomicU8::new(BuildStage::Unscheduled as u8),
        }
    }

    #[inline]
    pub(super) fn build_seq(&self) -> u64 {
        self.build_seq.load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn driver_seq(&self) -> u64 {
        self.driver_seq.load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn live_stage(&self) -> BuildStage {
        BuildStage::from_u8(self.live_stage.load(Ordering::Acquire))
    }

    #[inline]
    fn set_stage(&self, stage: BuildStage) {
        self.live_stage.store(stage as u8, Ordering::Release);
    }

    #[inline]
    pub(super) fn note_enqueue_at(&self, t: u64) {
        let _ = self.enqueue_us.compare_exchange(0, t, Ordering::Relaxed, Ordering::Relaxed);
        let _ = self.live_stage.compare_exchange(
            BuildStage::Unscheduled as u8,
            BuildStage::Queued as u8,
            Ordering::Release,
            Ordering::Acquire,
        );
    }

    #[inline]
    pub(super) fn note_dequeue_at(&self, t: u64) {
        let _ = self.dequeue_us.compare_exchange(0, t, Ordering::Relaxed, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn note_translate_start_at(&self, t: u64) {
        let _ = self.translate_start_us.compare_exchange(0, t, Ordering::Relaxed, Ordering::Relaxed);
        let _ = self.translate_open_us.compare_exchange(0, t, Ordering::Relaxed, Ordering::Relaxed);
        self.set_stage(BuildStage::Translating);
    }

    #[inline]
    pub(super) fn note_translate_end_at(&self, t: u64) {
        let open = self.translate_open_us.swap(0, Ordering::Relaxed);
        if open != 0 {
            self.translate_us.fetch_add(t.saturating_sub(open), Ordering::Relaxed);
        }
        self.translate_end_us.store(t, Ordering::Relaxed);
        self.leave_if_current(BuildStage::Translating, BuildStage::PreDriver);
    }

    fn leave_if_current(&self, current: BuildStage, next: BuildStage) {
        let _ = self.live_stage.compare_exchange(
            current as u8, next as u8, Ordering::AcqRel, Ordering::Acquire,
        );
    }

    #[inline]
    pub(super) fn note_driver_slot_enter_at(&self, t: u64) {
        let _ = self.slot_enter_us.compare_exchange(0, t, Ordering::Relaxed, Ordering::Relaxed);
        self.set_stage(BuildStage::DriverSlotWait);
    }

    #[inline]
    pub(super) fn note_driver_slot_exit_at(&self, seq: u64, t: u64) {
        if seq != 0 {
            self.driver_seq.store(seq, Ordering::Relaxed);
        }
        if self.slot_enter_us.load(Ordering::Relaxed) != 0 {
            self.slot_exit_us.store(t, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(super) fn note_driver_compile_start_at(&self, t: u64) {
        let _ = self.driver_start_us.compare_exchange(0, t, Ordering::Relaxed, Ordering::Relaxed);
        self.set_stage(BuildStage::DriverCompiling);
    }

    #[inline]
    pub(super) fn note_driver_compile_end_at(&self, t: u64) {
        self.driver_end_us.store(t, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn note_storing_blob(&self) {
        self.set_stage(BuildStage::StoringBlob);
    }

    #[inline]
    pub(super) fn note_complete_at(&self, t: u64) {
        self.complete_us.store(t, Ordering::Relaxed);
        self.set_stage(BuildStage::Done);
    }

    pub(super) fn snapshot(&self) -> TimelineSnapshot {
        TimelineSnapshot {
            build_seq: self.build_seq.load(Ordering::Relaxed),
            driver_seq: self.driver_seq.load(Ordering::Relaxed),
            enqueue_us: self.enqueue_us.load(Ordering::Relaxed),
            dequeue_us: self.dequeue_us.load(Ordering::Relaxed),
            translate_start_us: self.translate_start_us.load(Ordering::Relaxed),
            translate_end_us: self.translate_end_us.load(Ordering::Relaxed),
            translate_us: self.translate_us.load(Ordering::Relaxed),
            slot_enter_us: self.slot_enter_us.load(Ordering::Relaxed),
            slot_exit_us: self.slot_exit_us.load(Ordering::Relaxed),
            driver_start_us: self.driver_start_us.load(Ordering::Relaxed),
            driver_end_us: self.driver_end_us.load(Ordering::Relaxed),
            complete_us: self.complete_us.load(Ordering::Relaxed),
            live_stage: self.live_stage.load(Ordering::Acquire),
        }
    }
}

fn fmt_phase_ms(start_us: u64, end_us: u64) -> String {
    if start_us == 0 || end_us == 0 {
        "-".to_string()
    } else {
        (end_us.saturating_sub(start_us) / 1000).to_string()
    }
}

impl TimelineSnapshot {
    pub(super) fn format_tl_ms(&self, wait_enter_us: u64, wake_us: u64) -> String {
        let wake_start = if self.complete_us != 0 {
            self.complete_us.max(wait_enter_us)
        } else {
            0
        };
        format!(
            "tl_ms(q={} tr={} slot={} drv={} store={} wake={})",
            fmt_phase_ms(self.enqueue_us, self.dequeue_us),
            if self.translate_end_us == 0 { "-".to_string() } else { (self.translate_us / 1000).to_string() },
            fmt_phase_ms(self.slot_enter_us, self.slot_exit_us),
            fmt_phase_ms(self.driver_start_us, self.driver_end_us),
            fmt_phase_ms(self.driver_end_us, self.complete_us),
            fmt_phase_ms(wake_start, wake_us),
        )
    }

    pub(super) fn earliest_started_us(&self) -> u64 {
        for t in [
            self.enqueue_us,
            self.dequeue_us,
            self.translate_start_us,
            self.slot_enter_us,
            self.driver_start_us,
        ] {
            if t != 0 {
                return t;
            }
        }
        0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WaitTimelineTrace {
    pub(super) start_stage: BuildStage,
    pub(super) end_stage: BuildStage,
    pub(super) wait_enter_us: u64,
    pub(super) wake_us: u64,
    pub(super) timeline: TimelineSnapshot,
}

impl WaitTimelineTrace {
    pub(super) fn format_fields(&self) -> String {
        format!(
            "stage={}->{} build_seq={} drv_seq={} {}",
            self.start_stage.as_str(),
            self.end_stage.as_str(),
            self.timeline.build_seq,
            self.timeline.driver_seq,
            self.timeline.format_tl_ms(self.wait_enter_us, self.wake_us),
        )
    }
}

/// A pipeline build independent of the title-visible stand-ins that requested it.
struct Build {
    /// Lock-free monotonic timestamps and live stage for per-wait diagnostics and drain reporting.
    timeline: BuildTimeline,
    /// Authoritative pipeline kind supplied by its creation path. Never infer this from the
    /// optional compute coalescing key: not every compute build has one.
    kind: PipelineKind,
    compute_key: Option<Arc<super::real::compute_build_key::ComputeBuildKey>>,
    /// Immutable inputs for rebuilding this pipeline after its first job has been consumed.
    #[allow(dead_code)] // retained for the later opt-in eviction/rebuild stage
    recipe: Option<Recipe>,
    /// the build, until a worker takes it
    job: Mutex<Option<Job>>,
    /// the build went to the workers (a lazy one goes on its first `resolve`)
    sent: std::sync::atomic::AtomicBool,
    /// true when a background preload worker returned this build to lazy state under memory pressure
    paused_preload: AtomicBool,
    /// Whether a title-visible stand-in owns this build, and its exact queued-count state.
    tracked: AtomicBool,
    queue_state: AtomicU8,
    /// the real pipeline state (one owned raw pointer shared by all `Pending`s), 0 until built
    /// or when building failed
    real: AtomicUsize,
    /// Lazily retained exact owner for an ordinary one-shot result. Creation and removal are
    /// serialized by `done`, so a title release cannot cross the first exact pin.
    one_shot_generation: Mutex<Option<Arc<Generation<ID3D12PipelineState>>>>,
    /// Last frame in which any owner resolved this build, for `UCL_ACTIVITY` retention ages.
    last_use_frame: AtomicU64,
    /// Frame in which `real` became retained; age never begins before the build completed.
    completed_frame: AtomicU64,
    /// Monotonic uptime seconds (`PRESSURE_CLOCK_SECS`) of the last bind/use and last completion.
    last_use_secs: AtomicU64,
    completed_secs: AtomicU64,
    /// Monotonic uptime seconds when the current eviction detached `real` (0 = not evicted).
    evicted_at_secs: AtomicU64,
    /// True after a previously evicted pipeline published a rebuild, keeping a sticky retention
    /// window so alternating scenes do not repeatedly evict and rehydrate it.
    restored_once: AtomicBool,
    /// True once a `PipelineKind::Graphics` build completed as an ordinary translated non-two-pass
    /// graphics pipeline whose draws always rebind via `bind_abi_resolved`.
    evictable_graphics: AtomicBool,
    /// Low bits count timestamp writers; the high bit gives final eviction validation exclusive
    /// access without putting a mutex on the bind hot path.
    eviction_timestamp_access: AtomicUsize,
    /// This build already has one use record in the bounded eviction-candidate journal.
    /// Touched only while recipe retention is enabled.
    candidate_queued: AtomicBool,
    /// Exact armed eviction visible before its native owners may be detached. Kept separate
    /// from recipe state so coordinator locks never overlap the build/rebuild/generation chain.
    eviction: Mutex<Option<EvictedBuildToken>>,
    /// Lock-free observation that terminal state has been fully published. Exact generation,
    /// release, and condvar decisions remain serialized by `done`.
    completed: AtomicBool,
    done: Mutex<bool>,
    cv: Condvar,
    /// every stand-in interested in this build was released before it finished
    orphan: std::sync::atomic::AtomicBool,
    /// Title-visible `Pending`s sharing this build. Changed while holding `done`.
    owners: AtomicUsize,
    /// One of the title's threads waits, or a recorded submit will wait, for this build. Polled
    /// by DXC and driver admission.
    wanted: AtomicBool,
    /// The title's threads that stand still until it is built (`want`; not a submit that will
    /// wait for it): their build goes before those that are only wanted.
    blocked: AtomicUsize,
    /// Record-time submit demand has completed worker startup, promotion, and scheduling.
    by_submit: AtomicBool,
    demand: Mutex<Demand>,
    queued: Mutex<Option<JobHandle>>,
    /// Monotonic token of the handle currently stored in `queued` (0 = none), updated under `queued`.
    queued_token: AtomicU64,
    /// True when the handle currently stored in `queued` was admitted as required/foreground work
    /// (holding an `Exec` ticket from enqueue or a `Promoted` ticket from pre-cutoff promotion).
    /// Updated under `queued`; cleared whenever `queued` is cleared or cancelled.
    queued_required: AtomicBool,
    /// Required-build ticket armed when a queued/mid-pop job is promoted to foreground/blocking
    /// demand; cleared under `queued` when the matching job finishes, cancels, pauses, or defers.
    queued_ticket: Mutex<Option<(u64, RequiredBuildTicket)>>,
    /// the queued helpers with its pieces (`queue_helper`)
    helpers: Mutex<Vec<JobHandle>>,
    /// a compute pipeline's console program (`fnv64` of its CS, as in the `[SHADER]` and driver
    /// compile lines); 0 = not known
    record: u64,
    /// made by a lazy submit (the pipeline line counts these)
    lazy: bool,
    /// one of its stand-ins was used (`Pending::note_use_at` sets it; `build_is_ahead`, the line)
    used: AtomicBool,
    /// a bind waited for it past its budget, or binds go on without it (`build_is_late`)
    late: AtomicBool,
    /// its dispatches took the image-only spared path (`resolve_spared` / `send_spared`)
    spared: AtomicBool,
    /// count of worker threads currently executing inside D3D12 `Create*PipelineState` for this build
    in_driver: AtomicU32,
    /// its build gave the driver a huge program (`note_huge`)
    huge: AtomicBool,
    /// a wait for it passed 1 s and was logged (once a build)
    warned: AtomicBool,
    /// monotonic millisecond offset (+1; 0 = never skipped) when a compute dispatch first skipped this build
    first_skip_ms: AtomicU64,
    /// hash key currently registered in `CS_UNBUILT_SKIP_KEYS` (0 = none), cleared on completion/drop
    skip_key_hash: AtomicU64,
    /// skip-promotion state (`SKIP_PROMO_NONE` / `SKIP_PROMO_QUEUED` / `SKIP_PROMO_RUNNING`):
    /// holds one of `MAX_SKIP_PROMOTED` slots only while queued so long-running driver compiles
    /// cannot pin slots and starve queued skipped compute PSOs; `wanted` stays active until
    /// `complete()` / `Drop`.
    skip_promoted: AtomicU8,
    /// distinct gameplay frames in which this unbuilt compute PSO had a dispatch skipped
    cs_skip_frames: AtomicU32,
    /// last `present::presents()` frame index counted into `cs_skip_frames` (`u64::MAX` = none)
    cs_last_skip_frame: AtomicU64,
    /// true once this compute PSO has performed its bounded one-time rescue wait
    cs_rescue_waited: AtomicBool,
    /// its translation and DXC compile on their own, until the backlog runs them (`Warm`)
    warm: Mutex<Option<Warm>>,
    /// Per-build test marker set in `complete()` when `real == 0` so parallel unit tests never
    /// rely on the process-global `FAILED` counter.
    #[cfg(test)]
    pub(super) failed_recorded: AtomicBool,
}

const SKIP_PROMO_NONE: u8 = 0;
const SKIP_PROMO_QUEUED: u8 = 1;
const SKIP_PROMO_RUNNING: u8 = 2;
const MAX_SKIP_PROMOTED: usize = 2;
const CS_RESCUE_SKIP_FRAMES: u32 = 30;
const CS_RESCUE_WAIT_MAX: std::time::Duration = std::time::Duration::from_millis(1000);
static SKIP_PROMOTED_ACTIVE: AtomicUsize = AtomicUsize::new(0);
/// Last `present::presents()` frame index that ran a bounded compute rescue wait (`u64::MAX` = none),
/// capping rescue waits to at most one per gameplay frame.
static CS_RESCUE_LAST_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

fn pso_monotonic_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    let elapsed = EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis();
    (elapsed.min((u64::MAX - 1) as u128) as u64) + 1
}

fn try_claim_cs_rescue_frame_slot(frame: u64) -> bool {
    let mut prev = CS_RESCUE_LAST_FRAME.load(Ordering::Acquire);
    loop {
        if prev == frame {
            return false;
        }
        match CS_RESCUE_LAST_FRAME.compare_exchange_weak(
            prev,
            frame,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return true,
            Err(cur) => prev = cur,
        }
    }
}

impl Drop for Build {
    fn drop(&mut self) {
        self.release_skip_promotion();
        let skip_hash = self.skip_key_hash.swap(0, Ordering::AcqRel);
        if skip_hash != 0 {
            clear_cs_unbuilt_skip_key(skip_hash);
        }
    }
}

mod eviction_queue;
use eviction_queue::*;

struct WantGuard<'a>(&'a Build);

impl Drop for WantGuard<'_> {
    fn drop(&mut self) {
        self.0.leave();
    }
}

/// Who waits for the pipeline, and the lower-priority workers currently building it.
#[derive(Default)]
struct Demand {
    /// binds waiting for it: a wait that ran out of its budget leaves (`Build::unwant`), one
    /// that saw the build end stays counted. `Build::wanted` is `waiters != 0`.
    waiters: u32,
    /// a submit counts among `waiters` before it gets to it (`want`, `need_by_submit`; left with
    /// the wait for it)
    ahead: bool,
    /// thread id of the preload worker (lowest priority) building it, 0 = none
    preload_thread: u32,
    /// thread id of the `NORMAL` pool worker (below-normal priority) building it, 0 = none
    normal_thread: u32,
    /// thread ids of `NORMAL` pool helpers (`queue_helper`) currently building pieces for it
    helper_threads: Vec<u32>,
}

thread_local! {
    /// what this worker is building
    static BUILDING: std::cell::RefCell<Option<Arc<Build>>> = const { std::cell::RefCell::new(None) };
    /// what evicted-pipeline restoration attempt this worker is currently running
    static RESTORING: std::cell::RefCell<Option<Arc<restoration::RestorationAttempt>>> = const { std::cell::RefCell::new(None) };
    /// this is one of the workers reserved for low-priority preload builds
    static PRELOAD_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// the workers this thread is one of, if a replacement takes its place while it is held up
    static POOL: std::cell::Cell<Option<&'static Pool>> = const { std::cell::Cell::new(None) };
}

thread_local! {
    /// when the build this thread runs (`run_build`) started
    static JOB_START: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
    /// the build this thread runs gave the driver a huge program (`note_huge`)
    static JOB_HUGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// a backlog worker's build: `(ahead, new_compute)` — `(true, true)` holds the single
    /// speculative `Backlog::compute` slot, `(false, true)` holds one `Backlog::spared` slot;
    /// `None` once another worker took this one's place (`build_parks`)
    static PRELOAD_STEP: std::cell::Cell<Option<(bool, bool)>> = const { std::cell::Cell::new(None) };
    /// explicit late-build override for off-pool workers (e.g. `dispatch_chain`'s `ucl-pso-whole`)
    static JOB_LATE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// speculative preload job deferred itself before driver compile (e.g. large direct mesh)
    static SPECULATIVE_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// replacement one-shot job stashed by a deferred speculative build when no Recipe exists
    static DEFERRED_JOB: std::cell::RefCell<Option<Job>> = const { std::cell::RefCell::new(None) };
}

/// This thread is a worker and one of the title's threads waits for what it is building (or
/// restoring): the build must not stand back for the title's sake (`real::big_compile_turn`).
pub(super) fn build_is_wanted() -> bool {
    BUILDING.with(|b| b.borrow().as_ref().is_some_and(|build| build.wanted.load(Ordering::Acquire)))
        || RESTORING.with(|r| {
            r.borrow()
                .as_ref()
                .is_some_and(|attempt| attempt.is_foreground() || attempt.is_blocked())
        })
}

/// This thread is a worker and at least one title thread is actively blocked waiting for
/// what it is building (`Build::blocked > 0`) or restoring (`RestorationAttempt::waiters > 0`):
/// strictly higher priority than merely `wanted`.
pub(super) fn build_is_blocked() -> bool {
    BUILDING.with(|b| b.borrow().as_ref().is_some_and(|build| build.blocked.load(Ordering::Acquire) > 0))
        || RESTORING.with(|r| r.borrow().as_ref().is_some_and(|attempt| attempt.is_blocked()))
}

/// Whether one of the title's threads waits for what this thread is doing, to be asked later and
/// from another thread: a worker's build or restoration as `build_is_wanted`; a thread that is
/// not UCL's is the title's own.
pub fn wanted_here() -> crate::gpu::recomp::dxc::Wanted {
    if let Some(build) = BUILDING.with(|b| b.borrow().clone()) {
        return Box::new(move || build.wanted.load(Ordering::Acquire));
    }
    if let Some(attempt) = RESTORING.with(|r| r.borrow().clone()) {
        return Box::new(move || attempt.is_foreground() || attempt.is_blocked());
    }
    let own = crate::state::boot().is_some() && !std::thread::current().name().is_some_and(|n| n.starts_with("ucl-"));
    Box::new(move || own)
}

/// The time since the build this thread runs started (None: it runs none): the driver compile
/// log says where a slow pipeline's time went before the driver got it.
pub(super) fn job_elapsed() -> Option<std::time::Duration> {
    JOB_START.with(|s| s.get()).map(|t| t.elapsed())
}

/// The build this thread runs gives the driver a huge program (`real::huge_pso_bytes`).
pub(super) fn note_huge() {
    JOB_HUGE.with(|h| h.set(true));
}

/// This thread is a worker building a pipeline a bind waited for and went on without
/// (`resolve_within`), or a background `ucl-pso-whole` worker (`with_late_build`): nobody waits
/// for it now, but the title's draws or dispatches with it are left out until it is built
/// (`real::huge_compile_turn`).
pub(super) fn build_is_late() -> bool {
    JOB_LATE.with(|l| l.get())
        || BUILDING.with(|b| b.borrow().as_ref().is_some_and(|build| build.late.load(Ordering::Acquire)))
}

/// Whether the current worker's build is a low-priority background replacement (`ucl-pso-whole`,
/// speculative/unused, spared image-only, or timed-out graphics) that should yield compile slots
/// to `slots.urgent` waiters. Actively-used non-spared compute builds that timed out their short
/// gameplay wait budget do NOT yield to unwanted graphics builds.
pub(super) fn build_yields_to_urgent() -> bool {
    if JOB_LATE.with(|l| l.get()) {
        return true;
    }
    BUILDING.with(|b| {
        b.borrow().as_ref().is_some_and(|build| {
            if !build.late.load(Ordering::Acquire) {
                return false;
            }
            let active_compute = build.is_compute()
                && build.used.load(Ordering::Relaxed)
                && !build.spared.load(Ordering::Acquire);
            !active_compute
        })
    })
}

/// RAII guard marking the current worker's `Build` as translating shaders via DXC.
pub(super) struct TranslateGuard(Option<Arc<Build>>);

impl Drop for TranslateGuard {
    fn drop(&mut self) {
        if let Some(build) = self.0.take() {
            build.timeline.note_translate_end_at(timeline_now_us());
        }
    }
}

/// Mark the current worker's `Build` as translating until the returned guard drops (no-op off workers).
pub(super) fn enter_translate() -> TranslateGuard {
    let build = BUILDING.with(|b| b.borrow().clone());
    if let Some(ref b) = build {
        b.timeline.note_translate_start_at(timeline_now_us());
    }
    TranslateGuard(build)
}

// These markers cover the otherwise invisible gap after translation and
// before driver admission. A later slot or completion must win over Drop.
pub(super) struct SetupGuard(Option<(Arc<Build>, BuildStage, BuildStage)>);

impl Drop for SetupGuard {
    fn drop(&mut self) {
        if let Some((build, stage, restore)) = self.0.take() {
            build.timeline.leave_if_current(stage, restore);
        }
    }
}

fn enter_setup(stage: BuildStage) -> SetupGuard {
    let build = BUILDING.with(|b| b.borrow().clone());
    SetupGuard(build.and_then(|build| {
        let old = build.timeline.live_stage();
        if matches!(old, BuildStage::Done | BuildStage::DriverCompiling | BuildStage::DriverSlotWait) {
            return None;
        }
        build.timeline.live_stage.compare_exchange(
            old as u8, stage as u8, Ordering::AcqRel, Ordering::Acquire,
        ).ok().map(|_| (build, stage, old))
    }))
}

pub(super) fn enter_root_lookup() -> SetupGuard {
    enter_setup(BuildStage::RootLookup)
}

pub(super) fn enter_root_signature() -> SetupGuard {
    enter_setup(BuildStage::RootSignature)
}

pub(super) fn enter_library_lookup() -> SetupGuard {
    enter_setup(BuildStage::LibraryLookup)
}

pub(super) fn enter_blob_lookup() -> SetupGuard {
    enter_setup(BuildStage::BlobLookup)
}

pub(super) fn enter_memory_probe() -> SetupGuard {
    enter_setup(BuildStage::MemoryProbe)
}

#[cfg(all(test, feature = "t-d3d12x-real"))]
#[test]
fn post_translate_markers_restore_parent_and_preserve_driver_progress() {
    let build = Arc::new(Build::new_keyed_kind(Box::new(|| 0), false, None, None, PipelineKind::Graphics));
    let before = BUILDING.with(|b| b.replace(Some(build.clone())));
    let _reset = RestoreBuilding(before);
    for _ in 0..2 {
        let tr = enter_translate();
        assert_eq!(build.live_stage(), BuildStage::Translating);
        drop(tr);
        assert_eq!(build.live_stage().as_str(), "pre_driver");
    }
    {
        let _lookup = enter_root_lookup();
        assert_eq!(build.live_stage().as_str(), "root_lookup");
        {
            let _create = enter_root_signature();
            assert_eq!(build.live_stage().as_str(), "root_signature");
        }
        assert_eq!(build.live_stage(), BuildStage::RootLookup);
    }
    assert_eq!(build.live_stage(), BuildStage::PreDriver);
    for (marker, name) in [(enter_library_lookup as fn() -> SetupGuard, "library_lookup"),
                           (enter_blob_lookup, "blob_lookup"), (enter_memory_probe, "memory_probe")] {
        let _step = marker();
        assert_eq!(build.live_stage().as_str(), name);
    }
    let tr = enter_translate();
    let blob = enter_blob_lookup();
    note_driver_slot_enter();
    drop(blob);
    drop(tr);
    assert_eq!(build.live_stage(), BuildStage::DriverSlotWait);
    build.timeline.set_stage(BuildStage::Done);
    drop(enter_root_signature());
    assert_eq!(build.live_stage(), BuildStage::Done);
}

/// Mark the current worker's `Build` as waiting on a driver compile slot/gate.
pub(super) fn note_driver_slot_enter() {
    BUILDING.with(|b| {
        if let Some(build) = b.borrow().as_ref() {
            build.timeline.note_driver_slot_enter_at(timeline_now_us());
        }
    });
}

/// Mark the current worker's `Build` as having exited a driver compile slot/gate with `seq`.
pub(super) fn note_driver_slot_exit(seq: u64) {
    BUILDING.with(|b| {
        if let Some(build) = b.borrow().as_ref() {
            build.timeline.note_driver_slot_exit_at(seq, timeline_now_us());
        }
    });
}

/// Mark the current worker's `Build` as entering D3D12 driver compilation.
pub(super) fn note_driver_compile_start() {
    BUILDING.with(|b| {
        if let Some(build) = b.borrow().as_ref() {
            build.timeline.note_driver_compile_start_at(timeline_now_us());
        }
    });
}

/// Mark the current worker's `Build` as exiting D3D12 driver compilation.
pub(super) fn note_driver_compile_end() {
    BUILDING.with(|b| {
        if let Some(build) = b.borrow().as_ref() {
            build.timeline.note_driver_compile_end_at(timeline_now_us());
        }
    });
}

/// Mark the current worker's `Build` as storing a compiled driver blob to disk.
pub(super) fn note_storing_blob() {
    BUILDING.with(|b| {
        if let Some(build) = b.borrow().as_ref() {
            build.timeline.note_storing_blob();
        }
    });
}

/// RAII guard marking the current worker's `Build` as actively executing inside D3D12
/// `Create*PipelineState` (past all compile-slot gates).
pub(super) struct InDriverGuard(Option<Arc<Build>>);

impl Drop for InDriverGuard {
    fn drop(&mut self) {
        if let Some(build) = self.0.take() {
            build.timeline.note_driver_compile_end_at(timeline_now_us());
            build.in_driver.fetch_sub(1, Ordering::AcqRel);
        } else {
            note_driver_compile_end();
        }
    }
}

/// Mark the current worker's `Build` as inside the driver until the returned guard drops
/// (no-op on title or off-pool threads).
pub(super) fn enter_driver_compile() -> InDriverGuard {
    let build = BUILDING.with(|b| b.borrow().clone());
    if let Some(ref b) = build {
        b.in_driver.fetch_add(1, Ordering::AcqRel);
    }
    note_driver_compile_start();
    InDriverGuard(build)
}

struct ActiveDriverCompileTrack {
    id: u64,
    kind: String,
    build_seq: u64,
    drv_seq: u64,
    record: u64,
    dxil_bytes: usize,
    started_us: u64,
    build: Option<Weak<Build>>,
}

static ACTIVE_DRIVER_COMPILES_COUNT: AtomicUsize = AtomicUsize::new(0);
static NEXT_ACTIVE_DRIVER_TRACK_ID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_DRIVER_COMPILE_REGISTRY: Mutex<Vec<ActiveDriverCompileTrack>> = Mutex::new(Vec::new());

pub(super) struct ActiveDriverTrackGuard {
    id: u64,
}

impl Drop for ActiveDriverTrackGuard {
    fn drop(&mut self) {
        let removed = {
            let mut reg = ACTIVE_DRIVER_COMPILE_REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
            reg.iter()
                .position(|e| e.id == self.id)
                .map(|pos| reg.swap_remove(pos))
        };
        drop(removed);
        ACTIVE_DRIVER_COMPILES_COUNT.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(super) fn enter_active_driver_compile(
    kind: &str,
    drv_seq: u64,
    record: Option<u64>,
    dxil_bytes: usize,
) -> ActiveDriverTrackGuard {
    let id = NEXT_ACTIVE_DRIVER_TRACK_ID.fetch_add(1, Ordering::Relaxed);
    let build = BUILDING.with(|b| b.borrow().clone());
    let build_seq = build.as_ref().map_or(0, |b| b.timeline.build_seq());
    let rec = record.filter(|&r| r != 0).unwrap_or_else(|| build.as_ref().map_or(0, |b| b.record));
    let started_us = timeline_now_us();
    ACTIVE_DRIVER_COMPILES_COUNT.fetch_add(1, Ordering::AcqRel);
    ACTIVE_DRIVER_COMPILE_REGISTRY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(ActiveDriverCompileTrack {
            id,
            kind: kind.to_string(),
            build_seq,
            drv_seq,
            record: rec,
            dxil_bytes,
            started_us,
            build: build.as_ref().map(Arc::downgrade),
        });
    ActiveDriverTrackGuard { id }
}

pub(super) fn active_driver_compiles() -> usize {
    ACTIVE_DRIVER_COMPILES_COUNT.load(Ordering::Acquire)
}

/// Run `f` with `build_is_late() == true` on the current thread, restoring the previous state on
/// return or unwind.
pub(super) fn with_late_build<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            JOB_LATE.with(|l| l.set(self.0));
        }
    }
    let prev = JOB_LATE.with(|l| l.replace(true));
    let _reset = Reset(prev);
    f()
}

/// This thread is a preload or backlog worker building a pipeline nobody has used yet (excluding
/// restoration attempts, which do not go through `run_build`'s speculative deferral path).
pub(super) fn build_is_speculative_preload() -> bool {
    BUILDING.with(|b| b.borrow().as_ref().is_some_and(|build| {
        !build.used.load(Ordering::Relaxed) && build.demand.lock().unwrap().preload_thread != 0
    }))
}

/// This thread is a preload or backlog worker building a pipeline nobody has used yet, or a
/// speculative restoration attempt nobody has promoted/waited on yet: its compile gives its turn
/// to any other (`real::big_compile_turn`).
pub(super) fn build_is_ahead() -> bool {
    build_is_speculative_preload()
        || RESTORING.with(|r| {
            r.borrow()
                .as_ref()
                .is_some_and(|attempt| !attempt.is_foreground() && !attempt.is_blocked())
        })
}

/// Signal that the current speculative preload job deferred itself before driver compilation so
/// `run_build` returns the pipeline cleanly to lazy state instead of marking it failed.
pub(super) fn mark_speculative_deferred() {
    SPECULATIVE_DEFERRED.with(|f| f.set(true));
}

pub(super) fn speculative_deferred() -> bool {
    SPECULATIVE_DEFERRED.with(|f| f.get())
}

pub(super) fn stash_deferred_job(job: Job) {
    DEFERRED_JOB.with(|slot| *slot.borrow_mut() = Some(job));
}

fn clear_speculative_deferred() {
    SPECULATIVE_DEFERRED.with(|f| f.set(false));
    DEFERRED_JOB.with(|slot| *slot.borrow_mut() = None);
}

fn take_speculative_deferred() -> (bool, Option<Job>) {
    let deferred = SPECULATIVE_DEFERRED.with(|f| f.replace(false));
    let job = DEFERRED_JOB.with(|slot| slot.borrow_mut().take());
    (deferred, job)
}

/// The build ahead on this thread waits for its pipeline's first use before its driver compile
/// (`real::huge_compile_turn`: no giant one is made ahead), which may never come. On a backlog
/// worker another worker starts in its place and the lane of new compute pipelines goes to the
/// next one (`Backlog::built`), so the backlog does not stand still behind it; this thread ends
/// after the build. (A normal worker's wait has main's `parked_for_big_compile` instead; on a
/// `ucl-pso-pre-*` worker this does nothing.)
pub(super) fn build_parks() {
    let Some((ahead, new_compute)) = PRELOAD_STEP.with(|s| s.take()) else { return };
    let Some(q) = preload_backlog() else { return };
    q.list.lock().unwrap().built(ahead, new_compute);
    q.cv.notify_one();
    spawn_backlog_worker(q);
}

#[cfg(test)]
thread_local! {
    static TEST_AFTER_DEFER_RETRY_NOW: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
struct AfterDeferRetryNowGuard(Option<Box<dyn FnOnce()>>);

#[cfg(test)]
impl Drop for AfterDeferRetryNowGuard {
    fn drop(&mut self) {
        TEST_AFTER_DEFER_RETRY_NOW.with(|h| *h.borrow_mut() = self.0.take());
    }
}

#[cfg(test)]
fn set_after_defer_retry_now_for_test(hook: impl FnOnce() + 'static) -> AfterDeferRetryNowGuard {
    let prev = TEST_AFTER_DEFER_RETRY_NOW.with(|h| h.borrow_mut().replace(Box::new(hook)));
    AfterDeferRetryNowGuard(prev)
}

static RUNNING_BUILDS: AtomicUsize = AtomicUsize::new(0);

struct RunningBuild<'a> {
    build: &'a Build,
    preload: bool,
    normal_pool: bool,
}

impl<'a> RunningBuild<'a> {
    fn enter(build: &'a Build, preload: bool, normal_pool: bool) -> Self {
        RUNNING_BUILDS.fetch_add(1, Ordering::AcqRel);
        Self { build, preload, normal_pool }
    }
}

impl Drop for RunningBuild<'_> {
    fn drop(&mut self) {
        if self.preload || self.normal_pool {
            // (under the lock: `want` does not raise this thread after it)
            let mut demand = self.build.demand.lock().unwrap();
            if self.preload {
                demand.preload_thread = 0;
                unsafe {
                    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
                    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
                }
            } else {
                demand.normal_thread = 0;
                workers::set_normal_worker_priority();
            }
        }
        BUILDING.with(|b| *b.borrow_mut() = None);
        RUNNING_BUILDS.fetch_sub(1, Ordering::AcqRel);
    }
}

struct RestoreBuilding(Option<Arc<Build>>);

impl Drop for RestoreBuilding {
    fn drop(&mut self) {
        BUILDING.with(|b| *b.borrow_mut() = self.0.take());
    }
}

struct RestoreRestoring(Option<Arc<restoration::RestorationAttempt>>);

impl Drop for RestoreRestoring {
    fn drop(&mut self) {
        RESTORING.with(|r| *r.borrow_mut() = self.0.take());
    }
}

/// Run `f` with `RESTORING` bound to `attempt` on the current worker thread, restoring any
/// previous restoration context on return or unwind without mutating the completed `Build`.
fn with_restoration_attempt<R>(
    attempt: Arc<restoration::RestorationAttempt>,
    f: impl FnOnce() -> R,
) -> R {
    let prev = RESTORING.with(|r| r.replace(Some(attempt)));
    let _restore = RestoreRestoring(prev);
    f()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RunBuildOutcome {
    Completed,
    Deferred,
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    if let Some(message) = payload.downcast_ref::<&str>() {
        message
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.as_str()
    } else {
        "unknown panic"
    }
}

/// Run a pipeline job without letting one bad shader strand every waiter on its shared build.
fn run_job(job: Job) -> usize {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)) {
        Ok(real) => real,
        Err(payload) => {
            crate::xlog_error!("D3D12.X: panic while building pipeline: {}", panic_message(payload.as_ref()));
            0
        }
    }
}

/// A worker's pipeline build (`preload`: lowest-priority worker; `normal_pool`: opt-in
/// below-normal `NORMAL` worker when `UCL_PSO_NORMAL_BELOW_NORMAL=1` — both boost to
/// `THREAD_PRIORITY_NORMAL` while `build.wanted` is true).
#[cfg(test)]
fn run_build(build: &Arc<Build>, job: Job) -> RunBuildOutcome {
    run_build_with_sent(build, job, false)
}

fn run_build_with_sent(build: &Arc<Build>, job: Job, was_sent_queued: bool) -> RunBuildOutcome {
    run_build_inner(build, job, was_sent_queued, true)
}

fn run_build_inner(
    build: &Arc<Build>,
    mut job: Job,
    was_sent_queued: bool,
    mut allow_defer: bool,
) -> RunBuildOutcome {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetCurrentThreadId, SetThreadPriority, THREAD_PRIORITY_NORMAL};
    loop {
        // Free the queued skip-promotion slot immediately once a worker starts building this PSO,
        // while keeping its `wanted` demand active until `complete()` / `Drop`.
        build.release_skip_promotion_slot();
        let preload = PRELOAD_WORKER.get();
        let normal_pool = !preload && workers::is_normal_pool() && workers::normal_below_normal_enabled();
        clear_speculative_deferred();
        BUILDING.with(|b| *b.borrow_mut() = Some(build.clone()));
        build.note_dequeue();
        if preload || normal_pool {
            let mut d = build.demand.lock().unwrap();
            let tid = unsafe { GetCurrentThreadId() };
            if preload {
                d.preload_thread = tid;
            } else {
                d.normal_thread = tid;
            }
            if build.wanted.load(Ordering::Acquire) {
                unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL) };
            }
        }
        let real = {
            let _running = RunningBuild::enter(build, preload, normal_pool);
            run_timed_job(build, job)
        };
        let (deferred, stashed_job) = take_speculative_deferred();
        if real == 0 && deferred && allow_defer {
            let retry_job = stashed_job.or_else(|| build.recipe.as_ref().map(|r| r.initial_job()));
            if let Some(retry_job) = retry_job {
                match workers::try_defer_speculative_build(build, retry_job, was_sent_queued) {
                    workers::DeferOutcome::Deferred => return RunBuildOutcome::Deferred,
                    workers::DeferOutcome::RetryNow(next_job) => {
                        #[cfg(test)]
                        if let Some(hook) = TEST_AFTER_DEFER_RETRY_NOW.with(|h| h.borrow_mut().take()) {
                            hook();
                        }
                        if build.orphan.load(Ordering::Acquire) {
                            finalize_orphaned_job(build, next_job);
                            return RunBuildOutcome::Deferred;
                        }
                        job = next_job;
                        allow_defer = false;
                        continue;
                    }
                }
            }
        }
        complete(build, real);
        return RunBuildOutcome::Completed;
    }
}

/// `run_job` for `build`: when it started and whether its program was huge are noted for the logs
/// (`job_elapsed`, `note_huge`; the pipeline line counts huge lazy builds).
fn run_timed_job(build: &Build, job: Job) -> usize {
    JOB_START.with(|s| s.set(Some(std::time::Instant::now())));
    JOB_HUGE.with(|h| h.set(false));
    let real = run_job(job);
    JOB_START.with(|s| s.set(None));
    if JOB_HUGE.with(|h| h.replace(false)) {
        build.huge.store(true, Ordering::Relaxed);
    }
    real
}

static PRESSURE_CLOCK_SECS: AtomicU64 = AtomicU64::new(0);

pub(super) fn pressure_clock_secs() -> u64 {
    PRESSURE_CLOCK_SECS.load(Ordering::Relaxed)
}

pub(crate) fn update_pressure_clock_secs(secs: u64) {
    PRESSURE_CLOCK_SECS.fetch_max(secs, Ordering::Relaxed);
}

pub(super) fn evict_graphics_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_PSO_EVICT_GRAPHICS").map_or(true, |v| v.trim() != "0"))
}

impl Build {
    fn is_evictable(&self) -> bool {
        self.kind == PipelineKind::Compute
            || (self.kind == PipelineKind::Graphics && self.evictable_graphics.load(Ordering::Acquire))
    }

    fn new(job: Job, sent: bool) -> Self {
        Self::new_keyed_kind(job, sent, None, None, PipelineKind::Unknown)
    }

    #[cfg(test)]
    fn new_keyed(
        job: Job,
        sent: bool,
        compute_key: Option<Arc<super::real::compute_build_key::ComputeBuildKey>>,
        recipe: Option<Recipe>,
    ) -> Self {
        Self::new_keyed_kind(job, sent, compute_key, recipe, PipelineKind::Unknown)
    }

    fn new_keyed_kind(
        job: Job,
        sent: bool,
        compute_key: Option<Arc<super::real::compute_build_key::ComputeBuildKey>>,
        recipe: Option<Recipe>,
        kind: PipelineKind,
    ) -> Self {
        let build_seq = NEXT_BUILD_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        Self {
            timeline: BuildTimeline::new(build_seq),
            kind,
            compute_key,
            recipe,
            job: Mutex::new(Some(job)),
            sent: std::sync::atomic::AtomicBool::new(sent),
            paused_preload: AtomicBool::new(false),
            tracked: AtomicBool::new(false),
            queue_state: AtomicU8::new(QUEUE_IDLE),
            real: AtomicUsize::new(0),
            one_shot_generation: Mutex::new(None),
            last_use_frame: AtomicU64::new(super::present::presents()),
            completed_frame: AtomicU64::new(0),
            last_use_secs: AtomicU64::new(pressure_clock_secs()),
            completed_secs: AtomicU64::new(0),
            evicted_at_secs: AtomicU64::new(0),
            restored_once: AtomicBool::new(false),
            evictable_graphics: AtomicBool::new(false),
            eviction_timestamp_access: AtomicUsize::new(0),
            candidate_queued: AtomicBool::new(false),
            eviction: Mutex::new(None),
            completed: AtomicBool::new(false),
            done: Mutex::new(false),
            cv: Condvar::new(),
            orphan: Default::default(),
            owners: AtomicUsize::new(1),
            wanted: AtomicBool::new(false),
            blocked: AtomicUsize::new(0),
            by_submit: AtomicBool::new(false),
            demand: Default::default(),
            queued: Mutex::new(None),
            queued_token: AtomicU64::new(0),
            queued_required: AtomicBool::new(false),
            queued_ticket: Mutex::new(None),
            helpers: Default::default(),
            record: 0,
            lazy: false,
            used: AtomicBool::new(false),
            late: AtomicBool::new(false),
            spared: AtomicBool::new(false),
            in_driver: AtomicU32::new(0),
            huge: AtomicBool::new(false),
            warned: AtomicBool::new(false),
            first_skip_ms: AtomicU64::new(0),
            skip_key_hash: AtomicU64::new(0),
            skip_promoted: AtomicU8::new(SKIP_PROMO_NONE),
            cs_skip_frames: AtomicU32::new(0),
            cs_last_skip_frame: AtomicU64::new(u64::MAX),
            cs_rescue_waited: AtomicBool::new(false),
            warm: Mutex::new(None),
            #[cfg(test)]
            failed_recorded: AtomicBool::new(false),
        }
    }

    fn release_skip_promotion_slot(&self) {
        if self
            .skip_promoted
            .compare_exchange(SKIP_PROMO_QUEUED, SKIP_PROMO_RUNNING, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            SKIP_PROMOTED_ACTIVE.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn release_skip_promotion(&self) {
        match self.skip_promoted.swap(SKIP_PROMO_NONE, Ordering::AcqRel) {
            SKIP_PROMO_QUEUED => {
                self.unwant();
                SKIP_PROMOTED_ACTIVE.fetch_sub(1, Ordering::AcqRel);
            }
            SKIP_PROMO_RUNNING => {
                self.unwant();
            }
            _ => {}
        }
    }

    fn is_in_driver(&self) -> bool {
        self.in_driver.load(Ordering::Acquire) != 0
    }

    fn skip_age_secs(&self) -> u64 {
        let now_ms = pso_monotonic_ms();
        let first_ms = match self.first_skip_ms.compare_exchange(
            0,
            now_ms,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => now_ms,
            Err(prev) => prev,
        };
        now_ms.saturating_sub(first_ms) / 1000
    }

    fn record_cs_skip_frame(&self, frame: u64) -> u32 {
        let prev = self.cs_last_skip_frame.swap(frame, Ordering::AcqRel);
        if prev != frame {
            self.cs_skip_frames.fetch_add(1, Ordering::AcqRel) + 1
        } else {
            self.cs_skip_frames.load(Ordering::Acquire)
        }
    }

    /// What the submit that made the build knows of it: made by a lazy submit, the compute
    /// pipeline's console program (`record`, 0: not known) and its translation ahead (`warm`).
    fn with_submit(mut self, lazy: bool, record: u64, warm: Option<Warm>) -> Self {
        self.lazy = lazy;
        self.record = record;
        self.warm = Mutex::new(warm);
        self
    }

    fn note_queued_in(&self, counter: &AtomicUsize) {
        if self.tracked.load(Ordering::Acquire) {
            // Publish the count before ACTIVE: completion may run as soon as the queue accepts
            // the job and must never subtract an entry which has not been added yet.
            counter.fetch_add(1, Ordering::Relaxed);
            if !mark_queued(&self.queue_state) {
                counter.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    fn note_queued(&self) {
        self.note_queued_in(&QUEUED_BUILDS);
    }

    /// Release this build's `QUEUED_BUILDS` slot (`QUEUE_ACTIVE -> QUEUE_IDLE`) when a ranked
    /// preload is paused under memory pressure, so paused or cap-evicted preloads never pin
    /// `CompilePhase::Idle`. Returns `true` iff this call transitioned `ACTIVE -> IDLE`.
    fn note_paused_queued_in(&self, counter: &AtomicUsize) -> bool {
        if mark_queue_idle(&self.queue_state) {
            counter.fetch_sub(1, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    fn note_paused_queued(&self) -> bool {
        self.note_paused_queued_in(&QUEUED_BUILDS)
    }

    fn finish_queued_in(&self, counter: &AtomicUsize) {
        if mark_queue_done(&self.queue_state) {
            counter.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn finish_queued(&self) {
        self.finish_queued_in(&QUEUED_BUILDS);
    }

    #[inline]
    fn live_stage(&self) -> BuildStage {
        self.timeline.live_stage()
    }

    #[inline]
    fn note_enqueue(&self) {
        self.timeline.note_enqueue_at(timeline_now_us());
    }

    #[inline]
    fn note_dequeue(&self) {
        self.timeline.note_dequeue_at(timeline_now_us());
    }

    #[inline]
    fn note_complete(&self) {
        self.timeline.note_complete_at(timeline_now_us());
    }

    /// Publish terminal state after the caller has installed the result while holding `done`.
    /// The release flag is observational only; waiters and exact owner transitions keep using
    /// the mutex so the condvar predicate and generation lifetime cannot be separated.
    fn publish_completed(&self, mut done: std::sync::MutexGuard<'_, bool>) {
        debug_assert!(!*done);
        *done = true;
        self.finish_queued();
        self.completed.store(true, Ordering::Release);
        self.note_complete();
        self.cv.notify_all();
    }

    /// Clear the stored `queued` handle together with its generation token and any promoted
    /// required-build ticket while the caller holds `self.queued`.
    fn clear_queued_slot(&self, queued: &mut Option<JobHandle>) -> Option<JobHandle> {
        self.queued_token.store(0, Ordering::Release);
        self.queued_required.store(false, Ordering::Release);
        let dropped_ticket = self
            .queued_ticket
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let handle = queued.take();
        drop(dropped_ticket);
        handle
    }

    /// Clear `queued`, `queued_token`, and `queued_ticket` only if `queued_token` still matches
    /// `token` (so a deferred/paused job's cleanup can never disturb a newly submitted job).
    fn clear_queued_if_token(&self, token: u64) {
        if token == 0 {
            return;
        }
        let dropped_ticket = {
            let mut queued = self.queued.lock().unwrap_or_else(|e| e.into_inner());
            if self.queued_token.load(Ordering::Acquire) == token {
                self.queued_token.store(0, Ordering::Release);
                self.queued_required.store(false, Ordering::Release);
                queued.take();
                self.queued_ticket
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
            } else {
                None
            }
        };
        drop(dropped_ticket);
    }

    fn promote(&self, priority: Priority) {
        let mut queued = self.queued.lock().unwrap();
        if queued.is_none() {
            return;
        }
        if priority < Priority::BoundSoon {
            if let Some(job) = queued.as_ref() {
                let _ = job.promote(priority);
            }
            return;
        }
        if self.queued_required.load(Ordering::Acquire) {
            // Already admitted as foreground/required work (already holds its enqueue or
            // prior promotion ticket): allow priority escalation even during warm cutoff
            // without acquiring a duplicate second ticket.
            if let Some(job) = queued.as_ref() {
                let _ = job.promote(priority);
            }
            return;
        }
        if is_warm_cutoff() {
            // Sealed under warm-mode cutoff: never upgrade an unstarted speculative/preload
            // job into new foreground work; cancel it if still queued, or let an already
            // running job finish cleanly.
            if queued.as_ref().is_some_and(JobHandle::cancel) {
                let _ = self.clear_queued_slot(&mut queued);
                let _ = self.note_paused_queued();
                self.sent.store(false, Ordering::SeqCst);
            }
            return;
        }
        let token = self.queued_token.load(Ordering::Acquire);
        let ticket = acquire_promoted_ticket();
        if is_warm_cutoff() {
            // Dekker re-check: `acquire_promoted_ticket()` incremented tickets (`SeqCst`)
            // before checking `WARM_CUTOFF` (`SeqCst`), closing any promotion/idle race.
            if queued.as_ref().is_some_and(JobHandle::cancel) {
                let _ = self.clear_queued_slot(&mut queued);
                let _ = self.note_paused_queued();
                self.sent.store(false, Ordering::SeqCst);
            }
            return;
        }
        let active = queued
            .as_ref()
            .is_some_and(|job| job.promote(priority) || job.status() == JobStatus::Running);
        if token != 0 && active {
            self.queued_required.store(true, Ordering::Release);
            let mut slot = self.queued_ticket.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_none_or(|(t, _)| *t != token) {
                *slot = Some((token, ticket));
            }
        }
    }

    fn cancel_queued(&self) {
        let mut queued = self.queued.lock().unwrap();
        self.queued_token.store(0, Ordering::Release);
        self.queued_required.store(false, Ordering::Release);
        let dropped_ticket = self
            .queued_ticket
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(job) = queued.take() {
            let _ = job.cancel();
        }
        drop(queued);
        drop(dropped_ticket);
    }

    /// One of the title's threads waits for it from now on: the worker building it goes on, at a
    /// normal priority, and before that it goes ahead of the builds nobody stands still for. A
    /// wait that ends leaves with `leave` (prefer [`Self::want_guard`] so demand counters balance
    /// across completion, failure, timeout, orphan, and unwind).
    fn want(self: &Arc<Self>) {
        self.add_waiter(&mut self.demand.lock().unwrap());
        // (before the promotions: `schedule`, `queue_helper` and `leave` look at it under the locks
        // of what is queued)
        self.blocked.fetch_add(1, Ordering::AcqRel);
        self.wanted_now(Priority::Blocking);
        for helper in self.helpers.lock().unwrap().iter() {
            let _ = helper.promote(Priority::Blocking);
        }
    }

    /// RAII wrapper around [`Self::want`] / [`Self::leave`] so `blocked`, `demand.waiters`, and
    /// `wanted` always balance when a wait ends.
    fn want_guard(self: &Arc<Self>) -> WantGuard<'_> {
        self.want();
        WantGuard(self)
    }

    /// What a new waiter starts besides its count (not under the `demand` lock: `promote` takes
    /// the queue's). If a preload worker concurrently paused this build back to lazy state under
    /// memory pressure, `promote` synchronizes with `self.queued` and we immediately re-schedule
    /// it on the normal workers so a blocking waiter can never strand on a paused preload.
    fn wanted_now(self: &Arc<Self>, priority: Priority) {
        if !is_warm_cutoff() {
            let _ = start_normal_workers();
        }
        self.promote(priority);
        if self.paused_preload.swap(false, Ordering::AcqRel)
            && !self.completed.load(Ordering::Acquire)
            && !self.orphan.load(Ordering::Acquire)
        {
            schedule(self, priority, false, None);
        }
    }

    /// A wait (`want`) ran out of its budget. With the last one the build's place ahead of the
    /// others goes too: it is as any other the title uses.
    fn leave(&self) {
        self.blocked.fetch_sub(1, Ordering::AcqRel);
        let queued = self.queued.lock().unwrap();
        if !self.blocks() {
            if let Some(job) = queued.as_ref() {
                let target = if self.is_compute() {
                    Priority::Foreground
                } else {
                    Priority::BoundSoon
                };
                let _ = job.lower(target);
            }
        }
        drop(queued);
        let helpers = self.helpers.lock().unwrap();
        if !self.blocks() {
            for helper in helpers.iter() {
                let _ = helper.lower(Priority::BoundSoon);
            }
        }
        drop(helpers);
        self.unwant();
    }

    /// One of the title's threads stands still until it is built.
    fn blocks(&self) -> bool {
        self.blocked.load(Ordering::Acquire) != 0
    }

    /// (under the `demand` lock)
    fn add_waiter(&self, d: &mut Demand) {
        d.waiters += 1;
        if d.waiters == 1 {
            self.wanted.store(true, Ordering::Release);
            Self::set_priority(d, true);
        }
    }

    /// A bind that waited for it ran out of its budget and goes on without it: when nobody else
    /// waits, the build is no longer wanted – back at its worker's background priority and
    /// behind the huge-pipeline gate as an unwanted one (`real::big_compile_turn`): it waits for
    /// free commit and for the unwanted slots, where a wanted build skips the commit wait and has
    /// more slots, and many of those at once ran the process out of commit. (A job already
    /// promoted to `Foreground` keeps its place in the queue; `leave` takes back `Blocking`.)
    fn unwant(&self) {
        let mut d = self.demand.lock().unwrap();
        d.waiters = d.waiters.saturating_sub(1);
        if d.waiters == 0 {
            self.wanted.store(false, Ordering::Release);
            Self::set_priority(&d, false);
        }
    }

    /// The wait that ran out of its budget was the one a submit had counted ahead (`want`): that
    /// one leaves too.
    fn unwant_ahead(&self) {
        let ahead = std::mem::take(&mut self.demand.lock().unwrap().ahead);
        if ahead {
            self.unwant();
        }
    }

    /// Adjust every lower-priority worker currently building this pipeline (preload worker,
    /// `NORMAL` pool worker, and any `NORMAL` piece helpers) to `THREAD_PRIORITY_NORMAL` while
    /// wanted, or back to each pool's background priority when unwanted (under the `demand` lock:
    /// workers do not end their build meanwhile).
    fn set_priority(d: &Demand, wanted: bool) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{
            OpenThread, SetThreadPriority, THREAD_PRIORITY, THREAD_PRIORITY_BELOW_NORMAL,
            THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_NORMAL, THREAD_SET_LIMITED_INFORMATION,
        };
        let apply = |tid: u32, priority: THREAD_PRIORITY| {
            if tid == 0 {
                return;
            }
            unsafe {
                let h = OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, tid);
                if !h.is_null() {
                    SetThreadPriority(h, priority);
                    CloseHandle(h);
                }
            }
        };
        apply(d.preload_thread, if wanted { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_LOWEST });
        let normal_prio = if wanted { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_BELOW_NORMAL };
        apply(d.normal_thread, normal_prio);
        for &tid in &d.helper_threads {
            apply(tid, normal_prio);
        }
    }
}

impl Build {
    fn is_compute(&self) -> bool {
        matches!(self.kind, PipelineKind::Compute | PipelineKind::ConsoleListCompute)
    }

    /// Nobody has taken it yet: not sent to the workers (a bind wants it: they build it), not
    /// released, not being built.
    fn unclaimed(&self) -> bool {
        !self.sent.load(Ordering::Acquire) && self.untaken()
    }

    /// Not released and not being built (sent or not).
    fn untaken(&self) -> bool {
        !self.orphan.load(Ordering::Acquire) && self.job.lock().unwrap().is_some()
    }
}

fn mark_queued(state: &AtomicU8) -> bool {
    state.compare_exchange(QUEUE_IDLE, QUEUE_ACTIVE, Ordering::AcqRel, Ordering::Acquire).is_ok()
}

fn mark_queue_idle(state: &AtomicU8) -> bool {
    state.compare_exchange(QUEUE_ACTIVE, QUEUE_IDLE, Ordering::AcqRel, Ordering::Acquire).is_ok()
}

fn mark_queue_done(state: &AtomicU8) -> bool {
    state.swap(QUEUE_DONE, Ordering::AcqRel) == QUEUE_ACTIVE
}

impl Pending {
    fn note_use(&self) {
        self.note_use_at(super::present::presents());
    }

    fn note_use_at(&self, frame: u64) {
        // SeqCst Dekker handoff with preload pause (`workers::try_pause_preload_with`): publish
        // `used = true` before any lock-free `sent.swap(true, SeqCst)` in spared `resolve_pending`
        // or `resolve_spared`.
        self.build.used.store(true, Ordering::SeqCst);
        if super::memory_report::enabled() || self.build.recipe.is_some() {
            let _writer = self.build.eviction_timestamp_writer();
            self.build.last_use_frame.fetch_max(frame, Ordering::Relaxed);
            self.build.last_use_secs.fetch_max(pressure_clock_secs(), Ordering::Relaxed);
        }
        let event = super::pso_manifest::Event::Use {
            key: self.key,
            compute: self.compute,
            ready: self.build.real.load(Ordering::Acquire) != 0,
            recipe: match self.manifest_recipe.load(Ordering::Acquire) { 0 => None, key => Some(key) },
        };
        if self.key != 0 && super::pso_manifest::note_first(&self.used, event) {
            if self.track_used {
                used_pipelines::note(self.key);
                let on_use = self.on_use.lock().unwrap().take();
                if let Some(f) = on_use {
                    f();
                }
            }
        }
    }

    /// Record use of an exactly owned resident generation. The timestamp is published before
    /// its weak eviction identity, so a concurrent policy turn either observes the new age or
    /// is forced to abort by final timestamp validation.
    fn note_resident_use(&self) {
        self.note_resident_use_on(super::present::presents(), eviction_candidates());
    }

    fn note_resident_use_on<const N: usize>(
        &self, frame: u64, candidates: &CandidateQueue<Build, N>,
    ) {
        self.note_use_at(frame);
        if self.build.recipe.is_some() {
            note_eviction_candidate_identity_on(&self.build, candidates);
        }
    }
}

const EVICTION_TIMESTAMP_CLAIM: usize = 1usize << (usize::BITS - 1);

struct EvictionTimestampWriter<'a>(&'a AtomicUsize);
struct EvictionTimestampClaim<'a>(&'a AtomicUsize);

impl Drop for EvictionTimestampWriter<'_> {
    fn drop(&mut self) { self.0.fetch_sub(1, Ordering::Release); }
}

impl Drop for EvictionTimestampClaim<'_> {
    fn drop(&mut self) { self.0.store(0, Ordering::Release); }
}

impl Build {
    fn eviction_timestamp_writer(&self) -> EvictionTimestampWriter<'_> {
        loop {
            let readers = self.eviction_timestamp_access.load(Ordering::Acquire);
            if readers & EVICTION_TIMESTAMP_CLAIM == 0 && readers != EVICTION_TIMESTAMP_CLAIM - 1
                && self.eviction_timestamp_access.compare_exchange_weak(
                    readers, readers + 1, Ordering::Acquire, Ordering::Relaxed,
                ).is_ok() {
                return EvictionTimestampWriter(&self.eviction_timestamp_access);
            }
            std::thread::yield_now();
        }
    }

    fn claim_eviction_timestamps(&self) -> EvictionTimestampClaim<'_> {
        loop {
            let readers = self.eviction_timestamp_access.load(Ordering::Acquire);
            if readers & EVICTION_TIMESTAMP_CLAIM == 0
                && self.eviction_timestamp_access.compare_exchange_weak(
                    readers, readers | EVICTION_TIMESTAMP_CLAIM, Ordering::AcqRel, Ordering::Acquire,
                ).is_ok() {
                while self.eviction_timestamp_access.load(Ordering::Acquire) != EVICTION_TIMESTAMP_CLAIM {
                    std::thread::yield_now();
                }
                return EvictionTimestampClaim(&self.eviction_timestamp_access);
            }
            std::thread::yield_now();
        }
    }
}

const PENDING_SHARDS: usize = 64;

/// Title-visible stand-in address → its build. Bind resolution is called by every recording
/// thread, so unrelated pipelines must not queue on one process-wide map lock.
struct PendingRegistry<V> {
    shards: [Mutex<Option<HashMap<usize, V>>>; PENDING_SHARDS],
}

impl<V> PendingRegistry<V> {
    const fn new() -> Self {
        Self { shards: [const { Mutex::new(None) }; PENDING_SHARDS] }
    }

    fn insert(&self, key: usize, value: V) -> Option<V> {
        self.shards[pending_shard_index(key)].lock().unwrap().get_or_insert_with(HashMap::new).insert(key, value)
    }

    fn remove(&self, key: usize) -> Option<V> {
        self.shards[pending_shard_index(key)].lock().unwrap().as_mut().and_then(|map| map.remove(&key))
    }
}

impl<V: Clone> PendingRegistry<V> {
    fn get(&self, key: usize) -> Option<V> {
        self.shards[pending_shard_index(key)].lock().unwrap().as_ref()?.get(&key).cloned()
    }
}

#[inline]
fn pending_shard_index(key: usize) -> usize {
    let mut mixed = (key >> 4).wrapping_mul(0x9E37_79B1);
    mixed ^= mixed >> 16;
    mixed & (PENDING_SHARDS - 1)
}

static PENDING: PendingRegistry<Arc<Pending>> = PendingRegistry::new();

const IN_FLIGHT_SHARDS: usize = 64;
type ComputeBuildKey = super::real::compute_build_key::ComputeBuildKey;

/// Equal compute requests share only while their build is in flight. Weak values do not retain
/// completed builds; terminal removal normally releases their keys, while a dead weak left by an
/// interrupted lifecycle is cleaned when its exact key is next encountered. Independent keys do
/// not queue on one process-wide lock.
struct InFlightRegistry {
    shards: [Mutex<Option<HashMap<Arc<ComputeBuildKey>, Weak<Build>>>>; IN_FLIGHT_SHARDS],
}

impl InFlightRegistry {
    const fn new() -> Self {
        Self { shards: [const { Mutex::new(None) }; IN_FLIGHT_SHARDS] }
    }

    fn shard(&self, key: &ComputeBuildKey) -> &Mutex<Option<HashMap<Arc<ComputeBuildKey>, Weak<Build>>>> {
        &self.shards[in_flight_shard_index(key)]
    }

    /// Remove only this exact build. A late completion must not remove a replacement for the key.
    fn remove_exact(&self, key: &ComputeBuildKey, build: &Weak<Build>, on_removed: impl FnOnce()) -> bool {
        let removed = {
            let mut shard = self.shard(key).lock().unwrap();
            let Some(builds) = shard.as_mut() else { return false };
            if builds.get(key).is_some_and(|registered| Weak::ptr_eq(registered, build)) {
                on_removed();
                builds.remove_entry(key)
            } else {
                None
            }
        };
        let found = removed.is_some();
        drop(removed);
        found
    }
}

#[inline]
fn in_flight_shard_index(key: &ComputeBuildKey) -> usize {
    // DefaultHasher::new has fixed keys, unlike HashMap's randomized builder. Hash the canonical
    // key once so every equal request selects the same shard before the map performs full equality.
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut hasher);
    hasher.finish() as usize & (IN_FLIGHT_SHARDS - 1)
}

static IN_FLIGHT: InFlightRegistry = InFlightRegistry::new();

mod pressure;
use pressure::*;
pub(crate) use pressure::{HostRamSample, observe_pressure_turn, pressure_sampling_enabled};

mod eviction_ledger;
use eviction_ledger::*;

mod rehydrate_receipts;
use rehydrate_receipts::*;

mod restoration;
use restoration::*;

fn forget_in_flight(build: &Arc<Build>) {
    let Some(key) = &build.compute_key else { return };
    let build = Arc::downgrade(build);
    IN_FLIGHT.remove_exact(key, &build, || COALESCING.finished(1));
}

fn complete(build: &Arc<Build>, real: usize) {
    // Release any skip-promotion slot immediately so another skipped compute PSO can advance.
    build.release_skip_promotion();
    // (its translation ahead is of no use now: what it holds goes)
    drop(build.warm.lock().unwrap().take());
    note_build_completion();
    if real == 0 {
        FAILED.fetch_add(1, Ordering::Relaxed);
        #[cfg(test)]
        build.failed_recorded.store(true, Ordering::Release);
    } else {
        BUILT.fetch_add(1, Ordering::Relaxed);
        if build.lazy {
            LAZY_BUILT.fetch_add(1, Ordering::Relaxed);
            if !build.used.load(Ordering::Relaxed) {
                LAZY_AHEAD.fetch_add(1, Ordering::Relaxed);
            }
            if build.huge.load(Ordering::Relaxed) {
                LAZY_HUGE.fetch_add(1, Ordering::Relaxed);
            }
        }
        let _writer = build.eviction_timestamp_writer();
        build.completed_frame.store(super::present::presents(), Ordering::Relaxed);
        build.completed_secs.store(pressure_clock_secs(), Ordering::Relaxed);
        if build.kind == PipelineKind::Graphics && evict_graphics_enabled() {
            let evictable = super::real::is_translated_graphics(real)
                && super::real::two_pass_of_exact(real).is_none()
                && !super::real::is_direct_mesh_exact(real);
            build.evictable_graphics.store(evictable, Ordering::Release);
        }
    }
    let (orphan, replaced_generation) = {
        let done = build.done.lock().unwrap();
        let orphan = build.orphan.load(Ordering::Acquire);
        let mut replaced_generation = None;
        if !orphan {
            if real != 0 {
                if let Some(recipe) = &build.recipe {
                    replaced_generation = recipe.publish(real).1;
                }
            } else if let Some(recipe) = &build.recipe {
                recipe.mark_failed();
            }
            build.real.store(real, Ordering::Release);
        }
        build.publish_completed(done);
        (orphan, replaced_generation)
    };
    // Close any concurrent skip-promotion that snuck in before `publish_completed` set `completed`.
    if build.skip_promoted.load(Ordering::Acquire) != SKIP_PROMO_NONE {
        build.release_skip_promotion();
    }
    let skip_hash = build.skip_key_hash.swap(0, Ordering::AcqRel);
    if skip_hash != 0 {
        clear_cs_unbuilt_skip_key(skip_hash);
    }
    // outside `done`: a pipeline Release override can re-enter pipeline bookkeeping
    drop(replaced_generation);
    if orphan {
        release(real);
    } else if real != 0
        && build.recipe.is_some()
        && build.tracked.load(Ordering::Acquire)
        && pressure_policy_mode().is_some()
        && build.is_evictable()
    {
        // Journal newly completed tracked pipelines (including preloaded / build-ahead ones that
        // have never been bound) so host-RAM/VRAM pressure can reclaim idle preloads too.
        note_eviction_candidate_identity(build);
    }
    forget_in_flight(build);
}

/// Result shared by callers that requested the same overlapping recipe rebuild.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RebuildResult {
    NotReady,
    Failed,
    Abandoned,
    Published { generation: u64 },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RebuildRequest {
    Queued,
    Coalesced,
    NotReady,
    Abandoned,
    Unavailable,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RehydrateRequest {
    Queued,
    Coalesced,
    NotReady,
    Abandoned,
    Resident,
    Unavailable,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EvictResult {
    Evicted { generation: u64 },
    NotReady,
    Active,
    Abandoned,
    Unavailable,
    NotResident,
}

/// Detach both owners of the current native generation. This remains deliberately uncalled until
/// a policy and a nonblocking rehydration path choose the correctness/performance tradeoff after
/// eviction. Exact recording and receipt pins independently keep the detached generation alive.
#[allow(dead_code)]
fn try_evict_current(build: &Build) -> EvictResult {
    if !build.completed.load(Ordering::Acquire) {
        return EvictResult::NotReady;
    }
    let done = build.done.lock().unwrap();
    if !*done {
        return EvictResult::NotReady;
    }
    if build.owners.load(Ordering::Acquire) == 0 || build.orphan.load(Ordering::Acquire) {
        return EvictResult::Abandoned;
    }
    let Some(recipe) = build.recipe.as_ref() else { return EvictResult::Unavailable };
    // Keep the rebuild turn reserved through the raw-owner swap. Every rebuild reservation takes
    // this lock, and publication takes `done`, so neither transition can cross this one.
    let rebuild = recipe.0.rebuild.lock().unwrap();
    if rebuild.active || rebuild.waiters != 0 {
        return EvictResult::Active;
    }
    let raw = build.real.load(Ordering::Acquire);
    if raw == 0 {
        return EvictResult::NotResident;
    }
    let Some(generation) = recipe.detach_current(raw) else { return EvictResult::NotResident };
    let generation_id = generation.id();
    let old_raw = build.real.swap(0, Ordering::AcqRel);
    debug_assert_eq!(old_raw, raw);
    drop(rebuild);
    drop(done);

    // COM Release can re-enter pipeline bookkeeping. Drop both owners outside every state lock;
    // an exact recording/receipt pin is another Arc to `generation` and survives independently.
    drop(generation);
    release(old_raw);
    EvictResult::Evicted { generation: generation_id }
}

/// Build and atomically publish one replacement generation. This remains deliberately uncalled
/// until submitted recording pins are retained to exact GPU retirement receipts: publication is
/// safe, but a policy must not make an old generation reclaimable while the GPU can still use it.
#[allow(dead_code)]
fn rebuild_once(build: &Build) -> Option<RebuildResult> {
    let recipe = build.recipe.as_ref()?;
    if !build.completed.load(Ordering::Acquire) {
        return Some(RebuildResult::NotReady);
    }
    {
        let done = build.done.lock().unwrap();
        if !*done {
            return Some(RebuildResult::NotReady);
        }
        if build.owners.load(Ordering::Acquire) == 0 || build.orphan.load(Ordering::Acquire) {
            return Some(RebuildResult::Abandoned);
        }
    }
    match recipe.begin_rebuild() {
        RebuildTurn::Follower(result) => return Some(result),
        RebuildTurn::Leader => {}
    }

    Some(rebuild_reserved(build, recipe))
}

/// Run an attempt which already owns the recipe's rebuild turn.
fn rebuild_reserved(build: &Build, recipe: &Recipe) -> RebuildResult {
    rebuild_reserved_pinned(build, recipe, None).0
}

/// The exact published generation is retained before `Build.done` is released, so a later
/// eviction cannot invalidate a successful foreground restoration before its waiter pins it.
fn rebuild_reserved_pinned(
    build: &Build, recipe: &Recipe, attempt: Option<&RehydrateAttemptToken>,
) -> (RebuildResult, Option<rehydrate_success::Proof>) {
    // A queued request can lose its last title-visible owner before a worker starts it. The queued
    // Arc keeps this state alive only so the attempt can retire; it must not revive the pipeline.
    {
        let done = build.done.lock().unwrap();
        if !*done || build.owners.load(Ordering::Acquire) == 0 || build.orphan.load(Ordering::Acquire) {
            drop(done);
            recipe.finish_rebuild(RebuildResult::Abandoned);
            return (RebuildResult::Abandoned, None);
        }
    }

    // Do expensive driver work without Build.done or the recipe state held. Binds keep using the
    // current immutable generation throughout the rebuild.
    let raw = run_job(recipe.initial_job());
    let mut replaced_generation = None;
    let mut replaced_raw = 0;
    let mut published = None;
    let _timestamp_writer = (raw != 0).then(|| build.eviction_timestamp_writer());
    let result = if raw == 0 {
        RebuildResult::Failed
    } else {
        let _done = build.done.lock().unwrap();
        if build.owners.load(Ordering::Acquire) == 0 || build.orphan.load(Ordering::Acquire) {
            RebuildResult::Abandoned
        } else {
            let (generation, replaced) = recipe.publish(raw);
            published = attempt.and_then(|attempt| rehydrate_success::Proof::published(attempt, build, recipe, &generation));
            replaced_generation = replaced;
            replaced_raw = build.real.swap(raw, Ordering::AcqRel);
            let now_frame = super::present::presents();
            let now_secs = pressure_clock_secs();
            build.completed_frame.store(now_frame, Ordering::Relaxed);
            build.completed_secs.store(now_secs, Ordering::Relaxed);
            build.last_use_frame.fetch_max(now_frame, Ordering::Relaxed);
            build.last_use_secs.fetch_max(now_secs, Ordering::Relaxed);
            build.evicted_at_secs.store(0, Ordering::Relaxed);
            if published.is_some() {
                build.restored_once.store(true, Ordering::Release);
            }
            RebuildResult::Published { generation: generation.id() }
        }
    };

    // Publish the result before COM Release, which can re-enter pipeline bookkeeping. Never drop
    // either old owner under Build.done or while this attempt is still blocking followers.
    drop(_timestamp_writer);
    recipe.finish_rebuild(result);
    drop(replaced_generation);
    if matches!(result, RebuildResult::Published { .. }) {
        release(replaced_raw);
    } else if raw != 0 {
        release(raw);
    }
    (result, published)
}
mod title_waits;
use title_waits::*;
pub use title_waits::{PcCall, pc_call, pc_call_stall_held, pso_held, title_held};
pub(super) use title_waits::building_here;
#[cfg(test)]
pub(crate) use title_waits::{PcCalls, PC_CALL_HOLDS_AFTER};

mod deferred_stats;
use deferred_stats::*;
pub(super) use deferred_stats::{PutOff, at_submit, is_at_submit, note_put_off};
#[cfg(test)]
pub(super) use deferred_stats::put_off_count;

pub fn enabled() -> bool {
    std::env::var("UCL_ASYNC_PSO").map_or(true, |v| v != "0")
}

fn recipe_gate_value(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim() == "1")
}

/// Whether background builds retain their immutable inputs after the initial one-shot job.
/// Explicit recipe retention is observation-only; either pressure gate also needs these recipes.
pub(super) fn rebuild_recipes_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("UCL_PSO_REBUILD_RECIPES").ok();
        let explicit = recipe_gate_value(value.as_deref());
        let on = explicit || pressure_policy_mode().is_some();
        if explicit && pressure_policy_mode().is_none() {
            crate::xlog_info!("D3D12.X: UCL_PSO_REBUILD_RECIPES=1 - retaining pipeline rebuild inputs only; pipelines are not evicted or rebuilt");
        }
        on
    })
}

/// Builds the real pipeline: its raw pointer, 0 = failed.
pub type Job = Box<dyn FnOnce() -> usize + Send>;

mod generations;
use generations::*;
pub(super) use generations::{NativeGeneration, poison_native_generations, retire_native_generations};
#[doc(hidden)]
pub use generations::sweep_native_generations_for_test;

struct RecipeInner {
    build: Box<dyn Fn() -> usize + Send + Sync>,
    generation: Mutex<GenerationSlot<ID3D12PipelineState>>,
    resident_generation: AtomicU64,
    rebuild: Mutex<RebuildState>,
    rebuild_done: Condvar,
}

#[derive(Default)]
struct RebuildState {
    active: bool,
    completed: u64,
    waiters: usize,
    last: Option<RebuildResult>,
    from: Option<Residency>,
}

#[derive(Debug)]
enum RebuildTurn {
    Leader,
    Follower(RebuildResult),
}

/// Rebuildable immutable inputs for one pipeline. The first build and any later rebuild use the
/// same operation; retaining it does not by itself schedule or run more work. Its existing opt-in
/// allocation also owns the native generation; one-shot builds instead allocate an owner lazily
/// when a retained bind snapshot first selects them.
#[derive(Clone)]
pub(super) struct Recipe(Arc<RecipeInner>);

impl Recipe {
    pub(super) fn new(build: impl Fn() -> usize + Send + Sync + 'static) -> Self {
        Self(Arc::new(RecipeInner {
            build: Box::new(build),
            generation: Mutex::new(GenerationSlot::default()),
            resident_generation: AtomicU64::new(0),
            rebuild: Mutex::new(RebuildState::default()),
            rebuild_done: Condvar::new(),
        }))
    }

    fn resident_generation(&self) -> u64 {
        self.0.resident_generation.load(Ordering::Acquire)
    }

    fn run(&self) -> usize {
        (self.0.build)()
    }

    /// Publish before `Build.real` becomes visible. The returned generation owns one independent
    /// COM reference; the raw result remains the existing `Build.real` owner.
    fn publish(&self, raw: usize) -> (NativeGeneration, Option<NativeGeneration>) {
        let p = raw as *mut std::ffi::c_void;
        let owner = unsafe { ID3D12PipelineState::from_raw_borrowed(&p) }.expect("non-null pipeline result").clone();
        let mut slot = self.0.generation.lock().unwrap();
        let (generation, replaced) = slot.publish(raw, owner);
        self.0.resident_generation.store(generation.id, Ordering::Release);
        drop(slot);
        let wrap = |generation| NativeGeneration { generation, recipe: Arc::downgrade(&self.0) };
        (wrap(generation), replaced.map(wrap))
    }

    fn pin_with_residency(&self, raw: usize) -> (Option<NativeGeneration>, Residency) {
        let generation = self.0.generation.lock().unwrap();
        (generation.pin(raw).map(|generation| NativeGeneration {
            generation, recipe: Arc::downgrade(&self.0),
        }), generation.residency)
    }

    fn mark_failed(&self) {
        let mut generation = self.0.generation.lock().unwrap();
        if generation.resident.is_none() {
            generation.residency = Residency::Failed;
            self.0.resident_generation.store(0, Ordering::Release);
        }
    }

    fn detach_current(&self, raw: usize) -> Option<NativeGeneration> {
        let mut slot = self.0.generation.lock().unwrap();
        let detached = slot.detach(raw).map(|generation| NativeGeneration {
            generation, recipe: Arc::downgrade(&self.0),
        });
        if detached.is_some() { self.0.resident_generation.store(0, Ordering::Release) }
        drop(slot);
        detached
    }

    fn initial_job(&self) -> Job {
        let recipe = self.clone();
        Box::new(move || recipe.run())
    }

    fn begin_rebuild(&self) -> RebuildTurn {
        let mut state = self.0.rebuild.lock().unwrap();
        loop {
            if !state.active && state.waiters == 0 {
                state.active = true;
                state.from = Some(self.0.generation.lock().unwrap().mark_rebuilding());
                return RebuildTurn::Leader;
            }
            if state.active {
                let completed = state.completed;
                state.waiters += 1;
                while state.completed == completed {
                    state = self.0.rebuild_done.wait(state).unwrap();
                }
                let result = state.last.expect("completed rebuild without a result");
                state.waiters -= 1;
                if state.waiters == 0 {
                    self.0.rebuild_done.notify_all();
                }
                return RebuildTurn::Follower(result);
            }
            // Followers of the completed attempt must consume `last` before another leader can
            // overwrite it. A request arriving during this drain starts (or joins) the next one.
            state = self.0.rebuild_done.wait(state).unwrap();
        }
    }

    /// Reserve one asynchronous attempt without waiting for an attempt already in flight.
    fn reserve_rebuild(&self) -> bool {
        let mut state = self.0.rebuild.lock().unwrap();
        if state.active || state.waiters != 0 {
            return false;
        }
        state.active = true;
        state.from = Some(self.0.generation.lock().unwrap().mark_rebuilding());
        true
    }

    /// Reserve a build only when no native generation is resident. Failed attempts are retryable;
    /// a live current generation is never replaced by this path.
    fn reserve_rehydrate(&self) -> Result<u64, RehydrateRequest> {
        let mut state = self.0.rebuild.lock().unwrap();
        if state.active || state.waiters != 0 {
            return Err(RehydrateRequest::Coalesced);
        }
        let mut generation = self.0.generation.lock().unwrap();
        if !matches!(generation.residency, Residency::Evicted | Residency::Failed) || generation.resident.is_some() {
            return Err(RehydrateRequest::Resident);
        }
        let turn = state.completed;
        state.active = true;
        state.from = Some(generation.mark_rebuilding());
        Ok(turn)
    }

    fn finish_rebuild(&self, result: RebuildResult) {
        let mut state = self.0.rebuild.lock().unwrap();
        self.0.generation.lock().unwrap().finish_rebuild(result, state.from.take());
        state.last = Some(result);
        state.active = false;
        state.completed = state.completed.checked_add(1).expect("pipeline rebuild serial exhausted");
        self.0.rebuild_done.notify_all();
    }

    /// A queued reservation was refused or discarded before it ran. Restore its retryable state
    /// and wake any synchronous follower which joined it.
    fn cancel_reserved_rebuild(&self, turn: u64) {
        let mut state = self.0.rebuild.lock().unwrap();
        if !state.active || state.completed != turn {
            return;
        }
        self.0.generation.lock().unwrap().finish_rebuild(RebuildResult::NotReady, state.from.take());
        state.last = Some(RebuildResult::NotReady);
        state.active = false;
        state.completed = state.completed.checked_add(1).expect("pipeline rebuild serial exhausted");
        self.0.rebuild_done.notify_all();
    }
}

/// Own one exact accepted rehydration turn until its queued closure completes. Queue refusal,
/// cancellation, shutdown, or an unwind drops the closure and restores a retryable residency;
/// its completed serial prevents an old guard from cancelling a newer turn.
struct RehydrateReservation {
    recipe: Recipe,
    turn: u64,
}

impl Drop for RehydrateReservation {
    fn drop(&mut self) {
        self.recipe.cancel_reserved_rebuild(self.turn);
    }
}

/// Finalize an orphaned job that this thread owns: cancel/clear any stale queue handle,
/// publish completion once under `done` (waking any concurrent waiter without incrementing
/// `FAILED`), drop the job and warm closure outside locks, and unregister from in-flight tracking.
fn finalize_orphaned_job(build: &Arc<Build>, job: Job) {
    build.cancel_queued();
    {
        let done = build.done.lock().unwrap();
        if !*done {
            build.publish_completed(done);
        }
    }
    drop(job);
    // (its translation ahead is of no use either, as in `complete`: the backlog may hold
    // the build a while yet)
    drop(build.warm.lock().unwrap().take());
    forget_in_flight(build);
}

/// Drop an unstarted orphaned job outside all locks and wake any concurrent waiter.
fn drop_unstarted_job(build: &Arc<Build>) {
    let job = build.job.lock().unwrap().take();
    if let Some(job) = job {
        finalize_orphaned_job(build, job);
    }
}

fn queue() -> &'static BuildQueue {
    static Q: OnceLock<BuildQueue> = OnceLock::new();
    Q.get_or_init(|| BuildQueue::with_wake(on_queue_wake))
}

pub fn ranked_preload_stats() -> RankedPreloadStats {
    let snapshot = queue().ranked_preload_stats();
    RankedPreloadStats {
        submissions: snapshot.submissions,
        started: snapshot.started,
        promoted: snapshot.promoted,
    }
}

mod workers;
use workers::*;
pub use workers::WORKER_STACK;
pub(super) use workers::{build_foreground, build_pieces, disable_ecoqos_for_worker_thread, parked_for_big_compile};

#[cfg(test)]
pub(in crate::hle::d3d12x) fn with_normal_pool_tag_for_test<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(Option<&'static Pool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            POOL.set(self.0);
        }
    }
    let _reset = Reset(POOL.replace(Some(&NORMAL)));
    f()
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn has_pool_tag_for_test() -> bool {
    POOL.get().is_some()
}

/// Release a pipeline state UCL owns (raw pointer, 0 = none).
pub fn release(p: usize) {
    if p != 0 {
        unsafe { drop(<windows::Win32::Graphics::Direct3D12::ID3D12PipelineState as windows::core::Interface>::from_raw(p as *mut std::ffi::c_void)) };
    }
}

mod submits;
#[cfg(test)]
use submits::*;
pub use submits::{Warm, lazy, submit, submit_lazy};
pub(super) use submits::{submit_eager_with, submit_lazy_keyed_with_recipe, submit_recipe_keyed_with_recipe};
#[cfg(test)]
pub(super) use submits::submit_recipe_keyed;

/// Run on the thread of a lazy pipeline's first use, once (it is to hand work to another).
pub type OnUse = Box<dyn FnOnce() + Send>;

/// Whether speculative build-ahead (`UCL_PSO_AHEAD`) is active.
pub(super) fn ahead_enabled() -> bool {
    ahead_cap() > 0
}

/// Whether an earlier run used any pipeline with shader-set key `key`.
pub(super) fn has_earlier_key(key: u64) -> bool {
    used_pipelines::rank(key).is_some()
}

/// What the first use of lazy pipeline `standin` tells besides `used_pipelines::note`: a graphics one's
/// description for the next run's preparation (`gfx_records::note`). Told before the title has
/// the stand-in.
pub(super) fn on_first_use_fn(standin: usize, f: OnUse) {
    if let Some(p) = entry(standin) {
        *p.on_use.lock().unwrap() = Some(f);
    }
}

#[cfg(test)]
pub(super) fn on_first_use(standin: usize, f: OnUse) {
    on_first_use_fn(standin, f);
}

/// Attach the exact graphics recipe before the title can first use the returned stand-in.
pub(super) fn on_first_use_graphics(standin: usize, payload: Vec<u8>) {
    if let Some(p) = entry(standin) {
        p.manifest_recipe.store(super::gfx_records::payload_key(&payload), Ordering::Release);
        *p.on_use.lock().unwrap() = Some(Box::new(move || super::gfx_records::note(payload)));
    }
}

/// The shaders of a pipeline's set, told when the set's key is made (`real::OwnedDesc`).
pub(crate) fn shaders_of(key: u64, shaders: Vec<u64>) {
    used_pipelines::parts(key, shaders);
}

/// Whether the active console profile is Xbox Series S (`lockhart`): checks `state::boot()`
/// first (already folded with `ucl.toml` and `UCL_DEVICE_TYPE` in the host process), then falls
/// back to `UCL_DEVICE_TYPE` for standalone `ucl shaders --used-only` and preparation workers
/// where no boot record is loaded.
pub(crate) fn profile_is_series_s() -> bool {
    profile_is_series_s_from(
        crate::state::boot().map(|b| b.config.is_series_s()),
        std::env::var("UCL_DEVICE_TYPE").ok().as_deref(),
    )
}

fn profile_is_series_s_from(boot_series_s: Option<bool>, env_device_type: Option<&str>) -> bool {
    if let Some(series_s) = boot_series_s {
        return series_s;
    }
    env_device_type.and_then(crate::config::parse_device_type) == Some("lockhart")
}

/// File name for a per-profile usage or replay manifest beside the DXIL cache: Series X
/// (`anaconda`, default) keeps `{stem}.{ext}` unchanged; Series S (`lockhart`) uses
/// `{stem}-lockhart.{ext}` so switching profiles does not cross-pollinate startup preparation
/// or runtime preload lists.
pub(crate) fn used_file_name(stem: &str, ext: &str, series_s: bool) -> String {
    if series_s { format!("{stem}-lockhart.{ext}") } else { format!("{stem}.{ext}") }
}

pub(crate) fn used_pipelines_name() -> String {
    used_file_name("used-pipelines", "txt", profile_is_series_s())
}

pub(crate) fn used_shaders_name() -> String {
    used_file_name("used-shaders", "txt", profile_is_series_s())
}

/// The shaders of the pipelines earlier runs used, each by its own key (`used-shaders.txt`
/// or `used-shaders-lockhart.txt` beside the DXIL cache): what a title's shader preparation
/// translates. Empty before a run with this list has used a pipeline.
pub fn earlier_used_shaders() -> std::collections::HashSet<u64> {
    used_pipelines::parse(&std::fs::read_to_string(crate::gpu::recomp::dxc::cache_dir().join(used_shaders_name())).unwrap_or_default())
}

/// The keys of the pipelines earlier runs used (`used-pipelines.txt` or
/// `used-pipelines-lockhart.txt` beside the DXIL cache): what
/// `ucl shaders --precompile --used-only` builds.
pub fn earlier_used_keys() -> std::collections::HashSet<u64> {
    used_pipelines::parse(&std::fs::read_to_string(crate::gpu::recomp::dxc::cache_dir().join(used_pipelines_name())).unwrap_or_default())
}

/// Ask the used-pipeline writer to finish without ever joining it unboundedly.
pub fn shutdown_used() {
    used_pipelines::shutdown(std::time::Duration::from_millis(500));
}

/// Best effort at process termination: only the one writer touches the append handle, and a
/// loader-lock-blocked writer cannot hold termination longer than `timeout`.
pub fn flush_used_bounded(timeout: std::time::Duration) {
    used_pipelines::shutdown(timeout);
}

/// The pipelines a title used, by a hash of their shaders, kept between runs
/// (`used-pipelines.txt` beside the DXIL cache, a key a line).
///
/// A lazy pipeline is built at its first use: until then a graphics one draws nothing, and a
/// compute one is waited for on the title's thread. A retail title's first frames of its world
/// use hundreds of pipelines for the first time at once. The pipelines of an earlier run are
/// built while the title loads instead (`preload`): measured on a build that skips a dispatch
/// instead of waiting for its pipeline, ~2 170 dispatches were skipped in those frames without
/// this and 94 – 150 with it.
mod used_pipelines;

mod backlog;
use backlog::*;
#[cfg(test)]
mod tests;

fn entry(pso: usize) -> Option<Arc<Pending>> {
    PENDING.get(pso)
}

#[cfg(test)]
pub(super) fn pending_identity_for_test(pso: usize) -> Option<(usize, usize)> {
    entry(pso).map(|pending| (pso, Arc::as_ptr(&pending) as usize))
}

impl Pending {
    /// What a bind of the stand-in `pso` gives the driver while the pipeline is not built.
    fn stand(&self, pso: usize) -> usize {
        match self.driver.load(Ordering::Acquire) {
            0 => pso,
            d => d,
        }
    }

    /// `bound` was this pending pipeline's stand-in before its build finished successfully.
    /// A failed build keeps its stand-in permanently, so that is a finished pipeline choice.
    fn bound_unbuilt(&self, pso: usize, bound: usize) -> bool {
        if bound != self.stand(pso) {
            return false;
        }
        if !self.build.completed.load(Ordering::Acquire) {
            return true;
        }
        let done = self.build.done.lock().unwrap();
        !(*done && self.build.real.load(Ordering::Acquire) == 0)
    }

    /// Whether this image-only compute pipeline should skip waits right now (default OFF when
    /// `UCL_PSO_IMAGE_SKIP` is unset; explicit `phase`/`auto` skips in `Gameplay` only; explicit
    /// `1`/`true`/`on` skips in all phases).
    fn is_spared_now(&self) -> bool {
        self.spared.load(Ordering::Acquire) && image_skip_active_now()
    }
}

/// Stand-in `standin` is no driver object (`pso_standin::shell`): binds get `driver` in its place.
/// Told before the title has the stand-in.
pub fn shared(standin: usize, driver: usize) {
    if let Some(p) = entry(standin) {
        p.driver.store(driver, Ordering::Release);
    }
}

/// The pipeline to use for `pso` now: the real one once built, else the stand-in's driver
/// pipeline (`pso` itself when it is one).
pub fn resolve(pso: usize) -> usize {
    let Some(p) = entry(pso) else { return pso };
    resolve_pending(&p, pso)
}

fn resolve_pending(p: &Pending, pso: usize) -> usize {
    p.note_use();
    match p.build.real.load(Ordering::Acquire) {
        0 => {
            // a lazy one is wanted now: to the workers (one binds do not wait for to the
            // backlog's lane, as `resolve_spared` sends it: a bind no longer waits for a compute
            // pipeline, its dispatch does)
            let stand = p.stand(pso);
            if is_warm_cutoff() {
                return stand;
            }
            if p.is_spared_now() {
                if !p.build.sent.swap(true, Ordering::SeqCst) {
                    send_spared(&p.build, preload_backlog());
                }
            } else {
                schedule(&p.build, Priority::BoundSoon, false, None);
                p.build.promote(Priority::BoundSoon);
            }
            stand
        }
        r => r,
    }
}

/// `resolve` with no side effects (for a report): the real pipeline behind `pso` once built,
/// else `pso` itself – no use noted, nothing sent to the workers.
pub(super) fn peek(pso: usize) -> usize {
    entry(pso).map(|p| p.build.real.load(Ordering::Acquire)).filter(|&r| r != 0).unwrap_or(pso)
}

mod waits;
use waits::*;
pub use waits::{image_only, image_skip, resolve_wait, resolve_wait_bound};

/// Record an unbuilt compute dispatch skip for stand-in `pso` with live state/age telemetry, and
/// promote up to `MAX_SKIP_PROMOTED` queued actively-skipped compute builds to `wanted` +
/// `Foreground` (or `Blocking` after `CS_RESCUE_SKIP_FRAMES` distinct gameplay frames) while
/// directly marking gate-parked builds (`running && !in_driver`) `wanted` so active gameplay
/// compute PSOs cannot starve behind the preload backlog or compile-slot gates.
pub(in crate::hle::d3d12x) fn note_cs_unbuilt_skip_pso(pso: usize) {
    note_cs_unbuilt_skip_pso_at_with_budget(pso, super::present::presents(), CS_RESCUE_WAIT_MAX);
}

fn note_cs_unbuilt_skip_pso_at_with_budget(
    pso: usize,
    frame: u64,
    rescue_budget: std::time::Duration,
) {
    let Some(p) = entry(pso) else { return };
    let hash = waits::gfx_standin_hash(&p);
    let done = p.build.completed.load(Ordering::Acquire);
    if done {
        CS_UNBUILT_SKIPS.fetch_add(1, Ordering::Relaxed);
        clear_cs_unbuilt_skip_key(hash);
        return;
    }
    let age_s = p.build.skip_age_secs();
    let wanted = p.build.wanted.load(Ordering::Acquire);
    let spared = p.spared.load(Ordering::Relaxed);
    let running = p.build.job.try_lock().is_ok_and(|g| g.is_none());
    let in_driver = p.build.is_in_driver();
    let state = if in_driver {
        if wanted { "run+w" } else { "run" }
    } else if running {
        if wanted { "gate+w" } else { "gate" }
    } else if p.build.blocks() {
        "blocked"
    } else if spared {
        if wanted { "spared+w" } else { "spared" }
    } else if wanted {
        "queued+w"
    } else {
        "queued"
    };
    if hash != 0 {
        p.build.skip_key_hash.store(hash, Ordering::Release);
    }
    note_cs_unbuilt_skip_detail(hash, state, age_s);
    if p.build.completed.load(Ordering::Acquire) {
        clear_cs_unbuilt_skip_key(hash);
        return;
    }

    if is_warm_cutoff()
        || !p.build.sent.load(Ordering::Acquire)
        || p.build.orphan.load(Ordering::Acquire)
        || p.build.real.load(Ordering::Acquire) != 0
    {
        return;
    }
    // Bounded one-time rescue wait for compute PSOs skipped across `CS_RESCUE_SKIP_FRAMES`
    // distinct gameplay frames (e.g., exposure/adaptation passes).
    // - If still queued (`!running`), promote unconditionally to `Blocking` foreground (waking
    //   reserved `ucl-pso-now-*` workers) without spending the one-shot frame wait.
    // - If popped by a worker but still parked at a compile gate (`running && !in_driver`), do
    //   NOT spend the rescue wait; fall through so the gate-parked build receives `wanted = true`.
    // - Only once actively inside D3D12 `CreateComputePipelineState` (`in_driver == true`),
    //   perform at most one bounded rescue wait (`<= 1000 ms`) per gameplay frame.
    if p.compute && build_stats::current_compile_phase() == build_stats::CompilePhase::Gameplay {
        let skipped_frames = p.build.record_cs_skip_frame(frame);
        if skipped_frames >= CS_RESCUE_SKIP_FRAMES {
            if !running {
                schedule(&p.build, Priority::Blocking, false, None);
                let needs_enqueue = p.build.queued.lock().unwrap().is_none()
                    && p.build.job.try_lock().is_ok_and(|g| g.is_some());
                if needs_enqueue {
                    workers::enqueue_foreground(&p.build);
                }
                p.build.promote(Priority::Blocking);
            } else if in_driver
                && !p.build.cs_rescue_waited.load(Ordering::Acquire)
                && CS_RESCUE_LAST_FRAME.load(Ordering::Acquire) != frame
                && p.build
                    .cs_rescue_waited
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                if try_claim_cs_rescue_frame_slot(frame) {
                    let built = waits::rescue_wait_once(&p, rescue_budget);
                    if built {
                        return;
                    }
                } else {
                    p.build.cs_rescue_waited.store(false, Ordering::Release);
                }
            }
        }
    }
    // A worker has already popped this build (`running == true`) but has not yet entered the
    // driver (`!in_driver`, e.g., parked at a compile-slot gate or DXC): mark it `wanted`
    // directly in `SKIP_PROMO_RUNNING` state without consuming a queued promotion slot so the
    // gate preempts non-wanted builds immediately.
    if running {
        if !in_driver
            && !wanted
            && p.build.skip_promoted.load(Ordering::Acquire) == SKIP_PROMO_NONE
        {
            let mut d = p.build.demand.lock().unwrap();
            if !p.build.completed.load(Ordering::Acquire)
                && p.build
                    .skip_promoted
                    .compare_exchange(
                        SKIP_PROMO_NONE,
                        SKIP_PROMO_RUNNING,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
            {
                p.build.add_waiter(&mut d);
            }
            drop(d);
            if p.build.completed.load(Ordering::Acquire) {
                p.build.release_skip_promotion();
            }
        }
        return;
    }
    if wanted || p.build.skip_promoted.load(Ordering::Acquire) != SKIP_PROMO_NONE {
        return;
    }
    let mut cur = SKIP_PROMOTED_ACTIVE.load(Ordering::Acquire);
    loop {
        if cur >= MAX_SKIP_PROMOTED {
            return;
        }
        match SKIP_PROMOTED_ACTIVE.compare_exchange_weak(
            cur,
            cur + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
    {
        let mut d = p.build.demand.lock().unwrap();
        if p.build.completed.load(Ordering::Acquire)
            || p.build
                .skip_promoted
                .compare_exchange(
                    SKIP_PROMO_NONE,
                    SKIP_PROMO_QUEUED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
        {
            SKIP_PROMOTED_ACTIVE.fetch_sub(1, Ordering::AcqRel);
            return;
        }
        p.build.add_waiter(&mut d);
    }
    p.build.wanted_now(Priority::Foreground);
    if spared || p.build.spared.load(Ordering::Acquire) {
        notify_backlog();
    }
    // If the build was parked in `Backlog::spared` (not on the normal `queue()`) and still owns
    // its unconsumed `job`, enqueue it on the normal worker queue at `Foreground` priority.
    // Workers consume `job` atomically via `job.lock().take()`, so any later backlog pop is a no-op.
    let needs_enqueue = p.build.queued.lock().unwrap().is_none()
        && p.build.job.try_lock().is_ok_and(|g| g.is_some());
    if needs_enqueue {
        workers::enqueue_foreground(&p.build);
    }
    // Close the race where a worker started or finished this build concurrently while we were
    // acquiring `SKIP_PROMO_QUEUED`: free the queued promotion slot immediately if no longer queued.
    if p.build.completed.load(Ordering::Acquire) {
        p.build.release_skip_promotion();
    } else if p.build.job.try_lock().is_ok_and(|g| g.is_none()) {
        p.build.release_skip_promotion_slot();
    }
}
pub(super) use waits::{cs_goes_on, standin_hash, waits_bounded};

/// For binding: compute pipelines are waited for, graphics ones are not.
pub fn resolve_for_bind(pso: usize) -> usize {
    match entry(pso) {
        Some(p) if p.compute => {
            p.note_use();
            resolve_wait_pending(&p, pso, budget_for(true, wait_budget(), None, cs_wait_budget()))
        }
        Some(p) => resolve_pending(&p, pso),
        None => {
            super::pso_manifest::note_ready_compute(pso);
            pso
        }
    }
}

mod pinned_resolve;
use pinned_resolve::*;
pub(super) use pinned_resolve::{resolve_and_pin_if_enabled, resolve_and_pin_if_enabled_identity, resolve_and_pin_if_enabled_lazy, resolve_and_pin_if_enabled_wait};

mod structured_resolve;
use structured_resolve::*;

mod pipeline_resolution;
#[cfg(any(test, feature = "pipeline-resolution-bench"))]
use pipeline_resolution::*;
pub(super) use pipeline_resolution::{IndirectPipelineChoice, NativePipelineBindMode, NativePipelineChoice, PipelineChoice, PipelineResolution, begin_pipeline_resolution};
#[cfg(test)]
pub(super) use pipeline_resolution::{pipeline_resolution_for_compute_test, pipeline_resolution_for_test};

#[cfg(feature = "pipeline-resolution-bench")]
mod resolution_bench;
#[cfg(feature = "pipeline-resolution-bench")]
pub use resolution_bench::PipelineResolutionBench;
#[cfg(feature = "pipeline-resolution-bench")]
pub(super) use resolution_bench::NativeGenerationBenchSet;

/// The title released stand-in `pso` for good: forget it (its address may come back for
/// another object) and return its real pipeline to release when this is its last owner
/// (0: another `Pending` owns the build, none, or still being built – the worker's result is
/// then released when its last owner is gone).
pub fn released(pso: usize) -> usize {
    let Some(p) = PENDING.remove(pso) else { return 0 };
    let mut orphaned = false;
    let mut dropped_generation = None;
    let released = {
        let done = p.build.done.lock().unwrap();
        let owners = p.build.owners.fetch_sub(1, Ordering::Relaxed) - 1;
        if *done {
            if owners == 0 {
                dropped_generation = p.build.one_shot_generation.lock().unwrap().take();
                p.build.real.swap(0, Ordering::AcqRel)
            } else {
                0
            }
        } else {
            if owners == 0 {
                // the worker stores its result into a Build nobody will read: mark it orphaned
                p.build.orphan.store(true, Ordering::Release);
                p.build.finish_queued();
                orphaned = true;
            }
            0
        }
    };
    // COM destruction can re-enter pipeline bookkeeping; never drop this owner under `done`.
    drop(dropped_generation);
    if orphaned {
        forget_in_flight(&p.build);
        drop_unstarted_job(&p.build);
    }
    released
}

/// Whether a draw or dispatch with `pso` now has the pipeline it stands for: not a stand-in, or
/// one whose build succeeded (`put_off_line`'s skipped ones are those that had not).
pub(super) fn has_real(pso: usize) -> bool {
    pso != 0 && entry(pso).is_none_or(|p| p.build.real.load(Ordering::Acquire) != 0)
}

/// `pso` is a stand-in whose real pipeline is still being built.
pub fn is_pending(pso: usize) -> bool {
    entry(pso).is_some_and(|p| !p.build.completed.load(Ordering::Acquire))
}

/// `pso` is a stand-in whose real pipeline is being built or was built, and `resolved`, what a
/// `resolve_wait` gave for it, is the stand-in (`pso` itself, or the driver pipeline a shared
/// stand-in binds: `shared`): the bind has the stand-in, also when the build finished since (a
/// failed build's stand-in is what draws for good). (`Pending::bound_unbuilt`, as
/// `resolve_wait_bound` answers it.)
pub fn gave_standin(pso: usize, resolved: usize) -> bool {
    entry(pso).is_some_and(|p| p.bound_unbuilt(pso, resolved))
}

/// Whether a dispatch with `pso` would wait for its build now (`resolve_wait`): a pipeline still
/// being built that binds do not go on without – not one whose dispatches are left out while it
/// is built (`image_only`) or that a bind already waited for past its budget (`late`). Those go
/// on as they did, in the call, and their builds keep their place (not before the workers'
/// queue: `need_by_submit`).
pub fn waits_for(pso: usize) -> bool {
    entry(pso).is_some_and(|p| !p.is_spared_now() && !p.late.load(Ordering::Acquire) && !p.build.completed.load(Ordering::Acquire))
}

/// A submit is about to wait for `pso` (one of its next put-off calls): it counts among the
/// build's waiters (`Build::want`) once, however often the submit says so, and leaves with
/// the wait for it when that runs out of its budget (`resolve_within`). Not for a pipeline the
/// submit will not wait for (late, or spared): nothing would take that count back, and its build
/// would stay wanted – ahead of the commit gate – until it is built.
pub fn want(pso: usize) {
    if let Some(p) = entry(pso) {
        want_ahead(&p);
    }
}

/// (`want`) Whether this call counted the submit among the waiters.
fn want_ahead(p: &Pending) -> bool {
    if is_warm_cutoff() {
        return false;
    }
    {
        // (under the lock: a wait that makes it late takes `ahead` back after it, `resolve_within`)
        let mut d = p.build.demand.lock().unwrap();
        if p.late.load(Ordering::Acquire) || p.is_spared_now() || std::mem::replace(&mut d.ahead, true) {
            return false;
        }
        p.build.add_waiter(&mut d);
    }
    p.build.wanted_now(Priority::Foreground);
    true
}

/// A call with `pso` was put off to the submit, which will wait for it: its shared build is
/// wanted from record time (counted once, as `want`) and goes before the workers' queue.
pub fn need_by_submit(pso: usize) {
    let Some(p) = entry(pso) else { return };
    need_pending_by_submit(&p);
}

fn need_pending_by_submit(p: &Arc<Pending>) {
    if is_warm_cutoff() || p.build.by_submit.load(Ordering::Acquire) {
        return;
    }
    want_ahead(p);
    schedule(&p.build, Priority::BoundSoon, false, None);
    // True means all record-time demand work above is complete. Concurrent first callers may
    // repeat the idempotent promotion/schedule, but no caller observes publication too early.
    if !p.build.by_submit.swap(true, Ordering::AcqRel) {
        NEEDED_MADE.fetch_add(1, Ordering::Relaxed);
    }
}

/// What stand-in `pso` is (being) built from, for a diagnostic line (`dred::mark_pipeline`: a
/// pipeline bound with no label of its own). None: not a stand-in.
pub fn describe(pso: usize) -> Option<String> {
    let p = entry(pso)?;
    let state = if p.build.real.load(Ordering::Acquire) != 0 { "" } else { ", not built yet" };
    Some(match (p.compute, p.build.record) {
        (true, 0) => format!("a compute pipeline {pso:#x}{state}"),
        (true, record) => format!("cs {record:016x}{state}"),
        (false, _) => format!("a graphics pipeline {pso:#x} (shaders {:016x}){state}", p.key),
    })
}

/// (built in the background, failed, still building)
pub fn counts() -> (usize, usize, usize) {
    (BUILT.load(Ordering::Relaxed), FAILED.load(Ordering::Relaxed), QUEUED_BUILDS.load(Ordering::Relaxed))
}

static WARM_CUTOFF: AtomicBool = AtomicBool::new(false);
static OUTSTANDING_REQUIRED_TICKETS: AtomicUsize = AtomicUsize::new(0);
static OUTSTANDING_EXEC_TICKETS: AtomicUsize = AtomicUsize::new(0);
static OUTSTANDING_PROMOTED_TICKETS: AtomicUsize = AtomicUsize::new(0);
static NEXT_QUEUED_SUBMIT_TOKEN: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy)]
enum TicketOrigin {
    Other,
    Exec,
    Promoted,
}

/// RAII ticket covering the entire lifecycle of a required/demand or in-flight pipeline build
/// from before enqueue/dispatch until after execution, driver compilation, blob persistence,
/// and completion/cleanup (or cancellation/drop/bail).
pub(super) struct RequiredBuildTicket {
    origin: TicketOrigin,
}

impl Drop for RequiredBuildTicket {
    fn drop(&mut self) {
        match self.origin {
            TicketOrigin::Other => {}
            TicketOrigin::Exec => {
                OUTSTANDING_EXEC_TICKETS.fetch_sub(1, Ordering::AcqRel);
            }
            TicketOrigin::Promoted => {
                OUTSTANDING_PROMOTED_TICKETS.fetch_sub(1, Ordering::AcqRel);
            }
        }
        OUTSTANDING_REQUIRED_TICKETS.fetch_sub(1, Ordering::SeqCst);
    }
}

fn acquire_ticket(origin: TicketOrigin) -> RequiredBuildTicket {
    OUTSTANDING_REQUIRED_TICKETS.fetch_add(1, Ordering::SeqCst);
    match origin {
        TicketOrigin::Other => {}
        TicketOrigin::Exec => {
            OUTSTANDING_EXEC_TICKETS.fetch_add(1, Ordering::AcqRel);
        }
        TicketOrigin::Promoted => {
            OUTSTANDING_PROMOTED_TICKETS.fetch_add(1, Ordering::AcqRel);
        }
    }
    RequiredBuildTicket { origin }
}

pub(super) fn acquire_required_ticket() -> RequiredBuildTicket {
    acquire_ticket(TicketOrigin::Other)
}

pub(super) fn acquire_exec_ticket() -> RequiredBuildTicket {
    acquire_ticket(TicketOrigin::Exec)
}

fn acquire_promoted_ticket() -> RequiredBuildTicket {
    acquire_ticket(TicketOrigin::Promoted)
}

pub(super) fn outstanding_required_tickets() -> usize {
    OUTSTANDING_REQUIRED_TICKETS.load(Ordering::SeqCst)
}

fn outstanding_ticket_breakdown() -> (usize, usize, usize, usize) {
    let total = outstanding_required_tickets();
    let exec = OUTSTANDING_EXEC_TICKETS.load(Ordering::Acquire);
    let promoted = OUTSTANDING_PROMOTED_TICKETS.load(Ordering::Acquire);
    let other = total.saturating_sub(exec.saturating_add(promoted));
    (total, exec, promoted, other)
}

#[cfg(test)]
thread_local! {
    static TEST_WARM_CUTOFF_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestWarmCutoffGuard(Option<bool>);

#[cfg(test)]
impl TestWarmCutoffGuard {
    pub(super) fn set(cutoff: bool) -> Self {
        Self(TEST_WARM_CUTOFF_OVERRIDE.with(|c| c.replace(Some(cutoff))))
    }
}

#[cfg(test)]
impl Drop for TestWarmCutoffGuard {
    fn drop(&mut self) {
        TEST_WARM_CUTOFF_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// Whether warm-mode shutdown cutoff is active: speculative preloads, backlog warms/builds, and
/// unwanted cold driver compiles stop starting so active/required work and disk writes can drain.
pub fn is_warm_cutoff() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_WARM_CUTOFF_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    WARM_CUTOFF.load(Ordering::SeqCst)
}

/// Activate warm-mode cutoff, clear unstarted speculative queues, and wake parked compile gates.
pub fn begin_warm_cutoff() {
    let first = !WARM_CUTOFF.swap(true, Ordering::SeqCst);
    if first {
        crate::xlog_info!("D3D12.X: warm cutoff active – stopping speculative preloads and cold compiles");
    }
    backlog::clear_speculative_on_cutoff();
    workers::clear_paused_preloads_on_cutoff();
    super::real::notify_compile_gate_priority();
}

pub(super) fn parse_warm_drain_max_secs(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)
}

/// Maximum seconds to drain active compiles and disk blob writes on warm-mode exit
/// (`UCL_WARM_DRAIN_MAX_SECS`, default `0` = disabled).
pub fn warm_drain_max_secs() -> u64 {
    static SECS: OnceLock<u64> = OnceLock::new();
    *SECS.get_or_init(|| {
        parse_warm_drain_max_secs(std::env::var("UCL_WARM_DRAIN_MAX_SECS").ok().as_deref())
    })
}

/// Explicit terminal outcome of warm-mode drain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum WarmDrainStatus {
    Complete,
    TimedOut,
    Failed,
}

impl WarmDrainStatus {
    pub(in crate::hle::d3d12x) const fn as_str(self) -> &'static str {
        match self {
            Self::Complete => "COMPLETE",
            Self::TimedOut => "TIMED_OUT",
            Self::Failed => "FAILED",
        }
    }
}

pub(in crate::hle::d3d12x) fn classify_warm_drain_status(
    timed_out: bool,
    unfinished: usize,
    tickets: usize,
    report: super::real::driver_cache::BlobVerifyReport,
) -> WarmDrainStatus {
    let blob_failed = !report.is_clean();
    if timed_out {
        if blob_failed && unfinished == 0 && tickets == 0 {
            WarmDrainStatus::Failed
        } else {
            WarmDrainStatus::TimedOut
        }
    } else if blob_failed {
        WarmDrainStatus::Failed
    } else if unfinished > 0 || tickets > 0 {
        WarmDrainStatus::TimedOut
    } else {
        WarmDrainStatus::Complete
    }
}

pub(in crate::hle::d3d12x) fn format_warm_drain_marker(
    status: WarmDrainStatus,
    elapsed_ms: u128,
    report: super::real::driver_cache::BlobVerifyReport,
    unfinished: usize,
    tickets: usize,
) -> String {
    format!(
        "D3D12.X: warm drain {} (elapsed={} ms, expected={}, written={}, failed_stores={}, blobs_ok={}/{}, bad={}, tmp={}, unfinished={}, tickets={})",
        status.as_str(),
        elapsed_ms,
        report.expected,
        report.written,
        report.failed_stores,
        report.blobs_ok,
        report.expected,
        report.bad,
        report.tmp,
        unfinished,
        tickets,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DrainPollSnapshot {
    cutoff: bool,
    /// `None` means a queue or registry `try_lock` missed and MUST be treated as busy.
    required_queued: Option<usize>,
    tickets: usize,
    running: usize,
    active_driver: usize,
    active_writes: usize,
}

impl DrainPollSnapshot {
    const fn is_tentatively_idle(self) -> bool {
        self.cutoff
            && matches!(self.required_queued, Some(0))
            && self.tickets == 0
            && self.running == 0
            && self.active_driver == 0
            && self.active_writes == 0
    }
}

/// Non-blocking count of required builds still queued in `BuildQueue`, `PENDING`, and
/// `Backlog::spared`. Returns `None` on ANY `try_lock` miss so drain polling ALWAYS treats lock
/// contention as busy (never as empty).
fn required_queued_builds_count() -> Option<usize> {
    let p = queue().try_pending_counts()?;
    let fg_pending = p[Priority::Blocking.index()]
        + p[Priority::Foreground.index()]
        + p[Priority::BoundSoon.index()];
    let mut wanted_unstarted = 0usize;
    let mut seen = HashSet::<usize>::new();
    for shard in &PENDING.shards {
        let Ok(guard) = shard.try_lock() else {
            return None;
        };
        let Some(map) = guard.as_ref() else { continue };
        for p in map.values() {
            let b = &p.build;
            if b.completed.load(Ordering::Acquire)
                || b.orphan.load(Ordering::Acquire)
                || !b.sent.load(Ordering::Acquire)
            {
                continue;
            }
            if !(b.wanted.load(Ordering::Acquire) || b.blocks() || b.by_submit.load(Ordering::Acquire)) {
                continue;
            }
            if !seen.insert(Arc::as_ptr(b) as usize) {
                continue;
            }
            match b.job.try_lock() {
                Ok(g) => {
                    if g.is_some() {
                        wanted_unstarted += 1;
                    }
                }
                Err(_) => return None,
            }
        }
    }
    let spared = backlog::try_wanted_spared_count()?;
    Some(fg_pending.max(wanted_unstarted) + spared)
}

fn sample_drain_poll() -> DrainPollSnapshot {
    // 1. Cutoff must be active BEFORE checking queues, tickets, or active workers.
    let cutoff = is_warm_cutoff();
    // 2. Sample queues BEFORE `tickets` / `running` so a job moving queue -> worker cannot
    //    vanish between checks; any `try_lock` miss returns `None` (busy).
    let required_queued = required_queued_builds_count();
    let tickets = outstanding_required_tickets();
    let running = RUNNING_BUILDS.load(Ordering::Acquire);
    let active_driver = active_driver_compiles();
    let active_writes = super::real::driver_cache::active_keep_writes();
    DrainPollSnapshot {
        cutoff,
        required_queued,
        tickets,
        running,
        active_driver,
        active_writes,
    }
}

/// Authoritative warm-drain idle check: requires `WARM_CUTOFF == true`, zero outstanding
/// required-build tickets, zero active builds/driver compiles/disk writes, and verifies both
/// `BuildQueue` foreground bands and `Backlog::spared` empty via blocking lock.
fn is_drain_idle(snap: DrainPollSnapshot) -> bool {
    if !snap.is_tentatively_idle() {
        return false;
    }
    let p = queue().pending_counts();
    let fg_pending = p[Priority::Blocking.index()]
        + p[Priority::Foreground.index()]
        + p[Priority::BoundSoon.index()];
    if fg_pending != 0 || backlog::wanted_spared_count_blocking() != 0 {
        return false;
    }
    is_warm_cutoff()
        && outstanding_required_tickets() == 0
        && RUNNING_BUILDS.load(Ordering::Acquire) == 0
        && active_driver_compiles() == 0
        && super::real::driver_cache::active_keep_writes() == 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrainState {
    Idle,
    InProgress,
    Done,
}

struct WarmDrainGate {
    state: Mutex<DrainState>,
    cv: Condvar,
}

struct DrainFinishGuard<'a> {
    gate: &'a WarmDrainGate,
}

impl Drop for DrainFinishGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        *state = DrainState::Done;
        drop(state);
        self.gate.cv.notify_all();
    }
}

/// Explicit capability token returned ONLY to the single caller that won `WarmDrainGate`
/// (`Idle -> InProgress -> Done`), authorizing it (and no follower) to terminate the process.
#[derive(Debug)]
pub struct ShutdownExitOwner {
    _private: (),
}

impl WarmDrainGate {
    const fn new() -> Self {
        Self {
            state: Mutex::new(DrainState::Idle),
            cv: Condvar::new(),
        }
    }

    #[cfg(test)]
    fn is_in_progress(&self) -> bool {
        matches!(
            *self.state.lock().unwrap_or_else(|e| e.into_inner()),
            DrainState::InProgress
        )
    }

    fn run_once_with_finalizer(
        &self,
        max_wait: std::time::Duration,
        drain: impl FnOnce(std::time::Instant, std::time::Instant),
        finalizer: impl FnOnce(),
    ) -> Option<ShutdownExitOwner> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match *state {
            DrainState::Done => None,
            DrainState::InProgress => {
                // Keep process exit strictly with the single drain leader: wait until the leader's
                // panic-safe `DrainFinishGuard` transitions `InProgress -> Done` after bounded
                // polling, blob verification, completion marker emission, and the single common
                // shutdown finalizer (final report, telemetry, used-list flush, log flush).
                while matches!(*state, DrainState::InProgress) {
                    state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
                }
                None
            }
            DrainState::Idle => {
                let start = std::time::Instant::now();
                let deadline = start + max_wait;
                *state = DrainState::InProgress;
                drop(state);
                let _finish = DrainFinishGuard { gate: self };
                drain(start, deadline);
                finalizer();
                Some(ShutdownExitOwner { _private: () })
            }
        }
    }

    fn run_once(
        &self,
        max_wait: std::time::Duration,
        drain: impl FnOnce(std::time::Instant, std::time::Instant),
    ) -> Option<ShutdownExitOwner> {
        self.run_once_with_finalizer(max_wait, drain, || {})
    }
}

static WARM_DRAIN_GATE: WarmDrainGate = WarmDrainGate::new();
#[cfg(test)]
static WARM_DRAIN_MARKERS_EMITTED: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static LAST_WARM_DRAIN_MARKER: Mutex<Option<String>> = Mutex::new(None);

struct UnfinishedDrainItem {
    kind: String,
    build_seq: u64,
    drv_seq: u64,
    stage: &'static str,
    elapsed_ms: u64,
    record: u64,
    key: u64,
    recipe: u64,
    dxil_bytes: usize,
}

fn collect_unfinished_for_cutoff() -> Vec<UnfinishedDrainItem> {
    let now_us = timeline_now_us();
    let mut pending_meta: HashMap<u64, (u64, u64, u64, &'static str)> = HashMap::new();
    let mut pending_items: Vec<UnfinishedDrainItem> = Vec::new();
    let mut seen_pending = HashSet::<usize>::new();
    for shard in &PENDING.shards {
        let Ok(guard) = shard.try_lock() else { continue };
        let Some(map) = guard.as_ref() else { continue };
        for p in map.values() {
            let b = &p.build;
            let bseq = b.timeline.build_seq();
            let kind = if p.compute { "compute" } else { "graphics" };
            let recipe = p.manifest_recipe.load(Ordering::Acquire);
            pending_meta.entry(bseq).or_insert((b.record, p.key, recipe, kind));
            if b.completed.load(Ordering::Acquire) || b.orphan.load(Ordering::Acquire) {
                continue;
            }
            let running = b.is_in_driver() || b.job.try_lock().is_ok_and(|g| g.is_none());
            let required = b.sent.load(Ordering::Acquire)
                && (b.wanted.load(Ordering::Acquire) || b.blocks() || b.by_submit.load(Ordering::Acquire));
            if !running && !required {
                continue;
            }
            if !seen_pending.insert(Arc::as_ptr(b) as usize) {
                continue;
            }
            let tl = b.timeline.snapshot();
            let started_us = tl.earliest_started_us();
            let elapsed_ms = if started_us != 0 {
                now_us.saturating_sub(started_us) / 1000
            } else {
                0
            };
            pending_items.push(UnfinishedDrainItem {
                kind: kind.to_string(),
                build_seq: tl.build_seq,
                drv_seq: tl.driver_seq,
                stage: BuildStage::from_u8(tl.live_stage).as_str(),
                elapsed_ms,
                record: b.record,
                key: p.key,
                recipe,
                dxil_bytes: 0,
            });
        }
    }

    let mut out = Vec::new();
    let mut seen_bseq = HashSet::<u64>::new();
    if let Ok(reg) = ACTIVE_DRIVER_COMPILE_REGISTRY.try_lock() {
        for entry in reg.iter() {
            let (meta_rec, key, recipe, meta_kind) = pending_meta
                .get(&entry.build_seq)
                .copied()
                .unwrap_or((0, 0, 0, ""));
            let stage = entry
                .build
                .as_ref()
                .and_then(Weak::upgrade)
                .map_or(BuildStage::DriverCompiling.as_str(), |b| b.live_stage().as_str());
            let record = if entry.record != 0 { entry.record } else { meta_rec };
            let kind = if entry.kind.is_empty() && !meta_kind.is_empty() {
                meta_kind.to_string()
            } else {
                entry.kind.clone()
            };
            if entry.build_seq != 0 {
                seen_bseq.insert(entry.build_seq);
            }
            out.push(UnfinishedDrainItem {
                kind,
                build_seq: entry.build_seq,
                drv_seq: entry.drv_seq,
                stage,
                elapsed_ms: now_us.saturating_sub(entry.started_us) / 1000,
                record,
                key,
                recipe,
                dxil_bytes: entry.dxil_bytes,
            });
        }
    }

    for item in pending_items {
        if item.build_seq != 0 && seen_bseq.contains(&item.build_seq) {
            continue;
        }
        out.push(item);
    }

    out.sort_by(|a, b| {
        b.elapsed_ms
            .cmp(&a.elapsed_ms)
            .then_with(|| a.build_seq.cmp(&b.build_seq))
            .then_with(|| a.drv_seq.cmp(&b.drv_seq))
    });
    out
}

fn drain_for_cutoff_leader(
    start: std::time::Instant,
    deadline: std::time::Instant,
    max_wait: std::time::Duration,
) {
    // Stop new speculative producers FIRST before polling idle state.
    begin_warm_cutoff();
    let mut last_log = start;
    let mut timed_out = false;
    let mut unfinished_count = 0usize;
    loop {
        let snap = sample_drain_poll();
        if is_drain_idle(snap) {
            break;
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            timed_out = true;
            let unfinished = collect_unfinished_for_cutoff();
            unfinished_count = unfinished.len();
            let (tickets_total, tickets_exec, tickets_promoted, tickets_other) =
                outstanding_ticket_breakdown();
            crate::xlog_warn!(
                "D3D12.X: warm drain unfinished (count={}, tickets={} [exec={}, promoted={}, other={}], bound_s={}):",
                unfinished_count,
                tickets_total,
                tickets_exec,
                tickets_promoted,
                tickets_other,
                max_wait.as_secs(),
            );
            for item in unfinished.iter().take(64) {
                crate::xlog_warn!(
                    "  unfinished: kind={} build_seq={} drv_seq={} stage={} elapsed_ms={} record={:016x} key={:016x} recipe={:016x} dxil_bytes={}",
                    item.kind,
                    item.build_seq,
                    item.drv_seq,
                    item.stage,
                    item.elapsed_ms,
                    item.record,
                    item.key,
                    item.recipe,
                    item.dxil_bytes,
                );
            }
            break;
        }
        if now.saturating_duration_since(last_log) >= std::time::Duration::from_secs(5) {
            let req_str = snap
                .required_queued
                .map_or_else(|| "busy".to_string(), |n| n.to_string());
            let (_, tickets_exec, tickets_promoted, tickets_other) =
                outstanding_ticket_breakdown();
            crate::xlog_info!(
                "D3D12.X: warm drain waiting ({} s / {} s): tickets={} (exec={} promoted={} other={}) running={} required_queued={} active_driver={} active_writes={}",
                start.elapsed().as_secs(),
                max_wait.as_secs(),
                snap.tickets,
                tickets_exec,
                tickets_promoted,
                tickets_other,
                snap.running,
                req_str,
                snap.active_driver,
                snap.active_writes,
            );
            last_log = now;
        }
        let rem = deadline.saturating_duration_since(now);
        std::thread::sleep(rem.min(std::time::Duration::from_millis(25)));
    }
    let report = super::real::driver_cache::verify_written_blobs();
    let tickets = outstanding_required_tickets();
    let status = classify_warm_drain_status(timed_out, unfinished_count, tickets, report);
    let marker = format_warm_drain_marker(
        status,
        start.elapsed().as_millis(),
        report,
        unfinished_count,
        tickets,
    );
    match status {
        WarmDrainStatus::Complete => crate::xlog_info!("{marker}"),
        WarmDrainStatus::TimedOut | WarmDrainStatus::Failed => crate::xlog_warn!("{marker}"),
    }
    #[cfg(test)]
    {
        WARM_DRAIN_MARKERS_EMITTED.fetch_add(1, Ordering::AcqRel);
        *LAST_WARM_DRAIN_MARKER
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(marker);
    }
    crate::log::flush();
}

/// Enter warm-mode cutoff and drain running/required builds, active driver compiles, and active
/// disk blob writes up to `max_wait`, then verify written blobs and emit one explicit completion
/// marker (`COMPLETE`, `TIMED_OUT`, or `FAILED`). Concurrent callers block until the leader
/// finishes; ONLY the single leader receives `Some(ShutdownExitOwner)`.
pub fn drain_for_cutoff(max_wait: std::time::Duration) -> Option<ShutdownExitOwner> {
    WARM_DRAIN_GATE.run_once(max_wait, |start, deadline| {
        drain_for_cutoff_leader(start, deadline, max_wait);
    })
}

/// If `UCL_WARM_DRAIN_MAX_SECS > 0`, perform warm-mode cutoff and bounded drain once before exit.
/// Concurrent exit triggers serialize on `WARM_DRAIN_GATE` until draining completes; ONLY the
/// single leader receives `Some(ShutdownExitOwner)`.
pub fn maybe_drain_for_warm_cutoff() -> Option<ShutdownExitOwner> {
    let secs = warm_drain_max_secs();
    if secs == 0 {
        return WARM_DRAIN_GATE.run_once(std::time::Duration::ZERO, |_, _| {});
    }
    drain_for_cutoff(std::time::Duration::from_secs(secs))
}

fn run_common_shutdown_finalizer(reason: &str, before_report: impl FnOnce()) {
    super::gpu_history::wait_for_report();
    before_report();
    crate::report::write_final(None);
    crate::ram_telemetry::flush_final(reason);
    crate::gpu::recomp::pso::log_final_telemetry();
    crate::log::flush();
    shutdown_used();
    super::real::shutdown_indirect_split_records(std::time::Duration::from_millis(500));
    crate::log::flush();
}

/// Common shutdown entry point shared by `UCL_RUN_SECONDS` and `WM_CLOSE`.
///
/// Serializes overlapping exit triggers on `WARM_DRAIN_GATE`:
/// - The single leader runs `before_drain`, performs warm cutoff drain when
///   `UCL_WARM_DRAIN_MAX_SECS > 0`, then runs the ONE common shutdown finalizer
///   (`gpu_history::wait_for_report`, `before_report`, `report::write_final`,
///   `ram_telemetry::flush_final`, `pso::log_final_telemetry`, `shutdown_used`,
///   `shutdown_indirect_split_records`, and `log::flush`) BEFORE publishing `DrainState::Done`,
///   returning `Some(ShutdownExitOwner)` authorizing process exit.
/// - Concurrent and late followers block until drain + finalization complete and receive `None`,
///   performing no duplicate finalization and never racing to `ExitProcess` / `end_title`.
#[must_use]
pub fn finish_for_shutdown(
    reason: &str,
    before_drain: impl FnOnce(),
    before_report: impl FnOnce(),
) -> Option<ShutdownExitOwner> {
    let secs = warm_drain_max_secs();
    let max_wait = std::time::Duration::from_secs(secs);
    WARM_DRAIN_GATE.run_once_with_finalizer(
        max_wait,
        |start, deadline| {
            before_drain();
            if secs > 0 {
                drain_for_cutoff_leader(start, deadline, max_wait);
            }
        },
        || {
            run_common_shutdown_finalizer(reason, before_report);
        },
    )
}

#[cfg(test)]
mod warm_drain_tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::*;
    use super::super::real::driver_cache::BlobVerifyReport;

    #[test]
    fn warm_drain_status_and_idle_snapshot_fail_closed() {
        let clean = BlobVerifyReport {
            expected: 2,
            written: 2,
            failed_stores: 0,
            blobs_ok: 2,
            bad: 0,
            tmp: 0,
        };
        assert_eq!(
            classify_warm_drain_status(false, 0, 0, clean),
            WarmDrainStatus::Complete
        );
        // Timeout with unfinished == 0 and tickets == 0 MUST NEVER be COMPLETE!
        assert_eq!(
            classify_warm_drain_status(true, 0, 0, clean),
            WarmDrainStatus::TimedOut
        );
        assert_eq!(
            classify_warm_drain_status(true, 1, 0, clean),
            WarmDrainStatus::TimedOut
        );
        assert_eq!(
            classify_warm_drain_status(false, 0, 1, clean),
            WarmDrainStatus::TimedOut
        );
        // Any failed store, bad blob, leftover tmp, or blobs_ok != expected => FAILED!
        assert_eq!(
            classify_warm_drain_status(
                false,
                0,
                0,
                BlobVerifyReport {
                    expected: 1,
                    written: 0,
                    failed_stores: 1,
                    blobs_ok: 0,
                    bad: 0,
                    tmp: 0,
                }
            ),
            WarmDrainStatus::Failed
        );
        assert_eq!(
            classify_warm_drain_status(
                false,
                0,
                0,
                BlobVerifyReport {
                    expected: 2,
                    written: 2,
                    failed_stores: 0,
                    blobs_ok: 1,
                    bad: 1,
                    tmp: 0,
                }
            ),
            WarmDrainStatus::Failed
        );
        assert_eq!(
            classify_warm_drain_status(
                false,
                0,
                0,
                BlobVerifyReport {
                    expected: 0,
                    written: 0,
                    failed_stores: 0,
                    blobs_ok: 0,
                    bad: 0,
                    tmp: 1,
                }
            ),
            WarmDrainStatus::Failed
        );

        // `DrainPollSnapshot` treats missing cutoff, `try_lock` miss (`None`), or non-zero
        // tickets/running/driver/writes as busy.
        let idle = DrainPollSnapshot {
            cutoff: true,
            required_queued: Some(0),
            tickets: 0,
            running: 0,
            active_driver: 0,
            active_writes: 0,
        };
        assert!(idle.is_tentatively_idle());
        assert!(!DrainPollSnapshot { cutoff: false, ..idle }.is_tentatively_idle());
        assert!(!DrainPollSnapshot { required_queued: None, ..idle }.is_tentatively_idle());
        assert!(!DrainPollSnapshot { required_queued: Some(1), ..idle }.is_tentatively_idle());
        assert!(!DrainPollSnapshot { tickets: 1, ..idle }.is_tentatively_idle());
        assert!(!DrainPollSnapshot { running: 1, ..idle }.is_tentatively_idle());
        assert!(!DrainPollSnapshot { active_driver: 1, ..idle }.is_tentatively_idle());
        assert!(!DrainPollSnapshot { active_writes: 1, ..idle }.is_tentatively_idle());
    }

    #[test]
    fn overlapping_exit_triggers_serialize_until_drain_completes_once() {
        const CHILD: &str = "UCL_TEST_WARM_DRAIN_OVERLAP_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let cache_dir = std::env::temp_dir().join(format!(
                "ucl-warm-drain-overlap-{}-{}",
                std::process::id(),
                timeline_now_us(),
            ));
            let _ = std::fs::create_dir_all(&cache_dir);
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "hle::d3d12x::pso_async::warm_drain_tests::overlapping_exit_triggers_serialize_until_drain_completes_once",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("UCL_WARM_DRAIN_MAX_SECS", "5")
                .env("UCL_DXIL_CACHE", &cache_dir)
                .output()
                .unwrap();
            let _ = std::fs::remove_dir_all(&cache_dir);
            assert!(
                output.status.success(),
                "child test failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }

        assert_eq!(warm_drain_max_secs(), 5);
        assert!(!is_warm_cutoff());
        assert_eq!(WARM_DRAIN_MARKERS_EMITTED.load(Ordering::Acquire), 0);

        // Hold an outstanding RequiredBuildTicket across both overlapping exit callers.
        let ticket = acquire_required_ticket();
        assert_eq!(outstanding_required_tickets(), 1);
        let ticket_released = Arc::new(AtomicBool::new(false));

        // Thread 1 triggers exit drain first and transitions Idle -> InProgress.
        let t1 = std::thread::spawn(move || {
            let started = std::time::Instant::now();
            let is_owner = maybe_drain_for_warm_cutoff().is_some();
            (started.elapsed(), is_owner)
        });

        // Wait until Thread 1 has entered InProgress and activated WARM_CUTOFF.
        let wait_start = std::time::Instant::now();
        while !(WARM_DRAIN_GATE.is_in_progress() && is_warm_cutoff()) {
            assert!(
                wait_start.elapsed() < std::time::Duration::from_secs(2),
                "thread 1 did not enter InProgress + WARM_CUTOFF in time"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        // Thread 2 arrives concurrently while Thread 1 is draining with the ticket still held.
        let t2_ready = Arc::new(std::sync::Barrier::new(2));
        let t2_ready_worker = t2_ready.clone();
        let t2_returned_early = Arc::new(AtomicBool::new(false));
        let t2_early_flag = t2_returned_early.clone();
        let released_for_t2 = ticket_released.clone();
        let t2_done_at = Arc::new(Mutex::new(None::<std::time::Instant>));
        let t2_done_slot = t2_done_at.clone();
        let t2 = std::thread::spawn(move || {
            t2_ready_worker.wait();
            let started = std::time::Instant::now();
            let is_owner = maybe_drain_for_warm_cutoff().is_some();
            let finished_at = std::time::Instant::now();
            if !released_for_t2.load(Ordering::Acquire) {
                t2_early_flag.store(true, Ordering::Release);
            }
            *t2_done_slot.lock().unwrap() = Some(finished_at);
            (started.elapsed(), is_owner)
        });
        t2_ready.wait();

        // Hold the required ticket for 90 ms after Thread 2 starts and verify neither finishes early.
        std::thread::sleep(std::time::Duration::from_millis(90));
        assert!(
            !t2_returned_early.load(Ordering::Acquire),
            "thread 2 returned early while required ticket was still held!"
        );
        assert!(
            t2_done_at.lock().unwrap().is_none() && !t2.is_finished(),
            "thread 2 must remain blocked on WarmDrainGate until thread 1 finishes draining"
        );
        assert!(!t1.is_finished(), "thread 1 must remain draining while ticket is held");
        assert_eq!(
            WARM_DRAIN_MARKERS_EMITTED.load(Ordering::Acquire),
            0,
            "completion marker must not be emitted while ticket is held"
        );

        // Drop the ticket and confirm both threads finish cleanly after release.
        ticket_released.store(true, Ordering::Release);
        let release_at = std::time::Instant::now();
        drop(ticket);
        assert_eq!(outstanding_required_tickets(), 0);

        let (t1_elapsed, t1_owner) = t1.join().expect("thread 1 panicked");
        let (t2_elapsed, t2_owner) = t2.join().expect("thread 2 panicked");
        assert!(t1_owner, "leader thread 1 must receive exit-owner token");
        assert!(!t2_owner, "follower thread 2 must NOT receive exit-owner token");
        assert!(
            !t2_returned_early.load(Ordering::Acquire),
            "thread 2 must never return before the ticket dropped and leader finished"
        );
        let t2_finished_at = t2_done_at
            .lock()
            .unwrap()
            .expect("thread 2 finished timestamp");
        assert!(
            t2_finished_at >= release_at,
            "thread 2 finished before ticket release"
        );
        assert!(
            t1_elapsed >= std::time::Duration::from_millis(80),
            "thread 1 elapsed too short: {t1_elapsed:?}"
        );
        assert!(
            t2_elapsed >= std::time::Duration::from_millis(80),
            "thread 2 elapsed too short: {t2_elapsed:?}"
        );
        assert_eq!(
            WARM_DRAIN_MARKERS_EMITTED.load(Ordering::Acquire),
            1,
            "completion marker must be emitted exactly once across overlapping triggers"
        );
        let marker = LAST_WARM_DRAIN_MARKER
            .lock()
            .unwrap()
            .clone()
            .expect("marker recorded");
        assert!(
            marker.starts_with("D3D12.X: warm drain COMPLETE (")
                && marker.contains("expected=0, written=0, failed_stores=0, blobs_ok=0/0, bad=0, tmp=0, unfinished=0, tickets=0"),
            "unexpected completion marker: {marker}"
        );

        // A third caller arriving after Done returns immediately without re-emitting the marker.
        let c3_start = std::time::Instant::now();
        assert!(
            maybe_drain_for_warm_cutoff().is_none(),
            "late caller arriving after Done must NOT receive exit-owner token"
        );
        let c3_elapsed = c3_start.elapsed();
        assert!(
            c3_elapsed < std::time::Duration::from_millis(50),
            "third caller after Done should return immediately, took {c3_elapsed:?}"
        );
        assert_eq!(
            WARM_DRAIN_MARKERS_EMITTED.load(Ordering::Acquire),
            1,
            "third caller must not emit a duplicate completion marker"
        );
    }

    #[test]
    fn follower_waits_past_deadline_until_leader_finishes_drain() {
        let gate = Arc::new(WarmDrainGate::new());
        let entered = Arc::new(std::sync::Barrier::new(2));
        let leader_done = Arc::new(AtomicBool::new(false));

        let g1 = gate.clone();
        let e1 = entered.clone();
        let d1 = leader_done.clone();
        let leader = std::thread::spawn(move || {
            let owner = g1.run_once(std::time::Duration::from_millis(10), |_start, _deadline| {
                e1.wait();
                // Stay in the leader drain well beyond `max_wait` (10 ms) to exercise
                // post-deadline verification + marker emission + log flush.
                std::thread::sleep(std::time::Duration::from_millis(80));
                d1.store(true, Ordering::Release);
            });
            assert!(owner.is_some(), "leader must receive exit-owner token");
        });

        entered.wait();
        assert!(gate.is_in_progress());

        let g2 = gate.clone();
        let d2 = leader_done.clone();
        let follower_saw_done = Arc::new(AtomicBool::new(false));
        let f2 = follower_saw_done.clone();
        let follower = std::thread::spawn(move || {
            let owner = g2.run_once(std::time::Duration::from_millis(10), |_, _| {
                panic!("follower must never execute drain closure");
            });
            assert!(owner.is_none(), "follower must NOT receive exit-owner token");
            f2.store(d2.load(Ordering::Acquire), Ordering::Release);
        });

        std::thread::sleep(std::time::Duration::from_millis(35));
        assert!(
            !follower.is_finished(),
            "follower must remain blocked past deadline while leader is still InProgress"
        );

        leader.join().expect("leader panicked");
        follower.join().expect("follower panicked");
        assert!(
            follower_saw_done.load(Ordering::Acquire),
            "follower must wake strictly after leader finishes and DrainFinishGuard marks Done"
        );
    }

    #[test]
    fn warm_cutoff_seals_new_foreground_demand_while_existing_work_finishes() {
        const CHILD: &str = "UCL_TEST_WARM_CUTOFF_SEAL_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "hle::d3d12x::pso_async::warm_drain_tests::warm_cutoff_seals_new_foreground_demand_while_existing_work_finishes",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "child test failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }

        assert!(!is_warm_cutoff());
        assert!(!workers::should_seal_new_schedule_for_cutoff(false));
        assert!(workers::should_seal_new_schedule_for_cutoff(true));
        assert_eq!(outstanding_required_tickets(), 0);

        let q = BuildQueue::new();

        // 1) Admitted foreground build before cutoff holds 1 ticket across promote and completes.
        let fg_runs = Arc::new(AtomicUsize::new(0));
        let fg_runs_c = fg_runs.clone();
        let existing_fg = Arc::new(Build::new(
            Box::new(move || {
                fg_runs_c.fetch_add(1, Ordering::AcqRel);
                0x7001
            }),
            false,
        ));
        existing_fg.sent.store(true, Ordering::Release);
        workers::enqueue_on(&q, &existing_fg, Priority::BoundSoon, false);
        assert!(existing_fg.queued.lock().unwrap().is_some());
        assert!(existing_fg.queued_required.load(Ordering::Acquire));
        assert_eq!(outstanding_required_tickets(), 1);
        existing_fg.promote(Priority::Foreground);
        assert_eq!(
            outstanding_required_tickets(),
            1,
            "promoting an already-required foreground build must not duplicate its ticket"
        );

        // 2) Speculative preload queued before cutoff holds 0 tickets until promoted.
        let pre_runs = Arc::new(AtomicUsize::new(0));
        let pre_runs_c = pre_runs.clone();
        let existing_preload = Arc::new(Build::new(
            Box::new(move || {
                pre_runs_c.fetch_add(1, Ordering::AcqRel);
                0x7002
            }),
            false,
        ));
        existing_preload.sent.store(true, Ordering::Release);
        workers::enqueue_on(&q, &existing_preload, Priority::Preload, true);
        assert!(existing_preload.queued.lock().unwrap().is_some());
        assert!(!existing_preload.queued_required.load(Ordering::Acquire));
        assert_eq!(outstanding_required_tickets(), 1);

        // Activate warm-mode cutoff.
        begin_warm_cutoff();
        assert!(is_warm_cutoff());

        // Existing foreground build may still be escalated after cutoff without duplicating tickets.
        existing_fg.promote(Priority::Blocking);
        assert!(existing_fg.queued.lock().unwrap().is_some());
        assert_eq!(outstanding_required_tickets(), 1);

        // Unstarted speculative preload promoted after cutoff is cancelled instead of admitted.
        existing_preload.promote(Priority::Blocking);
        assert!(existing_preload.queued.lock().unwrap().is_none());
        assert!(!existing_preload.sent.load(Ordering::Acquire));
        assert_eq!(outstanding_required_tickets(), 1);

        // Brand-new external foreground demand after cutoff is sealed across all admission paths.
        let new_runs = Arc::new(AtomicUsize::new(0));
        let make_new_build = |counter: &Arc<AtomicUsize>| {
            let c = counter.clone();
            Arc::new(Build::new(
                Box::new(move || {
                    c.fetch_add(1, Ordering::AcqRel);
                    0x7099
                }),
                false,
            ))
        };
        let new_bound = make_new_build(&new_runs);
        workers::schedule(&new_bound, Priority::BoundSoon, false, None);
        assert!(!new_bound.sent.load(Ordering::Acquire));
        assert!(new_bound.queued.lock().unwrap().is_none());

        let new_fg = make_new_build(&new_runs);
        workers::schedule(&new_fg, Priority::Foreground, false, None);
        assert!(!new_fg.sent.load(Ordering::Acquire));
        assert!(new_fg.queued.lock().unwrap().is_none());

        let new_enq = make_new_build(&new_runs);
        new_enq.sent.store(true, Ordering::Release);
        workers::enqueue_foreground(&new_enq);
        assert!(new_enq.queued.lock().unwrap().is_none());

        let c_bf = new_runs.clone();
        assert_eq!(
            workers::build_foreground(Box::new(move || {
                c_bf.fetch_add(1, Ordering::AcqRel);
                0x70AA
            })),
            0,
            "build_foreground after cutoff must return 0 immediately without admitting or deadlocking"
        );

        let new_blocking = make_new_build(&new_runs);
        {
            let _want = new_blocking.want_guard();
            workers::schedule(&new_blocking, Priority::Blocking, false, None);
        }
        assert!(
            new_blocking.completed.load(Ordering::Acquire)
                && new_blocking.real.load(Ordering::Acquire) == 0,
            "unsent blocking demand under cutoff must complete with 0 so waiters never deadlock"
        );

        let new_lazy = make_new_build(&new_runs);
        let p_lazy = Arc::new(Pending {
            build: new_lazy.clone(),
            driver: AtomicUsize::new(0),
            compute: false,
            key: 0,
            manifest_recipe: AtomicU64::new(0),
            track_used: false,
            used: AtomicBool::new(false),
            late: AtomicBool::new(false),
            spared: AtomicBool::new(false),
            on_use: Mutex::new(None),
        });
        assert_eq!(resolve_pending(&p_lazy, 0x9999), 0x9999);
        assert!(!want_ahead(&p_lazy));
        need_pending_by_submit(&p_lazy);
        assert!(!new_lazy.sent.load(Ordering::Acquire));
        assert!(!new_lazy.by_submit.load(Ordering::Acquire));
        assert_eq!(outstanding_required_tickets(), 1);

        // Drain the isolated queue: ONLY the pre-cutoff foreground build runs and releases its ticket.
        while q.try_run_one() {}
        assert_eq!(fg_runs.load(Ordering::Acquire), 1);
        assert_eq!(existing_fg.real.load(Ordering::Acquire), 0x7001);
        assert_eq!(pre_runs.load(Ordering::Acquire), 0);
        assert_eq!(new_runs.load(Ordering::Acquire), 0);
        assert_eq!(outstanding_required_tickets(), 0);
    }

    #[repr(C)]
    struct TestRestoreFakePso {
        _vtable: *const usize,
        refs: AtomicUsize,
    }

    unsafe extern "system" fn test_restore_fake_add_ref(this: *mut std::ffi::c_void) -> u32 {
        (*(this as *mut TestRestoreFakePso))
            .refs
            .fetch_add(1, Ordering::Relaxed) as u32
            + 1
    }

    unsafe extern "system" fn test_restore_fake_release(this: *mut std::ffi::c_void) -> u32 {
        (*(this as *mut TestRestoreFakePso))
            .refs
            .fetch_sub(1, Ordering::Relaxed) as u32
            - 1
    }

    #[test]
    fn post_cutoff_restoration_rejects_new_exact_admission_and_leaves_state_unchanged() {
        const CHILD: &str = "UCL_TEST_POST_CUTOFF_RESTORE_NEW_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "hle::d3d12x::pso_async::warm_drain_tests::post_cutoff_restoration_rejects_new_exact_admission_and_leaves_state_unchanged",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "child test failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }

        assert!(!is_warm_cutoff());
        assert_eq!(outstanding_required_tickets(), 0);

        let vtable = [
            0usize,
            test_restore_fake_add_ref as usize,
            test_restore_fake_release as usize,
        ];
        let mut first = TestRestoreFakePso {
            _vtable: vtable.as_ptr(),
            refs: AtomicUsize::new(1),
        };
        let mut replacement = TestRestoreFakePso {
            _vtable: vtable.as_ptr(),
            refs: AtomicUsize::new(1),
        };
        let first_raw = &mut first as *mut TestRestoreFakePso as usize;
        let replacement_raw = &mut replacement as *mut TestRestoreFakePso as usize;
        let next = Arc::new(AtomicUsize::new(first_raw));
        let calls = Arc::new(AtomicUsize::new(0));
        let build_next = next.clone();
        let build_calls = calls.clone();
        let recipe = Recipe::new(move || {
            build_calls.fetch_add(1, Ordering::AcqRel);
            build_next.load(Ordering::Acquire)
        });
        let build = Arc::new(Build::new_keyed(
            recipe.initial_job(),
            false,
            None,
            Some(recipe.clone()),
        ));
        let initial = build.job.lock().unwrap().take().unwrap();
        complete(&build, initial());
        assert_eq!(calls.load(Ordering::Acquire), 1);

        let stats = Arc::new(PipelinePressureCounters::default());
        let coordinator =
            RestorationCoordinator::<2, 2>::new_with_pressure_stats(701, Some(stats.clone()))
                .unwrap();
        let pin = recipe.pin_with_residency(first_raw).0.unwrap();
        let evicted = coordinator
            .install_eviction(&build, pin.ledger_identity())
            .unwrap()
            .commit();
        drop(pin);
        assert_eq!(
            try_evict_current(&build),
            EvictResult::Evicted { generation: 1 }
        );
        next.store(replacement_raw, Ordering::Release);

        let q = BuildQueue::new();
        begin_warm_cutoff();
        assert!(is_warm_cutoff());

        let before_pending = q.pending_counts();
        assert!(coordinator.receipts.records(2).is_empty());
        assert!(coordinator.attempts.lock().unwrap().is_empty());
        assert_eq!(
            coordinator.evicted.state(&evicted),
            Some(EvictedBuildState::Evicted)
        );
        assert_eq!(stats.snapshot(), PipelinePressureStats::default());
        assert_eq!(stats.rehydrate_quick_misses.load(Ordering::Relaxed), 0);
        assert_eq!(outstanding_required_tickets(), 0);

        // Forced post-cutoff admission for a brand-new exact eviction must be rejected for both
        // foreground and background priorities without mutating queue, receipts, ledger, or stats.
        assert!(
            coordinator
                .request_exact_on(&evicted, RehydratePriority::Foreground, &q)
                .is_none(),
            "new foreground exact restoration after cutoff must be rejected"
        );
        assert!(
            coordinator
                .request_exact_on(&evicted, RehydratePriority::Background, &q)
                .is_none(),
            "new background exact restoration after cutoff must be rejected"
        );

        assert_eq!(q.pending_counts(), before_pending);
        assert!(!q.try_run_one());
        assert!(coordinator.receipts.records(2).is_empty());
        assert!(coordinator.attempts.lock().unwrap().is_empty());
        assert_eq!(
            coordinator.evicted.state(&evicted),
            Some(EvictedBuildState::Evicted)
        );
        assert_eq!(stats.snapshot(), PipelinePressureStats::default());
        assert_eq!(stats.rehydrate_quick_misses.load(Ordering::Relaxed), 0);
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert_eq!(outstanding_required_tickets(), 0);

        assert!(build.clear_eviction_token(&evicted));
        assert!(coordinator.evicted.finish(&evicted, EvictedBuildState::Poisoned));
        assert!(coordinator.evicted.retire(&evicted));
        drop(build);
        drop(recipe);
        assert_eq!(first.refs.load(Ordering::Relaxed), 0);
        assert_eq!(replacement.refs.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn post_cutoff_restoration_rejects_background_promotion_while_allowing_join_on_required() {
        const CHILD: &str = "UCL_TEST_POST_CUTOFF_RESTORE_PROMO_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "hle::d3d12x::pso_async::warm_drain_tests::post_cutoff_restoration_rejects_background_promotion_while_allowing_join_on_required",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "child test failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }

        assert!(!is_warm_cutoff());
        assert_eq!(outstanding_required_tickets(), 0);

        let vtable = [
            0usize,
            test_restore_fake_add_ref as usize,
            test_restore_fake_release as usize,
        ];
        let mut first_bg = TestRestoreFakePso {
            _vtable: vtable.as_ptr(),
            refs: AtomicUsize::new(1),
        };
        let mut repl_bg = TestRestoreFakePso {
            _vtable: vtable.as_ptr(),
            refs: AtomicUsize::new(1),
        };
        let mut first_req = TestRestoreFakePso {
            _vtable: vtable.as_ptr(),
            refs: AtomicUsize::new(1),
        };
        let mut repl_req = TestRestoreFakePso {
            _vtable: vtable.as_ptr(),
            refs: AtomicUsize::new(1),
        };
        let first_bg_raw = &mut first_bg as *mut TestRestoreFakePso as usize;
        let repl_bg_raw = &mut repl_bg as *mut TestRestoreFakePso as usize;
        let first_req_raw = &mut first_req as *mut TestRestoreFakePso as usize;
        let repl_req_raw = &mut repl_req as *mut TestRestoreFakePso as usize;

        let next_bg = Arc::new(AtomicUsize::new(first_bg_raw));
        let calls_bg = Arc::new(AtomicUsize::new(0));
        let nb = next_bg.clone();
        let cb = calls_bg.clone();
        let recipe_bg = Recipe::new(move || {
            cb.fetch_add(1, Ordering::AcqRel);
            nb.load(Ordering::Acquire)
        });
        let build_bg = Arc::new(Build::new_keyed(
            recipe_bg.initial_job(),
            false,
            None,
            Some(recipe_bg.clone()),
        ));
        let init_bg = build_bg.job.lock().unwrap().take().unwrap();
        complete(&build_bg, init_bg());

        let next_req = Arc::new(AtomicUsize::new(first_req_raw));
        let calls_req = Arc::new(AtomicUsize::new(0));
        let nr = next_req.clone();
        let cr = calls_req.clone();
        let recipe_req = Recipe::new(move || {
            cr.fetch_add(1, Ordering::AcqRel);
            nr.load(Ordering::Acquire)
        });
        let build_req = Arc::new(Build::new_keyed(
            recipe_req.initial_job(),
            false,
            None,
            Some(recipe_req.clone()),
        ));
        let init_req = build_req.job.lock().unwrap().take().unwrap();
        complete(&build_req, init_req());

        let stats = Arc::new(PipelinePressureCounters::default());
        let coordinator =
            RestorationCoordinator::<4, 4>::new_with_pressure_stats(702, Some(stats.clone()))
                .unwrap();

        let pin_bg = recipe_bg.pin_with_residency(first_bg_raw).0.unwrap();
        let evicted_bg = coordinator
            .install_eviction(&build_bg, pin_bg.ledger_identity())
            .unwrap()
            .commit();
        drop(pin_bg);
        assert_eq!(
            try_evict_current(&build_bg),
            EvictResult::Evicted { generation: 1 }
        );
        next_bg.store(repl_bg_raw, Ordering::Release);

        let pin_req = recipe_req.pin_with_residency(first_req_raw).0.unwrap();
        let evicted_req = coordinator
            .install_eviction(&build_req, pin_req.ledger_identity())
            .unwrap()
            .commit();
        drop(pin_req);
        assert_eq!(
            try_evict_current(&build_req),
            EvictResult::Evicted { generation: 1 }
        );
        next_req.store(repl_req_raw, Ordering::Release);

        let q = BuildQueue::new();

        // Pre-cutoff: queue one speculative background attempt (0 tickets) and one required
        // foreground attempt (1 ticket).
        let bg_ticket = coordinator
            .request_exact_on(&evicted_bg, RehydratePriority::Background, &q)
            .expect("pre-cutoff background restoration");
        assert_eq!(q.pending_counts()[Priority::Speculative.index()], 1);
        assert_eq!(q.pending_counts()[Priority::Foreground.index()], 0);
        assert_eq!(outstanding_required_tickets(), 0);

        let req_ticket = coordinator
            .request_exact_on(&evicted_req, RehydratePriority::Foreground, &q)
            .expect("pre-cutoff foreground restoration");
        assert_eq!(q.pending_counts()[Priority::Speculative.index()], 1);
        assert_eq!(q.pending_counts()[Priority::Foreground.index()], 1);
        assert_eq!(
            outstanding_required_tickets(),
            1,
            "foreground admission must transfer a single ticket without double-ticketing"
        );

        // Activate warm cutoff and snapshot queue, receipts, counters, and tickets.
        begin_warm_cutoff();
        assert!(is_warm_cutoff());

        let before_pending = q.pending_counts();
        let before_stats = stats.snapshot();
        let before_tickets = outstanding_required_tickets();
        let bg_attempt = coordinator
            .attempts
            .lock()
            .unwrap()
            .iter()
            .find(|a| a.token.exact(bg_ticket.token()))
            .cloned()
            .expect("background attempt present");
        let bg_job = bg_attempt
            .job
            .lock()
            .unwrap()
            .clone()
            .expect("background job queued");
        assert!(!bg_attempt.is_required() && !bg_attempt.is_foreground());

        // Forced post-cutoff promotion of the existing speculative background attempt MUST fail
        // via both `request_exact_on(Foreground)` and `promote_foreground_job`, leaving queue,
        // receipts, tickets, flags, and counters unchanged.
        assert!(
            coordinator
                .request_exact_on(&evicted_bg, RehydratePriority::Foreground, &q)
                .is_none(),
            "post-cutoff foreground request must not promote speculative background attempt"
        );
        assert!(
            !bg_attempt.promote_foreground_job(&bg_job),
            "post-cutoff promote_foreground_job must reject unrequired background attempt"
        );
        assert_eq!(q.pending_counts(), before_pending);
        assert_eq!(outstanding_required_tickets(), before_tickets);
        assert_eq!(stats.snapshot(), before_stats);
        assert!(!bg_attempt.is_required() && !bg_attempt.is_foreground());
        let records = coordinator.receipts.records(4);
        assert_eq!(records.len(), 2);
        let bg_rec = records
            .iter()
            .find(|r| r.token.exact(bg_ticket.token()))
            .expect("background receipt present");
        assert_eq!(bg_rec.state, RehydrateCompletion::Queued);
        assert_eq!(bg_rec.priority, RehydratePriority::Background);

        // Joining the ALREADY-REQUIRED foreground attempt after cutoff IS permitted without
        // mutating queue, receipts, counters, or duplicating tickets.
        let joined = coordinator
            .request_exact_on(&evicted_req, RehydratePriority::Foreground, &q)
            .expect("joining an already-required restoration must remain allowed after cutoff");
        assert!(joined.token().exact(req_ticket.token()));
        assert_eq!(q.pending_counts(), before_pending);
        assert_eq!(outstanding_required_tickets(), before_tickets);
        assert_eq!(stats.snapshot(), before_stats);

        // Drain the foreground band: the pre-cutoff required job finishes and releases its ticket.
        assert!(q.try_run_one_between(Priority::BoundSoon, Priority::Blocking));
        let pin1 = req_ticket.wait_and_take_pin().expect("required restoration pin");
        let pin2 = joined.wait_and_take_pin().expect("joined restoration pin");
        assert_eq!(pin1.raw(), repl_req_raw);
        assert_eq!(pin2.raw(), repl_req_raw);
        assert_eq!(calls_req.load(Ordering::Acquire), 2);
        assert_eq!(outstanding_required_tickets(), 0);

        // Even if a worker later pops the leftover speculative background job under cutoff, it
        // bails out as Refused without running the rebuild recipe.
        assert!(q.try_run_one());
        assert_eq!(
            bg_ticket.wait_and_take_pin().err(),
            Some(RehydrateCompletion::Refused)
        );
        assert_eq!(calls_bg.load(Ordering::Acquire), 1);
        assert_eq!(outstanding_required_tickets(), 0);

        drop(pin1);
        drop(pin2);
        drop(joined);
        drop(req_ticket);
        drop(bg_ticket);
        drop(bg_job);
        drop(bg_attempt);
        assert_eq!(coordinator.reconcile(4), 2);

        let raw_owner_req = build_req.real.swap(0, Ordering::AcqRel);
        assert!(build_bg.clear_eviction_token(&evicted_bg));
        assert!(coordinator.evicted.finish(&evicted_bg, EvictedBuildState::Poisoned));
        assert!(coordinator.evicted.retire(&evicted_bg));
        drop(build_req);
        drop(recipe_req);
        release(raw_owner_req);
        drop(build_bg);
        drop(recipe_bg);
        assert_eq!(first_bg.refs.load(Ordering::Relaxed), 0);
        assert_eq!(repl_bg.refs.load(Ordering::Relaxed), 1);
        assert_eq!(first_req.refs.load(Ordering::Relaxed), 0);
        assert_eq!(repl_req.refs.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn warm_drain_single_exit_owner_both_caller_orders_runs_one_finalizer_and_one_exit() {
        struct OrderState {
            gate: WarmDrainGate,
            leader_after_drain: std::sync::Barrier,
            follower_arriving: std::sync::Barrier,
            drain_count: AtomicUsize,
            finalizer_count: AtomicUsize,
            report_count: AtomicUsize,
            telemetry_count: AtomicUsize,
            shutdown_used_count: AtomicUsize,
            exit_count: AtomicUsize,
            finalizer_done: AtomicBool,
            leader_caller: Mutex<Option<&'static str>>,
        }

        fn run_shutdown_caller(
            caller: &'static str,
            is_leader_side: bool,
            state: Arc<OrderState>,
            allow_finish_rx: Option<mpsc::Receiver<()>>,
        ) -> (bool, bool, std::time::Duration) {
            if !is_leader_side {
                state.leader_after_drain.wait();
                state.follower_arriving.wait();
            }
            let started = std::time::Instant::now();
            let owner = state.gate.run_once_with_finalizer(
                std::time::Duration::from_millis(20),
                |_start, _deadline| {
                    state.drain_count.fetch_add(1, Ordering::AcqRel);
                    if is_leader_side {
                        state.leader_after_drain.wait();
                    }
                },
                || {
                    // Pause >= 50 ms after drain inside the single common finalizer while the
                    // follower arrives and blocks on `WarmDrainGate`.
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    if let Some(rx) = allow_finish_rx {
                        rx.recv().expect("release post-drain finalizer");
                    }
                    state.finalizer_count.fetch_add(1, Ordering::AcqRel);
                    state.report_count.fetch_add(1, Ordering::AcqRel);
                    state.telemetry_count.fetch_add(1, Ordering::AcqRel);
                    state.shutdown_used_count.fetch_add(1, Ordering::AcqRel);
                    *state.leader_caller.lock().unwrap() = Some(caller);
                    state.finalizer_done.store(true, Ordering::Release);
                },
            );
            let elapsed = started.elapsed();
            let saw_finalizer_done = state.finalizer_done.load(Ordering::Acquire);
            let is_exit_owner = owner.is_some();
            if is_exit_owner {
                state.exit_count.fetch_add(1, Ordering::AcqRel);
            }
            (is_exit_owner, saw_finalizer_done, elapsed)
        }

        for (leader_name, follower_name) in [("timer", "wm_close"), ("wm_close", "timer")] {
            let state = Arc::new(OrderState {
                gate: WarmDrainGate::new(),
                leader_after_drain: std::sync::Barrier::new(2),
                follower_arriving: std::sync::Barrier::new(2),
                drain_count: AtomicUsize::new(0),
                finalizer_count: AtomicUsize::new(0),
                report_count: AtomicUsize::new(0),
                telemetry_count: AtomicUsize::new(0),
                shutdown_used_count: AtomicUsize::new(0),
                exit_count: AtomicUsize::new(0),
                finalizer_done: AtomicBool::new(false),
                leader_caller: Mutex::new(None),
            });
            let (release_tx, release_rx) = mpsc::channel();

            let s_leader = state.clone();
            let t_leader = std::thread::spawn(move || {
                run_shutdown_caller(leader_name, true, s_leader, Some(release_rx))
            });
            let s_follower = state.clone();
            let t_follower = std::thread::spawn(move || {
                run_shutdown_caller(follower_name, false, s_follower, None)
            });

            // Wait until leader has finished drain and follower is entering `WarmDrainGate`.
            state.follower_arriving.wait();
            std::thread::sleep(std::time::Duration::from_millis(30));
            assert!(
                !t_follower.is_finished(),
                "order {leader_name}->{follower_name}: follower must stay blocked during post-drain finalizer"
            );
            assert!(
                !state.finalizer_done.load(Ordering::Acquire)
                    && state.exit_count.load(Ordering::Acquire) == 0,
                "order {leader_name}->{follower_name}: neither finalizer completion nor exit may happen early"
            );

            release_tx.send(()).unwrap();

            let (leader_is_owner, leader_saw_done, leader_elapsed) =
                t_leader.join().expect("leader panicked");
            let (follower_is_owner, follower_saw_done, _follower_elapsed) =
                t_follower.join().expect("follower panicked");

            assert!(
                leader_elapsed >= std::time::Duration::from_millis(45),
                "order {leader_name}->{follower_name}: leader pause elapsed too short: {leader_elapsed:?}"
            );
            assert!(
                leader_is_owner,
                "order {leader_name}->{follower_name}: leader must receive exit-owner token"
            );
            assert!(
                !follower_is_owner,
                "order {leader_name}->{follower_name}: follower must NOT receive exit-owner token"
            );
            assert!(
                leader_saw_done && follower_saw_done,
                "order {leader_name}->{follower_name}: follower must wake strictly after finalizer completes"
            );
            assert_eq!(state.drain_count.load(Ordering::Acquire), 1);
            assert_eq!(state.finalizer_count.load(Ordering::Acquire), 1);
            assert_eq!(state.report_count.load(Ordering::Acquire), 1);
            assert_eq!(state.telemetry_count.load(Ordering::Acquire), 1);
            assert_eq!(state.shutdown_used_count.load(Ordering::Acquire), 1);
            assert_eq!(state.exit_count.load(Ordering::Acquire), 1);
            assert_eq!(*state.leader_caller.lock().unwrap(), Some(leader_name));
        }
    }
}

#[cfg(test)]
mod backlog_tests;

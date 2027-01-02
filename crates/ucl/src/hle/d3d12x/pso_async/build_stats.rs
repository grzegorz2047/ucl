//! The counts of the builds, and the lines of them in the log.
use super::*;

/// Process-lifetime ranked-preload outcomes; `started` means dequeued in the Preload band.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default)]
pub struct RankedPreloadStats {
    pub submissions: u64,
    pub started: u64,
    pub promoted: u64,
}

/// Rare-path pressure lifecycle totals. Each field is a relaxed cumulative counter, so a snapshot
/// across fields is approximate. A released generation owner means UCL issued that COM owner's
/// `Release`; it does not prove the driver immediately reclaimed the allocation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default)]
pub struct PipelinePressureStats {
    pub publications_detached: u64,
    pub policy_owner_retirements: u64,
    pub generation_owners_released: u64,
    /// Unique exact restoration jobs accepted by the process coordinator; coalescing is excluded.
    pub restoration_attempts: u64,
    pub restoration_succeeded: u64,
    pub restoration_failed: u64,
}

#[derive(Default)]
pub(super) struct PipelinePressureCounters {
    pub(super) publications_detached: AtomicU64,
    pub(super) policy_owner_retirements: AtomicU64,
    pub(super) generation_owners_released: AtomicU64,
    pub(super) restoration_attempts: AtomicU64,
    pub(super) restoration_succeeded: AtomicU64,
    pub(super) restoration_failed: AtomicU64,
    /// Evicted pipelines restored within the quick-miss window (thrash signal for age backoff).
    pub(super) rehydrate_quick_misses: AtomicU64,
    /// Cumulative driver compile time (microseconds) spent restoring evicted pipelines.
    pub(super) restoration_driver_us: AtomicU64,
}

impl PipelinePressureCounters {
    pub(super) fn snapshot(&self) -> PipelinePressureStats {
        PipelinePressureStats {
            publications_detached: self.publications_detached.load(Ordering::Relaxed),
            policy_owner_retirements: self.policy_owner_retirements.load(Ordering::Relaxed),
            generation_owners_released: self.generation_owners_released.load(Ordering::Relaxed),
            restoration_attempts: self.restoration_attempts.load(Ordering::Relaxed),
            restoration_succeeded: self.restoration_succeeded.load(Ordering::Relaxed),
            restoration_failed: self.restoration_failed.load(Ordering::Relaxed),
        }
    }
}

pub(super) fn pressure_counters() -> Arc<PipelinePressureCounters> {
    static COUNTERS: OnceLock<Arc<PipelinePressureCounters>> = OnceLock::new();
    COUNTERS.get_or_init(|| Arc::new(PipelinePressureCounters::default())).clone()
}

pub fn pipeline_pressure_stats() -> PipelinePressureStats { pressure_counters().snapshot() }

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn pressure_observation_line(
    observation: PressureObservation, stats: PipelinePressureStats,
) -> String {
    pressure_observation_line_with_driver_ms(observation, stats, 0)
}

pub(super) fn pressure_observation_line_with_driver_ms(
    observation: PressureObservation, stats: PipelinePressureStats, restoration_driver_ms: u64,
) -> String {
    if restoration_driver_ms > 0 || stats.restoration_attempts > 0 {
        format!(
            "{}; cumulative: {} detached, {} policy owners retired, {} generation owners released, {} restoration attempts ({} succeeded, {} failed, {} ms driver)",
            observation.line(), stats.publications_detached, stats.policy_owner_retirements,
            stats.generation_owners_released, stats.restoration_attempts,
            stats.restoration_succeeded, stats.restoration_failed, restoration_driver_ms,
        )
    } else {
        format!(
            "{}; cumulative: {} detached, {} policy owners retired, {} generation owners released, {} restoration attempts ({} succeeded, {} failed)",
            observation.line(), stats.publications_detached, stats.policy_owner_retirements,
            stats.generation_owners_released, stats.restoration_attempts,
            stats.restoration_succeeded, stats.restoration_failed,
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ComputeCoalescingStats {
    pub keyed_submissions: u64,
    pub coalescing_hits: u64,
    pub unique_keyed_builds: u64,
    pub current_in_flight: usize,
    pub peak_in_flight: usize,
}

pub(super) struct CoalescingCounters {
    coalescing_hits: AtomicU64,
    unique_keyed_builds: AtomicU64,
    current_in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
}

impl CoalescingCounters {
    pub(super) const fn new() -> Self {
        Self {
            coalescing_hits: AtomicU64::new(0),
            unique_keyed_builds: AtomicU64::new(0),
            current_in_flight: AtomicUsize::new(0),
            peak_in_flight: AtomicUsize::new(0),
        }
    }

    pub(super) fn hit(&self) {
        self.coalescing_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn unique(&self) {
        self.unique_keyed_builds.fetch_add(1, Ordering::Relaxed);
        let current = self.current_in_flight.fetch_add(1, Ordering::Relaxed) + 1;
        self.peak_in_flight.fetch_max(current, Ordering::Relaxed);
    }

    pub(super) fn finished(&self, count: usize) {
        if count != 0 {
            self.current_in_flight.fetch_sub(count, Ordering::Relaxed);
        }
    }

    pub(super) fn snapshot(&self) -> ComputeCoalescingStats {
        let coalescing_hits = self.coalescing_hits.load(Ordering::Relaxed);
        let unique_keyed_builds = self.unique_keyed_builds.load(Ordering::Relaxed);
        ComputeCoalescingStats {
            keyed_submissions: coalescing_hits.saturating_add(unique_keyed_builds),
            coalescing_hits,
            unique_keyed_builds,
            current_in_flight: self.current_in_flight.load(Ordering::Relaxed),
            peak_in_flight: self.peak_in_flight.load(Ordering::Relaxed),
        }
    }
}

pub(super) static COALESCING: CoalescingCounters = CoalescingCounters::new();

pub fn compute_coalescing_stats() -> ComputeCoalescingStats {
    COALESCING.snapshot()
}

/// Unique completed native pipelines retained behind title-visible stand-ins, by frames since
/// their last use. Measurement only: command lists do not retain bound D3D12 objects, so these
/// ages are not evidence that a pipeline is safe to release.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RetentionStats {
    pub retained_reals: usize,
    pub unused_60_frames: usize,
    pub unused_600_frames: usize,
    pub oldest_unused_frames: u64,
}

pub(super) fn retention_stats_from(
    now: u64,
    builds: impl IntoIterator<Item = (usize, usize, u64, u64)>,
) -> RetentionStats {
    let mut seen = std::collections::HashSet::new();
    let mut stats = RetentionStats::default();
    for (identity, real, last_use, completed) in builds {
        if real == 0 || !seen.insert(identity) {
            continue;
        }
        let age = now.saturating_sub(last_use.max(completed));
        stats.retained_reals += 1;
        stats.unused_60_frames += (age >= 60) as usize;
        stats.unused_600_frames += (age >= 600) as usize;
        stats.oldest_unused_frames = stats.oldest_unused_frames.max(age);
    }
    stats
}

/// Snapshot for the `UCL_ACTIVITY` thread. The registry locks are taken only by that observer;
/// bind-time tracking is a present counter load plus one relaxed atomic maximum.
pub fn retention_stats() -> RetentionStats {
    if !super::super::memory_report::enabled() {
        return RetentionStats::default();
    }
    // (only builds with a real pipeline: the others are most entries, tens of thousands, and a
    // list of them all was a few MB every 2 s, taken when memory is short)
    let mut builds = Vec::new();
    for shard in &PENDING.shards {
        let entries = shard.lock().unwrap();
        builds.extend(entries.iter().flat_map(|map| map.values()).filter_map(|pending| {
            let build = &pending.build;
            let real = build.real.load(Ordering::Acquire);
            (real != 0).then(|| {
                (
                    Arc::as_ptr(build) as usize,
                    real,
                    build.last_use_frame.load(Ordering::Relaxed),
                    build.completed_frame.load(Ordering::Relaxed),
                )
            })
        }));
    }
    retention_stats_from(super::super::present::presents(), builds)
}

pub(super) static BUILT: AtomicUsize = AtomicUsize::new(0);
pub(super) static FAILED: AtomicUsize = AtomicUsize::new(0);
pub(super) static LAZY_MADE: AtomicUsize = AtomicUsize::new(0);
pub(super) static LAZY_GRAPHICS: AtomicUsize = AtomicUsize::new(0);
pub(super) static LAZY_BUILT: AtomicUsize = AtomicUsize::new(0);
pub(super) static LAZY_AHEAD: AtomicUsize = AtomicUsize::new(0);
pub(super) static LAZY_HUGE: AtomicUsize = AtomicUsize::new(0);

/// Monotonic counter incremented on every completed PSO build and every completed driver compile
/// (including individual pieces inside split chains) so GPU wait watchdogs observe steady progress.
static BUILD_COMPLETIONS: AtomicU64 = AtomicU64::new(0);

pub(in crate::hle::d3d12x) fn note_build_completion() {
    BUILD_COMPLETIONS.fetch_add(1, Ordering::AcqRel);
}

pub(in crate::hle::d3d12x) fn build_completions() -> u64 {
    BUILD_COMPLETIONS.load(Ordering::Acquire)
}

/// Monotonic compile progress counter combining completed driver compiles and active driver-compile
/// thread CPU ticks (`GetThreadTimes`). Used by the sync watchdog so a multi-minute cold driver
/// compile actively burning CPU keeps resetting the no-progress clock, while a genuinely wedged
/// 0-CPU driver hang still expires at `held_cap`.
pub(in crate::hle::d3d12x) fn compile_progress_token() -> u64 {
    BUILD_COMPLETIONS
        .load(Ordering::Acquire)
        .saturating_add(super::super::real::sample_active_driver_cpu_progress())
}

/// Lock-free, syscall-free snapshot of `compile_progress_token()` for arming waits while holding
/// sync/deferred queue locks.
pub(in crate::hle::d3d12x) fn compile_progress_snapshot() -> u64 {
    BUILD_COMPLETIONS
        .load(Ordering::Acquire)
        .saturating_add(super::super::real::active_driver_cpu_progress_snapshot())
}

pub(super) const COMPILE_PHASE_IDLE: u8 = 0;
pub(in crate::hle::d3d12x) const COMPILE_PHASE_BULK_COMPILE: u8 = 1;
pub(super) const COMPILE_PHASE_GAMEPLAY: u8 = 2;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum CompilePhase {
    #[default]
    Idle = COMPILE_PHASE_IDLE,
    BulkCompile = COMPILE_PHASE_BULK_COMPILE,
    Gameplay = COMPILE_PHASE_GAMEPLAY,
}

impl CompilePhase {
    pub(super) fn from_u8(v: u8) -> Self {
        match v {
            COMPILE_PHASE_BULK_COMPILE => Self::BulkCompile,
            COMPILE_PHASE_GAMEPLAY => Self::Gameplay,
            _ => Self::Idle,
        }
    }

    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::BulkCompile => "bulk-compile",
            Self::Gameplay => "gameplay",
        }
    }
}

static COMPILE_PHASE: AtomicU8 = AtomicU8::new(COMPILE_PHASE_IDLE);

#[cfg(test)]
thread_local! {
    /// Per-thread phase override for deterministic parallel unit tests (zero overhead in non-test builds).
    static TEST_PHASE_OVERRIDE: std::cell::Cell<Option<CompilePhase>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestPhaseGuard(Option<CompilePhase>);

#[cfg(test)]
impl TestPhaseGuard {
    pub(super) fn set(phase: CompilePhase) -> Self {
        Self(TEST_PHASE_OVERRIDE.with(|c| c.replace(Some(phase))))
    }
}

#[cfg(test)]
impl Drop for TestPhaseGuard {
    fn drop(&mut self) {
        TEST_PHASE_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// Current compile phase (`0=Idle, 1=BulkCompile, 2=Gameplay`), lock-free.
pub(in crate::hle::d3d12x) fn compile_phase() -> u8 {
    COMPILE_PHASE.load(Ordering::Acquire)
}

#[inline]
pub(super) fn current_compile_phase() -> CompilePhase {
    #[cfg(test)]
    if let Some(phase) = TEST_PHASE_OVERRIDE.with(std::cell::Cell::get) {
        return phase;
    }
    CompilePhase::from_u8(compile_phase())
}

/// Minimum blocking+bound pipeline backlog treated as `BulkCompile` when neither the driver nor
/// DXC translator currently has an active worker mid-build.
pub(super) const BULK_BACKLOG_THRESHOLD: usize = 8;

/// Whether real compile or shader-translation work is actively pending (as opposed to slow title
/// loading or a 1–2 pipeline warm bind during slow gameplay).
pub(super) fn has_bulk_compile_work(
    driver_running: usize,
    driver_waiting: usize,
    translate_running: usize,
    queued_blocking: usize,
    queued_bound: usize,
) -> bool {
    driver_running > 0
        || driver_waiting > 0
        || translate_running > 0
        || queued_blocking.saturating_add(queued_bound) >= BULK_BACKLOG_THRESHOLD
}

/// Consecutive 0-present 2 s telemetry ticks (6 s) required before `Gameplay` can transition
/// back into `BulkCompile` when real cold compile/translation work or a blocking bind is active.
pub(super) const GAMEPLAY_TO_BULK_TICKS: u32 = 3;

/// Whether real cold compile/translation work or an actively blocking bind warrants returning
/// from `Gameplay` to `BulkCompile`. Excludes cached-blob loads and non-blocking `BoundSoon` /
/// `Foreground` waves so streaming bursts during live gameplay never drop the 16 ms wait budgets.
pub(super) fn has_gameplay_reentry_bulk_work(
    cold_driver_running: usize,
    cold_driver_waiting: usize,
    translate_running: usize,
    queued_blocking: usize,
) -> bool {
    cold_driver_running > 0
        || cold_driver_waiting > 0
        || translate_running > 0
        || queued_blocking >= 1
}

/// Advance `COMPILE_PHASE` across 2 s telemetry ticks with `Gameplay -> BulkCompile` hysteresis:
/// - Any present (`presents_delta > 0`) resets the 0-present streak and yields `Gameplay`.
/// - Leaving `Gameplay` for `BulkCompile` requires at least `GAMEPLAY_TO_BULK_TICKS` (3)
///   consecutive 0-present ticks AND `reentry_bulk_work == true`.
/// - Outside `Gameplay` (`Idle` / `BulkCompile`), delegates to `classify_compile_phase` so initial
///   startup loading enters `BulkCompile` immediately.
pub(super) fn advance_compile_phase(
    prev: CompilePhase,
    zero_present_ticks: &mut u32,
    presents_delta: u64,
    compile_active: bool,
    bulk_work: bool,
    reentry_bulk_work: bool,
) -> CompilePhase {
    if presents_delta > 0 {
        *zero_present_ticks = 0;
        return CompilePhase::Gameplay;
    }
    *zero_present_ticks = zero_present_ticks.saturating_add(1);
    if prev == CompilePhase::Gameplay {
        if reentry_bulk_work && *zero_present_ticks >= GAMEPLAY_TO_BULK_TICKS {
            CompilePhase::BulkCompile
        } else if compile_active {
            CompilePhase::Gameplay
        } else {
            CompilePhase::Idle
        }
    } else {
        classify_compile_phase(presents_delta, compile_active, bulk_work)
    }
}

/// Classify a 2 s telemetry window from cause rather than present-rate symptom alone:
/// - `Gameplay`: any presents (`> 0` in 2 s — including slow 0.5–1 FPS world rendering, so a
///   single cold PSO compile during slow gameplay never drops the 16 ms graphics wait budget),
///   OR `0` presents without real compile work pending while binds are active.
/// - `BulkCompile`: `0` presents in 2 s AND real compile/translation work is pending
///   (`bulk_work == true`).
/// - `Idle`: `0` presents and neither compile work nor pipeline activity is happening.
pub(super) fn classify_compile_phase(
    presents_delta: u64,
    compile_active: bool,
    bulk_work: bool,
) -> CompilePhase {
    if presents_delta > 0 {
        CompilePhase::Gameplay
    } else if bulk_work {
        CompilePhase::BulkCompile
    } else if compile_active {
        CompilePhase::Gameplay
    } else {
        CompilePhase::Idle
    }
}

pub(super) static GAMEPLAY_WAIT_COUNT: AtomicU64 = AtomicU64::new(0);
pub(super) static GAMEPLAY_WAIT_US: AtomicU64 = AtomicU64::new(0);
pub(super) static MAX_WAIT_US_WINDOW: AtomicU64 = AtomicU64::new(0);
pub(super) static STANDIN_DRAWS: AtomicU64 = AtomicU64::new(0);
pub(super) static GAMEPLAY_STANDIN_DRAWS: AtomicU64 = AtomicU64::new(0);
pub(super) static FRAME_STANDIN_DRAWS: AtomicU64 = AtomicU64::new(0);
pub(super) static FRAME_STANDIN_PEAK: AtomicU64 = AtomicU64::new(0);
pub(super) static IMAGE_SKIPS: AtomicU64 = AtomicU64::new(0);
pub(super) static GAMEPLAY_IMAGE_SKIPS: AtomicU64 = AtomicU64::new(0);
pub(super) static CS_UNBUILT_SKIPS: AtomicU64 = AtomicU64::new(0);
#[derive(Clone, Copy, Debug)]
pub(super) struct CsSkipEntry {
    pub count: u64,
    pub state: &'static str,
    pub age_s: u64,
}
static CS_UNBUILT_SKIP_KEYS: Mutex<Option<HashMap<u64, CsSkipEntry>>> = Mutex::new(None);

/// Record one compute dispatch (`Dispatch` / `ExecuteIndirect`) skipped because its console
/// compute pipeline is still building, capturing build state and age since request.
pub(super) fn note_cs_unbuilt_skip_detail(hash: u64, state: &'static str, age_s: u64) {
    CS_UNBUILT_SKIPS.fetch_add(1, Ordering::Relaxed);
    if hash != 0 {
        let mut g = CS_UNBUILT_SKIP_KEYS.lock().unwrap_or_else(|e| e.into_inner());
        let map = g.get_or_insert_with(HashMap::new);
        if map.len() < 256 || map.contains_key(&hash) {
            let entry = map.entry(hash).or_insert(CsSkipEntry { count: 0, state, age_s });
            entry.count += 1;
            entry.state = state;
            entry.age_s = age_s;
        }
    }
}

/// Remove a completed or orphaned compute pipeline from the active skip leaderboard so
/// finished PSOs never remain frozen in `cs dispatches skipped` top entries.
pub(super) fn clear_cs_unbuilt_skip_key(hash: u64) {
    if hash != 0 {
        let mut g = CS_UNBUILT_SKIP_KEYS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = g.as_mut() {
            map.remove(&hash);
        }
    }
}

/// Format the top skipped compute pipeline keys (with state & age) for 2 s and summary logs.
pub(super) fn format_cs_unbuilt_skips_line(total: u64, keys: &HashMap<u64, CsSkipEntry>) -> String {
    let mut ranked: Vec<(u64, CsSkipEntry)> = keys.iter().map(|(&k, &v)| (k, v)).collect();
    ranked.sort_unstable_by(|a, b| b.1.count.cmp(&a.1.count).then_with(|| a.0.cmp(&b.0)));
    let top: String = ranked
        .into_iter()
        .take(4)
        .map(|(k, v)| format!("{k:016x}x{}[{},{}s]", v.count, v.state, v.age_s))
        .collect::<Vec<_>>()
        .join(", ");
    if top.is_empty() {
        format!("D3D12.X: cs dispatches skipped for unbuilt PSO: {total}")
    } else {
        format!("D3D12.X: cs dispatches skipped for unbuilt PSO: {total} (top: {top})")
    }
}

/// Record one graphics pipeline bind returning a stand-in while building; returns cumulative total.
pub(super) fn note_gfx_standin_draw() -> u64 {
    let total = STANDIN_DRAWS.fetch_add(1, Ordering::Relaxed) + 1;
    let frame_cur = FRAME_STANDIN_DRAWS.fetch_add(1, Ordering::Relaxed) + 1;
    FRAME_STANDIN_PEAK.fetch_max(frame_cur, Ordering::Relaxed);
    if current_compile_phase() == CompilePhase::Gameplay {
        GAMEPLAY_STANDIN_DRAWS.fetch_add(1, Ordering::Relaxed);
    }
    total
}

/// Reset per-frame stand-in draw tally at each `PresentX` boundary while retaining the telemetry
/// window peak (`FRAME_STANDIN_PEAK`) until `compile_telemetry_line` snapshots it.
pub(in crate::hle::d3d12x) fn on_present() {
    let frame_draws = FRAME_STANDIN_DRAWS.swap(0, Ordering::Relaxed);
    if frame_draws > 0 {
        FRAME_STANDIN_PEAK.fetch_max(frame_draws, Ordering::Relaxed);
    }
}

/// Record one image-only compute pipeline bind returning a stand-in while building; returns cumulative total.
pub(super) fn note_image_skip() -> u64 {
    let total = IMAGE_SKIPS.fetch_add(1, Ordering::Relaxed) + 1;
    if current_compile_phase() == CompilePhase::Gameplay {
        GAMEPLAY_IMAGE_SKIPS.fetch_add(1, Ordering::Relaxed);
    }
    total
}

/// Completed pipeline waits at or above this threshold (ms) are aggregated per `(kind, target_id,
/// generation, cause)` and logged independently of `Build.warned` so repeated waits across
/// generations (e.g. cold build vs eviction restoration) are never suppressed.
pub(super) const SLOW_WAIT_LOG_MS: u64 = 100;

/// Tagged pipeline identity for slow-wait attribution, preferring exact `recipe` over shader `key`
/// over compute `record` so distinct graphics PSOs sharing shaders never merge into one bucket
/// and fallback namespaces never collide.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum WaitTargetId {
    Recipe(u64),
    Key(u64),
    Record(u64),
    Unknown,
}

impl WaitTargetId {
    pub(super) fn from_sample(sample: &SlowWaitSample) -> Self {
        if sample.recipe != 0 {
            Self::Recipe(sample.recipe)
        } else if sample.key != 0 {
            Self::Key(sample.key)
        } else if sample.record != 0 {
            Self::Record(sample.record)
        } else {
            Self::Unknown
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SlowWaitSample {
    pub(super) wait_id: u64,
    pub(super) kind: &'static str,
    pub(super) cause: &'static str,
    pub(super) stage: &'static str,
    pub(super) generation: u64,
    pub(super) outcome: &'static str,
    pub(super) record: u64,
    pub(super) key: u64,
    pub(super) recipe: u64,
    pub(super) phase: CompilePhase,
    pub(super) at_submit: bool,
    pub(super) waited_ms: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SlowWaitBucket {
    pub(super) count: u64,
    pub(super) total_ms: u64,
    pub(super) max_ms: u64,
}

impl SlowWaitBucket {
    fn add(&mut self, ms: u64) {
        self.count = self.count.saturating_add(1);
        self.total_ms = self.total_ms.saturating_add(ms);
        self.max_ms = self.max_ms.max(ms);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SlowWaitSummary {
    pub(super) total: SlowWaitBucket,
    pub(super) cold: SlowWaitBucket,
    pub(super) restoration: SlowWaitBucket,
    pub(super) backlog: SlowWaitBucket,
    pub(super) paused_preload: SlowWaitBucket,
}

impl SlowWaitSummary {
    fn add(&mut self, cause: &'static str, waited_ms: u64) {
        self.total.add(waited_ms);
        match cause {
            "restoration" => self.restoration.add(waited_ms),
            "backlog" | "backlog_spared" => self.backlog.add(waited_ms),
            "paused_preload" => self.paused_preload.add(waited_ms),
            _ => self.cold.add(waited_ms),
        }
    }
}

#[derive(Default)]
pub(super) struct SlowWaitTracker {
    pub(super) summary: SlowWaitSummary,
    pub(super) gameplay_summary: SlowWaitSummary,
    per_gen: HashMap<(&'static str, WaitTargetId, u64, &'static str), SlowWaitBucket>,
}

impl SlowWaitTracker {
    pub(super) fn record(&mut self, sample: SlowWaitSample) -> Option<SlowWaitBucket> {
        if sample.waited_ms < SLOW_WAIT_LOG_MS {
            return None;
        }
        self.summary.add(sample.cause, sample.waited_ms);
        if sample.phase == CompilePhase::Gameplay {
            self.gameplay_summary.add(sample.cause, sample.waited_ms);
        }
        let target = WaitTargetId::from_sample(&sample);
        let key = (sample.kind, target, sample.generation, sample.cause);
        if self.per_gen.len() < 512 || self.per_gen.contains_key(&key) {
            let bucket = self.per_gen.entry(key).or_default();
            bucket.add(sample.waited_ms);
            Some(*bucket)
        } else {
            let mut single = SlowWaitBucket::default();
            single.add(sample.waited_ms);
            Some(single)
        }
    }
}

/// All-duration wait totals for a single cause bucket (microsecond precision).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WaitCauseBucket {
    pub(super) count: u64,
    pub(super) total_us: u64,
    pub(super) max_us: u64,
}

impl WaitCauseBucket {
    const fn new() -> Self {
        Self { count: 0, total_us: 0, max_us: 0 }
    }

    pub(super) fn add(&mut self, us: u64) {
        self.count = self.count.saturating_add(1);
        self.total_us = self.total_us.saturating_add(us);
        self.max_us = self.max_us.max(us);
    }

    pub(super) const fn total_ms(self) -> u64 {
        self.total_us / 1000
    }

    pub(super) const fn max_ms(self) -> u64 {
        self.max_us / 1000
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WaitCauseBreakdown {
    pub(super) total: WaitCauseBucket,
    pub(super) cold: WaitCauseBucket,
    pub(super) restoration: WaitCauseBucket,
    pub(super) backlog: WaitCauseBucket,
    pub(super) paused_preload: WaitCauseBucket,
}

impl WaitCauseBreakdown {
    const fn new() -> Self {
        Self {
            total: WaitCauseBucket::new(),
            cold: WaitCauseBucket::new(),
            restoration: WaitCauseBucket::new(),
            backlog: WaitCauseBucket::new(),
            paused_preload: WaitCauseBucket::new(),
        }
    }

    pub(super) fn record(&mut self, cause: &'static str, waited_us: u64) {
        self.total.add(waited_us);
        match cause {
            "restoration" => self.restoration.add(waited_us),
            "backlog" | "backlog_spared" => self.backlog.add(waited_us),
            "paused_preload" => self.paused_preload.add(waited_us),
            _ => self.cold.add(waited_us),
        }
    }
}

/// All-duration wait counters broken down by cause under consistent start-phase filters:
/// `gameplay` (`start_phase == CompilePhase::Gameplay`) and `all` (every phase).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct AllDurationWaitSummary {
    pub(super) all: WaitCauseBreakdown,
    pub(super) gameplay: WaitCauseBreakdown,
}

impl AllDurationWaitSummary {
    pub(super) const fn new() -> Self {
        Self {
            all: WaitCauseBreakdown::new(),
            gameplay: WaitCauseBreakdown::new(),
        }
    }

    pub(super) fn record(&mut self, phase: CompilePhase, cause: &'static str, waited_us: u64) {
        self.all.record(cause, waited_us);
        if phase == CompilePhase::Gameplay {
            self.gameplay.record(cause, waited_us);
        }
    }
}

static SLOW_WAITS: Mutex<Option<SlowWaitTracker>> = Mutex::new(None);
static ALL_DURATION_WAITS: Mutex<AllDurationWaitSummary> = Mutex::new(AllDurationWaitSummary::new());

pub(super) fn format_slow_wait_line(sample: &SlowWaitSample, bucket: SlowWaitBucket) -> String {
    format!(
        "D3D12.X: slow pipeline wait {} ms (count={} total={} ms max={} ms) kind={} wait_id={} cause={} stage={} gen={} outcome={} record={:016x} key={:016x} recipe={:016x} phase={} at_submit={}",
        sample.waited_ms,
        bucket.count,
        bucket.total_ms,
        bucket.max_ms,
        sample.kind,
        sample.wait_id,
        sample.cause,
        sample.stage,
        sample.generation,
        sample.outcome,
        sample.record,
        sample.key,
        sample.recipe,
        sample.phase.as_str(),
        sample.at_submit,
    )
}

pub(super) fn format_slow_wait_line_with_trace(
    sample: &SlowWaitSample,
    bucket: SlowWaitBucket,
    trace: Option<&WaitTimelineTrace>,
) -> String {
    let Some(trace) = trace else {
        return format_slow_wait_line(sample, bucket);
    };
    format!(
        "D3D12.X: slow pipeline wait {} ms (count={} total={} ms max={} ms) kind={} wait_id={} cause={} {} gen={} outcome={} record={:016x} key={:016x} recipe={:016x} phase={} at_submit={}",
        sample.waited_ms,
        bucket.count,
        bucket.total_ms,
        bucket.max_ms,
        sample.kind,
        sample.wait_id,
        sample.cause,
        trace.format_fields(),
        sample.generation,
        sample.outcome,
        sample.record,
        sample.key,
        sample.recipe,
        sample.phase.as_str(),
        sample.at_submit,
    )
}

pub(super) fn format_slow_wait_summary_line(s: &SlowWaitSummary) -> String {
    format!(
        "D3D12.X: slow pipeline waits (>={} ms): total={} ({} ms, max={} ms) [cold={}({} ms) restoration={}({} ms) backlog={}({} ms) paused_preload={}({} ms)]",
        SLOW_WAIT_LOG_MS,
        s.total.count,
        s.total.total_ms,
        s.total.max_ms,
        s.cold.count,
        s.cold.total_ms,
        s.restoration.count,
        s.restoration.total_ms,
        s.backlog.count,
        s.backlog.total_ms,
        s.paused_preload.count,
        s.paused_preload.total_ms,
    )
}

pub(super) fn format_all_wait_causes_line(s: &AllDurationWaitSummary) -> String {
    format!(
        "D3D12.X: pipeline waits by cause (all durations): [gameplay] total={} ({} ms, max={} ms) [cold={}({} ms) restoration={}({} ms) backlog={}({} ms) paused_preload={}({} ms)]; [all] total={} ({} ms, max={} ms) [cold={}({} ms) restoration={}({} ms) backlog={}({} ms) paused_preload={}({} ms)]",
        s.gameplay.total.count,
        s.gameplay.total.total_ms(),
        s.gameplay.total.max_ms(),
        s.gameplay.cold.count,
        s.gameplay.cold.total_ms(),
        s.gameplay.restoration.count,
        s.gameplay.restoration.total_ms(),
        s.gameplay.backlog.count,
        s.gameplay.backlog.total_ms(),
        s.gameplay.paused_preload.count,
        s.gameplay.paused_preload.total_ms(),
        s.all.total.count,
        s.all.total.total_ms(),
        s.all.total.max_ms(),
        s.all.cold.count,
        s.all.cold.total_ms(),
        s.all.restoration.count,
        s.all.restoration.total_ms(),
        s.all.backlog.count,
        s.all.backlog.total_ms(),
        s.all.paused_preload.count,
        s.all.paused_preload.total_ms(),
    )
}

pub(super) fn record_completed_slow_wait_with_trace(
    sample: SlowWaitSample,
    trace: Option<&WaitTimelineTrace>,
) {
    if sample.waited_ms < SLOW_WAIT_LOG_MS {
        return;
    }
    let bucket = {
        let mut g = SLOW_WAITS.lock().unwrap_or_else(|e| e.into_inner());
        g.get_or_insert_with(SlowWaitTracker::default).record(sample)
    };
    if let Some(bucket) = bucket {
        if bucket.count == 1 || bucket.count.is_power_of_two() {
            crate::xlog_info!("{}", format_slow_wait_line_with_trace(&sample, bucket, trace));
        }
    }
}

pub(super) fn slow_wait_summaries_snapshot() -> (SlowWaitSummary, SlowWaitSummary) {
    let g = SLOW_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref().map_or_else(
        || (SlowWaitSummary::default(), SlowWaitSummary::default()),
        |t| (t.summary, t.gameplay_summary),
    )
}

pub(super) fn all_duration_wait_summary_snapshot() -> AllDurationWaitSummary {
    *ALL_DURATION_WAITS.lock().unwrap_or_else(|e| e.into_inner())
}

struct ActiveWaitEntry {
    id: u64,
    start: std::time::Instant,
    phase: CompilePhase,
    build: Option<Weak<Build>>,
    kind: &'static str,
    cause: &'static str,
    record: u64,
    key: u64,
    recipe: u64,
}

/// Strict leaf table of active bind waits retaining a weak `Build` handle so periodic stalled-wait
/// heartbeats and watchdog dumps observe live stage + `drv_seq` instead of stale enqueue snapshots.
static ACTIVE_WAITS: Mutex<Vec<ActiveWaitEntry>> = Mutex::new(Vec::new());

pub(super) fn begin_active_wait_for(
    start: std::time::Instant,
    build: Option<Weak<Build>>,
    kind: &'static str,
    cause: &'static str,
    record: u64,
    key: u64,
    recipe: u64,
) -> u64 {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let phase = current_compile_phase();
    ACTIVE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(ActiveWaitEntry {
            id,
            start,
            phase,
            build,
            kind,
            cause,
            record,
            key,
            recipe,
        });
    id
}

fn remove_active_wait(id: u64) -> Option<CompilePhase> {
    let mut active = ACTIVE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let pos = active.iter().position(|e| e.id == id)?;
    Some(active.swap_remove(pos).phase)
}

fn record_completed_wait(waited_us: u64, phase: CompilePhase, cause: &'static str) {
    MAX_WAIT_US_WINDOW.fetch_max(waited_us, Ordering::Relaxed);
    if phase == CompilePhase::Gameplay {
        GAMEPLAY_WAIT_COUNT.fetch_add(1, Ordering::Relaxed);
        GAMEPLAY_WAIT_US.fetch_add(waited_us, Ordering::Relaxed);
    }
    ALL_DURATION_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .record(phase, cause, waited_us);
}

pub(super) fn end_active_wait(id: u64, waited_us: u64) {
    let phase = remove_active_wait(id).unwrap_or_else(current_compile_phase);
    record_completed_wait(waited_us, phase, "restoration");
}

pub(super) fn end_active_wait_with_cause(
    id: u64,
    waited_us: u64,
    phase: CompilePhase,
    cause: &'static str,
) {
    let _ = remove_active_wait(id);
    record_completed_wait(waited_us, phase, cause);
}

pub(super) fn active_longest_wait_us_try() -> Option<u64> {
    let active = ACTIVE_WAITS.try_lock().ok()?;
    let now = std::time::Instant::now();
    let max_us = active
        .iter()
        .map(|e| now.saturating_duration_since(e.start).as_micros().min(u64::MAX as u128) as u64)
        .max()
        .unwrap_or(0);
    Some(max_us)
}

/// Lock-free (`try_lock`-only) periodic heartbeat of active pipeline waits older than `min_age_ms`,
/// reporting live `stage`, `build_seq`, and `drv_seq` from each wait's `Weak<Build>`.
pub(super) fn format_stalled_active_waits_line(min_age_ms: u64) -> Option<String> {
    let active = ACTIVE_WAITS.try_lock().ok()?;
    let now = std::time::Instant::now();
    let mut stalled = Vec::new();
    for entry in active.iter() {
        let elapsed_ms = now.saturating_duration_since(entry.start).as_millis().min(u64::MAX as u128) as u64;
        if elapsed_ms < min_age_ms {
            continue;
        }
        let (stage, bseq, dseq) = match entry.build.as_ref().and_then(Weak::upgrade) {
            Some(b) => (b.live_stage().as_str(), b.timeline.build_seq(), b.timeline.driver_seq()),
            None => ("unknown", 0, 0),
        };
        stalled.push((elapsed_ms, entry.id, entry.kind, entry.cause, stage, bseq, dseq, entry.record, entry.key, entry.recipe));
    }
    if stalled.is_empty() {
        return None;
    }
    stalled.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let total = stalled.len();
    stalled.truncate(8);
    let details = stalled
        .iter()
        .map(|(elapsed_ms, id, kind, cause, stage, bseq, dseq, record, key, recipe)| {
            format!(
                "wait_id={id} kind={kind} cause={cause} elapsed_ms={elapsed_ms} stage={stage} build_seq={bseq} drv_seq={dseq} record={record:016x} key={key:016x} recipe={recipe:016x}"
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    Some(format!("D3D12.X: active pipeline waits (>={min_age_ms} ms): count={total} [{details}]"))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CompileTelemetry {
    pub(super) phase: CompilePhase,
    pub(super) slow_presents: bool,
    pub(super) queued_blocking: usize,
    pub(super) queued_bound: usize,
    pub(super) queued_preload: usize,
    pub(super) queued_ahead: usize,
    pub(super) translate_running: usize,
    pub(super) translate_done: usize,
    pub(super) driver_running: usize,
    pub(super) driver_blob_running: usize,
    pub(super) driver_waiting: usize,
    pub(super) driver_done: usize,
    pub(super) longest_wait_ms: u64,
    pub(super) submits_held: usize,
    pub(super) gameplay_waits: u64,
    pub(super) gameplay_wait_ms: u64,
    pub(super) standin_draws: u64,
    pub(super) standin_draws_total: u64,
    pub(super) standin_peak: u64,
    pub(super) image_skips: u64,
    pub(super) image_skips_total: u64,
}

pub(super) fn compile_telemetry_line(t: &CompileTelemetry) -> String {
    let phase_label = if t.phase == CompilePhase::Gameplay && t.slow_presents {
        "gameplay(slow)"
    } else {
        t.phase.as_str()
    };
    format!(
        "D3D12.X: compile telemetry [phase={}]: queued(blocking={} bound={} preload={} ahead={}), translate(running={} done={}), driver(running={} blob={} waiting={} done={}), longest_wait={} ms, submits_held={}, gameplay_waits={} ({} ms), standin_draws={} (total {}), standin_peak={}/f, image_skips={} (total {})",
        phase_label,
        t.queued_blocking,
        t.queued_bound,
        t.queued_preload,
        t.queued_ahead,
        t.translate_running,
        t.translate_done,
        t.driver_running,
        t.driver_blob_running,
        t.driver_waiting,
        t.driver_done,
        t.longest_wait_ms,
        t.submits_held,
        t.gameplay_waits,
        t.gameplay_wait_ms,
        t.standin_draws,
        t.standin_draws_total,
        t.standin_peak,
        t.image_skips,
        t.image_skips_total,
    )
}

/// Lock-free / `try_lock`-only summary of active driver compiles, queued builds by priority,
/// put-off submits waiting, and up to 8 blocked/wanted pipelines for watchdog timeout dumps.
pub(in crate::hle::d3d12x) fn watchdog_compile_summary() -> String {
    let (drv_run, drv_wait, drv_done) = super::super::real::driver_build_counts();
    let drv_blob = super::super::real::driver_blob_building_count();
    let completions = build_completions();
    let phase = CompilePhase::from_u8(compile_phase()).as_str();
    let tracked_queued = QUEUED_BUILDS.load(Ordering::Relaxed);
    let ahead = BACKLOG.load(Ordering::Relaxed);
    let active_waits = active_bind_waits();
    let subs_held = submits_held();
    let longest_ms = active_longest_wait_us_try().map_or(0, |us| us / 1000);
    let queued_s = match queue().try_pending_counts() {
        Some(p) => format!(
            "blocking={} bound={} preload={} ahead={} tracked={}",
            p[Priority::Blocking.index()],
            p[Priority::BoundSoon.index()] + p[Priority::Foreground.index()],
            p[Priority::Preload.index()] + p[Priority::Speculative.index()],
            ahead,
            tracked_queued,
        ),
        None => format!("locked ahead={ahead} tracked={tracked_queued}"),
    };

    struct PendingInfo {
        blocked: usize,
        wanted: bool,
        by_submit: bool,
        huge: bool,
        late: bool,
        spared: bool,
        compute: bool,
        record: u64,
        key: u64,
        state: &'static str,
        live_stage: &'static str,
        build_seq: u64,
        drv_seq: u64,
    }
    let mut seen = HashSet::<usize>::new();
    let mut items = Vec::<PendingInfo>::new();
    let mut locked_shards = 0usize;
    for shard in &PENDING.shards {
        let Ok(guard) = shard.try_lock() else {
            locked_shards += 1;
            continue;
        };
        let Some(map) = guard.as_ref() else { continue };
        for p in map.values() {
            let b = &p.build;
            if b.completed.load(Ordering::Acquire) || b.real.load(Ordering::Acquire) != 0 {
                continue;
            }
            let blocked = b.blocked.load(Ordering::Acquire);
            let wanted = b.wanted.load(Ordering::Acquire);
            let by_submit = b.by_submit.load(Ordering::Acquire);
            if blocked == 0 && !wanted && !by_submit {
                continue;
            }
            if !seen.insert(Arc::as_ptr(b) as usize) {
                continue;
            }
            let state = if !b.sent.load(Ordering::Acquire) {
                "unsent"
            } else {
                match b.queued.try_lock().ok().and_then(|g| g.as_ref().and_then(JobHandle::try_status)) {
                    Some(JobStatus::Queued) => "queued",
                    Some(JobStatus::Running) => "building",
                    Some(JobStatus::Complete) => "completing",
                    Some(JobStatus::Cancelled) => "cancelled",
                    Some(JobStatus::Panicked) => "panicked",
                    None => "building",
                }
            };
            items.push(PendingInfo {
                blocked,
                wanted,
                by_submit,
                huge: b.huge.load(Ordering::Relaxed),
                late: b.late.load(Ordering::Relaxed),
                spared: p.spared.load(Ordering::Relaxed),
                compute: p.compute,
                record: b.record,
                key: p.key,
                state,
                live_stage: b.live_stage().as_str(),
                build_seq: b.timeline.build_seq(),
                drv_seq: b.timeline.driver_seq(),
            });
        }
    }
    items.sort_by(|a, b| {
        b.blocked
            .cmp(&a.blocked)
            .then_with(|| b.wanted.cmp(&a.wanted))
            .then_with(|| b.by_submit.cmp(&a.by_submit))
            .then_with(|| b.huge.cmp(&a.huge))
            .then_with(|| a.record.cmp(&b.record))
            .then_with(|| a.key.cmp(&b.key))
    });
    let total_interesting = items.len();
    items.truncate(8);
    let pipes_s = if items.is_empty() {
        "none".to_string()
    } else {
        let list = items
            .iter()
            .map(|it| {
                let kind = if it.compute { "cs" } else { "gfx" };
                let id = if it.record != 0 {
                    format!("rec={:016x}", it.record)
                } else {
                    format!("key={:016x}", it.key)
                };
                let mut flags = Vec::new();
                if it.huge {
                    flags.push("huge");
                }
                if it.late {
                    flags.push("late");
                }
                if it.spared {
                    flags.push("spared");
                }
                if it.by_submit {
                    flags.push("submit");
                }
                let wait_s = if it.blocked > 0 {
                    format!("blocked={}", it.blocked)
                } else if it.wanted {
                    "wanted".to_string()
                } else {
                    "needed".to_string()
                };
                if flags.is_empty() {
                    format!("{kind} {id} {wait_s} {} stage={} bseq={} dseq={}", it.state, it.live_stage, it.build_seq, it.drv_seq)
                } else {
                    format!("{kind} {id} {} {wait_s} {} stage={} bseq={} dseq={}", flags.join("/"), it.state, it.live_stage, it.build_seq, it.drv_seq)
                }
            })
            .collect::<Vec<_>>()
            .join("; ");
        if total_interesting > items.len() {
            format!("{list} (+{} more)", total_interesting - items.len())
        } else {
            list
        }
    };
    let shard_note = if locked_shards > 0 {
        format!(" (skipped {locked_shards} locked shards)")
    } else {
        String::new()
    };
    let active_driver = super::super::real::active_driver_compiles_summary();
    format!(
        "phase={phase}, completions={completions}, driver(running={drv_run} blob={drv_blob} waiting={drv_wait} done={drv_done}), active_driver=[{active_driver}], queued({queued_s}), waits(active={active_waits} submits_held={subs_held} longest={longest_ms}ms), blocked/wanted=[{pipes_s}]{shard_note}"
    )
}

/// What the pipeline line (`stats_line`) shows.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(super) struct Stats {
    pub(super) made: usize,
    pub(super) graphics: usize,
    pub(super) built: usize,
    pub(super) ahead: usize,
    pub(super) huge: usize,
    /// translated ahead (`Backlog`), still in the backlog
    pub(super) warmed: usize,
    pub(super) backlog: usize,
    /// binds' waits for pipelines being built: (waits, µs) so far (`api_cost::Call::PipelineWait`)
    pub(super) waits: (u64, u64),
}

pub(super) fn stats() -> Stats {
    let l = |a: &AtomicUsize| a.load(Ordering::Relaxed);
    Stats {
        made: l(&LAZY_MADE),
        graphics: l(&LAZY_GRAPHICS),
        built: l(&LAZY_BUILT),
        ahead: l(&LAZY_AHEAD),
        huge: l(&LAZY_HUGE),
        warmed: l(&WARMED),
        backlog: l(&BACKLOG),
        waits: crate::hle::api_cost::totals()[crate::hle::api_cost::Call::PipelineWait as usize],
    }
}

/// The pipeline line for `now` when something changed since `last` (written 2 s before): how
/// many lazy pipelines the title made, how many are built and how many of those before their
/// first use (a bind did not wait for them), and how long binds stood still waiting for
/// pipelines in those 2 s (counted when a wait ends).
pub(super) fn stats_line(now: &Stats, last: &Stats, huge_kb: usize) -> Option<String> {
    if now == last {
        return None;
    }
    Some(format!(
        "D3D12.X: lazy pipelines: {} made ({} graphics), {} built ({} before their first use, {} with {huge_kb} KB of DXIL or more), {} translated ahead, {} in the build-ahead backlog; binds waited {} ms for pipelines being built ({} waits in 2 s)",
        now.made,
        now.graphics,
        now.built,
        now.ahead,
        now.huge,
        now.warmed,
        now.backlog,
        (now.waits.1 - last.waits.1) / 1000,
        now.waits.0 - last.waits.0,
    ))
}

/// The ranked-preload admission summary when it changed since `last` (written 2 s before):
/// how many earlier-run pipelines were admitted vs skipped (and why).
pub(super) fn preload_admission_line(
    now: &used_pipelines::PreloadAdmissionStats,
    last: &used_pipelines::PreloadAdmissionStats,
) -> Option<String> {
    if now == last || (now.admitted == 0 && now.skipped() == 0) {
        return None;
    }
    let cap = if now.cap == usize::MAX {
        "uncapped".to_string()
    } else {
        format!("cap {}", now.cap)
    };
    Some(format!(
        "D3D12.X: ranked preload: {} preloaded ({cap}), {} skipped ({} past rank, {} unmatched recipe, {} duplicate, {} past cap)",
        now.admitted,
        now.skipped(),
        now.skipped_rank,
        now.skipped_recipe,
        now.skipped_duplicate,
        now.skipped_cap,
    ))
}

/// The pipeline line every 2 s while it changes (`stats_line`), and the line of calls put off to
/// the submit (`put_off_line`).
pub(super) fn start_stats() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    // (a test's pipelines are not the title's)
    if cfg!(test) {
        return;
    }
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("ucl-pso-stats".into()).spawn(|| {
            let mut last = Stats::default();
            let mut last_put_off = PutOffStats::default();
            let mut last_preload = used_pipelines::PreloadAdmissionStats::default();
            let mut last_presents = super::super::present::presents();
            let mut last_driver_done = super::super::real::driver_build_counts().2;
            let mut last_translate_done = crate::gpu::recomp::dxc::compile_counts().1;
            let mut last_standin_draws = STANDIN_DRAWS.load(Ordering::Relaxed);
            let mut last_image_skips = IMAGE_SKIPS.load(Ordering::Relaxed);
            let mut last_cs_skips = CS_UNBUILT_SKIPS.load(Ordering::Relaxed);
            let mut last_slow_wait_count = slow_wait_summaries_snapshot().0.total.count;
            let mut last_all_wait_count = all_duration_wait_summary_snapshot().all.total.count;
            let mut last_sub100_wait_count = sub100ms_wait_summary_snapshot().all.count;
            let mut last_blob_total = 0u64;
            let mut last_blob_outcome_total = 0u64;
            let mut blob_ticks = 0u64;
            let mut last_phase = CompilePhase::Idle;
            let mut zero_present_ticks = 0u32;
            loop {
                std::thread::sleep(std::time::Duration::from_secs(2));
                super::super::real::reclaim_idle_driver_blobs();
                let now = stats();
                if let Some(line) = stats_line(&now, &last, super::super::real::huge_pso_bytes() >> 10) {
                    crate::xlog_info!("{line}");
                }
                let presents = super::super::present::presents();
                let presents_delta = presents.saturating_sub(last_presents);
                last_presents = presents;
                let pending = queue().try_pending_counts().unwrap_or([0; Priority::COUNT]);
                let queued_blocking = pending[Priority::Blocking.index()];
                let queued_bound = pending[Priority::BoundSoon.index()] + pending[Priority::Foreground.index()];
                let queued_preload = pending[Priority::Preload.index()] + pending[Priority::Speculative.index()];
                let queued_ahead = BACKLOG.load(Ordering::Relaxed);
                let (translate_running, translate_done) = crate::gpu::recomp::dxc::compile_counts();
                let translate_done_delta = translate_done.saturating_sub(last_translate_done);
                last_translate_done = translate_done;
                let (driver_running, driver_waiting, driver_done) = super::super::real::driver_build_counts();
                let driver_blob_running = super::super::real::driver_blob_building_count();
                let driver_done_delta = driver_done.saturating_sub(last_driver_done);
                last_driver_done = driver_done;
                let standin_draws_total = STANDIN_DRAWS.load(Ordering::Relaxed);
                let image_skips_total = IMAGE_SKIPS.load(Ordering::Relaxed);
                let cs_skips_total = CS_UNBUILT_SKIPS.load(Ordering::Relaxed);
                let cs_skips_delta = cs_skips_total > last_cs_skips;
                let skips_delta = standin_draws_total > last_standin_draws || image_skips_total > last_image_skips || cs_skips_delta;
                last_standin_draws = standin_draws_total;
                last_image_skips = image_skips_total;
                last_cs_skips = cs_skips_total;
                let subs_held = submits_held();
                let active_waits = active_bind_waits();
                let held = title_held();
                let longest_wait_us = MAX_WAIT_US_WINDOW
                    .swap(0, Ordering::AcqRel)
                    .max(active_longest_wait_us_try().unwrap_or(0));
                let longest_wait_ms = longest_wait_us / 1000;
                let compile_active = queued_blocking > 0
                    || queued_bound > 0
                    || queued_preload > 0
                    || queued_ahead > 0
                    || QUEUED_BUILDS.load(Ordering::Relaxed) > 0
                    || translate_running > 0
                    || translate_done_delta > 0
                    || driver_running > 0
                    || driver_blob_running > 0
                    || driver_waiting > 0
                    || driver_done_delta > 0
                    || now.built > last.built
                    || now.made > last.made
                    || now.waits.0 > last.waits.0
                    || active_waits > 0
                    || subs_held > 0
                    || longest_wait_ms > 0
                    || skips_delta
                    || held;
                // Exclude long-wedged small driver compiles (< huge_pso_bytes, >= 15 s) from
                // bulk-compile classification so a stuck small compile cannot pin `COMPILE_PHASE`
                // in `BulkCompile`, while legitimate huge cold compiles always keep `BulkCompile`.
                const FRESH_DRIVER_COMPILE_MAX_AGE: std::time::Duration = std::time::Duration::from_secs(15);
                let fresh_driver_running = super::super::real::active_fresh_driver_compile_count(
                    FRESH_DRIVER_COMPILE_MAX_AGE,
                    super::super::real::huge_pso_bytes(),
                )
                .unwrap_or(driver_running);
                let bulk_work = has_bulk_compile_work(
                    fresh_driver_running,
                    driver_waiting,
                    translate_running,
                    queued_blocking,
                    queued_bound,
                );
                let reentry_bulk_work = has_gameplay_reentry_bulk_work(
                    fresh_driver_running,
                    driver_waiting,
                    translate_running,
                    queued_blocking,
                );
                let phase = advance_compile_phase(
                    last_phase,
                    &mut zero_present_ticks,
                    presents_delta,
                    compile_active,
                    bulk_work,
                    reentry_bulk_work,
                );
                if phase != last_phase {
                    COMPILE_PHASE.store(phase as u8, Ordering::Release);
                    let label = if phase == CompilePhase::Gameplay && presents_delta <= 2 {
                        "gameplay(slow)"
                    } else {
                        phase.as_str()
                    };
                    crate::xlog_info!(
                        "D3D12.X: compile phase -> {label} (presents +{presents_delta} in 2 s)"
                    );
                    last_phase = phase;
                }
                if compile_active {
                    let standin_peak = FRAME_STANDIN_PEAK
                        .swap(0, Ordering::Relaxed)
                        .max(FRAME_STANDIN_DRAWS.load(Ordering::Relaxed));
                    let telemetry = CompileTelemetry {
                        phase,
                        slow_presents: presents_delta <= 2,
                        queued_blocking,
                        queued_bound,
                        queued_preload,
                        queued_ahead,
                        translate_running,
                        translate_done,
                        driver_running,
                        driver_blob_running,
                        driver_waiting,
                        driver_done,
                        longest_wait_ms,
                        submits_held: subs_held,
                        gameplay_waits: GAMEPLAY_WAIT_COUNT.load(Ordering::Relaxed),
                        gameplay_wait_ms: GAMEPLAY_WAIT_US.load(Ordering::Relaxed) / 1000,
                        standin_draws: GAMEPLAY_STANDIN_DRAWS.load(Ordering::Relaxed),
                        standin_draws_total,
                        standin_peak,
                        image_skips: GAMEPLAY_IMAGE_SKIPS.load(Ordering::Relaxed),
                        image_skips_total,
                    };
                    crate::xlog_info!("{}", compile_telemetry_line(&telemetry));
                } else {
                    FRAME_STANDIN_PEAK.store(0, Ordering::Relaxed);
                }
                if cs_skips_delta {
                    let line = {
                        let g = CS_UNBUILT_SKIP_KEYS.lock().unwrap_or_else(|e| e.into_inner());
                        match g.as_ref() {
                            Some(map) => format_cs_unbuilt_skips_line(cs_skips_total, map),
                            None => format!("D3D12.X: cs dispatches skipped for unbuilt PSO: {cs_skips_total}"),
                        }
                    };
                    crate::xlog_info!("{line}");
                }
                let all_waits = all_duration_wait_summary_snapshot();
                if all_waits.all.total.count > last_all_wait_count {
                    crate::xlog_info!("{}", format_all_wait_causes_line(&all_waits));
                    last_all_wait_count = all_waits.all.total.count;
                }
                if shader_prep_trace_enabled() {
                    let sub100 = sub100ms_wait_summary_snapshot();
                    if sub100.all.count > last_sub100_wait_count {
                        crate::xlog_info!("{}", format_sub100ms_wait_breakdown_line(&sub100));
                        last_sub100_wait_count = sub100.all.count;
                    }
                }
                let (slow_waits, slow_waits_gameplay) = slow_wait_summaries_snapshot();
                if slow_waits.total.count > last_slow_wait_count {
                    crate::xlog_info!("{}", format_slow_wait_summary_line(&slow_waits));
                    if slow_waits_gameplay.total.count > 0 {
                        crate::xlog_info!(
                            "D3D12.X: slow pipeline waits (>={} ms, gameplay): total={} ({} ms, max={} ms) [cold={}({} ms) restoration={}({} ms) backlog={}({} ms) paused_preload={}({} ms)]",
                            SLOW_WAIT_LOG_MS,
                            slow_waits_gameplay.total.count,
                            slow_waits_gameplay.total.total_ms,
                            slow_waits_gameplay.total.max_ms,
                            slow_waits_gameplay.cold.count,
                            slow_waits_gameplay.cold.total_ms,
                            slow_waits_gameplay.restoration.count,
                            slow_waits_gameplay.restoration.total_ms,
                            slow_waits_gameplay.backlog.count,
                            slow_waits_gameplay.backlog.total_ms,
                            slow_waits_gameplay.paused_preload.count,
                            slow_waits_gameplay.paused_preload.total_ms,
                        );
                    }
                    last_slow_wait_count = slow_waits.total.count;
                }
                blob_ticks += 1;
                if blob_ticks % 5 == 0 {
                    if let Some(stalled_line) = format_stalled_active_waits_line(1000) {
                        crate::xlog_warn!("{stalled_line}");
                    }
                    let (blob_total, blob_line) = super::super::real::driver_blob_build_summary();
                    if blob_total > last_blob_total {
                        crate::xlog_info!("D3D12.X: {blob_line}");
                        last_blob_total = blob_total;
                    }
                    let (outcome_total, outcome_line) = super::super::real::driver_blob_outcome_summary();
                    if outcome_total > last_blob_outcome_total {
                        if let Some(line) = outcome_line {
                            crate::xlog_info!("D3D12.X: {line}");
                        }
                        last_blob_outcome_total = outcome_total;
                    }
                }
                last = now;
                let now_preload = used_pipelines::preload_admission_stats();
                if let Some(line) = preload_admission_line(&now_preload, &last_preload) {
                    crate::xlog_info!("{line}");
                }
                last_preload = now_preload;
                let now = put_off_stats();
                if let Some(line) = put_off_line(&now, &last_put_off) {
                    crate::xlog_info!("{line}");
                }
                last_put_off = now;
            }
        });
    });
}
pub(super) static QUEUED_BUILDS: AtomicUsize = AtomicUsize::new(0);

/// Pure parser for the default-off `UCL_TRACE_SHADER_PREP` switch (cache-neutral: excluded by
/// `warm_settings.rs` because of the `UCL_TRACE_` prefix).
pub(crate) fn parse_shader_prep_trace(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim),
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
    )
}

/// Whether split shader-prep counters and sub-100 ms first-bind wait breakdowns are enabled
/// (`UCL_TRACE_SHADER_PREP=1`, default OFF).
pub(crate) fn shader_prep_trace_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_shader_prep_trace(std::env::var("UCL_TRACE_SHADER_PREP").ok().as_deref()))
}

#[inline]
fn clipped_us(start: u64, end: u64, w_start: u64, w_end: u64) -> u64 {
    if start == 0 || end == 0 || end <= start || w_end <= w_start {
        return 0;
    }
    let lo = start.max(w_start);
    let hi = end.min(w_end);
    hi.saturating_sub(lo)
}

/// Wait-attributed microsecond breakdown across the 7 disjoint stages of a pipeline build.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WaitPhaseAccum {
    pub(super) count: u64,
    pub(super) waited_us: u64,
    pub(super) q_us: u64,
    pub(super) tr_us: u64,
    pub(super) pre_drv_us: u64,
    pub(super) slot_us: u64,
    pub(super) drv_us: u64,
    pub(super) store_us: u64,
    pub(super) wake_us: u64,
    pub(super) other_us: u64,
}

impl WaitPhaseAccum {
    pub(super) fn from_trace(waited_us: u64, trace: &WaitTimelineTrace) -> Self {
        let tl = &trace.timeline;
        let w0 = trace.wait_enter_us;
        let w1 = trace.wake_us;
        let stage = trace.end_stage;
        let end_or_active = |start: u64, end: u64, active: bool| -> u64 {
            if end != 0 {
                end
            } else if active && start != 0 {
                w1
            } else {
                0
            }
        };
        let q_end = end_or_active(tl.enqueue_us, tl.dequeue_us, stage == BuildStage::Queued);
        let tr_end = end_or_active(tl.translate_start_us, tl.translate_end_us, stage == BuildStage::Translating);
        let pre_start = if tl.translate_end_us != 0 {
            tl.translate_end_us
        } else {
            tl.dequeue_us
        };
        let pre_end_raw = if tl.slot_enter_us != 0 {
            tl.slot_enter_us
        } else {
            tl.driver_start_us
        };
        let pre_active = matches!(
            stage,
            BuildStage::PreDriver
                | BuildStage::RootLookup
                | BuildStage::RootSignature
                | BuildStage::LibraryLookup
                | BuildStage::BlobLookup
                | BuildStage::MemoryProbe
        );
        let pre_end = end_or_active(pre_start, pre_end_raw, pre_active);
        let slot_end = end_or_active(tl.slot_enter_us, tl.slot_exit_us, stage == BuildStage::DriverSlotWait);
        let drv_end = end_or_active(tl.driver_start_us, tl.driver_end_us, stage == BuildStage::DriverCompiling);
        let store_end = end_or_active(tl.driver_end_us, tl.complete_us, stage == BuildStage::StoringBlob);
        let wake_start = if tl.complete_us != 0 {
            tl.complete_us.max(w0)
        } else {
            0
        };

        let mut q = clipped_us(tl.enqueue_us, q_end, w0, w1);
        let mut tr = clipped_us(tl.translate_start_us, tr_end, w0, w1);
        if tl.translate_us != 0 && stage != BuildStage::Translating {
            // (first start to last end holds the time the build was put back)
            tr = tr.min(tl.translate_us);
        }
        let mut pre_drv = clipped_us(pre_start, pre_end, w0, w1);
        let mut slot = clipped_us(tl.slot_enter_us, slot_end, w0, w1);
        let mut drv = clipped_us(tl.driver_start_us, drv_end, w0, w1);
        let mut store = clipped_us(tl.driver_end_us, store_end, w0, w1);
        let mut wake = clipped_us(wake_start, w1, w0, w1);

        // Clamp against `waited_us` so `sum + other == waited_us` holds even if wall-clock ticks drift.
        let mut rem = waited_us;
        for v in [&mut q, &mut tr, &mut pre_drv, &mut slot, &mut drv, &mut store, &mut wake] {
            if *v > rem {
                *v = rem;
            }
            rem -= *v;
        }
        Self {
            count: 1,
            waited_us,
            q_us: q,
            tr_us: tr,
            pre_drv_us: pre_drv,
            slot_us: slot,
            drv_us: drv,
            store_us: store,
            wake_us: wake,
            other_us: rem,
        }
    }

    pub(super) fn add(&mut self, rhs: Self) {
        self.count = self.count.saturating_add(rhs.count);
        self.waited_us = self.waited_us.saturating_add(rhs.waited_us);
        self.q_us = self.q_us.saturating_add(rhs.q_us);
        self.tr_us = self.tr_us.saturating_add(rhs.tr_us);
        self.pre_drv_us = self.pre_drv_us.saturating_add(rhs.pre_drv_us);
        self.slot_us = self.slot_us.saturating_add(rhs.slot_us);
        self.drv_us = self.drv_us.saturating_add(rhs.drv_us);
        self.store_us = self.store_us.saturating_add(rhs.store_us);
        self.wake_us = self.wake_us.saturating_add(rhs.wake_us);
        self.other_us = self.other_us.saturating_add(rhs.other_us);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Sub100msWaitSummary {
    pub(super) all: WaitPhaseAccum,
    pub(super) graphics: WaitPhaseAccum,
    pub(super) compute: WaitPhaseAccum,
    pub(super) first_bind_cold: WaitPhaseAccum,
}

static SUB100_WAITS: Mutex<Sub100msWaitSummary> = Mutex::new(Sub100msWaitSummary {
    all: WaitPhaseAccum {
        count: 0, waited_us: 0, q_us: 0, tr_us: 0, pre_drv_us: 0,
        slot_us: 0, drv_us: 0, store_us: 0, wake_us: 0, other_us: 0,
    },
    graphics: WaitPhaseAccum {
        count: 0, waited_us: 0, q_us: 0, tr_us: 0, pre_drv_us: 0,
        slot_us: 0, drv_us: 0, store_us: 0, wake_us: 0, other_us: 0,
    },
    compute: WaitPhaseAccum {
        count: 0, waited_us: 0, q_us: 0, tr_us: 0, pre_drv_us: 0,
        slot_us: 0, drv_us: 0, store_us: 0, wake_us: 0, other_us: 0,
    },
    first_bind_cold: WaitPhaseAccum {
        count: 0, waited_us: 0, q_us: 0, tr_us: 0, pre_drv_us: 0,
        slot_us: 0, drv_us: 0, store_us: 0, wake_us: 0, other_us: 0,
    },
});

pub(super) fn record_sub100ms_wait(
    kind: &'static str,
    cause: &'static str,
    generation: u64,
    waited_us: u64,
    trace: &WaitTimelineTrace,
) {
    let sample = WaitPhaseAccum::from_trace(waited_us, trace);
    let mut g = SUB100_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    record_sub100ms_wait_into(&mut g, kind, cause, generation, sample, trace.start_stage);
}

fn record_sub100ms_wait_into(
    s: &mut Sub100msWaitSummary,
    kind: &str,
    cause: &str,
    generation: u64,
    sample: WaitPhaseAccum,
    start_stage: BuildStage,
) {
    s.all.add(sample);
    if kind == "graphics" {
        s.graphics.add(sample);
    } else if kind == "compute" {
        s.compute.add(sample);
    }
    if cause == "cold" && generation == 0 && start_stage != BuildStage::Done {
        s.first_bind_cold.add(sample);
    }
}

pub(super) fn sub100ms_wait_summary_snapshot() -> Sub100msWaitSummary {
    *SUB100_WAITS.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn format_sub100ms_wait_breakdown_line(s: &Sub100msWaitSummary) -> String {
    let fmt_acc = |a: &WaitPhaseAccum| -> String {
        format!(
            "{} ({} ms) [q={} tr={} pre-drv={} slot={} drv={} store={} wake={} other={} ms]",
            a.count,
            a.waited_us / 1000,
            a.q_us / 1000,
            a.tr_us / 1000,
            a.pre_drv_us / 1000,
            a.slot_us / 1000,
            a.drv_us / 1000,
            a.store_us / 1000,
            a.wake_us / 1000,
            a.other_us / 1000,
        )
    };
    format!(
        "D3D12.X: sub-100ms pipeline waits breakdown: all={}; first-bind-cold={}; gfx={}({} ms) cs={}({} ms)",
        fmt_acc(&s.all),
        fmt_acc(&s.first_bind_cold),
        s.graphics.count,
        s.graphics.waited_us / 1000,
        s.compute.count,
        s.compute.waited_us / 1000,
    )
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::*;

    #[test]
    fn gameplay_to_bulk_compile_requires_three_zero_present_ticks_and_cold_work() {
        // Startup loading (`Idle -> BulkCompile`) transitions immediately on tick 1 without
        // waiting for the Gameplay hysteresis streak.
        let mut zero_ticks = 0u32;
        let phase = advance_compile_phase(CompilePhase::Idle, &mut zero_ticks, 0, true, true, true);
        assert_eq!(phase, CompilePhase::BulkCompile);
        assert_eq!(zero_ticks, 1);

        // First present exits `BulkCompile -> Gameplay` immediately and resets the streak.
        let phase = advance_compile_phase(phase, &mut zero_ticks, 1, true, true, true);
        assert_eq!(phase, CompilePhase::Gameplay);
        assert_eq!(zero_ticks, 0);

        // Single or two consecutive 0-present ticks during gameplay MUST stay `Gameplay` even
        // when real cold compile work is active.
        let phase = advance_compile_phase(phase, &mut zero_ticks, 0, true, true, true);
        assert_eq!(phase, CompilePhase::Gameplay);
        assert_eq!(zero_ticks, 1);

        let phase = advance_compile_phase(phase, &mut zero_ticks, 0, true, true, true);
        assert_eq!(phase, CompilePhase::Gameplay);
        assert_eq!(zero_ticks, 2);

        // A single present resets the streak before tick 3 so intermittent slow frames never flip.
        let phase = advance_compile_phase(phase, &mut zero_ticks, 1, true, true, true);
        assert_eq!(phase, CompilePhase::Gameplay);
        assert_eq!(zero_ticks, 0);

        // Three consecutive 0-present ticks (6 s) with real cold compile/translation work or a
        // blocking bind transition `Gameplay -> BulkCompile`.
        for expected_ticks in 1..GAMEPLAY_TO_BULK_TICKS {
            let next = advance_compile_phase(CompilePhase::Gameplay, &mut zero_ticks, 0, true, true, true);
            assert_eq!(next, CompilePhase::Gameplay);
            assert_eq!(zero_ticks, expected_ticks);
        }
        let phase = advance_compile_phase(CompilePhase::Gameplay, &mut zero_ticks, 0, true, true, true);
        assert_eq!(phase, CompilePhase::BulkCompile);
        assert_eq!(zero_ticks, GAMEPLAY_TO_BULK_TICKS);
    }

    #[test]
    fn gameplay_reentry_excludes_cached_blob_and_bound_waves() {
        // Pure cached-blob / BoundSoon waves (`cold_driver_running=0`, `cold_driver_waiting=0`,
        // `translate_running=0`, `queued_blocking=0`) must NEVER trigger `Gameplay -> BulkCompile`,
        // even across 5+ consecutive 0-present ticks while `has_bulk_compile_work` sees queued_bound >= 8.
        assert!(!has_gameplay_reentry_bulk_work(0, 0, 0, 0));
        assert!(has_bulk_compile_work(0, 0, 0, 0, BULK_BACKLOG_THRESHOLD));
        assert!(has_gameplay_reentry_bulk_work(1, 0, 0, 0));
        assert!(has_gameplay_reentry_bulk_work(0, 1, 0, 0));
        assert!(has_gameplay_reentry_bulk_work(0, 0, 1, 0));
        assert!(has_gameplay_reentry_bulk_work(0, 0, 0, 1));

        let mut phase = CompilePhase::Gameplay;
        let mut zero_ticks = 0u32;
        for _ in 0..5 {
            phase = advance_compile_phase(
                phase,
                &mut zero_ticks,
                0,
                true,
                true,  // e.g. queued_bound >= 8 cached blobs
                false, // no cold compile / translate / blocking work
            );
            assert_eq!(phase, CompilePhase::Gameplay);
        }
        assert_eq!(zero_ticks, 5);
    }

    #[test]
    fn clear_cs_unbuilt_skip_key_removes_completed_entry_without_dropping_active_peers() {
        let k_done = 0x7E57_B501u64;
        let k_active = 0x7E57_B502u64;
        note_cs_unbuilt_skip_detail(k_done, "queued+w", 4);
        note_cs_unbuilt_skip_detail(k_active, "gate+w", 2);
        clear_cs_unbuilt_skip_key(k_done);
        {
            let g = CS_UNBUILT_SKIP_KEYS.lock().unwrap_or_else(|e| e.into_inner());
            let map = g.as_ref().expect("skip map initialized");
            assert!(!map.contains_key(&k_done), "completed key must be removed from top skips");
            assert!(map.contains_key(&k_active), "active peer key must remain");
        }
        clear_cs_unbuilt_skip_key(k_active);
    }

    #[test]
    fn on_present_tracks_per_frame_standin_peak_and_resets_frame_counter() {
        let _ = note_gfx_standin_draw();
        let _ = note_gfx_standin_draw();
        let _ = note_gfx_standin_draw();
        on_present();
        assert!(FRAME_STANDIN_PEAK.load(Ordering::Relaxed) >= 3);
    }

    #[test]
    fn a_build_put_back_between_two_translations_counts_the_translations_only() {
        let build = Arc::new(Build::new_keyed_kind(Box::new(|| 0), false, None, None, PipelineKind::Compute));
        let tl = &build.timeline;
        // 40 ms, put back for 400 s, then two stages of 30 and 10 ms
        for (start, end) in [(1_000_000, 1_040_000), (401_040_000, 401_070_000), (401_080_000, 401_090_000)] {
            tl.note_translate_start_at(start);
            tl.note_translate_end_at(end);
        }
        // (an end without a start adds nothing)
        tl.note_translate_end_at(401_095_000);
        let snap = tl.snapshot();
        assert_eq!((snap.translate_start_us, snap.translate_end_us, snap.translate_us), (1_000_000, 401_095_000, 80_000));
        assert!(snap.format_tl_ms(1_000_000, 401_100_000).contains(" tr=80 "), "{}", snap.format_tl_ms(1_000_000, 401_100_000));
        let trace = WaitTimelineTrace {
            start_stage: BuildStage::Queued, end_stage: BuildStage::Done, wait_enter_us: 401_000_000, wake_us: 401_100_000, timeline: snap,
        };
        assert_eq!(WaitPhaseAccum::from_trace(100_000, &trace).tr_us, 80_000);
    }

    #[test]
    fn build_timeline_stage_transitions_earliest_cas_and_trace_formatting() {
        let build = Arc::new(Build::new_keyed_kind(
            Box::new(|| 0),
            false,
            None,
            None,
            PipelineKind::Compute,
        ));
        let bseq = build.timeline.build_seq();
        assert!(bseq >= 1, "build_seq must be assigned monotonically");
        assert_eq!(build.live_stage(), BuildStage::Unscheduled);
        assert_eq!(build.live_stage().as_str(), "unscheduled");

        // Unset phases format cleanly as `-`.
        let empty = build.timeline.snapshot();
        assert_eq!(
            empty.format_tl_ms(100_000, 150_000),
            "tl_ms(q=- tr=- slot=- drv=- store=- wake=-)"
        );

        // Earliest-wins CAS keeps first enqueue_us and translate_start_us; stage progresses cleanly.
        build.timeline.note_enqueue_at(1_000_000);
        assert_eq!(build.live_stage(), BuildStage::Queued);
        build.timeline.note_enqueue_at(2_000_000);
        build.timeline.note_dequeue_at(1_050_000);

        build.timeline.note_translate_start_at(1_060_000);
        assert_eq!(build.live_stage(), BuildStage::Translating);
        build.timeline.note_translate_start_at(1_090_000);
        build.timeline.note_translate_end_at(1_180_000);

        build.timeline.note_driver_slot_enter_at(1_190_000);
        assert_eq!(build.live_stage(), BuildStage::DriverSlotWait);
        build.timeline.note_driver_slot_exit_at(42, 1_440_000);

        build.timeline.note_driver_compile_start_at(1_450_000);
        assert_eq!(build.live_stage(), BuildStage::DriverCompiling);
        build.timeline.note_driver_compile_end_at(2_950_000);

        build.timeline.note_storing_blob();
        assert_eq!(build.live_stage(), BuildStage::StoringBlob);

        build.timeline.note_complete_at(3_020_000);
        assert_eq!(build.live_stage(), BuildStage::Done);

        let snap = build.timeline.snapshot();
        assert_eq!(snap.build_seq, bseq);
        assert_eq!(snap.driver_seq, 42);
        assert_eq!(snap.enqueue_us, 1_000_000);
        assert_eq!(snap.translate_start_us, 1_060_000);
        assert_eq!(
            snap.format_tl_ms(1_010_000, 3_035_000),
            "tl_ms(q=50 tr=120 slot=250 drv=1500 store=70 wake=15)"
        );

        // Saturating diffs handle reversed/racing clocks without underflow.
        assert_eq!(
            snap.format_tl_ms(3_100_000, 3_050_000),
            "tl_ms(q=50 tr=120 slot=250 drv=1500 store=70 wake=0)"
        );

        let trace = WaitTimelineTrace {
            start_stage: BuildStage::Queued,
            end_stage: BuildStage::Done,
            wait_enter_us: 1_010_000,
            wake_us: 3_035_000,
            timeline: snap,
        };
        let sample = SlowWaitSample {
            wait_id: 7,
            kind: "compute",
            cause: "cold",
            stage: "queued",
            generation: 0,
            outcome: "built",
            record: 0x1122_3344_5566_7788,
            key: 0x99AA,
            recipe: 0xBBCC,
            phase: CompilePhase::Gameplay,
            at_submit: false,
            waited_ms: 2025,
        };
        let line = format_slow_wait_line_with_trace(
            &sample,
            SlowWaitBucket { count: 1, total_ms: 2025, max_ms: 2025 },
            Some(&trace),
        );
        assert!(
            line.contains(&format!(
                "stage=queued->done build_seq={bseq} drv_seq=42 tl_ms(q=50 tr=120 slot=250 drv=1500 store=70 wake=15)"
            )),
            "unexpected slow-wait trace line: {line}"
        );

        // Active-wait heartbeat reads LIVE stage and drv_seq through Weak<Build>.
        let wait_id = begin_active_wait_for(
            std::time::Instant::now() - std::time::Duration::from_millis(1500),
            Some(Arc::downgrade(&build)),
            "compute",
            "cold",
            0x1122_3344_5566_7788,
            0x99AA,
            0xBBCC,
        );
        let live_line = format_stalled_active_waits_line(1000).expect("stalled wait reported");
        assert!(
            live_line.contains(&format!("wait_id={wait_id}"))
                && live_line.contains("stage=done")
                && live_line.contains("drv_seq=42"),
            "unexpected stalled active wait heartbeat: {live_line}"
        );
        let _ = remove_active_wait(wait_id);
    }

    #[test]
    fn warm_cutoff_gates_speculative_backlog_and_preload_schedule() {
        assert_eq!(parse_warm_drain_max_secs(None), 0);
        assert_eq!(parse_warm_drain_max_secs(Some("")), 0);
        assert_eq!(parse_warm_drain_max_secs(Some("bad")), 0);
        assert_eq!(parse_warm_drain_max_secs(Some("0")), 0);
        assert_eq!(parse_warm_drain_max_secs(Some(" 45 ")), 45);

        assert!(workers::should_drop_schedule_for_cutoff(true, true, Priority::Preload, false, false, false));
        assert!(workers::should_drop_schedule_for_cutoff(true, false, Priority::Speculative, false, false, false));
        assert!(!workers::should_drop_schedule_for_cutoff(true, true, Priority::Preload, true, false, false));
        assert!(!workers::should_drop_schedule_for_cutoff(true, false, Priority::Blocking, false, true, false));
        assert!(!workers::should_drop_schedule_for_cutoff(true, false, Priority::Foreground, false, false, true));
        assert!(!workers::should_drop_schedule_for_cutoff(false, true, Priority::Preload, false, false, false));

        {
            let _cutoff = TestWarmCutoffGuard::set(true);
            assert!(is_warm_cutoff());
        }
        assert!(!is_warm_cutoff() || WARM_CUTOFF.load(Ordering::Acquire));

        let mut b = Backlog::default();
        let make_build = |rec: u64, kind: PipelineKind, warm: bool| {
            Arc::new(
                Build::new_keyed_kind(Box::new(|| 0), false, None, None, kind)
                    .with_submit(true, rec, warm.then(|| Box::new(|| {}) as Warm)),
            )
        };
        b.push(make_build(1, PipelineKind::Compute, false));
        b.push(make_build(2, PipelineKind::Graphics, true));
        b.push_ranked(10, make_build(3, PipelineKind::Compute, false));
        b.push_ranked(11, make_build(4, PipelineKind::Graphics, true));
        let spared_unwanted = make_build(5, PipelineKind::Compute, false);
        spared_unwanted.sent.store(true, Ordering::Release);
        b.spared.push_back(spared_unwanted);
        let spared_wanted = make_build(6, PipelineKind::Compute, false);
        spared_wanted.sent.store(true, Ordering::Release);
        spared_wanted.wanted.store(true, Ordering::Release);
        b.spared.push_back(spared_wanted);

        // Under cutoff: only explicitly wanted spared item pops; all speculative lanes stay blocked.
        let (first, _) = b.next_with_cutoff(true, true, true, true).expect("wanted spared pops under cutoff");
        assert_eq!(first.record, 6);
        b.built(false, true);
        assert!(
            b.next_with_cutoff(true, true, true, true).is_none(),
            "cutoff must not pop speculative Warm/unused/ranked/unwanted-spared items"
        );

        // `clear_speculative` clears every unstarted speculative lane while keeping wanted spared.
        let spared_wanted_2 = make_build(7, PipelineKind::Compute, false);
        spared_wanted_2.sent.store(true, Ordering::Release);
        spared_wanted_2.wanted.store(true, Ordering::Release);
        b.spared.push_back(spared_wanted_2);
        let removed = b.clear_speculative();
        assert_eq!(removed.len(), 5);
        assert_eq!(b.len(), 1);
        assert_eq!(b.spared.len(), 1);
        assert_eq!(b.spared[0].record, 7);
    }

    #[test]
    fn parse_shader_prep_trace_defaults_off_and_accepts_truthy() {
        for off in [None, Some(""), Some("0"), Some("false"), Some("off"), Some("  0  ")] {
            assert!(!parse_shader_prep_trace(off), "expected false for {off:?}");
        }
        for on in [Some("1"), Some(" 1 "), Some("true"), Some("TRUE"), Some("on"), Some("ON")] {
            assert!(parse_shader_prep_trace(on), "expected true for {on:?}");
        }
    }

    #[test]
    fn sub100ms_phase_breakdown_clips_mid_build_waits_and_computes_pre_drv() {
        let full_tl = TimelineSnapshot {
            enqueue_us: 1000,
            dequeue_us: 2000,
            translate_start_us: 2000,
            translate_end_us: 5000,
            slot_enter_us: 7000,
            slot_exit_us: 9000,
            driver_start_us: 9000,
            driver_end_us: 12000,
            complete_us: 14000,
            live_stage: BuildStage::Done as u8,
            ..Default::default()
        };
        // Full wait spanning before enqueue to after complete.
        let t_full = WaitTimelineTrace {
            start_stage: BuildStage::Queued,
            end_stage: BuildStage::Done,
            wait_enter_us: 500,
            wake_us: 15000,
            timeline: full_tl,
        };
        let a = WaitPhaseAccum::from_trace(14500, &t_full);
        assert_eq!((a.q_us, a.tr_us, a.pre_drv_us, a.slot_us, a.drv_us, a.store_us, a.wake_us, a.other_us),
            (1000, 3000, 2000, 2000, 3000, 2000, 1000, 500));
        assert_eq!(a.q_us + a.tr_us + a.pre_drv_us + a.slot_us + a.drv_us + a.store_us + a.wake_us + a.other_us, a.waited_us);

        // Wait entering mid-driver compile must clip out earlier stages.
        let t_mid = WaitTimelineTrace {
            start_stage: BuildStage::DriverCompiling,
            end_stage: BuildStage::Done,
            wait_enter_us: 10500,
            wake_us: 15000,
            timeline: full_tl,
        };
        let b = WaitPhaseAccum::from_trace(4500, &t_mid);
        assert_eq!((b.q_us, b.tr_us, b.pre_drv_us, b.slot_us, b.drv_us, b.store_us, b.wake_us, b.other_us),
            (0, 0, 0, 0, 1500, 2000, 1000, 0));

        // Timed-out active stage with end_us == 0 attributes time up to wake_us.
        let t_timeout = WaitTimelineTrace {
            start_stage: BuildStage::DriverCompiling,
            end_stage: BuildStage::DriverCompiling,
            wait_enter_us: 10000,
            wake_us: 15000,
            timeline: TimelineSnapshot {
                driver_start_us: 9000,
                driver_end_us: 0,
                live_stage: BuildStage::DriverCompiling as u8,
                ..Default::default()
            },
        };
        let c = WaitPhaseAccum::from_trace(5000, &t_timeout);
        assert_eq!((c.drv_us, c.other_us), (5000, 0));
    }

    #[test]
    fn sub100ms_breakdown_splits_graphics_compute_and_first_bind_cold() {
        let mut s = Sub100msWaitSummary::default();
        let cold_gfx = WaitPhaseAccum { count: 1, waited_us: 10_000, drv_us: 10_000, ..Default::default() };
        let restore_cs = WaitPhaseAccum { count: 1, waited_us: 5_000, tr_us: 5_000, ..Default::default() };
        let regen_cs = WaitPhaseAccum { count: 1, waited_us: 4_000, drv_us: 4_000, ..Default::default() };
        record_sub100ms_wait_into(&mut s, "graphics", "cold", 0, cold_gfx, BuildStage::Queued);
        record_sub100ms_wait_into(&mut s, "compute", "restoration", 0, restore_cs, BuildStage::Queued);
        record_sub100ms_wait_into(&mut s, "compute", "cold", 2, regen_cs, BuildStage::Queued);
        assert_eq!(s.all.count, 3);
        assert_eq!(s.graphics.count, 1);
        assert_eq!(s.compute.count, 2);
        assert_eq!(s.first_bind_cold.count, 1);
        assert_eq!(s.first_bind_cold.waited_us, 10_000);
        let line = format_sub100ms_wait_breakdown_line(&s);
        assert!(line.contains("all=3 (19 ms)"));
        assert!(line.contains("first-bind-cold=1 (10 ms)"));
        assert!(line.contains("pre-drv="));
        assert!(line.contains("gfx=1(10 ms) cs=2(9 ms)"));
    }
}

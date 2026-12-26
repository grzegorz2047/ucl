//! How long a bind waits for a pipeline that is being built, and what it goes on with.
use super::*;

/// `resolve`, waiting for a pipeline still being built on a foreground worker.
pub fn resolve_wait(pso: usize) -> usize {
    resolve_wait_budgets(pso, wait_budget(), gfx_wait_budget(), cs_wait_budget())
}

/// The pipeline to bind and whether that exact choice was a stand-in for an unfinished build.
/// The answer stays true if a successful build ends after this bind chose its stand-in.
pub fn resolve_wait_bound(pso: usize) -> (usize, bool) {
    let Some(p) = entry(pso) else { return (pso, false) };
    let bound = resolve_wait_budgets(pso, wait_budget(), gfx_wait_budget(), cs_wait_budget());
    (bound, p.bound_unbuilt(pso, bound))
}

/// `resolve_wait_bound` with one `budget` for the pipeline (None: until it is built).
#[cfg(test)]
pub(super) fn resolve_wait_bound_for(pso: usize, budget: Option<std::time::Duration>) -> (usize, bool) {
    let Some(p) = entry(pso) else { return (pso, false) };
    let bound = resolve_wait_for(pso, budget);
    (bound, p.bound_unbuilt(pso, bound))
}

/// `resolve_wait` with the budget of every pipeline (`UCL_PSO_WAIT_MS`), the one of graphics
/// pipelines (`UCL_GFX_PSO_WAIT_MS`) and the one of compute pipelines (`UCL_CS_PSO_WAIT_MS`).
pub(super) fn resolve_wait_budgets(pso: usize, all: Option<std::time::Duration>, gfx: Option<std::time::Duration>, cs: Option<std::time::Duration>) -> usize {
    let Some(p) = entry(pso) else {
        super::super::pso_manifest::note_ready_compute(pso);
        return pso;
    };
    p.note_use();
    resolve_wait_pending_budgets(&p, pso, all, gfx, cs)
}

/// `resolve_wait_pending` applying the per-kind wait budgets (`UCL_PSO_WAIT_MS`, per-second
/// `UCL_GFX_PSO_WAIT_MS` via `gfx_wait_left`/`gfx_wait_spent`, and `UCL_CS_PSO_WAIT_MS`) directly
/// to an already-retained `Pending` without re-consulting `PENDING`.
pub(super) fn resolve_wait_pending_budgets(
    p: &Arc<Pending>,
    pso: usize,
    all: Option<std::time::Duration>,
    gfx: Option<std::time::Duration>,
    cs: Option<std::time::Duration>,
) -> usize {
    match gfx.filter(|_| !p.compute) {
        // the graphics budget is a thread's for a second, not one for each pipeline
        Some(budget) => {
            let start = std::time::Instant::now();
            let r = resolve_wait_pending(p, pso, Some(gfx_wait_left(budget, start)));
            let end = std::time::Instant::now();
            gfx_wait_spent_at(end.saturating_duration_since(start), end);
            r
        }
        None => resolve_wait_pending(p, pso, budget_for(p.compute, all, gfx, cs)),
    }
}

thread_local! {
    /// What this thread may still wait for graphics pipelines (`gfx_wait_left`): the
    /// milliseconds left, and when they were last counted.
    static GFX_WAIT: std::cell::Cell<(f64, Option<std::time::Instant>)> = const { std::cell::Cell::new((0.0, None)) };
}

/// Minimum remaining budget returned as a non-zero wait by `gfx_wait_left`: sub-millisecond
/// micro-refills between back-to-back draws would otherwise round up to a 1–15.6 ms OS sleep on
/// Windows and churn `want()`/`leave()` on every draw in a cold burst. Fractional refills still
/// accumulate in `GFX_WAIT` until they reach this threshold (or `budget` when `budget < 1 ms`).
const MIN_GFX_WAIT_MS: f64 = 1.0;

/// How long this thread may wait for a graphics pipeline at `now`, with `budget` to spend in a
/// second: what is left of it (it fills again at `budget` a second, to `budget` at most).
///
/// The budget is not one for each pipeline: the first frames of a title's world bind hundreds
/// of pipelines never used before, one draw after another on one thread. With 500 ms for each,
/// a retail title's thread stood still 500 ms more than 500 times in a row on a cold cache and
/// showed no frame for minutes, although every one of those pipelines was being built
/// meanwhile. With a share of the thread's time instead, the wait is spent on the first ones
/// (and on any that is built within milliseconds: a pipeline made from a kept blob), the
/// thread goes on, and the rest draw once they are built.
pub(super) fn gfx_wait_left(budget: std::time::Duration, now: std::time::Instant) -> std::time::Duration {
    GFX_WAIT.with(|w| {
        let (left, at) = w.get();
        let full = budget.as_secs_f64() * 1000.0;
        let left = match at {
            None => full,
            Some(at) => (left + now.saturating_duration_since(at).as_secs_f64() * full).min(full),
        };
        w.set((left, Some(now)));
        if left < full.min(MIN_GFX_WAIT_MS) {
            std::time::Duration::ZERO
        } else {
            std::time::Duration::from_secs_f64(left / 1000.0)
        }
    })
}

/// This thread waited `waited` for a graphics pipeline (`gfx_wait_left`), without advancing the
/// refill clock (used by tests that control `now` explicitly).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn gfx_wait_spent(waited: std::time::Duration) {
    GFX_WAIT.with(|w| {
        let (left, at) = w.get();
        w.set(((left - waited.as_secs_f64() * 1000.0).max(0.0), at));
    })
}

/// This thread waited `waited` ending at `end` (`gfx_wait_left`): advances the refill clock to
/// `end` so time spent blocked waiting does not immediately refill the leaky bucket.
pub(super) fn gfx_wait_spent_at(waited: std::time::Duration, end: std::time::Instant) {
    GFX_WAIT.with(|w| {
        let (left, _) = w.get();
        w.set(((left - waited.as_secs_f64() * 1000.0).max(0.0), Some(end)));
    })
}

/// How long a bind waits for a pipeline of this kind: a compute one by `cs` if there is one, else
/// by `all` (a skipped dispatch leaves out data for later work: `cs_wait_budget`), a graphics one
/// by `gfx` if there is one.
pub(super) fn budget_for(compute: bool, all: Option<std::time::Duration>, gfx: Option<std::time::Duration>, cs: Option<std::time::Duration>) -> Option<std::time::Duration> {
    if compute { cs.or(all) } else { gfx.or(all) }
}

/// `resolve_wait`, waiting at most `budget` (None: until the pipeline is built).
#[cfg(test)]
pub(super) fn resolve_wait_for(pso: usize, budget: Option<std::time::Duration>) -> usize {
    let Some(p) = entry(pso) else {
        super::super::pso_manifest::note_ready_compute(pso);
        return pso;
    };
    p.note_use();
    resolve_wait_pending(&p, pso, budget)
}

pub(super) fn resolve_wait_pending(p: &Arc<Pending>, pso: usize, budget: Option<std::time::Duration>) -> usize {
    if let real @ 1.. = p.build.real.load(Ordering::Acquire) {
        return real;
    }
    if p.is_spared_now() {
        let extra = first_image_wait(p);
        if !extra.is_zero() {
            let bound = resolve_within(p, pso, extra);
            crate::xlog_info!(
                "D3D12.X: first image wait record {:016x} budget_us={} ready={}",
                p.build.record, extra.as_micros(), p.build.real.load(Ordering::Acquire) == bound && bound != 0
            );
            return bound;
        }
        return resolve_spared(p, pso);
    }
    if let Some(budget) = budget {
        // Only non-spared, not-yet-late compute at submission. Explicit overrides
        // and the normal 16 ms floor survive an exhausted shared window.
        let budget = if p.compute && deferred_stats::producer_candidate()
            && !p.late.load(Ordering::Acquire) && !p.spared.load(Ordering::Acquire)
            && budget == std::time::Duration::from_millis(DEFAULT_CS_WAIT_MS)
            && wait_budget().is_none() && cs_wait_setting() == GfxWaitSetting::DefaultPhaseAware
        {
            producer_wait_budget(budget)
        } else {
            budget
        };
        return resolve_within(p, pso, budget);
    }
    if p.build.completed.load(Ordering::Acquire) {
        return built_or(p, pso);
    }
    // (the title's thread is held from here until the pipeline is built)
    let _stall = crate::stall::span(crate::stall::StallKind::PipelineWait);
    let mut wait = Wait::new(p);
    // Mark it wanted before an unsent build is queued: the worker and its DXC/driver
    // admission see demand from their first instruction. An already queued build is
    // promoted by `want`. `want_guard` balances `blocked`/`waiters`/`wanted` on exit.
    let want = p.build.want_guard();
    schedule(&p.build, Priority::Blocking, false, None);
    let built = wait.until_done(None);
    wait.set_outcome(if built && p.build.real.load(Ordering::Acquire) != 0 {
        "built"
    } else {
        "failed"
    });
    drop(want);
    drop(wait);
    built_or(p, pso)
}

/// `p`'s real pipeline once built, else `pso` (its stand-in).
fn built_or(p: &Pending, pso: usize) -> usize {
    match p.build.real.load(Ordering::Acquire) {
        0 => p.stand(pso),
        r => r,
    }
}

/// Snapshot wait cause lock-free / `try_lock`-only before `want()` / `schedule()` mutates state.
pub(super) fn snapshot_wait_cause(p: &Pending) -> &'static str {
    if p.build.eviction.try_lock().ok().is_some_and(|g| g.is_some()) {
        "restoration"
    } else if p.build.paused_preload.load(Ordering::Acquire) {
        "paused_preload"
    } else if p.spared.load(Ordering::Acquire) || p.build.spared.load(Ordering::Acquire) {
        "backlog_spared"
    } else if p.build.sent.load(Ordering::Acquire)
        && p.build.queued.try_lock().ok().is_some_and(|g| g.is_none())
        && p.build.job.try_lock().ok().is_some_and(|g| g.is_some())
    {
        "backlog"
    } else {
        "cold"
    }
}

/// Snapshot worker stage lock-free / `try_lock`-only before sleeping.
#[cfg(test)]
pub(super) fn snapshot_worker_stage(build: &Build) -> &'static str {
    if build.completed.load(Ordering::Acquire) {
        "done"
    } else if build.is_in_driver() {
        "driver"
    } else if build.job.try_lock().ok().is_some_and(|g| g.is_none()) {
        "translate_or_gate"
    } else if build.paused_preload.load(Ordering::Acquire) {
        "paused_preload"
    } else if !build.sent.load(Ordering::Acquire) {
        "unsent"
    } else if build.queued.try_lock().ok().is_some_and(|g| g.is_some()) {
        "queued"
    } else {
        "backlog"
    }
}

/// A wait of one of the title's threads for a pipeline still being built: the title is held
/// (`title_held`), the time is counted (`api_cost::Call::PipelineWait`, the pipeline line),
/// the first wait for a pipeline that passes 1 s is logged with the thread, cause, live stage
/// transition, timeline breakdown, key, and recipe – and every completed wait >= 100 ms is
/// separately aggregated per generation so `Build.warned` never suppresses repeat waits.
pub(super) struct Wait<'a> {
    p: &'a Pending,
    start: std::time::Instant,
    wait_enter_us: u64,
    active_id: u64,
    at_submit: bool,
    start_phase: CompilePhase,
    cause: &'static str,
    start_stage: BuildStage,
    generation: u64,
    key: u64,
    recipe: u64,
    outcome: &'static str,
    /// this wait logged that it passed 1 s
    logged: bool,
    _held: Held,
    _cost: crate::hle::api_cost::Timer,
}

/// A wait this long is logged (once a build).
const LONG_WAIT: std::time::Duration = std::time::Duration::from_secs(1);

impl<'a> Wait<'a> {
    fn new(p: &'a Pending) -> Wait<'a> {
        let start = std::time::Instant::now();
        let wait_enter_us = timeline_now_us();
        let cause = snapshot_wait_cause(p);
        let start_stage = p.build.live_stage();
        let recipe = p.manifest_recipe.load(Ordering::Acquire);
        let kind = if p.compute { "compute" } else { "graphics" };
        let active_id = begin_active_wait_for(
            start,
            Some(Arc::downgrade(&p.build)),
            kind,
            cause,
            p.build.record,
            p.key,
            recipe,
        );
        let at_submit = is_at_submit();
        if at_submit {
            SUBMITS_HELD.fetch_add(1, Ordering::AcqRel);
        }
        let generation = p.build.recipe.as_ref().map_or(0, Recipe::resident_generation);
        Wait {
            p,
            start,
            wait_enter_us,
            active_id,
            at_submit,
            start_phase: current_compile_phase(),
            cause,
            start_stage,
            generation,
            key: p.key,
            recipe,
            outcome: "ended",
            logged: false,
            _held: Held::new(),
            _cost: crate::hle::api_cost::time(crate::hle::api_cost::Call::PipelineWait),
        }
    }

    fn set_outcome(&mut self, outcome: &'static str) {
        self.outcome = outcome;
    }

    fn kind(&self) -> &'static str {
        if self.p.compute { "compute" } else { "graphics" }
    }

    fn sample_trace(&self) -> WaitTimelineTrace {
        let wake_us = timeline_now_us();
        let end_stage = self.p.build.live_stage();
        let timeline = self.p.build.timeline.snapshot();
        WaitTimelineTrace {
            start_stage: self.start_stage,
            end_stage,
            wait_enter_us: self.wait_enter_us,
            wake_us,
            timeline,
        }
    }

    /// Until the pipeline is built (true) or `budget` from the start of the wait is over
    /// (false; None: no budget).
    fn until_done(&mut self, budget: Option<std::time::Duration>) -> bool {
        let build = &self.p.build;
        loop {
            let waited = self.start.elapsed();
            if waited >= LONG_WAIT && !build.warned.swap(true, Ordering::Relaxed) {
                self.logged = true;
                let trace = self.sample_trace();
                crate::xlog_warn!(
                    "D3D12.X: thread {} has waited {} ms for a {} pipeline still being built (its draw or dispatch stands still) wait_id={} cause={} {} gen={} record={:016x} key={:016x} recipe={:016x} phase={} at_submit={} budget_ms={:?}",
                    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
                    waited.as_millis(),
                    self.kind(),
                    self.active_id,
                    self.cause,
                    trace.format_fields(),
                    self.generation,
                    build.record,
                    self.key,
                    self.recipe,
                    self.start_phase.as_str(),
                    self.at_submit,
                    budget.map(|b| b.as_millis())
                );
            }
            // Never without an end: the worker for it may not have started, and nobody else would try.
            start_missing_workers();
            let to_long = LONG_WAIT.saturating_sub(waited);
            let look = if to_long.is_zero() { LONG_WAIT } else { to_long };
            let step = budget.map_or(look, |b| b.saturating_sub(waited).min(look));
            let done = build.done.lock().unwrap();
            let done = build.cv.wait_timeout_while(done, step, |d| !*d).unwrap().0;
            if *done {
                return true;
            }
            drop(done);
            if budget.is_some_and(|b| self.start.elapsed() >= b) {
                return false;
            }
        }
    }
}

impl Drop for Wait<'_> {
    fn drop(&mut self) {
        let waited = self.start.elapsed();
        let waited_us = waited.as_micros().min(u64::MAX as u128) as u64;
        let waited_ms = waited_us / 1000;
        end_active_wait_with_cause(self.active_id, waited_us, self.start_phase, self.cause);
        if self.at_submit {
            SUBMITS_HELD.fetch_sub(1, Ordering::AcqRel);
            SUBMIT_WAITS.fetch_add(1, Ordering::Relaxed);
            SUBMIT_WAIT_US.fetch_add(waited_us, Ordering::Relaxed);
        }
        let log_long = self.logged || (waited >= LONG_WAIT && !self.p.build.warned.swap(true, Ordering::Relaxed));
        let log_slow = waited_ms >= SLOW_WAIT_LOG_MS;
        if waited_ms < SLOW_WAIT_LOG_MS && shader_prep_trace_enabled() {
            let trace = self.sample_trace();
            record_sub100ms_wait(self.kind(), self.cause, self.generation, waited_us, &trace);
        }
        if log_long || log_slow {
            let trace = self.sample_trace();
            if log_long {
                crate::xlog_warn!(
                    "D3D12.X: thread {} waited {} ms for a {} pipeline being built wait_id={} cause={} {} gen={} record={:016x} key={:016x} recipe={:016x} phase={} at_submit={}",
                    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
                    waited.as_millis(),
                    self.kind(),
                    self.active_id,
                    self.cause,
                    trace.format_fields(),
                    self.generation,
                    self.p.build.record,
                    self.key,
                    self.recipe,
                    self.start_phase.as_str(),
                    self.at_submit
                );
            }
            if log_slow {
                record_completed_slow_wait_with_trace(
                    SlowWaitSample {
                        wait_id: self.active_id,
                        kind: self.kind(),
                        cause: self.cause,
                        stage: self.start_stage.as_str(),
                        generation: self.generation,
                        outcome: self.outcome,
                        record: self.p.build.record,
                        key: self.key,
                        recipe: self.recipe,
                        phase: self.start_phase,
                        at_submit: self.at_submit,
                        waited_ms,
                    },
                    Some(&trace),
                );
            }
        }
    }
}

/// How long a bind waits for a pipeline still being built (`UCL_PSO_WAIT_MS`; unset or 0: until
/// it is built). A retail game's foreground worker can spend over 30 s in the driver on the
/// biggest translated programs; the waiting title thread remains held for that time.
pub(super) fn wait_budget() -> Option<std::time::Duration> {
    static B: OnceLock<Option<std::time::Duration>> = OnceLock::new();
    *B.get_or_init(|| budget_of(std::env::var("UCL_PSO_WAIT_MS").ok().as_deref()))
}

/// Whether binds have an explicit time bound. A dispatch is then recorded immediately instead of
/// deferred to the submit, where it would only wait for the same bound.
pub(in crate::hle::d3d12x) fn waits_bounded() -> bool {
    wait_budget().is_some()
}

/// Per-second thread wait budget for unbuilt graphics pipelines when explicitly opted into
/// phase-aware mode (`UCL_GFX_PSO_WAIT_MS=phase` or `auto`): 16 ms in `Gameplay`, unbounded in
/// `Idle` and `BulkCompile`. By default (`UCL_GFX_PSO_WAIT_MS` unset), graphics pipelines wait
/// until built so required scene/decal/cutscene draws are never silently replaced by stand-ins.
pub(super) const DEFAULT_GFX_WAIT_MS: u64 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GfxWaitSetting {
    /// Explicit `"phase"` / `"auto"`: apply `DEFAULT_GFX_WAIT_MS` / `DEFAULT_CS_WAIT_MS` (16 ms)
    /// only in `Gameplay`, and wait normally (`None`) during `Idle` and `BulkCompile`.
    DefaultPhaseAware,
    /// Default (unset / empty / invalid) or explicit `0`, `unbounded`, `off`, `false`: unbounded
    /// wait in all phases (falling back to `UCL_PSO_WAIT_MS` if explicitly set).
    Unbounded,
    /// Explicit `<N>` (`N > 0`): honor `N ms` in all phases.
    Fixed(std::time::Duration),
}

/// Parse `UCL_GFX_PSO_WAIT_MS`: unset / empty / invalid / `"0"` / `"unbounded"` / `"off"` /
/// `"false"` -> `Unbounded` (`None` in all phases so draws wait until built rather than skipping);
/// explicit `"phase"` / `"auto"` -> `DefaultPhaseAware` (`DEFAULT_GFX_WAIT_MS` in `Gameplay`,
/// unbounded in `Idle`/`BulkCompile`); explicit `<N>` (`N > 0`) -> `Fixed(N ms)` across all phases.
pub(super) fn parse_gfx_wait_setting(raw: Option<&str>) -> GfxWaitSetting {
    let Some(v) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return GfxWaitSetting::Unbounded;
    };
    if v.eq_ignore_ascii_case("unbounded")
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("false")
    {
        return GfxWaitSetting::Unbounded;
    }
    if v.eq_ignore_ascii_case("phase") || v.eq_ignore_ascii_case("auto") {
        return GfxWaitSetting::DefaultPhaseAware;
    }
    match v.parse::<u64>() {
        Ok(0) => GfxWaitSetting::Unbounded,
        Ok(ms) => GfxWaitSetting::Fixed(std::time::Duration::from_millis(ms)),
        Err(_) => GfxWaitSetting::Unbounded,
    }
}

pub(super) fn effective_gfx_wait_budget(
    setting: GfxWaitSetting,
    phase: CompilePhase,
) -> Option<std::time::Duration> {
    match setting {
        GfxWaitSetting::DefaultPhaseAware => {
            (phase == CompilePhase::Gameplay)
                .then(|| std::time::Duration::from_millis(DEFAULT_GFX_WAIT_MS))
        }
        GfxWaitSetting::Unbounded => None,
        GfxWaitSetting::Fixed(d) => Some(d),
    }
}

#[cfg(test)]
thread_local! {
    static TEST_GFX_WAIT_OVERRIDE: std::cell::Cell<Option<GfxWaitSetting>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestGfxWaitGuard(Option<GfxWaitSetting>);

#[cfg(test)]
impl TestGfxWaitGuard {
    pub(super) fn set(setting: GfxWaitSetting) -> Self {
        Self(TEST_GFX_WAIT_OVERRIDE.with(|c| c.replace(Some(setting))))
    }
}

#[cfg(test)]
impl Drop for TestGfxWaitGuard {
    fn drop(&mut self) {
        TEST_GFX_WAIT_OVERRIDE.with(|c| c.set(self.0));
    }
}

fn gfx_wait_setting() -> GfxWaitSetting {
    #[cfg(test)]
    if let Some(setting) = TEST_GFX_WAIT_OVERRIDE.with(std::cell::Cell::get) {
        return setting;
    }
    static S: OnceLock<GfxWaitSetting> = OnceLock::new();
    *S.get_or_init(|| parse_gfx_wait_setting(std::env::var("UCL_GFX_PSO_WAIT_MS").ok().as_deref()))
}

/// How long a thread's draws wait in a second for graphics pipelines still being built
/// (`UCL_GFX_PSO_WAIT_MS`, default unbounded / `None` in all phases so required draws are never
/// silently dropped; explicit `phase`/`auto` opts into 16 ms/s in `Gameplay`; explicit `N > 0`
/// applies `N ms/s` in all phases; explicit `UCL_PSO_WAIT_MS=<ms>` still applies as fallback).
pub(super) fn gfx_wait_budget() -> Option<std::time::Duration> {
    effective_gfx_wait_budget(gfx_wait_setting(), current_compile_phase())
}

/// Per-second wait budget for unbuilt compute pipelines when explicitly opted into phase-aware
/// mode (`UCL_CS_PSO_WAIT_MS=phase` or `auto`): 16 ms in `Gameplay`, unbounded in `Idle` /
/// `BulkCompile`. By default (`UCL_CS_PSO_WAIT_MS` unset), compute pipelines wait until built so
/// no compute dispatch is silently skipped.
pub(super) const DEFAULT_CS_WAIT_MS: u64 = 16;

/// Parse `UCL_CS_PSO_WAIT_MS`: unset / empty / invalid / `"0"` / `"unbounded"` / `"off"` /
/// `"false"` -> `Unbounded` (`None` in all phases, so compute dispatches wait until built rather
/// than skipping); explicit `"phase"` / `"auto"` -> `DefaultPhaseAware` (`DEFAULT_CS_WAIT_MS` in
/// `Gameplay`, unbounded in `Idle`/`BulkCompile`); explicit `<N>` (`N > 0`) -> `Fixed(N ms)` as
/// an experimental opt-in across all phases.
pub(super) fn parse_cs_wait_setting(raw: Option<&str>) -> GfxWaitSetting {
    let Some(v) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return GfxWaitSetting::Unbounded;
    };
    if v.eq_ignore_ascii_case("unbounded")
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("false")
    {
        return GfxWaitSetting::Unbounded;
    }
    if v.eq_ignore_ascii_case("phase") || v.eq_ignore_ascii_case("auto") {
        return GfxWaitSetting::DefaultPhaseAware;
    }
    match v.parse::<u64>() {
        Ok(0) => GfxWaitSetting::Unbounded,
        Ok(ms) => GfxWaitSetting::Fixed(std::time::Duration::from_millis(ms)),
        Err(_) => GfxWaitSetting::Unbounded,
    }
}

fn cs_wait_setting() -> GfxWaitSetting {
    static S: OnceLock<GfxWaitSetting> = OnceLock::new();
    *S.get_or_init(|| parse_cs_wait_setting(std::env::var("UCL_CS_PSO_WAIT_MS").ok().as_deref()))
}

pub(super) fn effective_cs_wait_budget(
    setting: GfxWaitSetting,
    phase: CompilePhase,
) -> Option<std::time::Duration> {
    match setting {
        GfxWaitSetting::DefaultPhaseAware => {
            (phase == CompilePhase::Gameplay)
                .then(|| std::time::Duration::from_millis(DEFAULT_CS_WAIT_MS))
        }
        GfxWaitSetting::Unbounded => None,
        GfxWaitSetting::Fixed(d) => Some(d),
    }
}

/// How long a bind waits for a compute pipeline still being built (`UCL_CS_PSO_WAIT_MS`, default
/// unbounded / `None` in all phases so dispatches are never silently dropped; explicit `N > 0`
/// applies `N ms` in all phases as an experimental opt-in; explicit `phase`/`auto` restores the
/// 16 ms `Gameplay`-only timeout; explicit `UCL_PSO_WAIT_MS=<ms>` still applies as fallback). When
/// a finite budget is opted in, the bind's thread never builds the pipeline itself: the build goes
/// to the workers (`resolve_within`), and past the budget the pipeline's dispatches are skipped
/// until it is built (`indirect_guard` zeroes out-of-range indirect counts).
pub(super) fn cs_wait_budget() -> Option<std::time::Duration> {
    effective_cs_wait_budget(cs_wait_setting(), current_compile_phase())
}

/// Whether a compute pipeline's dispatches may go on without it while it is built
/// (`UCL_CS_PSO_WAIT_MS`, default false): when opted in, what builds one on a title's thread
/// hands it to a thread of its own instead (`real::dispatch_chain::whole_ready`).
pub(in crate::hle::d3d12x) fn cs_goes_on() -> bool {
    cs_wait_budget().is_some()
}

/// A budget in milliseconds from the environment (unset, 0 or not a number: none).
pub(super) fn budget_of(v: Option<&str>) -> Option<std::time::Duration> {
    v.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&ms| ms > 0).map(std::time::Duration::from_millis)
}

/// `resolve_wait` for at most `budget`: the build goes to the workers (not this thread), and a
/// pipeline not built by then is `late` – it and later binds of it get the stand-in (their
/// draws and dispatches are skipped) until a worker has built it. Its build is no longer wanted
/// (`Build::unwant`), but it was used: it goes before the builds ahead of first use.
pub(super) fn resolve_within(p: &Arc<Pending>, pso: usize, budget: std::time::Duration) -> usize {
    if p.build.completed.load(Ordering::Acquire) {
        return built_or(p, pso);
    }
    let priority = if budget.is_zero() { Priority::Foreground } else { Priority::BoundSoon };
    if p.late.load(Ordering::Acquire) {
        schedule(&p.build, priority, false, None);
        // (a submit that counted itself ahead, `want`, before another wait made it late: it
        // waits no more either)
        p.build.unwant_ahead();
        let bound = built_or(p, pso);
        if !p.compute && bound == p.stand(pso) {
            let _ = note_gfx_standin_draw();
        }
        return bound;
    }
    if budget.is_zero() {
        schedule(&p.build, priority, false, None);
        // Leaky-bucket budget already exhausted: mark late and promote into `Priority::Foreground`
        // without blocking or churning `Wait::new` / `want()` / `leave()`.
        p.build.promote(Priority::Foreground);
        p.late.store(true, Ordering::Release);
        p.build.late.store(true, Ordering::Release);
        p.build.unwant_ahead();
        return finish_late_standin(p, pso, budget);
    }
    // (the title's thread is held from here until the pipeline is built or the budget is over)
    let _stall = crate::stall::span(crate::stall::StallKind::PipelineWait);
    let mut wait = Wait::new(p);
    let want = p.build.want_guard();
    // Like the unlimited path, publish demand before the worker can reach
    // driver admission. A bounded bind already has a title thread waiting.
    schedule(&p.build, priority, false, None);
    if wait.until_done(Some(budget)) {
        wait.set_outcome(if p.build.real.load(Ordering::Acquire) != 0 {
            "built"
        } else {
            "failed"
        });
        drop(want);
        drop(wait);
        return built_or(p, pso);
    }
    wait.set_outcome("timeout");
    drop(wait);
    p.late.store(true, Ordering::Release);
    p.build.late.store(true, Ordering::Release);
    drop(want);
    p.build.unwant_ahead();
    finish_late_standin(p, pso, budget)
}

#[test]
fn pipeline_published_during_timeout_cleanup_is_used_immediately() {
    for compute in [true, false] {
        let p = Arc::new(Pending {
            build: Arc::new(Build::new(Box::new(|| 0), true)),
            driver: AtomicUsize::new(0), compute, key: 0,
            manifest_recipe: AtomicU64::new(0), track_used: false,
            used: AtomicBool::new(true), late: AtomicBool::new(true),
            spared: AtomicBool::new(false), on_use: Mutex::new(None),
        });
        p.build.real.store(0x9200, Ordering::Release);
        let bound = finish_late_standin(&p, 0x9100, std::time::Duration::ZERO);
        p.build.real.store(0, Ordering::Release);
        assert_eq!(bound, 0x9200);
    }
}

fn finish_late_standin(p: &Arc<Pending>, pso: usize, budget: std::time::Duration) -> usize {
    // The worker can publish while we unwind a timeout. Use the real
    // pipeline in this bind too, before accounting a skipped draw.
    if let real @ 1.. = p.build.real.load(Ordering::Acquire) {
        return real;
    }
    if !p.compute {
        let total = note_gfx_standin_draw();
        let hash = gfx_standin_hash(p);
        let phase = current_compile_phase().as_str();
        if first_gfx_standin(hash) {
            crate::xlog_info!(
                "D3D12.X: graphics pipeline {:016x} fell back to stand-in after {} ms [phase={phase}] ({total} stand-in draws so far)",
                hash,
                budget.as_millis()
            );
        }
        return p.stand(pso);
    }
    if p.compute && p.build.record != 0 && cs_wait_budget().is_some() {
        if first_late(p.build.record) {
            crate::xlog_warn!("D3D12.X: compute pipeline of record {:016x} not built after {} ms: its dispatches are skipped until it is", p.build.record, budget.as_millis());
        }
        return p.stand(pso);
    }
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n < 16 || n.is_power_of_two() {
        crate::xlog_warn!("D3D12.X: a pipeline still being built after {} ms: its binds go on without it until it is built ({} so far)", budget.as_millis(), n + 1);
    }
    p.stand(pso)
}

/// Bounded one-time rescue wait for a compute PSO that has been skipped across many gameplay
/// frames. Promotes it to `Blocking` (pulling it out of `Backlog::spared` if needed), waits up to
/// `budget`, and leaves cleanly on timeout so the frame cannot freeze indefinitely.
pub(super) fn rescue_wait_once(p: &Arc<Pending>, budget: std::time::Duration) -> bool {
    if p.build.completed.load(Ordering::Acquire) {
        return true;
    }
    let started = std::time::Instant::now();
    let _stall = crate::stall::span(crate::stall::StallKind::PipelineWait);
    let mut wait = Wait::new(p);
    let want = p.build.want_guard();
    schedule(&p.build, Priority::Blocking, false, None);
    let needs_enqueue = p.build.queued.lock().unwrap().is_none()
        && p.build.job.try_lock().is_ok_and(|g| g.is_some());
    if needs_enqueue {
        workers::enqueue_foreground(&p.build);
        p.build.promote(Priority::Blocking);
    }
    let built = wait.until_done(Some(budget));
    wait.set_outcome(if built {
        if p.build.real.load(Ordering::Acquire) != 0 {
            "built"
        } else {
            "failed"
        }
    } else {
        "timeout"
    });
    drop(wait);
    drop(want);
    crate::xlog_info!(
        "D3D12.X: compute PSO {:016x} skipped across {} gameplay frames — one-time rescue wait {} ms (built={built})",
        gfx_standin_hash(p),
        p.build.cs_skip_frames.load(Ordering::Relaxed),
        started.elapsed().as_millis(),
    );
    built
}

/// Stable identifier for logging the first stand-in fallback of a graphics pipeline.
pub(super) fn gfx_standin_hash(p: &Pending) -> u64 {
    if p.key != 0 {
        p.key
    } else if p.build.record != 0 {
        p.build.record
    } else {
        Arc::as_ptr(&p.build) as usize as u64
    }
}

/// Stable identifier of a pending stand-in pipeline for per-pipeline skip diagnostics.
pub(in crate::hle::d3d12x) fn standin_hash(pso: usize) -> Option<u64> {
    entry(pso).map(|p| gfx_standin_hash(&p))
}

/// Whether `hash` is logging its first stand-in graphics fallback.
pub(super) fn first_gfx_standin(hash: u64) -> bool {
    static SEEN: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
    SEEN.lock().unwrap().get_or_insert_with(Default::default).insert(hash)
}

/// The first late compute pipeline of console program `record` (`resolve_within`): its line is
/// written once a program, which a title makes with several root signatures.
pub(super) fn first_late(record: u64) -> bool {
    static SEEN: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
    SEEN.lock().unwrap().get_or_insert_with(Default::default).insert(record)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ImageSkipSetting {
    /// Explicit `UCL_PSO_IMAGE_SKIP=phase` / `auto`: mark image-only compute pipelines at creation
    /// time (`image_skip() == true`) and skip them only during `Gameplay`; during `Idle` and
    /// `BulkCompile`, wait normally so once-only baked image passes never miss.
    DefaultPhaseAware,
    /// Explicit `UCL_PSO_IMAGE_SKIP=1` / `true` / `on`: skip in all phases.
    AlwaysOn,
    /// Unset / empty (default) or explicit `UCL_PSO_IMAGE_SKIP=0` / `false` / `off`: disable
    /// image-only skipping in all phases so one-shot texture writers are never skipped.
    AlwaysOff,
}

/// Parse `UCL_PSO_IMAGE_SKIP`: unset / empty / `"0"` / `"false"` / `"off"` -> disabled in all
/// phases (`AlwaysOff`); `"phase"` / `"auto"` -> phase-aware (`Gameplay` only);
/// `"1"` / `"true"` / `"on"` -> all phases (`AlwaysOn`).
pub(super) fn parse_image_skip_setting(raw: Option<&str>) -> ImageSkipSetting {
    let Some(v) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return ImageSkipSetting::AlwaysOff;
    };
    if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") {
        ImageSkipSetting::AlwaysOn
    } else if v.eq_ignore_ascii_case("phase") || v.eq_ignore_ascii_case("auto") {
        ImageSkipSetting::DefaultPhaseAware
    } else {
        ImageSkipSetting::AlwaysOff
    }
}

pub(super) fn effective_image_skip(setting: ImageSkipSetting, phase: CompilePhase) -> bool {
    match setting {
        ImageSkipSetting::DefaultPhaseAware => phase == CompilePhase::Gameplay,
        ImageSkipSetting::AlwaysOn => true,
        ImageSkipSetting::AlwaysOff => false,
    }
}

#[cfg(test)]
thread_local! {
    static TEST_IMAGE_SKIP_OVERRIDE: std::cell::Cell<Option<ImageSkipSetting>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestImageSkipGuard(Option<ImageSkipSetting>);

#[cfg(test)]
impl TestImageSkipGuard {
    pub(super) fn set(setting: ImageSkipSetting) -> Self {
        Self(TEST_IMAGE_SKIP_OVERRIDE.with(|c| c.replace(Some(setting))))
    }
}

#[cfg(test)]
impl Drop for TestImageSkipGuard {
    fn drop(&mut self) {
        TEST_IMAGE_SKIP_OVERRIDE.with(|c| c.set(self.0));
    }
}

fn image_skip_setting() -> ImageSkipSetting {
    #[cfg(test)]
    if let Some(setting) = TEST_IMAGE_SKIP_OVERRIDE.with(std::cell::Cell::get) {
        return setting;
    }
    static S: OnceLock<ImageSkipSetting> = OnceLock::new();
    *S.get_or_init(|| parse_image_skip_setting(std::env::var("UCL_PSO_IMAGE_SKIP").ok().as_deref()))
}

/// Creation-time check for `UCL_PSO_IMAGE_SKIP`: defaults to `false` (`AlwaysOff`) so one-shot
/// image-only compute writers are never skipped unless explicitly opted in via
/// `UCL_PSO_IMAGE_SKIP=1|true|on|phase|auto`.
pub fn image_skip() -> bool {
    image_skip_setting() != ImageSkipSetting::AlwaysOff
}

/// Bind/resolve-time check: whether a tagged `p.spared` pipeline skips in the current phase.
pub(super) fn image_skip_active_now() -> bool {
    effective_image_skip(image_skip_setting(), current_compile_phase())
}

// One shared deadline per Present. A second pending pipeline does not restart the window.
fn producer_wait_budget(normal: std::time::Duration) -> std::time::Duration {
    use std::time::Instant;
    static MS: OnceLock<u64> = OnceLock::new();
    static WINDOW: Mutex<Option<(u64, Instant)>> = Mutex::new(None);
    let ms = *MS.get_or_init(|| std::env::var("UCL_INDIRECT_PRODUCER_WAIT_MS")
        .ok().and_then(|v| v.trim().parse().ok()).unwrap_or(48));
    if ms <= DEFAULT_CS_WAIT_MS {
        return normal;
    }
    let mut window = WINDOW.lock().unwrap();
    let left = image_window_left(&mut window, super::super::present::presents(), Instant::now(), ms);
    normal.max(left)
}

#[test]
fn producer_scope_is_nested_and_the_extra_window_expires() {
    use std::time::{Duration, Instant};
    assert!(!deferred_stats::producer_candidate());
    {
        let mut submit = at_submit();
        submit.indirect_follows(true);
        {
            let _nested = at_submit();
            assert!(!deferred_stats::producer_candidate());
        }
        assert!(deferred_stats::producer_candidate());
    }
    assert!(!deferred_stats::producer_candidate());
    let mut window = None;
    let t = Instant::now();
    let ms = Duration::from_millis;
    assert_eq!(image_window_left(&mut window, 4, t, 48), ms(48));
    assert_eq!(image_window_left(&mut window, 4, t + ms(38), 48).max(ms(16)), ms(16));
    assert_eq!(image_window_left(&mut window, 5, t + ms(39), 48), ms(48));
}

fn image_window_left(
    state: &mut Option<(u64, std::time::Instant)>,
    frame: u64,
    now: std::time::Instant,
    limit_ms: u64,
) -> std::time::Duration {
    let limit = std::time::Duration::from_millis(limit_ms.min(100));
    if limit.is_zero() {
        return limit;
    }
    if let Some((previous, start)) = *state {
        if previous == frame {
            return limit.saturating_sub(now.saturating_duration_since(start));
        }
    }
    *state = Some((frame, now));
    limit
}

#[cfg(test)]
#[test]
fn image_wait_is_shared_disabled_by_default_and_capped() {
    use std::time::{Duration, Instant};
    let t = Instant::now();
    let ms = Duration::from_millis;
    let mut state = None;
    assert_eq!(image_window_left(&mut state, 1, t, 0), ms(0));
    assert_eq!(state, None);
    assert_eq!(image_window_left(&mut state, 1, t, 50), ms(50));
    assert_eq!(image_window_left(&mut state, 1, t + ms(35), 50), ms(15));
    assert_eq!(image_window_left(&mut state, 1, t + ms(60), 50), ms(0));
    assert_eq!(image_window_left(&mut state, 2, t + ms(61), 500), ms(100));
}

// Opt-in: give first-use image writes a chance to initialize persistent resources.
// Explicit wait and image-skip overrides retain their original semantics.
fn first_image_wait(p: &Pending) -> std::time::Duration {
    use std::time::{Duration, Instant};
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static WINDOW: Mutex<Option<(u64, Instant)>> = Mutex::new(None);
    let ms = *MS.get_or_init(|| {
        std::env::var("UCL_IMAGE_FIRST_WAIT_MS").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0)
    });
    if ms == 0 || !p.compute || p.late.load(Ordering::Acquire)
        || wait_budget().is_some() || cs_wait_setting() != GfxWaitSetting::DefaultPhaseAware
        || image_skip_setting() != ImageSkipSetting::DefaultPhaseAware
    {
        return Duration::ZERO;
    }
    let mut window = WINDOW.lock().unwrap();
    image_window_left(&mut window, super::super::present::presents(), Instant::now(), ms)
}

/// Whether `record` is being logged as a skipped image-only compute program for the first time.
pub(super) fn first_spared_record(record: u64) -> bool {
    static SEEN: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
    record != 0 && SEEN.lock().unwrap().get_or_insert_with(Default::default).insert(record)
}

/// Log every unique skipped image-only compute record hash once, plus power-of-two total skips.
pub(super) fn should_log_spared_skip(first_record: bool, total: usize) -> bool {
    first_record || total.is_power_of_two()
}

/// The compute pipeline behind stand-in `standin` writes nothing but images: binds go on
/// without it while it is built (`resolve_spared`). Told before the title has the stand-in.
pub fn image_only(standin: usize) {
    if let Some(p) = entry(standin) {
        p.spared.store(true, Ordering::Release);
    }
}

/// `resolve_wait` for a pipeline binds do not wait for (`image_only`): the real one once built,
/// else the stand-in, with the build sent to the workers. Nobody waits, so the build is not
/// `wanted`: a big one takes its turn among the driver's compiles and waits for free commit.
fn resolve_spared(p: &Arc<Pending>, pso: usize) -> usize {
    match p.build.real.load(Ordering::Acquire) {
        0 => {
            p.build.unwant_ahead();
            // SeqCst Dekker handoff with preload pause (`workers::try_pause_preload_with`):
            // publish `used = true` before claiming `sent` so a pausing preload worker cannot
            // clear `sent` after we observed `true` without seeing `used = true` and building it.
            p.build.used.store(true, Ordering::SeqCst);
            if !p.build.sent.swap(true, Ordering::SeqCst) {
                send_spared(&p.build, preload_backlog());
            }
            p.build.spared.store(true, Ordering::Release);
            p.build.late.store(true, Ordering::Release);
            if !p.build.completed.load(Ordering::Acquire) {
                let skips = note_image_skip();
                if !p.late.swap(true, Ordering::AcqRel) {
                    static N: AtomicUsize = AtomicUsize::new(0);
                    let total = N.fetch_add(1, Ordering::Relaxed) + 1;
                    let record = p.build.record;
                    let first_record = first_spared_record(record);
                    if should_log_spared_skip(first_record, total) {
                        crate::xlog_info!(
                            "D3D12.X: image-only compute pipeline record {:016x} still being built: its dispatches are left out until it is ({total} pipelines, {skips} skips so far)",
                            record
                        );
                    }
                }
            }
            // A worker can finish between the initial load and send_spared.
            built_or(p, pso)
        }
        r => r,
    }
}

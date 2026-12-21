//! Evicting exactly one generation, and the coordinator that has evicted pipelines built again.
use super::*;

#[allow(dead_code)]
#[derive(Clone)]
pub(super) struct RestorationRetry { pub(super) token: EvictedBuildToken }

#[allow(dead_code)]
/// Private and unwired: composes exact eviction identity with one queue job and its strong result.
pub(super) struct RestorationCoordinator<const E: usize, const R: usize> {
    pub(super) evicted: EvictedBuildLedger<E>,
    pub(super) receipts: Arc<RehydrateReceiptRegistry<R>>,
    pub(super) admission: Mutex<()>,
    pub(super) attempts: Mutex<Vec<Arc<RestorationAttempt>>>,
    pressure_stats: Option<Arc<PipelinePressureCounters>>,
    #[cfg(test)]
    pub(super) captured: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>,
    #[cfg(test)]
    pub(super) before_rebuild: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>,
    #[cfg(test)]
    pub(super) before_classified_request: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>,
}

/// An exact ledger record installed on its build before native detachment can begin. Dropping an
/// uncommitted preparation clears only that record and poisons its ledger slot; committing leaves
/// both visible for a later restoration request.
#[allow(dead_code)]
pub(super) struct InstalledEviction<'a, const E: usize, const R: usize> {
    coordinator: &'a RestorationCoordinator<E, R>,
    build: Arc<Build>,
    token: Option<EvictedBuildToken>,
    first_never_used: bool,
}

#[allow(dead_code)]
impl<const E: usize, const R: usize> InstalledEviction<'_, E, R> {
    pub(super) fn token(&self) -> &EvictedBuildToken {
        self.token.as_ref().expect("committed eviction preparation")
    }

    /// Consume only after exact generation revalidation and native detachment have succeeded.
    pub(super) fn commit(mut self) -> EvictedBuildToken {
        self.token.take().expect("committed eviction preparation")
    }

    fn cleanup(&mut self) {
        let Some(token) = self.token.take() else { return };
        let _ = self.build.clear_eviction_token(&token);
        let _ = self.coordinator.evicted.finish(&token, EvictedBuildState::Poisoned);
        let _ = self.coordinator.evicted.retire(&token);
    }
}

impl<const E: usize, const R: usize> Drop for InstalledEviction<'_, E, R> {
    fn drop(&mut self) {
        self.cleanup();
    }
}

pub(super) struct ExactEvictionSnapshot {
    pub(super) generation: NativeGeneration,
    pub(super) last_use_frame: u64,
    pub(super) completed_frame: u64,
    pub(super) last_use_secs: u64,
    pub(super) completed_secs: u64,
}

fn exact_eviction_snapshot(build: &Build, max_unpinned_refs: Option<usize>) -> Result<(ExactEvictionSnapshot, bool), EvictionPreflight> {
    if !build.is_evictable() {
        return Err(EvictionPreflight::Changed);
    }
    if !build.completed.load(Ordering::Acquire) {
        return Err(EvictionPreflight::Busy);
    }
    let done = build.done.lock().unwrap();
    if !*done {
        return Err(EvictionPreflight::Busy);
    }
    if build.owners.load(Ordering::Acquire) == 0 || build.orphan.load(Ordering::Acquire) {
        return Err(EvictionPreflight::Released);
    }
    let Some(recipe) = build.recipe.as_ref() else { return Err(EvictionPreflight::Changed) };
    let rebuild = recipe.0.rebuild.lock().unwrap();
    if rebuild.active || rebuild.waiters != 0 {
        return Err(EvictionPreflight::Busy);
    }
    let raw = build.real.load(Ordering::Acquire);
    if raw == 0 {
        return Err(EvictionPreflight::Changed);
    }
    let (generation, residency) = recipe.pin_with_residency(raw);
    let Some(generation) = generation.filter(|_| residency == Residency::Resident) else {
        return Err(EvictionPreflight::Changed);
    };
    // `slot.resident` + `generation` (+ `self.first` during revalidation) hold `max_refs`; more
    // means a recorded or in-flight command list currently pins this native generation.
    if let Some(max_refs) = max_unpinned_refs {
        if Arc::strong_count(&generation.generation) > max_refs {
            return Err(EvictionPreflight::Busy);
        }
    }
    let last_use_frame = build.last_use_frame.load(Ordering::Relaxed);
    let completed_frame = build.completed_frame.load(Ordering::Relaxed);
    let last_use_secs = build.last_use_secs.load(Ordering::Relaxed);
    let completed_secs = build.completed_secs.load(Ordering::Relaxed);
    let never_used = !build.used.load(Ordering::Acquire);
    drop(rebuild);
    drop(done);
    Ok((
        ExactEvictionSnapshot { generation, last_use_frame, completed_frame, last_use_secs, completed_secs },
        never_used,
    ))
}

fn exact_eviction_snapshot_is_old_enough(
    snapshot: &ExactEvictionSnapshot,
    never_used: bool,
    frame: u64,
    now_secs: u64,
    limits: EvictionSelectionLimits,
    clock: EvictionClockPolicy,
) -> bool {
    candidate_is_old_enough(
        frame,
        now_secs,
        snapshot.last_use_frame,
        snapshot.completed_frame,
        snapshot.last_use_secs,
        snapshot.completed_secs,
        never_used,
        limits,
        clock,
    )
}

pub(super) struct PreparedExactEviction<'a, const E: usize, const R: usize> {
    // Fields drop in declaration order: clean the transient token while admission is still held.
    pub(super) installed: InstalledEviction<'a, E, R>,
    pub(super) _admission: std::sync::MutexGuard<'a, ()>,
    pub(super) first: ExactEvictionSnapshot,
    pub(super) frame: u64,
    pub(super) now_secs: u64,
    pub(super) limits: EvictionSelectionLimits,
    pub(super) clock: EvictionClockPolicy,
}

#[allow(dead_code)]
pub(super) struct DetachedExactEviction {
    raw: Option<usize>,
    pins: Option<[NativeGeneration; 2]>,
    token: EvictedBuildToken,
}

#[allow(dead_code)]
impl DetachedExactEviction {
    pub(super) fn token(&self) -> &EvictedBuildToken { &self.token }

    /// Native destruction may re-enter pipeline bookkeeping. The transaction returns every owner
    /// so its caller can retire them only after releasing policy, admission, and state locks.
    pub(super) fn retire(mut self) { self.release_owners(); }

    pub(super) fn retire_pressure(mut self, counters: Arc<PipelinePressureCounters>) {
        counters.publications_detached.fetch_add(1, Ordering::Relaxed);
        if let Some(pins) = self.pins.as_ref() {
            pins[0].generation.pressure_release.arm(counters.clone());
        }
        self.release_owners();
        counters.policy_owner_retirements.fetch_add(1, Ordering::Relaxed);
    }

    fn release_owners(&mut self) {
        drop(self.pins.take());
        if let Some(raw) = self.raw.take() { release(raw) }
    }
}

impl Drop for DetachedExactEviction {
    fn drop(&mut self) { self.release_owners(); }
}

#[allow(dead_code)]
pub(super) enum ExactDetachAttempt {
    Aborted(EvictionPreflight, EvictionCandidate),
    Detached(DetachedExactEviction),
}

fn prepare_exact_eviction_on<'a, const E: usize, const R: usize>(
    build: &Arc<Build>,
    frame: u64,
    now_secs: u64,
    limits: EvictionSelectionLimits,
    clock: EvictionClockPolicy,
    coordinator: &'a RestorationCoordinator<E, R>,
) -> Result<PreparedExactEviction<'a, E, R>, EvictionPreflight> {
    if !build.is_evictable() {
        return Err(EvictionPreflight::Changed);
    }
    let admission = coordinator.admission.lock().unwrap();
    if build.eviction_token().is_some() {
        return Err(EvictionPreflight::Busy);
    }
    let (first, first_never_used) = exact_eviction_snapshot(build, clock.skip_pinned.then_some(2))?;
    if !exact_eviction_snapshot_is_old_enough(&first, first_never_used, frame, now_secs, limits, clock) {
        return Err(EvictionPreflight::Recent);
    }
    let Some(reservation) = coordinator.reserve_eviction(build, first.generation.ledger_identity()) else {
        return Err(EvictionPreflight::LedgerFull);
    };
    let Some(token) = reservation.arm_detach() else { return Err(EvictionPreflight::Changed) };
    if !build.install_eviction_token(&token) {
        let _ = coordinator.evicted.finish(&token, EvictedBuildState::Poisoned);
        let _ = coordinator.evicted.retire(&token);
        return Err(EvictionPreflight::Busy);
    }
    let installed = InstalledEviction {
        coordinator,
        build: build.clone(),
        token: Some(token),
        first_never_used,
    };
    Ok(PreparedExactEviction { installed, _admission: admission, first, frame, now_secs, limits, clock })
}

impl<const E: usize, const R: usize> PreparedExactEviction<'_, E, R> {
    fn abort_after_revalidation(self) -> EvictionPreflight {
        let result = match exact_eviction_snapshot(&self.installed.build, self.clock.skip_pinned.then_some(3)) {
            Ok((second, _)) if !self.first.generation.same(&second.generation) => EvictionPreflight::Changed,
            Ok((second, second_never_used))
                if self.first.last_use_frame != second.last_use_frame
                    || self.first.completed_frame != second.completed_frame
                    || self.installed.first_never_used != second_never_used
                    || !exact_eviction_snapshot_is_old_enough(
                        &second, second_never_used, self.frame, self.now_secs, self.limits, self.clock,
                    ) =>
            {
                EvictionPreflight::Recent
            }
            Ok(_) => EvictionPreflight::Prepared,
            Err(result) => result,
        };
        drop(self);
        result
    }

    #[allow(dead_code)]
    pub(super) fn commit_exact(self, after_final_timestamp: impl FnOnce()) -> Result<DetachedExactEviction, EvictionPreflight> {
        let build = self.installed.build.clone();
        let timestamp_claim = build.claim_eviction_timestamps();
        let done = build.done.lock().unwrap();
        if !build.is_evictable() { return Err(EvictionPreflight::Changed) }
        if !*done { return Err(EvictionPreflight::Busy) }
        if build.owners.load(Ordering::Acquire) == 0 || build.orphan.load(Ordering::Acquire) {
            return Err(EvictionPreflight::Released);
        }
        let Some(recipe) = build.recipe.as_ref() else { return Err(EvictionPreflight::Changed) };
        let rebuild = recipe.0.rebuild.lock().unwrap();
        if rebuild.active || rebuild.waiters != 0 { return Err(EvictionPreflight::Busy) }
        let raw = build.real.load(Ordering::Acquire);
        let mut slot = recipe.0.generation.lock().unwrap();
        if slot.residency != Residency::Resident || raw != self.first.generation.raw()
            || slot.resident.as_ref().is_none_or(|generation| {
                !Arc::ptr_eq(generation, &self.first.generation.generation)
            }) {
            return Err(EvictionPreflight::Changed);
        }
        if self.clock.skip_pinned
            && slot.resident.as_ref().is_some_and(|g| Arc::strong_count(g) > 2)
        {
            return Err(EvictionPreflight::Busy);
        }
        let last_use_frame = build.last_use_frame.load(Ordering::Relaxed);
        let completed_frame = build.completed_frame.load(Ordering::Relaxed);
        let last_use_secs = build.last_use_secs.load(Ordering::Relaxed);
        let completed_secs = build.completed_secs.load(Ordering::Relaxed);
        let never_used = !build.used.load(Ordering::Acquire);
        let second = ExactEvictionSnapshot {
            generation: self.first.generation.clone(),
            last_use_frame,
            completed_frame,
            last_use_secs,
            completed_secs,
        };
        if self.first.last_use_frame != last_use_frame
            || self.first.completed_frame != completed_frame
            || self.installed.first_never_used != never_used
            || !exact_eviction_snapshot_is_old_enough(
                &second, never_used, self.frame, self.now_secs, self.limits, self.clock,
            )
        {
            return Err(EvictionPreflight::Recent);
        }
        after_final_timestamp();
        let Some(detached) = slot.detach(raw) else { return Err(EvictionPreflight::Changed) };
        recipe.0.resident_generation.store(0, Ordering::Release);
        build.evicted_at_secs.store(self.now_secs, Ordering::Relaxed);
        let old_raw = build.real.swap(0, Ordering::AcqRel);
        debug_assert_eq!(old_raw, raw);
        let token = self.installed.commit();
        let first = self.first.generation;
        let admission = self._admission;
        drop(slot); drop(rebuild); drop(done); drop(timestamp_claim); drop(admission);
        Ok(DetachedExactEviction {
            raw: Some(old_raw),
            pins: Some([first, NativeGeneration { generation: detached, recipe: Arc::downgrade(&recipe.0) }]),
            token,
        })
    }
}

#[allow(dead_code)]
pub(super) fn detach_exact_eviction_on<const E: usize, const R: usize>(
    selected: SelectedEvictionCandidate, frame: u64, limits: EvictionSelectionLimits,
    coordinator: &RestorationCoordinator<E, R>, after_install: impl FnOnce(),
    after_final_timestamp: impl FnOnce(),
) -> ExactDetachAttempt {
    detach_exact_eviction_with_clock_on(
        selected, frame, pressure_clock_secs(), limits, EvictionClockPolicy::default(),
        coordinator, after_install, after_final_timestamp,
    )
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(super) fn detach_exact_eviction_with_clock_on<const E: usize, const R: usize>(
    selected: SelectedEvictionCandidate,
    frame: u64,
    now_secs: u64,
    limits: EvictionSelectionLimits,
    clock: EvictionClockPolicy,
    coordinator: &RestorationCoordinator<E, R>,
    after_install: impl FnOnce(),
    after_final_timestamp: impl FnOnce(),
) -> ExactDetachAttempt {
    let prepared = match prepare_exact_eviction_on(
        &selected.candidate.build, frame, now_secs, limits, clock, coordinator,
    ) {
        Ok(prepared) => prepared,
        Err(result) => return ExactDetachAttempt::Aborted(result, selected.candidate),
    };
    after_install();
    match prepared.commit_exact(after_final_timestamp) {
        Ok(detached) => {
            drop(selected.candidate);
            ExactDetachAttempt::Detached(detached)
        }
        Err(result) => ExactDetachAttempt::Aborted(result, selected.candidate),
    }
}

/// Exercise the exact production transaction through publication and revalidation, then always
/// abort it. The admission lock prevents a restoration request from observing the transient
/// `Evicted` record while the native pipeline remains resident.
pub(super) fn preflight_exact_eviction_on<const E: usize, const R: usize>(
    selected: &SelectedEvictionCandidate,
    frame: u64,
    limits: EvictionSelectionLimits,
    coordinator: &RestorationCoordinator<E, R>,
    after_install: impl FnOnce(),
) -> EvictionPreflight {
    preflight_exact_eviction_with_clock_on(
        selected, frame, pressure_clock_secs(), limits, EvictionClockPolicy::default(),
        coordinator, after_install,
    )
}

pub(super) fn preflight_exact_eviction_with_clock_on<const E: usize, const R: usize>(
    selected: &SelectedEvictionCandidate,
    frame: u64,
    now_secs: u64,
    limits: EvictionSelectionLimits,
    clock: EvictionClockPolicy,
    coordinator: &RestorationCoordinator<E, R>,
    after_install: impl FnOnce(),
) -> EvictionPreflight {
    let build = &selected.candidate.build;
    let prepared = match prepare_exact_eviction_on(build, frame, now_secs, limits, clock, coordinator) {
        Ok(prepared) => prepared,
        Err(result) => return result,
    };
    after_install();
    prepared.abort_after_revalidation()
}

// An evicted Build's timeline describes its original compilation. Record each
// restoration separately and keep the waiter boundaries local to each ticket.
fn measure_restore() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_MEASURE_PSO_RESTORE").is_ok_and(|s| s.trim() == "1"))
}

#[derive(Default)]
struct RestoreTimeline {
    submit: AtomicU64,
    start: AtomicU64,
    rebuild_start: AtomicU64,
    rebuild_end: AtomicU64,
    exit: AtomicU64,
}

struct RestoreExit<'a>(&'a AtomicU64);
impl Drop for RestoreExit<'_> {
    fn drop(&mut self) {
        self.0.store(timeline_now_us(), Ordering::Release);
    }
}

impl RestoreTimeline {
    fn fields(&self, wait: u64, returned: u64) -> String {
        let load = |t: &AtomicU64| t.load(Ordering::Acquire);
        let start = load(&self.start);
        let exit = load(&self.exit);
        // Saturation is intentional for late joiners. An absent boundary is
        // never a measured zero, even when max(wait, exit) would hide it.
        let us = |a: u64, b: u64| {
            if a == 0 || b == 0 { "-".to_owned() } else { b.saturating_sub(a).to_string() }
        };
        let wake = if wait == 0 || exit == 0 { 0 } else { wait.max(exit) };
        format!(
            "submit_to_start_us={} wait_to_start_us={} rebuild_us={} wake_us={} wait_us={}",
            us(load(&self.submit), start), us(wait, start),
            us(load(&self.rebuild_start), load(&self.rebuild_end)),
            us(wake, returned), us(wait, returned),
        )
    }
}

pub(super) struct RestorationAttempt {
    timing: RestoreTimeline,
    pub(super) token: RehydrateAttemptToken,
    pub(super) job: Mutex<Option<JobHandle>>,
    promoted_ticket: Mutex<Option<RequiredBuildTicket>>,
    worker_exited: AtomicBool,
    submitted: Condvar,
    /// True once this attempt was admitted pre-cutoff as required/foreground work (either
    /// initially created as `Foreground` holding an `Exec` admission ticket, or promoted
    /// pre-cutoff from `Background` holding a `Promoted` ticket). Never flips `false -> true`
    /// after `WARM_CUTOFF`.
    required: AtomicBool,
    foreground: AtomicBool,
    waiters: AtomicUsize,
    outcome: Mutex<Option<RestorationOutcome>>,
    pressure_stats: Option<Arc<PipelinePressureCounters>>,
    pressure_reported: AtomicBool,
}

struct RestorationWaiterGuard(Arc<RestorationAttempt>);

impl Drop for RestorationWaiterGuard {
    fn drop(&mut self) {
        self.0.waiters.fetch_sub(1, Ordering::AcqRel);
    }
}

#[allow(dead_code)]
enum RestorationOutcome {
    Failed(RehydrateCompletion),
    Succeeded(NativeGeneration),
}

impl RestorationAttempt {
    pub(super) fn is_required(&self) -> bool {
        self.required.load(Ordering::Acquire)
    }

    pub(super) fn is_foreground(&self) -> bool {
        self.foreground.load(Ordering::Acquire)
    }

    pub(super) fn is_blocked(&self) -> bool {
        self.waiters.load(Ordering::Acquire) > 0
    }

    fn enter_waiter(self: &Arc<Self>) -> RestorationWaiterGuard {
        self.waiters.fetch_add(1, Ordering::AcqRel);
        RestorationWaiterGuard(self.clone())
    }

    #[cfg(test)]
    pub(super) fn test_foreground_blocked(token: RehydrateAttemptToken) -> Arc<Self> {
        Arc::new(Self {
            token,
            job: Mutex::new(None),
            promoted_ticket: Mutex::new(None),
            timing: RestoreTimeline::default(),
            worker_exited: AtomicBool::new(false),
            submitted: Condvar::new(),
            required: AtomicBool::new(true),
            foreground: AtomicBool::new(true),
            waiters: AtomicUsize::new(1),
            outcome: Mutex::new(None),
            pressure_stats: None,
            pressure_reported: AtomicBool::new(false),
        })
    }
    fn report_terminal(&self, succeeded: bool) {
        if self.pressure_reported.compare_exchange(
            false, true, Ordering::AcqRel, Ordering::Acquire,
        ).is_err() {
            return;
        }
        if let Some(stats) = &self.pressure_stats {
            let counter = if succeeded {
                &stats.restoration_succeeded
            } else {
                &stats.restoration_failed
            };
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn clear_promoted_ticket(&self) {
        let dropped = self
            .promoted_ticket
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        drop(dropped);
    }

    fn mark_worker_exited_and_clear_promoted(&self) {
        let dropped = {
            let mut slot = self
                .promoted_ticket
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.worker_exited.store(true, Ordering::Release);
            slot.take()
        };
        drop(dropped);
    }

    fn install_promoted_ticket(&self, ticket: RequiredBuildTicket) {
        let outcome = self.outcome.lock().unwrap();
        if outcome.is_none() {
            let mut slot = self
                .promoted_ticket
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !self.worker_exited.load(Ordering::Acquire) && slot.is_none() {
                *slot = Some(ticket);
            }
        }
    }

    /// Promote a queued/running background attempt into foreground/required work. Uses Dekker
    /// ordering (`acquire_promoted_ticket` `SeqCst` +1 BEFORE `is_warm_cutoff()` `SeqCst`) so
    /// post-cutoff calls drop the ticket and refuse promotion with queue, flags, and counters
    /// unchanged.
    pub(super) fn promote_foreground_job(&self, job: &JobHandle) -> bool {
        if self.is_required() {
            let _ = job.promote(Priority::Foreground);
            return true;
        }
        let ticket = acquire_promoted_ticket();
        if is_warm_cutoff() {
            drop(ticket);
            return false;
        }
        let promoted = job.promote(Priority::Foreground);
        if promoted || job.status() == JobStatus::Running {
            self.install_promoted_ticket(ticket);
        } else {
            drop(ticket);
        }
        self.required.store(true, Ordering::Release);
        self.foreground.store(true, Ordering::Release);
        true
    }

    /// Promote an existing restoration attempt (already published or still submitting) to
    /// foreground/required work. Allows joining already-required attempts after cutoff without
    /// duplicating tickets; refuses post-cutoff promotion of speculative background attempts
    /// while leaving queue, receipts, flags, and counters unchanged.
    fn try_promote_foreground<const R: usize>(
        &self,
        receipts: &RehydrateReceiptRegistry<R>,
    ) -> bool {
        if self.is_required() {
            self.foreground.store(true, Ordering::Release);
            super::super::real::notify_compile_gate_priority();
            let job_guard = self.job.lock().unwrap();
            if let Some(job) = job_guard.as_ref() {
                let _ = job.promote(Priority::Foreground);
            }
            return true;
        }
        let job_guard = self.job.lock().unwrap();
        if self.is_required() {
            self.foreground.store(true, Ordering::Release);
            if let Some(job) = job_guard.as_ref() {
                let _ = job.promote(Priority::Foreground);
            }
            drop(job_guard);
            super::super::real::notify_compile_gate_priority();
            return true;
        }
        if let Some(job) = job_guard.as_ref() {
            if !self.promote_foreground_job(job) {
                return false;
            }
        } else {
            let ticket = acquire_promoted_ticket();
            if is_warm_cutoff() {
                drop(ticket);
                return false;
            }
            self.install_promoted_ticket(ticket);
            self.required.store(true, Ordering::Release);
            self.foreground.store(true, Ordering::Release);
        }
        drop(job_guard);
        super::super::real::notify_compile_gate_priority();
        let _ = receipts.promote(&self.token);
        true
    }

    fn finish(&self, outcome: RestorationOutcome) {
        let succeeded = matches!(outcome, RestorationOutcome::Succeeded(_));
        let mut current = self.outcome.lock().unwrap();
        if current.is_some() {
            return;
        }
        *current = Some(outcome);
        let dropped_ticket = self
            .promoted_ticket
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        drop(current);
        drop(dropped_ticket);
        self.report_terminal(succeeded);
    }
}

#[derive(Clone)]
#[allow(dead_code)]
pub(super) struct RestorationTicket<const R: usize> {
    receipts: Arc<RehydrateReceiptRegistry<R>>,
    attempt: Arc<RestorationAttempt>,
}

#[allow(dead_code)]
pub(super) enum RestorationQueue<'a, const E: usize, const R: usize> {
    Queued(RestorationQueued<'a, E, R>),
    Existing,
    Promoted,
}

#[allow(dead_code)]
pub(super) struct RestorationQueued<'a, const E: usize, const R: usize> {
    coordinator: &'a RestorationCoordinator<E, R>,
    receipt: RehydrateQueuedReceipt<'a, R>,
}

#[allow(dead_code)]
impl<const E: usize, const R: usize> RestorationCoordinator<E, R> {
    pub(super) fn new(generation: u64) -> Option<Self> {
        Self::new_with_pressure_stats(generation, None)
    }

    pub(super) fn new_with_pressure_stats(
        generation: u64, pressure_stats: Option<Arc<PipelinePressureCounters>>,
    ) -> Option<Self> {
        Some(Self {
            evicted: EvictedBuildLedger::new(generation)?,
            receipts: Arc::new(RehydrateReceiptRegistry::new()?),
            admission: Mutex::new(()),
            attempts: Mutex::new(Vec::new()),
            pressure_stats,
            #[cfg(test)]
            captured: Arc::new(Mutex::new(None)),
            #[cfg(test)]
            before_rebuild: Arc::new(Mutex::new(None)),
            #[cfg(test)]
            before_classified_request: Arc::new(Mutex::new(None)),
        })
    }

    pub(super) fn reserve_eviction<'a>(
        &'a self, build: &Arc<Build>, native: LedgerNativeGeneration,
    ) -> Option<EvictedBuildReservation<'a, E>> {
        self.evicted.reserve(build, native)
    }

    /// Arm the exact ledger record, then publish it on the build. A future eviction path must
    /// perform its state-chain revalidation and detach only while holding the returned guard.
    pub(super) fn install_eviction<'a>(
        &'a self, build: &Arc<Build>, native: LedgerNativeGeneration,
    ) -> Option<InstalledEviction<'a, E, R>> {
        let token = self.reserve_eviction(build, native)?.arm_detach()?;
        if !build.install_eviction_token(&token) {
            let _ = self.evicted.finish(&token, EvictedBuildState::Poisoned);
            let _ = self.evicted.retire(&token);
            return None;
        }
        Some(InstalledEviction {
            coordinator: self,
            build: build.clone(),
            token: Some(token),
            first_never_used: !build.used.load(Ordering::Acquire),
        })
    }

    pub(super) fn refuse_rehydrate(&self, evicted: &EvictedBuildToken) -> bool {
        let _admission = self.admission.lock().unwrap();
        match self.receipts.reserve_unique(evicted, true) {
            Ok(Some(reservation)) => reservation.refused().is_some(),
            Ok(None) | Err(_) => false,
        }
    }

    pub(super) fn queue_rehydrate(
        &self, evicted: &EvictedBuildToken, priority: RehydratePriority, background_ready: bool,
    ) -> Option<RestorationQueue<'_, E, R>> {
        let _admission = self.admission.lock().unwrap();
        let allow_new = priority == RehydratePriority::Foreground || background_ready;
        let reservation = match self.receipts.reserve_unique(evicted, allow_new) {
            Err(record) => {
                if !record.state.terminal() && priority == RehydratePriority::Foreground
                    && record.priority != RehydratePriority::Foreground {
                    return self.receipts.promote(&record.token).then_some(RestorationQueue::Promoted);
                }
                return Some(RestorationQueue::Existing);
            }
            Ok(Some(reservation)) => reservation,
            Ok(None) => return None,
        };
        let (_, receipt) = reservation.accepted(priority)?;
        if !self.evicted.rehydrate_queued(evicted) {
            drop(receipt);
            return None;
        }
        Some(RestorationQueue::Queued(RestorationQueued { coordinator: self, receipt }))
    }

    /// Snapshot receipt state first, then mutate the exact eviction record, then retire the
    /// receipt. No two policy locks overlap, and a stale token can never touch a reused slot.
    pub(super) fn reconcile(&self, limit: usize) -> usize {
        let attempts = self.attempts.lock().unwrap().clone();
        for attempt in &attempts {
            if attempt.outcome.lock().unwrap().is_some() { continue }
            let status = attempt.job.lock().unwrap().as_ref().map(JobHandle::status);
            let completion = match status {
                Some(JobStatus::Cancelled) => Some(RehydrateCompletion::Cancelled),
                Some(JobStatus::Panicked) => Some(RehydrateCompletion::Panicked),
                _ => None,
            };
            if let Some(completion) = completion {
                attempt.clear_promoted_ticket();
                if self.receipts.publish(&attempt.token, completion) {
                    attempt.report_terminal(false);
                }
            }
        }
        let records = self.receipts.records(limit);
        let mut reconciled = 0;
        for record in records.into_iter().filter(|record| record.state.terminal()) {
            if let Some(attempt) = attempts.iter().find(|attempt| attempt.token.exact(&record.token)) {
                attempt.report_terminal(matches!(record.state, RehydrateCompletion::Succeeded { .. }));
            }
            let token = &record.token.evicted;
            let ok = match record.state {
                RehydrateCompletion::Refused => self.evicted.rehydrate_retry(token)
                    || self.evicted.state(token) == Some(EvictedBuildState::Evicted),
                RehydrateCompletion::Cancelled | RehydrateCompletion::Panicked | RehydrateCompletion::BuildFailed => {
                    self.evicted.rehydrate_retry(token) || self.evicted.state(token) == Some(EvictedBuildState::Evicted)
                }
                RehydrateCompletion::Released => self.evicted.finish(token, EvictedBuildState::Released)
                    || self.evicted.state(token) == Some(EvictedBuildState::Released),
                RehydrateCompletion::Succeeded { .. } => self.evicted.finish(token, EvictedBuildState::Restored)
                    || self.evicted.state(token) == Some(EvictedBuildState::Restored),
                _ => false,
            };
            if !ok && self.evicted.state(token).is_some_and(|state| !state.terminal()) {
                let _ = self.evicted.finish(token, EvictedBuildState::Poisoned);
            }
            if self.receipts.retire(&record.token) { reconciled += 1 }
            // Receipt, build, and ledger locks never overlap. Exact matching makes this safe
            // after address or bounded-slot reuse, and retryable failures remain nonterminal.
            if self.evicted.state(token).is_some_and(EvictedBuildState::terminal) {
                if let Some(build) = token.build.upgrade() {
                    let _ = build.clear_eviction_token(token);
                }
                let _ = self.evicted.retire(token);
            }
        }
        let removed = {
            let mut attempts = self.attempts.lock().unwrap();
            let (active, removed) = std::mem::take(&mut *attempts).into_iter().partition(|attempt| {
                attempt.outcome.lock().unwrap().is_none()
                    && attempt.job.lock().unwrap().as_ref().is_none_or(|job| {
                        matches!(job.status(), JobStatus::Queued | JobStatus::Running)
                    })
            });
            *attempts = active;
            removed
        };
        drop(removed); // NativeGeneration/COM destruction can re-enter pipeline bookkeeping.
        reconciled
    }

    pub(super) fn retries(&self, limit: usize) -> Vec<RestorationRetry> {
        let _admission = self.admission.lock().unwrap();
        self.evicted.records(limit).into_iter().filter_map(|record| {
            (record.state == EvictedBuildState::Evicted).then_some(RestorationRetry { token: record.token })
        }).collect()
    }

    /// Private queue seam for a later bind integration. Submission never invokes the work inline;
    /// foreground demand uses the normal worker band, while an exact queued background attempt is
    /// promoted through its retained `JobHandle`.
    pub(super) fn request_exact_on(
        &self, evicted: &EvictedBuildToken, priority: RehydratePriority, q: &BuildQueue,
    ) -> Option<RestorationTicket<R>> {
        let build = evicted.build.upgrade()?;
        let admission = self.admission.lock().unwrap();
        if let Some(attempt) = self.attempts.lock().unwrap().iter()
            .find(|attempt| attempt.token.evicted.exact(evicted)).cloned() {
            drop(admission);
            if priority == RehydratePriority::Foreground {
                if !attempt.try_promote_foreground(&self.receipts) {
                    return None;
                }
                return Some(RestorationTicket { receipts: self.receipts.clone(), attempt });
            }
            if !attempt.is_required() && is_warm_cutoff() {
                return None;
            }
            return Some(RestorationTicket { receipts: self.receipts.clone(), attempt });
        }
        let admitted_foreground = priority == RehydratePriority::Foreground;
        // Dekker seal: acquire the required admission ticket (`SeqCst` +1) BEFORE checking
        // `WARM_CUTOFF` (`SeqCst`), and BEFORE reserving receipts, updating counters, or
        // publishing a new attempt. Under warm cutoff, drop the ticket and return `None` with
        // queue, receipts, ledger, and counters unchanged.
        let mut initial_ticket = admitted_foreground.then(acquire_exec_ticket);
        if is_warm_cutoff() {
            drop(initial_ticket);
            return None;
        }
        let receipt = match self.receipts.reserve_unique(evicted, true) {
            Ok(Some(receipt)) => receipt,
            Err(_) => return None,
            Ok(None) => return None,
        };
        let token = receipt.accepted_token(priority)?;
        if let Some(stats) = &self.pressure_stats {
            stats.restoration_attempts.fetch_add(1, Ordering::Relaxed);
            let evicted_at = build.evicted_at_secs.load(Ordering::Relaxed);
            let now_s = pressure_clock_secs();
            if evicted_at > 0 && now_s.saturating_sub(evicted_at) <= REHYDRATE_QUICK_MISS_WINDOW_SECS {
                stats.rehydrate_quick_misses.fetch_add(1, Ordering::Relaxed);
            }
        }
        let attempt = Arc::new(RestorationAttempt {
            token: token.clone(),
            job: Mutex::new(None),
            promoted_ticket: Mutex::new(None),
            timing: RestoreTimeline::default(),
            worker_exited: AtomicBool::new(false),
            submitted: Condvar::new(),
            required: AtomicBool::new(admitted_foreground),
            foreground: AtomicBool::new(admitted_foreground),
            waiters: AtomicUsize::new(0),
            outcome: Mutex::new(None),
            pressure_stats: self.pressure_stats.clone(),
            pressure_reported: AtomicBool::new(false),
        });
        self.attempts.lock().unwrap().push(attempt.clone());
        drop(admission);
        if !self.evicted.rehydrate_queued(evicted) {
            let _ = self.receipts.publish(&token, RehydrateCompletion::Cancelled);
            attempt.finish(RestorationOutcome::Failed(RehydrateCompletion::Cancelled));
            attempt.submitted.notify_all();
            return Some(RestorationTicket { receipts: self.receipts.clone(), attempt });
        }
        let reservation = match reserve_rehydrate_on(&build) {
            Ok(reservation) => reservation,
            Err(result) => {
                let completion = if result == RehydrateRequest::Abandoned {
                    RehydrateCompletion::Released
                } else {
                    RehydrateCompletion::Cancelled
                };
                let _ = self.receipts.publish(&token, completion);
                attempt.finish(RestorationOutcome::Failed(completion));
                attempt.submitted.notify_all();
                return Some(RestorationTicket { receipts: self.receipts.clone(), attempt });
            }
        };
        let worker_attempt = attempt.clone();
        let receipts = self.receipts.clone();
        let queued_build = build.clone();
        #[cfg(test)]
        let captured = self.captured.clone();
        #[cfg(test)]
        let before_rebuild = self.before_rebuild.clone();
        let is_required = attempt.is_required();
        let queue_priority = if is_required || attempt.foreground.load(Ordering::Acquire) {
            Priority::Foreground
        } else {
            Priority::Speculative
        };
        if !is_required && is_warm_cutoff() {
            drop(reservation);
            let _ = self.receipts.publish(&attempt.token, RehydrateCompletion::Refused);
            attempt.finish(RestorationOutcome::Failed(RehydrateCompletion::Refused));
            attempt.submitted.notify_all();
            return Some(RestorationTicket { receipts: self.receipts.clone(), attempt });
        }
        let timed = measure_restore();
        let work = Box::new(move || {
            // Declared first to include cleanup and early returns. The queue
            // publishes completion only after this closure has returned.
            let _exit = timed.then(|| {
                worker_attempt.timing.start.store(timeline_now_us(), Ordering::Release);
                RestoreExit(&worker_attempt.timing.exit)
            });
            let _exec_ticket = initial_ticket.take().unwrap_or_else(acquire_exec_ticket);
            struct ClearRestorePromoted<'a>(&'a RestorationAttempt);
            impl Drop for ClearRestorePromoted<'_> {
                fn drop(&mut self) {
                    self.0.mark_worker_exited_and_clear_promoted();
                }
            }
            let _clear_promoted = ClearRestorePromoted(&worker_attempt);
            if !worker_attempt.is_required() && is_warm_cutoff() {
                drop(reservation);
                let _ = receipts.publish(&token, RehydrateCompletion::Refused);
                worker_attempt.finish(RestorationOutcome::Failed(RehydrateCompletion::Refused));
                return;
            }
            let started = std::time::Instant::now();
            let (result, proof) = with_restoration_attempt(worker_attempt.clone(), || {
                #[cfg(test)]
                let before_rebuild = before_rebuild.lock().unwrap().take();
                #[cfg(test)]
                if let Some(before_rebuild) = before_rebuild { before_rebuild() }
                let recipe = reservation.recipe.clone();
                if timed { worker_attempt.timing.rebuild_start.store(timeline_now_us(), Ordering::Release); }
                let rebuilt = rebuild_reserved_pinned(&queued_build, &recipe, Some(&token));
                if timed { worker_attempt.timing.rebuild_end.store(timeline_now_us(), Ordering::Release); }
                rebuilt
            });
            let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            if let Some(stats) = &worker_attempt.pressure_stats {
                stats.restoration_driver_us.fetch_add(elapsed_us, Ordering::Relaxed);
            }
            drop(reservation);
            #[cfg(test)]
            let captured = captured.lock().unwrap().take();
            #[cfg(test)]
            if let Some(captured) = captured { captured() }
            let outcome = match (result, proof) {
                (RebuildResult::Published { .. }, Some(proof)) => {
                    let pin = proof.pin();
                    if receipts.publish_success(&token, &proof) { RestorationOutcome::Succeeded(pin) }
                    else { RestorationOutcome::Failed(RehydrateCompletion::Released) }
                }
                (RebuildResult::Published { .. }, None) => RestorationOutcome::Failed(RehydrateCompletion::BuildFailed),
                (RebuildResult::Failed, _) => RestorationOutcome::Failed(RehydrateCompletion::BuildFailed),
                (RebuildResult::Abandoned, _) => RestorationOutcome::Failed(RehydrateCompletion::Released),
                (RebuildResult::NotReady, _) => RestorationOutcome::Failed(RehydrateCompletion::Cancelled),
            };
            if let RestorationOutcome::Failed(completion) = &outcome {
                let _ = receipts.publish(&token, *completion);
            }
            worker_attempt.finish(outcome);
        });
        if timed { attempt.timing.submit.store(timeline_now_us(), Ordering::Release); }
        let job = q.submit(queue_priority, work);
        match job {
            Some(job) => {
                let mut job_slot = attempt.job.lock().unwrap();
                *job_slot = Some(job.clone());
                if attempt.is_required() {
                    let promoted = job.promote(Priority::Foreground);
                    if !promoted && !matches!(job.status(), JobStatus::Queued | JobStatus::Running) {
                        attempt.clear_promoted_ticket();
                    }
                }
                drop(job_slot);
                attempt.submitted.notify_all();
            }
            None => {
                let _ = self.receipts.publish(&attempt.token, RehydrateCompletion::Refused);
                attempt.finish(RestorationOutcome::Failed(RehydrateCompletion::Refused));
                attempt.submitted.notify_all();
            }
        }
        Some(RestorationTicket { receipts: self.receipts.clone(), attempt })
    }

    pub(super) fn request_foreground(&self, evicted: &EvictedBuildToken) -> Option<RestorationTicket<R>> {
        if !is_warm_cutoff() && !start_normal_workers() {
            return None;
        }
        self.request_exact_on(evicted, RehydratePriority::Foreground, queue())
    }
}

#[allow(dead_code)]
impl<const R: usize> RestorationTicket<R> {
    pub(super) fn token(&self) -> &RehydrateAttemptToken { &self.attempt.token }

    #[cfg(test)]
    pub(super) fn waiter_count(&self) -> usize { self.attempt.waiters.load(Ordering::Acquire) }

    /// Waits only on this queue job, with no Build, recipe, ledger, list, or coordinator lock.
    pub(super) fn wait_and_take_pin(&self) -> Result<NativeGeneration, RehydrateCompletion> {
        self.wait_and_take_pin_for(None)
    }

    /// Like [`Self::wait_and_take_pin`], enriching slow-wait (>= 100 ms) and long-wait (>= 1 s)
    /// diagnostics with `Pending.key` and `Pending.manifest_recipe` when available.
    pub(super) fn wait_and_take_pin_for(
        &self,
        pending: Option<&Pending>,
    ) -> Result<NativeGeneration, RehydrateCompletion> {
        let waiting = self.attempt.outcome.lock().unwrap().is_none();
        let start = std::time::Instant::now();
        let wait_enter_us = timeline_now_us();
        let start_phase = current_compile_phase();
        let at_submit = is_at_submit();
        let stage = if !waiting {
            "done"
        } else {
            match self
                .attempt
                .job
                .try_lock()
                .ok()
                .and_then(|g| g.as_ref().and_then(JobHandle::try_status))
            {
                Some(JobStatus::Queued) => "queued",
                Some(JobStatus::Running) => "running",
                Some(JobStatus::Complete) => "completing",
                Some(JobStatus::Cancelled) => "cancelled",
                Some(JobStatus::Panicked) => "panicked",
                None => "submitting",
            }
        };
        let build_arc = match pending {
            Some(p) => Some(p.build.clone()),
            None => self.attempt.token.evicted.build.upgrade(),
        };
        let start_stage = build_arc.as_ref().map(|b| b.live_stage());
        let (kind, record, key, recipe) = match pending {
            Some(p) => (
                if p.compute { "compute" } else { "graphics" },
                p.build.record,
                p.key,
                p.manifest_recipe.load(Ordering::Acquire),
            ),
            None => (
                build_arc.as_ref().map_or("graphics", |b| {
                    if b.is_compute() { "compute" } else { "graphics" }
                }),
                build_arc.as_ref().map_or(0, |b| b.record),
                0,
                0,
            ),
        };
        let evicted_generation = self.attempt.token.evicted.native.id;
        struct ActiveRestoreWaitGuard {
            id: u64,
            start: std::time::Instant,
        }
        impl Drop for ActiveRestoreWaitGuard {
            fn drop(&mut self) {
                let waited_us = self.start.elapsed().as_micros().min(u64::MAX as u128) as u64;
                end_active_wait(self.id, waited_us);
            }
        }
        let active_guard = waiting.then(|| ActiveRestoreWaitGuard {
            id: begin_active_wait_for(
                start,
                build_arc.as_ref().map(Arc::downgrade),
                kind,
                "restoration",
                record,
                key,
                recipe,
            ),
            start,
        });
        let wait_id = active_guard.as_ref().map_or(0, |g| g.id);
        let _waiter = waiting.then(|| {
            self.attempt.foreground.store(true, Ordering::Release);
            let guard = self.attempt.enter_waiter();
            super::super::real::notify_compile_gate_priority();
            guard
        });
        let _pipeline_wait = waiting.then(|| crate::stall::span(crate::stall::StallKind::PipelineWait)).flatten();
        let _restoration_wait = waiting.then(|| crate::stall::span(crate::stall::StallKind::PipelineRestoreWait)).flatten();
        let mut job = self.attempt.job.lock().unwrap();
        while job.is_none() && self.attempt.outcome.lock().unwrap().is_none() {
            job = self.attempt.submitted.wait(job).unwrap();
        }
        let queued = job.clone();
        drop(job);
        let mut returned_us = 0;
        let status = queued.map(|job| {
            // (one of the title's threads: ahead of what a submit will wait for)
            if self.attempt.is_required() || !is_warm_cutoff() {
                let _ = job.promote(Priority::Blocking);
            }
            let status = job.wait();
            if waiting && measure_restore() { returned_us = timeline_now_us(); }
            status
        });
        let outcome = self.attempt.outcome.lock().unwrap();
        let result = match outcome.as_ref() {
            Some(RestorationOutcome::Succeeded(pin)) => Ok(pin.clone()),
            Some(RestorationOutcome::Failed(completion)) => Err(*completion),
            None => {
                let completion = match status {
                    Some(JobStatus::Panicked) => RehydrateCompletion::Panicked,
                    Some(JobStatus::Cancelled) => RehydrateCompletion::Cancelled,
                    _ => RehydrateCompletion::Cancelled,
                };
                drop(outcome);
                if self.receipts.publish(&self.attempt.token, completion) {
                    self.attempt.report_terminal(false);
                }
                Err(completion)
            }
        };
        drop(active_guard);
        if waiting {
            let waited = start.elapsed();
            let waited_ms = waited.as_millis().min(u64::MAX as u128) as u64;
            let report_gen = match &result {
                Ok(pin) => pin.id(),
                Err(_) => evicted_generation,
            };
            let log_long = waited >= std::time::Duration::from_secs(1);
            let log_slow = waited_ms >= SLOW_WAIT_LOG_MS;
            if log_long || log_slow {
                let trace = build_arc.as_ref().map(|b| WaitTimelineTrace {
                    start_stage: start_stage.unwrap_or_else(|| b.live_stage()),
                    end_stage: b.live_stage(),
                    wait_enter_us,
                    wake_us: timeline_now_us(),
                    timeline: b.timeline.snapshot(),
                });
                if log_long {
                    let stage_desc = trace
                        .as_ref()
                        .map_or_else(|| format!("stage={stage}"), WaitTimelineTrace::format_fields);
                    crate::xlog_warn!(
                        "D3D12.X: thread {} waited {} ms for a {} pipeline restoration wait_id={} cause=restoration {} gen={} record={:016x} key={:016x} recipe={:016x} phase={} at_submit={}",
                        unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
                        waited_ms,
                        kind,
                        wait_id,
                        stage_desc,
                        report_gen,
                        record,
                        key,
                        recipe,
                        start_phase.as_str(),
                        at_submit,
                    );
                }
                if log_slow {
                    record_completed_slow_wait_with_trace(
                        SlowWaitSample {
                            wait_id,
                            kind,
                            cause: "restoration",
                            stage,
                            generation: report_gen,
                            outcome: if result.is_ok() { "restored" } else { "restore_failed" },
                            record,
                            key,
                            recipe,
                            phase: start_phase,
                            at_submit,
                            waited_ms,
                        },
                        trace.as_ref(),
                    );
                }
                if measure_restore() {
                    let fields = self.attempt.timing.fields(wait_enter_us, returned_us);
                    crate::xlog_info!(
                        "D3D12.X: restoration timing wait_id={wait_id} kind={kind} gen={report_gen} at_submit={at_submit} record={record:016x} key={key:016x} recipe={recipe:016x} {fields}"
                    );
                }
            }
        }
        result
    }
}

#[allow(dead_code)]
impl<const E: usize, const R: usize> RestorationQueued<'_, E, R> {
    fn token(&self) -> &RehydrateAttemptToken { &self.receipt.token }
    pub(super) fn replacement(&self, build: &Arc<Build>, replacement: &NativeGeneration) -> Option<rehydrate_success::Proof> {
        self.receipt.replacement(build, replacement)
    }
    fn promote(&self) -> bool { self.coordinator.receipts.promote(&self.receipt.token) }
    pub(super) fn complete(self, completion: RehydrateCompletion) -> bool { self.receipt.complete(completion) }
    pub(super) fn complete_success(self, proof: rehydrate_success::Proof) -> bool { self.receipt.complete_success(proof) }
}

#[cfg(test)]
mod restore_timing_tests {
    use super::*;

    #[test]
    fn one_attempt_has_independent_waiter_intervals() {
        let t = RestoreTimeline {
            submit: 10.into(), start: 200.into(), rebuild_start: 210.into(),
            rebuild_end: 230.into(), exit: 250.into(),
        };
        assert_eq!(t.fields(50, 285),
            "submit_to_start_us=190 wait_to_start_us=150 rebuild_us=20 wake_us=35 wait_us=235");
        assert_eq!(t.fields(220, 260),
            "submit_to_start_us=190 wait_to_start_us=0 rebuild_us=20 wake_us=10 wait_us=40");
        assert_eq!(t.fields(258, 260),
            "submit_to_start_us=190 wait_to_start_us=0 rebuild_us=20 wake_us=2 wait_us=2");
    }

    #[test]
    fn cancelled_and_incomplete_restores_never_invent_zeroes() {
        let t = RestoreTimeline::default();
        assert_eq!(t.fields(1, 21),
            "submit_to_start_us=- wait_to_start_us=- rebuild_us=- wake_us=- wait_us=20");
        t.start.store(5, Ordering::Relaxed);
        t.rebuild_start.store(6, Ordering::Relaxed);
        assert_eq!(t.fields(1, 0),
            "submit_to_start_us=- wait_to_start_us=4 rebuild_us=- wake_us=- wait_us=-");
    }
}

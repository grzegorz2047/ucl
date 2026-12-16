//! When memory is short enough for pipelines to be evicted, and what is done about it in a turn.
use super::*;

/// Pure admission for the background eviction/rehydration policy. It deliberately consumes
/// an explicit memory-report sample: sampling DXGI here would put adapter work on whichever thread
/// asked for a decision. Its default remains disabled.
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct PressureAdmissionConfig {
    pub(super) enabled: bool,
    pub(super) low_basis_points: u16,
    pub(super) high_basis_points: u16,
    pub(super) max_sample_age_turns: u64,
    pub(super) max_evictions_per_turn: usize,
    pub(super) rehydrate_backoff_turns: u64,
    pub(super) max_rehydrate_backoff_turns: u64,
}

impl Default for PressureAdmissionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            low_basis_points: 7_500,
            high_basis_points: 9_000,
            max_sample_age_turns: 1,
            max_evictions_per_turn: 1,
            rehydrate_backoff_turns: 2,
            max_rehydrate_backoff_turns: 64,
        }
    }
}

/// Restoration within this window (seconds) after eviction counts as a quick rehydrate miss
/// and drives adaptive idle-age backoff so alternating world PSOs cannot thrash.
pub(super) const REHYDRATE_QUICK_MISS_WINDOW_SECS: u64 = 120;
pub(super) const MAX_BACKOFF_UNUSED_SECS: u64 = 300;
const MAX_BACKOFF_UNUSED_FRAMES: u64 = 2_400;
const QUICK_MISS_BACKOFF_STEP: u64 = 2;

/// Host RAM and system commit sample captured by the 2 s sampler thread (`K32GetPerformanceInfo`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct HostRamSample {
    pub(crate) avail_phys: u64,
    pub(crate) commit_used: u64,
    pub(crate) commit_limit: u64,
}

/// Critical host-RAM threshold (`256 MiB` available physical RAM) below which wall-clock-only
/// eviction may bypass the frame-advance floor during a stalled frame to avoid imminent OOM.
pub(super) const CRITICAL_HOST_PHYS_BYTES: u64 = 256 << 20;
/// Critical system-commit ratio (`95%`) above which wall-clock-only eviction may bypass the
/// frame-advance floor during a stalled frame to avoid imminent commit-wall OOM.
pub(super) const CRITICAL_SYS_COMMIT_BP: u16 = 9_500;
/// Hard host-RAM floor (`1024 MiB` available physical RAM) below which the never-used preload
/// eviction grace yields so preloaded pipelines can be reclaimed before RAM exhaustion.
pub(super) const NEVER_USED_BYPASS_PHYS_BYTES: u64 = 1024 << 20;
/// Hard system-commit ceiling (`92%`) above which the never-used preload eviction grace yields.
pub(super) const NEVER_USED_BYPASS_COMMIT_BP: u16 = 9_200;
/// Default minimum residency (seconds since `completed_secs`) before a never-used preloaded
/// pipeline may be evicted under normal pressure (`UCL_PSO_EVICT_NEVER_USED_S`).
pub(super) const DEFAULT_EVICT_NEVER_USED_SECS: u64 = 300;
/// Number of advancing presents required after a stalled period before wall-clock eviction may
/// resume (outside a critical host-memory emergency).
pub(super) const STALL_RECOVERY_GRACE_FRAMES: u64 = DEFAULT_WALL_CLOCK_MIN_IDLE_FRAMES;

pub(super) fn is_critical_host_emergency(host_ram: Option<HostRamSample>) -> bool {
    let Some(h) = host_ram else {
        return false;
    };
    let critical_phys = h.avail_phys < CRITICAL_HOST_PHYS_BYTES;
    let critical_commit = h.commit_limit != 0
        && u128::from(h.commit_used) * 10_000
            >= u128::from(h.commit_limit) * u128::from(CRITICAL_SYS_COMMIT_BP);
    critical_phys || critical_commit
}

/// True when host memory has crossed the hard floor (`avail_phys < 1024 MiB` or `commit >= 92%`)
/// where never-used preload grace must yield to prevent RAM exhaustion.
pub(super) fn is_never_used_grace_bypassed(host_ram: Option<HostRamSample>) -> bool {
    let Some(h) = host_ram else {
        return false;
    };
    let low_phys = h.avail_phys < NEVER_USED_BYPASS_PHYS_BYTES;
    let high_commit = h.commit_limit != 0
        && u128::from(h.commit_used) * 10_000
            >= u128::from(h.commit_limit) * u128::from(NEVER_USED_BYPASS_COMMIT_BP);
    low_phys || high_commit || is_critical_host_emergency(Some(h))
}

pub(super) fn effective_clock_for_turn(
    mut clock: EvictionClockPolicy,
    wall_clock_suppressed: bool,
    stall_exclusions: StallExclusionWindow,
    critical_emergency: bool,
) -> EvictionClockPolicy {
    if critical_emergency {
        clock.allow_stalled_wall_clock_emergency = true;
        clock.bypass_never_used_grace = true;
        clock.stall_exclusions = StallExclusionWindow::default();
    } else if wall_clock_suppressed {
        // Frame counter is stalled or still inside the post-stall advancing-present grace window:
        // suspend wall-clock aging so stalled wall time cannot purge active scene pipelines, while
        // keeping `min_never_used_secs` intact so never-used preloads keep their protection.
        clock.min_unused_secs = 0;
        clock.min_resident_secs = 0;
        clock.allow_stalled_wall_clock_emergency = false;
        clock.stall_exclusions = stall_exclusions;
    } else {
        clock.allow_stalled_wall_clock_emergency = false;
        clock.stall_exclusions = stall_exclusions;
    }
    clock
}

pub(super) fn effective_clock_for_turn_with_host_ram(
    mut clock: EvictionClockPolicy,
    wall_clock_suppressed: bool,
    stall_exclusions: StallExclusionWindow,
    host_ram: Option<HostRamSample>,
) -> EvictionClockPolicy {
    clock.bypass_never_used_grace = is_never_used_grace_bypassed(host_ram);
    effective_clock_for_turn(
        clock,
        wall_clock_suppressed,
        stall_exclusions,
        is_critical_host_emergency(host_ram),
    )
}

/// Optional host-RAM/system-commit pressure gate paired with the adapter-local VRAM gate.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct HostRamPressureConfig {
    pub(super) enabled: bool,
    pub(super) avail_phys_enter_bytes: u64,
    pub(super) avail_phys_exit_bytes: u64,
    pub(super) sys_commit_enter_bp: u16,
    pub(super) sys_commit_exit_bp: u16,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct PressureSample {
    pub(super) observed_turn: u64,
    pub(super) segment: super::super::memory_report::Segment,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum PressureMode {
    #[default]
    Idle,
    Evicting,
    Rehydrating,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum PressurePolicyMode {
    #[default]
    Shadow,
    Active,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PressureDecision {
    pub(super) max_evictions: usize,
    pub(super) allow_rehydrate: bool,
}

#[allow(dead_code)]
pub(super) struct PressureAdmission {
    config: PressureAdmissionConfig,
    host_ram: HostRamPressureConfig,
    mode: PressureMode,
    last_observed_turn: Option<u64>,
    accepted_policy_turn: Option<u64>,
    eviction_budget_turn: Option<u64>,
    pub(super) evictions_succeeded: usize,
    retry_rehydrate_at: Option<u64>,
    next_rehydrate_backoff: u64,
}

pub(super) const PRESSURE_MAX_TURN_HORIZON: u64 = u64::MAX / 2;

/// Serial turns practically never differ by half their range. Treat a small wrapped difference as
/// forward progress so one wrap does not make every subsequent pressure sample permanently stale.
fn pressure_turn_after(turn: u64, previous: u64) -> bool {
    let difference = turn.wrapping_sub(previous);
    difference != 0 && difference <= PRESSURE_MAX_TURN_HORIZON
}

#[allow(dead_code)]
impl PressureAdmission {
    pub(super) fn new(config: PressureAdmissionConfig) -> Option<Self> {
        (config.low_basis_points < config.high_basis_points
            && config.high_basis_points <= 10_000
            && config.max_sample_age_turns <= PRESSURE_MAX_TURN_HORIZON
            && config.rehydrate_backoff_turns != 0
            && config.rehydrate_backoff_turns <= config.max_rehydrate_backoff_turns
            && config.max_rehydrate_backoff_turns <= PRESSURE_MAX_TURN_HORIZON)
            .then_some(Self {
                next_rehydrate_backoff: config.rehydrate_backoff_turns,
                config,
                host_ram: HostRamPressureConfig::default(),
                mode: PressureMode::Idle,
                last_observed_turn: None,
                accepted_policy_turn: None,
                eviction_budget_turn: None,
                evictions_succeeded: 0,
                retry_rehydrate_at: None,
            })
    }

    pub(super) fn with_host_ram(mut self, host_ram: HostRamPressureConfig) -> Self {
        self.host_ram = host_ram;
        self
    }

    pub(super) fn decide(&mut self, now: u64, sample: Option<PressureSample>) -> PressureDecision {
        self.decide_with_host_ram(now, sample, None)
    }

    pub(super) fn decide_with_host_ram(
        &mut self,
        now: u64,
        sample: Option<PressureSample>,
        host_ram: Option<HostRamSample>,
    ) -> PressureDecision {
        if !self.config.enabled {
            return PressureDecision::default();
        }
        let valid_vram = sample.filter(|s| {
            s.segment.budget != 0
                && !pressure_turn_after(s.observed_turn, now)
                && now.wrapping_sub(s.observed_turn) <= self.config.max_sample_age_turns
                && self.last_observed_turn.is_none_or(|last| pressure_turn_after(s.observed_turn, last))
        });
        let valid_host = host_ram.filter(|h| self.host_ram.enabled && h.commit_limit != 0);
        if valid_vram.is_none() && valid_host.is_none() {
            return PressureDecision::default();
        }
        if self.accepted_policy_turn.is_some_and(|last| {
            now != last && !pressure_turn_after(now, last)
        }) {
            return PressureDecision::default();
        }
        if let Some(s) = valid_vram {
            self.last_observed_turn = Some(s.observed_turn);
        } else if self.last_observed_turn.is_some_and(|last| !pressure_turn_after(now, last)) {
            return PressureDecision::default();
        } else {
            self.last_observed_turn = Some(now);
        }
        self.accepted_policy_turn = Some(now);

        let vram_high = valid_vram.is_some_and(|s| {
            u128::from(s.segment.usage) * 10_000
                >= u128::from(s.segment.budget) * u128::from(self.config.high_basis_points)
        });
        let vram_low = valid_vram.is_none_or(|s| {
            u128::from(s.segment.usage) * 10_000
                <= u128::from(s.segment.budget) * u128::from(self.config.low_basis_points)
        });
        let host_high = valid_host.is_some_and(|h| {
            let low_phys = self.host_ram.avail_phys_enter_bytes != 0
                && h.avail_phys < self.host_ram.avail_phys_enter_bytes;
            let high_commit = self.host_ram.sys_commit_enter_bp != 0
                && u128::from(h.commit_used) * 10_000
                    >= u128::from(h.commit_limit) * u128::from(self.host_ram.sys_commit_enter_bp);
            low_phys || high_commit
        });
        let host_low = valid_host.is_none_or(|h| {
            let phys_ok = self.host_ram.avail_phys_exit_bytes == 0
                || h.avail_phys >= self.host_ram.avail_phys_exit_bytes;
            let commit_ok = self.host_ram.sys_commit_exit_bp == 0
                || u128::from(h.commit_used) * 10_000
                    <= u128::from(h.commit_limit) * u128::from(self.host_ram.sys_commit_exit_bp);
            phys_ok && commit_ok
        });

        if vram_high || host_high {
            self.mode = PressureMode::Evicting;
        } else if vram_low && host_low && self.mode == PressureMode::Evicting {
            self.mode = PressureMode::Rehydrating;
        }
        match self.mode {
            PressureMode::Idle => PressureDecision::default(),
            PressureMode::Evicting => {
                if self.eviction_budget_turn != Some(now) {
                    self.eviction_budget_turn = Some(now);
                    self.evictions_succeeded = 0;
                }
                let max_evictions = self.config.max_evictions_per_turn.saturating_sub(self.evictions_succeeded);
                PressureDecision { max_evictions, allow_rehydrate: false }
            }
            PressureMode::Rehydrating => PressureDecision {
                max_evictions: 0,
                allow_rehydrate: self.retry_rehydrate_at.is_none_or(|retry| {
                    now == retry || pressure_turn_after(now, retry)
                }),
            },
        }
    }

    /// Charge only native pipelines which the exact transaction actually detached. Scans and
    /// failed attempts have their own observer budgets and must not consume this allowance.
    pub(super) fn note_evictions(&mut self, now: u64, succeeded: usize) {
        if self.mode != PressureMode::Evicting || self.eviction_budget_turn != Some(now) {
            return;
        }
        self.evictions_succeeded = self.evictions_succeeded
            .saturating_add(succeeded)
            .min(self.config.max_evictions_per_turn);
    }

    pub(super) fn note_rehydrate_result(&mut self, now: u64, succeeded: bool) {
        if self.mode != PressureMode::Rehydrating {
            return;
        }
        if succeeded {
            self.retry_rehydrate_at = None;
            self.next_rehydrate_backoff = self.config.rehydrate_backoff_turns;
            return;
        }
        let delay = self.next_rehydrate_backoff;
        self.retry_rehydrate_at = Some(now.wrapping_add(delay));
        self.next_rehydrate_backoff = delay.saturating_mul(2).min(self.config.max_rehydrate_backoff_turns);
    }

    pub(super) fn note_rehydration_complete(&mut self) {
        if self.mode == PressureMode::Rehydrating {
            self.mode = PressureMode::Idle;
            self.retry_rehydrate_at = None;
            self.next_rehydrate_backoff = self.config.rehydrate_backoff_turns;
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PressureObservation {
    pub(super) policy: PressurePolicyMode,
    pub(super) mode: PressureMode,
    pub(super) scanned: usize,
    pub(super) eligible: usize,
    pub(super) deferred: usize,
    pub(super) discarded: usize,
    pub(super) requeue_saturated: usize,
    pub(super) attempted: usize,
    pub(super) evicted: usize,
    pub(super) prepared: usize,
    pub(super) recent: usize,
    pub(super) changed: usize,
    pub(super) busy: usize,
    pub(super) released: usize,
    pub(super) ledger_full: usize,
}

impl PressureObservation {
    pub(super) fn note_preflight(&mut self, result: EvictionPreflight) {
        self.attempted += 1;
        match result {
            EvictionPreflight::Prepared => self.prepared += 1,
            EvictionPreflight::Recent => self.recent += 1,
            EvictionPreflight::Changed => self.changed += 1,
            EvictionPreflight::Busy => self.busy += 1,
            EvictionPreflight::Released => self.released += 1,
            EvictionPreflight::LedgerFull => self.ledger_full += 1,
        }
    }

    fn attempt_outcomes(self) -> usize {
        self.evicted + self.prepared + self.recent + self.changed + self.busy
            + self.released + self.ledger_full
    }

    pub(super) fn attempts_accounted(self) -> bool { self.attempted == self.attempt_outcomes() }

    pub(super) fn line(self) -> String {
        debug_assert!(self.attempts_accounted());
        format!(
            "pipeline pressure observation: {:?} {:?}; {} scanned, {} eligible, {} deferred, {} discarded, {} requeue saturated; {} attempted, {} evicted; preflight {} prepared, {} recent, {} changed, {} busy, {} released, {} ledger full",
            self.policy, self.mode, self.scanned, self.eligible, self.deferred, self.discarded, self.requeue_saturated,
            self.attempted, self.evicted, self.prepared, self.recent, self.changed, self.busy,
            self.released, self.ledger_full,
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum EvictionPreflight { Prepared, Recent, Changed, Busy, Released, LedgerFull }

pub(super) struct PressureObserver {
    pub(super) admission: PressureAdmission,
    pub(super) limits: EvictionSelectionLimits,
    pub(super) clock: EvictionClockPolicy,
    last_quick_misses: u64,
    last_policy_frame: Option<u64>,
    last_policy_secs: Option<u64>,
    turn_frame_stalled: bool,
    stall_recovery_until_frame: Option<u64>,
    stall_exclusions: StallExclusionWindow,
    pub(super) held: Vec<HeldEvictionCandidate>,
    pub(super) work_budget_turn: Option<u64>,
    pub(super) scans_issued: usize,
    pub(super) attempts_issued: usize,
}

enum PressureAttempt {
    Skipped(SelectedEvictionCandidate),
    Aborted(EvictionPreflight, EvictionCandidate),
    Detached(DetachedExactEviction),
}

impl PressureObserver {
    pub(super) fn new(config: PressureAdmissionConfig, limits: EvictionSelectionLimits) -> Option<Self> {
        PressureAdmission::new(config).map(|admission| Self {
            admission,
            held: Vec::with_capacity(limits.max_scan),
            limits,
            clock: EvictionClockPolicy::default(),
            last_quick_misses: 0,
            last_policy_frame: None,
            last_policy_secs: None,
            turn_frame_stalled: false,
            stall_recovery_until_frame: None,
            stall_exclusions: StallExclusionWindow::default(),
            work_budget_turn: None,
            scans_issued: 0,
            attempts_issued: 0,
        })
    }

    pub(super) fn with_clock_policy(mut self, clock: EvictionClockPolicy) -> Self {
        self.clock = clock;
        self
    }

    pub(super) fn with_host_ram(mut self, host_ram: HostRamPressureConfig) -> Self {
        self.admission = self.admission.with_host_ram(host_ram);
        self
    }

    /// Back off idle-age thresholds when recently evicted pipelines are rehydrated frequently,
    /// preventing driver-compile thrash in alternating-PSO scenes.
    pub(super) fn note_quick_rehydrate_misses(&mut self, total_quick_misses: u64) -> bool {
        let delta = total_quick_misses.saturating_sub(self.last_quick_misses);
        if delta < QUICK_MISS_BACKOFF_STEP {
            return false;
        }
        self.last_quick_misses = total_quick_misses;
        let old_secs = self.clock.min_unused_secs;
        let old_frames = self.limits.min_unused_frames;
        if self.clock.min_unused_secs > 0 {
            self.clock.min_unused_secs =
                self.clock.min_unused_secs.saturating_mul(2).min(MAX_BACKOFF_UNUSED_SECS);
        }
        self.limits.min_unused_frames =
            self.limits.min_unused_frames.saturating_mul(2).min(MAX_BACKOFF_UNUSED_FRAMES);
        self.clock.min_unused_secs != old_secs || self.limits.min_unused_frames != old_frames
    }

    /// Observe and immediately requeue every actionable candidate. This deliberately cannot evict:
    /// the diagnostic validates pressure admission and candidate flow without changing residency.
    pub(super) fn observe_on<const N: usize>(
        &mut self,
        candidates: &CandidateQueue<Build, N>,
        turn: u64,
        frame: u64,
        sample: Option<PressureSample>,
    ) -> PressureObservation {
        self.observe_on_after_drain(candidates, turn, frame, sample, || {})
    }

    pub(super) fn observe_exact_on<const N: usize, const E: usize, const R: usize>(
        &mut self,
        candidates: &CandidateQueue<Build, N>,
        turn: u64,
        frame: u64,
        sample: Option<PressureSample>,
        coordinator: &RestorationCoordinator<E, R>,
    ) -> PressureObservation {
        self.observe_exact_with_host_ram_on(
            candidates, turn, frame, pressure_clock_secs(), sample, None, coordinator,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn observe_exact_with_host_ram_on<const N: usize, const E: usize, const R: usize>(
        &mut self,
        candidates: &CandidateQueue<Build, N>,
        turn: u64,
        frame: u64,
        now_secs: u64,
        sample: Option<PressureSample>,
        host_ram: Option<HostRamSample>,
        coordinator: &RestorationCoordinator<E, R>,
    ) -> PressureObservation {
        let limits = self.limits;
        self.observe_on_with_attempt(
            candidates, turn, frame, now_secs, sample, host_ram, || {}, PressurePolicyMode::Shadow,
            |selected, effective_clock| {
                let result = preflight_exact_eviction_with_clock_on(
                    &selected, frame, now_secs, limits, effective_clock, coordinator, || {},
                );
                PressureAttempt::Aborted(result, selected.candidate)
            },
        ).0
    }

    pub(super) fn evict_exact_on<const N: usize, const E: usize, const R: usize>(
        &mut self,
        candidates: &CandidateQueue<Build, N>,
        turn: u64,
        frame: u64,
        sample: Option<PressureSample>,
        coordinator: &RestorationCoordinator<E, R>,
    ) -> (PressureObservation, Option<DetachedExactEviction>) {
        let (obs, detached) = self.evict_exact_batch_on(
            candidates, turn, frame, pressure_clock_secs(), sample, None, coordinator,
        );
        (obs, detached.into_iter().next())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn evict_exact_batch_on<const N: usize, const E: usize, const R: usize>(
        &mut self,
        candidates: &CandidateQueue<Build, N>,
        turn: u64,
        frame: u64,
        now_secs: u64,
        sample: Option<PressureSample>,
        host_ram: Option<HostRamSample>,
        coordinator: &RestorationCoordinator<E, R>,
    ) -> (PressureObservation, Vec<DetachedExactEviction>) {
        let limits = self.limits;
        self.observe_on_with_attempt(
            candidates, turn, frame, now_secs, sample, host_ram, || {}, PressurePolicyMode::Active,
            |selected, effective_clock| match detach_exact_eviction_with_clock_on(
                selected, frame, now_secs, limits, effective_clock, coordinator, || {}, || {},
            ) {
                ExactDetachAttempt::Aborted(result, candidate) => {
                    PressureAttempt::Aborted(result, candidate)
                }
                ExactDetachAttempt::Detached(detached) => PressureAttempt::Detached(detached),
            },
        )
    }

    pub(super) fn observe_on_after_drain<const N: usize>(
        &mut self,
        candidates: &CandidateQueue<Build, N>,
        turn: u64,
        frame: u64,
        sample: Option<PressureSample>,
        after_drain: impl FnOnce(),
    ) -> PressureObservation {
        self.observe_on_with_preflight(candidates, turn, frame, sample, after_drain, |_| None)
    }

    fn observe_on_with_preflight<const N: usize>(
        &mut self,
        candidates: &CandidateQueue<Build, N>,
        turn: u64,
        frame: u64,
        sample: Option<PressureSample>,
        after_drain: impl FnOnce(),
        mut preflight: impl FnMut(&SelectedEvictionCandidate) -> Option<EvictionPreflight>,
    ) -> PressureObservation {
        self.observe_on_with_attempt(
            candidates, turn, frame, pressure_clock_secs(), sample, None, after_drain,
            PressurePolicyMode::Shadow, |selected, _| match preflight(&selected) {
                Some(result) => PressureAttempt::Aborted(result, selected.candidate),
                None => PressureAttempt::Skipped(selected),
            },
        ).0
    }

    fn note_policy_turn_progress(&mut self, frame: u64, now_secs: u64) {
        let was_stalled = self.turn_frame_stalled;
        let frame_stalled = self.last_policy_frame.is_some_and(|prev| frame <= prev);
        let prev_secs = self.last_policy_secs;
        self.turn_frame_stalled = frame_stalled;
        self.last_policy_frame = Some(frame);
        self.last_policy_secs = Some(prev_secs.map_or(now_secs, |prev| prev.max(now_secs)));
        if frame_stalled {
            // Stalled period: exclude only the stalled interval from wall-clock aging (preserving
            // pre-stall idle age) and arm the post-stall advancing-present grace window.
            if let Some(prev) = prev_secs {
                self.stall_exclusions.record_span(prev, now_secs);
            }
            self.stall_recovery_until_frame = Some(frame.saturating_add(STALL_RECOVERY_GRACE_FRAMES));
        } else {
            if let Some(prev) = prev_secs.filter(|_| was_stalled) {
                // First advancing present turn after a stall: exclude the stall-exit interval too
                // so stall duration up through recovery is never charged against pre-stall PSOs.
                self.stall_exclusions.record_span(prev, now_secs);
            }
            if self.stall_recovery_until_frame.is_some_and(|until| frame >= until) {
                self.stall_recovery_until_frame = None;
            }
        }
        let horizon = MAX_BACKOFF_UNUSED_SECS
            .max(self.clock.min_unused_secs)
            .max(self.clock.min_resident_secs)
            .max(self.clock.min_never_used_secs);
        self.stall_exclusions.prune(now_secs, horizon);
    }

    fn wall_clock_aging_suppressed(&self, frame: u64) -> bool {
        self.turn_frame_stalled
            || self.stall_recovery_until_frame.is_some_and(|until| frame < until)
    }

    #[allow(clippy::too_many_arguments)]
    fn observe_on_with_attempt<const N: usize>(
        &mut self,
        candidates: &CandidateQueue<Build, N>,
        turn: u64,
        frame: u64,
        now_secs: u64,
        sample: Option<PressureSample>,
        host_ram: Option<HostRamSample>,
        after_drain: impl FnOnce(),
        policy: PressurePolicyMode,
        mut attempt: impl FnMut(SelectedEvictionCandidate, EvictionClockPolicy) -> PressureAttempt,
    ) -> (PressureObservation, Vec<DetachedExactEviction>) {
        let decision = self.admission.decide_with_host_ram(turn, sample, host_ram);
        let mut observation = PressureObservation {
            policy, mode: self.admission.mode, ..Default::default()
        };
        let mut detached = Vec::new();
        if self.admission.accepted_policy_turn == Some(turn) && self.work_budget_turn != Some(turn) {
            self.work_budget_turn = Some(turn);
            self.scans_issued = 0;
            self.attempts_issued = 0;
            self.note_policy_turn_progress(frame, now_secs);
        }

        // Conserve exact weak identities until this one-scan backlog returns to the journal.
        let pending = std::mem::replace(&mut self.held, Vec::with_capacity(self.limits.max_scan));
        for candidate in pending {
            match candidate.try_requeue_on(candidates) {
                HeldRequeue::Requeued => {}
                HeldRequeue::Held(candidate) => self.held.push(candidate),
                HeldRequeue::Expired => observation.discarded += 1,
            }
        }
        observation.requeue_saturated = self.held.len();
        if !self.held.is_empty() || decision.max_evictions == 0 {
            return (observation, detached);
        }
        let limits = EvictionSelectionLimits {
            max_scan: self.limits.max_scan.saturating_sub(self.scans_issued),
            max_select: self.limits.max_select.saturating_sub(self.attempts_issued),
            ..self.limits
        };
        let mut drained = Vec::new();
        let mut nonactionable = Vec::new();
        for _ in 0..limits.max_scan {
            let Some(weak) = candidates.pop() else { break };
            observation.scanned += 1;
            self.scans_issued += 1;
            let Some(build) = weak.upgrade() else {
                observation.discarded += 1;
                continue;
            };
            if !build.is_evictable() {
                build.candidate_queued.store(false, Ordering::Release);
                observation.discarded += 1;
                continue;
            }
            match resident_candidate(&build) {
                Some(candidate) => drained.push(candidate),
                None => nonactionable.push(HeldEvictionCandidate { build: weak }),
            }
        }
        after_drain();
        let effective_clock = effective_clock_for_turn_with_host_ram(
            self.clock,
            self.wall_clock_aging_suppressed(frame),
            self.stall_exclusions,
            host_ram,
        );
        let (selected, deferred) =
            partition_eviction_candidates_with_clock(drained, frame, now_secs, limits, effective_clock);
        observation.eligible = selected.len();
        observation.deferred = deferred.len() + nonactionable.len();
        let mut actionable = Vec::with_capacity(selected.len() + deferred.len());
        for selected in selected {
            if policy == PressurePolicyMode::Active && detached.len() >= decision.max_evictions {
                actionable.push(selected.candidate);
                continue;
            }
            match attempt(selected, effective_clock) {
                PressureAttempt::Skipped(selected) => actionable.push(selected.candidate),
                PressureAttempt::Aborted(result, candidate) => {
                    observation.note_preflight(result);
                    self.attempts_issued += 1;
                    actionable.push(candidate);
                }
                PressureAttempt::Detached(owner) => {
                    observation.attempted += 1;
                    observation.evicted += 1;
                    self.attempts_issued += 1;
                    self.admission.note_evictions(turn, 1);
                    detached.push(owner);
                }
            }
        }
        actionable.extend(deferred);
        for candidate in actionable {
            if let Err(candidate) = candidate.try_requeue_on(candidates) {
                self.held.push(candidate.into_held());
            }
        }
        for candidate in nonactionable {
            match candidate.try_requeue_on(candidates) {
                HeldRequeue::Requeued => {}
                HeldRequeue::Held(candidate) => self.held.push(candidate),
                HeldRequeue::Expired => observation.discarded += 1,
            }
        }
        observation.requeue_saturated = self.held.len();
        debug_assert!(observation.attempts_accounted());
        (observation, detached)
    }
}

pub(super) fn pressure_gate_value(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim() == "1")
}

pub(super) fn pressure_policy_mode_values(
    evict: Option<&str>, observe: Option<&str>,
) -> Option<PressurePolicyMode> {
    if pressure_gate_value(evict) {
        Some(PressurePolicyMode::Active)
    } else if pressure_gate_value(observe) {
        Some(PressurePolicyMode::Shadow)
    } else {
        None
    }
}

pub(super) fn pressure_policy_mode() -> Option<PressurePolicyMode> {
    static MODE: OnceLock<Option<PressurePolicyMode>> = OnceLock::new();
    *MODE.get_or_init(|| pressure_policy_mode_values(
        std::env::var("UCL_PSO_PRESSURE_EVICT").ok().as_deref(),
        std::env::var("UCL_PSO_PRESSURE_OBSERVE").ok().as_deref(),
    ))
}

/// Whether the host should take the bounded two-second DXGI memory sample. This does not enable
/// the unrelated high-frequency diagnostics behind `UCL_ACTIVITY`.
pub(crate) fn pressure_sampling_enabled() -> bool { pressure_policy_mode().is_some() }

/// Lock-free active-eviction indicator updated by `observe_pressure_turn` only when
/// `PressurePolicyMode::Active` (`UCL_PSO_PRESSURE_EVICT=1`) is enabled. Speculative preload and
/// build-ahead admission paths read this without taking `pressure_observer()`'s lock.
static PRESSURE_EVICTING_ACTIVE: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    static TEST_PRESSURE_EVICTING_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestPressureEvictingGuard(Option<bool>);

#[cfg(test)]
impl TestPressureEvictingGuard {
    pub(super) fn set(active: bool) -> Self {
        Self(TEST_PRESSURE_EVICTING_OVERRIDE.with(|c| c.replace(Some(active))))
    }
}

#[cfg(test)]
impl Drop for TestPressureEvictingGuard {
    fn drop(&mut self) {
        TEST_PRESSURE_EVICTING_OVERRIDE.with(|c| c.set(self.0));
    }
}

pub(super) fn update_pressure_evicting_flag(
    flag: &AtomicBool,
    policy: Option<PressurePolicyMode>,
    mode: PressureMode,
) {
    if policy == Some(PressurePolicyMode::Active) {
        flag.store(mode == PressureMode::Evicting, Ordering::Release);
    }
}

/// Whether active pipeline pressure eviction (`PressurePolicyMode::Active` +
/// `PressureMode::Evicting`) is currently in progress. Lock-free so callers may query it under
/// any queue or backlog lock without risking lock-order inversion with `pressure_observer()`.
pub(super) fn pressure_evicting_active() -> bool {
    #[cfg(test)]
    if let Some(override_active) = TEST_PRESSURE_EVICTING_OVERRIDE.with(|c| c.get()) {
        return override_active;
    }
    PRESSURE_EVICTING_ACTIVE.load(Ordering::Acquire)
}

fn parse_u64_clamped(raw: Option<&str>, default: u64, min: u64, max: u64) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
        .clamp(min, max)
}

fn parse_env_u64(name: &str, default: u64, min: u64, max: u64) -> u64 {
    parse_u64_clamped(std::env::var(name).ok().as_deref(), default, min, max)
}

pub(super) const DEFAULT_EVICT_AVAIL_ENTER_MB: u64 = 2048;
const MIN_EVICT_AVAIL_ENTER_MB: u64 = 256;
const MAX_EVICT_AVAIL_ENTER_MB: u64 = 32768;

pub(super) fn parse_evict_avail_enter_mb(raw: Option<&str>) -> u64 {
    parse_u64_clamped(
        raw,
        DEFAULT_EVICT_AVAIL_ENTER_MB,
        MIN_EVICT_AVAIL_ENTER_MB,
        MAX_EVICT_AVAIL_ENTER_MB,
    )
}

fn evict_avail_enter_mb() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        parse_evict_avail_enter_mb(std::env::var("UCL_PSO_EVICT_AVAIL_MB").ok().as_deref())
    })
}

pub(super) fn eviction_avail_enter_bytes_for(
    policy: Option<PressurePolicyMode>,
    avail_enter_mb: u64,
) -> Option<u64> {
    (policy == Some(PressurePolicyMode::Active)).then_some(avail_enter_mb << 20)
}

/// Active host-RAM eviction enter threshold in bytes (`UCL_PSO_EVICT_AVAIL_MB`, default
/// `2048 MiB`) only when `PressurePolicyMode::Active` (`UCL_PSO_PRESSURE_EVICT=1`) is enabled;
/// `None` in shadow/disabled mode so observation-only runs never alter speculative admission.
pub(super) fn eviction_avail_enter_bytes() -> Option<u64> {
    let policy = pressure_policy_mode();
    if policy != Some(PressurePolicyMode::Active) {
        return None;
    }
    eviction_avail_enter_bytes_for(policy, evict_avail_enter_mb())
}

fn pressure_observer() -> Option<&'static Mutex<PressureObserver>> {
    static OBSERVER: OnceLock<Option<Mutex<PressureObserver>>> = OnceLock::new();
    OBSERVER.get_or_init(|| {
        let policy = pressure_policy_mode()?;
        debug_assert!(rebuild_recipes_enabled());
        let per_turn = parse_env_u64("UCL_PSO_EVICT_PER_TURN", 16, 1, 64) as usize;
        let idle_secs = parse_env_u64("UCL_PSO_EVICT_IDLE_S", 60, 10, MAX_BACKOFF_UNUSED_SECS);
        let never_used_secs = parse_env_u64(
            "UCL_PSO_EVICT_NEVER_USED_S",
            DEFAULT_EVICT_NEVER_USED_SECS,
            0,
            MAX_BACKOFF_UNUSED_SECS,
        );
        let avail_enter_mb = evict_avail_enter_mb();
        let config = PressureAdmissionConfig {
            enabled: true,
            max_sample_age_turns: 0,
            max_evictions_per_turn: per_turn,
            ..Default::default()
        };
        let limits = EvictionSelectionLimits {
            max_scan: 256,
            max_select: per_turn.saturating_mul(2).max(16),
            min_unused_frames: 600,
            min_resident_frames: 60,
        };
        let clock = EvictionClockPolicy {
            min_unused_secs: idle_secs,
            min_unused_floor_frames: DEFAULT_WALL_CLOCK_MIN_IDLE_FRAMES,
            min_resident_secs: 30,
            skip_pinned: true,
            min_never_used_secs: never_used_secs,
            bypass_never_used_grace: false,
            allow_stalled_wall_clock_emergency: false,
            stall_exclusions: StallExclusionWindow::default(),
        };
        let host_ram = HostRamPressureConfig {
            enabled: true,
            avail_phys_enter_bytes: avail_enter_mb << 20,
            avail_phys_exit_bytes: (avail_enter_mb.saturating_add(1024)) << 20,
            sys_commit_enter_bp: 8_500,
            sys_commit_exit_bp: 7_500,
        };
        let gfx_label = if evict_graphics_enabled() { "compute+graphics" } else { "compute-only" };
        match policy {
            PressurePolicyMode::Shadow => crate::xlog_info!(
                "D3D12.X: UCL_PSO_PRESSURE_OBSERVE=1 - shadowing {gfx_label} pipeline pressure eviction (idle>={idle_secs}s/600f, never_used>={never_used_secs}s, avail_phys<{avail_enter_mb} MB or commit>=85% or local>=90%)"
            ),
            PressurePolicyMode::Active => crate::xlog_info!(
                "D3D12.X: UCL_PSO_PRESSURE_EVICT=1 - evicting old rebuildable {gfx_label} pipelines (up to {per_turn}/turn, idle>={idle_secs}s/600f, never_used>={never_used_secs}s, avail_phys<{avail_enter_mb} MB or commit>=85% or local>=90%)"
            ),
        }
        PressureObserver::new(config, limits)
            .map(|o| Mutex::new(o.with_clock_policy(clock).with_host_ram(host_ram)))
    }).as_ref()
}

/// Called only by the existing activity observer after it has obtained and released the DXGI
/// memory snapshot. No title or submission thread samples the adapter or scans candidates.
pub(crate) fn observe_pressure_turn(
    turn: u64,
    local: Option<super::super::memory_report::Segment>,
    host_ram: Option<HostRamSample>,
) -> Option<String> {
    let observer = pressure_observer()?;
    sweep_native_generations();
    reconcile_pipeline_restorations();
    let sample = local.map(|segment| PressureSample { observed_turn: turn, segment });
    let now_secs = pressure_clock_secs();
    let counters = pressure_counters();
    let quick_misses = counters.rehydrate_quick_misses.load(Ordering::Relaxed);
    let (observation, detached, backed_off) = {
        let mut observer = observer.lock().unwrap();
        let backed_off = observer.note_quick_rehydrate_misses(quick_misses).then(|| {
            (observer.clock.min_unused_secs, observer.limits.min_unused_frames)
        });
        let policy = pressure_policy_mode().expect("pressure observer without a policy");
        let (observation, detached) = match policy {
            PressurePolicyMode::Shadow => (observer.observe_exact_with_host_ram_on(
                eviction_candidates(), turn, super::super::present::presents(), now_secs,
                sample, host_ram, pipeline_restoration_coordinator(),
            ), Vec::new()),
            PressurePolicyMode::Active => observer.evict_exact_batch_on(
                eviction_candidates(), turn, super::super::present::presents(), now_secs,
                sample, host_ram, pipeline_restoration_coordinator(),
            ),
        };
        update_pressure_evicting_flag(&PRESSURE_EVICTING_ACTIVE, Some(policy), observation.mode);
        (observation, detached, backed_off)
    };
    if let Some((new_secs, new_frames)) = backed_off {
        crate::xlog_info!(
            "D3D12.X: [PSO-EVICT] quick rehydrate misses ({quick_misses}) -> backing off idle threshold to {new_secs}s / {new_frames} frames"
        );
    }
    for owner in detached {
        owner.retire_pressure(counters.clone());
    }
    let restoration_driver_ms = counters.restoration_driver_us.load(Ordering::Relaxed) / 1000;
    Some(pressure_observation_line_with_driver_ms(
        observation,
        pipeline_pressure_stats(),
        restoration_driver_ms,
    ))
}

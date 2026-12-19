//! Which pipelines could be evicted: the queue of candidates, and which of them are chosen.
use super::*;

const EVICTION_CANDIDATE_CAPACITY: usize = 4096;

/// Bounded lock-free MPMC ring. Bind threads append weak identities, so an unconsumed record does
/// not retain a released pipeline; a future policy can drain a fixed number on a background thread
/// without scanning the title-visible registry.
struct CandidateSlot<T> {
    sequence: AtomicUsize,
    value: std::cell::UnsafeCell<std::mem::MaybeUninit<Weak<T>>>,
}

unsafe impl<T: Send + Sync> Sync for CandidateSlot<T> {}

pub(super) struct CandidateQueue<T, const N: usize> {
    pub(super) enqueue: AtomicUsize,
    pub(super) dequeue: AtomicUsize,
    slots: Box<[CandidateSlot<T>]>,
}

unsafe impl<T: Send + Sync, const N: usize> Sync for CandidateQueue<T, N> {}

impl<T, const N: usize> CandidateQueue<T, N> {
    pub(super) fn new() -> Self {
        // The sequence protocol needs distinct empty/full generations for each slot. At capacity
        // one the producer can observe its just-published sequence as the next empty generation
        // and overwrite an unread value. Signed sequence differences also require a half-range
        // bound across counter wrap.
        assert!(N > 1 && N.is_power_of_two() && N <= isize::MAX as usize);
        Self {
            enqueue: AtomicUsize::new(0),
            dequeue: AtomicUsize::new(0),
            slots: (0..N)
                .map(|sequence| CandidateSlot {
                    sequence: AtomicUsize::new(sequence),
                    value: std::cell::UnsafeCell::new(std::mem::MaybeUninit::uninit()),
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }

    pub(super) fn push(&self, value: Weak<T>) -> Result<(), Weak<T>> {
        let mut position = self.enqueue.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[position & (N - 1)];
            let sequence = slot.sequence.load(Ordering::Acquire);
            let difference = sequence.wrapping_sub(position) as isize;
            if difference == 0 {
                match self.enqueue.compare_exchange_weak(
                    position, position.wrapping_add(1), Ordering::Relaxed, Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        unsafe { (*slot.value.get()).write(value) };
                        slot.sequence.store(position.wrapping_add(1), Ordering::Release);
                        return Ok(());
                    }
                    Err(actual) => position = actual,
                }
            } else if difference < 0 {
                return Err(value);
            } else {
                position = self.enqueue.load(Ordering::Relaxed);
            }
        }
    }

    pub(super) fn pop(&self) -> Option<Weak<T>> {
        let mut position = self.dequeue.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[position & (N - 1)];
            let sequence = slot.sequence.load(Ordering::Acquire);
            let difference = sequence.wrapping_sub(position.wrapping_add(1)) as isize;
            if difference == 0 {
                match self.dequeue.compare_exchange_weak(
                    position, position.wrapping_add(1), Ordering::Relaxed, Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let value = unsafe { (*slot.value.get()).assume_init_read() };
                        slot.sequence.store(position.wrapping_add(N), Ordering::Release);
                        return Some(value);
                    }
                    Err(actual) => position = actual,
                }
            } else if difference < 0 {
                return None;
            } else {
                position = self.dequeue.load(Ordering::Relaxed);
            }
        }
    }
}

impl<T, const N: usize> Drop for CandidateQueue<T, N> {
    fn drop(&mut self) {
        while self.pop().is_some() {}
    }
}

type EvictionCandidateQueue = CandidateQueue<Build, EVICTION_CANDIDATE_CAPACITY>;

pub(super) fn eviction_candidates() -> &'static EvictionCandidateQueue {
    static CANDIDATES: OnceLock<EvictionCandidateQueue> = OnceLock::new();
    CANDIDATES.get_or_init(EvictionCandidateQueue::new)
}

/// One point-in-time, pressure-ready resident selected off the bind thread. Exact detachment must
/// revalidate this snapshot inside the admission and timestamp transaction before taking owners.
#[allow(dead_code)]
pub(super) struct EvictionCandidate {
    pub(super) build: Arc<Build>,
    pub(super) last_use_frame: u64,
    pub(super) completed_frame: u64,
    pub(super) clear_queued_on_drop: bool,
}

impl Drop for EvictionCandidate {
    fn drop(&mut self) {
        if self.clear_queued_on_drop {
            self.build.candidate_queued.store(false, Ordering::Release);
        }
    }
}

impl EvictionCandidate {
    pub(super) fn try_requeue_on<const N: usize>(mut self, candidates: &CandidateQueue<Build, N>) -> Result<(), Self> {
        if candidates.push(Arc::downgrade(&self.build)).is_err() {
            return Err(self);
        }
        self.clear_queued_on_drop = false;
        Ok(())
    }

    /// Return a deferred candidate to the bounded weak journal without opening a duplicate-record
    /// window. If a crossing producer filled the freed slot, dropping this owner clears the flag
    /// so a later bind can retry instead of leaving the build permanently marked as queued.
    pub(super) fn requeue_on<const N: usize>(self, candidates: &CandidateQueue<Build, N>) -> bool {
        self.try_requeue_on(candidates).is_ok()
    }

    pub(super) fn into_held(mut self) -> HeldEvictionCandidate {
        let build = Arc::downgrade(&self.build);
        self.clear_queued_on_drop = false;
        HeldEvictionCandidate { build }
    }
}

/// A saturated observer must conserve the deduplicated identity without retaining the pipeline,
/// its rebuild recipe, or its native generation after the title releases them.
pub(super) struct HeldEvictionCandidate { pub(super) build: Weak<Build> }
pub(super) enum HeldRequeue { Requeued, Held(HeldEvictionCandidate), Expired }

impl HeldEvictionCandidate {
    pub(super) fn try_requeue_on<const N: usize>(self, candidates: &CandidateQueue<Build, N>) -> HeldRequeue {
        let Some(build) = self.build.upgrade() else { return HeldRequeue::Expired };
        if !build.is_evictable() {
            build.candidate_queued.store(false, Ordering::Release);
            return HeldRequeue::Expired;
        }
        drop(build);
        match candidates.push(self.build.clone()) {
            Ok(()) => HeldRequeue::Requeued,
            Err(_) => HeldRequeue::Held(self),
        }
    }
}

/// Recipe-enabled binds append at most one weak identity per build. Recipe retention is explicit,
/// or implied by a pressure-policy gate; ordinary binds pay no candidate check, queue operation,
/// registry scan, or allocation.
#[allow(dead_code)] // exercised by policy tests; production use resumes with pressure activation
pub(super) fn note_eviction_candidate_on<const N: usize>(build: &Arc<Build>, frame: u64, candidates: &CandidateQueue<Build, N>) {
    if !build.is_evictable() {
        build.last_use_frame.fetch_max(frame, Ordering::Relaxed);
        return;
    }
    let _writer = build.eviction_timestamp_writer();
    build.last_use_frame.fetch_max(frame, Ordering::Relaxed);
    build.last_use_secs.fetch_max(pressure_clock_secs(), Ordering::Relaxed);
    note_eviction_candidate_identity_on(build, candidates);
}

pub(super) fn note_eviction_candidate_identity_on<const N: usize>(
    build: &Arc<Build>, candidates: &CandidateQueue<Build, N>,
) {
    if !build.is_evictable() {
        return;
    }
    if build.candidate_queued.load(Ordering::Acquire) {
        return;
    }
    if build.candidate_queued.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
        return;
    }
    if candidates.push(Arc::downgrade(build)).is_err() {
        build.candidate_queued.store(false, Ordering::Release);
    }
}

pub(super) fn note_eviction_candidate_identity(build: &Arc<Build>) {
    note_eviction_candidate_identity_on(build, eviction_candidates());
}

pub(super) fn resident_candidate(build: &Arc<Build>) -> Option<EvictionCandidate> {
    if !build.is_evictable() || !build.completed.load(Ordering::Acquire) {
        return None;
    }
    let done = build.done.lock().unwrap();
    if !*done || build.owners.load(Ordering::Acquire) == 0 || build.orphan.load(Ordering::Acquire) {
        return None;
    }
    let recipe = build.recipe.as_ref()?;
    let rebuild = recipe.0.rebuild.lock().unwrap();
    if rebuild.active || rebuild.waiters != 0 {
        return None;
    }
    let real = build.real.load(Ordering::Acquire);
    if real == 0 {
        return None;
    }
    let generation = recipe.0.generation.lock().unwrap();
    if generation.residency != Residency::Resident
        || generation.resident.as_ref().is_none_or(|resident| resident.raw != real)
    {
        return None;
    }
    let last_use_frame = build.last_use_frame.load(Ordering::Relaxed);
    let completed_frame = build.completed_frame.load(Ordering::Relaxed);
    drop(generation);
    drop(rebuild);
    drop(done);
    Some(EvictionCandidate {
        build: build.clone(), last_use_frame, completed_frame, clear_queued_on_drop: true,
    })
}

/// Drain at most `limit` journal records on a background policy turn. The weak allocation identity
/// prevents a released stand-in address from turning an old record into a new pipeline.
#[allow(dead_code)]
pub(super) fn drain_eviction_candidates_on<const N: usize>(
    candidates: &CandidateQueue<Build, N>, limit: usize,
) -> Vec<EvictionCandidate> {
    let mut selected = Vec::new();
    for _ in 0..limit {
        let Some(build) = candidates.pop() else { break };
        let Some(build) = build.upgrade() else { continue };
        match resident_candidate(&build) {
            Some(candidate) => selected.push(candidate),
            None => {
                // A released/orphaned/active/nonresident build is not actionable. Allow a later
                // use after its state changes to journal it again.
                build.candidate_queued.store(false, Ordering::Release);
            }
        }
    }
    selected
}

#[allow(dead_code)]
fn drain_eviction_candidates(limit: usize) -> Vec<EvictionCandidate> {
    drain_eviction_candidates_on(eviction_candidates(), limit)
}

#[derive(Clone, Copy)]
pub(super) struct EvictionSelectionLimits {
    pub(super) max_scan: usize,
    pub(super) max_select: usize,
    pub(super) min_unused_frames: u64,
    pub(super) min_resident_frames: u64,
}

/// Minimum presented-frame gap required before wall-clock idle/resident aging may evict a
/// pipeline outside a critical host-memory emergency.
pub(super) const DEFAULT_WALL_CLOCK_MIN_IDLE_FRAMES: u64 = 8;

/// Maximum number of disjoint stalled wall-clock spans retained in [`StallExclusionWindow`].
pub(super) const MAX_STALL_SPANS: usize = 8;

/// Bounded, sorted set of disjoint stalled wall-clock spans `[start_secs, end_secs]` excluded
/// from pipeline wall-clock idle/resident aging.
///
/// Recording stalled spans rather than advancing a global wall-clock anchor ensures a brief
/// compile hitch excludes only the stalled duration (preserving legitimate pre-stall idle age),
/// while a long stall still protects pipelines active right before or during the stall for the
/// full `min_unused_secs` after presents resume.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct StallExclusionWindow {
    spans: [(u64, u64); MAX_STALL_SPANS],
    len: usize,
}

impl StallExclusionWindow {
    pub(super) fn record_span(&mut self, start_secs: u64, end_secs: u64) {
        if end_secs <= start_secs {
            return;
        }
        if self.len > 0 {
            let last = &mut self.spans[self.len - 1];
            if start_secs <= last.1 {
                last.0 = last.0.min(start_secs);
                last.1 = last.1.max(end_secs);
                while self.len >= 2 && self.spans[self.len - 1].0 <= self.spans[self.len - 2].1 {
                    let merged_start = self.spans[self.len - 2].0.min(self.spans[self.len - 1].0);
                    let merged_end = self.spans[self.len - 2].1.max(self.spans[self.len - 1].1);
                    self.spans[self.len - 2] = (merged_start, merged_end);
                    self.spans[self.len - 1] = (0, 0);
                    self.len -= 1;
                }
                return;
            }
        }
        if self.len == MAX_STALL_SPANS {
            // Coalesce the adjacent pair with the smallest active gap so bounded capacity never
            // wipes pre-stall idle age or under-protects recent stalls.
            let mut merge_idx = 0;
            let mut smallest_gap = u64::MAX;
            for (i, pair) in self.spans[..self.len].windows(2).enumerate() {
                let gap = pair[1].0.saturating_sub(pair[0].1);
                if gap < smallest_gap {
                    smallest_gap = gap;
                    merge_idx = i;
                }
            }
            self.spans[merge_idx].1 = self.spans[merge_idx + 1].1;
            self.spans.copy_within((merge_idx + 2)..self.len, merge_idx + 1);
            self.spans[self.len - 1] = (0, 0);
            self.len -= 1;
        }
        self.spans[self.len] = (start_secs, end_secs);
        self.len += 1;
    }

    pub(super) fn excluded_secs(&self, since_secs: u64, now_secs: u64) -> u64 {
        if now_secs <= since_secs {
            return 0;
        }
        let mut total = 0u64;
        for &(start, end) in &self.spans[..self.len] {
            let lo = since_secs.max(start);
            let hi = now_secs.min(end);
            total = total.saturating_add(hi.saturating_sub(lo));
        }
        total
    }

    pub(super) fn active_age_secs(&self, now_secs: u64, since_secs: u64) -> u64 {
        conservative_frame_age(now_secs, since_secs)
            .saturating_sub(self.excluded_secs(since_secs, now_secs))
    }

    /// Discard leading spans whose post-span active time already reaches `active_horizon_secs`:
    /// any timestamp before such a span already has at least `active_horizon_secs` of active age.
    pub(super) fn prune(&mut self, now_secs: u64, active_horizon_secs: u64) {
        let mut drop_count = 0;
        while drop_count < self.len {
            let end = self.spans[drop_count].1;
            if self.active_age_secs(now_secs, end) >= active_horizon_secs {
                drop_count += 1;
            } else {
                break;
            }
        }
        if drop_count > 0 {
            let remaining = self.len - drop_count;
            self.spans.copy_within(drop_count..self.len, 0);
            self.spans[remaining..self.len].fill((0, 0));
            self.len = remaining;
        }
    }
}

/// Optional wall-clock idle/resident gates and pin-skip policy layered over `EvictionSelectionLimits`.
/// Default is all zeros / `false` (strict frame-only legacy behavior).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct EvictionClockPolicy {
    pub(super) min_unused_secs: u64,
    pub(super) min_unused_floor_frames: u64,
    pub(super) min_resident_secs: u64,
    pub(super) skip_pinned: bool,
    /// Minimum active wall-clock residency (seconds since `completed_secs`) before a never-used
    /// preloaded pipeline (`!build.used`) becomes eligible for normal pressure eviction
    /// (`UCL_PSO_EVICT_NEVER_USED_S`, default 300 s; `0` disables the grace in unit tests).
    pub(super) min_never_used_secs: u64,
    /// True when host available physical RAM drops below the hard floor (`< 1024 MiB`), system
    /// commit reaches the hard ceiling (`>= 92%`), or opt-in tight-VRAM eviction
    /// (`UCL_PSO_TIGHT_VRAM_EVICT=1`) observes local VRAM pressure (`>= 90%` / `hard_reclaim`),
    /// allowing never-used preloads to yield early.
    pub(super) bypass_never_used_grace: bool,
    /// True during critical host-RAM (`< 256 MiB` available physical) / hard system-commit
    /// (`>= 95%`) emergencies, OR during compile stalls under opt-in `UCL_PSO_TIGHT_VRAM_EVICT=1`
    /// when `local > local_budget`, allowing wall-clock-only eviction to bypass the frame-advance floor.
    pub(super) allow_stalled_wall_clock_emergency: bool,
    /// Recent stalled wall-clock spans excluded from wall-clock idle/resident age once frames resume.
    pub(super) stall_exclusions: StallExclusionWindow,
}

/// Check whether a resident pipeline is old enough to evict under either frame age or wall-clock
/// age (when `clock.min_unused_secs > 0`, allowing idle pipelines to age out during low-FPS scenes
/// while requiring presented frames to advance beyond the frame floor unless a critical host-RAM
/// emergency is active). Never-used preloads (`never_used == true`) additionally honor
/// `clock.min_never_used_secs` measured from `completed_secs` plus `limits.min_unused_frames`
/// unless bypassed by the RAM hard floor or a critical host-memory emergency.
#[allow(clippy::too_many_arguments)]
pub(super) fn candidate_is_old_enough(
    now_frame: u64,
    now_secs: u64,
    last_use_frame: u64,
    completed_frame: u64,
    last_use_secs: u64,
    completed_secs: u64,
    never_used: bool,
    limits: EvictionSelectionLimits,
    clock: EvictionClockPolicy,
) -> bool {
    let unused_frames = conservative_frame_age(now_frame, last_use_frame);
    let resident_frames = conservative_frame_age(now_frame, completed_frame);
    let (unused_secs, resident_secs) = if clock.allow_stalled_wall_clock_emergency {
        (
            conservative_frame_age(now_secs, last_use_secs),
            conservative_frame_age(now_secs, completed_secs),
        )
    } else {
        (
            clock.stall_exclusions.active_age_secs(now_secs, last_use_secs),
            clock.stall_exclusions.active_age_secs(now_secs, completed_secs),
        )
    };

    if never_used
        && clock.min_never_used_secs > 0
        && !clock.allow_stalled_wall_clock_emergency
        && !clock.bypass_never_used_grace
    {
        let required_frames = limits.min_unused_frames.max(limits.min_resident_frames);
        return resident_secs >= clock.min_never_used_secs && resident_frames >= required_frames;
    }

    let frame_floor = if clock.allow_stalled_wall_clock_emergency {
        0
    } else {
        clock.min_unused_floor_frames.max(DEFAULT_WALL_CLOCK_MIN_IDLE_FRAMES)
    };
    let unused_ok = unused_frames >= limits.min_unused_frames
        || (clock.min_unused_secs > 0
            && unused_secs >= clock.min_unused_secs
            && unused_frames >= frame_floor);
    let resident_ok = resident_frames >= limits.min_resident_frames
        || (clock.min_resident_secs > 0
            && resident_secs >= clock.min_resident_secs
            && resident_frames >= frame_floor);
    unused_ok && resident_ok
}

/// One bounded, point-in-time policy candidate. Actual eviction must extend the exact
/// install-and-revalidate transaction through native detachment without reopening its race window.
#[allow(dead_code)]
pub(super) struct SelectedEvictionCandidate {
    pub(super) candidate: EvictionCandidate,
    pub(super) unused_frames: u64,
    pub(super) resident_frames: u64,
}

/// Frame counters practically never wrap. If they do, treating pre-wrap timestamps as recent is
/// conservative: a policy pauses eviction instead of assigning an enormous, false age.
pub(super) fn conservative_frame_age(now: u64, since: u64) -> u64 {
    now.checked_sub(since).unwrap_or(0)
}

pub(super) fn partition_eviction_candidates(
    candidates: Vec<EvictionCandidate>, now: u64, limits: EvictionSelectionLimits,
) -> (Vec<SelectedEvictionCandidate>, Vec<EvictionCandidate>) {
    partition_eviction_candidates_with_clock(
        candidates, now, pressure_clock_secs(), limits, EvictionClockPolicy::default(),
    )
}

/// Sticky retention floor applied once a previously evicted pipeline has been restored,
/// preventing repeated evict -> rehydrate compile thrashing in alternating scenes.
pub(super) const RESTORED_STICKY_UNUSED_FRAMES: u64 = 600;
pub(super) const RESTORED_STICKY_UNUSED_SECS: u64 = 120;

pub(super) fn effective_limits_and_clock_for_restored(
    restored_once: bool,
    mut limits: EvictionSelectionLimits,
    mut clock: EvictionClockPolicy,
) -> (EvictionSelectionLimits, EvictionClockPolicy) {
    if restored_once && !clock.allow_stalled_wall_clock_emergency {
        limits.min_unused_frames = limits.min_unused_frames.max(RESTORED_STICKY_UNUSED_FRAMES);
        if clock.min_unused_secs > 0 {
            clock.min_unused_secs = clock.min_unused_secs.max(RESTORED_STICKY_UNUSED_SECS);
        }
    }
    (limits, clock)
}

pub(super) fn partition_eviction_candidates_with_clock(
    candidates: Vec<EvictionCandidate>,
    now: u64,
    now_secs: u64,
    limits: EvictionSelectionLimits,
    clock: EvictionClockPolicy,
) -> (Vec<SelectedEvictionCandidate>, Vec<EvictionCandidate>) {
    if limits.max_select == 0 {
        return (Vec::new(), candidates);
    }
    let mut ranked: Vec<(bool, u64, u64, SelectedEvictionCandidate)> = Vec::new();
    let mut deferred = Vec::new();
    for candidate in candidates {
        // A bind after the journal record was drained still updates this atomic while the
        // candidate's dedup flag prevents another record. Use that latest point-in-time age,
        // not the older snapshot captured by `resident_candidate`.
        let last_use = candidate.build.last_use_frame.load(Ordering::Relaxed);
        let completed = candidate.build.completed_frame.load(Ordering::Relaxed);
        let last_use_s = candidate.build.last_use_secs.load(Ordering::Relaxed);
        let completed_s = candidate.build.completed_secs.load(Ordering::Relaxed);
        let never_used = !candidate.build.used.load(Ordering::Acquire);
        let unused_frames = conservative_frame_age(now, last_use);
        let resident_frames = conservative_frame_age(now, completed);
        let (unused_secs, resident_secs) = if clock.allow_stalled_wall_clock_emergency {
            (
                conservative_frame_age(now_secs, last_use_s),
                conservative_frame_age(now_secs, completed_s),
            )
        } else {
            (
                clock.stall_exclusions.active_age_secs(now_secs, last_use_s),
                clock.stall_exclusions.active_age_secs(now_secs, completed_s),
            )
        };
        let (eff_limits, eff_clock) = effective_limits_and_clock_for_restored(
            candidate.build.restored_once.load(Ordering::Acquire),
            limits,
            clock,
        );
        if candidate_is_old_enough(
            now, now_secs, last_use, completed, last_use_s, completed_s, never_used, eff_limits, eff_clock,
        ) {
            ranked.push((
                never_used,
                unused_secs,
                resident_secs,
                SelectedEvictionCandidate { candidate, unused_frames, resident_frames },
            ));
        } else {
            deferred.push(candidate);
        }
    }
    // Always evict already-used cold-eligible pipelines (`never_used == false`) ahead of
    // never-used preloads (`never_used == true`), preserving oldest-first ordering within each tier
    // (breaking frame-age ties during compile stalls by oldest wall-clock idle/resident age).
    ranked.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.3.unused_frames.cmp(&a.3.unused_frames))
            .then_with(|| b.3.resident_frames.cmp(&a.3.resident_frames))
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| {
                (Arc::as_ptr(&a.3.candidate.build) as usize)
                    .cmp(&(Arc::as_ptr(&b.3.candidate.build) as usize))
            })
    });
    let mut selected: Vec<SelectedEvictionCandidate> = ranked.into_iter().map(|(_, _, _, s)| s).collect();
    if selected.len() > limits.max_select {
        deferred.extend(selected.drain(limits.max_select..).map(|selected| selected.candidate));
    }
    (selected, deferred)
}

/// Inspect and rank a bounded amount of journalled work on a future background policy turn. This
/// remains deliberately uncalled: pressure admission and the eviction/rehydration trigger are
/// separate stages.
#[allow(dead_code)]
pub(super) fn select_eviction_candidates_on<const N: usize>(
    candidates: &CandidateQueue<Build, N>, now: u64, limits: EvictionSelectionLimits,
) -> Vec<SelectedEvictionCandidate> {
    if limits.max_scan == 0 || limits.max_select == 0 {
        return Vec::new();
    }
    let (selected, deferred) =
        partition_eviction_candidates(drain_eviction_candidates_on(candidates, limits.max_scan), now, limits);
    for candidate in deferred {
        let _ = candidate.requeue_on(candidates);
    }
    selected
}

#[allow(dead_code)]
fn select_eviction_candidates(limits: EvictionSelectionLimits) -> Vec<SelectedEvictionCandidate> {
    select_eviction_candidates_on(eviction_candidates(), super::super::present::presents(), limits)
}

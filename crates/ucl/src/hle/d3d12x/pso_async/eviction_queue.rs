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
    if !build.is_evictable() {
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

/// Optional wall-clock idle/resident gates and pin-skip policy layered over `EvictionSelectionLimits`.
/// Default is all zeros / `false` (strict frame-only legacy behavior).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct EvictionClockPolicy {
    pub(super) min_unused_secs: u64,
    pub(super) min_unused_floor_frames: u64,
    pub(super) min_resident_secs: u64,
    pub(super) skip_pinned: bool,
    /// True only during critical host-RAM (`< 256 MiB` available physical) or hard system-commit
    /// (`>= 95%`) emergencies, allowing wall-clock-only eviction to bypass the frame-advance floor.
    pub(super) allow_stalled_wall_clock_emergency: bool,
}

/// Check whether a resident pipeline is old enough to evict under either frame age or wall-clock
/// age (when `clock.min_unused_secs > 0`, allowing idle pipelines to age out during low-FPS scenes
/// while requiring presented frames to advance beyond the frame floor unless a critical host-RAM
/// emergency is active).
#[allow(clippy::too_many_arguments)]
pub(super) fn candidate_is_old_enough(
    now_frame: u64,
    now_secs: u64,
    last_use_frame: u64,
    completed_frame: u64,
    last_use_secs: u64,
    completed_secs: u64,
    limits: EvictionSelectionLimits,
    clock: EvictionClockPolicy,
) -> bool {
    let unused_frames = conservative_frame_age(now_frame, last_use_frame);
    let resident_frames = conservative_frame_age(now_frame, completed_frame);
    let unused_secs = conservative_frame_age(now_secs, last_use_secs);
    let resident_secs = conservative_frame_age(now_secs, completed_secs);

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
    let mut selected = Vec::new();
    let mut deferred = Vec::new();
    for candidate in candidates {
        // A bind after the journal record was drained still updates this atomic while the
        // candidate's dedup flag prevents another record. Use that latest point-in-time age,
        // not the older snapshot captured by `resident_candidate`.
        let last_use = candidate.build.last_use_frame.load(Ordering::Relaxed);
        let completed = candidate.build.completed_frame.load(Ordering::Relaxed);
        let last_use_s = candidate.build.last_use_secs.load(Ordering::Relaxed);
        let completed_s = candidate.build.completed_secs.load(Ordering::Relaxed);
        let unused_frames = conservative_frame_age(now, last_use);
        let resident_frames = conservative_frame_age(now, completed);
        if candidate_is_old_enough(
            now, now_secs, last_use, completed, last_use_s, completed_s, limits, clock,
        ) {
            selected.push(SelectedEvictionCandidate { candidate, unused_frames, resident_frames });
        } else {
            deferred.push(candidate);
        }
    }
    selected.sort_unstable_by(|a, b| {
        b.unused_frames
            .cmp(&a.unused_frames)
            .then_with(|| b.resident_frames.cmp(&a.resident_frames))
            .then_with(|| {
                (Arc::as_ptr(&a.candidate.build) as usize).cmp(&(Arc::as_ptr(&b.candidate.build) as usize))
            })
    });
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

//! Priority queue shared by pipeline-preparation workers.
//!
//! PSO preparation uses worker bands so background preloads cannot occupy the workers reserved
//! for builds that the title will need soon.

#![allow(dead_code)] // Some operations are seams for the following preparation changes.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

pub(super) type Work = Box<dyn FnOnce() + Send + 'static>;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[repr(u8)]
pub(super) enum Priority {
    Speculative,
    Preload,
    BoundSoon,
    Foreground,
    /// One of the title's threads stands still until it is built.
    Blocking,
}

impl Priority {
    pub(super) const COUNT: usize = 5;

    pub(super) fn index(self) -> usize {
        self as usize
    }
}

fn queue_stall_kind(priority: Priority) -> crate::stall::StallKind {
    match priority {
        Priority::Speculative | Priority::Preload => crate::stall::StallKind::PipelineQueueSpeculative,
        Priority::BoundSoon | Priority::Foreground | Priority::Blocking => crate::stall::StallKind::PipelineQueueDemand,
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) struct JobId(u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum JobStatus {
    Queued,
    Running,
    Complete,
    Cancelled,
    Panicked,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct RankedPreloadSnapshot {
    pub(super) submissions: u64,
    pub(super) started: u64,
    pub(super) promoted: u64,
}

struct RankedPreloadCounters {
    submissions: AtomicU64,
    started: AtomicU64,
    promoted: AtomicU64,
}

impl RankedPreloadCounters {
    const fn new() -> Self {
        Self {
            submissions: AtomicU64::new(0),
            started: AtomicU64::new(0),
            promoted: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> RankedPreloadSnapshot {
        RankedPreloadSnapshot {
            submissions: self.submissions.load(Ordering::Relaxed),
            started: self.started.load(Ordering::Relaxed),
            promoted: self.promoted.load(Ordering::Relaxed),
        }
    }
}

impl JobStatus {
    fn terminal(self) -> bool {
        matches!(self, Self::Complete | Self::Cancelled | Self::Panicked)
    }
}

struct Completion {
    status: Mutex<JobStatus>,
    changed: Condvar,
}

impl Completion {
    fn new() -> Self {
        Self { status: Mutex::new(JobStatus::Queued), changed: Condvar::new() }
    }

    fn set(&self, status: JobStatus) {
        *self.status.lock().unwrap_or_else(|e| e.into_inner()) = status;
        self.changed.notify_all();
    }

    fn get(&self) -> JobStatus {
        *self.status.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn try_get(&self) -> Option<JobStatus> {
        self.status.try_lock().ok().map(|g| *g)
    }

    fn wait(&self) -> JobStatus {
        let mut status = self.status.lock().unwrap_or_else(|e| e.into_inner());
        while !status.terminal() {
            status = self.changed.wait(status).unwrap_or_else(|e| e.into_inner());
        }
        *status
    }
}

#[derive(Clone)]
pub(super) struct JobHandle {
    id: JobId,
    queue: Weak<Inner>,
    completion: Arc<Completion>,
}

impl JobHandle {
    pub(super) fn id(&self) -> JobId {
        self.id
    }

    pub(super) fn status(&self) -> JobStatus {
        self.completion.get()
    }

    pub(super) fn try_status(&self) -> Option<JobStatus> {
        self.completion.try_get()
    }

    pub(super) fn wait(&self) -> JobStatus {
        self.completion.wait()
    }

    /// Raise this queued job to `priority`. Running and completed jobs cannot be promoted.
    pub(super) fn promote(&self, priority: Priority) -> bool {
        self.queue.upgrade().is_some_and(|q| q.promote(self.id, priority))
    }

    /// Lower this queued job to `priority`, behind the others there. The bands must count as one
    /// in the queue statistics (`queue_stall_kind`).
    pub(super) fn lower(&self, priority: Priority) -> bool {
        self.queue.upgrade().is_some_and(|q| q.lower(self.id, priority))
    }

    /// Cancel this job only if no worker has started it.
    pub(super) fn cancel(&self) -> bool {
        self.queue.upgrade().is_some_and(|q| q.cancel(self.id))
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct Ticket {
    id: JobId,
    generation: u64,
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct PreloadTicket {
    unranked: bool,
    rank: usize,
    sequence: u64,
    ticket: Ticket,
}

struct Job {
    priority: Priority,
    preload_rank: Option<usize>,
    generation: u64,
    previous_queue_wait: Option<crate::stall::DeferredDuration>,
    queue_wait: Option<crate::stall::DeferredSpan>,
    work: Work,
    completion: Arc<Completion>,
}

struct ReadyJob {
    priority: Priority,
    previous_queue_wait: Option<crate::stall::DeferredDuration>,
    queue_wait: Option<crate::stall::DeferredDuration>,
    work: Work,
    completion: Arc<Completion>,
}

impl ReadyJob {
    fn publish_queue_wait(self) -> (Work, Arc<Completion>) {
        if let Some(wait) = self.previous_queue_wait {
            wait.finish(crate::stall::StallKind::PipelineQueueSpeculative);
        }
        if let Some(wait) = self.queue_wait {
            wait.finish(queue_stall_kind(self.priority));
        }
        (self.work, self.completion)
    }
}

struct State {
    next_id: u64,
    next_sequence: u64,
    stopped: bool,
    jobs: HashMap<JobId, Job>,
    pending: [usize; Priority::COUNT],
    ready: [VecDeque<Ticket>; Priority::COUNT],
    preload_ready: BinaryHeap<Reverse<PreloadTicket>>,
}

impl State {
    fn push(&mut self, priority: Priority, ticket: Ticket, preload_rank: Option<usize>) {
        if priority == Priority::Preload {
            self.next_sequence = self.next_sequence.checked_add(1).expect("build queue sequence overflow");
            self.preload_ready.push(Reverse(PreloadTicket {
                unranked: preload_rank.is_none(),
                rank: preload_rank.unwrap_or(0),
                sequence: self.next_sequence,
                ticket,
            }));
        } else {
            self.ready[priority.index()].push_back(ticket);
        }
    }

    fn pop(&mut self, priority: Priority) -> Option<Ticket> {
        if priority == Priority::Preload {
            self.preload_ready.pop().map(|ticket| ticket.0.ticket)
        } else {
            self.ready[priority.index()].pop_front()
        }
    }
}

type WakeCallback = Arc<dyn Fn(Priority, [usize; Priority::COUNT]) + Send + Sync>;

struct Inner {
    state: Mutex<State>,
    ranked_preloads: RankedPreloadCounters,
    on_wake: Option<WakeCallback>,
    preload_changed: Condvar,
    foreground_changed: Condvar,
    /// workers of the `Blocking` band alone: a wake-up for other work must not go to them
    blocking_changed: Condvar,
    all_changed: Condvar,
}

impl Inner {
    fn changed(&self, low: Priority, high: Priority) -> &Condvar {
        if high <= Priority::Preload {
            &self.preload_changed
        } else if low == Priority::Blocking {
            &self.blocking_changed
        } else if low >= Priority::BoundSoon {
            &self.foreground_changed
        } else {
            &self.all_changed
        }
    }

    fn wake(&self, priority: Priority, pending: [usize; Priority::COUNT]) {
        if priority == Priority::Blocking {
            self.blocking_changed.notify_one();
        }
        if priority <= Priority::Preload {
            self.preload_changed.notify_one();
        } else {
            self.foreground_changed.notify_one();
        }
        self.all_changed.notify_one();
        if let Some(on_wake) = &self.on_wake {
            on_wake(priority, pending);
        }
    }

    fn promote(&self, id: JobId, priority: Priority) -> bool {
        // Stop admission at the authoritative transition, then wake the accepted work before
        // publishing timing. Reporting must never delay a worker that can now take the job.
        let admission = crate::stall::deferred_span();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(job) = state.jobs.get_mut(&id) else {
            let admission = admission.map(crate::stall::DeferredSpan::stop);
            drop(state);
            if let Some(admission) = admission {
                admission.finish(crate::stall::StallKind::PipelineQueueAdmission);
            }
            return false;
        };
        if priority <= job.priority {
            let admission = admission.map(crate::stall::DeferredSpan::stop);
            drop(state);
            if let Some(admission) = admission {
                admission.finish(crate::stall::StallKind::PipelineQueueAdmission);
            }
            return true;
        }
        let old_priority = job.priority;
        let ranked_preload = old_priority == Priority::Preload && job.preload_rank.is_some();
        let cross_band = queue_stall_kind(old_priority) != queue_stall_kind(priority);
        job.priority = priority;
        job.generation += 1;
        let ticket = Ticket { id, generation: job.generation };
        let preload_rank = job.preload_rank;
        state.pending[old_priority.index()] -= 1;
        state.pending[priority.index()] += 1;
        state.push(priority, ticket, preload_rank);
        if ranked_preload {
            self.ranked_preloads.promoted.fetch_add(1, Ordering::Relaxed);
        }
        if cross_band {
            let job = state.jobs.get_mut(&id).unwrap();
            // Admission legitimately overlaps the old band's residence until this promotion is
            // accepted. The new band's residence starts only after admission itself has stopped.
            job.previous_queue_wait = job.queue_wait.take().map(crate::stall::DeferredSpan::stop);
        }
        let admission = admission.map(crate::stall::DeferredSpan::stop);
        if cross_band {
            state.jobs.get_mut(&id).unwrap().queue_wait = crate::stall::deferred_span();
        }
        let pending = state.pending;
        drop(state);
        self.wake(priority, pending);
        if let Some(admission) = admission {
            admission.finish(crate::stall::StallKind::PipelineQueueAdmission);
        }
        true
    }

    fn lower(&self, id: JobId, priority: Priority) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(job) = state.jobs.get_mut(&id) else { return false };
        if priority >= job.priority {
            return true;
        }
        let old_priority = job.priority;
        debug_assert_eq!(queue_stall_kind(old_priority), queue_stall_kind(priority));
        job.priority = priority;
        job.generation += 1;
        let (ticket, preload_rank) = (Ticket { id, generation: job.generation }, job.preload_rank);
        state.pending[old_priority.index()] -= 1;
        state.pending[priority.index()] += 1;
        state.push(priority, ticket, preload_rank);
        let pending = state.pending;
        drop(state);
        // (the worker woken for it in its old band may have been one that serves no other)
        self.wake(priority, pending);
        true
    }

    fn cancel(&self, id: JobId) -> bool {
        let job = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let job = state.jobs.remove(&id);
            if let Some(ref job) = job {
                state.pending[job.priority.index()] -= 1;
            }
            job
        };
        if let Some(job) = job {
            job.completion.set(JobStatus::Cancelled);
            true
        } else {
            false
        }
    }

    fn take_ready(&self, state: &mut State, low: Priority, high: Priority) -> Option<ReadyJob> {
        for priority in (low.index()..=high.index()).rev() {
            let priority = match priority {
                0 => Priority::Speculative,
                1 => Priority::Preload,
                2 => Priority::BoundSoon,
                3 => Priority::Foreground,
                _ => Priority::Blocking,
            };
            while let Some(ticket) = state.pop(priority) {
                let current = state.jobs.get(&ticket.id).is_some_and(|job| {
                    job.priority == priority && job.generation == ticket.generation
                });
                if current {
                    let mut job = state.jobs.remove(&ticket.id).unwrap();
                    state.pending[priority.index()] -= 1;
                    if priority == Priority::Preload && job.preload_rank.is_some() {
                        self.ranked_preloads.started.fetch_add(1, Ordering::Relaxed);
                    }
                    // Dequeue acceptance is the end of priority-band residence. Stop the clock
                    // while the queue state is authoritative, but publish only after unlocking.
                    let queue_wait = job.queue_wait.take().map(crate::stall::DeferredSpan::stop);
                    job.completion.set(JobStatus::Running);
                    return Some(ReadyJob {
                        priority,
                        previous_queue_wait: job.previous_queue_wait.take(),
                        queue_wait,
                        work: job.work,
                        completion: job.completion,
                    });
                }
            }
        }
        None
    }

    fn take(&self, wait: bool, low: Priority, high: Priority) -> Option<(Work, Arc<Completion>)> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let changed = self.changed(low, high);
        loop {
            if let Some(job) = self.take_ready(&mut state, low, high) {
                drop(state);
                return Some(job.publish_queue_wait());
            }
            if state.stopped || !wait {
                return None;
            }
            state = changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn take_while(&self, low: Priority, high: Priority, keep_running: &mut impl FnMut() -> bool) -> Option<(Work, Arc<Completion>)> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let changed = self.changed(low, high);
        loop {
            if !keep_running() || state.stopped {
                // (what woke it may have been a new job: another worker looks)
                changed.notify_one();
                return None;
            }
            if let Some(job) = self.take_ready(&mut state, low, high) {
                drop(state);
                return Some(job.publish_queue_wait());
            }
            state = changed.wait_timeout(state, std::time::Duration::from_millis(250)).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    fn take_with_poll(
        &self,
        low: Priority,
        high: Priority,
        poll_interval: std::time::Duration,
        on_idle_poll: &mut impl FnMut() -> bool,
    ) -> Option<(Work, Arc<Completion>)> {
        let changed = self.changed(low, high);
        loop {
            {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(job) = self.take_ready(&mut state, low, high) {
                    drop(state);
                    return Some(job.publish_queue_wait());
                }
                if state.stopped {
                    return None;
                }
            }
            let keep_polling = on_idle_poll();
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = self.take_ready(&mut state, low, high) {
                drop(state);
                return Some(job.publish_queue_wait());
            }
            if state.stopped {
                return None;
            }
            if keep_polling {
                let _ = changed.wait_timeout(state, poll_interval).unwrap_or_else(|e| e.into_inner());
            } else {
                let _ = changed.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    fn take_until_idle(
        &self,
        low: Priority,
        high: Priority,
        idle_timeout: std::time::Duration,
        on_take: &mut impl FnMut(),
        try_retire: &mut impl FnMut() -> bool,
    ) -> Option<(Work, Arc<Completion>)> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let changed = self.changed(low, high);
        let mut idle_since = std::time::Instant::now();
        loop {
            if let Some(job) = self.take_ready(&mut state, low, high) {
                on_take();
                drop(state);
                return Some(job.publish_queue_wait());
            }
            if state.stopped {
                return None;
            }
            let elapsed = idle_since.elapsed();
            if elapsed >= idle_timeout {
                if try_retire() {
                    return None;
                }
                idle_since = std::time::Instant::now();
                continue;
            }
            let remaining = idle_timeout - elapsed;
            state = changed.wait_timeout(state, remaining).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    fn take_until_idle_with_poll(
        &self,
        low: Priority,
        high: Priority,
        idle_timeout: std::time::Duration,
        poll_interval: std::time::Duration,
        on_idle_poll: &mut impl FnMut() -> bool,
        on_take: &mut impl FnMut(),
        try_retire: &mut impl FnMut() -> bool,
    ) -> Option<(Work, Arc<Completion>)> {
        let changed = self.changed(low, high);
        let mut idle_since = std::time::Instant::now();
        loop {
            {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(job) = self.take_ready(&mut state, low, high) {
                    on_take();
                    drop(state);
                    return Some(job.publish_queue_wait());
                }
                if state.stopped {
                    return None;
                }
            }
            // Run the external poll outside `self.state` so memory probes or re-submissions
            // never contend with title-thread queue operations.
            let keep_polling = on_idle_poll();
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = self.take_ready(&mut state, low, high) {
                on_take();
                drop(state);
                return Some(job.publish_queue_wait());
            }
            if state.stopped {
                return None;
            }
            if keep_polling {
                idle_since = std::time::Instant::now();
                let _ = changed.wait_timeout(state, poll_interval).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            let elapsed = idle_since.elapsed();
            if elapsed >= idle_timeout {
                if try_retire() {
                    return None;
                }
                idle_since = std::time::Instant::now();
                continue;
            }
            let remaining = idle_timeout - elapsed;
            let _ = changed.wait_timeout(state, remaining).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn shutdown(&self) {
        let jobs = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.stopped {
                return;
            }
            state.stopped = true;
            state.pending = [0; Priority::COUNT];
            for ready in &mut state.ready {
                ready.clear();
            }
            state.preload_ready.clear();
            std::mem::take(&mut state.jobs)
        };
        for (_, job) in jobs {
            job.completion.set(JobStatus::Cancelled);
        }
        self.preload_changed.notify_all();
        self.foreground_changed.notify_all();
        self.blocking_changed.notify_all();
        self.all_changed.notify_all();
    }
}

pub(super) struct BuildQueue {
    inner: Arc<Inner>,
}

impl BuildQueue {
    pub(super) fn new() -> Self {
        Self::new_inner(None)
    }

    pub(super) fn with_wake(on_wake: impl Fn(Priority, [usize; Priority::COUNT]) + Send + Sync + 'static) -> Self {
        Self::new_inner(Some(Arc::new(on_wake)))
    }

    fn new_inner(on_wake: Option<WakeCallback>) -> Self {
        Self {
            inner: Arc::new(Inner {
                state: Mutex::new(State {
                    next_id: 0,
                    next_sequence: 0,
                    stopped: false,
                    jobs: HashMap::new(),
                    pending: [0; Priority::COUNT],
                    ready: std::array::from_fn(|_| VecDeque::new()),
                    preload_ready: BinaryHeap::new(),
                }),
                ranked_preloads: RankedPreloadCounters::new(),
                on_wake,
                preload_changed: Condvar::new(),
                foreground_changed: Condvar::new(),
                blocking_changed: Condvar::new(),
                all_changed: Condvar::new(),
            }),
        }
    }

    /// Add work to the queue. A stopped queue refuses it without running it.
    pub(super) fn submit(&self, priority: Priority, work: Work) -> Option<JobHandle> {
        self.submit_ranked(priority, None, work)
    }

    /// Add work, optionally ordered by an earlier-run rank within the Preload band only.
    ///
    /// Queue latency measures accepted priority-band residence: it starts at the handoff after
    /// queue insertion, immediately before the state mutex is released, so admission is excluded.
    /// A cross-band promotion ends the old interval when that promotion is accepted while holding
    /// the same mutex and starts the new interval after promotion admission stops.
    pub(super) fn submit_ranked(&self, priority: Priority, preload_rank: Option<usize>, work: Work) -> Option<JobHandle> {
        let completion = Arc::new(Completion::new());
        // Accepted queue residence deliberately excludes admission synchronization. Stop that
        // interval at the handoff, start residence, unlock, wake, then publish admission timing.
        let admission = crate::stall::deferred_span();
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.stopped {
            let admission = admission.map(crate::stall::DeferredSpan::stop);
            drop(state);
            if let Some(admission) = admission {
                admission.finish(crate::stall::StallKind::PipelineQueueAdmission);
            }
            return None;
        }
        state.next_id = state.next_id.checked_add(1).expect("build queue job ID overflow");
        let id = JobId(state.next_id);
        let generation = 0;
        let preload_rank = if priority == Priority::Preload { preload_rank } else { None };
        state.jobs.insert(id, Job {
            priority,
            preload_rank,
            generation,
            previous_queue_wait: None,
            queue_wait: None,
            work,
            completion: completion.clone(),
        });
        state.pending[priority.index()] += 1;
        state.push(priority, Ticket { id, generation }, preload_rank);
        if preload_rank.is_some() {
            self.inner.ranked_preloads.submissions.fetch_add(1, Ordering::Relaxed);
        }
        let admission = admission.map(crate::stall::DeferredSpan::stop);
        state.jobs.get_mut(&id).unwrap().queue_wait = crate::stall::deferred_span();
        let pending = state.pending;
        drop(state);
        self.inner.wake(priority, pending);
        if let Some(admission) = admission {
            admission.finish(crate::stall::StallKind::PipelineQueueAdmission);
        }
        Some(JobHandle { id, queue: Arc::downgrade(&self.inner), completion })
    }

    /// A job is ready in this band (not `Preload`).
    pub(super) fn any_ready(&self, priority: Priority) -> bool {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state.ready[priority.index()].iter().any(|t| {
            state.jobs.get(&t.id).is_some_and(|job| job.priority == priority && job.generation == t.generation)
        })
    }

    pub(super) fn worker(&self) -> Worker {
        self.worker_between(Priority::Speculative, Priority::Blocking)
    }

    pub(super) fn ranked_preload_stats(&self) -> RankedPreloadSnapshot {
        self.inner.ranked_preloads.snapshot()
    }

    /// Snapshot of currently queued job counts per priority band.
    pub(super) fn pending_counts(&self) -> [usize; Priority::COUNT] {
        self.inner.state.lock().unwrap_or_else(|e| e.into_inner()).pending
    }

    /// Non-blocking snapshot of currently queued job counts per priority band (for watchdogs).
    pub(super) fn try_pending_counts(&self) -> Option<[usize; Priority::COUNT]> {
        self.inner.state.try_lock().ok().map(|s| s.pending)
    }

    /// Whether any blocking or bound/foreground job is currently queued.
    pub(super) fn has_foreground_queued(&self) -> bool {
        let p = self.pending_counts();
        p[Priority::BoundSoon.index()]
            + p[Priority::Foreground.index()]
            + p[Priority::Blocking.index()]
            > 0
    }

    /// Whether a proven earlier-use pipeline is still waiting in the preload band. Running jobs
    /// have already left `jobs`; stale tickets from cancellation or promotion do not count.
    pub(super) fn has_ranked_preloads_queued(&self) -> bool {
        self.inner.state.lock().unwrap_or_else(|e| e.into_inner()).jobs.values().any(|job| {
            job.priority == Priority::Preload && job.preload_rank.is_some()
        })
    }

    pub(super) fn worker_between(&self, low: Priority, high: Priority) -> Worker {
        Worker { inner: self.inner.clone(), low, high }
    }

    /// Run one ready job on this thread, for callers that help drain a batch.
    pub(super) fn try_run_one(&self) -> bool {
        self.try_run_one_between(Priority::Speculative, Priority::Blocking)
    }

    pub(super) fn try_run_one_between(&self, low: Priority, high: Priority) -> bool {
        self.inner.take(false, low, high).is_some_and(|job| {
            run(job);
            true
        })
    }

    pub(super) fn shutdown(&self) {
        self.inner.shutdown();
    }
}

impl Drop for BuildQueue {
    fn drop(&mut self) {
        self.inner.shutdown();
    }
}

pub(super) struct Worker {
    inner: Arc<Inner>,
    low: Priority,
    high: Priority,
}

impl Worker {
    pub(super) fn run(self) {
        while let Some(job) = self.inner.take(true, self.low, self.high) {
            run(job);
        }
    }

    /// Like `run`, invoking `on_take` / `on_done` around every dequeued job so caller busy counts
    /// stay accurate even when idle retirement is disabled.
    pub(super) fn run_tracked(self, mut on_take: impl FnMut(), mut on_done: impl FnMut()) {
        struct DoneGuard<'a, F: FnMut()>(&'a mut F);
        impl<F: FnMut()> Drop for DoneGuard<'_, F> {
            fn drop(&mut self) {
                (self.0)();
            }
        }
        while let Some(job) = self.inner.take(true, self.low, self.high) {
            on_take();
            let _done = DoneGuard(&mut on_done);
            run(job);
        }
    }

    /// Like `run_tracked`, periodically calling `on_idle_poll` outside the queue lock whenever no
    /// ready work is queued. While `on_idle_poll` returns `true`, the worker wakes at most every
    /// `poll_interval` so externally paused work can resume independently of new submissions.
    pub(super) fn run_tracked_with_poll(
        self,
        poll_interval: std::time::Duration,
        mut on_idle_poll: impl FnMut() -> bool,
        mut on_take: impl FnMut(),
        mut on_done: impl FnMut(),
    ) {
        struct DoneGuard<'a, F: FnMut()>(&'a mut F);
        impl<F: FnMut()> Drop for DoneGuard<'_, F> {
            fn drop(&mut self) {
                (self.0)();
            }
        }
        while let Some(job) = self.inner.take_with_poll(self.low, self.high, poll_interval, &mut on_idle_poll) {
            on_take();
            let _done = DoneGuard(&mut on_done);
            run(job);
        }
    }

    /// Run until `keep_running` closes, checking it while idle without stopping the queue.
    pub(super) fn run_while(self, mut keep_running: impl FnMut() -> bool) {
        while let Some(job) = self.inner.take_while(self.low, self.high, &mut keep_running) {
            run(job);
        }
    }

    /// Run until `idle_timeout` elapses with no ready work in `[low..=high]` and `try_retire`
    /// accepts retirement (or the queue stops). `on_take` and `try_retire` run under the queue
    /// state lock so handoff and idle retirement stay race-free; both must be strictly leaf.
    pub(super) fn run_until_idle(
        self,
        idle_timeout: std::time::Duration,
        mut on_take: impl FnMut(),
        mut on_done: impl FnMut(),
        mut try_retire: impl FnMut() -> bool,
    ) {
        struct DoneGuard<'a, F: FnMut()>(&'a mut F);
        impl<F: FnMut()> Drop for DoneGuard<'_, F> {
            fn drop(&mut self) {
                (self.0)();
            }
        }
        while let Some(job) = self.inner.take_until_idle(
            self.low,
            self.high,
            idle_timeout,
            &mut on_take,
            &mut try_retire,
        ) {
            let _done = DoneGuard(&mut on_done);
            run(job);
        }
    }

    /// Like `run_until_idle`, additionally calling `on_idle_poll` outside the queue lock whenever
    /// the band has no ready work. While `on_idle_poll` returns `true` (externally paused work is
    /// waiting to resume), idle retirement is deferred and the worker re-polls every
    /// `poll_interval`.
    pub(super) fn run_until_idle_with_poll(
        self,
        idle_timeout: std::time::Duration,
        poll_interval: std::time::Duration,
        mut on_idle_poll: impl FnMut() -> bool,
        mut on_take: impl FnMut(),
        mut on_done: impl FnMut(),
        mut try_retire: impl FnMut() -> bool,
    ) {
        struct DoneGuard<'a, F: FnMut()>(&'a mut F);
        impl<F: FnMut()> Drop for DoneGuard<'_, F> {
            fn drop(&mut self) {
                (self.0)();
            }
        }
        while let Some(job) = self.inner.take_until_idle_with_poll(
            self.low,
            self.high,
            idle_timeout,
            poll_interval,
            &mut on_idle_poll,
            &mut on_take,
            &mut try_retire,
        ) {
            let _done = DoneGuard(&mut on_done);
            run(job);
        }
    }
}

fn run((work, completion): (Work, Arc<Completion>)) {
    let status = if catch_unwind(AssertUnwindSafe(work)).is_ok() { JobStatus::Complete } else { JobStatus::Panicked };
    completion.set(status);
}

#[cfg(test)]
mod tests;

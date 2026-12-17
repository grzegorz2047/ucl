//! Builds nobody waits for yet: pipelines an earlier run used, and those built ahead of their first use.
use super::*;

/// Build pipelines from an earlier run in the preload worker band (`UCL_PSO_PRELOAD=0`: off).
pub(super) fn preload_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !std::env::var("UCL_PSO_PRELOAD").is_ok_and(|v| v.trim() == "0"))
}

/// The workers that build lazy pipelines no earlier run used ahead of their first use
/// (`UCL_PSO_PRELOAD=0`: off, with main's ranked preload), in the order of `Backlog`, on threads
/// of their own (`ucl-pso-ahead-*`) beside main's preload band (`ucl-pso-pre-*`: the pipelines of
/// earlier runs, `used_pipelines::rank`), at the lowest priority: a pipeline that is bound is not held up
/// by the ones made ahead (whoever takes `job` first builds it; a bind's wait raises the worker
/// building it), and the title's own threads are not either.
pub(super) struct Preload {
    pub(super) list: Mutex<Backlog>,
    pub(super) cv: Condvar,
}

/// The lazy pipelines no earlier run used, to build ahead of their first use, in this order: the
/// compute ones binds go on without (`spared`); the title's other compute pipelines; then its
/// graphics pipelines, first translated and compiled by DXC all of them (`Warm`: milliseconds to
/// seconds each, no driver memory kept, and the disk caches hold them for the next run), then
/// built by the driver one by one. (Those of earlier runs are main's ranked preload.) A retail
/// title made its ~2 700 pipelines in its first 6 s and bound some of them for the first time up
/// to 150 s later: each such bind waited 7 – 15 s for its pipeline, one after another, and no
/// frame came for 156 s. A compute pipeline is waited for at its first dispatch (or its
/// dispatches are skipped: `UCL_CS_PSO_WAIT_MS`), and one no earlier run used was built only
/// then: a retail title's thread spent 57 s in the driver on one. Those are built by one worker
/// at a time (`compute_out`): a title has ~1 600 of them, some a minute each in the driver, and
/// with every worker on them the graphics pipelines would wait for all of them and be built at
/// their first draws instead. A pipeline a bind wants is not taken from here (`unclaimed`): the
/// workers build it at once, and a huge driver compile ahead of its use gives its turn to any
/// other and takes no giant slot (`real::big_compile_turn`).
/// Maximum actively bound `spared` compute pipelines building concurrently in the backlog.
pub(super) const MAX_SPARED_IN_FLIGHT: usize = 2;

#[derive(Default)]
pub(super) struct Backlog {
    /// rank-skipped earlier-used compute pipelines (lowest rank first), built before unused ones
    used_compute: std::collections::BTreeMap<(usize, u64), Arc<Build>>,
    /// compute pipelines no earlier run used
    compute: std::collections::VecDeque<Arc<Build>>,
    /// a worker builds one of speculative `used_compute` / `compute` (max 1 in flight)
    compute_out: bool,
    /// workers currently building actively bound `spared` compute pipelines (up to `MAX_SPARED_IN_FLIGHT`)
    spared_out: usize,
    /// compute pipelines binds go on without while they are built (`image_only`), sent here at
    /// their first bind (`send_spared`): used, so built before `compute` and with no room or cap
    pub(super) spared: std::collections::VecDeque<Arc<Build>>,
    /// rank-skipped earlier-used graphics pipelines awaiting warm/build (lowest rank first)
    used_warm: std::collections::BTreeMap<(usize, u64), Arc<Build>>,
    pub(super) used_cold: std::collections::BTreeMap<(usize, u64), Arc<Build>>,
    /// earlier-used graphics pipelines currently running `Step::Warm` on another worker: hold back
    /// unused lanes while non-zero so unused builds do not consume `AHEAD_BUILDS` slots first
    pub(super) used_warms_in_flight: usize,
    warm: std::collections::VecDeque<Arc<Build>>,
    pub(super) cold: std::collections::VecDeque<Arc<Build>>,
    seq: u64,
    live_workers: usize,
}

/// What a backlog worker does with a pipeline.
pub(super) enum Step {
    /// its build (`ahead`: of a pipeline built speculatively – counts against `ahead_cap`;
    /// `new_compute`: in the lane of `Backlog::compute`, `Backlog::built` after it)
    Build { ahead: bool, new_compute: bool },
    /// its translation and DXC compile; then back to the backlog for its build (`rank`: Some if
    /// it came from a rank-skipped earlier-used key so it stays ahead of unused pipelines)
    Warm(Warm, Option<usize>),
}

impl Backlog {
    pub(super) fn unused_len(&self) -> usize {
        self.compute.len() + self.warm.len() + self.cold.len()
    }

    /// Push an unused pipeline into the speculative backlog only while `unused_len() < max_unused`.
    /// Ranked (`used_*`) and `spared` entries bypass this cap.
    pub(super) fn push_capped(&mut self, build: Arc<Build>, max_unused: usize) -> bool {
        if self.unused_len() >= max_unused {
            return false;
        }
        self.push(build);
        true
    }

    pub(super) fn push(&mut self, build: Arc<Build>) {
        if build.is_compute() {
            self.compute.push_back(build);
        } else if build.warm.lock().unwrap().is_some() {
            self.warm.push_back(build);
        } else {
            self.cold.push_back(build);
        }
    }

    /// Enqueue a rank-skipped earlier-used pipeline so when `UCL_PSO_AHEAD > 0` it is warmed and
    /// built in rank order before pipelines no earlier run used.
    pub(super) fn push_ranked(&mut self, rank: usize, build: Arc<Build>) {
        let key = (rank, self.next_seq());
        if build.is_compute() {
            self.used_compute.insert(key, build);
        } else if build.warm.lock().unwrap().is_some() {
            self.used_warm.insert(key, build);
        } else {
            self.used_cold.insert(key, build);
        }
    }

    pub(super) fn push_warmed(&mut self, rank: Option<usize>, build: Arc<Build>) {
        match rank {
            Some(rank) => {
                let key = (rank, self.next_seq());
                self.used_cold.insert(key, build);
            }
            None => self.cold.push_back(build),
        }
    }

    /// Complete a `Step::Warm` handed out by `next`: decrement `used_warms_in_flight` for ranked
    /// graphics warms unconditionally (even if claimed by a bind or panicked) and re-enqueue
    /// unclaimed builds into `used_cold` / `cold`.
    pub(super) fn warm_finished(&mut self, rank: Option<usize>, build: Arc<Build>) {
        if rank.is_some() {
            self.used_warms_in_flight = self.used_warms_in_flight.saturating_sub(1);
        }
        if build.unclaimed() {
            self.push_warmed(rank, build);
        }
    }

    fn next_seq(&mut self) -> u64 {
        let s = self.seq;
        self.seq = self.seq.wrapping_add(1);
        s
    }

    pub(super) fn len(&self) -> usize {
        self.used_compute.len()
            + self.compute.len()
            + self.spared.len()
            + self.used_warm.len()
            + self.used_cold.len()
            + self.warm.len()
            + self.cold.len()
    }

    /// The next piece of work. `ahead`: speculative work may proceed now (`UCL_PSO_AHEAD`, free
    /// commit: `ahead_room`); `builds`: one more pipeline may be built by the driver (`ahead_cap`).
    /// Without them those wait here. Priority order: spared compute, then rank-skipped earlier-used
    /// compute, then rank-skipped earlier-used graphics (warm then cold), then unused compute,
    /// then unused graphics (warm then cold).
    #[cfg(test)]
    pub(super) fn next(&mut self, ahead: bool, builds: bool) -> Option<(Arc<Build>, Step)> {
        self.next_with_unused(ahead, builds, true)
    }

    /// Like `next`, additionally pausing speculative unused entries (`compute` / `warm` / `cold`)
    /// whenever `unused_allowed` is false (e.g. while `title_held()` or foreground builds are in
    /// flight), while always draining actively bound `spared` entries (wanted first, then FIFO, up
    /// to `MAX_SPARED_IN_FLIGHT` concurrently) and ranked earlier-used entries.
    pub(super) fn next_with_unused(
        &mut self,
        ahead: bool,
        builds: bool,
        unused_allowed: bool,
    ) -> Option<(Arc<Build>, Step)> {
        self.next_with_cutoff(ahead, builds, unused_allowed, is_warm_cutoff())
    }

    /// Like `next_with_unused`, additionally honoring warm-mode cutoff (`cutoff == true`):
    /// stops popping speculative (`Warm`, unused, ranked, and non-wanted `spared`) items so only
    /// explicitly wanted `spared` builds may still start.
    pub(super) fn next_with_cutoff(
        &mut self,
        ahead: bool,
        builds: bool,
        unused_allowed: bool,
        cutoff: bool,
    ) -> Option<(Arc<Build>, Step)> {
        // (`sent`: its copy in another lane is passed over there)
        if self.spared_out < MAX_SPARED_IN_FLIGHT {
            self.spared.retain(|build| build.untaken());
            if let Some(pos) = self.spared.iter().position(|b| b.wanted.load(Ordering::Acquire)) {
                if let Some(build) = self.spared.remove(pos) {
                    self.spared_out += 1;
                    return Some((build, Step::Build { ahead: false, new_compute: true }));
                }
            }
            if !cutoff {
                if let Some(build) = self.spared.pop_front() {
                    self.spared_out += 1;
                    return Some((build, Step::Build { ahead: false, new_compute: true }));
                }
            }
        }
        if cutoff || !ahead {
            return None;
        }
        if builds && !self.compute_out {
            while let Some((_, build)) = self.used_compute.pop_first() {
                if build.unclaimed() {
                    self.compute_out = true;
                    return Some((build, Step::Build { ahead: true, new_compute: true }));
                }
            }
        }
        while let Some(((rank, _), build)) = self.used_warm.pop_first() {
            if !build.unclaimed() {
                continue;
            }
            let warm = build.warm.lock().unwrap().take();
            match warm {
                Some(w) => {
                    self.used_warms_in_flight += 1;
                    return Some((build, Step::Warm(w, Some(rank))));
                }
                None => self.push_warmed(Some(rank), build),
            }
        }
        if builds {
            while let Some((_, build)) = self.used_cold.pop_first() {
                if build.unclaimed() {
                    return Some((build, Step::Build { ahead: true, new_compute: false }));
                }
            }
        }
        // Hold back unused lanes while an earlier-used graphics pipeline is actively warming so
        // another worker cannot spend `AHEAD_BUILDS` on unused pipelines before it enters
        // `used_cold`, or while title threads / foreground builds are active.
        if self.used_warms_in_flight > 0 || !unused_allowed {
            return None;
        }
        if builds && !self.compute_out && self.spared_out == 0 {
            while let Some(build) = self.compute.pop_front() {
                if build.unclaimed() {
                    self.compute_out = true;
                    return Some((build, Step::Build { ahead: true, new_compute: true }));
                }
            }
        }
        while let Some(build) = self.warm.pop_front() {
            if !build.unclaimed() {
                continue;
            }
            let warm = build.warm.lock().unwrap().take();
            match warm {
                Some(w) => return Some((build, Step::Warm(w, None))),
                None => self.cold.push_back(build),
            }
        }
        if !builds {
            return None;
        }
        while let Some(build) = self.cold.pop_front() {
            if build.unclaimed() {
                return Some((build, Step::Build { ahead: true, new_compute: false }));
            }
        }
        None
    }

    /// Clear all unstarted speculative queues (`used_compute`, `compute`, `used_warm`, `used_cold`,
    /// `warm`, `cold`, and non-wanted `spared`), returning the removed builds so the caller drops
    /// them outside the backlog lock.
    pub(super) fn clear_speculative(&mut self) -> Vec<Arc<Build>> {
        let mut removed = Vec::new();
        removed.extend(std::mem::take(&mut self.used_compute).into_values());
        removed.extend(self.compute.drain(..));
        removed.extend(std::mem::take(&mut self.used_warm).into_values());
        removed.extend(std::mem::take(&mut self.used_cold).into_values());
        removed.extend(self.warm.drain(..));
        removed.extend(self.cold.drain(..));
        let mut kept_spared = std::collections::VecDeque::new();
        while let Some(build) = self.spared.pop_front() {
            if build.wanted.load(Ordering::Acquire) && build.untaken() {
                kept_spared.push_back(build);
            } else {
                removed.push(build);
            }
        }
        self.spared = kept_spared;
        removed
    }

    /// The build `next` handed out as `Step::Build` is over (built, or taken by a bind).
    pub(super) fn built(&mut self, ahead: bool, new_compute: bool) {
        if new_compute {
            if ahead {
                self.compute_out = false;
            } else {
                self.spared_out = self.spared_out.saturating_sub(1);
            }
        }
    }
}

/// Default build-ahead cap (`UCL_PSO_AHEAD`): 0 on both Windows and Wine until graphics/two-pass
/// PSO eviction bounds the driver shader code heap (NVIDIA's 512 MiB cap, and unified VRAM on
/// Wine hosts). Explicit `UCL_PSO_AHEAD=<n>` opts back in, building rank-skipped earlier-used
/// pipelines before unused ones.
pub(super) const DEFAULT_AHEAD_CAP: usize = 0;

/// Lazy pipelines the driver builds speculatively ahead of their first use (`UCL_PSO_AHEAD`,
/// default 0 on Windows and Wine; 0: none, and none translated ahead either – only admitted
/// earlier-run preloads are built ahead then). Each pipeline built keeps ~400 KB in the driver
/// whether the title uses it or not: a retail game made ~51 000 and used few.
pub(super) fn ahead_cap() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| ahead_cap_for(std::env::var("UCL_PSO_AHEAD").ok().as_deref(), crate::util::under_wine()))
}

pub(super) fn ahead_cap_for(v: Option<&str>, _under_wine: bool) -> usize {
    v.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(DEFAULT_AHEAD_CAP)
}

pub(super) fn ahead_cap_label() -> String {
    format!("{} (default {})", ahead_cap(), DEFAULT_AHEAD_CAP)
}

#[cfg(test)]
pub(super) fn ahead_cap_of(v: Option<&str>) -> usize {
    ahead_cap_for(v, false)
}

/// Commit that must be free for building ahead pipelines no earlier run used (`4 GiB`, matching
/// the ranked-preload commit floor so large titles on 16 GiB hosts with ample commit do not
/// starve build-ahead while still protecting against commit exhaustion). Below it they wait in
/// the backlog.
const AHEAD_FREE: u64 = 4 << 30;

/// Default cap on speculative unused entries (`compute` + `warm` + `cold`) admitted to the
/// `UCL_PSO_AHEAD` backlog so enabling build-ahead never queues tens of thousands of unused
/// pipelines. Ranked (`used_*`) and `spared` entries are never capped by this limit.
/// Overridable via `UCL_PSO_AHEAD_MAX`.
pub(super) const DEFAULT_AHEAD_BACKLOG_MAX: usize = 2048;

pub(super) fn parse_ahead_backlog_max(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_AHEAD_BACKLOG_MAX)
}

pub(super) fn ahead_backlog_max() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| parse_ahead_backlog_max(std::env::var("UCL_PSO_AHEAD_MAX").ok().as_deref()))
}

pub(super) fn unused_ahead_allowed_for(title_is_held: bool, foreground_busy: bool) -> bool {
    !title_is_held && !foreground_busy
}

fn unused_ahead_allowed() -> bool {
    unused_ahead_allowed_for(title_held(), foreground_builds_in_flight())
}

pub(super) fn ahead_room() -> bool {
    ahead_room_for(
        ahead_cap() > 0,
        || super::super::real::big_compile_commit_free(AHEAD_FREE) && used_pipelines::ahead_phys_headroom_ok(),
        || queue().has_ranked_preloads_queued() || workers::has_paused_preloads(),
    )
}

pub(super) fn ahead_room_for(enabled: bool, commit_free: impl FnOnce() -> bool, ranked_preloads_queued: impl FnOnce() -> bool) -> bool {
    enabled && commit_free() && !ranked_preloads_queued()
}

/// pipelines no earlier run used: translated ahead, built ahead by the backlog (`ahead_cap`);
/// pipelines in the backlog
pub(super) static WARMED: AtomicUsize = AtomicUsize::new(0);
static AHEAD_BUILDS: AtomicUsize = AtomicUsize::new(0);
pub(super) static BACKLOG: AtomicUsize = AtomicUsize::new(0);

/// One more pipeline built ahead of its first use (by the backlog, or main's ranked preload):
/// the log line at powers of two, one count for both.
pub(super) fn note_built_ahead() {
    static DONE: AtomicUsize = AtomicUsize::new(0);
    let n = DONE.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: {n} pipelines built ahead of their first use");
    }
}

fn backlog_target() -> usize {
    (crate::gpu::recomp::dxc::compile_threads() / 4).clamp(2, 4)
}

fn preload_backlog_slot() -> Option<&'static Preload> {
    static Q: OnceLock<Option<Preload>> = OnceLock::new();
    Q.get_or_init(|| preload_enabled().then(|| Preload { list: Mutex::new(Backlog::default()), cv: Condvar::new() }))
        .as_ref()
}

fn ensure_backlog_workers(q: &'static Preload, target: usize) {
    let to_spawn = {
        let mut b = q.list.lock().unwrap();
        let to_spawn = target.saturating_sub(b.live_workers);
        b.live_workers += to_spawn;
        to_spawn
    };
    for _ in 0..to_spawn {
        spawn_backlog_worker_reserved(q);
    }
}

/// The backlog and its workers, started (or respawned after idle retirement) on use (None: `UCL_PSO_PRELOAD=0`).
pub(super) fn preload_backlog() -> Option<&'static Preload> {
    let q = preload_backlog_slot()?;
    ensure_backlog_workers(q, backlog_target());
    Some(q)
}

/// One more worker of the backlog (`preload_backlog`; `build_parks` starts one in a parked one's
/// place). It builds through `run_build` as a preload worker: a bind's wait raises it.
pub(super) fn spawn_backlog_worker(q: &'static Preload) {
    q.list.lock().unwrap().live_workers += 1;
    spawn_backlog_worker_reserved(q);
}

fn spawn_backlog_worker_reserved(q: &'static Preload) {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let k = NEXT.fetch_add(1, Ordering::Relaxed);
    let spawned = std::thread::Builder::new().name(format!("ucl-pso-ahead-{k}")).stack_size(WORKER_STACK).spawn(move || {
        disable_ecoqos_for_worker_thread();
        unsafe {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
        }
        PRELOAD_WORKER.set(true);
        struct BacklogWorkerGuard {
            q: &'static Preload,
            retired: bool,
        }
        impl Drop for BacklogWorkerGuard {
            fn drop(&mut self) {
                if !self.retired {
                    let mut b = self.q.list.lock().unwrap();
                    b.live_workers = b.live_workers.saturating_sub(1);
                }
            }
        }
        let mut guard = BacklogWorkerGuard { q, retired: false };
        let idle_timeout = worker_idle_timeout();
        loop {
            let mut idle_since = std::time::Instant::now();
            let (build, step, _backlog_ticket) = {
                let mut g = q.list.lock().unwrap();
                loop {
                    let next = g.next_with_unused(
                        ahead_room(),
                        AHEAD_BUILDS.load(Ordering::Relaxed) < ahead_cap(),
                        unused_ahead_allowed(),
                    );
                    BACKLOG.store(g.len(), Ordering::Relaxed);
                    if let Some((build, step)) = next {
                        let ticket = matches!(step, Step::Build { .. }).then(acquire_required_ticket);
                        break (build, step, ticket);
                    }
                    let wait = if g.len() == 0
                        && !g.compute_out
                        && g.spared_out == 0
                        && g.used_warms_in_flight == 0
                    {
                        if let Some(timeout) = idle_timeout {
                            let elapsed = idle_since.elapsed();
                            if elapsed >= timeout {
                                g.live_workers = g.live_workers.saturating_sub(1);
                                guard.retired = true;
                                return;
                            }
                            (timeout - elapsed).min(std::time::Duration::from_secs(1))
                        } else {
                            std::time::Duration::from_secs(1)
                        }
                    } else {
                        idle_since = std::time::Instant::now();
                        if !g.spared.is_empty() {
                            std::time::Duration::from_millis(250)
                        } else {
                            std::time::Duration::from_secs(1)
                        }
                    };
                    // (pipelines waiting for free commit are looked at again in a second)
                    g = q.cv.wait_timeout(g, wait).unwrap().0;
                }
            };
            let (ahead, new_compute) = match step {
                Step::Warm(warm, rank) => {
                    // (a translation that panics loses its warm-up, not this worker)
                    if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(warm)) {
                        crate::xlog_error!("D3D12.X: panic while translating a pipeline ahead: {}", panic_message(payload.as_ref()));
                    }
                    WARMED.fetch_add(1, Ordering::Relaxed);
                    {
                        let mut b = q.list.lock().unwrap();
                        if is_warm_cutoff() {
                            if rank.is_some() {
                                b.used_warms_in_flight = b.used_warms_in_flight.saturating_sub(1);
                            }
                        } else {
                            b.warm_finished(rank, build);
                        }
                        BACKLOG.store(b.len(), Ordering::Relaxed);
                    }
                    if rank.is_some() {
                        q.cv.notify_all();
                    }
                    continue;
                }
                Step::Build { ahead, new_compute } => (ahead, new_compute),
            };
            // (released meanwhile: its job goes; None: a bind's worker took it and builds it)
            let job = if build.orphan.load(Ordering::Acquire) {
                drop_unstarted_job(&build);
                None
            } else if is_warm_cutoff()
                && !build.wanted.load(Ordering::Acquire)
                && !build.blocks()
                && !build.by_submit.load(Ordering::Acquire)
            {
                None
            } else {
                build.job.lock().unwrap().take()
            };
            if let Some(job) = job {
                if ahead {
                    AHEAD_BUILDS.fetch_add(1, Ordering::Relaxed);
                }
                PRELOAD_STEP.with(|s| s.set(Some((ahead, new_compute))));
                let outcome = run_build_with_sent(&build, job, false);
                let parked = PRELOAD_STEP.with(|s| s.take()).is_none();
                if matches!(outcome, RunBuildOutcome::Completed) {
                    note_built_ahead();
                }
                // (its lane went back and another worker took its place: `build_parks`)
                if parked {
                    return;
                }
            }
            q.list.lock().unwrap().built(ahead, new_compute);
            if new_compute {
                q.cv.notify_one();
            }
        }
    });
    if spawned.is_err() {
        let mut b = q.list.lock().unwrap();
        b.live_workers = b.live_workers.saturating_sub(1);
    }
}

/// A lazy pipeline no earlier run used (called by `submit_as` for a Build it created, `key` != 0,
/// not known to `used_pipelines::rank`): to the backlog, built ahead of its first use. Nothing with
/// `UCL_PSO_AHEAD=0` or without the backlog.
pub(super) fn send_ahead(build: &Arc<Build>) {
    if is_warm_cutoff() || ahead_cap() == 0 {
        drop(build.warm.lock().unwrap().take());
        return;
    }
    let max_unused = ahead_backlog_max();
    if max_unused == 0 {
        drop(build.warm.lock().unwrap().take());
        return;
    }
    let Some(q) = preload_backlog_slot() else { return };
    let pushed = {
        let mut b = q.list.lock().unwrap();
        if is_warm_cutoff() {
            false
        } else {
            let ok = b.push_capped(build.clone(), max_unused);
            if ok {
                BACKLOG.store(b.len(), Ordering::Relaxed);
            }
            ok
        }
    };
    if pushed {
        build.note_enqueue();
        ensure_backlog_workers(q, backlog_target());
        q.cv.notify_one();
    } else {
        drop(build.warm.lock().unwrap().take());
    }
}

/// An earlier-used pipeline excluded from the main preload band by `UCL_PSO_PRELOAD_CAP`: when
/// `UCL_PSO_AHEAD > 0`, queue it in the backlog ahead of unused pipelines in ascending rank order.
pub(super) fn send_ahead_ranked(build: &Arc<Build>, rank: usize) {
    if is_warm_cutoff() || ahead_cap() == 0 {
        drop(build.warm.lock().unwrap().take());
        return;
    }
    let Some(q) = preload_backlog_slot() else { return };
    let pushed = {
        let mut b = q.list.lock().unwrap();
        if is_warm_cutoff() {
            false
        } else {
            b.push_ranked(rank, build.clone());
            BACKLOG.store(b.len(), Ordering::Relaxed);
            true
        }
    };
    if !pushed {
        drop(build.warm.lock().unwrap().take());
        return;
    }
    build.note_enqueue();
    ensure_backlog_workers(q, backlog_target());
    q.cv.notify_one();
}

/// Wake backlog workers (e.g. after setting `wanted` on a `spared` build).
pub(super) fn notify_backlog() {
    if let Some(q) = preload_backlog_slot() {
        q.cv.notify_all();
    }
}

/// Clear all unstarted speculative backlog queues and wake backlog workers when warm-mode cutoff
/// begins so workers stop popping speculative work cleanly.
pub(super) fn clear_speculative_on_cutoff() {
    let Some(q) = preload_backlog_slot() else { return };
    let removed = {
        let mut b = q.list.lock().unwrap();
        let removed = b.clear_speculative();
        BACKLOG.store(b.len(), Ordering::Relaxed);
        removed
    };
    q.cv.notify_all();
    for build in &removed {
        drop(build.warm.lock().unwrap().take());
    }
    drop(removed);
}

/// Non-blocking count of actively wanted `spared` builds still queued in the backlog.
/// Returns `None` if `q.list.try_lock()` misses so drain polling treats contention as busy.
pub(super) fn try_wanted_spared_count() -> Option<usize> {
    let Some(q) = preload_backlog_slot() else { return Some(0) };
    let Ok(b) = q.list.try_lock() else { return None };
    Some(
        b.spared
            .iter()
            .filter(|build| build.wanted.load(Ordering::Acquire) && build.untaken())
            .count(),
    )
}

/// Authoritative blocking count of actively wanted `spared` builds still queued in the backlog.
pub(super) fn wanted_spared_count_blocking() -> usize {
    let Some(q) = preload_backlog_slot() else { return 0 };
    let b = q.list.lock().unwrap_or_else(|e| e.into_inner());
    b.spared
        .iter()
        .filter(|build| build.wanted.load(Ordering::Acquire) && build.untaken())
        .count()
}

/// The build of a pipeline binds do not wait for (`image_only`) goes to the backlog `q`, in the
/// `Backlog::spared` lane (up to `MAX_SPARED_IN_FLIGHT` concurrently), not to the workers builds a
/// bind waits for go to: there each of them, unwanted, waited for the one unwanted slot of huge
/// driver compiles, and with more of them than workers a build a bind waited for stood in the
/// queue behind them. The caller has set `build.sent` (`resolve_spared`). Without the backlog
/// (`UCL_PSO_PRELOAD=0`): to those workers.
pub(super) fn send_spared(build: &Arc<Build>, q: Option<&Preload>) {
    if is_warm_cutoff() && !build.wanted.load(Ordering::Acquire) {
        return;
    }
    build.spared.store(true, Ordering::Release);
    build.paused_preload.store(false, Ordering::Release);
    let Some(q) = q else {
        // (`schedule` sends only a build not sent yet)
        build.sent.store(false, Ordering::Release);
        schedule(build, Priority::BoundSoon, false, None);
        return;
    };
    let pushed = {
        let mut b = q.list.lock().unwrap();
        if is_warm_cutoff() && !build.wanted.load(Ordering::Acquire) {
            false
        } else {
            b.spared.push_back(build.clone());
            BACKLOG.store(b.len(), Ordering::Relaxed);
            true
        }
    };
    if !pushed {
        return;
    }
    build.note_enqueue();
    if let Some(global) = preload_backlog_slot() {
        if std::ptr::eq(q, global) {
            ensure_backlog_workers(global, backlog_target());
        }
    }
    q.cv.notify_one();
}

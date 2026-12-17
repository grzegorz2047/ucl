//! Whether the title stands still in a PC call or in a bind's wait, so that builds ahead do not hold it up longer.
use super::*;

/// binds waiting right now for a pipeline still being built (`title_held`)
static HELD: AtomicUsize = AtomicUsize::new(0);

/// Number of title threads currently blocked inside a pipeline bind wait.
pub(super) fn active_bind_waits() -> usize {
    HELD.load(Ordering::Acquire)
}

/// The PC calls of the title's threads (`pc_call`): the ones going on, and how long the ones
/// that ended took since the last frame was shown.
pub(crate) struct PcCalls {
    /// (id, when it began)
    now: Vec<(u64, std::time::Instant)>,
    /// the frames shown when `spent` began to count (`None` before the first observation)
    frame: Option<u64>,
    /// when the latest frame advance was first observed; calls that started earlier are clamped here
    frame_since: Option<std::time::Instant>,
    /// the time of the PC calls that ended since then
    spent: std::time::Duration,
}

impl PcCalls {
    pub(crate) const fn new() -> Self {
        Self { now: Vec::new(), frame: None, frame_since: None, spent: std::time::Duration::ZERO }
    }

    /// `frame` frames have been shown: the calls before the last of them are not this wait's.
    fn at(&mut self, frame: u64, now: std::time::Instant) {
        match self.frame {
            None => self.frame = Some(frame),
            Some(prev) if frame > prev => {
                self.frame = Some(frame);
                self.frame_since = Some(now);
                self.spent = std::time::Duration::ZERO;
            }
            Some(_) => {}
        }
    }

    fn clamp(&self, since: std::time::Instant) -> std::time::Instant {
        self.frame_since.map_or(since, |f| since.max(f))
    }

    pub(crate) fn begin(&mut self, id: u64, frame: u64, now: std::time::Instant) {
        self.at(frame, now);
        self.now.push((id, now));
    }

    pub(crate) fn end(&mut self, id: u64, frame: u64, now: std::time::Instant) {
        self.at(frame, now);
        if let Some(i) = self.now.iter().position(|c| c.0 == id) {
            let (_, since) = self.now.swap_remove(i);
            self.spent += now.saturating_duration_since(self.clamp(since));
        }
    }

    /// Whether a call going on holds the title: the PC calls since the last frame, it included,
    /// have taken `PC_CALL_HOLDS_AFTER`.
    pub(crate) fn holds(&mut self, frame: u64, now: std::time::Instant) -> bool {
        self.at(frame, now);
        let spent = self.spent;
        self.now.iter().any(|(_, since)| spent + now.saturating_duration_since(self.clamp(*since)) >= PC_CALL_HOLDS_AFTER)
    }

    /// Bounded variant of [`Self::holds`] for title `Sleep` stall protection: returns `true` once
    /// an in-flight PC call episode since the last frame has reached `PC_CALL_HOLDS_AFTER` (250 ms)
    /// while remaining strictly below `max_hold` (120 s). Using the longest active call ensures a
    /// newer overlapping call cannot extend a wedged episode past `max_hold`.
    pub(crate) fn holds_bounded(
        &mut self,
        frame: u64,
        now: std::time::Instant,
        max_hold: std::time::Duration,
    ) -> bool {
        self.at(frame, now);
        let Some(longest) = self
            .now
            .iter()
            .map(|(_, since)| self.spent.saturating_add(now.saturating_duration_since(self.clamp(*since))))
            .max()
        else {
            return false;
        };
        longest >= PC_CALL_HOLDS_AFTER && longest < max_hold
    }
}

static PC_CALLS: Mutex<PcCalls> = Mutex::new(PcCalls::new());
/// Number of currently active `PcCall` guards; enables a lock-free idle fast path in
/// `held_by_pc_call()` and `pc_call_stall_held()`.
static ACTIVE_PC_CALLS: AtomicUsize = AtomicUsize::new(0);
/// From this much time in PC calls since the last frame on, a PC call holds the title: the
/// console's calls return at once.
pub(crate) const PC_CALL_HOLDS_AFTER: std::time::Duration = std::time::Duration::from_millis(250);

/// Whether one of the title's threads is currently blocked inside a genuine PSO compilation wait
/// (`Held`). Lock-free fast path used by `kernelx::Sleep` for unbounded shader-compile pauses.
pub fn pso_held() -> bool {
    HELD.load(Ordering::Acquire) != 0
}

/// Whether one of the title's threads is held where a console title never waits: a bind is
/// waiting for a pipeline still being built, or a PC call is going on after such calls have
/// kept the title's threads for long (`pc_call`).
pub fn title_held() -> bool {
    pso_held() || held_by_pc_call()
}

fn held_by_pc_call() -> bool {
    if ACTIVE_PC_CALLS.load(Ordering::Acquire) == 0 {
        return false;
    }
    PC_CALLS.lock().unwrap().holds(super::super::present::presents(), std::time::Instant::now())
}

/// Whether a non-PSO `PcCall` has held the title for `>= PC_CALL_HOLDS_AFTER` (250 ms) while
/// staying strictly below `max_hold` (`present::STALL_HOLD_MAX_MS`). Lock-free when idle.
pub fn pc_call_stall_held(max_hold: std::time::Duration) -> bool {
    if ACTIVE_PC_CALLS.load(Ordering::Acquire) == 0 {
        return false;
    }
    PC_CALLS.lock().unwrap().holds_bounded(
        super::super::present::presents(),
        std::time::Instant::now(),
        max_hold,
    )
}

/// A call of the title into D3D12 that UCL or the PC's driver can keep for long where the
/// console's takes no time: a submission (UCL's uploads and tile mappings before the lists, the
/// driver's compiling in them), a texture's placement, a pipeline built in the call. While it
/// lasts the title is held (`title_held` / bounded `pc_call_stall_held`), once the PC calls since
/// the last frame shown, this one included, have taken `PC_CALL_HOLDS_AFTER`: one long call, or
/// many short ones in a row (a retail title placed 16 384 textures in 29 s without a frame,
/// 1 - 50 ms each). A title that shows its frames is not held by its submissions.
pub struct PcCall(u64);

pub fn pc_call() -> PcCall {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut g = PC_CALLS.lock().unwrap();
    g.begin(id, super::super::present::presents(), std::time::Instant::now());
    ACTIVE_PC_CALLS.fetch_add(1, Ordering::Release);
    PcCall(id)
}

impl Drop for PcCall {
    fn drop(&mut self) {
        let mut g = PC_CALLS.lock().unwrap();
        g.end(self.0, super::super::present::presents(), std::time::Instant::now());
        ACTIVE_PC_CALLS.fetch_sub(1, Ordering::Release);
    }
}

/// Whether this thread is building a pipeline for `build` (a worker, not one of the title's).
pub(in crate::hle::d3d12x) fn building_here() -> bool {
    BUILDING.with(|b| b.borrow().is_some())
}

/// A bind's wait for a pipeline still being built (`pso_held` / `title_held`).
pub(super) struct Held;

impl Held {
    pub(super) fn new() -> Held {
        HELD.fetch_add(1, Ordering::AcqRel);
        Held
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        HELD.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn pc_calls_holds_bounded_engages_at_250ms_and_caps_at_max_hold() {
        let mut calls = PcCalls::new();
        let t0 = Instant::now();
        let cap = Duration::from_secs(120);

        assert!(!calls.holds_bounded(1, t0, cap));

        // Active call below 250 ms does not hold.
        calls.begin(1, 1, t0);
        assert!(!calls.holds_bounded(1, t0 + PC_CALL_HOLDS_AFTER - Duration::from_millis(1), cap));
        // Engages at exactly 250 ms and remains active up to 120 s - 1 ms.
        assert!(calls.holds_bounded(1, t0 + PC_CALL_HOLDS_AFTER, cap));
        assert!(calls.holds_bounded(1, t0 + cap - Duration::from_millis(1), cap));
        // Releases cleanly at >= 120 s so a wedged non-PSO PC call never freezes title Sleep forever.
        assert!(!calls.holds_bounded(1, t0 + cap, cap));
        assert!(!calls.holds_bounded(1, t0 + cap + Duration::from_secs(60), cap));

        // A second overlapping call started after the cap cannot defeat the 120 s episode ceiling.
        calls.begin(2, 1, t0 + cap + Duration::from_secs(1));
        assert!(!calls.holds_bounded(1, t0 + cap + Duration::from_secs(2), cap));

        // Advancing to a new frame clamps active calls and starts a fresh bounded episode.
        let t_next = t0 + cap + Duration::from_secs(10);
        assert!(!calls.holds_bounded(2, t_next, cap));
        assert!(calls.holds_bounded(2, t_next + PC_CALL_HOLDS_AFTER, cap));
        calls.end(1, 2, t_next + PC_CALL_HOLDS_AFTER);
        calls.end(2, 2, t_next + PC_CALL_HOLDS_AFTER);
        assert!(!calls.holds_bounded(2, t_next + PC_CALL_HOLDS_AFTER, cap));
    }

    #[test]
    fn pso_held_only_tracks_pipeline_bind_waits_not_pc_calls() {
        let before = active_bind_waits();
        let _pc = pc_call();
        assert_eq!(active_bind_waits(), before, "non-PSO PcCall must never touch HELD bind-wait count");
        {
            let _bind_wait = Held::new();
            assert!(active_bind_waits() > before);
            assert!(pso_held(), "Held bind wait must set pso_held()");
            assert!(title_held());
        }
        assert_eq!(pso_held(), active_bind_waits() != 0);
    }
}

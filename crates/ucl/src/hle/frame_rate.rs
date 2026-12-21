//! Frame rate measured from successful presents and elapsed wall time.

use std::time::{Duration, Instant};

pub(super) struct FrameRate {
    pub(super) sampled_at: Instant,
    presented: u64,
    fps: f64,
}

impl FrameRate {
    pub(super) fn new(now: Instant, presented: u64) -> Self {
        Self {
            sampled_at: now,
            presented,
            fps: 0.0,
        }
    }

    pub(super) fn sample(&mut self, now: Instant, presented: u64) -> f64 {
        let elapsed = now.duration_since(self.sampled_at);
        if elapsed >= Duration::from_secs(1) {
            self.fps = presented.saturating_sub(self.presented) as f64 / elapsed.as_secs_f64();
            self.sampled_at = now;
            self.presented = presented;
        }
        self.fps
    }
}

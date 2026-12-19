//! Wall-clock attribution for hot and consumer write-watch. Only one caller
//! window is measured. Pool elapsed_ns is the caller's batch time, whereas
//! serial elapsed_ns is the sum of serial GetWriteWatch call times.
use super::WatchMeasurement;
use std::sync::{Mutex, OnceLock};

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_WATCH_PHASES").as_deref() == Ok("1"))
}

#[derive(Default, Clone, Copy)]
pub(super) struct Lane {
    wall: u64,
    scan: u64,
    calls: u64,
    batches: u64,
    helpers: u64,
    runs: u64,
    bytes: u64,
    dirty: u64,
}
impl Lane {
    pub(super) fn sample(
        wall: std::time::Duration,
        m: &WatchMeasurement,
        runs: usize,
        bytes: usize,
        dirty: usize,
        previous: Lane,
    ) -> Self {
        Self {
            wall: ns(wall),
            scan: m.elapsed_ns.saturating_sub(previous.scan),
            calls: m.calls.saturating_sub(previous.calls),
            batches: m.pooled.saturating_sub(previous.batches),
            helpers: m.helpers.saturating_sub(previous.helpers),
            runs: runs as u64,
            bytes: bytes as u64,
            dirty: dirty as u64,
        }
    }
    fn add(&mut self, other: Lane) {
        self.wall += other.wall;
        self.scan += other.scan;
        self.calls += other.calls;
        self.batches += other.batches;
        self.helpers += other.helpers;
        self.runs += other.runs;
        self.bytes += other.bytes;
        self.dirty += other.dirty;
    }
}
fn ns(d: std::time::Duration) -> u64 {
    d.as_nanos().min(u128::from(u64::MAX)) as u64
}

#[derive(Default)]
struct Window {
    n: u64,
    first_frame: u64,
    wall: u64,
    reads: u64,
    cold_work: u64,
    hot: Lane,
    cold: Lane,
}
impl Window {
    fn push(
        &mut self,
        frame: u64,
        watch: u64,
        reads: usize,
        hot: Lane,
        cold: Lane,
    ) -> Option<Self> {
        if self.n == 0 {
            self.first_frame = frame;
        }
        self.n += 1;
        self.wall += watch;
        self.reads += reads as u64;
        self.cold_work += u64::from(cold.runs != 0);
        self.hot.add(hot);
        self.cold.add(cold);
        (self.n == 64).then(|| std::mem::take(self))
    }
}
pub(super) fn record(frame: u64, watch: std::time::Duration, reads: usize, hot: Lane, cold: Lane) {
    static TOTALS: OnceLock<Mutex<Window>> = OnceLock::new();
    let row = TOTALS
        .get_or_init(|| Mutex::new(Window::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(frame, ns(watch), reads, hot, cold);
    if let Some(w) = row {
        let h = w.hot;
        let c = w.cold;
        crate::xlog_info!(
            "watch phases: frames={}..{} looks={} reads={} cold_work={} watch_ns={} hot_ns={} hot_scan={} hot_calls={} hot_pool={} hot_helpers={} hot_runs={} hot_bytes={} hot_dirty={} cold_ns={} cold_scan={} cold_calls={} cold_pool={} cold_helpers={} cold_runs={} cold_bytes={} cold_dirty={}",
            w.first_frame,frame,w.n,w.reads,w.cold_work,w.wall,
            h.wall,h.scan,h.calls,h.batches,h.helpers,h.runs,h.bytes,h.dirty,
            c.wall,c.scan,c.calls,c.batches,c.helpers,c.runs,c.bytes,c.dirty
        );
    }
}

#[cfg(all(test, feature = "t-d3d12x-sparse"))]
mod tests {
    use super::*;
    use std::time::Duration;
    #[test]
    fn watch_phases_attribution_survives_empty_cold_and_worker_changes() {
        let mut m = WatchMeasurement::default();
        m.calls = 15;
        m.elapsed_ns = 52;
        m.pooled = 1;
        m.helpers = 2;
        let hot = Lane::sample(Duration::from_nanos(80), &m, 13, 4096, 7, Lane::default());
        let empty = Lane::sample(Duration::from_nanos(7), &m, 0, 0, 0, hot);
        assert_eq!(
            (
                empty.wall,
                empty.scan,
                empty.calls,
                empty.batches,
                empty.helpers
            ),
            (7, 0, 0, 0, 0)
        );
        m.calls += 6;
        m.elapsed_ns += 40;
        m.pooled += 1;
        m.helpers += 1;
        let cold = Lane::sample(Duration::from_nanos(50), &m, 6, 1024, 2, hot);
        assert_eq!(
            (cold.wall, cold.scan, cold.calls, cold.batches, cold.helpers),
            (50, 40, 6, 1, 1)
        );
        let mut w = Window::default();
        for n in 0..63 {
            assert!(w
                .push(500 + n, 140, 11, hot, if n % 2 == 0 { cold } else { empty })
                .is_none());
        }
        let out = w.push(599, 140, 11, hot, empty).unwrap();
        assert_eq!(
            (out.n, out.first_frame, out.cold_work, out.wall, out.reads),
            (64, 500, 32, 8960, 704)
        );
        assert_eq!(
            (
                out.hot.dirty,
                out.hot.batches,
                out.cold.dirty,
                out.cold.batches
            ),
            (448, 64, 64, 32)
        );
        assert_eq!(out.hot.scan + out.cold.scan, 64 * 52 + 32 * 40);
        assert!(w.push(610, 100, 0, hot, empty).is_none());
        assert_eq!(
            (w.first_frame, w.n, w.wall, w.reads, w.cold_work),
            (610, 1, 100, 0, 0)
        );
    }
}

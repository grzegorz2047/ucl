//! Automatic stall watchdog shared by D3D12 and D3D11 titles.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Api {
    D3D12,
    D3D11,
}

/// Frames presented so far for the active graphics API.
/// D3D12 follows UCL `PresentX` calls; D3D11 follows `era_winrt::note_present()`.
pub fn frames_shown(api: Api) -> u64 {
    match api {
        Api::D3D12 => crate::hle::d3d12x::present::activity().0,
        Api::D3D11 => crate::hle::era_winrt::presented(),
    }
}

/// Draws issued so far for the active graphics API (D3D12 includes executed `DRAWS_PC`).
pub fn draws_shown(api: Api) -> u64 {
    match api {
        Api::D3D12 => crate::hle::d3d12x::bind::draws_including_pc(),
        Api::D3D11 => crate::hle::d3d11x::stall_activity().0,
    }
}

pub const FRAME_TIMES_DEFAULT_MS: u64 = 33;
pub const FRAME_TIMES_SUMMARY_EVERY: u64 = 600;

// Fixed-size histogram: zero heap growth and O(1) insert inside Present.
// Precision: 0.1 ms in [0, 200 ms), 1 ms in [200, 2000 ms), 10 ms in [2000, 10000 ms),
// overflow bucket reported at 10000 ms.
const HIST_B0: usize = 2000; // 0..200 ms @ 100 us
const HIST_B1: usize = 1800; // 200..2000 ms @ 1000 us
const HIST_B2: usize = 800; // 2000..10000 ms @ 10000 us
const HIST_LEN: usize = HIST_B0 + HIST_B1 + HIST_B2 + 1;

static FRAME_TIMES_ACTIVE: AtomicBool = AtomicBool::new(false);
static FRAME_TIMES_START: OnceLock<Instant> = OnceLock::new();
static FRAME_TIMES_STATE: Mutex<Option<FrameTimeRecorder>> = Mutex::new(None);

/// Parse `UCL_FRAME_TIMES`: `1` means `33 ms`, `0`/empty/invalid means disabled.
pub fn parse_frame_times_ms(val: &str) -> Option<u64> {
    match val.trim().parse::<u64>() {
        Ok(0) | Err(_) => None,
        Ok(1) => Some(FRAME_TIMES_DEFAULT_MS),
        Ok(ms) => Some(ms),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LongFrame {
    pub frame: u64,
    pub dt_us: u64,
    pub draws: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameTimeSummary {
    pub count: u64,
    pub gaps: u64,
    pub median_us: u64,
    pub p90_us: u64,
    pub p99_us: u64,
    pub over_25ms: u64,
    pub over_33ms: u64,
    pub over_50ms: u64,
}

fn hist_bucket(dt_us: u64) -> usize {
    if dt_us < 200_000 {
        (dt_us / 100) as usize
    } else if dt_us < 2_000_000 {
        HIST_B0 + ((dt_us - 200_000) / 1_000) as usize
    } else if dt_us < 10_000_000 {
        HIST_B0 + HIST_B1 + ((dt_us - 2_000_000) / 10_000) as usize
    } else {
        HIST_LEN - 1
    }
}

fn hist_bucket_us(idx: usize) -> u64 {
    if idx < HIST_B0 {
        idx as u64 * 100
    } else if idx < HIST_B0 + HIST_B1 {
        200_000 + (idx - HIST_B0) as u64 * 1_000
    } else if idx < HIST_B0 + HIST_B1 + HIST_B2 {
        2_000_000 + (idx - HIST_B0 - HIST_B1) as u64 * 10_000
    } else {
        10_000_000
    }
}

struct WindowCounts {
    hist: Box<[u64; HIST_LEN]>,
    count: u64,
    over_25ms: u64,
    over_33ms: u64,
    over_50ms: u64,
}

impl WindowCounts {
    fn new() -> Self {
        Self {
            hist: Box::new([0u64; HIST_LEN]),
            count: 0,
            over_25ms: 0,
            over_33ms: 0,
            over_50ms: 0,
        }
    }

    fn push(&mut self, dt_us: u64) {
        self.count += 1;
        if dt_us > 25_000 {
            self.over_25ms += 1;
        }
        if dt_us > 33_000 {
            self.over_33ms += 1;
        }
        if dt_us > 50_000 {
            self.over_50ms += 1;
        }
        self.hist[hist_bucket(dt_us)] += 1;
    }

    fn quantile_us(&self, rank_0based: u64) -> u64 {
        let mut seen = 0u64;
        for (idx, &n) in self.hist.iter().enumerate() {
            if n == 0 {
                continue;
            }
            seen += n;
            if seen > rank_0based {
                return hist_bucket_us(idx);
            }
        }
        0
    }

    fn summarize(&self) -> Option<FrameTimeSummary> {
        if self.count == 0 {
            return None;
        }
        let n = self.count;
        let median_us = if n % 2 == 0 {
            (self.quantile_us(n / 2 - 1) + self.quantile_us(n / 2)) / 2
        } else {
            self.quantile_us(n / 2)
        };
        let p90_us = self.quantile_us(((n - 1) * 90) / 100);
        let p99_us = self.quantile_us(((n - 1) * 99) / 100);
        Some(FrameTimeSummary {
            count: n,
            gaps: 0,
            median_us,
            p90_us,
            p99_us,
            over_25ms: self.over_25ms,
            over_33ms: self.over_33ms,
            over_50ms: self.over_50ms,
        })
    }

    fn clear(&mut self) {
        self.hist.fill(0);
        self.count = 0;
        self.over_25ms = 0;
        self.over_33ms = 0;
        self.over_50ms = 0;
    }
}

/// Pure frame-time collector; takes frame ID, monotonic timestamp, and draw count.
/// Uses bounded fixed-size histograms (0.1 ms < 200 ms, 1 ms < 2 s, 10 ms < 10 s).
pub struct FrameTimeRecorder {
    threshold_us: u64,
    prev: Option<(u64, u64, u64)>, // (frame, now_us, draws)
    gaps: u64,
    logged_at_count: u64,
    total: WindowCounts,
    window: WindowCounts,
}

impl FrameTimeRecorder {
    pub fn new(threshold_ms: u64) -> Self {
        Self {
            threshold_us: threshold_ms.saturating_mul(1000),
            prev: None,
            gaps: 0,
            logged_at_count: 0,
            total: WindowCounts::new(),
            window: WindowCounts::new(),
        }
    }

    /// Record one presented frame. Ignores late or duplicate frame IDs without rewinding `prev`.
    /// On a forward gap (`frame > prev + 1`), rebaselines without recording a multi-frame interval.
    /// Returns a long-frame record when `dt` exceeds the threshold and a `(total, window)`
    /// summary every `FRAME_TIMES_SUMMARY_EVERY` intervals.
    pub fn record(
        &mut self,
        frame: u64,
        now_us: u64,
        draws: u64,
    ) -> (Option<LongFrame>, Option<(FrameTimeSummary, FrameTimeSummary)>) {
        let Some((prev_frame, prev_us, prev_draws)) = self.prev else {
            self.prev = Some((frame, now_us, draws));
            return (None, None);
        };
        if frame <= prev_frame {
            return (None, None);
        }
        if frame > prev_frame.saturating_add(1) {
            self.gaps += 1;
            self.prev = Some((frame, now_us, draws));
            return (None, None);
        }
        let dt_us = now_us.saturating_sub(prev_us);
        let frame_draws = draws.saturating_sub(prev_draws);
        self.prev = Some((frame, now_us, draws));
        self.total.push(dt_us);
        self.window.push(dt_us);
        let long = (dt_us > self.threshold_us).then_some(LongFrame {
            frame,
            dt_us,
            draws: frame_draws,
        });
        let summary = if self.window.count >= FRAME_TIMES_SUMMARY_EVERY {
            let pair = self.total_summary().zip(self.window.summarize());
            self.logged_at_count = self.total.count;
            self.window.clear();
            pair
        } else {
            None
        };
        (long, summary)
    }

    /// Emit the final total summary once if intervals have arrived since the last summary.
    pub fn flush_summary(&mut self) -> Option<FrameTimeSummary> {
        if self.total.count == 0 || self.total.count == self.logged_at_count {
            return None;
        }
        self.logged_at_count = self.total.count;
        self.total_summary()
    }

    pub fn total_summary(&self) -> Option<FrameTimeSummary> {
        self.total.summarize().map(|mut s| {
            s.gaps = self.gaps;
            s
        })
    }
}

pub fn format_long_frame(lf: &LongFrame) -> String {
    format!(
        "frame time long: frame={}, dt={:.2}ms, draws={}",
        lf.frame,
        lf.dt_us as f64 / 1000.0,
        lf.draws
    )
}

pub fn format_frame_time_summary(label: &str, s: &FrameTimeSummary) -> String {
    if s.gaps > 0 {
        format!(
            "frame times ({label}, n={}): median={:.2}ms, p90={:.2}ms, p99={:.2}ms, >25ms={}, >33ms={}, >50ms={}, gaps={}",
            s.count,
            s.median_us as f64 / 1000.0,
            s.p90_us as f64 / 1000.0,
            s.p99_us as f64 / 1000.0,
            s.over_25ms,
            s.over_33ms,
            s.over_50ms,
            s.gaps
        )
    } else {
        format!(
            "frame times ({label}, n={}): median={:.2}ms, p90={:.2}ms, p99={:.2}ms, >25ms={}, >33ms={}, >50ms={}",
            s.count,
            s.median_us as f64 / 1000.0,
            s.p90_us as f64 / 1000.0,
            s.p99_us as f64 / 1000.0,
            s.over_25ms,
            s.over_33ms,
            s.over_50ms
        )
    }
}

fn init_frame_times(api: Api) {
    let Some(threshold_ms) = std::env::var("UCL_FRAME_TIMES")
        .ok()
        .and_then(|v| parse_frame_times_ms(&v))
    else {
        return;
    };
    let _ = FRAME_TIMES_START.set(Instant::now());
    if let Ok(mut guard) = FRAME_TIMES_STATE.lock() {
        *guard = Some(FrameTimeRecorder::new(threshold_ms));
    }
    FRAME_TIMES_ACTIVE.store(true, Ordering::Release);
    crate::xlog_info!(
        "frame times: enabled (api={api:?}, threshold={threshold_ms}ms, summary_every={FRAME_TIMES_SUMMARY_EVERY}, hist=0.1ms<200ms/1ms<2s/10ms<10s)"
    );
}

/// Record a presented frame with its actual increment ID when `UCL_FRAME_TIMES` is enabled.
/// Single relaxed load when off.
#[inline]
pub fn note_frame(api: Api, frame: u64) {
    if !FRAME_TIMES_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    record_frame_slow(api, frame);
}

#[cold]
fn record_frame_slow(api: Api, frame: u64) {
    let Some(start) = FRAME_TIMES_START.get() else {
        return;
    };
    // Lock before sampling timestamp and draws so concurrent callers cannot record out of order.
    let (long, summary) = {
        let Ok(mut guard) = FRAME_TIMES_STATE.lock() else {
            return;
        };
        let Some(rec) = guard.as_mut() else {
            return;
        };
        let now_us = start.elapsed().as_micros() as u64;
        let draws = draws_shown(api);
        rec.record(frame, now_us, draws)
    };
    if let Some(lf) = long {
        crate::xlog_info!("{}", format_long_frame(&lf));
    }
    if let Some((total, window)) = summary {
        crate::xlog_info!("{}", format_frame_time_summary("total", &total));
        crate::xlog_info!("{}", format_frame_time_summary("last600", &window));
    }
}

/// Log the final cumulative frame-time summary once on exit if any new intervals were recorded.
pub fn log_frame_times_summary() {
    if !FRAME_TIMES_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let summary = FRAME_TIMES_STATE
        .lock()
        .ok()
        .and_then(|mut g| g.as_mut().and_then(|r| r.flush_summary()));
    if let Some(s) = summary {
        crate::xlog_info!("{}", format_frame_time_summary("total", &s));
        crate::log::flush();
    }
}

pub const INITIAL_STALL_MS: u64 = 30_000;
pub const RUNTIME_STALL_MS: u64 = 15_000;
const POLL_MS: u64 = 500;

pub const PAUSE_MIN_FRAMES: u64 = 120;
pub const PAUSE_MAX_SAMPLES: usize = 3;
pub const PAUSE_SAMPLE_GAP_MS: u64 = 150;
pub const PAUSE_CAP_MS: u64 = 10_000;
pub const PAUSE_MAX_REPORTS: usize = 8;
pub const PAUSE_DEFAULT_MS: u64 = 250;
const PAUSE_POLL_MS: u64 = 10;

/// Parse `UCL_PAUSE_TRACE`: `1` means `250 ms`, `0`/empty/invalid means disabled.
pub fn parse_pause_trace_ms(val: &str) -> Option<u64> {
    let trimmed = val.trim();
    match trimmed.parse::<u64>() {
        Ok(0) | Err(_) => None,
        Ok(1) => Some(PAUSE_DEFAULT_MS),
        Ok(ms) => Some(ms),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauseAction {
    None,
    TakeSample {
        sample_index: usize,
    },
    EmitReport {
        began_ms: u64,
        duration_ms: u64,
        ongoing: bool,
        report_number: usize,
        limit_reached: bool,
    },
}

/// Pure state machine for `UCL_PAUSE_TRACE`; takes time and frame count as arguments.
pub struct PauseTracker {
    threshold_ms: u64,
    last_presents: u64,
    last_progress_ms: u64,
    samples_taken: usize,
    last_sample_ms: u64,
    capped_reported: bool,
    reports_sent: usize,
}

impl PauseTracker {
    pub fn new(threshold_ms: u64, initial_presents: u64, now_ms: u64) -> Self {
        Self {
            threshold_ms,
            last_presents: initial_presents,
            last_progress_ms: now_ms,
            samples_taken: 0,
            last_sample_ms: 0,
            capped_reported: false,
            reports_sent: 0,
        }
    }

    pub fn poll(&mut self, now_ms: u64, presents: u64, menu_open: bool) -> PauseAction {
        if self.reports_sent >= PAUSE_MAX_REPORTS {
            return PauseAction::None;
        }
        if menu_open {
            self.last_presents = presents;
            self.last_progress_ms = now_ms;
            self.samples_taken = 0;
            self.last_sample_ms = 0;
            self.capped_reported = false;
            return PauseAction::None;
        }
        if presents != self.last_presents {
            let began_ms = self.last_progress_ms;
            let duration_ms = now_ms.saturating_sub(began_ms);
            let had_samples = self.samples_taken > 0;
            let was_capped = self.capped_reported;
            self.last_presents = presents;
            self.last_progress_ms = now_ms;
            self.samples_taken = 0;
            self.last_sample_ms = 0;
            self.capped_reported = false;
            if had_samples && !was_capped {
                self.reports_sent += 1;
                let limit_reached = self.reports_sent >= PAUSE_MAX_REPORTS;
                return PauseAction::EmitReport {
                    began_ms,
                    duration_ms,
                    ongoing: false,
                    report_number: self.reports_sent,
                    limit_reached,
                };
            }
            return PauseAction::None;
        }
        if presents < PAUSE_MIN_FRAMES {
            return PauseAction::None;
        }
        let elapsed_ms = now_ms.saturating_sub(self.last_progress_ms);
        if elapsed_ms < self.threshold_ms {
            return PauseAction::None;
        }
        if self.samples_taken < PAUSE_MAX_SAMPLES
            && (self.samples_taken == 0
                || now_ms.saturating_sub(self.last_sample_ms) >= PAUSE_SAMPLE_GAP_MS)
        {
            let sample_index = self.samples_taken;
            self.samples_taken += 1;
            self.last_sample_ms = now_ms;
            return PauseAction::TakeSample { sample_index };
        }
        if self.samples_taken > 0 && !self.capped_reported && elapsed_ms >= PAUSE_CAP_MS {
            self.capped_reported = true;
            self.reports_sent += 1;
            let limit_reached = self.reports_sent >= PAUSE_MAX_REPORTS;
            return PauseAction::EmitReport {
                began_ms: self.last_progress_ms,
                duration_ms: elapsed_ms,
                ongoing: true,
                report_number: self.reports_sent,
                limit_reached,
            };
        }
        PauseAction::None
    }
}

struct ThreadAgg {
    tid: u32,
    name: String,
    first_cpu_100ns: Option<u64>,
    last_cpu_100ns: Option<u64>,
    stacks: Vec<(String, usize)>,
}

/// Collects thread samples during a pause and formats one deduplicated report sorted by CPU time.
#[derive(Default)]
pub struct PauseReportBuilder {
    threads: BTreeMap<u32, ThreadAgg>,
}

impl PauseReportBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.threads.clear();
    }

    pub fn add_sample(&mut self, samples: Vec<crate::eh::ThreadSample>) {
        for s in samples {
            let entry = self.threads.entry(s.tid).or_insert_with(|| ThreadAgg {
                tid: s.tid,
                name: String::new(),
                first_cpu_100ns: None,
                last_cpu_100ns: None,
                stacks: Vec::new(),
            });
            if entry.name.is_empty() && !s.name.is_empty() {
                entry.name = s.name;
            }
            if entry.first_cpu_100ns.is_none() {
                entry.first_cpu_100ns = s.cpu_100ns;
            }
            if s.cpu_100ns.is_some() {
                entry.last_cpu_100ns = s.cpu_100ns;
            }
            if let Some((_, count)) = entry.stacks.iter_mut().find(|(st, _)| *st == s.stack) {
                *count += 1;
            } else {
                entry.stacks.push((s.stack, 1));
            }
        }
    }

    pub fn format_report(
        &self,
        cpu_after: &HashMap<u32, u64>,
        began_ms: u64,
        duration_ms: u64,
        ongoing: bool,
        report_number: usize,
    ) -> String {
        let mut rows: Vec<(u64, &ThreadAgg)> = self
            .threads
            .values()
            .map(|t| {
                let after = cpu_after.get(&t.tid).copied().or(t.last_cpu_100ns);
                let delta = match (t.first_cpu_100ns, after) {
                    (Some(a), Some(b)) => b.saturating_sub(a),
                    _ => 0,
                };
                (delta, t)
            })
            .collect();
        rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.tid.cmp(&b.1.tid)));

        let header = if ongoing {
            format!(
                "PAUSE TRACE #{report_number} (ongoing): began={began_ms}ms, duration={duration_ms}ms, threads={}",
                rows.len()
            )
        } else {
            format!(
                "PAUSE TRACE #{report_number}: began={began_ms}ms, duration={duration_ms}ms, threads={}",
                rows.len()
            )
        };
        let mut out = String::from(&header);
        for (cpu_100ns, t) in rows {
            let cpu_ms = cpu_100ns as f64 / 10_000.0;
            if t.stacks.len() == 1 {
                let (stack, count) = &t.stacks[0];
                if *count > 1 {
                    out.push_str(&format!(
                        "\n  thread {} '{}' cpu={cpu_ms:.1}ms [{count}x]: {stack}",
                        t.tid, t.name
                    ));
                } else {
                    out.push_str(&format!(
                        "\n  thread {} '{}' cpu={cpu_ms:.1}ms: {stack}",
                        t.tid, t.name
                    ));
                }
            } else {
                out.push_str(&format!(
                    "\n  thread {} '{}' cpu={cpu_ms:.1}ms:",
                    t.tid, t.name
                ));
                for (stack, count) in &t.stacks {
                    out.push_str(&format!("\n    [{count}x] {stack}"));
                }
            }
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StallEvent {
    None,
    Stalled {
        phase: &'static str,
        idle_secs: u64,
        presents: u64,
    },
    Resumed {
        presents: u64,
    },
}

/// Pure state machine for the stall watchdog; takes time and counters as arguments.
pub struct StallTracker {
    last_presents: u64,
    last_progress_ms: u64,
    reported_stall: bool,
}

impl StallTracker {
    pub fn new(initial_presents: u64, now_ms: u64) -> Self {
        Self {
            last_presents: initial_presents,
            last_progress_ms: now_ms,
            reported_stall: false,
        }
    }

    pub fn idle_secs(&self, now_ms: u64) -> u64 {
        now_ms.saturating_sub(self.last_progress_ms) / 1000
    }

    pub fn poll(&mut self, now_ms: u64, presents: u64, menu_open: bool) -> StallEvent {
        if menu_open {
            self.last_progress_ms = now_ms;
            return StallEvent::None;
        }
        if presents != self.last_presents {
            let resumed = self.reported_stall;
            self.reported_stall = false;
            self.last_presents = presents;
            self.last_progress_ms = now_ms;
            return if resumed {
                StallEvent::Resumed { presents }
            } else {
                StallEvent::None
            };
        }
        // Keep the longer initial threshold until at least one frame has been shown.
        let threshold_ms = if presents == 0 {
            INITIAL_STALL_MS
        } else {
            RUNTIME_STALL_MS
        };
        let elapsed_ms = now_ms.saturating_sub(self.last_progress_ms);
        if !self.reported_stall && elapsed_ms >= threshold_ms {
            self.reported_stall = true;
            let phase = if presents == 0 {
                "initial-loading"
            } else {
                "in-game"
            };
            return StallEvent::Stalled {
                phase,
                idle_secs: elapsed_ms / 1000,
                presents,
            };
        }
        StallEvent::None
    }
}

#[allow(clippy::too_many_arguments)]
fn format_d3d12_telemetry(
    phase: &str,
    elapsed_s: u64,
    presents: u64,
    submits: u64,
    draws: u64,
    dispatches: u64,
    frame_waits: u64,
    frame_timeouts: u64,
    ds_req: u64,
    ds_bytes: u64,
    ds_fail: u64,
    local: u64,
    non_local: u64,
    arenas: usize,
    arenas_made: usize,
    pools: usize,
    pools_mapped: usize,
) -> String {
    format!(
        "phase={phase}, idle={elapsed_s}s, presents={presents}, submits={submits}, draws={draws}, dispatches={dispatches}, frame_waits={frame_waits}/{frame_timeouts} timeouts, DirectStorage={ds_req} req/{} MiB/{ds_fail} fail, VRAM={} MiB local/{} MiB non-local, arenas={}/{} MiB, sparse={}/{} MiB",
        ds_bytes >> 20,
        local >> 20,
        non_local >> 20,
        arenas >> 20,
        arenas_made >> 20,
        pools >> 20,
        pools_mapped >> 20
    )
}

fn format_d3d11_telemetry(
    phase: &str,
    elapsed_s: u64,
    presents: u64,
    draws: u64,
    dispatches: u64,
    dirty_exports: usize,
) -> String {
    format!(
        "phase={phase}, idle={elapsed_s}s, presents={presents}, draws={draws}, dispatches={dispatches}, dirty_exports={dirty_exports}"
    )
}

fn telemetry(api: Api, phase: &str, elapsed_s: u64) -> String {
    match api {
        Api::D3D12 => {
            let (presents, submits) = crate::hle::d3d12x::present::activity();
            let (draws, dispatches) = crate::hle::d3d12x::bind::activity();
            let f = crate::hle::d3d12x::frame::activity();
            let (ds_req, ds_bytes, ds_fail) = crate::hle::dstorage::counters();
            let (local, non_local, _) =
                crate::hle::d3d12x::real::video_memory().unwrap_or((0, 0, 0));
            let (arenas, arenas_made) = crate::hle::d3d12x::vram::arena_bytes();
            let (pools, pools_mapped) = crate::hle::d3d12x::sparse::pool_bytes();
            format_d3d12_telemetry(
                phase,
                elapsed_s,
                presents,
                submits,
                draws,
                dispatches,
                f[0],
                f[1],
                ds_req,
                ds_bytes,
                ds_fail,
                local,
                non_local,
                arenas,
                arenas_made,
                pools,
                pools_mapped,
            )
        }
        Api::D3D11 => {
            let presents = frames_shown(Api::D3D11);
            let (draws, dispatches, dirty_exports) = crate::hle::d3d11x::stall_activity();
            format_d3d11_telemetry(phase, elapsed_s, presents, draws, dispatches, dirty_exports)
        }
    }
}

fn format_hud_line(api: Api, presents: u64, fps: f64, ms: f64, vram_bytes: (u64, u64)) -> String {
    match api {
        Api::D3D12 => {
            let (local, non_local) = vram_bytes;
            if presents == 0 {
                format!("LOADING  |  VRAM {}+{} MB  |  FRAME 0\n", local >> 20, non_local >> 20)
            } else if fps < 0.05 {
                format!(
                    "0.0 FPS (STALLED)  |  VRAM {}+{} MB  |  FRAME {presents}\n",
                    local >> 20,
                    non_local >> 20
                )
            } else {
                format!(
                    "{fps:.1} FPS  |  {ms:.1} MS  |  VRAM {}+{} MB  |  FRAME {presents}\n",
                    local >> 20,
                    non_local >> 20
                )
            }
        }
        Api::D3D11 => {
            if presents == 0 {
                "LOADING  |  FRAME 0\n".to_string()
            } else if fps < 0.05 {
                format!("0.0 FPS (STALLED)  |  FRAME {presents}\n")
            } else {
                format!("{fps:.1} FPS  |  {ms:.1} MS  |  FRAME {presents}\n")
            }
        }
    }
}

/// Start the stall watchdog (unless `UCL_NO_STALL_WATCH` is set) and, independently,
/// `UCL_FRAME_TIMES` and `UCL_PAUSE_TRACE` when enabled.
pub fn start(api: Api) {
    init_frame_times(api);
    start_pause_trace(api);
    if std::env::var_os("UCL_NO_STALL_WATCH").is_some() {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("ucl-stall-watch".into())
        .spawn(move || {
            let start = Instant::now();
            let ps5_root = Path::new("Z:\\data\\homebrew\\PPSA83601");
            let hud_path = ps5_root.join("hud_stats.txt");
            let req_path = ps5_root.join("dump_diag.req");
            let diag_path = ps5_root.join("diag_dump.log");
            let initial_presents = frames_shown(api);
            let mut tracker = StallTracker::new(initial_presents, 0);
            let mut last_fps_presents = initial_presents;
            let mut last_fps_at = start;
            let mut tick: u64 = 0;

            loop {
                std::thread::sleep(Duration::from_millis(POLL_MS));
                tick = tick.wrapping_add(1);
                let now = Instant::now();
                let now_ms = now.duration_since(start).as_millis() as u64;

                // Manual diagnostic dump triggered from the PS5 Touchpad Quick Menu
                if req_path.is_file() {
                    let _ = std::fs::remove_file(&req_path);
                    let summary = telemetry(api, "manual-dump", tracker.idle_secs(now_ms));
                    crate::xlog_warn!("TOUCHPAD DIAG DUMP: {summary}");
                    crate::eh::dump_threads();
                    crate::log::flush();
                    let _ = std::fs::write(
                        &diag_path,
                        format!("TrinityXSX Touchpad Diagnostic Dump\n{summary}\n"),
                    );
                }

                let menu_open = crate::hle::d3d12x::present::title_menu_open();
                let presents = frames_shown(api);

                // Update compact 1-line HUD telemetry every ~1s while game is running
                if !menu_open && tick.is_multiple_of(2) && ps5_root.is_dir() {
                    let dt = now.duration_since(last_fps_at).as_secs_f64();
                    if dt >= 0.9 {
                        let df = presents.saturating_sub(last_fps_presents) as f64;
                        let fps = df / dt;
                        let ms = if fps > 0.05 { 1000.0 / fps } else { 0.0 };
                        let vram = match api {
                            Api::D3D12 => {
                                let (local, non_local, _) =
                                    crate::hle::d3d12x::real::video_memory().unwrap_or((0, 0, 0));
                                (local, non_local)
                            }
                            Api::D3D11 => (0, 0),
                        };
                        let _ = std::fs::write(
                            &hud_path,
                            format_hud_line(api, presents, fps, ms, vram),
                        );
                        last_fps_presents = presents;
                        last_fps_at = now;
                    }
                }

                if menu_open {
                    last_fps_presents = presents;
                    last_fps_at = now;
                }

                match tracker.poll(now_ms, presents, menu_open) {
                    StallEvent::None => {}
                    StallEvent::Resumed { presents } => {
                        crate::xlog_info!("STALL: rendering resumed (presents={presents})");
                    }
                    StallEvent::Stalled {
                        phase,
                        idle_secs,
                        presents: _,
                    } => {
                        let summary = telemetry(api, phase, idle_secs);
                        crate::xlog_warn!("STALL: no new frame ({summary})");
                        crate::eh::dump_threads();
                        crate::log::flush();
                    }
                }
            }
        });
}

fn start_pause_trace(api: Api) {
    let Some(threshold_ms) = std::env::var("UCL_PAUSE_TRACE")
        .ok()
        .and_then(|v| parse_pause_trace_ms(&v))
    else {
        return;
    };
    crate::xlog_info!(
        "pause trace: enabled (threshold={threshold_ms}ms, min_frames={PAUSE_MIN_FRAMES}, samples={PAUSE_MAX_SAMPLES}x{PAUSE_SAMPLE_GAP_MS}ms, cap={PAUSE_CAP_MS}ms, max_reports={PAUSE_MAX_REPORTS})"
    );
    let _ = std::thread::Builder::new()
        .name("ucl-pause-trace".into())
        .spawn(move || {
            let start = Instant::now();
            let mut tracker = PauseTracker::new(threshold_ms, frames_shown(api), 0);
            let mut builder = PauseReportBuilder::new();
            loop {
                std::thread::sleep(Duration::from_millis(PAUSE_POLL_MS));
                let now_ms = start.elapsed().as_millis() as u64;
                let menu_open = crate::hle::d3d12x::present::title_menu_open();
                if menu_open {
                    builder.clear();
                }
                let presents = frames_shown(api);
                match tracker.poll(now_ms, presents, menu_open) {
                    PauseAction::None => {}
                    PauseAction::TakeSample { sample_index: _ } => {
                        builder.add_sample(crate::eh::capture_threads());
                    }
                    PauseAction::EmitReport {
                        began_ms,
                        duration_ms,
                        ongoing,
                        report_number,
                        limit_reached,
                    } => {
                        let cpu_after = crate::eh::capture_thread_cpu_times();
                        let report = builder.format_report(
                            &cpu_after,
                            began_ms,
                            duration_ms,
                            ongoing,
                            report_number,
                        );
                        builder.clear();
                        crate::xlog_warn!("{report}");
                        if limit_reached {
                            crate::xlog_info!(
                                "pause trace: reached limit of {PAUSE_MAX_REPORTS} reports; stopping"
                            );
                            crate::log::flush();
                            break;
                        }
                        crate::log::flush();
                    }
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_stall_keeps_long_threshold() {
        let mut t = StallTracker::new(0, 0);
        assert_eq!(t.poll(15_000, 0, false), StallEvent::None);
        assert_eq!(t.poll(29_999, 0, false), StallEvent::None);
        assert_eq!(
            t.poll(30_000, 0, false),
            StallEvent::Stalled {
                phase: "initial-loading",
                idle_secs: 30,
                presents: 0,
            }
        );
        assert_eq!(t.poll(45_000, 0, false), StallEvent::None);
    }

    #[test]
    fn runtime_stall_resumes_and_reports_again() {
        let mut t = StallTracker::new(0, 0);
        assert_eq!(t.poll(1_000, 1, false), StallEvent::None);
        assert_eq!(t.poll(15_999, 1, false), StallEvent::None);
        assert_eq!(
            t.poll(16_000, 1, false),
            StallEvent::Stalled {
                phase: "in-game",
                idle_secs: 15,
                presents: 1,
            }
        );
        assert_eq!(
            t.poll(16_500, 2, false),
            StallEvent::Resumed { presents: 2 }
        );
        assert_eq!(t.poll(31_499, 2, false), StallEvent::None);
        assert_eq!(
            t.poll(31_500, 2, false),
            StallEvent::Stalled {
                phase: "in-game",
                idle_secs: 15,
                presents: 2,
            }
        );
    }

    #[test]
    fn menu_open_resets_idle_timer() {
        let mut t = StallTracker::new(5, 0);
        assert_eq!(t.poll(14_000, 5, false), StallEvent::None);
        assert_eq!(t.poll(20_000, 5, true), StallEvent::None);
        assert_eq!(t.poll(34_999, 5, false), StallEvent::None);
        assert_eq!(
            t.poll(35_000, 5, false),
            StallEvent::Stalled {
                phase: "in-game",
                idle_secs: 15,
                presents: 5,
            }
        );
    }

    #[test]
    fn d3d12_and_d3d11_telemetry_formats() {
        let s12 = format_d3d12_telemetry(
            "in-game",
            15,
            10,
            20,
            30,
            4,
            5,
            1,
            2,
            3 << 20,
            0,
            100 << 20,
            50 << 20,
            64 << 20,
            128 << 20,
            32 << 20,
            16 << 20,
        );
        assert_eq!(
            s12,
            "phase=in-game, idle=15s, presents=10, submits=20, draws=30, dispatches=4, frame_waits=5/1 timeouts, DirectStorage=2 req/3 MiB/0 fail, VRAM=100 MiB local/50 MiB non-local, arenas=64/128 MiB, sparse=32/16 MiB"
        );
        let s11 = format_d3d11_telemetry("initial-loading", 30, 0, 12, 3, 2);
        assert_eq!(
            s11,
            "phase=initial-loading, idle=30s, presents=0, draws=12, dispatches=3, dirty_exports=2"
        );
        assert!(!s11.contains("submits="));
        assert!(!s11.contains("VRAM="));
        assert!(!s11.contains("DirectStorage="));
    }

    #[test]
    fn hud_line_omits_vram_for_d3d11() {
        assert_eq!(
            format_hud_line(Api::D3D12, 0, 0.0, 0.0, (10 << 20, 20 << 20)),
            "LOADING  |  VRAM 10+20 MB  |  FRAME 0\n"
        );
        assert_eq!(
            format_hud_line(Api::D3D12, 42, 0.0, 0.0, (10 << 20, 20 << 20)),
            "0.0 FPS (STALLED)  |  VRAM 10+20 MB  |  FRAME 42\n"
        );
        assert_eq!(
            format_hud_line(Api::D3D12, 42, 60.0, 16.7, (10 << 20, 20 << 20)),
            "60.0 FPS  |  16.7 MS  |  VRAM 10+20 MB  |  FRAME 42\n"
        );
        assert_eq!(
            format_hud_line(Api::D3D11, 0, 0.0, 0.0, (0, 0)),
            "LOADING  |  FRAME 0\n"
        );
        assert_eq!(
            format_hud_line(Api::D3D11, 42, 0.0, 0.0, (0, 0)),
            "0.0 FPS (STALLED)  |  FRAME 42\n"
        );
        assert_eq!(
            format_hud_line(Api::D3D11, 42, 60.0, 16.7, (0, 0)),
            "60.0 FPS  |  16.7 MS  |  FRAME 42\n"
        );
    }

    #[test]
    fn pause_trace_parser() {
        assert_eq!(parse_pause_trace_ms(""), None);
        assert_eq!(parse_pause_trace_ms("0"), None);
        assert_eq!(parse_pause_trace_ms("abc"), None);
        assert_eq!(parse_pause_trace_ms("1"), Some(250));
        assert_eq!(parse_pause_trace_ms(" 1 "), Some(250));
        assert_eq!(parse_pause_trace_ms("500"), Some(500));
    }

    #[test]
    fn pause_tracker_waits_for_min_frames() {
        let mut t = PauseTracker::new(250, 0, 0);
        assert_eq!(t.poll(100, 119, false), PauseAction::None);
        assert_eq!(t.poll(10_000, 119, false), PauseAction::None);
        assert_eq!(t.poll(10_100, 120, false), PauseAction::None);
        assert_eq!(t.poll(10_349, 120, false), PauseAction::None);
        assert_eq!(
            t.poll(10_350, 120, false),
            PauseAction::TakeSample { sample_index: 0 }
        );
    }

    #[test]
    fn pause_tracker_takes_three_samples_and_reports_on_resume() {
        let mut t = PauseTracker::new(250, 120, 1_000);
        assert_eq!(t.poll(1_249, 120, false), PauseAction::None);
        assert_eq!(
            t.poll(1_250, 120, false),
            PauseAction::TakeSample { sample_index: 0 }
        );
        assert_eq!(t.poll(1_399, 120, false), PauseAction::None);
        assert_eq!(
            t.poll(1_400, 120, false),
            PauseAction::TakeSample { sample_index: 1 }
        );
        assert_eq!(t.poll(1_549, 120, false), PauseAction::None);
        assert_eq!(
            t.poll(1_550, 120, false),
            PauseAction::TakeSample { sample_index: 2 }
        );
        assert_eq!(t.poll(1_800, 120, false), PauseAction::None);
        assert_eq!(
            t.poll(2_000, 121, false),
            PauseAction::EmitReport {
                began_ms: 1_000,
                duration_ms: 1_000,
                ongoing: false,
                report_number: 1,
                limit_reached: false,
            }
        );
    }

    #[test]
    fn pause_tracker_short_pause_after_one_sample() {
        let mut t = PauseTracker::new(250, 120, 1_000);
        assert_eq!(
            t.poll(1_250, 120, false),
            PauseAction::TakeSample { sample_index: 0 }
        );
        assert_eq!(
            t.poll(1_300, 121, false),
            PauseAction::EmitReport {
                began_ms: 1_000,
                duration_ms: 300,
                ongoing: false,
                report_number: 1,
                limit_reached: false,
            }
        );
    }

    #[test]
    fn pause_tracker_caps_ongoing_pause_once_and_limits_reports() {
        let mut t = PauseTracker::new(250, 120, 0);
        assert_eq!(
            t.poll(250, 120, false),
            PauseAction::TakeSample { sample_index: 0 }
        );
        assert_eq!(
            t.poll(400, 120, false),
            PauseAction::TakeSample { sample_index: 1 }
        );
        assert_eq!(
            t.poll(550, 120, false),
            PauseAction::TakeSample { sample_index: 2 }
        );
        assert_eq!(t.poll(9_999, 120, false), PauseAction::None);
        assert_eq!(
            t.poll(10_000, 120, false),
            PauseAction::EmitReport {
                began_ms: 0,
                duration_ms: 10_000,
                ongoing: true,
                report_number: 1,
                limit_reached: false,
            }
        );
        assert_eq!(t.poll(12_000, 120, false), PauseAction::None);
        assert_eq!(t.poll(12_010, 121, false), PauseAction::None);

        let mut now = 12_010;
        let mut presents = 121;
        for report in 2..=PAUSE_MAX_REPORTS {
            assert_eq!(
                t.poll(now + 250, presents, false),
                PauseAction::TakeSample { sample_index: 0 }
            );
            presents += 1;
            let act = t.poll(now + 300, presents, false);
            assert_eq!(
                act,
                PauseAction::EmitReport {
                    began_ms: now,
                    duration_ms: 300,
                    ongoing: false,
                    report_number: report,
                    limit_reached: report == PAUSE_MAX_REPORTS,
                }
            );
            now += 300;
        }
        assert_eq!(t.poll(now + 500, presents, false), PauseAction::None);
    }

    #[test]
    fn pause_tracker_menu_open_cancels_pause() {
        let mut t = PauseTracker::new(250, 120, 1_000);
        assert_eq!(
            t.poll(1_250, 120, false),
            PauseAction::TakeSample { sample_index: 0 }
        );
        assert_eq!(t.poll(1_300, 120, true), PauseAction::None);
        assert_eq!(t.poll(1_500, 121, false), PauseAction::None);
    }

    #[test]
    fn pause_report_sorts_by_cpu_and_dedups_stacks() {
        use crate::eh::ThreadSample;
        let mut b = PauseReportBuilder::new();
        b.add_sample(vec![
            ThreadSample {
                tid: 1,
                name: "idle".into(),
                stack: "wait".into(),
                cpu_100ns: Some(10_000),
            },
            ThreadSample {
                tid: 2,
                name: "busy".into(),
                stack: "work_a".into(),
                cpu_100ns: Some(50_000),
            },
            ThreadSample {
                tid: 3,
                name: "fallback".into(),
                stack: "spin".into(),
                cpu_100ns: Some(20_000),
            },
        ]);
        b.add_sample(vec![
            ThreadSample {
                tid: 1,
                name: "idle".into(),
                stack: "wait".into(),
                cpu_100ns: Some(10_000),
            },
            ThreadSample {
                tid: 2,
                name: "busy".into(),
                stack: "work_a".into(),
                cpu_100ns: Some(150_000),
            },
            ThreadSample {
                tid: 3,
                name: "fallback".into(),
                stack: "spin".into(),
                cpu_100ns: Some(60_000),
            },
        ]);
        b.add_sample(vec![ThreadSample {
            tid: 2,
            name: "busy".into(),
            stack: "work_b".into(),
            cpu_100ns: Some(200_000),
        }]);
        let mut after = HashMap::new();
        after.insert(1, 10_000);
        after.insert(2, 250_000);
        // tid 3 omitted from cpu_after -> falls back to last sample (60_000 - 20_000 = 40_000 = 4.0ms)
        let r = b.format_report(&after, 1_000, 500, false, 1);
        let lines: Vec<&str> = r.lines().collect();
        assert_eq!(lines[0], "PAUSE TRACE #1: began=1000ms, duration=500ms, threads=3");
        assert_eq!(lines[1], "  thread 2 'busy' cpu=20.0ms:");
        assert_eq!(lines[2], "    [2x] work_a");
        assert_eq!(lines[3], "    [1x] work_b");
        assert_eq!(lines[4], "  thread 3 'fallback' cpu=4.0ms [2x]: spin");
        assert_eq!(lines[5], "  thread 1 'idle' cpu=0.0ms [2x]: wait");
        let ongoing = b.format_report(&after, 1_000, 10_000, true, 2);
        assert!(ongoing.starts_with("PAUSE TRACE #2 (ongoing): began=1000ms, duration=10000ms, threads=3"));
    }

    #[test]
    fn frame_times_parser() {
        assert_eq!(parse_frame_times_ms(""), None);
        assert_eq!(parse_frame_times_ms("0"), None);
        assert_eq!(parse_frame_times_ms("abc"), None);
        assert_eq!(parse_frame_times_ms("1"), Some(33));
        assert_eq!(parse_frame_times_ms(" 1 "), Some(33));
        assert_eq!(parse_frame_times_ms("25"), Some(25));
    }

    #[test]
    fn frame_times_tracks_long_frames_and_summary() {
        let mut r = FrameTimeRecorder::new(33);
        // Baseline frame produces no interval.
        assert_eq!(r.record(1, 0, 10), (None, None));
        assert_eq!(r.record(2, 16_000, 50), (None, None));
        assert_eq!(r.record(3, 42_000, 150), (None, None)); // 26 ms (>25, <=33)
        let (long, summary) = r.record(4, 76_000, 320); // 34 ms (>33, <=50)
        assert_eq!(
            long,
            Some(LongFrame {
                frame: 4,
                dt_us: 34_000,
                draws: 170,
            })
        );
        assert!(summary.is_none());
        let (long2, _) = r.record(5, 136_000, 520); // 60 ms (>50)
        assert_eq!(
            long2,
            Some(LongFrame {
                frame: 5,
                dt_us: 60_000,
                draws: 200,
            })
        );
        let s = r.total_summary().unwrap();
        assert_eq!(s.count, 4);
        assert_eq!(s.median_us, 30_000); // avg of 26_000 and 34_000
        assert_eq!(s.p90_us, 34_000);
        assert_eq!(s.p99_us, 34_000);
        assert_eq!((s.over_25ms, s.over_33ms, s.over_50ms), (3, 2, 1));
        assert_eq!(
            format_long_frame(&long2.unwrap()),
            "frame time long: frame=5, dt=60.00ms, draws=200"
        );
        assert_eq!(
            format_frame_time_summary("total", &s),
            "frame times (total, n=4): median=30.00ms, p90=34.00ms, p99=34.00ms, >25ms=3, >33ms=2, >50ms=1"
        );
    }

    #[test]
    fn frame_times_flushes_at_599_600_601_without_duplicate() {
        // 599 intervals: no periodic summary; exit flush emits n=599 once.
        let mut r599 = FrameTimeRecorder::new(33);
        let mut now = 0u64;
        assert_eq!(r599.record(1, now, 0), (None, None));
        for i in 2..=600 {
            now += 16_000;
            assert!(r599.record(i, now, i).1.is_none());
        }
        assert_eq!(r599.flush_summary().unwrap().count, 599);
        assert!(r599.flush_summary().is_none());

        // 600 intervals: periodic summary emitted; exit flush emits nothing.
        let mut r600 = FrameTimeRecorder::new(33);
        now = 0;
        assert_eq!(r600.record(1, now, 0), (None, None));
        let mut emitted = None;
        for i in 2..=601 {
            now += if i == 100 { 40_000 } else { 16_000 };
            let (_, s) = r600.record(i, now, i);
            if s.is_some() {
                emitted = s;
            }
        }
        let (total, window) = emitted.expect("summary at 600 intervals");
        assert_eq!(total.count, FRAME_TIMES_SUMMARY_EVERY);
        assert_eq!(window.count, FRAME_TIMES_SUMMARY_EVERY);
        assert_eq!((total.over_25ms, total.over_33ms, total.over_50ms), (1, 1, 0));
        assert!(r600.flush_summary().is_none());

        // 601 intervals: periodic emitted at 600; exit flush emits n=601 once.
        assert!(r600.record(602, now + 16_000, 602).1.is_none());
        assert_eq!(r600.flush_summary().unwrap().count, 601);
        assert!(r600.flush_summary().is_none());
    }

    #[test]
    fn frame_times_total_quantiles_do_not_freeze_after_120k() {
        let mut r = FrameTimeRecorder::new(33);
        let mut now = 0u64;
        assert_eq!(r.record(1, now, 0), (None, None));
        let mut frame = 2u64;
        for _ in 0..120_000 {
            now += 16_000;
            let _ = r.record(frame, now, frame);
            frame += 1;
        }
        for _ in 0..1_800 {
            now += 60_000;
            let _ = r.record(frame, now, frame);
            frame += 1;
        }
        let s = r.total_summary().unwrap();
        assert_eq!(s.count, 121_800);
        assert_eq!(s.over_50ms, 1_800);
        assert_eq!(s.median_us, 16_000);
        assert_eq!(s.p99_us, 60_000);
    }

    #[test]
    fn frame_times_ignores_stale_or_duplicate_frame_ids() {
        let mut r = FrameTimeRecorder::new(33);
        assert_eq!(r.record(10, 100_000, 100), (None, None));
        assert_eq!(r.record(10, 150_000, 120), (None, None)); // duplicate ID
        assert_eq!(r.record(9, 160_000, 130), (None, None)); // stale ID
        // Next valid frame measures from frame 10 baseline without rewinding.
        let (long, _) = r.record(11, 140_000, 150);
        assert_eq!(
            long,
            Some(LongFrame {
                frame: 11,
                dt_us: 40_000,
                draws: 50,
            })
        );
        assert_eq!(r.total_summary().unwrap().count, 1);
    }

    #[test]
    fn frame_times_rebaselines_on_gap_and_ignores_late_id() {
        let mut r = FrameTimeRecorder::new(33);
        assert_eq!(r.record(10, 100_000, 100), (None, None));
        // Forward gap (10 -> 12): rebaseline, no spurious 33.334 ms long frame.
        assert_eq!(r.record(12, 133_334, 200), (None, None));
        // Late ID (11 < 12): ignored without rewinding prev.
        assert_eq!(r.record(11, 133_335, 150), (None, None));
        assert!(r.total_summary().is_none());
        // Next contiguous ID measures from frame 12 baseline.
        let (long, _) = r.record(13, 150_000, 260);
        assert!(long.is_none());
        let s = r.total_summary().unwrap();
        assert_eq!((s.count, s.gaps, s.median_us), (1, 1, 16_600));
        assert!(format_frame_time_summary("total", &s).ends_with(", gaps=1"));
    }
}

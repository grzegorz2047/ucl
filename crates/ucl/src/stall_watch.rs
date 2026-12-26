//! Automatic stall watchdog shared by D3D12 and D3D11 titles.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Api {
    D3D12,
    D3D11,
}

/// Frames presented so far for the active graphics API.
pub fn frames_shown(api: Api) -> u64 {
    match api {
        Api::D3D12 => crate::hle::d3d12x::present::activity().0,
        Api::D3D11 => crate::hle::era_winrt::presented(),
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
/// `UCL_PAUSE_TRACE` when enabled.
pub fn start(api: Api) {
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
}

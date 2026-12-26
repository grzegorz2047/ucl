//! Automatic stall watchdog shared by D3D12 and D3D11 titles.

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

/// Start the stall watchdog unless `UCL_NO_STALL_WATCH` is set.
pub fn start(api: Api) {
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
}

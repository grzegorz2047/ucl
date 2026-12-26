//! In-window shader/pipeline compilation progress overlay.
//!
//! Renders a compact translucent corner pill via the existing D3D12 [`super::Compositor`]
//! whenever DXC shader compilation, driver pipeline builds, or async pipeline queue entries are
//! active (with a 2-second grace period during bulk loading and incomplete mid-burst gaps, while
//! hiding immediately once a non-bulk gameplay micro-batch finishes).
//!
//! Controlled by `UCL_COMPILE_OVERLAY` (default ON; `0`/`false`/`off` disables it).
//! In idle gameplay the same drawing path can show the PS5 FPS counter. UCL_SHOW_FPS=0/1
//! overrides its setting, with the direct desktop launch defaulting to off.
//! With both overlays hidden there is no extra GPU work.

use std::collections::VecDeque;
use std::mem::ManuallyDrop;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{transition, PRESENT_SLOTS};

/// Maximum logical texture width in 1x pixel-art texels (448 * 4 = 1792 = 7 * 256-byte row pitch,
/// fitting up to 72 ASCII characters at 6-texel advance with zero clipping).
pub(super) const OVERLAY_W: u32 = 448;
/// Full logical texture height in 1x pixel-art texels (2 text lines + progress bar).
pub(super) const OVERLAY_H: u32 = 34;
/// Visible logical pill height for bulk compile phase (2 text lines + progress bar).
pub(super) const PILL_H_FULL: u32 = 34;
/// Visible logical pill height for compact active-gameplay compile phase (1 text line + progress bar).
pub(super) const PILL_H_COMPACT: u32 = 24;
/// Minimum logical pill width in 1x pixel-art texels so progress pills stay balanced.
pub(super) const MIN_PILL_W: u32 = 240;
/// Top-left screen margin in physical screen pixels (96 DPI baseline).
pub(super) const OVERLAY_MARGIN: f32 = 16.0;
/// Target minimum physical glyph height on screen at 96 DPI (16 px).
const TARGET_GLYPH_PX_96DPI: u32 = 16;

const GRACE_PERIOD: Duration = Duration::from_secs(2);
const PRESENT_WINDOW: Duration = Duration::from_secs(2);
const WINDOW_SAMPLE_SPACING: Duration = Duration::from_millis(100);
const STALL_THRESHOLD: Duration = Duration::from_millis(400);

const FONT_W: usize = 5;
const FONT_H: usize = 7;
const FONT_SCALE: usize = 1;
const CHAR_ADVANCE: usize = FONT_W * FONT_SCALE + 1; // 6 logical texels
const PAD_X: usize = 6;

/// Pure parser for `UCL_COMPILE_OVERLAY`. Defaults to `true` (ON); `"0"`, `"false"`, `"off"`,
/// and `"no"` (case-insensitive) disable it.
pub(super) fn enabled_from(val: Option<&str>) -> bool {
    let Some(v) = val else { return true };
    let trimmed = v.trim();
    if trimmed.is_empty() {
        return true;
    }
    !(trimmed == "0"
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("no"))
}

/// Whether the in-window compile progress overlay is enabled (`UCL_COMPILE_OVERLAY`, default ON).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_from(std::env::var("UCL_COMPILE_OVERLAY").ok().as_deref()))
}

/// Live compilation and presentation counters sampled for one overlay update.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct CompileCounters {
    pub dxc_running: usize,
    pub dxc_done: usize,
    pub driver_building: usize,
    pub driver_blob_building: usize,
    pub driver_waiting: usize,
    pub driver_done: usize,
    pub async_built: usize,
    pub async_failed: usize,
    pub queued: usize,
    pub title_held: bool,
    pub compile_phase_bulk: bool,
    pub presents: u64,
    pub longest_driver_ms: u64,
    pub driver_cache_hits: u64,
    pub split_ui: bool,
}

impl CompileCounters {
    /// Cold builds and calls supplied with a cached blob are disjoint.
    pub(super) fn driver_active(&self) -> usize {
        self.driver_building.saturating_add(self.driver_blob_building)
    }

    /// Only actual compile work or pending builds keep either indicator active.
    pub(super) fn active(&self) -> bool {
        self.dxc_running > 0 || self.driver_active() > 0 || self.driver_waiting > 0 || self.queued > 0
    }
}

/// Both surfaces sample the same counters. The title does not need the overlay's timer scan.
pub(super) fn work_counts() -> CompileCounters {
    let (async_built, async_failed, queued) = super::super::pso_async::counts();
    let (dxc_running, dxc_done) = crate::gpu::recomp::dxc::compile_counts();
    let (driver_building, driver_waiting, driver_done) = super::super::real::driver_build_counts();
    CompileCounters {
        dxc_running,
        dxc_done,
        driver_building,
        driver_blob_building: super::super::real::driver_blob_building_count(),
        driver_waiting,
        driver_done,
        async_built,
        async_failed,
        queued,
        ..Default::default()
    }
}

/// Sample the existing process-wide compilation and presentation counters.
pub(super) fn sample_counters() -> CompileCounters {
    let work = work_counts();
    CompileCounters {
        title_held: super::super::pso_async::title_held(),
        compile_phase_bulk: super::super::pso_async::compile_phase() == super::super::pso_async::COMPILE_PHASE_BULK_COMPILE,
        presents: super::presents(),
        longest_driver_ms: super::super::real::longest_active_driver_compile_ms(),
        driver_cache_hits: super::super::real::driver_cache_stats().0,
        split_ui: super::super::pso_async::shader_prep_trace_enabled(),
        ..work
    }
}

/// Immutable snapshot of what the compile progress overlay should display.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct OverlaySnapshot {
    pub visible: bool,
    pub bulk: bool,
    pub done: usize,
    pub total: usize,
    pub pct: u8,
    pub line1: String,
    pub line2: Option<String>,
    pub pill_w: u32,
    pub pill_h: u32,
    pub stalled: bool,
}

impl Default for OverlaySnapshot {
    fn default() -> Self {
        Self {
            visible: false,
            bulk: false,
            done: 0,
            total: 0,
            pct: 0,
            line1: String::new(),
            line2: None,
            pill_w: MIN_PILL_W,
            pill_h: PILL_H_FULL,
            stalled: false,
        }
    }
}

// The corner counter uses the same upload/descriptor slot as compile progress.
// It never requests an extra present or a retained copy of the game image.
const FPS_HEIGHT: u32 = 16;
const FPS_WIDTH: u32 = 72; // up to ten glyphs and two margins

fn fps_enabled(setting: bool, value: Option<&str>, framegen: Option<&str>, native_hud: Option<&str>) -> bool {
    if matches!(framegen.map(str::trim), Some("2" | "3" | "4")) || native_hud.is_some_and(|s| s.starts_with('1')) {
        return false;
    }
    match value.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => setting,
    }
}

pub(super) struct FpsHud {
    rate: Option<super::FrameRate>,
    label: OverlaySnapshot,
}

impl FpsHud {
    /// Called once per presenter, including automatic benchmark launches.
    pub(super) fn configured() -> Option<Self> {
        let ps5 = crate::util::under_wine() && super::super::vram::adapter_is_ps5(&super::super::real::adapter_name());
        let setting = ps5 && crate::library::read_show_fps_setting(&crate::library::runtime_profile_file());
        fps_enabled(
            setting,
            std::env::var("UCL_SHOW_FPS").ok().as_deref(),
            std::env::var("PW_FRAMEGEN").ok().as_deref(),
            std::env::var("PW_FRAMEGEN_HUD").ok().as_deref(),
        ).then(Self::new)
    }

    fn new() -> Self {
        Self {
            rate: None,
            label: OverlaySnapshot { pill_w: FPS_WIDTH, pill_h: FPS_HEIGHT, ..OverlaySnapshot::default() },
        }
    }

    /// The present counter excludes compile timer repaints. Do not invent a
    /// value on the first frame or allocate new text on every draw.
    pub(super) fn sample(&mut self, now: Instant, presented: u64) -> Option<&OverlaySnapshot> {
        let rate = self.rate.get_or_insert_with(|| super::FrameRate::new(now, presented));
        let before = rate.sampled_at;
        let fps = rate.sample(now, presented);
        if rate.sampled_at != before {
            self.label.line1 = format!("{fps:.1} FPS");
            self.label.visible = true;
        }
        self.label.visible.then_some(&self.label)
    }
}

/// Compile progress always has priority. The upload key already includes
/// both the text and the logical dimensions, so changing modes redraws it.
pub(super) fn game_overlay<'a>(
    compile: Option<&'a OverlaySnapshot>,
    fps: Option<&'a OverlaySnapshot>,
) -> Option<&'a OverlaySnapshot> {
    compile.filter(|s| s.visible).or(fps)
}

impl OverlaySnapshot {
    fn draw_width(&self) -> u32 {
        if self.pill_h == FPS_HEIGHT { FPS_WIDTH } else { self.pill_w.clamp(MIN_PILL_W, OVERLAY_W) }
    }
}

/// Compute the required logical pill width for `line1`/`line2`, clamped to `[MIN_PILL_W, OVERLAY_W]`.
pub(super) fn pill_logical_width(line1: &str, line2: Option<&str>) -> u32 {
    let chars = line1.chars().count().max(line2.map_or(0, |s| s.chars().count()));
    let text_w = chars.saturating_mul(CHAR_ADVANCE);
    let raw = text_w.saturating_add(PAD_X * 2) as u32;
    raw.clamp(MIN_PILL_W, OVERLAY_W)
}

/// Stateful tracker for compile bursts, monotonic burst high-water totals, 2-second present
/// activity window, and 2-second grace hold during bulk loading / incomplete mid-burst gaps
/// (hiding immediately once a non-bulk gameplay micro-batch finishes).
pub(super) struct OverlayState {
    in_burst: bool,
    base_driver_done: usize,
    base_async_done: usize,
    base_cache_hits: u64,
    idle_driver_done: usize,
    idle_async_done: usize,
    idle_cache_hits: u64,
    initialized_baselines: bool,
    burst_total: usize,
    last_active: Option<Instant>,
    present_window: VecDeque<(Instant, u64)>,
    last_presents: u64,
    last_present_advance: Option<Instant>,
}

impl OverlayState {
    pub(super) fn new() -> Self {
        Self {
            in_burst: false,
            base_driver_done: 0,
            base_async_done: 0,
            base_cache_hits: 0,
            idle_driver_done: 0,
            idle_async_done: 0,
            idle_cache_hits: 0,
            initialized_baselines: false,
            burst_total: 0,
            last_active: None,
            present_window: VecDeque::with_capacity(24),
            last_presents: 0,
            last_present_advance: None,
        }
    }

    /// Record a freshly completed title frame presentation so stall detection stays exact.
    pub(super) fn note_present(&mut self, now: Instant, presents: u64) {
        if self.last_present_advance.is_none() || presents != self.last_presents {
            self.last_presents = presents;
            self.last_present_advance = Some(now);
        }
        self.record_present_sample(now, presents);
    }

    fn record_present_sample(&mut self, now: Instant, presents: u64) {
        if self
            .present_window
            .back()
            .is_none_or(|&(t, _)| now.saturating_duration_since(t) >= WINDOW_SAMPLE_SPACING)
        {
            self.present_window.push_back((now, presents));
        }
        while self.present_window.len() > 1
            && self
                .present_window
                .front()
                .is_some_and(|&(t, _)| now.saturating_duration_since(t) > PRESENT_WINDOW)
        {
            self.present_window.pop_front();
        }
    }

    /// Update state from `counters` at timestamp `now` and return the formatted display snapshot.
    pub(super) fn update(&mut self, now: Instant, counters: CompileCounters) -> OverlaySnapshot {
        if self.last_present_advance.is_none() || counters.presents != self.last_presents {
            self.last_presents = counters.presents;
            self.last_present_advance = Some(now);
        }
        self.record_present_sample(now, counters.presents);
        let presents_in_2s = counters
            .presents
            .saturating_sub(self.present_window.front().map_or(counters.presents, |&(_, p)| p));
        let stalled = self
            .last_present_advance
            .is_some_and(|t| now.saturating_duration_since(t) >= STALL_THRESHOLD);

        let driver_active = counters.driver_active();
        let active = counters.active();

        let async_done = counters.async_built.saturating_add(counters.async_failed);
        if !self.initialized_baselines {
            // In-process launch preparation can advance `driver_done` before any runtime burst;
            // seed idle baselines on the first sample when split UI is opted in.
            if counters.split_ui && counters.driver_done > 0 {
                self.idle_driver_done = counters.driver_done;
                self.idle_async_done = async_done;
                self.idle_cache_hits = counters.driver_cache_hits;
            }
            self.initialized_baselines = true;
        }

        if active {
            if !self.in_burst {
                self.in_burst = true;
                self.base_driver_done = self.idle_driver_done;
                self.base_async_done = self.idle_async_done;
                self.base_cache_hits = self.idle_cache_hits;
                self.burst_total = 0;
            }
            self.last_active = Some(now);
        }

        // Compute per-counter deltas so earlier cold/synchronous `driver_done` counts never mask
        // later cached-blob bursts that advance `async_built + async_failed` without bumping
        // `driver_done` (and vice versa).
        let done_in_burst = counters
            .driver_done
            .saturating_sub(self.base_driver_done)
            .max(async_done.saturating_sub(self.base_async_done));
        let bulk_phase = counters.compile_phase_bulk || counters.presents == 0;
        // Keep the 2 s grace hold during BulkCompile so consecutive loading waves do not flicker
        // or reset progress; hide immediately when a non-bulk gameplay micro-batch finishes.
        let batch_finished = !active && !bulk_phase && done_in_burst >= self.burst_total;

        let visible = active
            || (!batch_finished
                && self
                    .last_active
                    .is_some_and(|t| now.saturating_duration_since(t) < GRACE_PERIOD));

        if !visible {
            self.in_burst = false;
            self.burst_total = 0;
            self.base_driver_done = counters.driver_done;
            self.base_async_done = async_done;
            self.base_cache_hits = counters.driver_cache_hits;
            self.idle_driver_done = counters.driver_done;
            self.idle_async_done = async_done;
            self.idle_cache_hits = counters.driver_cache_hits;
            self.last_active = None;
            return OverlaySnapshot { stalled, ..OverlaySnapshot::default() };
        }

        let done = done_in_burst;
        // `pso_async::counts().2` (`queued`) counts all background builds not yet completed
        // (both waiting and actively building on workers), while `driver_active + driver_waiting`
        // also includes synchronous title-thread builds. Taking the max avoids double-counting
        // active worker builds so bursts cleanly reach 100% on completion.
        let _ = presents_in_2s;
        let in_flight = driver_active
            .saturating_add(counters.driver_waiting)
            .max(counters.dxc_running);
        let remaining = counters.queued.max(in_flight);
        self.burst_total = self.burst_total.max(done.saturating_add(remaining));
        let total = self.burst_total;
        let pct = if total == 0 {
            0
        } else {
            (done.saturating_mul(100) / total).min(100) as u8
        };

        // Drive the "Preparing shaders" full pill strictly from `CompilePhase::BulkCompile`
        // (or before the first game frame) rather than `presents_in_2s <= 2`, so slow gameplay
        // always uses the compact 1-line "Compiling shaders" pill instead of "Preparing shaders".
        let bulk = bulk_phase && (active || self.in_burst);
        let driver_elapsed = if driver_active > 0 && counters.longest_driver_ms >= 5_000 {
            format!(" ({}s)", counters.longest_driver_ms / 1000)
        } else {
            String::new()
        };
        let (line1, line2, pill_h) = if counters.split_ui {
            let cold_in_burst = counters.driver_done.saturating_sub(self.base_driver_done);
            let hit_delta = (counters.driver_cache_hits.saturating_sub(self.base_cache_hits) as usize).min(done);
            let cached_in_burst = done.saturating_sub(cold_in_burst).max(hit_delta).min(done);
            let compiled_in_burst = done.saturating_sub(cached_in_burst);
            let waiting_now = counters.queued.saturating_sub(driver_active).max(counters.driver_waiting);
            if bulk {
                let l1 = format!("Preparing shaders: {done}/{total} ({pct}%)");
                let l2 = format!(
                    "Compiled:{compiled_in_burst} Cached:{cached_in_burst} Wait:{waiting_now} Run:{driver_active}{driver_elapsed}"
                );
                (l1, Some(l2), PILL_H_FULL)
            } else {
                let l1 = format!(
                    "Shaders {done}/{total} (C:{compiled_in_burst} H:{cached_in_burst} W:{waiting_now})"
                );
                (l1, None, PILL_H_COMPACT)
            }
        } else if bulk {
            let l1 = format!("Preparing shaders: {done} / {total} ({pct}%)");
            let l2 = if counters.dxc_running > 0 {
                format!(
                    "DXC: {} running, Driver: {} running{driver_elapsed}",
                    counters.dxc_running, driver_active
                )
            } else {
                format!(
                    "Driver: {} running{driver_elapsed}, {} queued",
                    driver_active, counters.queued
                )
            };
            (l1, Some(l2), PILL_H_FULL)
        } else {
            let l1 = if driver_active > 0 {
                format!(
                    "Compiling shaders: {done} / {total} (driver: {} running{driver_elapsed})",
                    driver_active
                )
            } else if counters.dxc_running > 0 {
                format!("Compiling shaders: {done} / {total} (DXC: {} running)", counters.dxc_running)
            } else {
                format!("Compiling shaders: {done} / {total}")
            };
            (l1, None, PILL_H_COMPACT)
        };
        let pill_w = pill_logical_width(&line1, line2.as_deref());

        OverlaySnapshot {
            visible: true,
            bulk,
            done,
            total,
            pct,
            line1,
            line2,
            pill_w,
            pill_h,
            stalled,
        }
    }
}

static OVERLAY_STATE: Mutex<Option<OverlayState>> = Mutex::new(None);

/// Poll live compilation counters and return the current overlay snapshot.
pub(super) fn poll_snapshot() -> OverlaySnapshot {
    let counters = sample_counters();
    let now = Instant::now();
    let mut guard = OVERLAY_STATE.lock().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(OverlayState::new).update(now, counters)
}

/// Notify the overlay tracker that a title frame was presented.
pub(super) fn note_present(presents: u64) {
    if !enabled() {
        return;
    }
    let now = Instant::now();
    if let Ok(mut guard) = OVERLAY_STATE.try_lock() {
        guard.get_or_insert_with(OverlayState::new).note_present(now, presents);
    }
}

/// Compute the integer back-buffer texel scale (`>= 1`) so a 5x7 glyph renders at
/// `>= 16 px` physical height on screen (scaled by window DPI), accounting for back-buffer to
/// window client-rect downscaling (`bb_h / client_h`, `bb_w / client_w`), while fitting inside
/// `(bb_w, bb_h)`.
pub(super) fn compute_overlay_scale(
    bb_w: u32,
    bb_h: u32,
    client_w: u32,
    client_h: u32,
    dpi: u32,
    logical_w: u32,
    logical_h: u32,
) -> u32 {
    let dpi = dpi.max(96);
    let target_screen_glyph_h = (TARGET_GLYPH_PX_96DPI * dpi).div_ceil(96);
    let cw = if client_w > 0 { client_w } else { bb_w.max(1) };
    let ch = if client_h > 0 { client_h } else { bb_h.max(1) };
    let bb_per_screen = (bb_h.max(1) as f64 / ch as f64).max(bb_w.max(1) as f64 / cw as f64);
    let desired = ((target_screen_glyph_h as f64 / FONT_H as f64) * bb_per_screen).ceil() as u32;
    let desired = desired.clamp(2, 12);
    let lw = logical_w.max(1);
    let lh = logical_h.max(1);
    let avail_w = bb_w.saturating_sub(16).max(lw);
    let avail_h = bb_h.saturating_sub(16).max(lh);
    let max_fit_w = (avail_w / lw).max(1);
    let max_fit_h = (avail_h / lh).max(1);
    desired.min(max_fit_w).min(max_fit_h).max(1)
}

/// Compute the corner pill viewport `(x, y, w, h)` in back-buffer pixels scaled from window
/// client size and DPI so glyphs stay crisp (`>= 16 px` on screen) at an exact integer multiple.
pub(super) fn overlay_viewport_scaled(
    bb_w: u32,
    bb_h: u32,
    client_w: u32,
    client_h: u32,
    dpi: u32,
    logical_w: u32,
    logical_h: u32,
) -> (f32, f32, f32, f32) {
    let scale = compute_overlay_scale(bb_w, bb_h, client_w, client_h, dpi, logical_w, logical_h);
    let pill_w = logical_w.saturating_mul(scale);
    let pill_h = logical_h.saturating_mul(scale);
    let ch = if client_h > 0 { client_h } else { bb_h.max(1) };
    let cw = if client_w > 0 { client_w } else { bb_w.max(1) };
    let bb_per_screen = (bb_h.max(1) as f64 / ch as f64).max(bb_w.max(1) as f64 / cw as f64);
    let margin = (OVERLAY_MARGIN as f64 * bb_per_screen).round().clamp(OVERLAY_MARGIN as f64, 96.0) as f32;
    let dw = bb_w.max(1) as f32;
    let dh = bb_h.max(1) as f32;
    let mx = if dw > margin * 2.0 + 16.0 { margin } else if dw > OVERLAY_MARGIN * 2.0 + 16.0 { OVERLAY_MARGIN } else { 0.0 };
    let my = if dh > margin * 2.0 + 16.0 { margin } else if dh > OVERLAY_MARGIN * 2.0 + 16.0 { OVERLAY_MARGIN } else { 0.0 };
    let w = (pill_w as f32).min((dw - mx * 2.0).max(1.0));
    let h = (pill_h as f32).min((dh - my * 2.0).max(1.0));
    (mx, my, w, h)
}

/// Parameters passed to [`super::Compositor`] to draw the compile progress overlay.
pub(super) struct OverlayDraw<'a> {
    pub tex: &'a ID3D12Resource,
    pub w: u32,
    pub h: u32,
    pub uv_rect: [f32; 4],
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RenderKey {
    bulk: bool,
    done: usize,
    total: usize,
    line1: String,
    line2: Option<String>,
    pct: u8,
    pill_w: u32,
    pill_h: u32,
}

impl RenderKey {
    fn from_snapshot(snap: &OverlaySnapshot) -> Self {
        Self {
            bulk: snap.bulk,
            done: snap.done,
            total: snap.total,
            line1: snap.line1.clone(),
            line2: snap.line2.clone(),
            pct: snap.pct,
            pill_w: snap.pill_w,
            pill_h: snap.pill_h,
        }
    }
}

/// Lazily allocated D3D12 GPU resources for the compile progress overlay texture.
pub(super) struct CompileOverlay {
    tex: ID3D12Resource,
    uploads: [ID3D12Resource; PRESENT_SLOTS],
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pixels: Vec<u8>,
    uploaded_key: Option<RenderKey>,
    pending_key: Option<RenderKey>,
}

unsafe impl Send for CompileOverlay {}

impl CompileOverlay {
    /// Allocate the tiny `640x64` `R8G8B8A8_UNORM` overlay texture and per-slot upload buffers.
    pub(super) unsafe fn new(dev: &ID3D12Device) -> Option<Self> {
        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: OVERLAY_W as u64,
            Height: OVERLAY_H,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &tex_desc,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            None,
            &mut tex,
        )
        .ok()?;
        let tex = tex?;
        super::super::real::claim_committed_default(
            windows::core::Interface::as_raw(&tex) as usize,
            super::super::real::CommittedOwner::InternalHelper,
        );

        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total_bytes = 0u64;
        dev.GetCopyableFootprints(&tex_desc, 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total_bytes));
        if total_bytes == 0 {
            return None;
        }

        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: total_bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut upload_vec = Vec::with_capacity(PRESENT_SLOTS);
        for _ in 0..PRESENT_SLOTS {
            let mut up: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &buf_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut up,
            )
            .ok()?;
            upload_vec.push(up?);
        }
        let uploads: [ID3D12Resource; PRESENT_SLOTS] = upload_vec.try_into().ok()?;
        Some(Self {
            tex,
            uploads,
            footprint,
            pixels: vec![0u8; (OVERLAY_W * OVERLAY_H * 4) as usize],
            uploaded_key: None,
            pending_key: None,
        })
    }

    /// Re-rasterize and record a texture upload on `list` only when the formatted overlay text or
    /// progress percentage has changed since the last committed upload.
    pub(super) unsafe fn prepare(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        snap: &OverlaySnapshot,
        slot: usize,
    ) -> OverlayDraw<'_> {
        let key = RenderKey::from_snapshot(snap);
        if self.uploaded_key.as_ref() != Some(&key) {
            rasterize(snap, &mut self.pixels);
            let upload = &self.uploads[slot % PRESENT_SLOTS];
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let read_range = D3D12_RANGE { Begin: 0, End: 0 };
            if upload.Map(0, Some(&read_range), Some(&mut ptr)).is_ok() && !ptr.is_null() {
                let row_bytes = (OVERLAY_W * 4) as usize;
                let pitch = self.footprint.Footprint.RowPitch as usize;
                let dst_base = (ptr as *mut u8).add(self.footprint.Offset as usize);
                for y in 0..(OVERLAY_H as usize) {
                    let src_off = y * row_bytes;
                    let dst_off = y * pitch;
                    std::ptr::copy_nonoverlapping(
                        self.pixels.as_ptr().add(src_off),
                        dst_base.add(dst_off),
                        row_bytes,
                    );
                }
                upload.Unmap(0, None);

                list.ResourceBarrier(&[transition(
                    &self.tex,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(self.tex.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(upload.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: self.footprint },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                let _ = ManuallyDrop::into_inner(dst_loc.pResource);
                let _ = ManuallyDrop::into_inner(src_loc.pResource);
                list.ResourceBarrier(&[transition(
                    &self.tex,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
                self.pending_key = Some(key);
            }
        }
        let pill_w = snap.draw_width();
        let pill_h = snap.pill_h.clamp(1, OVERLAY_H);
        OverlayDraw {
            tex: &self.tex,
            w: pill_w,
            h: pill_h,
            uv_rect: [0.0, 0.0, pill_w as f32 / OVERLAY_W as f32, pill_h as f32 / OVERLAY_H as f32],
        }
    }

    /// Commit the pending upload key after the command list containing the copy was submitted.
    pub(super) fn commit_upload(&mut self) {
        if let Some(key) = self.pending_key.take() {
            self.uploaded_key = Some(key);
        }
    }
}

// ---------------------------------------------------------------------------------------
// CPU RGBA8 rasterizer (premultiplied alpha, matching Compositor's blend_pso)
// ---------------------------------------------------------------------------------------

const fn premul(r: u8, g: u8, b: u8, a: u8) -> [u8; 4] {
    [
        ((r as u16 * a as u16) / 255) as u8,
        ((g as u16 * a as u16) / 255) as u8,
        ((b as u16 * a as u16) / 255) as u8,
        a,
    ]
}

const COLOR_BG: [u8; 4] = premul(10, 14, 22, 240);
const COLOR_BORDER: [u8; 4] = premul(110, 142, 186, 250);
const COLOR_TEXT_PRIMARY: [u8; 4] = [248, 250, 255, 255];
const COLOR_TEXT_SECONDARY: [u8; 4] = [194, 214, 238, 255];
const COLOR_BAR_TRACK: [u8; 4] = premul(34, 43, 58, 245);

/// Horizontal progress bar fill gradient (bright cyan at 0% -> vibrant green at 100%).
fn bar_fill_color(t_num: usize, t_den: usize) -> [u8; 4] {
    let den = t_den.max(1);
    let num = t_num.min(den);
    let lerp = |a: usize, b: usize| -> u8 {
        ((a * (den - num) + b * num) / den) as u8
    };
    [lerp(48, 72), lerp(200, 232), lerp(245, 136), 255]
}

fn set_pixel(buf: &mut [u8], x: usize, y: usize, color: [u8; 4]) {
    let w = OVERLAY_W as usize;
    let h = OVERLAY_H as usize;
    if x >= w || y >= h {
        return;
    }
    let idx = (y * w + x) * 4;
    if idx + 4 <= buf.len() {
        buf[idx..idx + 4].copy_from_slice(&color);
    }
}

fn fill_rect(buf: &mut [u8], x0: usize, y0: usize, x1: usize, y1: usize, color: [u8; 4]) {
    let w = OVERLAY_W as usize;
    let h = OVERLAY_H as usize;
    let x1 = x1.min(w);
    let y1 = y1.min(h);
    for y in y0..y1 {
        let row = y * w * 4;
        for x in x0..x1 {
            let idx = row + x * 4;
            if idx + 4 <= buf.len() {
                buf[idx..idx + 4].copy_from_slice(&color);
            }
        }
    }
}

/// Rasterize `snap` into a premultiplied `R8G8B8A8_UNORM` buffer of size `OVERLAY_W * OVERLAY_H * 4`.
pub(super) fn rasterize(snap: &OverlaySnapshot, out: &mut [u8]) {
    let expected = (OVERLAY_W * OVERLAY_H * 4) as usize;
    if out.len() < expected {
        return;
    }
    out[..expected].fill(0);
    if !snap.visible {
        return;
    }

    let w = snap.draw_width() as usize;
    let h = (snap.pill_h as usize).clamp(16, OVERLAY_H as usize);

    // Dark opaque pill background with 1-texel trimmed corners and crisp 1-texel border.
    for y in 0..h {
        let inset = if y == 0 || y + 1 == h { 1 } else { 0 };
        for x in inset..(w - inset) {
            let on_border = y == 0 || y + 1 == h || x == inset || x + 1 == w - inset;
            set_pixel(out, x, y, if on_border { COLOR_BORDER } else { COLOR_BG });
        }
    }

    // Text line 1 (y = 4..11).
    draw_text(out, PAD_X, 4, &snap.line1, COLOR_TEXT_PRIMARY, w - PAD_X);

    if snap.pill_h == FPS_HEIGHT {
        return;
    }

    // Optional text line 2 (y = 14..21) + progress bar geometry.
    let (bar_y0, bar_y1) = if let Some(ref line2) = snap.line2 {
        draw_text(out, PAD_X, 14, line2, COLOR_TEXT_SECONDARY, w - PAD_X);
        (24usize, 30usize)
    } else {
        (14usize, 20usize)
    };

    let bar_x0 = PAD_X;
    let bar_x1 = w - PAD_X;
    let bar_w = bar_x1.saturating_sub(bar_x0);
    fill_rect(out, bar_x0, bar_y0, bar_x1, bar_y1, COLOR_BAR_TRACK);

    let fill_x0 = bar_x0 + 1;
    let fill_max_w = bar_w.saturating_sub(2);
    let pct = (snap.pct as usize).min(100);
    let fill_w = (fill_max_w * pct) / 100;
    if fill_w > 0 && bar_y1 > bar_y0 + 2 {
        for dx in 0..fill_w {
            let color = bar_fill_color(dx, fill_max_w);
            for y in (bar_y0 + 1)..(bar_y1 - 1) {
                set_pixel(out, fill_x0 + dx, y, color);
            }
        }
    }
}

fn draw_text(buf: &mut [u8], start_x: usize, start_y: usize, text: &str, color: [u8; 4], max_x: usize) {
    let mut x = start_x;
    for ch in text.chars() {
        if x + FONT_W * FONT_SCALE > max_x {
            break;
        }
        let rows = glyph_5x7(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..FONT_W {
                if (bits & (1u8 << (FONT_W - 1 - rx))) != 0 {
                    let px = x + rx * FONT_SCALE;
                    let py = start_y + ry * FONT_SCALE;
                    fill_rect(buf, px, py, px + FONT_SCALE, py + FONT_SCALE, color);
                }
            }
        }
        x += CHAR_ADVANCE;
    }
}

/// Baked 5x7 ASCII bitmap font covering digits, uppercase, lowercase, and punctuation.
fn glyph_5x7(ch: char) -> [u8; FONT_H] {
    match ch {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],

        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],

        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x11],
        'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x11, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],

        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '%' => [0x19, 0x1A, 0x02, 0x04, 0x08, 0x0B, 0x13],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '~' => [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        _ => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-misc")]
    use super::*;

    #[test]
    fn fps_counter_respects_runtime_settings_and_native_hud() {
        assert!(!fps_enabled(false, None, None, None));
        assert!(fps_enabled(true, None, None, None));
        assert!(fps_enabled(false, Some(" 1 "), None, None));
        assert!(!fps_enabled(true, Some("0"), None, None));
        assert!(fps_enabled(true, Some("invalid"), Some("0"), Some("0")));
        assert!(!fps_enabled(false, Some("invalid"), None, None));
        for factor in ["2", "3", "4"] {
            assert!(!fps_enabled(true, Some("1"), Some(factor), None));
        }
        assert!(!fps_enabled(true, Some("1"), None, Some("1")));
    }

    #[test]
    fn fps_counter_uses_elapsed_time_and_successful_game_presents() {
        let mut hud = FpsHud::new();
        let start = Instant::now();
        assert!(hud.sample(start, 15).is_none());
        assert!(hud.sample(start + Duration::from_millis(980), 74).is_none());
        assert_eq!(hud.sample(start + Duration::from_secs(1), 75).unwrap().line1, "60.0 FPS");
        assert_eq!(hud.sample(start + Duration::from_millis(1420), 83).unwrap().line1, "60.0 FPS");
        assert_eq!(hud.sample(start + Duration::from_secs(3), 110).unwrap().line1, "17.5 FPS");
    }

    #[test]
    fn fps_counter_yields_to_compiles_and_works_without_compile_overlay() {
        let mut hud = FpsHud::new();
        let t = Instant::now();
        hud.sample(t, 200);
        let fps = hud.sample(t + Duration::from_secs(1), 260);
        let mut compile = OverlaySnapshot::default();
        assert_eq!(game_overlay(Some(&compile), None), None);
        assert_eq!(game_overlay(None, fps), fps);
        assert_eq!(game_overlay(Some(&compile), fps), fps);
        compile.visible = true;
        assert_eq!(game_overlay(Some(&compile), fps), Some(&compile));
        assert_eq!(game_overlay(Some(&compile), None), Some(&compile));
        assert_ne!(RenderKey::from_snapshot(&compile), RenderKey::from_snapshot(fps.unwrap()));
    }

    #[test]
    fn fps_counter_raster_has_digits_without_a_progress_bar() {
        let mut hud = FpsHud::new();
        let t = Instant::now();
        hud.sample(t, 0);
        let fps = hud.sample(t + Duration::from_secs(1), 60).unwrap();
        assert_eq!(fps.draw_width(), FPS_WIDTH);
        let mut pixels = vec![255; (OVERLAY_W * OVERLAY_H * 4) as usize];
        rasterize(fps, &mut pixels);
        let mut glyphs = 0;
        for (i, rgba) in pixels.chunks_exact(4).enumerate() {
            if i % OVERLAY_W as usize >= FPS_WIDTH as usize || i / OVERLAY_W as usize >= FPS_HEIGHT as usize {
                assert_eq!(rgba, [0; 4]);
            }
            assert_ne!(rgba, COLOR_BAR_TRACK);
            glyphs += usize::from(rgba == COLOR_TEXT_PRIMARY);
        }
        assert!(glyphs > 40);
    }

    #[test]
    fn enabled_from_defaults_on_and_disables_zero_false_off() {
        assert!(enabled_from(None));
        assert!(enabled_from(Some("")));
        assert!(enabled_from(Some("1")));
        assert!(enabled_from(Some("true")));
        assert!(enabled_from(Some("on")));
        assert!(!enabled_from(Some("0")));
        assert!(!enabled_from(Some(" 0 ")));
        assert!(!enabled_from(Some("false")));
        assert!(!enabled_from(Some("OFF")));
        assert!(!enabled_from(Some("No")));
    }

    #[test]
    fn bulk_phase_formats_preparing_shaders_and_monotonic_total() {
        let mut state = OverlayState::new();
        let t0 = Instant::now();

        // Idle initially -> hidden.
        let s0 = state.update(t0, CompileCounters::default());
        assert!(!s0.visible);

        // Bulk burst begins at 0 FPS: 4 building, 16 queued (which includes active workers), 0 done.
        let s1 = state.update(
            t0 + Duration::from_millis(500),
            CompileCounters { driver_building: 4, queued: 16, presents: 0, ..Default::default() },
        );
        assert!(s1.visible);
        assert!(s1.bulk);
        assert_eq!(s1.done, 0);
        assert_eq!(s1.total, 16);
        assert_eq!(s1.pct, 0);
        assert_eq!(s1.line1, "Preparing shaders: 0 / 16 (0%)");
        assert_eq!(s1.line2.as_deref(), Some("Driver: 4 running, 16 queued"));
        assert_eq!(s1.pill_h, PILL_H_FULL);

        // Progress to 8 done, 8 queued; also DXC active -> line 2 shows DXC + Driver.
        let s2 = state.update(
            t0 + Duration::from_secs(1),
            CompileCounters {
                dxc_running: 2,
                driver_building: 4,
                driver_done: 8,
                async_built: 8,
                queued: 8,
                compile_phase_bulk: true,
                presents: 1,
                ..Default::default()
            },
        );
        assert!(s2.visible);
        assert!(s2.bulk);
        assert_eq!(s2.done, 8);
        assert_eq!(s2.total, 16);
        assert_eq!(s2.pct, 50);
        assert_eq!(s2.line1, "Preparing shaders: 8 / 16 (50%)");
        assert_eq!(s2.line2.as_deref(), Some("DXC: 2 running, Driver: 4 running"));

        // Even if queued dips momentarily (e.g., 10 done + 4 queued = 14 < 16), total stays monotonic at 16.
        let s3 = state.update(
            t0 + Duration::from_millis(1500),
            CompileCounters {
                driver_building: 2,
                driver_done: 10,
                async_built: 10,
                queued: 4,
                compile_phase_bulk: true,
                presents: 1,
                ..Default::default()
            },
        );
        assert_eq!(s3.total, 16);
        assert_eq!(s3.done, 10);
        assert_eq!(s3.pct, 62);

        // Brief incomplete mid-burst gap (10 / 16 done, 0 active) stays visible during 2 s grace.
        let s_gap = state.update(
            t0 + Duration::from_millis(2000),
            CompileCounters { driver_done: 10, async_built: 10, compile_phase_bulk: true, presents: 1, ..Default::default() },
        );
        assert!(s_gap.visible);
        assert_eq!(s_gap.done, 10);
        assert_eq!(s_gap.total, 16);

        // All 16 complete during BulkCompile -> remains visible during 2 s grace hold at 100% so
        // consecutive bulk loading waves do not flicker or reset progress.
        let s4 = state.update(
            t0 + Duration::from_millis(2500),
            CompileCounters { driver_done: 16, async_built: 16, compile_phase_bulk: true, presents: 1, ..Default::default() },
        );
        assert!(s4.visible);
        assert!(s4.bulk);
        assert_eq!(s4.done, 16);
        assert_eq!(s4.total, 16);
        assert_eq!(s4.pct, 100);
        assert_eq!(s4.line1, "Preparing shaders: 16 / 16 (100%)");

        // After 2 s idle since last active tick (t0 + 1.5s + 2.0s = t0 + 3.5s) -> hidden & reset.
        let s5 = state.update(
            t0 + Duration::from_millis(3600),
            CompileCounters { driver_done: 16, async_built: 16, compile_phase_bulk: true, presents: 1, ..Default::default() },
        );
        assert!(!s5.visible);

        // Next burst starts from 0 done (relative to idle_done = 16).
        let s6 = state.update(
            t0 + Duration::from_secs(4),
            CompileCounters {
                driver_building: 1,
                driver_done: 17,
                async_built: 17,
                queued: 3,
                presents: 1,
                ..Default::default()
            },
        );
        assert!(s6.visible);
        assert_eq!(s6.done, 1);
        assert_eq!(s6.total, 4);
        assert_eq!(s6.pct, 25);
    }

    #[test]
    fn gameplay_phase_uses_compact_compiling_shaders_format() {
        let mut state = OverlayState::new();
        let t0 = Instant::now();
        // Establish advancing frames (> 2 presents in 2 s).
        let _ = state.update(t0, CompileCounters { presents: 10, ..Default::default() });
        let snap = state.update(
            t0 + Duration::from_millis(500),
            CompileCounters {
                driver_building: 2,
                driver_done: 3,
                async_built: 3,
                queued: 3,
                presents: 40,
                ..Default::default()
            },
        );
        assert!(snap.visible);
        assert!(!snap.bulk);
        assert_eq!(snap.done, 3);
        assert_eq!(snap.total, 6);
        assert_eq!(snap.pct, 50);
        assert_eq!(snap.line1, "Compiling shaders: 3 / 6 (driver: 2 running)");
        assert!(snap.line2.is_none());
        assert_eq!(snap.pill_h, PILL_H_COMPACT);

        // Slow gameplay (`presents_in_2s <= 2`, `compile_phase_bulk == false`) with cached-blob
        // driver builds stays in compact "Compiling shaders" mode and shows active blob loads.
        let slow_gp = state.update(
            t0 + Duration::from_millis(700),
            CompileCounters {
                driver_blob_building: 2,
                driver_done: 3,
                async_built: 3,
                queued: 3,
                title_held: true,
                compile_phase_bulk: false,
                presents: 40,
                ..Default::default()
            },
        );
        assert!(slow_gp.visible);
        assert!(!slow_gp.bulk);
        assert_eq!(slow_gp.line1, "Compiling shaders: 3 / 6 (driver: 2 running)");
        assert!(slow_gp.line2.is_none());
        assert_eq!(slow_gp.pill_h, PILL_H_COMPACT);

        // Explicit `BulkCompile` phase flips to the full "Preparing shaders" pill.
        let bulk_snap = state.update(
            t0 + Duration::from_millis(800),
            CompileCounters {
                driver_building: 1,
                driver_done: 3,
                async_built: 3,
                queued: 3,
                compile_phase_bulk: true,
                presents: 40,
                ..Default::default()
            },
        );
        assert!(bulk_snap.visible);
        assert!(bulk_snap.bulk);
        assert!(bulk_snap.line1.starts_with("Preparing shaders:"));
        assert!(bulk_snap.line2.is_some());
        // `title_held` alone with zero pending compiles must NOT display "Preparing shaders"
        // (slow title loading or slow gameplay without shader work stays hidden).
        let mut quiet = OverlayState::new();
        let quiet_held = quiet.update(
            t0,
            CompileCounters { title_held: true, presents: 1, ..Default::default() },
        );
        assert!(!quiet_held.visible, "title_held with zero compiles must stay hidden");
    }

    #[test]
    fn completed_micro_batch_hides_immediately_without_zero_running_linger() {
        let mut state = OverlayState::new();
        let t0 = Instant::now();
        let _ = state.update(t0, CompileCounters { presents: 20, ..Default::default() });

        // 3-shader gameplay micro-batch starts with DXC running and 0 driver running.
        let s_dxc = state.update(
            t0 + Duration::from_millis(100),
            CompileCounters { dxc_running: 2, queued: 3, presents: 20, ..Default::default() },
        );
        assert!(s_dxc.visible);
        assert!(!s_dxc.bulk);
        assert_eq!(s_dxc.line1, "Compiling shaders: 0 / 3 (DXC: 2 running)");
        assert!(!s_dxc.line1.contains("driver: 0 running"));

        // Mid-burst gap (2 / 3 done, temporarily 0 active) bridges flicker without "(driver: 0 running)".
        let s_gap = state.update(
            t0 + Duration::from_millis(200),
            CompileCounters { driver_done: 2, async_built: 2, presents: 20, ..Default::default() },
        );
        assert!(s_gap.visible);
        assert_eq!(s_gap.line1, "Compiling shaders: 2 / 3");
        assert!(!s_gap.line1.contains("driver: 0 running"));

        // All 3 finish: must hide immediately (even 10 ms later, well inside GRACE_PERIOD).
        let s_done = state.update(
            t0 + Duration::from_millis(210),
            CompileCounters { driver_done: 3, async_built: 3, presents: 20, ..Default::default() },
        );
        assert!(!s_done.visible, "completed 3/3 micro-batch must hide immediately");

        // Incomplete abandoned burst still expires once GRACE_PERIOD elapses.
        let _ = state.update(
            t0 + Duration::from_secs(1),
            CompileCounters { driver_building: 1, driver_done: 3, async_built: 3, queued: 2, presents: 21, ..Default::default() },
        );
        let s_still = state.update(
            t0 + Duration::from_millis(2500),
            CompileCounters { driver_done: 4, async_built: 4, presents: 21, ..Default::default() },
        );
        assert!(s_still.visible);
        assert_eq!(s_still.line1, "Compiling shaders: 1 / 2");
        let s_expired = state.update(
            t0 + Duration::from_millis(3100),
            CompileCounters { driver_done: 4, async_built: 4, presents: 21, ..Default::default() },
        );
        assert!(!s_expired.visible);
    }

    #[test]
    fn cached_blob_burst_advances_done_when_driver_done_exceeds_async_done() {
        let mut state = OverlayState::new();
        let t0 = Instant::now();

        // Prior cold/synchronous builds pushed `driver_done` (50) well ahead of `async_built` (10).
        let idle = state.update(
            t0,
            CompileCounters { driver_done: 50, async_built: 10, presents: 30, ..Default::default() },
        );
        assert!(!idle.visible);

        // Later gameplay cached-blob micro-batch of 3 increments `async_built` (10 -> 13) while
        // `driver_done` stays constant at 50.
        let s0 = state.update(
            t0 + Duration::from_millis(100),
            CompileCounters {
                driver_blob_building: 2,
                driver_done: 50,
                async_built: 10,
                queued: 3,
                presents: 30,
                ..Default::default()
            },
        );
        assert!(s0.visible);
        assert_eq!(s0.done, 0);
        assert_eq!(s0.total, 3);
        assert_eq!(s0.line1, "Compiling shaders: 0 / 3 (driver: 2 running)");

        let s1 = state.update(
            t0 + Duration::from_millis(200),
            CompileCounters {
                driver_blob_building: 1,
                driver_done: 50,
                async_built: 12,
                queued: 1,
                presents: 30,
                ..Default::default()
            },
        );
        assert!(s1.visible);
        assert_eq!(s1.done, 2);
        assert_eq!(s1.total, 3);
        assert_eq!(s1.pct, 66);
        assert_eq!(s1.line1, "Compiling shaders: 2 / 3 (driver: 1 running)");

        // Once all 3 cached blobs finish (`async_built == 13`), per-counter delta reaches 3/3 and
        // hides immediately in SteadyState instead of stalling at 0/3 for GRACE_PERIOD.
        let s2 = state.update(
            t0 + Duration::from_millis(210),
            CompileCounters { driver_done: 50, async_built: 13, presents: 30, ..Default::default() },
        );
        assert!(!s2.visible, "completed cached-blob micro-batch must reach 3/3 and hide immediately");
    }

    #[test]
    fn rasterizer_draws_text_progress_bar_and_handles_edge_inputs() {
        let len = (OVERLAY_W * OVERLAY_H * 4) as usize;
        let mut buf0 = vec![0u8; len];
        let mut buf50 = vec![0u8; len];
        let mut buf100 = vec![0u8; len];

        let make_snap = |pct: u8| {
            let line1 = format!("Preparing shaders: {pct} / 100 ({pct}%)");
            let line2 = Some("Driver: 4 running, 12 queued".to_string());
            let pill_w = pill_logical_width(&line1, line2.as_deref());
            OverlaySnapshot {
                visible: true,
                bulk: true,
                done: pct as usize,
                total: 100,
                pct,
                line1,
                line2,
                pill_w,
                pill_h: PILL_H_FULL,
                stalled: false,
            }
        };

        rasterize(&make_snap(0), &mut buf0);
        rasterize(&make_snap(50), &mut buf50);
        rasterize(&make_snap(100), &mut buf100);

        let count_pixels_in = |buf: &[u8], y0: usize, y1: usize, pred: fn([u8; 4]) -> bool| -> usize {
            let mut n = 0;
            for y in y0..y1 {
                for x in 0..(OVERLAY_W as usize) {
                    let i = (y * OVERLAY_W as usize + x) * 4;
                    if pred([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]) {
                        n += 1;
                    }
                }
            }
            n
        };

        // Crisp white text pixels exist in Line 1 (rows 4..11) and secondary text in Line 2 (rows 14..21).
        let line1_lit = count_pixels_in(&buf50, 4, 11, |p| p[0] > 200 && p[1] > 200 && p[2] > 200);
        let line2_lit = count_pixels_in(&buf50, 14, 21, |p| p[0] > 150 && p[1] > 180 && p[2] > 200);
        assert!(line1_lit > 100, "expected visible line 1 text pixels, got {line1_lit}");
        assert!(line2_lit > 80, "expected visible line 2 text pixels, got {line2_lit}");

        // Progress bar bright cyan/green fill scales linearly from 0% -> 50% -> 100% (rows 25..29).
        let is_bar_fill = |p: [u8; 4]| p[1] > 180 && p[3] == 255;
        let fill0 = count_pixels_in(&buf0, 25, 29, is_bar_fill);
        let fill50 = count_pixels_in(&buf50, 25, 29, is_bar_fill);
        let fill100 = count_pixels_in(&buf100, 25, 29, is_bar_fill);
        assert_eq!(fill0, 0);
        assert!(fill50 > 0 && fill100 > fill50);
        assert!((fill50 as isize * 2 - fill100 as isize).abs() <= 8);

        // Never panics on empty, overlong, or non-ASCII text.
        let mut edge = vec![0u8; len];
        rasterize(
            &OverlaySnapshot {
                visible: true,
                bulk: false,
                done: 0,
                total: 0,
                pct: 0,
                line1: String::new(),
                line2: None,
                pill_w: MIN_PILL_W,
                pill_h: PILL_H_COMPACT,
                stalled: false,
            },
            &mut edge,
        );
        rasterize(
            &OverlaySnapshot {
                visible: true,
                bulk: true,
                done: 999_999,
                total: 999_999,
                pct: 100,
                line1: "X".repeat(200) + " – café 日本語 🚀",
                line2: Some("é".repeat(120)),
                pill_w: OVERLAY_W,
                pill_h: PILL_H_FULL,
                stalled: true,
            },
            &mut edge,
        );
    }

    #[test]
    fn overlay_scale_preserves_legible_screen_glyphs_across_resolutions_and_dpi() {
        // 4K back buffer in a 1280x720 window at 96 DPI (3x downscale):
        // need scale = ceil(16/7 * 3) = 7 so 7*7/3 = 16.3 px tall glyphs on screen.
        let s_4k_720 = compute_overlay_scale(3840, 2160, 1280, 720, 96, MIN_PILL_W, PILL_H_FULL);
        assert_eq!(s_4k_720, 7);
        assert!((s_4k_720 * FONT_H as u32) * 720 >= 16 * 2160);

        // 1080p back buffer in a 1280x720 window at 96 DPI (1.5x downscale): ceil(16/7 * 1.5) = 4.
        let s_1080_720 = compute_overlay_scale(1920, 1080, 1280, 720, 96, MIN_PILL_W, PILL_H_FULL);
        assert_eq!(s_1080_720, 4);

        // 1:1 1280x720 window at 96 DPI: ceil(16/7) = 3 -> 21 px tall glyphs.
        let s_720 = compute_overlay_scale(1280, 720, 1280, 720, 96, MIN_PILL_W, PILL_H_FULL);
        assert_eq!(s_720, 3);

        // 150% DPI (144) on 1920x1080 1:1 -> target = 24 px -> ceil(24/7) = 4 -> 28 px tall.
        let s_dpi150 = compute_overlay_scale(1920, 1080, 1920, 1080, 144, MIN_PILL_W, PILL_H_FULL);
        assert_eq!(s_dpi150, 4);

        // Viewport grows dynamically on downscaled 4K back buffer and clamps cleanly on tiny RTs.
        let (x4k, y4k, w4k, h4k) =
            overlay_viewport_scaled(3840, 2160, 1280, 720, 96, MIN_PILL_W, PILL_H_FULL);
        assert_eq!((x4k, y4k), (48.0, 48.0));
        assert_eq!((w4k, h4k), ((MIN_PILL_W * 7) as f32, (PILL_H_FULL * 7) as f32));

        let (xt, yt, wt, ht) = overlay_viewport_scaled(320, 120, 320, 120, 96, MIN_PILL_W, PILL_H_FULL);
        assert_eq!((xt, yt), (16.0, 16.0));
        assert!(wt <= 288.0 && ht <= 88.0);
        let (x2, y2, w2, h2) = overlay_viewport_scaled(24, 24, 24, 24, 96, MIN_PILL_W, PILL_H_FULL);
        assert_eq!((x2, y2, w2, h2), (0.0, 0.0, 24.0, 24.0));
    }

    #[test]
    fn stall_flag_tracks_present_advances_and_400ms_threshold() {
        let mut state = OverlayState::new();
        let t0 = Instant::now();
        let s0 = state.update(t0, CompileCounters { driver_building: 1, presents: 5, ..Default::default() });
        assert!(s0.visible);
        assert!(!s0.stalled);

        let s1 = state.update(
            t0 + Duration::from_millis(399),
            CompileCounters { driver_building: 1, presents: 5, ..Default::default() },
        );
        assert!(!s1.stalled);

        let s2 = state.update(
            t0 + Duration::from_millis(400),
            CompileCounters { driver_building: 1, presents: 5, ..Default::default() },
        );
        assert!(s2.stalled);

        // Recording a new title present clears the stall flag immediately.
        state.note_present(t0 + Duration::from_millis(450), 6);
        let s3 = state.update(
            t0 + Duration::from_millis(500),
            CompileCounters { driver_building: 1, presents: 6, ..Default::default() },
        );
        assert!(!s3.stalled);
    }

    #[test]
    fn long_driver_compile_shows_live_elapsed_seconds_after_five_seconds() {
        let mut state = OverlayState::new();
        let t0 = Instant::now();
        let short = state.update(
            t0,
            CompileCounters {
                driver_building: 2,
                queued: 5,
                longest_driver_ms: 4_999,
                presents: 0,
                ..Default::default()
            },
        );
        assert_eq!(short.line2.as_deref(), Some("Driver: 2 running, 5 queued"));

        let long = state.update(
            t0 + Duration::from_secs(124),
            CompileCounters {
                driver_building: 2,
                queued: 5,
                longest_driver_ms: 124_600,
                presents: 0,
                ..Default::default()
            },
        );
        assert_eq!(long.line2.as_deref(), Some("Driver: 2 running (124s), 5 queued"));
    }

    #[test]
    fn gpu_compositor_renders_overlay_when_visible_and_preserves_bg_when_hidden() {
        use windows::core::Interface;
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory6};
        use windows::Win32::System::Threading::CreateEventW;

        unsafe {
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory6>() else {
                eprintln!("skipping GPU compile overlay test: no DXGI factory");
                return;
            };
            let hw = crate::gpu::adapter::hardware(&factory);
            let Ok(created) = crate::gpu::adapter::create_device(&factory, &hw) else {
                eprintln!("skipping GPU compile overlay test: no D3D12 device");
                return;
            };
            eprintln!("compile_overlay GPU test adapter: {}", created.name);
            let dev = created.device;

            let q: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("CreateCommandQueue");
            let alloc: ID3D12CommandAllocator = dev
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("CreateCommandAllocator");
            let list: ID3D12GraphicsCommandList = dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("CreateCommandList");
            list.Close().expect("Close");
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            let event = CreateEventW(None, false, false, None).expect("CreateEventW");

            let (rt_w, rt_h) = (960u32, 180u32);
            let fmt = DXGI_FORMAT_R8G8B8A8_UNORM;

            // Source plane filled with uniform mid-blue (40, 80, 160, 255) so we can verify
            // both untouched background when hidden and blended overlay pill when visible.
            let src_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: rt_w as u64,
                Height: rt_h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut src_tex: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &src_desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut src_tex,
            )
            .expect("create src_tex");
            let src_tex = src_tex.unwrap();

            let mut dst_tex: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &src_desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut dst_tex,
            )
            .expect("create dst_tex");
            let dst_tex = dst_tex.unwrap();

            let rtv_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .expect("rtv_heap");
            let src_rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            dev.CreateRenderTargetView(&src_tex, None, src_rtv);

            let mut comp = super::super::Compositor::new(&dev).expect("Compositor::new");
            let mut overlay = CompileOverlay::new(&dev).expect("CompileOverlay::new");
            let planes = vec![(src_tex.clone(), src_desc, [0.0f32, 0.0, 1.0, 1.0])];
            let mut fence_val = 0u64;

            let bg_f = [40.0 / 255.0, 80.0 / 255.0, 160.0 / 255.0, 1.0];

            // Helper to run one composite pass and read back all RGBA8 pixels from `dst_tex`.
            let mut run_pass = |snap: Option<&OverlaySnapshot>, slot: usize, first: bool| -> Vec<[u8; 4]> {
                alloc.Reset().expect("alloc reset");
                list.Reset(&alloc, None).expect("list reset");
                if first {
                    list.ClearRenderTargetView(src_rtv, &bg_f, None);
                    list.ResourceBarrier(&[transition(
                        &src_tex,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    )]);
                }
                let ov_draw = snap.filter(|s| s.visible).map(|s| overlay.prepare(&list, s, slot));
                assert!(
                    comp.record(&dev, &list, &dst_tex, rt_w, rt_h, fmt, &planes, slot, ov_draw.as_ref(), false),
                    "Compositor::record failed"
                );
                list.ResourceBarrier(&[transition(
                    &dst_tex,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let (rb, fp) = super::super::readback_copy(&list, &dst_tex, &src_desc).expect("readback_copy");
                list.ResourceBarrier(&[transition(
                    &dst_tex,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
                list.Close().expect("list close");
                let cl: ID3D12CommandList = list.cast().unwrap();
                q.ExecuteCommandLists(&[Some(cl)]);
                fence_val += 1;
                q.Signal(&fence, fence_val).expect("Signal");
                crate::gpu::fence::wait(&fence, fence_val, &dev, Some(event), 5000).expect("fence wait");
                overlay.commit_upload();

                let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut ptr)).expect("Map");
                let pitch = fp.Footprint.RowPitch as usize;
                let base = (ptr as *const u8).add(fp.Offset as usize);
                let mut out = Vec::with_capacity((rt_w * rt_h) as usize);
                for y in 0..(rt_h as usize) {
                    let row = std::slice::from_raw_parts(base.add(y * pitch), (rt_w * 4) as usize);
                    for x in 0..(rt_w as usize) {
                        out.push([row[x * 4], row[x * 4 + 1], row[x * 4 + 2], row[x * 4 + 3]]);
                    }
                }
                rb.Unmap(0, None);
                out
            };

            // Pass 1: overlay hidden -> every pixel matches the uniform background (40, 80, 160).
            let hidden = OverlaySnapshot::default();
            let px_hidden = run_pass(Some(&hidden), 0, true);
            for (idx, p) in px_hidden.iter().enumerate() {
                assert!(
                    (p[0] as i32 - 40).abs() <= 2
                        && (p[1] as i32 - 80).abs() <= 2
                        && (p[2] as i32 - 160).abs() <= 2,
                    "hidden pass altered pixel {idx}: got {p:?}"
                );
            }

            // Pass 2: overlay visible at 50% progress in top-left corner, point-scaled cleanly.
            let line1 = "Preparing shaders: 50 / 100 (50%)".to_string();
            let line2 = Some("Driver: 4 running, 50 queued".to_string());
            let pill_w = pill_logical_width(&line1, line2.as_deref());
            let visible = OverlaySnapshot {
                visible: true,
                bulk: true,
                done: 50,
                total: 100,
                pct: 50,
                line1,
                line2,
                pill_w,
                pill_h: PILL_H_FULL,
                stalled: false,
            };
            let px_vis = run_pass(Some(&visible), 1, false);
            let at = |x: u32, y: u32| px_vis[(y * rt_w + x) as usize];
            let scale = compute_overlay_scale(rt_w, rt_h, rt_w, rt_h, 96, pill_w, PILL_H_FULL);
            assert!(scale >= 2, "expected integer scale >= 2 on 960x180 RT, got {scale}");

            // Outside the pill (e.g. bottom-right): background untouched.
            let outside = at(900, 160);
            assert!(
                (outside[0] as i32 - 40).abs() <= 2
                    && (outside[1] as i32 - 80).abs() <= 2
                    && (outside[2] as i32 - 160).abs() <= 2,
                "outside pixel altered: {outside:?}"
            );

            // Inside the pill padding area (dark opaque pill blended over (40, 80, 160)):
            let pill_bg = at(16 + (pill_w - 4) * scale, 16 + 4 * scale);
            assert!(
                pill_bg[2] < 60,
                "expected dark opaque pill background, got {pill_bg:?}"
            );

            // Bright crisp white text pixels rendered in Line 1 (logical y = 4..11, scaled).
            let mut text_pixels = 0usize;
            for y in (16 + 4 * scale)..(16 + 11 * scale) {
                for x in (16 + PAD_X as u32 * scale)..(16 + (pill_w - PAD_X as u32) * scale) {
                    let p = at(x, y);
                    if p[0] > 200 && p[1] > 200 && p[2] > 200 {
                        text_pixels += 1;
                    }
                }
            }
            assert!(text_pixels > 400, "expected bright scaled text pixels in GPU RT, got {text_pixels}");

            // Progress bar at 50% (logical rows 25..29): left half bright cyan/green, right half dark track!
            let bar_x0 = 16 + (PAD_X as u32 + 2) * scale;
            let bar_mid = 16 + (pill_w / 2) * scale;
            let bar_x1 = 16 + (pill_w - PAD_X as u32 - 2) * scale;
            let mut bar_left_lit = 0usize;
            let mut bar_right_lit = 0usize;
            for y in (16 + 25 * scale)..(16 + 29 * scale) {
                for x in bar_x0..(bar_mid - 4 * scale) {
                    if at(x, y)[1] > 180 {
                        bar_left_lit += 1;
                    }
                }
                for x in (bar_mid + 4 * scale)..bar_x1 {
                    if at(x, y)[1] > 180 {
                        bar_right_lit += 1;
                    }
                }
            }
            assert!(bar_left_lit > 400, "expected filled left half of 50% bar, got {bar_left_lit}");
            assert_eq!(bar_right_lit, 0, "expected unfilled right half of 50% bar, got {bar_right_lit}");

            // Pass 3: record_overlay_only with dark clear background (0-FPS stall refresh path)
            // and compact 1-line gameplay pill at 75% progress.
            let c_line1 = "Compiling shaders: 3 / 4 (driver: 1 running)".to_string();
            let c_pill_w = pill_logical_width(&c_line1, None);
            let compact = OverlaySnapshot {
                visible: true,
                bulk: false,
                done: 3,
                total: 4,
                pct: 75,
                line1: c_line1,
                line2: None,
                pill_w: c_pill_w,
                pill_h: PILL_H_COMPACT,
                stalled: true,
            };
            let c_scale = compute_overlay_scale(rt_w, rt_h, rt_w, rt_h, 96, c_pill_w, PILL_H_COMPACT);
            alloc.Reset().expect("alloc reset");
            list.Reset(&alloc, None).expect("list reset");
            let ov_compact = overlay.prepare(&list, &compact, 0);
            let clear_bg = [0.055f32, 0.071, 0.102, 1.0];
            assert!(
                comp.record_overlay_only(&dev, &list, &dst_tex, rt_w, rt_h, fmt, Some(clear_bg), &ov_compact, 0),
                "record_overlay_only failed"
            );
            list.ResourceBarrier(&[transition(
                &dst_tex,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let (rb3, fp3) = super::super::readback_copy(&list, &dst_tex, &src_desc).expect("readback_copy 3");
            list.ResourceBarrier(&[transition(
                &dst_tex,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
            list.Close().expect("list close");
            let cl3: ID3D12CommandList = list.cast().unwrap();
            q.ExecuteCommandLists(&[Some(cl3)]);
            fence_val += 1;
            q.Signal(&fence, fence_val).expect("Signal 3");
            crate::gpu::fence::wait(&fence, fence_val, &dev, Some(event), 5000).expect("fence wait 3");
            overlay.commit_upload();

            let mut ptr3: *mut std::ffi::c_void = std::ptr::null_mut();
            rb3.Map(0, None, Some(&mut ptr3)).expect("Map 3");
            let pitch3 = fp3.Footprint.RowPitch as usize;
            let base3 = (ptr3 as *const u8).add(fp3.Offset as usize);
            let at3 = |x: u32, y: u32| -> [u8; 4] {
                let p = base3.add(y as usize * pitch3 + x as usize * 4);
                [*p, *p.add(1), *p.add(2), *p.add(3)]
            };
            // Cleared dark slate background outside pill and below compact pill height.
            let bg_far = at3(900, 160);
            let bg_below = at3(100, 16 + PILL_H_COMPACT * c_scale + 8);
            assert!(
                (bg_far[0] as i32 - 14).abs() <= 2 && (bg_far[1] as i32 - 18).abs() <= 2 && (bg_far[2] as i32 - 26).abs() <= 2,
                "unexpected cleared bg_far: {bg_far:?}"
            );
            assert_eq!(bg_below, bg_far, "compact pill must not draw past PILL_H_COMPACT");

            // Compact bar (logical rows 15..19) at 75%: left 65% lit, far right 15% unlit.
            let cb_x0 = 16 + (PAD_X as u32 + 2) * c_scale;
            let cb_lit_end = 16 + (c_pill_w * 60 / 100) * c_scale;
            let cb_dark_start = 16 + (c_pill_w * 82 / 100) * c_scale;
            let cb_x1 = 16 + (c_pill_w - PAD_X as u32 - 2) * c_scale;
            let mut compact_left = 0usize;
            let mut compact_right = 0usize;
            for y in (16 + 15 * c_scale)..(16 + 19 * c_scale) {
                for x in cb_x0..cb_lit_end {
                    if at3(x, y)[1] > 180 {
                        compact_left += 1;
                    }
                }
                for x in cb_dark_start..cb_x1 {
                    if at3(x, y)[1] > 180 {
                        compact_right += 1;
                    }
                }
            }
            assert!(compact_left > 400, "expected lit compact progress bar, got {compact_left}");
            assert_eq!(compact_right, 0, "expected unlit tail of 75% compact progress bar, got {compact_right}");
            rb3.Unmap(0, None);

            let _ = CloseHandle(event);
        }
    }

    #[test]
    fn split_ui_fits_within_overlay_width_and_default_unchanged() {
        let now = Instant::now();
        // Default OFF keeps exact legacy text.
        let mut st_off = OverlayState::new();
        let snap_off = st_off.update(
            now,
            CompileCounters {
                driver_building: 1,
                queued: 5,
                compile_phase_bulk: true,
                split_ui: false,
                ..Default::default()
            },
        );
        assert_eq!(snap_off.line1, "Preparing shaders: 0 / 5 (0%)");
        assert_eq!(snap_off.line2.as_deref(), Some("Driver: 1 running, 5 queued"));

        // Opt-in split UI ignores pre-existing in-process prep `driver_done` on first sample
        // and keeps both bulk and compact lines within OVERLAY_W (<= 72 ASCII chars).
        let mut st_on = OverlayState::new();
        let snap_bulk = st_on.update(
            now,
            CompileCounters {
                driver_done: 1889,
                driver_cache_hits: 50,
                async_built: 10,
                driver_building: 1,
                queued: 4,
                compile_phase_bulk: true,
                split_ui: true,
                ..Default::default()
            },
        );
        assert_eq!(snap_bulk.done, 0, "pre-existing prep driver_done must not skew burst #1");
        assert!(snap_bulk.line1.len() <= 72, "{}", snap_bulk.line1);
        let l2 = snap_bulk.line2.as_deref().unwrap();
        assert!(l2.len() <= 72 && l2.contains("Compiled:0 Cached:0 Wait:3 Run:1"), "{l2}");

        let snap_compact = st_on.update(
            now + Duration::from_millis(200),
            CompileCounters {
                driver_done: 1891,
                driver_cache_hits: 55,
                async_built: 17,
                driver_building: 1,
                queued: 2,
                presents: 10,
                compile_phase_bulk: false,
                split_ui: true,
                ..Default::default()
            },
        );
        assert!(snap_compact.line1.len() <= 72, "{}", snap_compact.line1);
        assert!(snap_compact.line1.contains("C:2 H:5 W:1"), "{}", snap_compact.line1);
        assert!(snap_compact.pill_w <= OVERLAY_W);
    }
}

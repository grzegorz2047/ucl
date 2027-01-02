//! Pre-entry shader preparation in the same HWND that later owns the DXGI swap chain.
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{HWND, LRESULT, WPARAM};
use windows_sys::Win32::Foundation::{RECT, WAIT_OBJECT_0};
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::Threading::WaitForSingleObject;
use windows_sys::Win32::UI::WindowsAndMessaging::*;
use crate::config::Boot;
use crate::shaders::{LaunchPreparation, prepare_for_launch};
use crate::util::wide;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static SCREEN: Mutex<Option<Screen>> = Mutex::new(None);
const READY: u32 = WM_APP + 0x40;

struct Screen {
    progress: Arc<LaunchPreparation>,
    start: Instant,
    clock: StallClock,
    eta: EtaTracker,
    ready: bool,
}

impl Screen {
    fn release(&mut self) -> bool {
        self.ready = !self.progress.cancel.load(Ordering::Relaxed) &&
            (!self.progress.corpus.load(Ordering::Acquire) || self.progress.check_corpus_complete().is_ok());
        self.ready
    }
}

fn format_progress_log(
    done: usize,
    total: usize,
    workers: usize,
    graphics: bool,
    corpus: bool,
    elapsed_s: u64,
    split: Option<(usize, usize, usize)>,
) -> String {
    let unit = if corpus { "pipeline recipes" } else if graphics { "graphics pipelines" } else { "records" };
    let action = if corpus {
        "confirmed by the graphics driver".into()
    } else if graphics {
        format!("processed by {workers} workers")
    } else if workers != 0 {
        format!("checked for pipelines by {workers} workers")
    } else {
        "processed".into()
    };
    match split {
        Some((c, h, w)) => format!(
            "Shader preparation: {done} of {total} {unit} {action} after {elapsed_s} s (compiled={c}, cached={h}, waiting={w})"
        ),
        None => format!("Shader preparation: {done} of {total} {unit} {action} after {elapsed_s} s"),
    }
}

fn format_count_line(
    done: usize,
    total: usize,
    workers: usize,
    graphics: bool,
    corpus: bool,
    split: Option<(usize, usize, usize)>,
) -> String {
    let base = if corpus {
        format!("{done} / {total} pipeline recipes confirmed by the driver")
    } else if total == 0 {
        "Reading shader records…".into()
    } else if graphics {
        format!("{done} / {total} graphics pipelines processed by {workers} worker processes")
    } else if workers != 0 {
        format!("{done} / {total} records checked by {workers} worker processes")
    } else {
        format!("{done} / {total} records processed")
    };
    match split {
        Some((c, h, w)) if total > 0 => format!("{base}  ·  Compiled {c} · Cached {h} · Waiting {w}"),
        _ => base,
    }
}

pub(super) fn active() -> bool { ACTIVE.load(Ordering::Acquire) }

pub(crate) fn before_guest(boot: &Boot) -> Result<(), String> {
    // This handle was opened by the launcher on itself, then inherited by this host.
    let parent = std::env::var("UCL_PREPARATION_PARENT").ok()
        .and_then(|s| s.parse::<usize>().ok()).filter(|&h| h != 0)
        .map(|h| unsafe { OwnedHandle::from_raw_handle(h as _) });
    let menu = std::env::var_os("UCL_PREPARATION_MENU").is_some();
    std::env::remove_var("UCL_PREPARATION_PARENT");
    std::env::remove_var("UCL_PREPARATION_MENU");
    let root = &boot.game_root;
    let corpus = root.join(".ucl/pso-corpus").try_exists().map_err(|e| e.to_string())?;
    // `UCL_PREPARE=0`: the title starts at once and builds what it uses as it goes (it stands
    // still for those builds): for a look at a change without the wait
    if !corpus && std::env::var("UCL_PREPARE").is_ok_and(|v| v.trim() == "0") {
        crate::xlog_info!("Shader preparation left out (UCL_PREPARE=0): the title builds what it uses as it goes");
        return Ok(());
    }
    let history = crate::hle::d3d12x::gfx_records::path().try_exists().map_err(|e| e.to_string())?;
    if !corpus && !history && (boot.config.graphics.eq_ignore_ascii_case("null") ||
        (!crate::shaders::embedded_compute::enabled() && !root.join("shaders.rpf").try_exists().map_err(|e| e.to_string())? && !root.join("shaders").is_dir())) {
        return Ok(());
    }
    // (the shader records earlier runs of the title used go first and alone: the rest are built
    // when the title asks for them; `UCL_PREPARE_ALL=1` prepares every record)
    let only = Some(crate::hle::d3d12x::pso_async::earlier_used_shaders())
        .filter(|used| !used.is_empty() && !std::env::var("UCL_PREPARE_ALL").is_ok_and(|v| v.trim() == "1"));
    if let Some(used) = &only {
        crate::xlog_info!("Shader preparation: only the {} shaders earlier runs used (UCL_PREPARE_ALL=1: every record)", used.len());
    }
    let progress = Arc::new(LaunchPreparation { adapter: boot.config.d3d12_adapter.clone(), only, ..Default::default() });
    let hwnd = if super::enabled() {
        *SCREEN.lock().unwrap() = Some(Screen { progress: progress.clone(), start: Instant::now(), clock: StallClock::default(), eta: EtaTracker::default(), ready: false });
        ACTIVE.store(true, Ordering::Release);
        let Some(hwnd) = super::ensure_window() else {
            ACTIVE.store(false, Ordering::Release);
            *SCREEN.lock().unwrap() = None;
            return Err("Could not create the presentation window for pipeline preparation".into());
        };
        crate::xlog_info!("Shader preparation window {:#x}", hwnd.0 as usize);
        Some(hwnd)
    } else { None };
    let result = std::thread::scope(|scope| {
        // (history preparation builds pipelines on this thread: the workers' stack)
        let worker = crate::shaders::worker_thread("ucl-prepare".into())
            .spawn_scoped(scope, || prepare_for_launch(root, &progress))
            .expect("the shader preparation thread");
        // (a line every 5 s: a log that stands still for long reads as a frozen process)
        let (began, mut said) = (Instant::now(), Instant::now());
        while !worker.is_finished() {
            if said.elapsed() >= Duration::from_secs(5) {
                said = Instant::now();
                let workers = progress.workers.load(Ordering::Relaxed);
                let graphics = progress.graphics.load(Ordering::Relaxed);
                let corpus = progress.corpus.load(Ordering::Acquire);
                let split = crate::hle::d3d12x::pso_async::shader_prep_trace_enabled()
                    .then(|| progress.phase_counts());
                crate::xlog_info!(
                    "{}",
                    format_progress_log(
                        progress.done.load(Ordering::Relaxed),
                        progress.total.load(Ordering::Relaxed),
                        workers,
                        graphics,
                        corpus,
                        began.elapsed().as_secs(),
                        split,
                    )
                );
            }
            if let Some(parent) = &parent {
                if unsafe { WaitForSingleObject(parent.as_raw_handle(), 80) } == WAIT_OBJECT_0 {
                    // The launcher was stopped during preparation. Do not leave an orphan compile or start the title.
                    std::process::exit(2);
                }
            } else { std::thread::sleep(Duration::from_millis(80)); }
        }
        worker.join().map_err(|_| "Shader preparation worker stopped unexpectedly")?
    });
    let mut result = if progress.cancel.load(Ordering::Relaxed) { Err("Shader preparation cancelled".into()) } else { result };
    if let Some(hwnd) = hwnd {
        if result.is_ok() {
            // Complete painting on the window's owner thread before the guest can draw.
            if unsafe { SendMessageW(hwnd.0, READY, 0, 0) } == 0 {
                result = Err("Shader preparation cancelled".into());
            }
        } else if let Err(e) = &result {
            if menu && !progress.cancel.load(Ordering::Relaxed) {
                unsafe { MessageBoxW(hwnd.0, wide(e).as_ptr(), wide("UCL – Shader preparation failed").as_ptr(), MB_OK | MB_ICONERROR); }
            }
        }
        ACTIVE.store(false, Ordering::Release);
        *SCREEN.lock().unwrap() = None;
    }
    result
}

pub(super) unsafe fn on_message(hwnd: HWND, msg: u32, wp: WPARAM) -> Option<LRESULT> {
    if !active() { return None; }
    match msg {
        WM_PAINT => {
            let mut guard = SCREEN.lock().unwrap();
            if let Some(s) = guard.as_mut() { paint(hwnd, s); }
        }
        WM_ERASEBKGND => return Some(LRESULT(1)),
        WM_TIMER if wp.0 == super::COMPILE_TIMER => { InvalidateRect(hwnd.0, std::ptr::null(), 0); }
        WM_CLOSE => {
            if let Some(s) = SCREEN.lock().unwrap().as_ref() { s.progress.cancel.store(true, Ordering::Relaxed); }
            InvalidateRect(hwnd.0, std::ptr::null(), 0);
        }
        READY => {
            {
                let mut view = SCREEN.lock().unwrap();
                let s = view.as_mut()?;
                if !s.release() { return Some(LRESULT(0)); }
            }
            RedrawWindow(hwnd.0, std::ptr::null(), std::ptr::null_mut(), RDW_INVALIDATE | RDW_UPDATENOW);
            crate::hle::kbm::attach(hwnd.0);
            ACTIVE.store(false, Ordering::Release);
            return Some(LRESULT(1));
        }
        _ => return None,
    }
    Some(LRESULT(0))
}

unsafe fn fill(dc: HDC, rect: RECT, color: u32) {
    let brush = CreateSolidBrush(color);
    FillRect(dc, &rect, brush);
    DeleteObject(brush);
}

unsafe fn text(dc: HDC, rect: RECT, value: &str, size: i32, weight: i32, color: u32, align: u32) {
    let font = CreateFontW(-size, 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET as _, 0, 0, CLEARTYPE_QUALITY as _, 0, wide("Segoe UI").as_ptr());
    let old = SelectObject(dc, font);
    SetTextColor(dc, color);
    let utf = wide(value);
    let mut rect = rect;
    DrawTextW(dc, utf.as_ptr(), (utf.len()-1) as i32, &mut rect, DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | DT_END_ELLIPSIS | align);
    SelectObject(dc, old);
    DeleteObject(font);
}

/// A projected wireframe whose illuminated columns follow confirmed progress.
unsafe fn draw_surface(dc: HDC, rect: RECT, pct: usize) {
    use windows_sys::Win32::Foundation::POINT;
    const COLS: i32 = 24;
    const ROWS: i32 = 8;
    let vertex = |col: i32, row: i32| {
        let u = col as f64 / COLS as f64;
        let v = row as f64 / ROWS as f64;
        let hill = |x: f64, z: f64, height: f64| height * (-20.0*(u-x).powi(2) - 6.0*(v-z).powi(2)).exp();
        let elevation = hill(0.35, 0.41, 0.53) + hill(0.68, 0.55, 0.34);
        POINT { x: rect.left + ((rect.right-rect.left) as f64*(0.80*u + 0.19*(1.0-v))) as i32,
                y: rect.top + ((rect.bottom-rect.top) as f64*(0.42 + 0.55*v - elevation)) as i32 }
    };
    let shadow = CreatePen(PS_SOLID, 1, 0x4d4734);
    let lit = CreatePen(PS_SOLID, 1, 0x97cc86);
    let base = CreateSolidBrush(0x28251b);
    let old_pen = SelectObject(dc, shadow);
    let old_brush = SelectObject(dc, base);
    for row in 0..ROWS {
        for col in 0..COLS {
            let points = [vertex(col,row),vertex(col+1,row),vertex(col+1,row+1),vertex(col,row+1)];
            SelectObject(dc, if 100*(col+1) as usize <= COLS as usize*pct { lit } else { shadow });
            Polygon(dc, points.as_ptr(), points.len() as i32);
            MoveToEx(dc, points[0].x, points[0].y, std::ptr::null_mut());
            LineTo(dc, points[2].x, points[2].y);
        }
    }
    SelectObject(dc, old_brush);
    SelectObject(dc, old_pen);
    DeleteObject(base); DeleteObject(shadow); DeleteObject(lit);
}

unsafe fn paint(hwnd: HWND, s: &mut Screen) {
    let mut ps: PAINTSTRUCT = std::mem::zeroed();
    let dest = BeginPaint(hwnd.0, &mut ps);
    let mut rc = RECT::default();
    GetClientRect(hwnd.0, &mut rc);
    if rc.right > 0 && rc.bottom > 0 {
        let dc = CreateCompatibleDC(dest);
        let bitmap = CreateCompatibleBitmap(dest, rc.right, rc.bottom);
        let old = SelectObject(dc, bitmap);
        SetBkMode(dc, TRANSPARENT as i32);
        fill(dc, rc, 0x201815);
        let scale = |px: i32| (px * GetDeviceCaps(dc, LOGPIXELSY as i32).max(96)) / 96;
        let width = scale(560).min((rc.right - scale(40)).max(1));
        let x = (rc.right - width) / 2;
        let art = if rc.bottom >= scale(300) && width >= scale(300) { scale(132) } else { 0 };
        let top = ((rc.bottom - scale(150) - art) / 2).max(0);
        let y = top + art;
        let row = |top, bottom| RECT { left: x, right: x+width, top: y+scale(top), bottom: y+scale(bottom) };
        let done = s.progress.done.load(Ordering::Relaxed);
        let total = s.progress.total.load(Ordering::Relaxed);
        let pct = percent(done, total, s.ready);
        if art != 0 {
            draw_surface(dc, RECT { left: x, right: x+width, top, bottom: y-scale(14) }, pct);
        }
        let elapsed_dur = s.start.elapsed();
        let (quiet, last) = s.clock.sample(done, elapsed_dur);
        let workers = s.progress.workers.load(Ordering::Relaxed);
        let graphics = workers != 0 && s.progress.graphics.load(Ordering::Relaxed);
        let corpus = s.progress.corpus.load(Ordering::Acquire);
        let heading = if s.progress.cancel.load(Ordering::Relaxed) { "Cancelling preparation" } else if s.ready { "Ready to launch" }
            else if corpus { "Preparing pipeline cache" } else if graphics { "Building graphics pipelines" } else if workers != 0 { "Building pipelines" } else { "Preparing shaders" };
        let mut title = row(0,48);
        title.right -= scale(84);
        text(dc, title, heading, scale(31), 600, 0xf7f5f1, DT_LEFT);
        text(dc, row(0,48), &format!("{pct}%"), scale(27), 600, 0xdfd09a, DT_RIGHT);
        let bar = row(62,72);
        fill(dc, bar, 0x4b4038);
        fill(dc, RECT {right: x+(width as i64 * pct as i64/100) as i32, ..bar}, 0xbdb458);
        let split = crate::hle::d3d12x::pso_async::shader_prep_trace_enabled()
            .then(|| s.progress.phase_counts());
        let count = format_count_line(done, total, workers, graphics, corpus, split);
        text(dc, row(87,112), &count, scale(17), 400, 0xe1dcd7, DT_LEFT);
        let elapsed = elapsed_dur.as_secs();
        let eta = s.eta.sample(done, total, (corpus, graphics), elapsed_dur, s.ready);
        let mut times = format!("Elapsed {}:{:02}", elapsed / 60, elapsed % 60);
        if let Some(eta) = eta { times.push_str(&format!("  ·  {eta}")); }
        times.push_str(&format!("  ·  {quiet} s since last progress"));
        if let Some(ago) = last { times.push_str(&format!("  ·  Last stall ended {ago} s ago")); }
        text(dc, row(117,145), &times, scale(14), 400, 0xb4aaa4, DT_LEFT);
        BitBlt(dest, 0, 0, rc.right, rc.bottom, dc, 0, 0, SRCCOPY);
        SelectObject(dc, old);
        DeleteObject(bitmap);
        DeleteDC(dc);
    }
    EndPaint(hwnd.0, &ps);
}

#[derive(Default)]
struct StallClock {
    done: usize,
    advanced_at: Duration,
    last_stall_ended: Option<Duration>,
}

impl StallClock {
    fn sample(&mut self, done: usize, now: Duration) -> (u64, Option<u64>) {
        if done != self.done {
            if now - self.advanced_at >= Duration::from_secs(5) {
                self.last_stall_ended = Some(now);
            }
            self.done = done;
            self.advanced_at = now;
        }
        ((now - self.advanced_at).as_secs(), self.last_stall_ended.map(|end| (now - end).as_secs()))
    }
}

fn percent(done: usize, total: usize, ready: bool) -> usize {
    if ready { 100 } else { done.saturating_mul(100).checked_div(total).unwrap_or(0).min(99) }
}

/// Estimated time remaining once at least 3 items have finished over at least 2 seconds.
fn format_eta(done: usize, total: usize, elapsed: Duration, ready: bool) -> Option<String> {
    if ready || done < 3 || total <= done || elapsed < Duration::from_secs(2) {
        return None;
    }
    let remaining = (total - done) as f64;
    let rate = done as f64 / elapsed.as_secs_f64();
    if rate <= 0.0 || !rate.is_finite() {
        return None;
    }
    let secs = ((remaining / rate).round() as u64).max(1);
    Some(if secs < 60 {
        format!("~{secs}s remaining")
    } else if secs < 3600 {
        format!("~{}m {}s remaining", secs / 60, secs % 60)
    } else {
        format!("~{}h {}m remaining", secs / 3600, (secs % 3600) / 60)
    })
}

/// Resets the ETA clock when preparation moves to a new phase (e.g. records -> graphics pipelines).
#[derive(Default)]
struct EtaTracker {
    phase_started_at: Option<Duration>,
    last_done: usize,
    last_kind: (bool, bool),
}

impl EtaTracker {
    fn sample(&mut self, done: usize, total: usize, kind: (bool, bool), now: Duration, ready: bool) -> Option<String> {
        if self.phase_started_at.is_none() || kind != self.last_kind || done < self.last_done {
            self.phase_started_at = Some(now);
            self.last_kind = kind;
        }
        self.last_done = done;
        let elapsed = now.saturating_sub(self.phase_started_at.unwrap_or(now));
        format_eta(done, total, elapsed, ready)
    }
}

#[cfg(test)]
mod tests;

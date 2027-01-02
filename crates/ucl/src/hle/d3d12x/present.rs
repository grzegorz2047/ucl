//! Presentation for the real backend.
//!
//! Console titles do not use DXGI swap chains: they render into their own back buffers
//! and call `PresentX` – command queue slot 30, `PresentX(planeCount, planes, parameters)`
//! with plane 0 `{ u64 frame token; u32 resource count @8; ID3D12Resource** @0x10 }` (as
//! observed on game B). UCL presents that resource in its own window at once and tells the
//! frame clock (`frame`) the token flipped.
//!
//! Until a title's first `PresentX`, a fallback guesses the frame: UCL remembers which
//! resource every RTV descriptor points to and the first render target of each command list,
//! and after ExecuteCommandLists presents the latest back-buffer-like render target – on a
//! call of another console-only queue method, or rate-limited after submissions.
//!
//! The back buffer is copied on the title's own queue (implicit promotion from
//! COMMON/PRESENT state, which consoles require before PresentX).

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Condvar, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use crate::hle::frame_rate::FrameRate;

use windows::core::{Interface, HSTRING, PCWSTR};
use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MonitorFromPoint, MONITORINFO, MONITOR_DEFAULTTONEAREST, MONITOR_DEFAULTTOPRIMARY, MONITOR_FROM_FLAGS};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::CreateEventW;
use windows::Win32::UI::WindowsAndMessaging::*;

use crate::gpu::fence::{self, FenceError};
use crate::stubs::StubInfo;
use super::barrier_stats::{present_part, PresentPart};

static RTVS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);
static LISTS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);
static CANDIDATE: Mutex<Option<(usize, usize)>> = Mutex::new(None); // (queue, resource) – resource AddRef'd
static PRESENTS: AtomicU64 = AtomicU64::new(0);
/// Present times while a benchmark measures (`host::bench`, `UCL_BENCH_SECONDS`); off otherwise.
static BENCH_RECORDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static BENCH_FRAMES: Mutex<Vec<Instant>> = Mutex::new(Vec::new());

/// Start (`true`) or stop (`false`) recording present times; stopping returns them.
pub fn bench_record(on: bool) -> Vec<Instant> {
    let mut frames = BENCH_FRAMES.lock().unwrap_or_else(|e| e.into_inner());
    BENCH_RECORDING.store(on, Ordering::Release);
    std::mem::take(&mut *frames)
}

fn bench_frame() {
    if BENCH_RECORDING.load(Ordering::Acquire) {
        BENCH_FRAMES.lock().unwrap_or_else(|e| e.into_inner()).push(Instant::now());
    }
}
static LAST_FRAME_DUMP: Mutex<Option<FrameDumpSample>> = Mutex::new(None);
static BOUNDARIES: AtomicU64 = AtomicU64::new(0);
static LAST_BOUNDARY_MS: AtomicU64 = AtomicU64::new(0);
static HWND_RAW: AtomicIsize = AtomicIsize::new(0);
/// the title called PresentX: the fallback guessing is off
static PRESENTX: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PRESENTX_LOCK: Mutex<()> = Mutex::new(());

const PW_TITLE_MENU_PROCESS_INFO: u32 = 0x5057_4D01;
const PW_TITLE_MENU_VERSION: u32 = 1;

#[repr(C)]
struct PwTitleMenuSnapshot {
    version: u32,
    sequence: u32,
    open: u32,
    lines: u32,
    selected: i32,
    title: [u8; 48],
    line: [[u8; 48]; 16],
}

/// True while the PS5 runner's Touchpad quick menu is open over the game.
pub fn title_menu_open() -> bool {
    use std::sync::atomic::AtomicU8;
    use std::sync::OnceLock;
    type NtQueryInfoFn = unsafe extern "system" fn(isize, u32, *mut c_void, u32, *mut u32) -> i32;
    // 0 = unknown, 1 = supported (PS5 Wine), 2 = unsupported (standard Windows)
    static STATE: AtomicU8 = AtomicU8::new(0);
    static FUNC: OnceLock<Option<NtQueryInfoFn>> = OnceLock::new();

    if STATE.load(Ordering::Relaxed) == 2 {
        return false;
    }
    let query = *FUNC.get_or_init(|| unsafe {
        let name: Vec<u16> = "ntdll.dll\0".encode_utf16().collect();
        let h = windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(name.as_ptr());
        if h.is_null() {
            return None;
        }
        windows_sys::Win32::System::LibraryLoader::GetProcAddress(h, c"NtQueryInformationProcess".as_ptr().cast())
            .map(|f| std::mem::transmute::<_, NtQueryInfoFn>(f))
    });
    let Some(query) = query else {
        STATE.store(2, Ordering::Relaxed);
        return false;
    };
    let mut snap: PwTitleMenuSnapshot = unsafe { std::mem::zeroed() };
    let mut ret_len = 0u32;
    let status = unsafe {
        query(
            -1isize,
            PW_TITLE_MENU_PROCESS_INFO,
            &mut snap as *mut _ as *mut c_void,
            std::mem::size_of::<PwTitleMenuSnapshot>() as u32,
            &mut ret_len,
        )
    };
    if status != 0 {
        if STATE.load(Ordering::Relaxed) == 0 {
            STATE.store(2, Ordering::Relaxed);
        }
        return false;
    }
    STATE.store(1, Ordering::Relaxed);
    snap.version == PW_TITLE_MENU_VERSION && snap.open != 0
}

fn wait_while_title_menu_open() {
    while title_menu_open() {
        std::thread::sleep(Duration::from_millis(16));
    }
}

type VkGetInstanceProcAddrFn = unsafe extern "system" fn(usize, *const std::ffi::c_char) -> usize;
type VkGetDeviceProcAddrFn = unsafe extern "system" fn(usize, *const std::ffi::c_char) -> usize;
type VkQueuePresentKhrFn = unsafe extern "system" fn(usize, *const c_void) -> i32;

static REAL_VK_GIPA: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static REAL_VK_GDPA: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static REAL_VK_PRESENT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static VK_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static VK_HUD_STATE: Mutex<Option<(u64, Instant)>> = Mutex::new(None);

unsafe extern "system" fn ucl_vk_queue_present_khr(queue: usize, info: *const c_void) -> i32 {
    wait_while_title_menu_open();
    let f = REAL_VK_PRESENT.load(Ordering::Acquire);
    if f == 0 {
        return -13; // VK_ERROR_UNKNOWN
    }
    let real: VkQueuePresentKhrFn = std::mem::transmute(f);
    let res = real(queue, info);
    let frames = PRESENTS.fetch_add(1, Ordering::Relaxed) + 1;
    bench_frame();
    // Update PS5 Touchpad Quick Menu HUD telemetry every ~1s for native Vulkan titles.
    if frames == 1 || frames.is_multiple_of(15) {
        let ps5_root = std::path::Path::new("Z:\\data\\homebrew\\PPSA83601");
        if ps5_root.is_dir() {
            if let Ok(mut guard) = VK_HUD_STATE.try_lock() {
                let now = Instant::now();
                match *guard {
                    None => *guard = Some((frames, now)),
                    Some((last_f, last_t)) => {
                        let dt = now.duration_since(last_t).as_secs_f64();
                        if dt >= 0.9 {
                            let fps = frames.saturating_sub(last_f) as f64 / dt;
                            let ms = if fps > 0.05 { 1000.0 / fps } else { 0.0 };
                            let line = format!("{fps:.1} FPS  |  {ms:.1} MS  |  VULKAN  |  FRAME {frames}\n");
                            let _ = std::fs::write(ps5_root.join("hud_stats.txt"), line);
                            *guard = Some((frames, now));
                        }
                    }
                }
            }
        }
    }
    res
}

unsafe extern "system" fn ucl_vk_get_device_proc_addr(device: usize, p_name: *const std::ffi::c_char) -> usize {
    let f = REAL_VK_GDPA.load(Ordering::Acquire);
    if f == 0 {
        return 0;
    }
    let real: VkGetDeviceProcAddrFn = std::mem::transmute(f);
    let addr = real(device, p_name);
    if addr != 0 && !p_name.is_null() {
        if let Ok(name) = std::ffi::CStr::from_ptr(p_name).to_str() {
            if name == "vkQueuePresentKHR" {
                REAL_VK_PRESENT.store(addr, Ordering::Release);
                if !VK_LOGGED.swap(true, Ordering::AcqRel) {
                    crate::xlog_info!("Vulkan: hooked vkQueuePresentKHR for PS5 Touchpad quick menu & FPS HUD");
                }
                return ucl_vk_queue_present_khr as usize;
            }
        }
    }
    addr
}

unsafe extern "system" fn ucl_vk_get_instance_proc_addr(instance: usize, p_name: *const std::ffi::c_char) -> usize {
    let f = REAL_VK_GIPA.load(Ordering::Acquire);
    if f == 0 {
        return 0;
    }
    let real: VkGetInstanceProcAddrFn = std::mem::transmute(f);
    let addr = real(instance, p_name);
    if addr != 0 && !p_name.is_null() {
        if let Ok(name) = std::ffi::CStr::from_ptr(p_name).to_str() {
            match name {
                "vkGetDeviceProcAddr" => {
                    REAL_VK_GDPA.store(addr, Ordering::Release);
                    return ucl_vk_get_device_proc_addr as usize;
                }
                "vkQueuePresentKHR" => {
                    REAL_VK_PRESENT.store(addr, Ordering::Release);
                    if !VK_LOGGED.swap(true, Ordering::AcqRel) {
                        crate::xlog_info!("Vulkan: hooked vkQueuePresentKHR for PS5 Touchpad quick menu & FPS HUD");
                    }
                    return ucl_vk_queue_present_khr as usize;
                }
                _ => {}
            }
        }
    }
    addr
}

/// Wrap native Vulkan entry points (`vulkan-1.dll` / `winevulkan.dll`) so standalone
/// Win64 Vulkan titles pause cleanly when the PS5 Touchpad quick menu opens.
pub fn wrap_vulkan_proc(name: &str, real: usize) -> usize {
    if real == 0 {
        return 0;
    }
    match name {
        "vkGetInstanceProcAddr" => {
            REAL_VK_GIPA.store(real, Ordering::Release);
            ucl_vk_get_instance_proc_addr as usize
        }
        "vkGetDeviceProcAddr" => {
            REAL_VK_GDPA.store(real, Ordering::Release);
            ucl_vk_get_device_proc_addr as usize
        }
        "vkQueuePresentKHR" => {
            REAL_VK_PRESENT.store(real, Ordering::Release);
            if !VK_LOGGED.swap(true, Ordering::AcqRel) {
                crate::xlog_info!("Vulkan: hooked vkQueuePresentKHR for PS5 Touchpad quick menu & FPS HUD");
            }
            ucl_vk_queue_present_khr as usize
        }
        _ => real,
    }
}

enum PresentOutcome {
    /// Swapchain `Present` ran synchronously on this thread; caller marks `token` flipped with
    /// the signaled `(fence, value)` submitted for this present's copy/compositor work.
    Presented { fence: ID3D12Fence, value: u64 },
    /// Copy + `Present` were queued in `deferred_queue`, which owns `frame::mark_flipped(token)`.
    Deferred,
    /// Overlapping `Present` was skipped and `token` was atomically attached to the queued or
    /// actively executing `Present`, which owns `frame::mark_flipped(token)`.
    DeferredAttached,
    /// Present did not run (or failed `Signal` / `sc.Present`) and no deferred `Present` took
    /// ownership of `token`; caller still marks `token` flipped with `None` fence so
    /// `GetFrameStatisticsX` cannot stall on an unsignalled fence.
    Skipped,
}

/// command queue #30 PresentX(planeCount, planes, parameters): plane 0's first resource is
/// the frame; S_OK always (a console present does not fail for the title).
pub unsafe extern "system" fn present_x(queue: *mut c_void, plane_count: u32, planes: *const u8, params: *const u8) -> i32 {
    crate::hle::thread_priority::boost_title_record_thread();
    super::barrier_stats::note_present_thread();
    let present_span = super::barrier_stats::begin_present_span();
    super::bind::sample_scratch_pressure();
    // (`UCL_LOOK_STATS=2`: a frame's time on the thread that submits, added up)
    let _cost = super::write_watch_stats::deep().then(|| crate::hle::api_cost::time(crate::hle::api_cost::Call::Present));
    if plane_count == 0 || planes.is_null() || !crate::gpu::shader::readable(planes as usize, 0x18) {
        return 0;
    }
    wait_while_title_menu_open();
    let token = (planes as *const u64).read_unaligned();
    let _present = {
        let _cost = super::write_watch_stats::deep().then(|| crate::hle::api_cost::time(crate::hle::api_cost::Call::PresentLockWait));
        PRESENTX_LOCK.lock().unwrap()
    };
    let outcome = present_x_frame(queue, plane_count, planes, params, token);
    match outcome {
        PresentOutcome::Presented { fence, value } => {
            // The title can use flip statistics to decide when to reuse its buffer.
            // Synchronous presents have already queued our copy/compositor work and signaled
            // `(fence, value)` before `sc.Present`.
            super::frame::mark_flipped_with_fence(token, Some((fence, value)));
        }
        PresentOutcome::Skipped => {
            // Unowned skips (e.g. `present = "off"`, failed `Signal`, or early error) MUST NEVER
            // attach an unsignalled fence; still report the flip so `GetFrameStatisticsX` cannot
            // stall.
            super::frame::mark_flipped_with_fence(token, None);
        }
        PresentOutcome::Deferred | PresentOutcome::DeferredAttached => {
            // `deferred_queue` owns `token` and calls `frame::mark_flipped` only after its
            // deferred copy + `sc.Present` execute (or if cancelled).
        }
    }
    present_span.finish();
    0
}

const PLANE_STRIDE: usize = 0x48;
const MAX_PLANES: usize = 8;

/// Read `(resource, pSourceRect)` pairs from `PresentX`'s `D3D12XBOX_PRESENT_PLANE_PARAMETERS` array.
unsafe fn extract_planes(plane_count: u32, planes: *const u8) -> Vec<(usize, Option<[i32; 4]>)> {
    let mut out = Vec::new();
    for i in 0..(plane_count as usize).min(MAX_PLANES) {
        let plane = planes.add(i * PLANE_STRIDE);
        if !crate::gpu::shader::readable(plane as usize, 0x18) {
            break;
        }
        let count = (plane.add(8) as *const u32).read_unaligned();
        let list = (plane.add(0x10) as *const usize).read_unaligned();
        if count == 0 || !crate::gpu::shader::readable(list, 8) {
            continue;
        }
        let res = (list as *const usize).read_unaligned();
        if res == 0 {
            continue;
        }
        let source_rect = if crate::gpu::shader::readable(plane as usize, 0x20) {
            let rect_ptr = (plane.add(0x18) as *const usize).read_unaligned();
            if rect_ptr != 0 && crate::gpu::shader::readable(rect_ptr, 16) {
                Some([
                    (rect_ptr as *const i32).read_unaligned(),
                    ((rect_ptr + 4) as *const i32).read_unaligned(),
                    ((rect_ptr + 8) as *const i32).read_unaligned(),
                    ((rect_ptr + 12) as *const i32).read_unaligned(),
                ])
            } else {
                None
            }
        } else {
            None
        };
        out.push((res, source_rect));
    }
    out
}

fn source_uv_rect(rect: Option<[i32; 4]>, w: u32, h: u32) -> [f32; 4] {
    if let Some([l, t, r, b]) = rect {
        if w > 0 && h > 0 && l >= 0 && t >= 0 && r > l && b > t && r <= w as i32 && b <= h as i32 {
            return [l as f32 / w as f32, t as f32 / h as f32, r as f32 / w as f32, b as f32 / h as f32];
        }
    }
    [0.0, 0.0, 1.0, 1.0]
}

unsafe fn raw_plane_words(plane_count: u32, planes: *const u8) -> Vec<u64> {
    let n = (PLANE_STRIDE / 8) * (plane_count as usize).min(MAX_PLANES);
    if crate::gpu::shader::readable(planes as usize, 8 * n) { (0..n).map(|k| (planes as *const u64).add(k).read_unaligned()).collect() } else { Vec::new() }
}

const MAX_PRESENTX_DIAG_SIGS: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq)]
struct PresentXDiagSig {
    plane_count: u32,
    /// Per-plane metadata words `+0x18..+0x48` (6 words per plane, excluding `Token` at `+0x00`;
    /// when `+0x18` resolves to a readable `source_rect`, its pointer word is canonicalized to
    /// `1` so per-frame stack addresses do not churn distinct signatures) plus resolved
    /// `(W, H, Format, Flags)` and `source_rect`.
    planes: Vec<([u64; 6], Option<(u32, u32, DXGI_FORMAT, D3D12_RESOURCE_FLAGS)>, Option<[i32; 4]>)>,
}

unsafe fn raw_params_words(params: *const u8) -> Vec<u64> {
    if params.is_null() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(8);
    for k in 0..8usize {
        let addr = (params as usize).wrapping_add(k * 8);
        if !crate::gpu::shader::readable(addr, 8) {
            break;
        }
        out.push((addr as *const u64).read_unaligned());
    }
    out
}

unsafe fn log_present_x_diag_if_changed(
    frames: u64,
    plane_count: u32,
    planes: *const u8,
    params: *const u8,
    extracted: &[(usize, Option<[i32; 4]>)],
) {
    static SEEN_COUNT: AtomicU64 = AtomicU64::new(0);
    static SEEN: Mutex<Vec<PresentXDiagSig>> = Mutex::new(Vec::new());
    if SEEN_COUNT.load(Ordering::Relaxed) >= MAX_PRESENTX_DIAG_SIGS as u64 {
        return;
    }
    let words = raw_plane_words(plane_count, planes);
    let stride_words = PLANE_STRIDE / 8;
    let n_planes = (plane_count as usize).min(MAX_PLANES);
    let total = n_planes.max(extracted.len());
    let mut sig_planes = Vec::with_capacity(total);
    let mut resolved_desc_info = Vec::with_capacity(extracted.len());
    for i in 0..total {
        let mut meta = [0u64; 6];
        if (i + 1) * stride_words <= words.len() {
            let base = i * stride_words;
            meta.copy_from_slice(&words[base + 3..base + 9]);
        }
        let (desc_tuple, rect) = if let Some(&(res, rect)) = extracted.get(i) {
            if rect.is_some() {
                meta[0] = 1;
            }
            let desc_opt = ID3D12Resource::from_raw_borrowed(&(res as *mut c_void))
                .map(|r| r.GetDesc());
            let tuple = desc_opt.map(|d| (d.Width as u32, d.Height, d.Format, d.Flags));
            let uv = tuple.map(|(w, h, _, _)| source_uv_rect(rect, w, h));
            resolved_desc_info.push((i, desc_opt, rect, uv));
            (tuple, rect)
        } else {
            (None, None)
        };
        sig_planes.push((meta, desc_tuple, rect));
    }
    let sig = PresentXDiagSig { plane_count, planes: sig_planes };
    let sig_idx = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() >= MAX_PRESENTX_DIAG_SIGS || seen.contains(&sig) {
            return;
        }
        seen.push(sig);
        let idx = seen.len();
        SEEN_COUNT.store(idx as u64, Ordering::Relaxed);
        idx
    };
    let params_words = raw_params_words(params);
    let resolved_s: Vec<String> = resolved_desc_info
        .into_iter()
        .map(|(i, desc_opt, rect, uv)| match (desc_opt, uv) {
            (Some(d), Some(uv)) => format!(
                "plane {i}: {}x{} fmt {:?} flags {:#x} rect {rect:?} uv {uv:?}",
                d.Width, d.Height, d.Format, d.Flags.0
            ),
            _ => format!("plane {i}: <unreadable> rect {rect:?}"),
        })
        .collect();
    if params.is_null() {
        crate::xlog_info!(
            "D3D12.X: PresentX #{frames} diag [{sig_idx}/{MAX_PRESENTX_DIAG_SIGS}] ({plane_count} plane(s)): words={words:x?}, params=null, resolved=[{}]",
            resolved_s.join("; ")
        );
    } else {
        crate::xlog_info!(
            "D3D12.X: PresentX #{frames} diag [{sig_idx}/{MAX_PRESENTX_DIAG_SIGS}] ({plane_count} plane(s)): words={words:x?}, params={params_words:x?}, resolved=[{}]",
            resolved_s.join("; ")
        );
    }
}

unsafe fn present_x_frame(
    queue: *mut c_void,
    plane_count: u32,
    planes: *const u8,
    params: *const u8,
    token: u64,
) -> PresentOutcome {
    let frames = BOUNDARIES.fetch_add(1, Ordering::Relaxed) + 1;
    super::targets::frame_end();
    super::gpu_times::present(frames);
    super::pso_async::on_present();
    super::barrier_stats::on_present(frames);
    super::tiny_uav_probe::present(frames);
    super::hdr_target_scan::present(frames);
    {
        let _bvh = present_part(true, PresentPart::Bvh);
        super::bvh_tile_demand::frame();
    }
    if frames % 300 == 0 {
        // the title's frame rate, for comparing runs (every 300 frames)
        static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let now = std::time::Instant::now();
        if let Some(t) = LAST.lock().unwrap().replace(now) {
            crate::xlog_info!("D3D12.X: {frames} frames presented, {:.1} fps over the last 300", 300.0 / (now - t).as_secs_f64());
        }
        super::va_checks::summary("presentx");
        super::frame::log_flip_stats_summary("presentx");
    }
    super::real::stop_if_device_removed();
    crate::gpu::pix_capture::present(frames);
    if !PRESENTX.swap(true, Ordering::Relaxed) {
        crate::xlog_info!("D3D12.X: PresentX – the title presents its own frames ({plane_count} plane(s))");
    }
    let extracted = extract_planes(plane_count, planes);
    log_present_x_diag_if_changed(frames, plane_count, planes, params, &extracted);
    if super::capture::enabled() {
        super::capture::present(queue as usize, &extracted.iter().map(|e| e.0).collect::<Vec<_>>(), frames);
    }
    if extracted.is_empty() || !enabled() {
        return PresentOutcome::Skipped;
    }
    {
        let mut p = PRESENTED.lock().unwrap();
        for &(res, _) in &extracted {
            if !p.contains(&res) {
                p.push(res);
            }
        }
    }
    let res = extracted[0].0;
    if trace_frame() {
        super::list_x::dump_pending_geometry();
    }
    if trace_frame() {
        static K: AtomicU64 = AtomicU64::new(0);
        let k = K.fetch_add(1, Ordering::Relaxed);
        if k == 2 || k == 300 {
            super::console_heap::census();
        }
    }
    if trace_frame() {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        if n < 3 || n % 50 == 0 {
            let u = USES.lock().unwrap().as_ref().and_then(|m| m.get(&res).copied()).unwrap_or_default();
            let d = ID3D12Resource::from_raw_borrowed(&(res as *mut c_void)).map(|r| r.GetDesc()).map(|d| (d.Width, d.Height, d.Format.0, d.Flags.0));
            let busiest: Vec<String> = {
                let g = USES.lock().unwrap();
                let mut v: Vec<(usize, [u64; 4])> = g.as_ref().map(|m| m.iter().map(|(&k, &u)| (k, u)).collect()).unwrap_or_default();
                v.sort_by_key(|(_, u)| std::cmp::Reverse(u[0] + u[1] + u[2]));
                v.iter().take(6).map(|(k, u)| format!("{k:#x}: rt {} uav {} copy {} clear {}", u[0], u[1], u[2], u[3])).collect()
            };
            crate::xlog_info!("frame trace: PresentX #{n} of {res:#x} {:?} – rt binds {}, UAV views {}, copy destination {}, clears {}; most used: {}", d, u[0], u[1], u[2], u[3], busiest.join("; "));
        }
    }
    let outcome = present_now(Duration::ZERO, Some((queue as usize, extracted)), token);
    let _phase = present_part(true, PresentPart::Srv);
    super::vram::flush_deferred_srv_rewrites_at_present();
    outcome
}

thread_local! {
    static IN_PRESENT: Cell<bool> = const { Cell::new(false) };
}

fn now_ms() -> u64 {
    static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis() as u64
}

pub fn counters() -> (u64, u64) {
    (PRESENTS.load(Ordering::Relaxed), BOUNDARIES.load(Ordering::Relaxed))
}

fn enabled() -> bool {
    !crate::state::config().present.eq_ignore_ascii_case("off")
}

unsafe fn add_ref(p: usize) {
    let f: unsafe extern "system" fn(usize) -> u32 = std::mem::transmute(*(*(p as *const *const usize)).add(1));
    f(p);
}

unsafe fn release(p: usize) {
    let f: unsafe extern "system" fn(usize) -> u32 = std::mem::transmute(*(*(p as *const *const usize)).add(2));
    f(p);
}

pub unsafe fn note_rtv(handle: usize, res: *mut c_void) {
    if !enabled() {
        return;
    }
    let mut g = RTVS.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    if !res.is_null() {
        add_ref(res as usize);
    }
    let old = if res.is_null() { m.remove(&handle) } else { m.insert(handle, res as usize) };
    if let Some(o) = old {
        release(o);
    }
}

/// The RTV handle increment of `dev`, read once.
unsafe fn rtv_increment(dev: *mut c_void) -> u64 {
    static INC: AtomicU32 = AtomicU32::new(0);
    let mut inc = INC.load(Ordering::Relaxed);
    if inc == 0 {
        let Some(d) = ID3D12Device::from_raw_borrowed(&dev) else { return 0 };
        inc = d.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        INC.store(inc, Ordering::Relaxed);
    }
    inc as u64
}

/// Copy `n` RTV entries in `map` from `src` to `dst` with stride `inc`.
/// Snapshots all sources first so overlapping ranges propagate faithfully, skips no-op
/// copies to avoid refcount churn, and returns overwritten resource pointers to release outside
/// `RTVS`.
fn copy_rtvs_in_map(
    map: &mut HashMap<usize, usize>,
    n: u32,
    dst: u64,
    src: u64,
    inc: u64,
    mut on_add_ref: impl FnMut(usize),
) -> Vec<usize> {
    if n == 0 || inc == 0 {
        return Vec::new();
    }
    let mut snapshot = Vec::with_capacity(n as usize);
    for k in 0..n as u64 {
        let to = (dst + k * inc) as usize;
        let from = (src + k * inc) as usize;
        snapshot.push((to, map.get(&from).copied()));
    }
    let mut to_release = Vec::new();
    for (to, new_res) in snapshot {
        let cur = map.get(&to).copied();
        if cur == new_res {
            continue;
        }
        match new_res {
            Some(r) => {
                on_add_ref(r);
                map.insert(to, r);
            }
            None => {
                map.remove(&to);
            }
        }
        if let Some(old) = cur {
            to_release.push(old);
        }
    }
    to_release
}

/// Destination and source descriptor ranges cut where either one ends: `(dst, src, n)` runs.
fn rtv_pieces(dsts: &[(u64, u32)], srcs: &[(u64, u32)], inc: u64) -> Vec<(u64, u64, u32)> {
    let (mut out, mut d, mut s, mut dk, mut sk) = (Vec::new(), 0, 0, 0u32, 0u32);
    while d < dsts.len() && s < srcs.len() {
        let n = (dsts[d].1 - dk).min(srcs[s].1 - sk);
        if n > 0 {
            out.push((dsts[d].0 + dk as u64 * inc, srcs[s].0 + sk as u64 * inc, n));
        }
        dk += n;
        sk += n;
        if dk == dsts[d].1 {
            (d, dk) = (d + 1, 0);
        }
        if sk == srcs[s].1 {
            (s, sk) = (s + 1, 0);
        }
    }
    out
}

/// Mirror `CopyDescriptorsSimple` for RTV descriptors while preserving AddRef/Release balance.
pub(super) unsafe fn rtvs_copied(dev: *mut c_void, n: u32, dst: u64, src: u64) {
    if !enabled() || n == 0 {
        return;
    }
    let inc = rtv_increment(dev);
    if inc == 0 {
        return;
    }
    let to_release = {
        let mut g = RTVS.lock().unwrap();
        let Some(m) = g.as_mut() else { return };
        if m.is_empty() {
            return;
        }
        copy_rtvs_in_map(m, n, dst, src, inc, |r| add_ref(r))
    };
    for old in to_release {
        release(old);
    }
}

/// Mirror `CopyDescriptors` for RTV descriptor ranges while preserving AddRef/Release balance.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn rtv_ranges_copied(
    dev: *mut c_void,
    nd: u32,
    dsts: *const u64,
    dsizes: *const u32,
    ns: u32,
    srcs: *const u64,
    ssizes: *const u32,
) {
    if !enabled() || nd == 0 || ns == 0 || dsts.is_null() || srcs.is_null() {
        return;
    }
    let inc = rtv_increment(dev);
    if inc == 0 {
        return;
    }
    let ranges = |starts: *const u64, sizes: *const u32, count: u32| -> Vec<(u64, u32)> {
        (0..count as usize)
            .map(|r| (*starts.add(r), if sizes.is_null() { 1 } else { *sizes.add(r) }))
            .collect()
    };
    let pieces = rtv_pieces(&ranges(dsts, dsizes, nd), &ranges(srcs, ssizes, ns), inc);
    if pieces.is_empty() {
        return;
    }
    let mut to_release = Vec::new();
    {
        let mut g = RTVS.lock().unwrap();
        let Some(m) = g.as_mut() else { return };
        if m.is_empty() {
            return;
        }
        for (dst, src, n) in pieces {
            let released = copy_rtvs_in_map(m, n, dst, src, inc, |r| add_ref(r));
            to_release.extend(released);
        }
    }
    for old in to_release {
        release(old);
    }
}

/// `UCL_TRACE_FRAME=1`: what console code does with each resource it later presents –
/// render-target binds, UAV views, copy destinations, clears (logged at the first presents)
static USES: Mutex<Option<HashMap<usize, [u64; 4]>>> = Mutex::new(None);
pub const USE_RT: usize = 0;
pub const USE_UAV: usize = 1;
pub const USE_COPY: usize = 2;
pub const USE_CLEAR: usize = 3;

pub fn trace_frame() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("UCL_TRACE_FRAME").is_some())
}

/// `res` was used as `what` (USE_*)
pub fn note_use(res: usize, what: usize) {
    if trace_frame() && res != 0 {
        USES.lock().unwrap().get_or_insert_with(HashMap::new).entry(res).or_default()[what] += 1;
    }
}

/// resources the title presented
static PRESENTED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

pub fn is_presented(res: usize) -> bool {
    PRESENTED.lock().unwrap().contains(&res)
}

/// the resource an RTV handle names (render-target binds)
pub fn rtv_resource(handle: usize) -> Option<usize> {
    RTVS.lock().unwrap().as_ref()?.get(&handle).copied()
}

/// The resource `r` while a view still names it (AddRef'd), for `UCL_DUMP_TARGETS`.
pub(super) unsafe fn view_resource(r: usize) -> Option<ID3D12Resource> {
    let g = RTVS.lock().unwrap();
    if !g.as_ref()?.values().any(|&v| v == r) {
        return None;
    }
    ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).cloned()
}

/// The resource bound as render target 0 on `list` (`UCL_TRACE_FRAME`).
pub fn rt0_resource(list: usize) -> Option<usize> {
    let h = *LISTS.lock().unwrap().as_ref()?.get(&list)?;
    rtv_resource(h)
}

pub fn note_rt0(list: usize, handle: usize) {
    if !enabled() {
        return;
    }
    LISTS.lock().unwrap().get_or_insert_with(HashMap::new).insert(list, handle);
}

/// Format the swap chain uses for a back buffer of `f` (None = not presentable).
pub fn swap_format(f: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match f {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

/// SRV format for `Compositor::record`: maps only `*_TYPELESS` formats to their concrete linear
/// format and preserves already-typed formats verbatim (never aliasing a typed `*_UNORM_SRGB`
/// resource to `*_UNORM`).
fn compositor_srv_format(fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => fmt,
    }
}

/// Unhooked native `ID3D12Resource::GetDesc`, bypassing `res_get_desc` guest sRGB format
/// restoration so presentation and `Compositor` inspect the actual PC native format (`*_TYPELESS`
/// for promoted sRGB display/UAV targets, letting `Compositor` create legal linear `*_UNORM` SRVs
/// without hardware sRGB double-darkening).
unsafe fn native_resource_desc(res: &ID3D12Resource) -> D3D12_RESOURCE_DESC {
    let raw = res.as_raw();
    let slot = std::mem::offset_of!(ID3D12Resource_Vtbl, GetDesc) / std::mem::size_of::<usize>();
    type F = unsafe extern "system" fn(*mut c_void, *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC;
    let f: F = std::mem::transmute(super::real::native_fn(raw, slot));
    let mut out = D3D12_RESOURCE_DESC::default();
    f(raw, &mut out);
    out
}

unsafe fn backbuffer_like(res: usize) -> Option<D3D12_RESOURCE_DESC> {
    let raw = res as *mut c_void;
    let r = ID3D12Resource::from_raw_borrowed(&raw)?;
    let d = native_resource_desc(r);
    let ok = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.Width >= 640
        && d.Height >= 360
        && d.DepthOrArraySize == 1
        && d.SampleDesc.Count == 1
        && swap_format(d.Format).is_some();
    ok.then_some(d)
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct QueueId {
    raw: usize,
    generation: u64,
}

impl QueueId {
    #[allow(dead_code)] // Used by queue-cache invalidation in a later unit.
    pub(super) fn raw(self) -> usize {
        self.raw
    }

    pub(super) fn generation(self) -> u64 {
        self.generation
    }

    #[cfg(test)]
    pub(super) fn for_test(raw: usize) -> Self {
        Self { raw, generation: 1 }
    }
}

#[derive(Clone)]
#[allow(dead_code)] // Stage B marker: read by the retirement worker in a later unit.
pub(super) struct QueueRetirementMark {
    pub(super) fence: ID3D12Fence,
    pub(super) value: u64,
}

enum Retiring<M> {
    Preparing,
    Mark(M),
    Failed,
}

enum QueueState<M> {
    Active,
    Retiring(Retiring<M>),
}

struct QueueEntry<T, M> {
    id: QueueId,
    /// Raw `ID3D12Device` pointer owning this queue (`0` when unknown: conservatively matches all devices).
    device: usize,
    owner: T,
    state: QueueState<M>,
}

struct OwnedQueues<T, M> {
    entries: Vec<QueueEntry<T, M>>,
    next_generation: u64,
    /// Monotonic counter bumped on every queue registration or retirement state change so callers
    /// can detect whether a completion snapshot went stale before detaching reclaimable heaps.
    state_gen: u64,
}

impl<T: Clone, M> OwnedQueues<T, M> {
    const fn new() -> Self {
        Self { entries: Vec::new(), next_generation: 1, state_gen: 1 }
    }

    fn bump_state_gen(&mut self) {
        self.state_gen = self.state_gen.wrapping_add(1).max(1);
    }

    /// Add the first owner for `key` with unknown device (`0`, process-wide). `make` is not called
    /// for a duplicate, so no temporary owner can be dropped while the registry lock is held.
    #[cfg(test)]
    fn ensure_with(&mut self, raw: usize, make: impl FnOnce() -> Option<T>) -> Option<QueueId> {
        self.ensure_with_device(raw, || make().map(|owner| (owner, 0)))
    }

    /// Add the first owner for `key` tagged with its owning device key (`0` if unknown).
    fn ensure_with_device(&mut self, raw: usize, make: impl FnOnce() -> Option<(T, usize)>) -> Option<QueueId> {
        if self.entries.iter().any(|entry| entry.id.raw == raw) {
            return None;
        }
        let (owner, device) = make()?;
        let id = QueueId { raw, generation: self.next_generation };
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        self.entries.push(QueueEntry { id, device, owner, state: QueueState::Active });
        self.bump_state_gen();
        Some(id)
    }

    fn snapshot(&self) -> Vec<T> {
        self.entries.iter().map(|entry| entry.owner.clone()).collect()
    }

    fn active_snapshot(&self) -> Vec<T> {
        self.entries
            .iter()
            .filter(|entry| matches!(&entry.state, QueueState::Active))
            .map(|entry| entry.owner.clone())
            .collect()
    }

    fn begin_retiring(&mut self, id: QueueId) -> bool {
        let Some(entry) = self.entries.iter_mut().find(|entry| entry.id == id) else { return false };
        if !matches!(&entry.state, QueueState::Active) {
            return false;
        }
        entry.state = QueueState::Retiring(Retiring::Preparing);
        self.bump_state_gen();
        true
    }

    fn begin_retiring_if(&mut self, raw: usize, ready: impl FnOnce(&T) -> bool) -> Option<(QueueId, T)> {
        let entry = self.entries.iter_mut().find(|entry| entry.id.raw == raw && matches!(&entry.state, QueueState::Active))?;
        if !ready(&entry.owner) {
            return None;
        }
        entry.state = QueueState::Retiring(Retiring::Preparing);
        let out = (entry.id, entry.owner.clone());
        self.bump_state_gen();
        Some(out)
    }

    fn mark_retiring(&mut self, id: QueueId, mark: M) -> Result<(), M> {
        let Some(entry) = self.entries.iter_mut().find(|entry| entry.id == id) else { return Err(mark) };
        if !matches!(&entry.state, QueueState::Retiring(Retiring::Preparing)) {
            return Err(mark);
        }
        entry.state = QueueState::Retiring(Retiring::Mark(mark));
        self.bump_state_gen();
        Ok(())
    }

    fn fail_retiring(&mut self, id: QueueId) -> bool {
        let Some(entry) = self.entries.iter_mut().find(|entry| entry.id == id) else { return false };
        if !matches!(&entry.state, QueueState::Retiring(Retiring::Preparing)) {
            return false;
        }
        entry.state = QueueState::Retiring(Retiring::Failed);
        self.bump_state_gen();
        true
    }

    /// Snapshot the ids of queues currently in `Retiring::Failed` for `dev_key` (`0` = all devices)
    /// without altering any state.
    fn failed_ids_for_device(&self, dev_key: usize) -> Vec<QueueId> {
        self.entries
            .iter()
            .filter_map(|entry| {
                ((dev_key == 0 || entry.device == 0 || entry.device == dev_key)
                    && matches!(&entry.state, QueueState::Retiring(Retiring::Failed)))
                .then_some(entry.id)
            })
            .collect()
    }

    /// Transition a single `Failed` retirement (`id`) back to `Preparing` and clone its owner for
    /// an unlocked marker-fence retry. Other `Failed` queues stay untouched until their own turn.
    fn begin_retry_failed_one(&mut self, id: QueueId) -> Option<T> {
        let entry = self.entries.iter_mut().find(|entry| entry.id == id)?;
        if !matches!(&entry.state, QueueState::Retiring(Retiring::Failed)) {
            return None;
        }
        entry.state = QueueState::Retiring(Retiring::Preparing);
        let owner = entry.owner.clone();
        self.bump_state_gen();
        Some(owner)
    }

    fn has_failed_or_preparing(&self) -> bool {
        self.entries.iter().any(|entry| {
            matches!(&entry.state, QueueState::Retiring(Retiring::Preparing | Retiring::Failed))
        })
    }

    #[cfg(test)]
    fn has_failed(&self) -> bool {
        self.entries.iter().any(|entry| matches!(&entry.state, QueueState::Retiring(Retiring::Failed)))
    }

    /// Remove a `Preparing` or `Failed` retiring entry once its owning device is confirmed removed
    /// so it stops blocking snapshots and retry attempts.
    fn remove_retiring(&mut self, id: QueueId) -> Option<T> {
        let pos = self.entries.iter().position(|entry| {
            entry.id == id && matches!(&entry.state, QueueState::Retiring(Retiring::Preparing | Retiring::Failed))
        })?;
        let owner = self.entries.swap_remove(pos).owner;
        self.bump_state_gen();
        Some(owner)
    }

    /// Copy marks for completion checks after unlocking.
    fn retirement_marks(&self) -> Vec<(QueueId, M)>
    where
        M: Clone,
    {
        self.entries
            .iter()
            .filter_map(|entry| match &entry.state {
                QueueState::Retiring(Retiring::Mark(mark)) => Some((entry.id, mark.clone())),
                _ => None,
            })
            .collect()
    }

    /// Remove entries whose marks were found complete outside the registry lock, and return
    /// their owners for release after unlocking.
    fn sweep(&mut self, completed: &[QueueId]) -> Vec<(QueueId, T, M)> {
        let (mut kept, mut gone) = (Vec::with_capacity(self.entries.len()), Vec::new());
        for entry in std::mem::take(&mut self.entries) {
            match entry {
                QueueEntry { id, owner, state: QueueState::Retiring(Retiring::Mark(mark)), .. } if completed.contains(&id) => {
                    gone.push((id, owner, mark));
                }
                entry => kept.push(entry),
            }
        }
        self.entries = kept;
        if !gone.is_empty() {
            self.bump_state_gen();
        }
        gone
    }

    /// Non-blocking completion snapshot across all devices (`dev_key = 0`).
    #[cfg(test)]
    fn try_completion_snapshot(&self) -> CompletionTry<T, M>
    where
        M: Clone,
    {
        self.try_completion_snapshot_for_device(0)
    }

    /// Non-blocking completion snapshot scoped to `dev_key` (`0` = all devices). Entries with
    /// unknown device (`entry.device == 0`) conservatively match every device; entries belonging
    /// to another device do not block this device's snapshot even if `Preparing` or `Failed`.
    fn try_completion_snapshot_for_device(&self, dev_key: usize) -> CompletionTry<T, M>
    where
        M: Clone,
    {
        let matches_dev = |entry: &QueueEntry<T, M>| dev_key == 0 || entry.device == 0 || entry.device == dev_key;
        if self.entries.iter().any(|entry| matches_dev(entry) && matches!(&entry.state, QueueState::Retiring(Retiring::Failed))) {
            return CompletionTry::Failed;
        }
        if self.entries.iter().any(|entry| matches_dev(entry) && matches!(&entry.state, QueueState::Retiring(Retiring::Preparing))) {
            return CompletionTry::Pending;
        }
        let mut active = Vec::new();
        let mut retiring = Vec::new();
        for entry in self.entries.iter().filter(|entry| matches_dev(entry)) {
            match &entry.state {
                QueueState::Active => active.push(entry.owner.clone()),
                QueueState::Retiring(Retiring::Mark(mark)) => retiring.push(mark.clone()),
                QueueState::Retiring(Retiring::Preparing | Retiring::Failed) => unreachable!(),
            }
        }
        CompletionTry::Ready { active, retiring, state_gen: self.state_gen }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum CompletionTry<T, M> {
    Ready { active: Vec<T>, retiring: Vec<M>, state_gen: u64 },
    Pending,
    Failed,
}

/// Queues the title submitted work to. One process-lifetime owner per raw queue, as before.
static QUEUES: Mutex<OwnedQueues<ID3D12CommandQueue, QueueRetirementMark>> = Mutex::new(OwnedQueues::new());
static QUEUE_STATE_CHANGED: Condvar = Condvar::new();

/// Keep the registry owner from queue creation onward, so non-owning users such as `KickoffX`
/// can pin it safely even before the title's first ordinary submission. Records the owning device
/// pointer outside `QUEUES` so a failed/preparing queue on one device does not block another.
pub(super) unsafe fn track_queue(raw: usize) {
    if QUEUES.lock().unwrap().entries.iter().any(|entry| entry.id.raw == raw) {
        return;
    }
    let Some(owner) = ID3D12CommandQueue::from_raw_borrowed(&(raw as *mut c_void)).cloned() else { return };
    let mut dev: Option<ID3D12Device> = None;
    let dev_key = if owner.GetDevice(&mut dev).is_ok() {
        dev.as_ref().map_or(0, |d| d.as_raw() as usize)
    } else {
        0
    };
    drop(dev);
    let unused = {
        let mut queues = QUEUES.lock().unwrap();
        let mut slot = Some((owner, dev_key));
        let _ = queues.ensure_with_device(raw, || slot.take());
        slot.map(|(q, _)| q)
    };
    if let Some(q) = unused {
        drop_later(vec![q]);
    }
}

/// Strong snapshot of the queues the title submitted work to. Every AddRef happens while the
/// registry is locked; callers own the returned references and drop them after the lock is gone.
pub fn known_queues_held() -> Vec<ID3D12CommandQueue> {
    QUEUES.lock().unwrap().snapshot()
}

/// Strong snapshot of queues which can still accept internal signals/submissions.
pub(super) fn active_queues_held() -> Vec<ID3D12CommandQueue> {
    QUEUES.lock().unwrap().active_snapshot()
}

pub(super) struct QueueCompletionSnapshot {
    pub(super) active: Vec<ID3D12CommandQueue>,
    pub(super) retiring: Vec<(ID3D12Fence, u64)>,
    pub(super) blocked: bool,
}

pub(super) enum QueueCompletionTry {
    Ready {
        active: Vec<ID3D12CommandQueue>,
        retiring: Vec<(ID3D12Fence, u64)>,
    },
    Pending,
    Failed,
}

/// Monotonic generation counter of `QUEUES`, bumped on every registration or state transition.
pub(super) fn queue_state_gen() -> u64 {
    QUEUES.lock().unwrap().state_gen
}

#[cfg(test)]
#[derive(Default)]
struct TestQueueTrace {
    retire_thread: Option<String>,
    release_threads: Vec<String>,
    dropped_by_drop_later: bool,
}

#[cfg(test)]
static TEST_QUEUE_TRACES: Mutex<Option<std::collections::HashMap<usize, TestQueueTrace>>> = Mutex::new(None);

#[cfg(test)]
pub(super) struct TestQueueTraceGuard(usize);

#[cfg(test)]
impl Drop for TestQueueTraceGuard {
    fn drop(&mut self) {
        if let Some(map) = TEST_QUEUE_TRACES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            map.remove(&self.0);
        }
    }
}

#[cfg(test)]
pub(super) fn watch_test_queue(raw: usize) -> TestQueueTraceGuard {
    TEST_QUEUE_TRACES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(std::collections::HashMap::new)
        .insert(raw, TestQueueTrace::default());
    TestQueueTraceGuard(raw)
}

#[cfg(test)]
pub(super) fn note_test_queue_release(raw: usize) {
    let mut g = TEST_QUEUE_TRACES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(trace) = g.as_mut().and_then(|m| m.get_mut(&raw)) {
        trace.release_threads.push(std::thread::current().name().unwrap_or("").to_string());
    }
}

#[cfg(test)]
fn note_test_drop_later(qs: &[ID3D12CommandQueue]) {
    let mut g = TEST_QUEUE_TRACES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = g.as_mut() else { return };
    for q in qs {
        if let Some(trace) = map.get_mut(&(q.as_raw() as usize)) {
            trace.dropped_by_drop_later = true;
        }
    }
}

#[cfg(test)]
pub(super) fn test_retire_thread(raw: usize) -> Option<String> {
    TEST_QUEUE_TRACES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&raw))
        .and_then(|t| t.retire_thread.clone())
}

#[cfg(test)]
pub(super) fn test_was_dropped_by_drop_later(raw: usize) -> bool {
    TEST_QUEUE_TRACES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&raw))
        .is_some_and(|t| t.dropped_by_drop_later)
}

#[cfg(test)]
pub(super) fn test_queue_release_threads(raw: usize) -> Vec<String> {
    TEST_QUEUE_TRACES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&raw))
        .map(|t| t.release_threads.clone())
        .unwrap_or_default()
}

/// Completion sources for work submitted before this instant. Active queue owners prevent their
/// retirement transition until callers signal them; installed retirement marks cover queues which
/// already transitioned. Preparing is allowed to install its mark; failed retirement has no
/// trustworthy completion source and makes the snapshot fail-closed.
pub(super) fn queue_completion_snapshot() -> QueueCompletionSnapshot {
    let mut queues = QUEUES.lock().unwrap();
    while queues.entries.iter().any(|entry| matches!(&entry.state, QueueState::Retiring(Retiring::Preparing))) {
        queues = QUEUE_STATE_CHANGED.wait(queues).unwrap();
    }
    let mut out = QueueCompletionSnapshot { active: Vec::new(), retiring: Vec::new(), blocked: false };
    for entry in &queues.entries {
        match &entry.state {
            QueueState::Active => out.active.push(entry.owner.clone()),
            QueueState::Retiring(Retiring::Mark(mark)) => out.retiring.push((mark.fence.clone(), mark.value)),
            QueueState::Retiring(Retiring::Preparing | Retiring::Failed) => out.blocked = true,
        }
    }
    out
}

/// Non-blocking form of `queue_completion_snapshot`: returns `Pending` immediately if any queue is
/// in `Preparing`, `Failed` if any queue failed retirement, or `Ready` with cloned active queue
/// references and retiring fence marks.
pub(super) fn try_queue_completion_snapshot() -> QueueCompletionTry {
    try_queue_completion_snapshot_for_device(0)
}

/// Device-scoped non-blocking completion snapshot (`dev_key == 0` matches all devices). A queue
/// owned by a different device does not block this device's snapshot even if `Preparing` or `Failed`.
pub(super) fn try_queue_completion_snapshot_for_device(dev_key: usize) -> QueueCompletionTry {
    try_queue_completion_snapshot_for_device_with_gen(dev_key).0
}

/// Device-scoped non-blocking completion snapshot paired atomically with `QUEUES.state_gen`.
pub(super) fn try_queue_completion_snapshot_for_device_with_gen(dev_key: usize) -> (QueueCompletionTry, u64) {
    let queues = QUEUES.lock().unwrap();
    let gen = queues.state_gen;
    let snap = match queues.try_completion_snapshot_for_device(dev_key) {
        CompletionTry::Ready { active, retiring, .. } => QueueCompletionTry::Ready {
            active,
            retiring: retiring.into_iter().map(|m| (m.fence, m.value)).collect(),
        },
        CompletionTry::Pending => QueueCompletionTry::Pending,
        CompletionTry::Failed => QueueCompletionTry::Failed,
    };
    (snap, gen)
}

const RETRY_BACKOFF_MIN: Duration = Duration::from_millis(50);
const RETRY_BACKOFF_MAX: Duration = Duration::from_secs(5);

#[cfg(test)]
static TEST_RETRY_BACKOFF_MIN_MS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(super) struct TestRetryBackoffGuard;

#[cfg(test)]
impl Drop for TestRetryBackoffGuard {
    fn drop(&mut self) {
        TEST_RETRY_BACKOFF_MIN_MS.store(0, Ordering::Release);
    }
}

/// Override the initial retry backoff in isolated tests so wake-driven retries can be proven
/// without relying on the default 50 ms timer.
#[cfg(test)]
pub(super) fn set_test_retry_backoff_min(duration: Duration) -> TestRetryBackoffGuard {
    let ms = (duration.as_millis() as u64).max(1);
    TEST_RETRY_BACKOFF_MIN_MS.store(ms, Ordering::Release);
    TestRetryBackoffGuard
}

fn retry_backoff_min() -> Duration {
    #[cfg(test)]
    {
        let override_ms = TEST_RETRY_BACKOFF_MIN_MS.load(Ordering::Acquire);
        if override_ms != 0 {
            return Duration::from_millis(override_ms);
        }
    }
    RETRY_BACKOFF_MIN
}

fn next_retry_backoff(current: Duration) -> Duration {
    let cap = RETRY_BACKOFF_MAX.max(retry_backoff_min());
    current.saturating_mul(2).min(cap)
}

#[derive(Clone)]
pub(super) enum RetryMarkOutcome {
    Mark(QueueRetirementMark),
    TransientFail,
    DeviceRemoved,
}

fn is_device_removed_hr(hr: windows::core::HRESULT) -> bool {
    use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_DEVICE_HUNG, DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET};
    hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET || hr == DXGI_ERROR_DEVICE_HUNG
}

/// Classify a marker-fence error (`err`) combined with the device's `GetDeviceRemovedReason`
/// status (`removed_reason`) as permanent `DeviceRemoved` vs `TransientFail`.
fn classify_mark_error(err: windows::core::HRESULT, removed_reason: windows::core::HRESULT) -> RetryMarkOutcome {
    if is_device_removed_hr(err) || removed_reason.is_err() {
        RetryMarkOutcome::DeviceRemoved
    } else {
        RetryMarkOutcome::TransientFail
    }
}

/// Attempt to install a retirement completion marker fence on `queue` outside all locks,
/// distinguishing permanent device removal (`GetDeviceRemovedReason() != S_OK`) from transient
/// failures (`E_OUTOFMEMORY`, etc.).
unsafe fn build_queue_retirement_mark(queue: &ID3D12CommandQueue) -> RetryMarkOutcome {
    let reason_hr = |r: windows::core::Result<()>| r.err().map_or(windows::core::HRESULT(0), |e| e.code());
    let mut dev: Option<ID3D12Device> = None;
    if let Err(err) = queue.GetDevice(&mut dev) {
        return classify_mark_error(err.code(), windows::core::HRESULT(0));
    }
    let Some(dev) = dev else {
        return RetryMarkOutcome::TransientFail;
    };
    let removed = reason_hr(dev.GetDeviceRemovedReason());
    if removed.is_err() {
        return classify_mark_error(windows::core::HRESULT(0), removed);
    }
    let fence = match dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) {
        Ok(f) => f,
        Err(err) => return classify_mark_error(err.code(), reason_hr(dev.GetDeviceRemovedReason())),
    };
    if let Err(err) = super::real::native_queue_signal(queue, &fence, 1) {
        return classify_mark_error(err.code(), reason_hr(dev.GetDeviceRemovedReason()));
    }
    RetryMarkOutcome::Mark(QueueRetirementMark { fence, value: 1 })
}

#[cfg(test)]
type RetryMarkHookFn = std::sync::Arc<dyn Fn(QueueId, &ID3D12CommandQueue) -> RetryMarkOutcome + Send + Sync>;

#[cfg(test)]
static TEST_RETRY_MARK_HOOK: Mutex<Option<RetryMarkHookFn>> = Mutex::new(None);

#[cfg(test)]
static RETRY_WORKER_ATTEMPTS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(super) struct TestRetryMarkHookGuard;

#[cfg(test)]
impl Drop for TestRetryMarkHookGuard {
    fn drop(&mut self) {
        *TEST_RETRY_MARK_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

#[cfg(test)]
pub(super) fn install_test_retry_mark_hook(
    hook: impl Fn(QueueId, &ID3D12CommandQueue) -> RetryMarkOutcome + Send + Sync + 'static,
) -> TestRetryMarkHookGuard {
    *TEST_RETRY_MARK_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::sync::Arc::new(hook));
    TestRetryMarkHookGuard
}

#[cfg(test)]
pub(super) fn retry_worker_attempts_for_test() -> u64 {
    RETRY_WORKER_ATTEMPTS.load(Ordering::Acquire)
}

unsafe fn build_queue_retirement_mark_for_worker(_id: QueueId, queue: &ID3D12CommandQueue) -> RetryMarkOutcome {
    #[cfg(test)]
    {
        let hook = TEST_RETRY_MARK_HOOK.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(hook) = hook {
            return hook(_id, queue);
        }
    }
    build_queue_retirement_mark(queue)
}

/// Retry marker-fence creation and signalling for every queue currently in `Retiring::Failed`
/// belonging to `dev_key` (`0` = all devices), claiming only one queue into `Preparing` at a time.
#[cfg(test)]
unsafe fn retry_failed_queue_retirements_with(
    dev_key: usize,
    mut make_mark: impl FnMut(QueueId, &ID3D12CommandQueue) -> RetryMarkOutcome,
) -> (usize, usize) {
    let ids = QUEUES.lock().unwrap().failed_ids_for_device(dev_key);
    if ids.is_empty() {
        return (0, 0);
    }
    let mut progress = 0usize;
    let mut transient_failures = 0usize;
    let mut need_sweep = false;
    for id in ids {
        let Some(queue) = QUEUES.lock().unwrap().begin_retry_failed_one(id) else {
            continue;
        };
        match make_mark(id, &queue) {
            RetryMarkOutcome::Mark(mark) => {
                if let Err(mark) = mark_queue_retirement(id, mark) {
                    let _ = fail_queue_retirement_inner(id, false);
                    drop(mark);
                    transient_failures += 1;
                } else {
                    progress += 1;
                    need_sweep = true;
                }
            }
            RetryMarkOutcome::DeviceRemoved => {
                let removed_owner = QUEUES.lock().unwrap().remove_retiring(id);
                QUEUE_STATE_CHANGED.notify_all();
                if let Some(owner) = removed_owner {
                    invalidate_queue_caches(id);
                    drop_later(vec![owner, queue]);
                    progress += 1;
                    continue;
                }
            }
            RetryMarkOutcome::TransientFail => {
                let _ = fail_queue_retirement_inner(id, false);
                transient_failures += 1;
            }
        }
        drop_later(vec![queue]);
    }
    if need_sweep {
        if let Some(worker) = retirement_worker() {
            let _ = worker.send(WorkerMsg::Sweep);
        }
    }
    (progress, transient_failures)
}

struct SendQueue(ID3D12CommandQueue);
unsafe impl Send for SendQueue {}

enum RetryMsg {
    Schedule(QueueId),
    BuildInitialMark(QueueId, SendQueue),
    RetryNow,
}

struct RetrySchedule {
    backoff: Duration,
    next_attempt: Instant,
}

/// Dedicated single-executor background worker for off-thread initial retirement marking (when
/// `DropQueues` on `ucl-queue-retirement` triggers final release) and per-queue `Retiring::Failed`
/// retries with independent exponential backoff (50 ms up to 5 s per queue). Kept separate from
/// `ucl-queue-retirement` so a blocking `GetDevice`/`CreateFence`/`Signal` call never stalls
/// `DropQueues` or completed-mark sweeps, and callers (including the OOM path) never stall in
/// native driver retries.
fn failed_retry_worker() -> Option<&'static mpsc::Sender<RetryMsg>> {
    static RETRY_WORKER: OnceLock<Option<mpsc::Sender<RetryMsg>>> = OnceLock::new();
    RETRY_WORKER
        .get_or_init(|| {
            let (tx, rx) = mpsc::channel::<RetryMsg>();
            std::thread::Builder::new()
                .name("ucl-queue-retire-retry".to_string())
                .spawn(move || {
                    use std::collections::VecDeque;
                    let mut schedules: HashMap<QueueId, RetrySchedule> = HashMap::new();
                    let mut initial_marks: VecDeque<(QueueId, ID3D12CommandQueue)> = VecDeque::new();
                    let mut pending_retry_now = false;

                    let ingest = |msg: RetryMsg,
                                  schedules: &mut HashMap<QueueId, RetrySchedule>,
                                  initial_marks: &mut VecDeque<(QueueId, ID3D12CommandQueue)>,
                                  pending_retry_now: &mut bool| {
                        match msg {
                            RetryMsg::BuildInitialMark(id, SendQueue(queue)) => {
                                initial_marks.push_back((id, queue));
                            }
                            RetryMsg::Schedule(id) => {
                                let min = retry_backoff_min();
                                schedules.entry(id).or_insert_with(|| RetrySchedule {
                                    backoff: min,
                                    next_attempt: Instant::now() + min,
                                });
                            }
                            RetryMsg::RetryNow => {
                                *pending_retry_now = true;
                                let now = Instant::now();
                                let min = retry_backoff_min();
                                for id in QUEUES.lock().unwrap().failed_ids_for_device(0) {
                                    schedules.entry(id).or_insert_with(|| RetrySchedule {
                                        backoff: min,
                                        next_attempt: now,
                                    });
                                }
                                for sched in schedules.values_mut() {
                                    sched.backoff = min;
                                    sched.next_attempt = now;
                                }
                            }
                        }
                    };

                    loop {
                        while let Ok(msg) = rx.try_recv() {
                            ingest(msg, &mut schedules, &mut initial_marks, &mut pending_retry_now);
                        }

                        // 1. Service offloaded initial markers first so `Preparing` queues from
                        //    `DropQueues` install their fence marks promptly.
                        //    Note: this single worker executes `build_queue_retirement_mark_for_worker`
                        //    (`GetDeviceRemovedReason` / `CreateFence` / `Signal`) synchronously for
                        //    both initial and retry attempts. A long driver stall after device removal
                        //    on one device can therefore delay fresh/retry marker creation on another
                        //    device, while `ucl-queue-retirement` sweep/drop stays unblocked; titles
                        //    run on one process-wide device where removal ends all work anyway.
                        if let Some((id, queue)) = initial_marks.pop_front() {
                            pending_retry_now = false;
                            let outcome = unsafe { build_queue_retirement_mark_for_worker(id, &queue) };
                            #[cfg(test)]
                            RETRY_WORKER_ATTEMPTS.fetch_add(1, Ordering::Release);
                            match outcome {
                                RetryMarkOutcome::Mark(mark) => {
                                    if let Err(mark) = mark_queue_retirement(id, mark) {
                                        let _ = fail_queue_retirement_inner(id, false);
                                        drop(mark);
                                        while let Ok(msg) = rx.try_recv() {
                                            ingest(msg, &mut schedules, &mut initial_marks, &mut pending_retry_now);
                                        }
                                        let min = retry_backoff_min();
                                        let next = if pending_retry_now { Instant::now() } else { Instant::now() + min };
                                        schedules.insert(id, RetrySchedule { backoff: min, next_attempt: next });
                                    } else {
                                        schedules.remove(&id);
                                        if let Some(worker) = retirement_worker() {
                                            let _ = worker.send(WorkerMsg::Sweep);
                                        }
                                    }
                                    drop_later(vec![queue]);
                                }
                                RetryMarkOutcome::DeviceRemoved => {
                                    schedules.remove(&id);
                                    let removed_owner = QUEUES.lock().unwrap().remove_retiring(id);
                                    QUEUE_STATE_CHANGED.notify_all();
                                    let mut to_drop = Vec::with_capacity(2);
                                    if let Some(owner) = removed_owner {
                                        invalidate_queue_caches(id);
                                        to_drop.push(owner);
                                    }
                                    to_drop.push(queue);
                                    drop_later(to_drop);
                                }
                                RetryMarkOutcome::TransientFail => {
                                    let _ = fail_queue_retirement_inner(id, false);
                                    while let Ok(msg) = rx.try_recv() {
                                        ingest(msg, &mut schedules, &mut initial_marks, &mut pending_retry_now);
                                    }
                                    let min = retry_backoff_min();
                                    let next = if pending_retry_now { Instant::now() } else { Instant::now() + min };
                                    schedules.insert(id, RetrySchedule { backoff: min, next_attempt: next });
                                    drop_later(vec![queue]);
                                }
                            }
                            continue;
                        }

                        // 2. Pick the earliest due failed-queue retry (per-queue backoff).
                        let now = Instant::now();
                        let due = schedules
                            .iter()
                            .filter(|(_, s)| s.next_attempt <= now)
                            .min_by_key(|(_, s)| s.next_attempt)
                            .map(|(&id, _)| id);

                        if let Some(id) = due {
                            pending_retry_now = false;
                            let Some(queue) = QUEUES.lock().unwrap().begin_retry_failed_one(id) else {
                                schedules.remove(&id);
                                continue;
                            };
                            let outcome = unsafe { build_queue_retirement_mark_for_worker(id, &queue) };
                            #[cfg(test)]
                            RETRY_WORKER_ATTEMPTS.fetch_add(1, Ordering::Release);
                            match outcome {
                                RetryMarkOutcome::Mark(mark) => {
                                    if let Err(mark) = mark_queue_retirement(id, mark) {
                                        let _ = fail_queue_retirement_inner(id, false);
                                        drop(mark);
                                        while let Ok(msg) = rx.try_recv() {
                                            ingest(msg, &mut schedules, &mut initial_marks, &mut pending_retry_now);
                                        }
                                        let min = retry_backoff_min();
                                        if pending_retry_now {
                                            schedules.insert(id, RetrySchedule { backoff: min, next_attempt: Instant::now() });
                                        } else if let Some(sched) = schedules.get_mut(&id) {
                                            sched.backoff = next_retry_backoff(sched.backoff);
                                            sched.next_attempt = Instant::now() + sched.backoff;
                                        }
                                    } else {
                                        schedules.remove(&id);
                                        if let Some(worker) = retirement_worker() {
                                            let _ = worker.send(WorkerMsg::Sweep);
                                        }
                                    }
                                    drop_later(vec![queue]);
                                }
                                RetryMarkOutcome::DeviceRemoved => {
                                    schedules.remove(&id);
                                    let removed_owner = QUEUES.lock().unwrap().remove_retiring(id);
                                    QUEUE_STATE_CHANGED.notify_all();
                                    let mut to_drop = Vec::with_capacity(2);
                                    if let Some(owner) = removed_owner {
                                        invalidate_queue_caches(id);
                                        to_drop.push(owner);
                                    }
                                    to_drop.push(queue);
                                    drop_later(to_drop);
                                }
                                RetryMarkOutcome::TransientFail => {
                                    let _ = fail_queue_retirement_inner(id, false);
                                    while let Ok(msg) = rx.try_recv() {
                                        ingest(msg, &mut schedules, &mut initial_marks, &mut pending_retry_now);
                                    }
                                    let min = retry_backoff_min();
                                    if pending_retry_now {
                                        schedules.insert(id, RetrySchedule { backoff: min, next_attempt: Instant::now() });
                                    } else if let Some(sched) = schedules.get_mut(&id) {
                                        sched.backoff = next_retry_backoff(sched.backoff);
                                        sched.next_attempt = Instant::now() + sched.backoff;
                                    }
                                    drop_later(vec![queue]);
                                }
                            }
                            continue;
                        }

                        // 3. Sleep until the earliest scheduled retry or a new wakeup.
                        let next_due = schedules.values().map(|s| s.next_attempt).min();
                        match next_due {
                            Some(when) => {
                                let wait = when.saturating_duration_since(Instant::now());
                                if !wait.is_zero() {
                                    match rx.recv_timeout(wait) {
                                        Ok(msg) => ingest(msg, &mut schedules, &mut initial_marks, &mut pending_retry_now),
                                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                                    }
                                }
                            }
                            None => match rx.recv() {
                                Ok(msg) => ingest(msg, &mut schedules, &mut initial_marks, &mut pending_retry_now),
                                Err(_) => break,
                            },
                        }
                    }
                })
                .ok()
                .map(|_| tx)
        })
        .as_ref()
}

fn schedule_failed_queue_retry(id: QueueId) {
    if let Some(worker) = failed_retry_worker() {
        let _ = worker.send(RetryMsg::Schedule(id));
    }
}

/// Wake `ucl-queue-retire-retry` immediately (non-blocking) when resources may have just been
/// freed (for example at the start of VRAM pressure reclaim), without running driver calls on the
/// caller's thread. Sends `RetryNow` whenever any queue is `Failed` or mid-attempt (`Preparing`)
/// so a wake arriving while an attempt is in flight is remembered instead of dropped.
pub(super) fn wake_failed_queue_retry() {
    if !QUEUES.lock().unwrap().has_failed_or_preparing() {
        return;
    }
    if let Some(worker) = failed_retry_worker() {
        let _ = worker.send(RetryMsg::RetryNow);
    }
}

/// First retiring queue currently standing in `Failed` (`true`) or `Preparing` (`false`), for
/// stall diagnostics when a completion snapshot cannot advance.
pub(super) fn blocking_retiring_queue() -> Option<(QueueId, bool)> {
    let queues = QUEUES.lock().unwrap();
    if let Some(entry) = queues.entries.iter().find(|e| matches!(&e.state, QueueState::Retiring(Retiring::Failed))) {
        return Some((entry.id, true));
    }
    queues
        .entries
        .iter()
        .find(|e| matches!(&e.state, QueueState::Retiring(Retiring::Preparing)))
        .map(|e| (e.id, false))
}

pub(super) fn queue_accepts_internal_work(raw: usize) -> bool {
    QUEUES
        .lock()
        .unwrap()
        .entries
        .iter()
        .find(|entry| entry.id.raw == raw)
        .is_none_or(|entry| matches!(&entry.state, QueueState::Active))
}

pub(super) unsafe fn pin_queue_for_internal_work(raw: usize) -> Option<ID3D12CommandQueue> {
    let queues = QUEUES.lock().unwrap();
    if let Some(entry) = queues.entries.iter().find(|entry| entry.id.raw == raw) {
        return matches!(&entry.state, QueueState::Active).then(|| entry.owner.clone());
    }
    ID3D12CommandQueue::from_raw_borrowed(&(raw as *mut c_void)).cloned()
}

#[allow(dead_code)] // Stage B API: wired to queue Release in a later unit.
pub(super) unsafe fn begin_queue_retirement(raw: usize) -> Option<(QueueId, ID3D12CommandQueue)> {
    let this = raw as *mut c_void;
    loop {
        let mut queues = QUEUES.lock().unwrap();
        if !queues.entries.iter().any(|entry| entry.id.raw == raw && matches!(&entry.state, QueueState::Active)) {
            return None;
        }
        // Resolve native AddRef/Release only while `QUEUES` holds an `Active` owner for `raw`,
        // guaranteeing `this` is live; an untracked or already-swept queue whose transient
        // Release observed refcount 1 may already have been destroyed on another thread.
        let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(super::real::native_fn(this, 1));
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(super::real::native_fn(this, 2));
        let refs_with_probe = add_ref(this);
        let retirement = queues.begin_retiring_if(raw, |_| refs_with_probe == 2);
        drop(queues);
        let refs = super::queue_submit::release(raw, || release(this));
        if refs == 0 {
            super::list_x::on_queue_release(raw);
            return retirement;
        }
        if retirement.is_some() || refs != 1 {
            return retirement;
        }
        // The last pre-transition snapshot dropped while the probe was held; retry because its
        // hooked Release could not observe the registry-only count hidden by our probe.
    }
}

#[allow(dead_code)] // Stage B API: wired to queue Release in a later unit.
pub(super) fn mark_queue_retirement(id: QueueId, mark: QueueRetirementMark) -> Result<(), QueueRetirementMark> {
    let result = {
        let mut queues = QUEUES.lock().unwrap();
        queues.mark_retiring(id, mark)
    };
    QUEUE_STATE_CHANGED.notify_all();
    result
}

fn fail_queue_retirement_inner(id: QueueId, wake_worker: bool) -> bool {
    let failed = QUEUES.lock().unwrap().fail_retiring(id);
    QUEUE_STATE_CHANGED.notify_all();
    if failed && wake_worker {
        schedule_failed_queue_retry(id);
    }
    failed
}

#[allow(dead_code)] // Stage B API: wired to queue Release in a later unit.
pub(super) fn fail_queue_retirement(id: QueueId) -> bool {
    fail_queue_retirement_inner(id, true)
}

#[allow(dead_code)] // Stage B API: completion is checked and owners are released in a later unit.
pub(super) fn queue_retirement_marks() -> Vec<(QueueId, QueueRetirementMark)> {
    QUEUES.lock().unwrap().retirement_marks()
}

#[allow(dead_code)] // Stage B API: returned owners must be dropped after this function unlocks.
pub(super) fn sweep_queue_retirements(completed: &[QueueId]) -> Vec<(QueueId, ID3D12CommandQueue)> {
    let retired = {
        let mut queues = QUEUES.lock().unwrap();
        queues.sweep(completed)
    };
    retired.into_iter().map(|(id, owner, mark)| {
        drop(mark);
        (id, owner)
    }).collect()
}

fn quiesce_queue(raw: usize) {
    super::list_x::stop_queue_submissions(raw);
    let candidate = {
        let mut candidate = CANDIDATE.lock().unwrap();
        candidate.is_some_and(|(queue, _)| queue == raw).then(|| candidate.take().unwrap().1)
    };
    // Fast lock-only check: unrelated queues return immediately without waiting on
    // `PRESENT_GATE` while another thread is inside `sc.Present` or a slot fence wait.
    let matches_presenter = PRESENTER.lock().unwrap().as_ref().is_some_and(|p| p.queue == raw);
    if matches_presenter {
        // Hold `PRESENT_GATE` across `drop(presenter)` (while NOT holding `PRESENTER`) so no
        // concurrent `sc.Present`, `ResizeBuffers`, or `CreateSwapChainForHwnd` can race with
        // swapchain teardown.
        let _gate = PRESENT_GATE.acquire();
        let presenter = {
            let mut presenter = PRESENTER.lock().unwrap();
            presenter.as_ref().is_some_and(|p| p.queue == raw).then(|| presenter.take().unwrap())
        };
        drop(presenter);
    }
    if let Some(resource) = candidate {
        unsafe { release(resource) };
    }
}

/// Remove every cache keyed by this queue's raw address after its retirement mark completes and
/// before the final owner is released. No callee holds one subsystem lock while taking another.
#[allow(dead_code)] // Stage C seam: called by the retirement worker in a later unit.
pub(super) fn invalidate_queue_caches(id: QueueId) {
    let raw = id.raw();
    quiesce_queue(raw);
    super::list_x::forget_queue(id);
    super::alloc_pool::forget_queue(id);
    super::cpu_writes::forget_queue(id);
    super::late_release::forget_queue(id);
    super::sparse::forget_queue(id);
    super::small_tex::forget_queue(id);
    super::title_textures::forget_queue(id);
    super::vram::forget_queue(id);
}

struct SendQueues(Vec<ID3D12CommandQueue>);
unsafe impl Send for SendQueues {}

enum WorkerMsg {
    Sweep,
    DropQueues(SendQueues),
}

#[cfg(test)]
static WORKER_SWEEP_ROUNDS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// True while running on `ucl-queue-retirement`, so a final `DropQueues` release offloads
    /// `CreateFence`/`Signal` marker creation to `ucl-queue-retire-retry` instead of blocking the
    /// sweep/drop worker.
    static ON_RETIREMENT_WORKER: Cell<bool> = const { Cell::new(false) };
}

fn retirement_worker() -> Option<&'static mpsc::Sender<WorkerMsg>> {
    static WORKER: OnceLock<Option<mpsc::Sender<WorkerMsg>>> = OnceLock::new();
    WORKER
        .get_or_init(|| {
            let (tx, rx) = mpsc::channel::<WorkerMsg>();
            std::thread::Builder::new()
                .name("ucl-queue-retirement".to_string())
                .spawn(move || {
                    crate::hle::thread_priority::boost_xcl_frame_thread("ucl-queue-retirement");
                    ON_RETIREMENT_WORKER.with(|c| c.set(true));
                    let mut sweeping = false;
                    loop {
                        let msg = if sweeping {
                            match rx.recv_timeout(Duration::from_millis(10)) {
                                Ok(m) => Some(m),
                                Err(mpsc::RecvTimeoutError::Timeout) => None,
                                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                            }
                        } else {
                            match rx.recv() {
                                Ok(m) => Some(m),
                                Err(_) => break,
                            }
                        };
                        let handle_msg = |msg: WorkerMsg, sweeping: &mut bool| match msg {
                            WorkerMsg::Sweep => *sweeping = true,
                            WorkerMsg::DropQueues(SendQueues(qs)) => {
                                #[cfg(test)]
                                note_test_drop_later(&qs);
                                drop(qs);
                            }
                        };
                        if let Some(m) = msg {
                            handle_msg(m, &mut sweeping);
                            while let Ok(more) = rx.try_recv() {
                                handle_msg(more, &mut sweeping);
                            }
                        }
                        if sweeping {
                            let marks = queue_retirement_marks();
                            if marks.is_empty() {
                                sweeping = false;
                                continue;
                            }
                            let completed: Vec<_> = marks
                                .iter()
                                .filter_map(|(id, mark)| (unsafe { mark.fence.GetCompletedValue() } >= mark.value).then_some(*id))
                                .collect();
                            drop(marks);
                            for (id, owner) in sweep_queue_retirements(&completed) {
                                invalidate_queue_caches(id);
                                drop(owner);
                            }
                            #[cfg(test)]
                            WORKER_SWEEP_ROUNDS.fetch_add(1, Ordering::Release);
                        }
                    }
                })
                .ok()
                .map(|_| tx)
        })
        .as_ref()
}

/// Release `ID3D12CommandQueue` references on the `ucl-queue-retirement` worker with no locks held,
/// so callers holding `STATE` never trigger `q_release` -> `retire_released_queue` synchronously.
/// If the worker is unavailable, leaks the references rather than dropping them under a lock.
pub(super) fn drop_later(queues: Vec<ID3D12CommandQueue>) {
    if queues.is_empty() {
        return;
    }
    if let Some(worker) = retirement_worker() {
        if let Err(err) = worker.send(WorkerMsg::DropQueues(SendQueues(queues))) {
            std::mem::forget(err.0);
        }
    } else {
        std::mem::forget(queues);
    }
}

/// The hooked Release found that only the registry owner remains. Atomically verify that fact,
/// stop internal submissions, and place the final completion marker. Any marker failure pins the
/// registry owner permanently, so its raw address cannot be reused with stale cache state.
pub(super) unsafe fn retire_released_queue(raw: usize) {
    let Some((id, queue)) = begin_queue_retirement(raw) else { return };
    #[cfg(test)]
    {
        let name = std::thread::current().name().unwrap_or("").to_string();
        if let Some(trace) = TEST_QUEUE_TRACES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|m| m.get_mut(&raw))
        {
            trace.retire_thread = Some(name);
        }
    }
    quiesce_queue(raw);
    if ON_RETIREMENT_WORKER.with(Cell::get) {
        if let Some(worker) = failed_retry_worker() {
            if let Err(err) = worker.send(RetryMsg::BuildInitialMark(id, SendQueue(queue))) {
                let RetryMsg::BuildInitialMark(_, SendQueue(q)) = err.0 else { unreachable!() };
                let _ = fail_queue_retirement_inner(id, false);
                drop(q);
            }
            return;
        }
        let _ = fail_queue_retirement_inner(id, false);
        return;
    }
    match build_queue_retirement_mark(&queue) {
        RetryMarkOutcome::Mark(mark) => {
            if let Err(mark) = mark_queue_retirement(id, mark) {
                let _ = fail_queue_retirement(id);
                drop(mark);
                return;
            }
            if let Some(worker) = retirement_worker() {
                let _ = worker.send(WorkerMsg::Sweep);
            }
        }
        RetryMarkOutcome::DeviceRemoved => {
            let removed_owner = QUEUES.lock().unwrap().remove_retiring(id);
            QUEUE_STATE_CHANGED.notify_all();
            if let Some(owner) = removed_owner {
                invalidate_queue_caches(id);
                drop_later(vec![owner]);
            }
        }
        RetryMarkOutcome::TransientFail => {
            let _ = fail_queue_retirement(id);
        }
    }
}

static EXECUTES: AtomicU64 = AtomicU64::new(0);

/// UCL is presenting on this thread (its own copy of the frame is being submitted).
pub(super) fn presenting() -> bool {
    IN_PRESENT.with(|c| c.get())
}

/// (PresentX calls, ExecuteCommandLists calls) so far
pub fn activity() -> (u64, u64) {
    (PRESENTS.load(Ordering::Relaxed), EXECUTES.load(Ordering::Relaxed))
}

pub unsafe fn note_execute(queue: *mut c_void, lists: &[*mut c_void]) {
    EXECUTES.fetch_add(1, Ordering::Relaxed);
    track_queue(queue as usize);
    // (what the title released is not let go here: this is a title thread, often the presenting one,
    // and `late_release`'s own threads look every few milliseconds, with this submit or without)
    if !enabled() || IN_PRESENT.with(|c| c.get()) || PRESENTX.load(Ordering::Relaxed) {
        return;
    }
    let handle = {
        let g = LISTS.lock().unwrap();
        let Some(m) = g.as_ref() else { return };
        lists.iter().rev().find_map(|l| m.get(&(*l as usize)).copied())
    };
    let Some(h) = handle else { return };
    let res = RTVS.lock().unwrap().as_ref().and_then(|m| m.get(&h).copied());
    let Some(res) = res else { return };
    if backbuffer_like(res).is_none() {
        return;
    }
    {
        let mut c = CANDIDATE.lock().unwrap();
        if c.map(|(_, r)| r) != Some(res) {
            add_ref(res);
            if let Some((_, old)) = c.replace((queue as usize, res)) {
                release(old);
            }
        }
    }
    // no console present call seen recently → present on submissions (rate limited)
    if now_ms().saturating_sub(LAST_BOUNDARY_MS.load(Ordering::Relaxed)) > 500 {
        let _ = present_now(Duration::from_millis(15), None, 0);
    }
}

/// StubHook for console-only queue methods (PresentX, frame events, …).
pub fn on_queue_console_method(_info: &StubInfo, _caller: usize) {
    if !enabled() || PRESENTX.load(Ordering::Relaxed) {
        return;
    }
    BOUNDARIES.fetch_add(1, Ordering::Relaxed);
    LAST_BOUNDARY_MS.store(now_ms(), Ordering::Relaxed);
    let _cost = super::write_watch_stats::deep().then(|| crate::hle::api_cost::time(crate::hle::api_cost::Call::Present));
    let _ = unsafe { present_now(Duration::from_millis(4), None, 0) };
}

// ---------------------------------------------------------------------------------------
// window
// ---------------------------------------------------------------------------------------

pub(crate) mod preparation;
mod compile_overlay;

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    if let Some(result) = preparation::on_message(hwnd, msg, wp) { return result; }
    // keyboard and mouse as the gamepad: raw mouse input, the cursor held in the window
    if crate::hle::kbm::on_message(hwnd.0, msg, wp.0, lp.0) {
        return LRESULT(0);
    }
    if gdi_updates_suppressed() {
        match msg {
            WM_ERASEBKGND => return LRESULT(1),
            WM_PAINT => {
                let _ = windows_sys::Win32::Graphics::Gdi::ValidateRect(hwnd.0, std::ptr::null());
                return LRESULT(0);
            }
            WM_NCPAINT => return LRESULT(0),
            _ => {}
        }
    }
    match msg {
        WM_CLOSE => {
            if let Some(_exit_owner) = super::pso_async::finish_for_shutdown(
                "wm_close",
                || crate::xlog_info!("UCL window closed – ending the game process"),
                || {},
            ) {
                windows::Win32::System::Threading::ExitProcess(0);
            }
            LRESULT(0)
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            LRESULT(0)
        }
        WM_TIMER if wp.0 == COMPILE_TIMER => {
            show_compiling(hwnd);
            present_overlay_refresh();
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}

/// The game's name in the UCL window's title: its display name from MicrosoftGame.config,
/// else its package identity.
fn window_name() -> String {
    static NAME: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    NAME.get_or_init(|| {
        let Some(b) = crate::state::boot() else { return "UCL".into() };
        crate::launcher::display_name(&b.game_root).unwrap_or_else(|| b.title.clone())
    })
    .clone()
}

/// the UCL window's timer for `show_compiling`
const COMPILE_TIMER: usize = 0x5C0;

/// Set once a DXGI swap chain is attached to the UCL window. Under Wine (which has no DWM
/// composition separating GDI window surfaces from Vulkan swap chains), subsequent
/// `SetWindowTextW` or GDI repaint calls flush the window's stale GDI backing bitmap — such as
/// the pre-launch shader preparation screen — into the display queue over live frames.
static SWAPCHAIN_ACTIVE: AtomicBool = AtomicBool::new(false);

fn suppress_gdi_updates(swapchain_active: bool, presented: u64, under_wine: bool) -> bool {
    under_wine && (swapchain_active || presented > 0)
}

fn gdi_updates_suppressed() -> bool {
    suppress_gdi_updates(
        SWAPCHAIN_ACTIVE.load(Ordering::Acquire),
        PRESENTS.load(Ordering::Relaxed),
        crate::util::under_wine(),
    )
}

/// While UCL compiles shaders (DXC, programs the disk cache did not have – the title draws
/// nothing with those pipelines meanwhile: after an UCL update the screen stays black while
/// thousands recompile) or the driver builds pipelines, the window's title says so
/// (`compiling_text`). It stays 2 s after the last compile (compiles in the title's own calls
/// come one by one), then only the game name and presented frame rate remain.
/// The active driver count includes cached blobs. The driver's completion counter covers cold builds only.
fn compiling_text(title: &str, work: &compile_overlay::CompileCounters) -> String {
    let running = work.dxc_running;
    let done = work.dxc_done;
    let active = work.driver_active();
    let blobs = work.driver_blob_building;
    let waiting = work.driver_waiting;
    let built = work.driver_done;
    let queued = work.queued;
    let failed = work.async_failed;
    let waiting = if waiting > 0 { format!(" ({waiting} waiting for a slot)") } else { String::new() };
    let queued = if queued > 0 { format!(", {queued} pipelines queued") } else { String::new() };
    let failed = if failed > 0 { format!(", {failed} failed") } else { String::new() };
    let driver = if blobs > 0 {
        format!("{active} running (cached blobs: {blobs}){waiting}, {built} cold builds done")
    } else {
        format!("{active} building{waiting}, {built} done")
    };
    format!("{title} | compiling shaders: DXC {running} running, {done} done | driver {driver}{queued}{failed}")
}

unsafe fn show_compiling(hwnd: HWND) {
    if gdi_updates_suppressed() {
        return;
    }
    static SHOWN: Mutex<Option<String>> = Mutex::new(None);
    static LAST_ACTIVE: Mutex<Option<Instant>> = Mutex::new(None);
    static FRAME_RATE: Mutex<Option<FrameRate>> = Mutex::new(None);
    let now = Instant::now();
    let presented = PRESENTS.load(Ordering::Relaxed);
    let fps = FRAME_RATE
        .lock()
        .unwrap()
        .get_or_insert_with(|| FrameRate::new(now, presented))
        .sample(now, presented);
    let work = compile_overlay::work_counts();
    let active = work.active();
    let recent = {
        let mut last = LAST_ACTIVE.lock().unwrap();
        if active {
            *last = Some(Instant::now());
        }
        last.is_some_and(|t| t.elapsed() < Duration::from_secs(2))
    };
    let title = format!("UCL – {} | {fps:.1} FPS", window_name());
    let text = if recent { compiling_text(&title, &work) } else { title };
    let mut shown = SHOWN.lock().unwrap();
    if shown.as_deref() != Some(text.as_str()) {
        let _ = SetWindowTextW(hwnd, &HSTRING::from(text.as_str()));
        *shown = Some(text);
    }
}

const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;
const ES_DISPLAY_REQUIRED: u32 = 0x0000_0002;
const ES_CONTINUOUS: u32 = 0x8000_0000;

extern "system" {
    fn SetThreadExecutionState(es_flags: u32) -> u32;
}

fn parse_keep_display_awake(val: Option<&str>) -> bool {
    let Some(v) = val else { return true; };
    let trimmed = v.trim();
    !(trimmed == "0" || trimmed.eq_ignore_ascii_case("false") || trimmed.eq_ignore_ascii_case("off"))
}

fn display_awake_flags(keep_awake: bool) -> u32 {
    if keep_awake {
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
    } else {
        ES_CONTINUOUS
    }
}

/// Holds `ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED` on the UCL window thread
/// while the window is open so Windows display idle power-off requests cannot fire mid-session
/// (e.g., gamepad-only play or unattended runs) and wedge `win32k` power request queues
/// (`WIN32K_POWER_WATCHDOG_TIMEOUT` 0x19C). Restores `ES_CONTINUOUS` on drop.
struct DisplayAwakeGuard {
    active: bool,
}

impl DisplayAwakeGuard {
    fn acquire() -> Self {
        let enabled = parse_keep_display_awake(
            std::env::var("UCL_KEEP_DISPLAY_AWAKE").ok().as_deref(),
        );
        if !enabled {
            return Self { active: false };
        }
        let prev = unsafe { SetThreadExecutionState(display_awake_flags(true)) };
        let active = prev != 0;
        if active {
            crate::xlog_info!("present: keeping display/system awake while UCL window is open");
        }
        Self { active }
    }
}

impl Drop for DisplayAwakeGuard {
    fn drop(&mut self) {
        if self.active {
            unsafe {
                SetThreadExecutionState(ES_CONTINUOUS);
            }
        }
    }
}

fn window_thread() {
    crate::hle::thread_priority::boost_xcl_frame_thread("ucl-window");
    unsafe {
        let Ok(inst) = GetModuleHandleW(PCWSTR::null()) else { return };
        let class = windows::core::w!("UCLGameWindow");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wndproc),
            hInstance: inst.into(),
            lpszClassName: class,
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            ..Default::default()
        };
        RegisterClassW(&wc);
        let cfg = crate::state::config();
        let title = window_name();
        let mut rc = RECT { left: 0, top: 0, right: cfg.window_width as i32, bottom: cfg.window_height as i32 };
        let _ = AdjustWindowRect(&mut rc, WS_OVERLAPPEDWINDOW, false);
        let (w, h) = (rc.right - rc.left, rc.bottom - rc.top);
        let (x, y) = window_position(&cfg.window_pos, w, h);
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            class,
            &HSTRING::from(format!("UCL – {title}")),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            x,
            y,
            w,
            h,
            None,
            None,
            Some(inst.into()),
            None,
        );
        let Ok(hwnd) = hwnd else {
            crate::xlog_error!("could not create the UCL window");
            return;
        };
        crate::xlog_info!("UCL window created ({}x{})", cfg.window_width, cfg.window_height);
        let _display_awake = DisplayAwakeGuard::acquire();
        if !preparation::active() { crate::hle::kbm::attach(hwnd.0); }
        SetTimer(Some(hwnd), COMPILE_TIMER, 500, None);
        HWND_RAW.store(hwnd.0 as isize, Ordering::Release);
        crate::gpu::pix_capture::set_target_window(hwnd.0 as *mut c_void);
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

/// The UCL window's top-left from `window_pos` (`UCL_WINDOW_POS` overrides): "auto" keeps
/// CW_USEDEFAULT (Windows may pick any monitor), "center" centers on the primary monitor's
/// work area, "x,y" is clamped into the nearest monitor's work area — a multi-monitor desktop
/// otherwise gets the window on whichever monitor Windows' cascade picks.
unsafe fn window_position(setting: &str, w: i32, h: i32) -> (i32, i32) {
    let env = std::env::var("UCL_WINDOW_POS").ok();
    let mode = env.as_deref().unwrap_or(setting).trim();
    if mode.is_empty() || mode.eq_ignore_ascii_case("auto") {
        return (CW_USEDEFAULT, CW_USEDEFAULT);
    }
    let work = |pt: POINT, flags: u32| -> Option<RECT> {
        let mon = MonitorFromPoint(pt, MONITOR_FROM_FLAGS(flags));
        if mon.is_invalid() {
            return None;
        }
        let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
        GetMonitorInfoW(mon, &mut mi).as_bool().then_some(mi.rcWork)
    };
    if mode.eq_ignore_ascii_case("center") {
        let Some(r) = work(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY.0) else {
            return (CW_USEDEFAULT, CW_USEDEFAULT);
        };
        return (r.left + ((r.right - r.left) - w).max(0) / 2, r.top + ((r.bottom - r.top) - h).max(0) / 2);
    }
    let Some((xs, ys)) = mode.split_once(',') else {
        crate::xlog_warn!("window_pos: expected \"auto\", \"center\" or \"x,y\", got {mode:?} – using auto");
        return (CW_USEDEFAULT, CW_USEDEFAULT);
    };
    let (Ok(x), Ok(y)) = (xs.trim().parse::<i32>(), ys.trim().parse::<i32>()) else {
        crate::xlog_warn!("window_pos: expected \"auto\", \"center\" or \"x,y\", got {mode:?} – using auto");
        return (CW_USEDEFAULT, CW_USEDEFAULT);
    };
    // clamp into the work area of the monitor nearest the requested top-left
    let Some(r) = work(POINT { x, y }, MONITOR_DEFAULTTONEAREST.0) else {
        return (x, y);
    };
    (x.clamp(r.left, (r.right - w).max(r.left)), y.clamp(r.top, (r.bottom - h).max(r.top)))
}

fn ensure_window() -> Option<HWND> {
    static START: Once = Once::new();
    START.call_once(|| {
        let _ = std::thread::Builder::new().name("ucl-window".into()).spawn(window_thread);
    });
    let t0 = Instant::now();
    while HWND_RAW.load(Ordering::Acquire) == 0 {
        if t0.elapsed() > Duration::from_secs(3) {
            return None;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    Some(HWND(HWND_RAW.load(Ordering::Acquire) as *mut c_void))
}

// ---------------------------------------------------------------------------------------
// presenter
// ---------------------------------------------------------------------------------------

/// Number of in-flight present command allocators (`UCL_PRESENT_SYNC=1` drops to 1).
const PRESENT_SLOTS: usize = 2;
/// Swap chain buffer count (triple buffered so frame N copies into a free buffer while frame N-1
/// finishes on the GPU and an earlier buffer scans out).
const SWAP_BUFFERS: u32 = 3;

/// Pipelined fence ring tracking which submitted present fence owns each command-allocator slot.
/// With `slots == 2`, presenting frame `N` waits only for frame `N - 2` (overlapping CPU/GPU work
/// across frames `N - 1` and `N`), while resize, queue switch, and `UCL_FRAME_DUMP` readbacks
/// drain all slots cleanly.
struct PresentRing {
    slot_fences: Vec<u64>,
    cur: usize,
    recorded_value: u64,
}

impl PresentRing {
    fn new(slots: usize) -> Self {
        Self { slot_fences: vec![0; slots.max(1)], cur: 0, recorded_value: 0 }
    }

    /// Observe `presenter_value` (`Presenter.value`) before starting the next present.
    /// If a new submission occurred since our last call (`presenter_value > recorded_value`),
    /// attaches `presenter_value` to the previous slot, rotates to the next slot, and returns
    /// `(slot_to_use, fence_to_wait, rotated_from_prev)`.
    fn begin_present(&mut self, presenter_value: u64) -> (usize, u64, Option<usize>) {
        if presenter_value > self.recorded_value {
            let prev = self.cur;
            self.slot_fences[prev] = presenter_value;
            self.recorded_value = presenter_value;
            let next = (prev + 1) % self.slot_fences.len();
            self.cur = next;
            let rotated = (next != prev).then_some(prev);
            return (next, self.slot_fences[next], rotated);
        }
        (self.cur, self.slot_fences[self.cur], None)
    }

    fn mark_slot_reusable(&mut self, slot: usize) {
        self.slot_fences[slot] = 0;
    }

    /// Mark all slots idle after draining up to `drained_value` (resize / queue switch / dump).
    fn mark_all_drained(&mut self, drained_value: u64) {
        self.slot_fences.fill(0);
        if drained_value > self.recorded_value {
            self.recorded_value = drained_value;
        }
    }
}

fn present_slot_count() -> usize {
    if std::env::var("UCL_PRESENT_SYNC").is_ok_and(|v| v.trim() == "1") {
        1
    } else {
        PRESENT_SLOTS
    }
}

struct PendingSlotWait {
    slot: usize,
    wait_val: u64,
    fence: ID3D12Fence,
    dev: ID3D12Device,
    event: HANDLE,
    timeout_ms: u32,
}

unsafe fn rotate_pipelined_slot(p: &mut Presenter, is_present_x: bool) -> Option<PendingSlotWait> {
    let (slot, wait_val, rotated) = p.ring.begin_present(p.value);
    if let Some(prev) = rotated {
        p.slot_sources[prev] = std::mem::take(&mut p.copy_sources);
        // If frame N-1 had an UCL_FRAME_DUMP wait timeout, keep its readback buffers alive on
        // slot `prev` until that slot's fence completes (preventing GPU UAF).
        p.slot_dumps[prev] = std::mem::take(&mut p.dumps);
        if let Some(spare) = p.spare_alloc.as_mut() {
            std::mem::swap(&mut p.alloc, spare);
        }
    }
    if wait_val > 0 {
        let timeout_ms = if is_present_x { 2000 } else { 100 };
        Some(PendingSlotWait {
            slot,
            wait_val,
            fence: p.fence.clone(),
            dev: p.dev.clone(),
            event: p.event,
            timeout_ms,
        })
    } else {
        None
    }
}

/// Non-blocking variant of [`prepare_pipelined_slot`] for the window timer's compile-overlay
/// stall refresh: returns `false` immediately if the oldest slot is still busy on the GPU.
unsafe fn prepare_pipelined_slot_nonblocking(p: &mut Presenter) -> bool {
    let (slot, wait_val, rotated) = p.ring.begin_present(p.value);
    if let Some(prev) = rotated {
        p.slot_sources[prev] = std::mem::take(&mut p.copy_sources);
        p.slot_dumps[prev] = std::mem::take(&mut p.dumps);
        if let Some(spare) = p.spare_alloc.as_mut() {
            std::mem::swap(&mut p.alloc, spare);
        }
    }
    if wait_val > 0 {
        let completed = p.fence.GetCompletedValue();
        if completed == u64::MAX {
            p.disabled = true;
            return false;
        }
        if completed < wait_val {
            return false;
        }
        p.ring.mark_slot_reusable(slot);
        p.slot_sources[slot].clear();
        p.slot_dumps[slot].clear();
    }
    true
}

fn mark_pipe_drained(p: &mut Presenter) {
    p.ring.mark_all_drained(p.value);
    for s in &mut p.slot_sources {
        s.clear();
    }
    for d in &mut p.slot_dumps {
        d.clear();
    }
}

pub(super) const COMPOSITOR_VS_HLSL: &str = "cbuffer Rect : register(b0) { float4 uv_rect; };\n\
             struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };\n\
             VSOut main(uint id : SV_VertexID) {\n\
                 float2 p = float2((id & 1) ? 3.0 : -1.0, (id & 2) ? -3.0 : 1.0);\n\
                 float2 t = float2((id & 1) ? 2.0 : 0.0, (id & 2) ? 2.0 : 0.0);\n\
                 VSOut o;\n\
                 o.pos = float4(p, 0.0, 1.0);\n\
                 o.uv = lerp(uv_rect.xy, uv_rect.zw, t);\n\
                 return o;\n\
             }";

pub(super) const COMPOSITOR_PS_LINEAR_HLSL: &str = "Texture2D tex : register(t0);\n\
             SamplerState smp : register(s0);\n\
             float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {\n\
                 return tex.Sample(smp, uv);\n\
             }";

pub(super) const COMPOSITOR_PS_POINT_HLSL: &str = "Texture2D tex : register(t0);\n\
             SamplerState smp : register(s1);\n\
             float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {\n\
                 return tex.Sample(smp, uv);\n\
             }";

unsafe fn compositor_shaders(dev: &ID3D12Device) -> Option<&'static (Vec<u8>, Vec<u8>, Vec<u8>)> {
    use super::builtin_shaders;
    if builtin_shaders::use_for_device(dev) {
        static BUILTIN: OnceLock<Option<(Vec<u8>, Vec<u8>, Vec<u8>)>> = OnceLock::new();
        return BUILTIN
            .get_or_init(|| match (
                builtin_shaders::present_blit_vs(),
                builtin_shaders::present_blit_ps(),
                builtin_shaders::present_blit_point_ps(),
            ) {
                (Ok(vs), Ok(ps_linear), Ok(ps_point)) => Some((vs, ps_linear, ps_point)),
                _ => None,
            })
            .as_ref();
    }
    static FXC: OnceLock<Option<(Vec<u8>, Vec<u8>, Vec<u8>)>> = OnceLock::new();
    FXC.get_or_init(|| {
        let vs = builtin_shaders::compile_fxc_dynamic(COMPOSITOR_VS_HLSL, "vs_5_0")?;
        let ps_linear = builtin_shaders::compile_fxc_dynamic(COMPOSITOR_PS_LINEAR_HLSL, "ps_5_0")?;
        let ps_point = builtin_shaders::compile_fxc_dynamic(COMPOSITOR_PS_POINT_HLSL, "ps_5_0")?;
        Some((vs, ps_linear, ps_point))
    })
    .as_ref()
}

/// Query the live present window client size `(width, height)` and DPI (`96` = 100%).
/// Falls back to `(fallback_w, fallback_h, 96)` when running headless (e.g. GPU unit tests).
unsafe fn overlay_window_metrics(fallback_w: u32, fallback_h: u32) -> (u32, u32, u32) {
    let raw = HWND_RAW.load(Ordering::Acquire);
    if raw == 0 {
        return (fallback_w, fallback_h, 96);
    }
    let hwnd = HWND(raw as *mut c_void);
    let mut rc = RECT::default();
    let (cw, ch) = if GetClientRect(hwnd, &mut rc).is_ok() {
        (
            (rc.right - rc.left).max(0) as u32,
            (rc.bottom - rc.top).max(0) as u32,
        )
    } else {
        (0, 0)
    };
    type GetDpiForWindowFn = unsafe extern "system" fn(HWND) -> u32;
    static GET_DPI: OnceLock<Option<GetDpiForWindowFn>> = OnceLock::new();
    let dpi = GET_DPI
        .get_or_init(|| {
            let user32 = GetModuleHandleW(windows::core::w!("user32.dll")).ok()?;
            let sym = windows::Win32::System::LibraryLoader::GetProcAddress(
                user32,
                windows::core::s!("GetDpiForWindow"),
            )?;
            Some(std::mem::transmute::<_, GetDpiForWindowFn>(sym))
        })
        .map(|f| f(hwnd))
        .filter(|&d| d >= 48)
        .unwrap_or(96);
    (
        if cw > 0 { cw } else { fallback_w },
        if ch > 0 { ch } else { fallback_h },
        dpi,
    )
}

const OVERLAY_SRV_OFFSET: usize = MAX_PLANES;
const COMPOSITOR_SRVS_PER_SLOT: usize = MAX_PLANES + 1;

/// `UCL_COMPOSITOR_PLANE_BARRIERS`: opt-in (default OFF). When `1` / `true` / `on`,
/// `Compositor::record` emits explicit `COMMON -> PIXEL_SHADER_RESOURCE` and
/// `PIXEL_SHADER_RESOURCE -> COMMON` subresource-0 barriers around sampling each unique source
/// plane instead of relying on implicit promotion/decay.
fn parse_compositor_plane_barriers(raw: Option<&str>) -> bool {
    let Some(s) = raw else { return false };
    let t = s.trim();
    t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on")
}

fn compositor_plane_barriers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_compositor_plane_barriers(
            std::env::var("UCL_COMPOSITOR_PLANE_BARRIERS").ok().as_deref(),
        );
        if on {
            crate::xlog_info!(
                "present: UCL_COMPOSITOR_PLANE_BARRIERS=1 enabled (explicit COMMON <-> PIXEL_SHADER_RESOURCE source-plane barriers)"
            );
        }
        on
    })
}

/// Collect unique source plane indices (excluding `dst_raw`, zero, and duplicate pointers) so
/// explicit compositor plane barriers never emit duplicate transitions on a single resource.
fn unique_compositor_plane_indices(plane_raws: &[usize], dst_raw: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(plane_raws.len().min(MAX_PLANES));
    let mut seen = [0usize; MAX_PLANES];
    let mut seen_len = 0usize;
    for (i, &raw) in plane_raws.iter().take(MAX_PLANES).enumerate() {
        if raw == 0 || raw == dst_raw || seen[..seen_len].contains(&raw) {
            continue;
        }
        seen[seen_len] = raw;
        seen_len += 1;
        out.push(i);
    }
    out
}

struct Compositor {
    root_sig: ID3D12RootSignature,
    psos: HashMap<i32, (ID3D12PipelineState, ID3D12PipelineState, ID3D12PipelineState)>,
    rtv_heap: ID3D12DescriptorHeap,
    srv_heap: ID3D12DescriptorHeap,
    srv_inc: u32,
}

impl Compositor {
    unsafe fn new(dev: &ID3D12Device) -> Option<Self> {
        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 4 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let samplers = [
            D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                MaxLOD: f32::MAX,
                ShaderRegister: 0,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
                ..Default::default()
            },
            D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                MaxLOD: f32::MAX,
                ShaderRegister: 1,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
                ..Default::default()
            },
        ];
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: samplers.len() as u32,
            pStaticSamplers: samplers.as_ptr(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let mut ser: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut ser, None).ok()?;
        let ser = ser?;
        let root_sig: ID3D12RootSignature = dev
            .CreateRootSignature(0, std::slice::from_raw_parts(ser.GetBufferPointer() as *const u8, ser.GetBufferSize()))
            .ok()?;
        let rtv_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
            .ok()?;
        let srv_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                // a set per present in flight (planes + optional compile overlay): the GPU still reads the last one's
                NumDescriptors: (COMPOSITOR_SRVS_PER_SLOT * PRESENT_SLOTS) as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })
            .ok()?;
        let srv_inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        Some(Self { root_sig, psos: HashMap::new(), rtv_heap, srv_heap, srv_inc })
    }

    unsafe fn psos_for(
        &mut self,
        dev: &ID3D12Device,
        fmt: DXGI_FORMAT,
    ) -> Option<(ID3D12PipelineState, ID3D12PipelineState, ID3D12PipelineState)> {
        if let Some(triple) = self.psos.get(&fmt.0) {
            return Some(triple.clone());
        }
        let (vs, ps_linear, ps_point) = compositor_shaders(dev)?;
        let make_pso = |ps: &[u8], blend: bool| -> Option<ID3D12PipelineState> {
            let mut pd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(self.root_sig.clone())),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as _, BytecodeLength: vs.len() },
                PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr() as _, BytecodeLength: ps.len() },
                SampleMask: u32::MAX,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            pd.RasterizerState.DepthClipEnable = false.into();
            pd.DepthStencilState.DepthEnable = false.into();
            pd.DepthStencilState.StencilEnable = false.into();
            pd.RTVFormats[0] = fmt;
            let rt = &mut pd.BlendState.RenderTarget[0];
            rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
            if blend {
                rt.BlendEnable = true.into();
                rt.SrcBlend = D3D12_BLEND_ONE;
                rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
                rt.BlendOp = D3D12_BLEND_OP_ADD;
                rt.SrcBlendAlpha = D3D12_BLEND_ONE;
                rt.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
                rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
            } else {
                rt.BlendEnable = false.into();
            }
            let pso = dev.CreateGraphicsPipelineState(&pd).ok();
            let _ = ManuallyDrop::into_inner(pd.pRootSignature);
            pso
        };
        let triple = (make_pso(ps_linear, false)?, make_pso(ps_linear, true)?, make_pso(ps_point, true)?);
        self.psos.insert(fmt.0, triple.clone());
        Some(triple)
    }

    unsafe fn draw_overlay(
        &self,
        dev: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        dst_w: u32,
        dst_h: u32,
        overlay_pso: &ID3D12PipelineState,
        overlay: &compile_overlay::OverlayDraw<'_>,
        slot: usize,
    ) {
        let srv_idx = (slot % PRESENT_SLOTS) * COMPOSITOR_SRVS_PER_SLOT + OVERLAY_SRV_OFFSET;
        let mut srv_cpu = self.srv_heap.GetCPUDescriptorHandleForHeapStart();
        srv_cpu.ptr += srv_idx * self.srv_inc as usize;
        let mut srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        srv_desc.Anonymous.Texture2D.MipLevels = 1;
        dev.CreateShaderResourceView(overlay.tex, Some(&srv_desc), srv_cpu);

        let (client_w, client_h, dpi) = overlay_window_metrics(dst_w, dst_h);
        let (ox, oy, ow, oh) =
            compile_overlay::overlay_viewport_scaled(dst_w, dst_h, client_w, client_h, dpi, overlay.w, overlay.h);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: ox,
            TopLeftY: oy,
            Width: ow,
            Height: oh,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        list.RSSetScissorRects(&[RECT {
            left: ox as i32,
            top: oy as i32,
            right: ((ox + ow).ceil() as i32).min(dst_w as i32),
            bottom: ((oy + oh).ceil() as i32).min(dst_h as i32),
        }]);
        list.SetPipelineState(overlay_pso);
        list.SetGraphicsRoot32BitConstants(0, 4, overlay.uv_rect.as_ptr() as *const c_void, 0);
        let mut gpu = self.srv_heap.GetGPUDescriptorHandleForHeapStart();
        gpu.ptr += (srv_idx as u64) * (self.srv_inc as u64);
        list.SetGraphicsRootDescriptorTable(1, gpu);
        list.DrawInstanced(3, 1, 0, 0);
    }

    unsafe fn record(
        &mut self,
        dev: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        dst: &ID3D12Resource,
        dst_w: u32,
        dst_h: u32,
        dst_fmt: DXGI_FORMAT,
        planes: &[(ID3D12Resource, D3D12_RESOURCE_DESC, [f32; 4])],
        slot: usize,
        overlay: Option<&compile_overlay::OverlayDraw<'_>>,
        plane_barriers: bool,
    ) -> bool {
        let active = &planes[..planes.len().min(MAX_PLANES)];
        let plane_ok = |d: &D3D12_RESOURCE_DESC| {
            d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && d.SampleDesc.Count == 1
                && !d.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
                && swap_format(d.Format).is_some()
        };
        if dst_w == 0 || dst_h == 0 || active.is_empty() || !active.iter().all(|(_, d, _)| plane_ok(d)) {
            return false;
        }
        let first = (slot % PRESENT_SLOTS) * COMPOSITOR_SRVS_PER_SLOT;
        let Some((opaque_pso, blend_pso, overlay_pso)) = self.psos_for(dev, dst_fmt) else { return false };
        let rtv_cpu = self.rtv_heap.GetCPUDescriptorHandleForHeapStart();
        let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
            Format: dst_fmt,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        dev.CreateRenderTargetView(dst, Some(&rtv_desc), rtv_cpu);
        let srv_cpu_base = self.srv_heap.GetCPUDescriptorHandleForHeapStart();
        for (i, (res, desc, _)) in active.iter().enumerate() {
            let mut srv_cpu = srv_cpu_base;
            srv_cpu.ptr += (first + i) * self.srv_inc as usize;
            let srv_fmt = if matches!(
                desc.Format,
                DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
            ) {
                // Even if a caller supplied a guest-restored sRGB desc (29 / 91), inspect the
                // unhooked native resource format so promoted *_TYPELESS (27 / 90) targets still
                // sample as legal linear *_UNORM (28 / 87) while genuinely typed *_UNORM_SRGB
                // resources stay *_UNORM_SRGB.
                compositor_srv_format(native_resource_desc(res).Format)
            } else {
                compositor_srv_format(desc.Format)
            };
            let mut srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: srv_fmt,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                ..Default::default()
            };
            srv_desc.Anonymous.Texture2D.MipLevels = 1;
            dev.CreateShaderResourceView(res, Some(&srv_desc), srv_cpu);
        }
        let barrier_planes: Vec<usize> = if plane_barriers {
            let raws: Vec<usize> = active.iter().map(|(r, _, _)| r.as_raw() as usize).collect();
            unique_compositor_plane_indices(&raws, dst.as_raw() as usize)
        } else {
            Vec::new()
        };
        if !barrier_planes.is_empty() {
            let pre: Vec<D3D12_RESOURCE_BARRIER> = barrier_planes
                .iter()
                .map(|&i| {
                    transition_sub(
                        &active[i].0,
                        0,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    )
                })
                .collect();
            list.ResourceBarrier(&pre);
        }
        list.OMSetRenderTargets(1, Some(&rtv_cpu), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: dst_w as f32,
            Height: dst_h as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: dst_w as i32, bottom: dst_h as i32 }]);
        list.SetGraphicsRootSignature(&self.root_sig);
        list.SetDescriptorHeaps(&[Some(self.srv_heap.clone())]);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        let srv_gpu_base = self.srv_heap.GetGPUDescriptorHandleForHeapStart();
        for (i, (_, _, uv_rect)) in active.iter().enumerate() {
            list.SetPipelineState(if i == 0 { &opaque_pso } else { &blend_pso });
            list.SetGraphicsRoot32BitConstants(0, 4, uv_rect.as_ptr() as *const c_void, 0);
            let mut gpu = srv_gpu_base;
            gpu.ptr += ((first + i) as u64) * (self.srv_inc as u64);
            list.SetGraphicsRootDescriptorTable(1, gpu);
            list.DrawInstanced(3, 1, 0, 0);
        }
        if !barrier_planes.is_empty() {
            let post: Vec<D3D12_RESOURCE_BARRIER> = barrier_planes
                .iter()
                .map(|&i| {
                    transition_sub(
                        &active[i].0,
                        0,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COMMON,
                    )
                })
                .collect();
            list.ResourceBarrier(&post);
        }
        if let Some(ov) = overlay {
            self.draw_overlay(dev, list, dst_w, dst_h, &overlay_pso, ov, slot);
        }
        true
    }

    unsafe fn record_overlay_only(
        &mut self,
        dev: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        dst: &ID3D12Resource,
        dst_w: u32,
        dst_h: u32,
        dst_fmt: DXGI_FORMAT,
        clear_bg: Option<[f32; 4]>,
        overlay: &compile_overlay::OverlayDraw<'_>,
        slot: usize,
    ) -> bool {
        if dst_w == 0 || dst_h == 0 {
            return false;
        }
        let Some((_, _, overlay_pso)) = self.psos_for(dev, dst_fmt) else { return false };
        let rtv_cpu = self.rtv_heap.GetCPUDescriptorHandleForHeapStart();
        let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
            Format: dst_fmt,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        dev.CreateRenderTargetView(dst, Some(&rtv_desc), rtv_cpu);
        if let Some(bg) = clear_bg {
            list.ClearRenderTargetView(rtv_cpu, &bg, None);
        }
        list.OMSetRenderTargets(1, Some(&rtv_cpu), false, None);
        list.SetGraphicsRootSignature(&self.root_sig);
        list.SetDescriptorHeaps(&[Some(self.srv_heap.clone())]);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        self.draw_overlay(dev, list, dst_w, dst_h, &overlay_pso, overlay, slot);
        true
    }
}

/// Idle duration after which an unused `last_frame_copy` snapshot texture is dropped to reclaim VRAM.
const LAST_FRAME_COPY_IDLE_DROP: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LastFrameCopyAction {
    /// Allocate (if needed) and copy the clean frame into `last_frame_copy` this present.
    Capture,
    /// Skip the per-frame GPU copy and mark any retained texture invalid, keeping the allocation
    /// warm until idle timeout or VRAM pressure.
    SkipKeepWarm,
    /// Skip the per-frame GPU copy and release any `last_frame_copy` allocation immediately.
    SkipAndDrop,
}

fn last_frame_copy_policy(
    overlay_enabled: bool,
    overlay_visible: bool,
    in_bulk: bool,
    title_held: bool,
    vram_pressured: bool,
    idle_for: Option<Duration>,
) -> LastFrameCopyAction {
    if !overlay_enabled {
        return LastFrameCopyAction::SkipAndDrop;
    }
    if overlay_visible || in_bulk || title_held {
        return LastFrameCopyAction::Capture;
    }
    if vram_pressured || idle_for.is_some_and(|d| d >= LAST_FRAME_COPY_IDLE_DROP) {
        LastFrameCopyAction::SkipAndDrop
    } else {
        LastFrameCopyAction::SkipKeepWarm
    }
}

struct LastFrameCopy {
    tex: ID3D12Resource,
    w: u32,
    h: u32,
    fmt: DXGI_FORMAT,
    /// True iff `tex` contains a freshly captured clean frame from the active compile/overlay
    /// episode (not a warm idle allocation from an earlier burst).
    valid: bool,
    /// When `tex` was last written or displayed; used to drop idle allocations after
    /// `LAST_FRAME_COPY_IDLE_DROP`.
    last_used: Instant,
}

static LAST_FRAME_COPY_DEV: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LAST_FRAME_COPY_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Live `(bytes, count)` of the presenter's `last_frame_copy` DEFAULT texture on `device`.
pub(super) fn last_frame_copy_stats_for(device: usize) -> (u64, u64) {
    if device == 0 || LAST_FRAME_COPY_DEV.load(std::sync::atomic::Ordering::Acquire) != device {
        return (0, 0);
    }
    let bytes = LAST_FRAME_COPY_BYTES.load(std::sync::atomic::Ordering::Acquire);
    if bytes > 0 { (bytes, 1) } else { (0, 0) }
}

fn clear_last_frame_copy_stats() {
    LAST_FRAME_COPY_BYTES.store(0, std::sync::atomic::Ordering::Release);
    LAST_FRAME_COPY_DEV.store(0, std::sync::atomic::Ordering::Release);
}

/// Exclusive serialization gate for `IDXGISwapChain3` and `Presenter` pipeline operations
/// (`rotate_pipelined_slot` fence waits, `ResizeBuffers`, `CreateSwapChainForHwnd`,
/// `GetCurrentBackBufferIndex`, `sc.Present`, `Presenter::drop`), strictly ordered OUTSIDE
/// `PRESENTER`.
///
/// Lock hierarchy: `PRESENTX_LOCK` -> `PRESENT_GATE` -> `PRESENTER`.
/// Holding a `PresentGateGuard` guarantees zero concurrent DXGI / swapchain / ring-slot access
/// while allowing `PRESENTER` to be released across blocking GPU fence waits, `sc.Present(0, 0)`,
/// and `UCL_FRAME_DUMP` disk I/O so unrelated queue retirements (`quiesce_queue`) never stall on
/// an in-flight present.
struct PresentGate {
    busy: Mutex<bool>,
    cv: Condvar,
}

struct PresentGateGuard<'a> {
    gate: &'a PresentGate,
}

impl PresentGate {
    const fn new() -> Self {
        Self { busy: Mutex::new(false), cv: Condvar::new() }
    }

    fn acquire(&self) -> PresentGateGuard<'_> {
        let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        while *busy {
            busy = self.cv.wait(busy).unwrap_or_else(|e| e.into_inner());
        }
        *busy = true;
        PresentGateGuard { gate: self }
    }

    fn try_acquire(&self) -> Option<PresentGateGuard<'_>> {
        let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        if *busy {
            return None;
        }
        *busy = true;
        Some(PresentGateGuard { gate: self })
    }

    #[cfg(test)]
    fn is_busy(&self) -> bool {
        *self.busy.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Drop for PresentGateGuard<'_> {
    fn drop(&mut self) {
        let mut busy = self.gate.busy.lock().unwrap_or_else(|e| e.into_inner());
        *busy = false;
        self.gate.cv.notify_all();
    }
}

static PRESENT_GATE: PresentGate = PresentGate::new();

/// Minimum active duration (250 ms) before delayed non-PSO stall holds (such as texture refresh
/// upload batches) engage `ucl_stall_held()`. Healthy short batches never pause title `Sleep`.
pub(crate) const DELAYED_STALL_HOLD_THRESHOLD_MS: u64 = 250;

/// Minimum in-flight `Present` duration (1 s) before title `Sleep` watchdog holds engage.
/// Healthy frames complete well under this threshold and incur zero watchdog holds.
pub(crate) const PRESENT_STALL_HOLD_THRESHOLD_MS: u64 = 1_000;

/// Maximum continuous duration (120 s) any non-PSO UCL stall hold (active VRAM/OS-trim reclaim,
/// contended `AWAY` waits, long refresh upload batches, stalled `Present`, or non-PSO `PcCall`)
/// may pause title `Sleep` calls before releasing as a safety cap so genuine infinite deadlocks are
/// never masked forever.
pub(crate) const STALL_HOLD_MAX_MS: u64 = 120_000;

const STALL_COUNT_SHIFT: u32 = 48;
const STALL_TS_MASK: u64 = (1u64 << STALL_COUNT_SHIFT) - 1;

/// Lock-free bounded stall-hold tracker packing `(active_count: u16 << 48) | (since_ms: u48)`
/// into a single `AtomicU64` so concurrent enters/exits cannot race or lose the episode timestamp.
pub(crate) struct StallHoldState {
    packed: AtomicU64,
}

impl StallHoldState {
    pub(crate) const fn new() -> Self {
        Self { packed: AtomicU64::new(0) }
    }

    pub(crate) fn enter_at(&self, now_ms: u64) {
        let ts = now_ms.max(1) & STALL_TS_MASK;
        let mut cur = self.packed.load(Ordering::Acquire);
        loop {
            let count = cur >> STALL_COUNT_SHIFT;
            let next = if count == 0 {
                (1u64 << STALL_COUNT_SHIFT) | ts
            } else {
                let next_count = count.saturating_add(1).min(u16::MAX as u64);
                (next_count << STALL_COUNT_SHIFT) | (cur & STALL_TS_MASK)
            };
            match self.packed.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    pub(crate) fn exit(&self) {
        let mut cur = self.packed.load(Ordering::Acquire);
        loop {
            let count = cur >> STALL_COUNT_SHIFT;
            if count == 0 {
                return;
            }
            let next = if count == 1 {
                0
            } else {
                ((count - 1) << STALL_COUNT_SHIFT) | (cur & STALL_TS_MASK)
            };
            match self.packed.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    pub(crate) fn is_held_between(&self, now_ms: u64, min_ms: u64, max_ms: u64) -> bool {
        let cur = self.packed.load(Ordering::Acquire);
        let count = cur >> STALL_COUNT_SHIFT;
        if count == 0 {
            return false;
        }
        let since = cur & STALL_TS_MASK;
        let now = now_ms.max(1) & STALL_TS_MASK;
        let elapsed = now.saturating_sub(since);
        elapsed >= min_ms && elapsed < max_ms
    }

    pub(crate) fn is_held_at(&self, now_ms: u64, max_ms: u64) -> bool {
        self.is_held_between(now_ms, 0, max_ms)
    }

    #[cfg(test)]
    pub(crate) fn active_count(&self) -> u64 {
        self.packed.load(Ordering::Acquire) >> STALL_COUNT_SHIFT
    }
}

static STALL_HOLD: StallHoldState = StallHoldState::new();
static DELAYED_STALL_HOLD: StallHoldState = StallHoldState::new();

/// Timestamp (`monotonic_ms()`, always `>= 1`) when the currently executing `Present` pipeline
/// entered its exclusive window, or `0` when no `Present` is in flight. Written only while
/// `PRESENT_GATE` is held, read lock-freely by `kernelx::Sleep`.
static PRESENT_INFLIGHT_SINCE_MS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn monotonic_ms() -> u64 {
    // Always >= 1 so `0` unambiguously denotes inactive/idle.
    now_ms().saturating_add(1)
}

/// RAII guard marking an active UCL-side maintenance stall (such as VRAM/OS-trim reclaim,
/// contended `AWAY` waits, or long texture refresh batches) so title `Sleep` calls
/// `>= SLEEP_HOLD_MIN_MS` pause for the duration of the stall (capped at `STALL_HOLD_MAX_MS`).
/// Automatically releases on drop, including unwinding.
pub(crate) struct StallHoldGuard {
    state: &'static StallHoldState,
}

impl Drop for StallHoldGuard {
    fn drop(&mut self) {
        self.state.exit();
    }
}

/// Enter an immediate bounded non-PSO UCL stall hold for the lifetime of the returned RAII guard.
pub(crate) fn stall_hold() -> StallHoldGuard {
    STALL_HOLD.enter_at(monotonic_ms());
    StallHoldGuard { state: &STALL_HOLD }
}

/// Enter a bounded non-PSO UCL stall hold that only engages `ucl_stall_held()` once active for
/// `>= DELAYED_STALL_HOLD_THRESHOLD_MS` (250 ms) and caps at `STALL_HOLD_MAX_MS` (120 s).
/// Fast batches completing under 250 ms never pause title `Sleep`.
pub(crate) fn stall_hold_after_250ms() -> StallHoldGuard {
    DELAYED_STALL_HOLD.enter_at(monotonic_ms());
    StallHoldGuard { state: &DELAYED_STALL_HOLD }
}

/// Pure predicate deciding whether an in-flight `Present` starting at `since_ms` (`0` = idle)
/// has exceeded `PRESENT_STALL_HOLD_THRESHOLD_MS` while staying strictly below `STALL_HOLD_MAX_MS`.
pub(crate) const fn present_stall_held_at(now_ms: u64, since_ms: u64) -> bool {
    if since_ms == 0 {
        return false;
    }
    let elapsed = now_ms.saturating_sub(since_ms);
    elapsed >= PRESENT_STALL_HOLD_THRESHOLD_MS && elapsed < STALL_HOLD_MAX_MS
}

/// True while an in-flight `Present` has been stalled for `>= 1 s` (and `< 120 s`).
pub(crate) fn present_stall_held() -> bool {
    let since = PRESENT_INFLIGHT_SINCE_MS.load(Ordering::Acquire);
    since != 0 && present_stall_held_at(monotonic_ms(), since)
}

/// True while a bounded non-PSO UCL stall (active immediate `StallHoldGuard`, `>= 250 ms`
/// delayed `StallHoldGuard`, `>= 1 s` stalled `Present`, or `>= 250 ms` non-PSO `PcCall`) is in
/// progress and within `STALL_HOLD_MAX_MS`. Lock-free fast path when idle.
pub(crate) fn ucl_stall_held() -> bool {
    if STALL_HOLD.packed.load(Ordering::Acquire) != 0
        && STALL_HOLD.is_held_at(monotonic_ms(), STALL_HOLD_MAX_MS)
    {
        return true;
    }
    if DELAYED_STALL_HOLD.packed.load(Ordering::Acquire) != 0
        && DELAYED_STALL_HOLD.is_held_between(
            monotonic_ms(),
            DELAYED_STALL_HOLD_THRESHOLD_MS,
            STALL_HOLD_MAX_MS,
        )
    {
        return true;
    }
    if present_stall_held() {
        return true;
    }
    super::pso_async::pc_call_stall_held(Duration::from_millis(STALL_HOLD_MAX_MS))
}

/// Single-owner RAII timestamp guard for `PRESENT_INFLIGHT_SINCE_MS`; MUST be constructed and
/// dropped strictly while `PRESENT_GATE` is held.
struct PresentStallGuard {
    _private: (),
}

impl PresentStallGuard {
    fn enter() -> Self {
        PRESENT_INFLIGHT_SINCE_MS.store(monotonic_ms(), Ordering::Release);
        Self { _private: () }
    }
}

impl Drop for PresentStallGuard {
    fn drop(&mut self) {
        PRESENT_INFLIGHT_SINCE_MS.store(0, Ordering::Release);
    }
}

struct Presenter {
    queue: usize,
    dev: ID3D12Device,
    sc: Option<IDXGISwapChain3>,
    w: u32,
    h: u32,
    fmt: DXGI_FORMAT,
    alloc: ID3D12CommandAllocator,
    spare_alloc: Option<ID3D12CommandAllocator>,
    ring: PresentRing,
    slot_sources: Vec<Vec<ID3D12Resource>>,
    slot_dumps: Vec<Vec<FrameDump>>,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    copy_sources: Vec<ID3D12Resource>,
    compositor: Option<Compositor>,
    compile_overlay: Option<compile_overlay::CompileOverlay>,
    fps_hud: Option<compile_overlay::FpsHud>,
    dumps: Vec<FrameDump>,
    disabled: bool,
    allow_tearing: bool,
    value: u64,
    event: HANDLE,
    last: Instant,
    last_overlay_refresh: Option<Instant>,
    /// Snapshot of the last clean rendered backbuffer (captured only while the compile overlay,
    /// bulk compile, or a title-held stall is active, and released after idle timeout or under
    /// VRAM pressure) so `present_overlay_refresh` never wipes the live game frame to a blank
    /// solid color while idle gameplay pays zero extra `CopyResource` bandwidth.
    last_frame_copy: Option<LastFrameCopy>,
}

struct FrameDump {
    _source: ID3D12Resource,
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    format: DXGI_FORMAT,
    tag: String,
}

unsafe impl Send for Presenter {}

static PRESENTER: Mutex<Option<Presenter>> = Mutex::new(None);

unsafe fn transition(res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    transition_sub(res, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after)
}

unsafe fn transition_sub(res: &ID3D12Resource, sub: u32, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::transmute_copy(res),
                Subresource: sub,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn present_device_removed(dev: &ID3D12Device, err: &windows::core::Error) -> bool {
    is_device_removed_hr(err.code()) || unsafe { dev.GetDeviceRemovedReason() }.is_err()
}

/// Replace `p.list` and `p.alloc` with a fresh closed command list on a fresh allocator.
/// Drops the old (possibly open/failed) list before replacing its allocator so we never create
/// two open lists on the same allocator or keep a broken open list around.
unsafe fn replace_present_list(p: &mut Presenter) -> windows::core::Result<()> {
    let new_alloc: ID3D12CommandAllocator = p.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    let new_list: ID3D12GraphicsCommandList =
        p.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &new_alloc, None)?;
    new_list.Close()?;
    p.list = new_list;
    p.alloc = new_alloc;
    Ok(())
}

/// Generic reset/record/close recovery loop shared between `present` and unit tests.
/// Never submits a failed list; logs the failing call name and HRESULT; replaces the list and
/// allocator after any failed `Reset` or `Close`; and if a failed `Close` carried a dump, invokes
/// `on_dump_dropped()`, does NOT set `*disabled`, and re-records the same present once without it.
#[allow(clippy::too_many_arguments)]
unsafe fn reset_record_close_with_recovery<S, D>(
    state: &mut S,
    dev: &ID3D12Device,
    disabled: &mut bool,
    mut has_dump: bool,
    mut reset_alloc: impl FnMut(&mut S) -> windows::core::Result<()>,
    mut reset_list: impl FnMut(&mut S) -> windows::core::Result<()>,
    mut replace_list: impl FnMut(&mut S) -> windows::core::Result<()>,
    mut record_and_close: impl FnMut(&mut S, bool) -> (bool, Vec<D>, windows::core::Result<()>),
    mut on_dump_dropped: impl FnMut(),
) -> Option<(Vec<D>, bool)> {
    for attempt in 0..2 {
        let allow_dump = attempt == 0 && has_dump;
        let mut reset_ok = false;
        for reset_try in 0..2 {
            let step_err = match reset_alloc(state) {
                Ok(()) => match reset_list(state) {
                    Ok(()) => {
                        reset_ok = true;
                        break;
                    }
                    Err(e) => ("list.Reset", e),
                },
                Err(e) => ("alloc.Reset", e),
            };
            let (call_name, e) = step_err;
            crate::xlog_error!(
                "present: {call_name} failed (hr={:#010x}, attempt={attempt}, reset_try={reset_try}): {e}",
                e.code().0 as u32
            );
            if let Err(re) = replace_list(state) {
                crate::xlog_error!(
                    "present: replace_present_list failed (hr={:#010x}): {re}",
                    re.code().0 as u32
                );
                if present_device_removed(dev, &re) {
                    *disabled = true;
                }
                if allow_dump {
                    on_dump_dropped();
                }
                return None;
            }
            if reset_try == 1 {
                if present_device_removed(dev, &e) {
                    *disabled = true;
                }
                if allow_dump {
                    on_dump_dropped();
                }
                return None;
            }
        }
        if !reset_ok {
            return None;
        }
        let (carried_dump, dumps, close_res) = record_and_close(state, allow_dump);
        match close_res {
            Ok(()) => return Some((dumps, carried_dump)),
            Err(e) => {
                crate::xlog_error!(
                    "present: list.Close failed (hr={:#010x}, carried_dump={carried_dump}, attempt={attempt}): {e}",
                    e.code().0 as u32
                );
                drop(dumps);
                if let Err(re) = replace_list(state) {
                    crate::xlog_error!(
                        "present: replace_present_list after Close failure failed (hr={:#010x}): {re}",
                        re.code().0 as u32
                    );
                    if present_device_removed(dev, &re) {
                        *disabled = true;
                    }
                    if carried_dump {
                        on_dump_dropped();
                    }
                    return None;
                }
                if carried_dump {
                    on_dump_dropped();
                    has_dump = false;
                    continue;
                }
                if present_device_removed(dev, &e) {
                    *disabled = true;
                }
                return None;
            }
        }
    }
    None
}

unsafe fn new_presenter(queue: usize) -> Option<Presenter> {
    let dev_raw = super::real::device_raw();
    let dev = ID3D12Device::from_raw_borrowed(&dev_raw)?;
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
    let spare_alloc = if present_slot_count() > 1 {
        dev.CreateCommandAllocator::<ID3D12CommandAllocator>(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()
    } else {
        None
    };
    let actual_slots = if spare_alloc.is_some() { 2 } else { 1 };
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).ok()?;
    list.Close().ok()?;
    let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
    let event = CreateEventW(None, false, false, None).ok()?;
    Some(Presenter {
        queue, dev: dev.clone(), sc: None, w: 0, h: 0, fmt: DXGI_FORMAT_UNKNOWN,
        alloc, spare_alloc, ring: PresentRing::new(actual_slots),
        slot_sources: vec![Vec::new(); actual_slots], slot_dumps: (0..actual_slots).map(|_| Vec::new()).collect(),
        list, fence,
        copy_sources: Vec::new(), compositor: None, compile_overlay: None, dumps: Vec::new(), disabled: false, allow_tearing: false, value: 0, event,
        last: Instant::now() - Duration::from_secs(1),
        fps_hud: compile_overlay::FpsHud::configured(),
        last_overlay_refresh: None,
        last_frame_copy: None,
    })
}

fn parse_present_allow_tearing(val: Option<&str>) -> bool {
    let Some(v) = val else { return true; };
    let trimmed = v.trim();
    !(trimmed == "0" || trimmed.eq_ignore_ascii_case("false") || trimmed.eq_ignore_ascii_case("off"))
}

fn present_allow_tearing_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_present_allow_tearing(std::env::var("UCL_PRESENT_ALLOW_TEARING").ok().as_deref())
    })
}

fn swapchain_flags_for(allow_tearing: bool) -> DXGI_SWAP_CHAIN_FLAG {
    if allow_tearing {
        DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
    } else {
        DXGI_SWAP_CHAIN_FLAG(0)
    }
}

fn present_flags_for(allow_tearing: bool) -> DXGI_PRESENT {
    if allow_tearing {
        DXGI_PRESENT_ALLOW_TEARING
    } else {
        DXGI_PRESENT(0)
    }
}

unsafe fn query_factory_allow_tearing(factory: &IDXGIFactory2) -> bool {
    if !present_allow_tearing_enabled() {
        return false;
    }
    let Ok(f5) = factory.cast::<IDXGIFactory5>() else {
        return false;
    };
    let mut supported: u32 = 0;
    f5.CheckFeatureSupport(
        DXGI_FEATURE_PRESENT_ALLOW_TEARING,
        (&mut supported as *mut u32).cast::<c_void>(),
        std::mem::size_of::<u32>() as u32,
    )
    .is_ok()
        && supported != 0
}

pub(super) unsafe fn swapchain_allows_tearing(sc: &IDXGISwapChain3) -> bool {
    sc.GetDesc1()
        .is_ok_and(|d| (d.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0 as u32) != 0)
}

pub(super) unsafe fn present_swapchain(sc: &IDXGISwapChain3, allow_tearing: bool) -> windows::core::Result<()> {
    let hr = sc.Present(0, present_flags_for(allow_tearing));
    if allow_tearing && hr == DXGI_ERROR_INVALID_CALL {
        return sc.Present(0, DXGI_PRESENT(0)).ok();
    }
    hr.ok()
}

unsafe fn ensure_swapchain(p: &mut Presenter, hwnd: HWND, w: u32, h: u32, fmt: DXGI_FORMAT) -> bool {
    if let Some(sc) = p.sc.clone() {
        if p.w == w && p.h == h && p.fmt == fmt {
            return true;
        }
        // Drain every in-flight present before ResizeBuffers so no GPU copy references old buffers.
        if p.value > 0 {
            if let Err(e) = fence::wait(&p.fence, p.value, &p.dev, Some(p.event), 2000) {
                p.disabled = matches!(&e, FenceError::Removed(_));
                crate::xlog_error!("present: drain before resize: {e}");
                return false;
            }
            mark_pipe_drained(p);
        }
        if super::title_textures::own_work(|| sc.ResizeBuffers(SWAP_BUFFERS, w, h, fmt, swapchain_flags_for(p.allow_tearing))).is_ok() {
            p.w = w;
            p.h = h;
            p.fmt = fmt;
            p.last_frame_copy = None;
            clear_last_frame_copy_stats();
            crate::xlog_info!("present: swap chain {w}x{h} {:?} (allow_tearing={})", fmt, p.allow_tearing);
            return true;
        }
        return false;
    }
    let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory2>(DXGI_CREATE_FACTORY_FLAGS(0)) else { return false };
    let qraw = p.queue as *mut c_void;
    let Some(queue) = ID3D12CommandQueue::from_raw_borrowed(&qraw) else { return false };
    let mut allow_tearing = query_factory_allow_tearing(&factory);
    let mut desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: w,
        Height: h,
        Format: fmt,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: SWAP_BUFFERS,
        Scaling: DXGI_SCALING_STRETCH,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
        AlphaMode: DXGI_ALPHA_MODE_IGNORE,
        Flags: swapchain_flags_for(allow_tearing).0 as u32,
        ..Default::default()
    };
    SWAPCHAIN_ACTIVE.store(true, Ordering::Release);
    let created = match super::title_textures::own_work(|| factory.CreateSwapChainForHwnd(queue, hwnd, &desc, None, None)) {
        Ok(sc1) => Ok(sc1),
        Err(first_err) if allow_tearing => {
            desc.Flags = 0;
            allow_tearing = false;
            let retry = super::title_textures::own_work(|| factory.CreateSwapChainForHwnd(queue, hwnd, &desc, None, None));
            if retry.is_ok() {
                crate::xlog_warn!("present: CreateSwapChainForHwnd with ALLOW_TEARING failed ({first_err}); falling back to Flags=0");
            }
            retry
        }
        Err(e) => Err(e),
    };
    match created {
        Ok(sc1) => {
            let _ = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
            p.sc = sc1.cast::<IDXGISwapChain3>().ok();
            if p.sc.is_none() {
                SWAPCHAIN_ACTIVE.store(false, Ordering::Release);
            }
            p.allow_tearing = allow_tearing;
            p.w = w;
            p.h = h;
            p.fmt = fmt;
            crate::xlog_info!("present: swap chain {w}x{h} {:?} (allow_tearing={allow_tearing}) – the game image will appear in the UCL window", fmt);
            crate::xlog_info!("present: swap chain window {:#x}", hwnd.0 as usize);
            p.sc.is_some()
        }
        Err(e) => {
            SWAPCHAIN_ACTIVE.store(false, Ordering::Release);
            crate::xlog_error!("present: CreateSwapChainForHwnd: {e}");
            false
        }
    }
}

fn needs_compositor_for_target(
    planes: &[(ID3D12Resource, D3D12_RESOURCE_DESC, [f32; 4])],
    w: u32,
    h: u32,
) -> bool {
    planes.len() > 1
        || planes.first().is_some_and(|(_, d, uv)| {
            *uv != [0.0, 0.0, 1.0, 1.0] || d.Width as u32 != w || d.Height != h
        })
}

#[cfg(test)]
fn needs_compositor(planes: &[(ID3D12Resource, D3D12_RESOURCE_DESC, [f32; 4])]) -> bool {
    let (w, h) = planes.first().map_or((0, 0), |(_, d, _)| (d.Width as u32, d.Height));
    needs_compositor_for_target(planes, w, h)
}

/// Snapshot `(queue, cloned_resource)` from `CANDIDATE` while holding `CANDIDATE`'s lock so
/// concurrent replacement or `quiesce_queue` cannot release the raw resource before `AddRef`.
unsafe fn clone_fallback_candidate() -> Option<(usize, ID3D12Resource)> {
    let candidate = CANDIDATE.lock().unwrap();
    let (queue, raw_res) = (*candidate)?;
    let raw = raw_res as *mut c_void;
    let res = ID3D12Resource::from_raw_borrowed(&raw)?.clone();
    Some((queue, res))
}

unsafe fn present_now(
    min_interval: Duration,
    frame: Option<(usize, Vec<(usize, Option<[i32; 4]>)>)>,
    token: u64,
) -> PresentOutcome {
    if IN_PRESENT.with(|c| c.replace(true)) {
        return PresentOutcome::Skipped;
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            IN_PRESENT.with(|c| c.set(false));
        }
    }
    let _reset = Reset;
    let is_frame = frame.is_some();
    // Acquire `_queue_pin` and resolve/clone source resources BEFORE acquiring `PRESENT_GATE` or
    // `PRESENTER` so Rust's LIFO drop order ALWAYS drops `guard` (`PRESENTER`) -> `_present_stall`
    // -> `_gate` (`PRESENT_GATE`) -> `_queue_pin` LAST, preventing a same-thread
    // `q_release -> retire_released_queue -> quiesce_queue` self-deadlock on early return or unwind.
    let (queue, _queue_pin, resolved): (usize, ID3D12CommandQueue, Vec<(ID3D12Resource, D3D12_RESOURCE_DESC, [f32; 4])>) =
        if let Some((queue, raw_planes)) = frame {
            let Some(queue_pin) = pin_queue_for_internal_work(queue) else {
                return PresentOutcome::Skipped;
            };
            let resolved: Vec<_> = raw_planes
                .into_iter()
                .filter_map(|(res, rect)| {
                    let desc = backbuffer_like(res)?;
                    let raw = res as *mut c_void;
                    let r = ID3D12Resource::from_raw_borrowed(&raw)?.clone();
                    let uv = source_uv_rect(rect, desc.Width as u32, desc.Height);
                    Some((r, desc, uv))
                })
                .collect();
            (queue, queue_pin, resolved)
        } else {
            if PRESENTX.load(Ordering::Relaxed) {
                return PresentOutcome::Skipped;
            }
            let Some((queue, res)) = clone_fallback_candidate() else {
                return PresentOutcome::Skipped;
            };
            let Some(queue_pin) = pin_queue_for_internal_work(queue) else {
                return PresentOutcome::Skipped;
            };
            let Some(desc) = backbuffer_like(res.as_raw() as usize) else {
                return PresentOutcome::Skipped;
            };
            (queue, queue_pin, vec![(res, desc, [0.0, 0.0, 1.0, 1.0])])
        };
    if resolved.is_empty() {
        return PresentOutcome::Skipped;
    }
    let gate_timer = present_part(is_frame, PresentPart::Gate);
    let _gate = if is_frame {
        let _cost = super::write_watch_stats::deep().then(|| crate::hle::api_cost::time(crate::hle::api_cost::Call::PresentLockWait));
        PRESENT_GATE.acquire()
    } else {
        let Some(gate) = PRESENT_GATE.try_acquire() else {
            return PresentOutcome::Skipped;
        };
        gate
    };
    let _present_stall = PresentStallGuard::enter();
    // Declared BEFORE `guard` (`PRESENTER`) so LIFO drop order on any early return or unwind
    // releases `PRESENTER` first, then drops `present_in_flight` (which locks `deferred_queue::STATE`
    // and flips any late-attached tokens outside `PRESENTER`).
    let mut present_in_flight: Option<super::deferred_queue::PresentInFlightGuard> = None;
    let mut guard = if is_frame {
        let _cost = super::write_watch_stats::deep().then(|| crate::hle::api_cost::time(crate::hle::api_cost::Call::PresentLockWait));
        PRESENTER.lock().unwrap()
    } else {
        if PRESENTX.load(Ordering::Relaxed) {
            return PresentOutcome::Skipped;
        }
        let Ok(guard) = PRESENTER.try_lock() else {
            return PresentOutcome::Skipped;
        };
        guard
    };
    drop(gate_timer);
    // PresentX on another queue than the presenter was made for (the fallback presented once from
    // a queue before the title's first PresentX, issue #103): the swap chain belongs to a queue –
    // a new presenter for the title's present queue, after the old one's copy is done
    if is_frame && guard.as_ref().is_some_and(|p| p.queue != queue) {
        if let Some(old) = guard.as_ref() {
            super::deferred_queue::cancel_queued_presents_and_wait(old.queue);
            let old_list = old.list.as_raw() as usize;
            let was_deferred = super::deferred_queue::is_list_deferred(old_list);
            let waited = fence::wait(&old.fence, old.value, &old.dev, Some(old.event), 1000);
            if super::deferred_queue::is_list_deferred(old_list)
                || (was_deferred && matches!(waited, Err(FenceError::Timeout(_))))
            {
                static DEFER_MOVE_WARN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !DEFER_MOVE_WARN.swap(true, Ordering::Relaxed) {
                    crate::xlog_warn!(
                        "D3D12.X: PresentX queue move deferred while previous presenter copy is still pending on old queue"
                    );
                }
                return PresentOutcome::Skipped;
            }
        }
        crate::xlog_info!("D3D12.X: PresentX from another queue ({queue:#x}) – the UCL window's swap chain moves to it");
        let old_presenter = guard.take();
        drop(guard);
        drop(old_presenter);
        guard = PRESENTER.lock().unwrap();
    }
    if guard.is_none() {
        *guard = new_presenter(queue);
    }
    let (w, h, fmt, hwnd) = {
        let Some(p) = guard.as_mut() else {
            return PresentOutcome::Skipped;
        };
        if p.disabled || p.last.elapsed() < min_interval {
            return PresentOutcome::Skipped;
        }
        let (w, h) = if resolved.len() == 1 {
            (resolved[0].1.Width as u32, resolved[0].1.Height)
        } else {
            let mw = resolved.iter().map(|(_, d, _)| d.Width as u32).max().unwrap_or(0);
            let mh = resolved.iter().map(|(_, d, _)| d.Height).max().unwrap_or(0);
            (mw, mh)
        };
        let Some(fmt) = swap_format(resolved[0].1.Format) else {
            return PresentOutcome::Skipped;
        };
        let Some(hwnd) = ensure_window() else {
            return PresentOutcome::Skipped;
        };
        if p.queue != queue {
            return PresentOutcome::Skipped; // swap chain is bound to the first queue we presented from
        }
        (w, h, fmt, hwnd)
    };
    if super::deferred_queue::enabled() {
        drop(guard);
        let _phase = present_part(is_frame, PresentPart::Deferred);
        let Some(in_flight) = super::deferred_queue::try_begin_present_or_attach_token(queue, token) else {
            // Atomically checked queued `DeferredOp::Present`, active `running_presents`, and
            // immediate `present_in_flight` under a single `STATE` lock and attached `token` so
            // `frame::mark_flipped(token)` runs strictly AFTER that `sc.Present` completes.
            return PresentOutcome::DeferredAttached;
        };
        present_in_flight = Some(in_flight);
        guard = PRESENTER.lock().unwrap();
    }
    // Rotate to the oldest in-flight allocator slot and wait only for its fence (frame N-2),
    // releasing `PRESENTER` across the blocking GPU fence wait while `_gate` keeps the slot exclusive.
    let pending_wait = {
        let Some(p) = guard.as_mut() else {
            return PresentOutcome::Skipped;
        };
        rotate_pipelined_slot(p, is_frame)
    };
    if let Some(wait) = pending_wait {
        drop(guard);
        let waited = {
            let _phase = present_part(is_frame, PresentPart::CopyFence);
            let _cost = super::write_watch_stats::deep().then(|| crate::hle::api_cost::time(crate::hle::api_cost::Call::PresentCopyWait));
            fence::wait(&wait.fence, wait.wait_val, &wait.dev, Some(wait.event), wait.timeout_ms)
        };
        guard = PRESENTER.lock().unwrap();
        let Some(p) = guard.as_mut() else {
            return PresentOutcome::Skipped;
        };
        match waited {
            Ok(()) => {
                p.ring.mark_slot_reusable(wait.slot);
                p.slot_sources[wait.slot].clear();
                p.slot_dumps[wait.slot].clear();
            }
            Err(e) => {
                p.disabled = matches!(&e, FenceError::Removed(_));
                if !matches!(&e, FenceError::Timeout(_)) {
                    crate::xlog_error!("present: previous copy: {e}");
                }
                return PresentOutcome::Skipped;
            }
        }
    }
    let Some(p) = guard.as_mut() else {
        return PresentOutcome::Skipped;
    };
    p.copy_sources.clear();
    p.dumps.clear();
    if !ensure_swapchain(p, hwnd, w, h, fmt) {
        return PresentOutcome::Skipped;
    }
    let Some(sc) = p.sc.clone() else {
        return PresentOutcome::Skipped;
    };
    let Ok(bb) = sc.GetBuffer::<ID3D12Resource>(sc.GetCurrentBackBufferIndex()) else {
        return PresentOutcome::Skipped;
    };
    // (up to its Signal: what is left of a present besides the waits and the swap chain's call)
    let record_timer = present_part(is_frame, PresentPart::Record);
    let recording = super::write_watch_stats::deep().then(|| crate::hle::api_cost::time(crate::hle::api_cost::Call::PresentRecord));
    // `UCL_DUMP_TARGETS`: a busy frame's render targets go with its picture (copied in the
    // state the title left them, as `UCL_TRACE_FRAME`'s; its frame dump is also the
    // `last_frame_dump` of the report)
    let targets = super::targets::take_pending();
    let dumping_targets = targets.is_some();
    let due_base = frame_dump_due() || dumping_targets;
    let probe_luma_base = !due_base && super::targets::want_luma_probe();
    let overlay_enabled = compile_overlay::enabled();
    let overlay_snap = overlay_enabled.then(compile_overlay::poll_snapshot);
    let overlay_visible = overlay_snap.as_ref().is_some_and(|s| s.visible);
    let fps = p.fps_hud.as_mut().and_then(|hud| hud.sample(Instant::now(), presents()).cloned());
    let game_overlay = compile_overlay::game_overlay(overlay_snap.as_ref(), fps.as_ref());
    // FPS alone must not trigger the full-frame copy used for compile repaints.
    if game_overlay.is_some() {
        if p.compositor.is_none() {
            p.compositor = Compositor::new(&p.dev);
        }
        if p.compositor.is_some() && p.compile_overlay.is_none() {
            p.compile_overlay = compile_overlay::CompileOverlay::new(&p.dev);
        }
    }
    let in_bulk = overlay_enabled
        && !overlay_visible
        && super::pso_async::compile_phase() == super::pso_async::COMPILE_PHASE_BULK_COMPILE;
    let title_held = overlay_enabled && !overlay_visible && !in_bulk && super::pso_async::title_held();
    let vram_pressured = super::vram::local_over_budget_active()
        || super::vram::local_pressure_active()
        || super::vram::hard_reclaim_active();
    let snap_idle_for = p.last_frame_copy.as_ref().map(|s| s.last_used.elapsed());
    let snap_action = last_frame_copy_policy(
        overlay_enabled && w > 0 && h > 0,
        overlay_visible,
        in_bulk,
        title_held,
        vram_pressured,
        snap_idle_for,
    );
    let capture_snap_tex: Option<ID3D12Resource> = match snap_action {
        LastFrameCopyAction::Capture => {
            let need_snap = p.last_frame_copy.as_ref().is_none_or(|s| s.w != w || s.h != h || s.fmt != fmt);
            if need_snap {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: w as u64,
                    Height: h,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: fmt,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_NONE,
                    ..Default::default()
                };
                let mut tex: Option<ID3D12Resource> = None;
                let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let ok = super::title_textures::own_work(|| {
                    p.dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut tex)
                });
                p.last_frame_copy = ok.ok().and(tex).map(|tex| {
                    let info = p.dev.GetResourceAllocationInfo(0, &[desc]).SizeInBytes;
                    let bytes = if info != 0 && info != u64::MAX { info } else { 0 };
                    LAST_FRAME_COPY_DEV.store(p.dev.as_raw() as usize, std::sync::atomic::Ordering::Release);
                    LAST_FRAME_COPY_BYTES.store(bytes, std::sync::atomic::Ordering::Release);
                    LastFrameCopy {
                        tex,
                        w,
                        h,
                        fmt,
                        valid: false,
                        last_used: Instant::now(),
                    }
                });
                if p.last_frame_copy.is_none() {
                    clear_last_frame_copy_stats();
                }
            }
            p.last_frame_copy.as_ref().map(|s| s.tex.clone())
        }
        LastFrameCopyAction::SkipKeepWarm => {
            if let Some(s) = p.last_frame_copy.as_mut() {
                s.valid = false;
            }
            None
        }
        LastFrameCopyAction::SkipAndDrop => {
            p.last_frame_copy = None;
            clear_last_frame_copy_stats();
            None
        }
    };
    let dev_for_recovery = p.dev.clone();
    let mut composited = false;
    let mut overlay_drawn = false;
    let mut captured_snap = false;
    let mut disabled_out = p.disabled;
    let has_dump = dumping_targets || due_base || probe_luma_base;
    let mut dump_dropped = false;
    let recovered = reset_record_close_with_recovery(
        p,
        &dev_for_recovery,
        &mut disabled_out,
        has_dump,
        |p| p.alloc.Reset(),
        |p| super::submit_markers::reset_ucl_list(&p.dev, &p.list, &p.alloc, "present"),
        |p| replace_present_list(p),
        |p, allow_dump| {
            let due = allow_dump && due_base;
            let probe_luma = allow_dump && probe_luma_base;
            let dump_targets_now = allow_dump && dumping_targets;
            let mut dumps = Vec::new();
            let mut attempt_composited = false;
            let mut attempt_overlay_drawn = false;
            let mut attempt_captured_snap = false;
            if dump_targets_now {
                if let Some(ref f) = targets {
                    for (tag, res, d) in super::targets::to_dump(PRESENTS.load(Ordering::Relaxed), f) {
                        if let Some((buffer, footprint)) = readback_copy(&p.list, &res, &d) {
                            dumps.push(FrameDump { _source: res, buffer, footprint, format: d.Format, tag });
                        }
                    }
                }
                // and what each depth UAV twin holds (`depth_uav`; it rests in UNORDERED_ACCESS)
                for (tag, twin) in super::depth_uav::twins_to_dump() {
                    let d = twin.GetDesc();
                    p.list.ResourceBarrier(&[transition(&twin, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    let copied = readback_copy(&p.list, &twin, &d);
                    p.list.ResourceBarrier(&[transition(&twin, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                    if let Some((buffer, footprint)) = copied {
                        dumps.push(FrameDump { _source: twin, buffer, footprint, format: d.Format, tag });
                    }
                }
                // and the small 3D textures (`lut3d`), from the state the title's work left them in
                for (tag, tex, d, state) in super::lut3d::to_dump() {
                    let moved = super::lut3d::needs_transition(state);
                    if moved {
                        p.list.ResourceBarrier(&[transition_sub(&tex, 0, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    }
                    let copied = readback_copy(&p.list, &tex, &d);
                    if moved {
                        p.list.ResourceBarrier(&[transition_sub(&tex, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, state)]);
                    }
                    if let Some((buffer, footprint)) = copied {
                        dumps.push(FrameDump { _source: tex, buffer, footprint, format: d.Format, tag });
                    }
                }
            }
            let overlay_draw = game_overlay
                .and_then(|snap| p.compile_overlay.as_mut().map(|ov| ov.prepare(&p.list, snap, p.ring.cur)));
            if needs_compositor_for_target(&resolved, w, h) {
                if p.compositor.is_none() {
                    p.compositor = Compositor::new(&p.dev);
                }
                if let Some(comp) = p.compositor.as_mut() {
                    static LOGGED: AtomicBool = AtomicBool::new(false);
                    if !LOGGED.swap(true, Ordering::Relaxed) {
                        let info: Vec<String> = resolved
                            .iter()
                            .enumerate()
                            .map(|(i, (_, d, uv))| format!("plane {i}: {}x{} {:?} uv {uv:?}", d.Width, d.Height, d.Format))
                            .collect();
                        crate::xlog_info!("present: compositing {} planes into {w}x{h} {:?} ({})", resolved.len(), fmt, info.join(", "));
                    }
                    p.list.ResourceBarrier(&[transition(&bb, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                    if comp.record(&p.dev, &p.list, &bb, w, h, fmt, &resolved, p.ring.cur, None, compositor_plane_barriers()) {
                        let need_bb_copy = due || probe_luma || capture_snap_tex.is_some();
                        if need_bb_copy {
                            p.list.ResourceBarrier(&[transition(&bb, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                            if let Some(snap_tex) = capture_snap_tex.as_ref() {
                                p.list.CopyResource(snap_tex, &bb);
                                attempt_captured_snap = true;
                            }
                            if due || probe_luma {
                                let bb_desc = bb.GetDesc();
                                if let Some((buffer, footprint)) = readback_copy(&p.list, &bb, &bb_desc) {
                                    let tag = if due { "frame" } else { "luma_probe" };
                                    dumps.push(FrameDump { _source: bb.clone(), buffer, footprint, format: bb_desc.Format, tag: tag.into() });
                                }
                            }
                            if let Some(ov) = overlay_draw.as_ref() {
                                p.list.ResourceBarrier(&[transition(&bb, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                                attempt_overlay_drawn = comp.record_overlay_only(&p.dev, &p.list, &bb, w, h, fmt, None, ov, p.ring.cur);
                                p.list.ResourceBarrier(&[transition(&bb, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT)]);
                            } else {
                                p.list.ResourceBarrier(&[transition(&bb, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT)]);
                            }
                        } else if let Some(ov) = overlay_draw.as_ref() {
                            attempt_overlay_drawn = comp.record_overlay_only(&p.dev, &p.list, &bb, w, h, fmt, None, ov, p.ring.cur);
                            p.list.ResourceBarrier(&[transition(&bb, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT)]);
                        } else {
                            p.list.ResourceBarrier(&[transition(&bb, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT)]);
                        }
                        attempt_composited = true;
                    } else {
                        static RECORD_FAIL_WARNS: AtomicU64 = AtomicU64::new(0);
                        let n = RECORD_FAIL_WARNS.fetch_add(1, Ordering::Relaxed) + 1;
                        if n <= 4 || (n <= 256 && n.is_power_of_two()) {
                            let info: Vec<String> = resolved
                                .iter()
                                .enumerate()
                                .map(|(i, (_, d, uv))| {
                                    format!(
                                        "plane {i}: {}x{} fmt {:?} flags {:#x} samples {} dim {:?} uv {uv:?}",
                                        d.Width, d.Height, d.Format, d.Flags.0, d.SampleDesc.Count, d.Dimension
                                    )
                                })
                                .collect();
                            crate::xlog_warn!(
                                "present: compositor record failed (#{n}) – falling back to plane 0 ({} plane(s), target {w}x{h} {:?}; {})",
                                resolved.len(),
                                fmt,
                                info.join(", ")
                            );
                        }
                        p.list.ResourceBarrier(&[transition(&bb, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT)]);
                    }
                } else {
                    static WARNED: AtomicBool = AtomicBool::new(false);
                    if !WARNED.swap(true, Ordering::Relaxed) {
                        crate::xlog_warn!("present: compositor unavailable – falling back to plane 0");
                    }
                }
            }
            if !attempt_composited {
                let (src, desc, _) = &resolved[0];
                let b1 = [transition(&bb, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST)];
                p.list.ResourceBarrier(&b1);
                if desc.Width as u32 == p.w && desc.Height == p.h {
                    super::vram::check_pc_resource_not_placeholder("present::CopyResource", 0, "src", src.as_raw() as usize);
                    p.list.CopyResource(&bb, src);
                } else if desc.Width > 0 && desc.Height > 0 && p.w > 0 && p.h > 0 {
                    let cw = (desc.Width as u32).min(p.w);
                    let ch = desc.Height.min(p.h);
                    let dst = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: ManuallyDrop::new(Some(bb.clone())),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                    };
                    let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: ManuallyDrop::new(Some(src.clone())),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                    };
                    let box_ = D3D12_BOX { left: 0, top: 0, front: 0, right: cw, bottom: ch, back: 1 };
                    super::vram::check_pc_resource_not_placeholder("present::CopyTextureRegion", 0, "src", src.as_raw() as usize);
                    p.list.CopyTextureRegion(&dst, 0, 0, 0, &src_loc, Some(&box_));
                    let _ = ManuallyDrop::into_inner(dst.pResource);
                    let _ = ManuallyDrop::into_inner(src_loc.pResource);
                }
                if let Some(snap_tex) = capture_snap_tex.as_ref() {
                    if desc.Width as u32 == p.w && desc.Height == p.h {
                        super::vram::check_pc_resource_not_placeholder("present::snap::CopyResource", 0, "src", src.as_raw() as usize);
                        p.list.CopyResource(snap_tex, src);
                        attempt_captured_snap = true;
                    } else if desc.Width > 0 && desc.Height > 0 && p.w > 0 && p.h > 0 {
                        let cw = (desc.Width as u32).min(p.w);
                        let ch = desc.Height.min(p.h);
                        let dst = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: ManuallyDrop::new(Some(snap_tex.clone())),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                        };
                        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: ManuallyDrop::new(Some(src.clone())),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                        };
                        let box_ = D3D12_BOX { left: 0, top: 0, front: 0, right: cw, bottom: ch, back: 1 };
                        super::vram::check_pc_resource_not_placeholder("present::snap::CopyTextureRegion", 0, "src", src.as_raw() as usize);
                        p.list.CopyTextureRegion(&dst, 0, 0, 0, &src_loc, Some(&box_));
                        let _ = ManuallyDrop::into_inner(dst.pResource);
                        let _ = ManuallyDrop::into_inner(src_loc.pResource);
                        attempt_captured_snap = true;
                    }
                }
                if due || probe_luma {
                    if let Some((buffer, footprint)) = readback_copy(&p.list, src, desc) {
                        let tag = if due { "frame" } else { "luma_probe" };
                        dumps.push(FrameDump { _source: src.clone(), buffer, footprint, format: desc.Format, tag: tag.into() });
                    }
                }
                if let (Some(ov), Some(comp)) = (overlay_draw.as_ref(), p.compositor.as_mut()) {
                    p.list.ResourceBarrier(&[transition(&bb, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                    attempt_overlay_drawn = comp.record_overlay_only(&p.dev, &p.list, &bb, w, h, fmt, None, ov, p.ring.cur);
                    p.list.ResourceBarrier(&[transition(&bb, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT)]);
                } else {
                    let b2 = [transition(&bb, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT)];
                    p.list.ResourceBarrier(&b2);
                }
            }
            drop(overlay_draw);
            // with `UCL_TRACE_FRAME`: also the render target the title binds most (its scene / UI)
            // (and the targets the watched one's contents went on to: rt_<n>_<k>)
            if due && trace_frame() {
                let busiest = busiest_rt();
                let followed = FOLLOWED.lock().unwrap();
                // (a followed target is an address too: taken only while an RTV still holds it)
                let rt_targets = busiest
                    .into_iter()
                    .chain(followed.iter().filter_map(|&r| view_resource(r)))
                    .filter_map(|res| {
                        let d = res.GetDesc();
                        if d.SampleDesc.Count > 1 {
                            return None;
                        }
                        let (buffer, footprint) = readback_copy(&p.list, &res, &d)?;
                        Some((res, buffer, footprint, d.Format))
                    });
                for (k, (res, buffer, footprint, format)) in rt_targets.enumerate() {
                    let tag = if k == 0 { "rt".into() } else { format!("rt{k}") };
                    dumps.push(FrameDump { _source: res, buffer, footprint, format, tag });
                }
            }
            let carried_dump = allow_dump && (dump_targets_now || due || probe_luma || !dumps.is_empty());
            composited = attempt_composited;
            overlay_drawn = attempt_overlay_drawn;
            captured_snap = attempt_captured_snap;
            let op = if composited || overlay_drawn { super::submit_markers::OpKind::Draw } else { super::submit_markers::OpKind::Copy };
            let close_res = super::submit_markers::close_ucl_list(&p.list, op);
            (carried_dump, dumps, close_res)
        },
        || {
            dump_dropped = true;
            if dumping_targets {
                super::targets::submitted();
            }
        },
    );
    p.disabled = disabled_out;
    let Some((dumps, _carried_dump)) = recovered else {
        return PresentOutcome::Skipped;
    };
    let qraw = queue as *mut c_void;
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&qraw) else {
        return PresentOutcome::Skipped;
    };
    let Ok(cl) = p.list.cast::<ID3D12CommandList>() else {
        return PresentOutcome::Skipped;
    };
    p.copy_sources = resolved.into_iter().map(|(r, _, _)| r).collect();
    if let Some(snap_tex) = capture_snap_tex.filter(|_| captured_snap) {
        // Keep `snap_tex` pinned on this ring slot until GPU completion so dropping
        // `p.last_frame_copy` on a later idle frame can never free an in-flight GPU target.
        p.copy_sources.push(snap_tex);
    }
    p.dumps = dumps;
    p.value += 1;
    drop(record_timer);
    let queue_timer = present_part(is_frame, PresentPart::Queue);
    let mut deferred_present = false;
    let signal_res = if let Some(in_flight) = present_in_flight.as_mut() {
        // Keep Execute + Signal + conditional Present deferral atomic in the queue's turn so
        // Present never overtakes a deferred back-buffer copy, while still running native
        // sc.Present outside the queue lease when the queue is not held.
        super::queue_submit::with(queue, || {
            super::real::native_queue_execute(q, &cl);
            let res = super::real::native_queue_signal(q, &p.fence, p.value);
            if res.is_ok() {
                deferred_present = in_flight.enqueue_deferred_present_if_held(q, &sc, token);
            }
            res
        })
    } else {
        super::real::native_queue_execute(q, &cl);
        super::real::native_queue_signal(q, &p.fence, p.value)
    };
    if let Err(e) = signal_res {
        // The copy is already submitted. Without its signal, keep its resources and allocator.
        p.disabled = true;
        let e = fence::api_error(&p.dev, "Signal", e);
        crate::xlog_error!("present: submit copy: {e}");
        return PresentOutcome::Skipped;
    }
    drop(queue_timer);
    if captured_snap {
        if let Some(s) = p.last_frame_copy.as_mut() {
            s.valid = true;
            s.last_used = Instant::now();
        }
    }
    if let Some(ov) = p.compile_overlay.as_mut() {
        ov.commit_upload();
    }
    drop(recording);
    if dumping_targets && !dump_dropped {
        super::targets::submitted();
    }
    let dev = p.dev.clone();
    let allow_tearing = p.allow_tearing;
    let dump_wait = (!p.dumps.is_empty()).then(|| (p.fence.clone(), p.value, p.event));
    // Capture the signaled `(fence, value)` BEFORE releasing `PRESENTER` so `Presented` always
    // carries the exact fence submitted for this frame (never attaching an unsignalled fence on
    // `Skipped` or re-reading `p.value` after re-locking).
    let outcome = if deferred_present {
        PresentOutcome::Deferred
    } else {
        PresentOutcome::Presented { fence: p.fence.clone(), value: p.value }
    };
    // Release `PRESENTER` before invoking DXGI `sc.Present(0, 0)` while `_gate` remains held so
    // unrelated queue retirements (`quiesce_queue`) never block on DXGI/WDDM stalls while
    // `ResizeBuffers`, concurrent `Present`, and `Presenter::drop` remain strictly serialized.
    drop(guard);

    let presented = if deferred_present {
        Ok(())
    } else {
        let _phase = present_part(is_frame, PresentPart::Swap);
        let _stall = crate::stall::span(crate::stall::StallKind::Present);
        let _cost = super::write_watch_stats::deep().then(|| crate::hle::api_cost::time(crate::hle::api_cost::Call::PresentSwap));
        let _in_driver = super::gpu_watchdog::in_driver(super::gpu_watchdog::Call::Present);
        // Run DXGI `Present` under `own_work` so internal `queue->ExecuteCommandLists` calls made
        // by `dxgi.dll` take the native fast-path instead of re-entering the title submission
        // pipeline (`present_reentry` / dirty-page refresh / resubmit waits).
        super::title_textures::own_work(|| present_swapchain(&sc, allow_tearing))
    };
    // Immediate `sc.Present` has returned (or was handed off to `DeferredOp::Present`, making this
    // drop a no-op): drop `present_in_flight` now so any late-attached tokens flip immediately
    // after `sc.Present` without waiting on `dump_wait` or BMP I/O.
    drop(present_in_flight.take());
    if let Err(e) = presented {
        let e = fence::api_error(&dev, "Present", e);
        let removed = matches!(&e, FenceError::Removed(_));
        if removed {
            if let Some(p) = PRESENTER.lock().unwrap().as_mut() {
                p.disabled = true;
            }
        }
        crate::xlog_error!("present: {e}");
        return PresentOutcome::Skipped;
    }
    let presented_at = Instant::now();
    let ready_dumps = if let Some((fence, value, event)) = dump_wait {
        let copied = {
            let _phase = present_part(is_frame, PresentPart::DumpFence);
            let _cost = super::write_watch_stats::deep().then(|| crate::hle::api_cost::time(crate::hle::api_cost::Call::PresentDumpWait));
            fence::wait(&fence, value, &dev, Some(event), 2000)
        };
        let mut guard = PRESENTER.lock().unwrap();
        let Some(p) = guard.as_mut() else {
            return outcome;
        };
        p.last = presented_at;
        match copied {
            Ok(()) => {
                let drained: Vec<FrameDump> = p.dumps.drain(..).collect();
                mark_pipe_drained(p);
                p.copy_sources.clear();
                Some(drained)
            }
            Err(e) => {
                p.disabled = matches!(&e, FenceError::Removed(_));
                // (a copy queued behind the title's work is no stopped GPU: not the fence's
                // text, which a watchdog reads as one; its buffers stay on the ring slot)
                if let FenceError::Timeout(ms) = e {
                    crate::xlog_warn!("present: frame dump copy: not finished after {ms} ms – this dump is skipped");
                } else {
                    crate::xlog_error!("present: frame dump copy: {e}");
                }
                if p.disabled {
                    return outcome;
                }
                None
            }
        }
    } else {
        if let Some(p) = PRESENTER.lock().unwrap().as_mut() {
            p.last = presented_at;
        }
        None
    };
    if let Some(dumps) = ready_dumps {
        let _phase = present_part(is_frame, PresentPart::DumpCpu);
        for dump in dumps {
            if dump.tag == "luma_probe" {
                super::targets::evaluate_luma_probe(&dump.buffer, &dump.footprint, dump.format, texel_rgb);
                continue;
            }
            if dump.tag.starts_with("twin") {
                super::depth_uav::log_values(&dump.buffer, &dump.footprint, &dump.tag);
                continue;
            }
            if dump.tag.starts_with("lut") {
                super::lut3d::log_values(&dump.buffer, &dump.footprint, &dump.tag);
                continue;
            }
            if dump.tag.starts_with("target") {
                super::targets::log_census(&dump.buffer, &dump.footprint, &dump.tag);
            }
            write_frame(&dump.buffer, &dump.footprint, dump.format, &dump.tag);
        }
    }
    let n = PRESENTS.fetch_add(1, Ordering::Relaxed);
    crate::stall_watch::note_frame(crate::stall_watch::Api::D3D12, n + 1);
    compile_overlay::note_present(n + 1);
    if (n + 1) % 300 == 0 {
        super::va_checks::summary("present");
    }
    if super::pso_manifest::present_milestone(n + 1) {
        super::pso_manifest::note(super::pso_manifest::Event::Present { n: n + 1 });
    }
    bench_frame();
    if n == 0 {
        crate::hle::gameinput::note_first_game_frame();
        crate::xlog_info!("present: first game frame shown ({w}x{h})");
    }
    outcome
}

/// Non-blocking repaint driven by `COMPILE_TIMER` during genuine 0-FPS bulk-compile or long
/// title-held stalls: re-presents the last rendered title frame with the updated compile pill on
/// top (never wiping a visible game world to a blank solid color, and never firing during normal
/// slow gameplay where `present_now` already composites the compact pill onto each frame).
unsafe fn present_overlay_refresh() {
    if !enabled() || !compile_overlay::enabled() || preparation::active() {
        return;
    }
    let in_bulk = super::pso_async::compile_phase() == super::pso_async::COMPILE_PHASE_BULK_COMPILE;
    let held = super::pso_async::title_held();
    let min_stall = if in_bulk {
        Duration::from_millis(1200)
    } else if held {
        Duration::from_secs(2)
    } else {
        return;
    };
    if IN_PRESENT.with(|c| c.replace(true)) {
        return;
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            IN_PRESENT.with(|c| c.set(false));
        }
    }
    let _reset = Reset;

    let snap = compile_overlay::poll_snapshot();
    if !snap.visible || !snap.stalled {
        return;
    }
    // Peek `queue` under a short `PRESENTER.try_lock()` BEFORE pinning `_queue_pin` and acquiring
    // `PRESENT_GATE`, so Rust's LIFO drop order is strictly `guard` (`PRESENTER`) ->
    // `_present_stall` -> `_gate` (`PRESENT_GATE`) -> `_queue_pin` LAST (preventing a same-thread
    // `q_release -> retire_released_queue -> quiesce_queue` self-deadlock on early return or unwind).
    let queue = {
        let Ok(guard) = PRESENTER.try_lock() else { return };
        let Some(p) = guard.as_ref() else { return };
        if p.disabled || p.w == 0 || p.h == 0 || p.last.elapsed() < min_stall {
            return;
        }
        if p.last_overlay_refresh.is_some_and(|t| t.elapsed() < Duration::from_millis(400)) {
            return;
        }
        let has_snapshot = p.last_frame_copy.as_ref().is_some_and(|s| s.valid && s.w == p.w && s.h == p.h && s.fmt == p.fmt);
        if !has_snapshot && PRESENTS.load(Ordering::Relaxed) > 0 {
            return;
        }
        p.queue
    };
    let Some(_queue_pin) = pin_queue_for_internal_work(queue) else { return };
    let Some(_gate) = PRESENT_GATE.try_acquire() else { return };
    let _present_stall = PresentStallGuard::enter();
    // Non-blocking deferred-queue check strictly OUTSIDE `PRESENTER`: never block `ucl-window`'s
    // `WM_TIMER` on `DONE_CV` while `ucl-defer-flush` may be executing DXGI `Present` on `hwnd`.
    if !super::deferred_queue::try_begin_present_nonblocking(queue) {
        return;
    }
    let Ok(mut guard) = PRESENTER.try_lock() else { return };
    let Some(p) = guard.as_mut() else { return };
    if p.queue != queue || p.disabled || p.w == 0 || p.h == 0 || p.last.elapsed() < min_stall {
        return;
    }
    if p.last_overlay_refresh.is_some_and(|t| t.elapsed() < Duration::from_millis(400)) {
        return;
    }
    let has_snapshot = p.last_frame_copy.as_ref().is_some_and(|s| s.valid && s.w == p.w && s.h == p.h && s.fmt == p.fmt);
    if !has_snapshot && PRESENTS.load(Ordering::Relaxed) > 0 {
        // Never overwrite an already-displayed title frame with a blank solid clear.
        return;
    }
    let Some(sc) = p.sc.clone() else { return };
    if !prepare_pipelined_slot_nonblocking(p) {
        return;
    }
    p.copy_sources.clear();
    p.dumps.clear();
    if p.compositor.is_none() {
        p.compositor = Compositor::new(&p.dev);
    }
    if p.compositor.is_some() && p.compile_overlay.is_none() {
        p.compile_overlay = compile_overlay::CompileOverlay::new(&p.dev);
    }
    if p.compositor.is_none() || p.compile_overlay.is_none() {
        return;
    }
    let Ok(bb) = sc.GetBuffer::<ID3D12Resource>(sc.GetCurrentBackBufferIndex()) else { return };
    let mut reset_ok = false;
    for reset_try in 0..2 {
        let step_err = match p.alloc.Reset() {
            Ok(()) => match super::submit_markers::reset_ucl_list(&p.dev, &p.list, &p.alloc, "present") {
                Ok(()) => {
                    reset_ok = true;
                    break;
                }
                Err(e) => ("list.Reset", e),
            },
            Err(e) => ("alloc.Reset", e),
        };
        let (call_name, e) = step_err;
        crate::xlog_error!(
            "present: overlay refresh {call_name} failed (hr={:#010x}, reset_try={reset_try}): {e}",
            e.code().0 as u32
        );
        if let Err(re) = replace_present_list(p) {
            crate::xlog_error!(
                "present: overlay refresh replace_present_list failed (hr={:#010x}): {re}",
                re.code().0 as u32
            );
            if present_device_removed(&p.dev, &re) {
                p.disabled = true;
            }
            return;
        }
        if reset_try == 1 {
            if present_device_removed(&p.dev, &e) {
                p.disabled = true;
            }
            return;
        }
    }
    if !reset_ok {
        return;
    }
    let used_snap = p
        .last_frame_copy
        .as_ref()
        .filter(|s| s.valid && s.w == p.w && s.h == p.h && s.fmt == p.fmt)
        .map(|s| s.tex.clone());
    let drew = {
        let Some(ov_state) = p.compile_overlay.as_mut() else { return };
        let Some(comp) = p.compositor.as_mut() else { return };
        let ov = ov_state.prepare(&p.list, &snap, p.ring.cur);
        if let Some(bg_tex) = used_snap.as_ref() {
            p.list.ResourceBarrier(&[
                transition(bg_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&bb, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            super::vram::check_pc_resource_not_placeholder("present::compile_overlay", 0, "src", bg_tex.as_raw() as usize);
            p.list.CopyResource(&bb, bg_tex);
            p.list.ResourceBarrier(&[
                transition(bg_tex, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(&bb, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET),
            ]);
            let ok = comp.record_overlay_only(&p.dev, &p.list, &bb, p.w, p.h, p.fmt, None, &ov, p.ring.cur);
            p.list.ResourceBarrier(&[transition(&bb, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT)]);
            ok
        } else {
            p.list.ResourceBarrier(&[transition(&bb, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
            let clear_bg = [0.055f32, 0.071, 0.102, 1.0];
            let ok = comp.record_overlay_only(&p.dev, &p.list, &bb, p.w, p.h, p.fmt, Some(clear_bg), &ov, p.ring.cur);
            p.list.ResourceBarrier(&[transition(&bb, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT)]);
            ok
        }
    };
    if !drew {
        crate::xlog_warn!("present: overlay refresh draw aborted – replacing command list");
        if let Err(re) = replace_present_list(p) {
            crate::xlog_error!(
                "present: overlay refresh replace_present_list failed (hr={:#010x}): {re}",
                re.code().0 as u32
            );
            if present_device_removed(&p.dev, &re) {
                p.disabled = true;
            }
        }
        return;
    }
    if let Err(e) = super::submit_markers::close_ucl_list(&p.list, super::submit_markers::OpKind::Draw) {
        crate::xlog_error!(
            "present: overlay refresh list.Close failed (hr={:#010x}): {e}",
            e.code().0 as u32
        );
        if let Err(re) = replace_present_list(p) {
            crate::xlog_error!(
                "present: overlay refresh replace_present_list after Close failure failed (hr={:#010x}): {re}",
                re.code().0 as u32
            );
            if present_device_removed(&p.dev, &re) {
                p.disabled = true;
            }
        } else if present_device_removed(&p.dev, &e) {
            p.disabled = true;
        }
        return;
    }
    if let Some(bg_tex) = used_snap {
        p.copy_sources.push(bg_tex);
    }
    let qraw = queue as *mut c_void;
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&qraw) else { return };
    let Ok(cl) = p.list.cast::<ID3D12CommandList>() else { return };
    let next_value = p.value + 1;
    let submitted = super::queue_submit::try_with(queue, || {
        if super::deferred_queue::enabled() && super::deferred_queue::is_queue_held(queue) {
            return None;
        }
        super::real::native_queue_execute(q, &cl);
        Some(super::real::native_queue_signal(q, &p.fence, next_value))
    });
    let Some(Some(signal_res)) = submitted else { return };
    p.value = next_value;
    if let Err(e) = signal_res {
        p.disabled = true;
        let e = fence::api_error(&p.dev, "Signal", e);
        crate::xlog_error!("present: overlay refresh submit: {e}");
        return;
    }
    if let Some(s) = p.last_frame_copy.as_mut() {
        s.last_used = Instant::now();
    }
    if let Some(ov) = p.compile_overlay.as_mut() {
        ov.commit_upload();
    }
    let dev = p.dev.clone();
    let allow_tearing = p.allow_tearing;
    drop(guard);
    if let Err(e) = super::title_textures::own_work(|| present_swapchain(&sc, allow_tearing)) {
        let e = fence::api_error(&dev, "Present", e);
        if matches!(&e, FenceError::Removed(_)) {
            if let Some(p) = PRESENTER.lock().unwrap().as_mut() {
                p.disabled = true;
            }
        }
        crate::xlog_error!("present: overlay refresh: {e}");
        return;
    }
    if let Some(p) = PRESENTER.lock().unwrap().as_mut() {
        p.last_overlay_refresh = Some(Instant::now());
    }
}

/// `UCL_FRAME_DUMP=1`: every 120th shown frame is written to the logs folder (`UCL_FRAME_DUMP=n`,
/// n > 1: every n-th; a title loading at a few frames a second shows few)
/// (`frame_<n>.bmp`, a quarter of each side; `UCL_FRAME_DUMP_FULL=1`: full size) – what the title presented, before the window.
fn parse_frame_dump_every(val: Option<&str>) -> u64 {
    let Some(v) = val else { return 0; };
    let trimmed = v.trim();
    if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("false") || trimmed.eq_ignore_ascii_case("off") {
        return 0;
    }
    trimmed.parse::<u64>().ok().filter(|&n| n > 1).unwrap_or(120)
}

/// Whether `UCL_FRAME_DUMP` was explicitly disabled (`0`, `false`, or `off`).
fn is_frame_dump_explicitly_off(val: Option<&str>) -> bool {
    let Some(v) = val else { return false; };
    let trimmed = v.trim();
    trimmed == "0" || trimmed.eq_ignore_ascii_case("false") || trimmed.eq_ignore_ascii_case("off")
}

/// Optional wall-clock interval for `UCL_FRAME_DUMP_SECS` (positive finite float/integer seconds;
/// disabled by default so existing `UCL_FRAME_DUMP=N` behavior stays unchanged when unset).
fn parse_frame_dump_secs(val: Option<&str>) -> Option<Duration> {
    let trimmed = val?.trim();
    if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("false") || trimmed.eq_ignore_ascii_case("off") {
        return None;
    }
    let secs = trimmed.parse::<f64>().ok()?;
    if !secs.is_finite() || secs <= 0.0 {
        return None;
    }
    Duration::try_from_secs_f64(secs).ok().filter(|d| !d.is_zero())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameDumpPolicy {
    Off,
    EveryFrames(u64),
    Interval(Duration),
}

fn resolve_frame_dump_policy(frame_dump: Option<&str>, frame_dump_secs: Option<&str>) -> FrameDumpPolicy {
    if is_frame_dump_explicitly_off(frame_dump) {
        return FrameDumpPolicy::Off;
    }
    if let Some(interval) = parse_frame_dump_secs(frame_dump_secs) {
        return FrameDumpPolicy::Interval(interval);
    }
    let every = parse_frame_dump_every(frame_dump);
    if every > 0 {
        FrameDumpPolicy::EveryFrames(every)
    } else {
        FrameDumpPolicy::Off
    }
}

/// Maximum initial delay before the first wall-clock dump under `UCL_FRAME_DUMP_SECS`: waits
/// `min(interval, 5 s)` from the first presented frame so fast menus do not trigger a burst of
/// early dumps while still producing an initial sample within 5 s of steady presentation.
const FRAME_DUMP_FIRST_DELAY_CAP: Duration = Duration::from_secs(5);

struct FrameDumpClock {
    first_present: Option<Instant>,
    last_dump: Option<Instant>,
}

impl FrameDumpClock {
    const fn new() -> Self {
        Self { first_present: None, last_dump: None }
    }
}

fn frame_dump_due_at(
    policy: FrameDumpPolicy,
    presented: u64,
    now: Instant,
    clock: &mut FrameDumpClock,
) -> bool {
    match policy {
        FrameDumpPolicy::Off => false,
        FrameDumpPolicy::EveryFrames(every) => every > 0 && presented % every == 20.min(every - 1),
        FrameDumpPolicy::Interval(interval) => {
            let started = *clock.first_present.get_or_insert(now);
            let due = match clock.last_dump {
                None => now.saturating_duration_since(started) >= interval.min(FRAME_DUMP_FIRST_DELAY_CAP),
                Some(prev) => now.saturating_duration_since(prev) >= interval,
            };
            if due {
                clock.last_dump = Some(now);
            }
            due
        }
    }
}

fn frame_dump_due() -> bool {
    static POLICY: OnceLock<FrameDumpPolicy> = OnceLock::new();
    static CLOCK: Mutex<FrameDumpClock> = Mutex::new(FrameDumpClock::new());
    let policy = *POLICY.get_or_init(|| {
        let resolved = resolve_frame_dump_policy(
            std::env::var("UCL_FRAME_DUMP").ok().as_deref(),
            std::env::var("UCL_FRAME_DUMP_SECS").ok().as_deref(),
        );
        if let FrameDumpPolicy::Interval(interval) = resolved {
            crate::xlog_info!(
                "present: UCL_FRAME_DUMP_SECS={:.3}s active (time-based backbuffer dumps)",
                interval.as_secs_f64()
            );
        }
        resolved
    });
    match policy {
        FrameDumpPolicy::Off => false,
        FrameDumpPolicy::EveryFrames(every) => {
            every > 0 && PRESENTS.load(Ordering::Relaxed) % every == 20.min(every - 1)
        }
        FrameDumpPolicy::Interval(_) => {
            let mut clock = CLOCK.lock().unwrap_or_else(|e| e.into_inner());
            frame_dump_due_at(policy, PRESENTS.load(Ordering::Relaxed), Instant::now(), &mut clock)
        }
    }
}

/// Frames shown so far.
pub fn presents() -> u64 {
    PRESENTS.load(Ordering::Relaxed)
}

/// Frame counter across both swapchain `Present` and `PresentX` boundaries.
pub(super) fn frames() -> u64 {
    PRESENTS.load(Ordering::Relaxed).max(BOUNDARIES.load(Ordering::Relaxed))
}

/// Content sampled by an existing `UCL_FRAME_DUMP` readback, not proof of gameplay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FrameDumpSample {
    /// Zero-based presentation index, as in `frame_<n>.bmp`.
    pub frame: u64,
    pub width: u32,
    pub height: u32,
    pub format: i32,
    /// One texel every `sample_step` pixels in each direction (normally 4).
    pub sample_step: u32,
    pub sampled_pixels: u64,
    /// Samples whose decoded 8-bit R+G+B exceeds 30; None for an undecoded format.
    pub non_dark_samples: Option<u64>,
}

pub fn last_frame_dump() -> Option<FrameDumpSample> {
    LAST_FRAME_DUMP.lock().ok().and_then(|s| *s)
}

/// a copy of subresource 0 of `src` into a new readback buffer, recorded on `list`
unsafe fn readback_copy(list: &ID3D12GraphicsCommandList, src: &ID3D12Resource, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    let dev: ID3D12Device = {
        let mut d: Option<ID3D12Device> = None;
        src.GetDevice(&mut d).ok()?;
        d?
    };
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0u64;
    dev.GetCopyableFootprints(desc, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total));
    let mut rb: Option<ID3D12Resource> = None;
    super::title_textures::own_work(|| {
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: total,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut rb,
        )
    })
    .ok()?;
    let rb = rb?;
    let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
    let s = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(src), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
    super::vram::check_pc_resource_not_placeholder("present::readback_copy", 0, "src", src.as_raw() as usize);
    list.CopyTextureRegion(&dst, 0, 0, 0, &s, None);
    Some((rb, fp))
}

/// texel → 8-bit RGB for the formats titles present in (None: not decoded)
fn rgb(format: DXGI_FORMAT, t: u32) -> Option<[u8; 3]> {
    Some(match format {
        DXGI_FORMAT_R10G10B10A2_UNORM => [(t >> 2 & 0xFF) as u8, (t >> 12 & 0xFF) as u8, (t >> 22 & 0xFF) as u8],
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => [t as u8, (t >> 8) as u8, (t >> 16) as u8],
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => [(t >> 16) as u8, (t >> 8) as u8, t as u8],
        // HDR: tone-mapped for viewing
        DXGI_FORMAT_R11G11B10_FLOAT => {
            let tm = |v: f32| ((v / (1.0 + v)).sqrt() * 255.0) as u8;
            [tm(small_float(t & 0x7FF, 6)), tm(small_float(t >> 11 & 0x7FF, 6)), tm(small_float(t >> 22, 5))]
        }
        _ => return None,
    })
}

/// A texel of `format` (its bytes: `targets::texel_bytes` of them) as a colour to look at, for
/// the formats `rgb` does not take: a frame's HDR and data targets (`UCL_DUMP_TARGETS`). A
/// float channel is tone-mapped as the HDR formats are, its sign dropped (a normal, a motion
/// vector); an integer target shows its low bytes. A flat picture over a scene that was drawn
/// could not be followed through these: they were written black, "format not decoded".
fn texel_rgb(format: DXGI_FORMAT, t: &[u8]) -> Option<[u8; 3]> {
    let u16_at = |i: usize| u16::from_le_bytes([t[i], t[i + 1]]);
    let u32_at = |i: usize| u32::from_le_bytes([t[i], t[i + 1], t[i + 2], t[i + 3]]);
    // (NaN and infinities: white, so that they show)
    let tm = |v: f32| if v.is_finite() { ((v.abs() / (1.0 + v.abs())).sqrt() * 255.0) as u8 } else { 255 };
    let half = |i: usize| half_float(u16_at(i));
    let float = |i: usize| f32::from_bits(u32_at(i));
    if t.len() < super::targets::texel_bytes(format) {
        return None;
    }
    Some(match format {
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => [tm(half(0)), tm(half(2)), tm(half(4))],
        DXGI_FORMAT_R16G16B16A16_UNORM => [t[1], t[3], t[5]],
        DXGI_FORMAT_R32G32B32A32_FLOAT | DXGI_FORMAT_R32G32B32A32_TYPELESS => [tm(float(0)), tm(float(4)), tm(float(8))],
        DXGI_FORMAT_R16G16_FLOAT | DXGI_FORMAT_R16G16_TYPELESS => [tm(half(0)), tm(half(2)), 0],
        DXGI_FORMAT_R16G16_UNORM => [t[1], t[3], 0],
        DXGI_FORMAT_R32G32_FLOAT => [tm(float(0)), tm(float(4)), 0],
        DXGI_FORMAT_R32G32_UINT => [t[0], t[4], t[1]],
        DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS => [tm(float(0)); 3],
        DXGI_FORMAT_R32_UINT => [t[0], t[1], t[2]],
        DXGI_FORMAT_R16_FLOAT | DXGI_FORMAT_R16_TYPELESS => [tm(half(0)); 3],
        DXGI_FORMAT_R16_UNORM | DXGI_FORMAT_D16_UNORM => [t[1]; 3],
        DXGI_FORMAT_R16_UINT => [t[0], t[1], 0],
        DXGI_FORMAT_R8G8_UNORM | DXGI_FORMAT_R8G8_TYPELESS => [t[0], t[1], 0],
        DXGI_FORMAT_R8_UNORM | DXGI_FORMAT_A8_UNORM | DXGI_FORMAT_R8_TYPELESS => [t[0]; 3],
        DXGI_FORMAT_R8_UINT => [t[0].wrapping_mul(37), t[0].wrapping_mul(91), t[0].wrapping_mul(151)],
        DXGI_FORMAT_R8G8B8A8_TYPELESS => [t[0], t[1], t[2]],
        DXGI_FORMAT_B8G8R8A8_TYPELESS => [t[2], t[1], t[0]],
        DXGI_FORMAT_R10G10B10A2_TYPELESS => return rgb(DXGI_FORMAT_R10G10B10A2_UNORM, u32_at(0)),
        _ if t.len() >= 4 => return rgb(format, u32_at(0)),
        _ => return None,
    })
}

/// An IEEE half float.
pub(super) fn half_float(h: u16) -> f32 {
    let (sign, e, m) = (if h >> 15 != 0 { -1.0f32 } else { 1.0 }, (h >> 10 & 31) as i32, (h & 0x3FF) as f32 / 1024.0);
    sign * match e {
        0 => m * 2f32.powi(-14),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m) * 2f32.powi(e - 15),
    }
}

/// the largest render target the draws `UCL_TRACE_SHADERS` picked drew into (AddRef'd): the
/// one the `UCL_TRACE_FRAME` dumps show instead of the busiest
static WATCHED_RT: Mutex<Option<usize>> = Mutex::new(None);
/// targets that what the watched one holds went on to (drawn or copied from it; AddRef'd)
static FOLLOWED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

pub fn watched_rt() -> Option<usize> {
    *WATCHED_RT.lock().unwrap()
}

/// The watched target or one its contents went on to.
pub fn is_watched(r: usize) -> bool {
    watched_rt() == Some(r) || FOLLOWED.lock().unwrap().contains(&r)
}

/// `r` now holds (some of) what the watched target held: its readers are traced too.
pub unsafe fn follow(r: usize) {
    let mut g = FOLLOWED.lock().unwrap();
    if r == 0 || g.contains(&r) || g.len() >= 6 || watched_rt() == Some(r) {
        return;
    }
    add_ref(r);
    g.push(r);
}

pub unsafe fn watch_rt(rt: usize) {
    let area = |r: usize| ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map_or(0, |x| {
        let d = x.GetDesc();
        if d.SampleDesc.Count > 1 { 0 } else { d.Width * d.Height as u64 }
    });
    let mut g = WATCHED_RT.lock().unwrap();
    if *g == Some(rt) || area(rt) <= g.map_or(0, area) {
        return;
    }
    add_ref(rt);
    if let Some(old) = g.replace(rt) {
        release(old);
    }
}

/// the single-sampled resource bound as a render target most often (`UCL_TRACE_FRAME`; a
/// multisampled one cannot be copied to a buffer – the present list would not close).
///
/// `USES` and the watched target are addresses, not references. A target is taken only while an
/// RTV still names it, which holds it (`view_resource`): a retail title's world releases
/// transient targets all the time, and GetDesc on one of those addresses ended the process (an
/// access violation under `present_now`, in every trace run that also dumped frames or targets).
unsafe fn busiest_rt() -> Option<ID3D12Resource> {
    if let Some(r) = *WATCHED_RT.lock().unwrap() {
        return view_resource(r);
    }
    let mut bound: Vec<(usize, u64)> = USES.lock().unwrap().as_ref()?.iter().filter(|(_, u)| u[USE_RT] > 0).map(|(&r, u)| (r, u[USE_RT])).collect();
    bound.sort_by_key(|&(_, binds)| std::cmp::Reverse(binds));
    bound.into_iter().find_map(|(r, _)| view_resource(r).filter(|x| x.GetDesc().SampleDesc.Count <= 1))
}

/// an 11- / 10-bit unsigned float (5-bit exponent) -> f32
pub(super) fn small_float(v: u32, mantissa_bits: u32) -> f32 {
    let (e, m) = (v >> mantissa_bits, v & ((1 << mantissa_bits) - 1));
    let m = m as f32 / (1u32 << mantissa_bits) as f32;
    match e {
        0 => m * 2f32.powi(-14),
        31 => 65504.0,
        _ => (1.0 + m) * 2f32.powi(e as i32 - 15),
    }
}

fn parse_frame_dump_full(val: Option<&str>) -> bool {
    let Some(v) = val else { return false };
    let trimmed = v.trim();
    !(trimmed.is_empty()
        || trimmed == "0"
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off"))
}

mod dump_texels;

unsafe fn write_frame(rb: &ID3D12Resource, fp: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT, format: DXGI_FORMAT, tag: &str) {
    let mut p: *mut c_void = std::ptr::null_mut();
    if rb.Map(0, None, Some(&mut p)).is_err() || p.is_null() {
        return;
    }
    let (w, h, pitch) = (fp.Footprint.Width as usize, fp.Footprint.Height as usize, fp.Footprint.RowPitch as usize);
    // every 4th texel of every 4th row; `UCL_FRAME_DUMP_FULL=1`: every texel (1-pixel detail)
    let step = if parse_frame_dump_full(std::env::var("UCL_FRAME_DUMP_FULL").ok().as_deref()) { 1 } else { 4 };
    let (ow, oh) = ((w / step).max(1), (h / step).max(1));
    let row = (ow * 3).div_ceil(4) * 4;
    let mut bmp = Vec::with_capacity(54 + row * oh);
    let size = (54 + row * oh) as u32;
    bmp.extend_from_slice(b"BM");
    for v in [size, 0, 54, 40, ow as u32, oh as u32] {
        bmp.extend_from_slice(&v.to_le_bytes());
    }
    bmp.extend_from_slice(&1u16.to_le_bytes());
    bmp.extend_from_slice(&24u16.to_le_bytes());
    for _ in 0..6 {
        bmp.extend_from_slice(&0u32.to_le_bytes());
    }
    let (mut lit, mut decoded) = (0usize, true);
    let packed = std::env::var("UCL_FRAME_DUMP_PACKED").is_ok_and(|v| v.trim() == "1");
    let mut raw = dump_texels::RawTexels::new(ow * oh, packed);
    // (a texel of 1, 2, 8 or 16 bytes is read at its own size: read as 4 bytes at a 4-byte
    // stride, an HDR target showed every other half texel and a one-byte one ran past its row)
    let bytes = super::targets::texel_bytes(format);
    for y in (0..oh).rev() {
        let start = bmp.len();
        for x in 0..ow {
            let texel = std::slice::from_raw_parts((p as *const u8).add(fp.Offset as usize + step * y * pitch + bytes * step * x), bytes);
            let mut first = [0u8; 4];
            first[..bytes.min(4)].copy_from_slice(&texel[..bytes.min(4)]);
            let t = u32::from_le_bytes(first);
            raw.record(t);
            let c = texel_rgb(format, texel).unwrap_or_else(|| {
                decoded = false;
                [0; 3]
            });
            if c.iter().map(|&v| v as u32).sum::<u32>() > 30 {
                lit += 1;
            }
            bmp.extend_from_slice(&[c[2], c[1], c[0]]);
        }
        bmp.resize(start + row, 0);
    }
    rb.Unmap(0, None);
    let n = PRESENTS.load(Ordering::Relaxed);
    // `UCL_TRACE_FRAME` also dumps intermediate targets; only the presented image belongs here.
    if tag == "frame" {
        if super::picture_check::enabled() {
            super::picture_check::observe_bmp_bgr24(n, ow, oh, row, &bmp[54..]);
        }
        if let Ok(mut last) = LAST_FRAME_DUMP.lock() {
            *last = Some(FrameDumpSample {
                frame: n,
                width: w as u32,
                height: h as u32,
                format: format.0,
                sample_step: step as u32,
                sampled_pixels: (ow * oh) as u64,
                non_dark_samples: decoded.then_some(lit as u64),
            });
        }
    }
    let Some(boot) = crate::state::boot() else { return };
    let dir = boot.logs_dir();
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("{tag}_{n}.bmp"));
    if let Err(e) = std::fs::write(&path, &bmp) {
        crate::xlog_warn!("present: failed to write {tag} {n} to {}: {e}", path.display());
        return;
    }
    let (srv_wait, srv_oldest_ms, since_drain_s) = super::vram::deferred_srv_rewrite_picture_stats();
    let since_s = since_drain_s.map_or_else(|| "never".to_string(), |s| format!("{s:.1}s"));
    crate::xlog_info!(
        "present: {tag} {n} ({w}x{h}, format {}) written to {} – {lit} of {} samples not black{} | srv_wait={srv_wait} oldest={srv_oldest_ms}ms since_drain={since_s}",
        format.0,
        path.display(),
        ow * oh,
        if decoded { "" } else { " (format not decoded)" }
    );
    let top = raw.top();
    crate::xlog_info!("present: {tag} {n} raw texels (most common): {}", top.iter().map(|(v, c)| format!("{v:#010x}×{c}")).collect::<Vec<_>>().join(" "));
}

impl Drop for Presenter {
    fn drop(&mut self) {
        if self.last_frame_copy.take().is_some() {
            clear_last_frame_copy_stats();
        }
        unsafe {
            if !self.disabled && self.value > 0 {
                let _ = fence::wait(&self.fence, self.value, &self.dev, Some(self.event), 1000);
            }
            let _ = CloseHandle(self.event);
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod frame_dump_tests;

#[cfg(test)]
mod ps5_menu_and_vk_tests;

#[cfg(test)]
mod fastpath_tests {
    #![cfg(feature = "t-d3d12x-misc")]
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    #[test]
    fn parse_keep_display_awake_defaults_on_and_accepts_opt_out() {
        for on in [None, Some(""), Some("1"), Some(" 1 "), Some("true"), Some("on")] {
            assert!(parse_keep_display_awake(on), "expected display awake enabled for {on:?}");
        }
        for off in [Some("0"), Some(" 0 "), Some("false"), Some("FALSE"), Some("off"), Some("OFF")] {
            assert!(!parse_keep_display_awake(off), "expected display awake disabled for {off:?}");
        }
    }

    #[test]
    fn display_awake_flags_sets_continuous_system_and_display_when_enabled() {
        assert_eq!(display_awake_flags(false), ES_CONTINUOUS);
        assert_eq!(
            display_awake_flags(true),
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
        );
    }

    #[test]
    fn display_awake_guard_acquires_and_restores_on_drop() {
        let active = std::thread::spawn(|| {
            let guard = DisplayAwakeGuard::acquire();
            let active = guard.active;
            drop(guard);
            active
        })
        .join()
        .expect("display awake guard thread panicked");
        assert!(active, "SetThreadExecutionState should succeed on Windows");
    }

    #[test]
    fn parse_present_allow_tearing_defaults_on_and_accepts_opt_out() {
        for on in [None, Some(""), Some("1"), Some(" 1 "), Some("true"), Some("on")] {
            assert!(parse_present_allow_tearing(on), "expected tearing enabled for {on:?}");
        }
        for off in [Some("0"), Some(" 0 "), Some("false"), Some("FALSE"), Some("off"), Some("OFF")] {
            assert!(!parse_present_allow_tearing(off), "expected tearing disabled for {off:?}");
        }
    }

    #[test]
    fn swapchain_and_present_flags_match_allow_tearing() {
        assert_eq!(swapchain_flags_for(false), DXGI_SWAP_CHAIN_FLAG(0));
        assert_eq!(swapchain_flags_for(true), DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING);
        assert_eq!(present_flags_for(false), DXGI_PRESENT(0));
        assert_eq!(present_flags_for(true), DXGI_PRESENT_ALLOW_TEARING);
    }

    #[test]
    fn last_frame_copy_policy_skips_idle_and_captures_active_overlay_or_stall() {
        // Overlay disabled -> always drop immediately regardless of compile/stall flags.
        assert_eq!(
            last_frame_copy_policy(false, true, true, true, false, Some(Duration::ZERO)),
            LastFrameCopyAction::SkipAndDrop
        );

        // Idle gameplay (< idle drop threshold, no VRAM pressure): skip CopyResource, keep warm.
        assert_eq!(
            last_frame_copy_policy(true, false, false, false, false, Some(Duration::from_secs(1))),
            LastFrameCopyAction::SkipKeepWarm
        );
        assert_eq!(
            last_frame_copy_policy(true, false, false, false, false, None),
            LastFrameCopyAction::SkipKeepWarm
        );

        // Idle past timeout -> drop VRAM allocation.
        assert_eq!(
            last_frame_copy_policy(true, false, false, false, false, Some(LAST_FRAME_COPY_IDLE_DROP)),
            LastFrameCopyAction::SkipAndDrop
        );

        // Idle under VRAM pressure -> drop immediately even at 0 ms idle.
        assert_eq!(
            last_frame_copy_policy(true, false, false, false, true, Some(Duration::ZERO)),
            LastFrameCopyAction::SkipAndDrop
        );

        // Active overlay, bulk compile, or title-held stall -> capture clean snapshot (even under
        // VRAM pressure) so `present_overlay_refresh` preserves freeze-frame repaints.
        assert_eq!(
            last_frame_copy_policy(true, true, false, false, true, Some(Duration::from_secs(60))),
            LastFrameCopyAction::Capture
        );
        assert_eq!(
            last_frame_copy_policy(true, false, true, false, true, None),
            LastFrameCopyAction::Capture
        );
        assert_eq!(
            last_frame_copy_policy(true, false, false, true, true, None),
            LastFrameCopyAction::Capture
        );
    }

    #[test]
    fn present_gate_serializes_blocking_callers_and_rejects_nonblocking_overlap() {
        let gate = Arc::new(PresentGate::new());
        assert!(!gate.is_busy());

        let g1 = gate.acquire();
        assert!(gate.is_busy());
        // Non-blocking overlay refresh / fallback callers skip immediately instead of racing.
        assert!(gate.try_acquire().is_none());

        let acquired = Arc::new(AtomicBool::new(false));
        let gate2 = gate.clone();
        let acquired2 = acquired.clone();
        let handle = std::thread::spawn(move || {
            let _g2 = gate2.acquire();
            acquired2.store(true, Ordering::Release);
        });

        std::thread::sleep(Duration::from_millis(30));
        assert!(
            !acquired.load(Ordering::Acquire),
            "second caller entered PresentGate while first guard was still held"
        );
        drop(g1);
        handle.join().unwrap();
        assert!(acquired.load(Ordering::Acquire));
        assert!(!gate.is_busy());
    }

    #[test]
    fn present_gate_enforces_strict_mutual_exclusion_under_contention() {
        let gate = Arc::new(PresentGate::new());
        let in_cs = Arc::new(AtomicUsize::new(0));
        let max_concurrent = Arc::new(AtomicUsize::new(0));
        let completed = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|s| {
            for t in 0..6 {
                let gate = gate.clone();
                let in_cs = in_cs.clone();
                let max_concurrent = max_concurrent.clone();
                let completed = completed.clone();
                s.spawn(move || {
                    for i in 0..40 {
                        let guard = if (t + i) % 3 == 0 {
                            match gate.try_acquire() {
                                Some(g) => g,
                                None => continue,
                            }
                        } else {
                            gate.acquire()
                        };
                        let prev = in_cs.fetch_add(1, Ordering::AcqRel);
                        max_concurrent.fetch_max(prev + 1, Ordering::AcqRel);
                        std::thread::yield_now();
                        in_cs.fetch_sub(1, Ordering::AcqRel);
                        completed.fetch_add(1, Ordering::Relaxed);
                        drop(guard);
                    }
                });
            }
        });

        assert_eq!(max_concurrent.load(Ordering::Acquire), 1, "concurrent PresentGate entry detected");
        assert!(completed.load(Ordering::Acquire) >= 160);
        assert!(!gate.is_busy());
    }

    #[test]
    fn unrelated_quiesce_does_not_block_while_present_gate_is_held() {
        // Hold PRESENT_GATE (simulating an in-flight `sc.Present` with `PRESENTER` released).
        let _gate = PRESENT_GATE.acquire();
        // Calling `quiesce_queue` for a sentinel queue address that does not match `PRESENTER`
        // must acquire `PRESENTER`, observe a mismatch, and return immediately without blocking on
        // `PRESENT_GATE`.
        let done = Arc::new(AtomicBool::new(false));
        let done2 = done.clone();
        let handle = std::thread::spawn(move || {
            quiesce_queue(usize::MAX - 1);
            done2.store(true, Ordering::Release);
        });
        let deadline = Instant::now() + Duration::from_secs(1);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(done.load(Ordering::Acquire), "unrelated quiesce_queue stalled on PRESENT_GATE");
        handle.join().unwrap();
    }

    #[test]
    fn stall_hold_state_tracks_nesting_and_enforces_cap() {
        let state = StallHoldState::new();
        assert_eq!(state.active_count(), 0);
        assert!(!state.is_held_at(100, STALL_HOLD_MAX_MS));

        // Defensive exit when idle stays at 0.
        state.exit();
        assert_eq!(state.active_count(), 0);

        // First enter starts the episode clock at t=1000.
        state.enter_at(1_000);
        assert_eq!(state.active_count(), 1);
        assert!(state.is_held_at(1_000, STALL_HOLD_MAX_MS));
        assert!(state.is_held_at(1_000 + STALL_HOLD_MAX_MS - 1, STALL_HOLD_MAX_MS));
        assert!(!state.is_held_at(1_000 + STALL_HOLD_MAX_MS, STALL_HOLD_MAX_MS));

        // Nested enter preserves original episode start so nesting cannot defeat the 120 s cap.
        state.enter_at(50_000);
        assert_eq!(state.active_count(), 2);
        assert!(!state.is_held_at(1_000 + STALL_HOLD_MAX_MS, STALL_HOLD_MAX_MS));

        state.exit();
        assert_eq!(state.active_count(), 1);
        assert!(state.is_held_at(60_000, STALL_HOLD_MAX_MS));

        state.exit();
        assert_eq!(state.active_count(), 0);
        assert!(!state.is_held_at(60_000, STALL_HOLD_MAX_MS));

        // Fresh episode after full release gets a fresh timestamp.
        state.enter_at(200_000);
        assert!(state.is_held_at(200_000 + STALL_HOLD_MAX_MS - 1, STALL_HOLD_MAX_MS));
        assert!(!state.is_held_at(200_000 + STALL_HOLD_MAX_MS, STALL_HOLD_MAX_MS));
        state.exit();
        assert_eq!(state.active_count(), 0);

        // Delayed 250 ms threshold stays inactive for fast batches and caps at 120 s.
        state.enter_at(5_000);
        assert!(!state.is_held_between(5_000, DELAYED_STALL_HOLD_THRESHOLD_MS, STALL_HOLD_MAX_MS));
        assert!(!state.is_held_between(5_249, DELAYED_STALL_HOLD_THRESHOLD_MS, STALL_HOLD_MAX_MS));
        assert!(state.is_held_between(5_250, DELAYED_STALL_HOLD_THRESHOLD_MS, STALL_HOLD_MAX_MS));
        assert!(state.is_held_between(5_000 + STALL_HOLD_MAX_MS - 1, DELAYED_STALL_HOLD_THRESHOLD_MS, STALL_HOLD_MAX_MS));
        assert!(!state.is_held_between(5_000 + STALL_HOLD_MAX_MS, DELAYED_STALL_HOLD_THRESHOLD_MS, STALL_HOLD_MAX_MS));
        state.exit();
        assert_eq!(state.active_count(), 0);
    }

    #[test]
    fn present_stall_predicate_gates_below_1s_and_caps_at_120s() {
        assert!(!present_stall_held_at(5_000, 0));
        // Healthy frames (< 1,000 ms) never trigger a stall hold.
        assert!(!present_stall_held_at(1_000, 1_000));
        assert!(!present_stall_held_at(1_016, 1_000));
        assert!(!present_stall_held_at(1_999, 1_000));
        // Stalled Present (>= 1,000 ms and < 120,000 ms) engages watchdog hold.
        assert!(present_stall_held_at(2_000, 1_000));
        assert!(present_stall_held_at(3_300, 1_000));
        assert!(present_stall_held_at(1_000 + STALL_HOLD_MAX_MS - 1, 1_000));
        // Hard safety cap (>= 120,000 ms) releases hold so true infinite deadlocks surface.
        assert!(!present_stall_held_at(1_000 + STALL_HOLD_MAX_MS, 1_000));
        assert!(!present_stall_held_at(1_000 + STALL_HOLD_MAX_MS + 60_000, 1_000));
    }

    #[test]
    fn outer_queue_pin_drop_after_gate_and_presenter_cannot_self_deadlock() {
        let gate = PresentGate::new();
        let presenter: Mutex<Option<usize>> = Mutex::new(Some(0x1234));
        let retired = AtomicBool::new(false);

        struct SimQueuePin<'a> {
            gate: &'a PresentGate,
            presenter: &'a Mutex<Option<usize>>,
            retired: &'a AtomicBool,
        }
        impl Drop for SimQueuePin<'_> {
            fn drop(&mut self) {
                // Simulates `q_release -> retire_released_queue -> quiesce_queue(p.queue)`
                // firing synchronously on the same thread when the pin drops.
                let _g = self.gate.acquire();
                let _p = self.presenter.lock().unwrap();
                self.retired.store(true, Ordering::Release);
            }
        }

        // LIFO order required by `present_now` and `present_overlay_refresh`:
        // declare `_queue_pin` BEFORE `_gate` and `guard` so `guard` -> `_gate` -> `_queue_pin`
        // drops safely even on early return.
        let run_early_return = || {
            let _queue_pin = SimQueuePin { gate: &gate, presenter: &presenter, retired: &retired };
            let _gate = gate.acquire();
            let _guard = presenter.lock().unwrap();
            return;
        };
        run_early_return();
        assert!(retired.load(Ordering::Acquire));
        assert!(!gate.is_busy());
    }

    #[test]
    fn parse_frame_dump_full_handles_enable_and_disable_values() {
        assert!(!parse_frame_dump_full(None));
        assert!(!parse_frame_dump_full(Some("")));
        assert!(!parse_frame_dump_full(Some("0")));
        assert!(!parse_frame_dump_full(Some("false")));
        assert!(!parse_frame_dump_full(Some("OFF")));
        assert!(parse_frame_dump_full(Some("1")));
        assert!(parse_frame_dump_full(Some("true")));
        assert!(parse_frame_dump_full(Some("full")));
    }

    #[test]
    fn compositor_srv_format_maps_only_typeless_and_preserves_typed_srgb() {
        assert_eq!(compositor_srv_format(DXGI_FORMAT_R8G8B8A8_TYPELESS), DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(compositor_srv_format(DXGI_FORMAT_B8G8R8A8_TYPELESS), DXGI_FORMAT_B8G8R8A8_UNORM);
        assert_eq!(compositor_srv_format(DXGI_FORMAT_R10G10B10A2_TYPELESS), DXGI_FORMAT_R10G10B10A2_UNORM);
        assert_eq!(compositor_srv_format(DXGI_FORMAT_R16G16B16A16_TYPELESS), DXGI_FORMAT_R16G16B16A16_FLOAT);

        // Already-typed formats — critically *_UNORM_SRGB — must stay verbatim so Compositor
        // never creates an illegal *_UNORM SRV on a typed *_UNORM_SRGB resource.
        assert_eq!(compositor_srv_format(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
        assert_eq!(compositor_srv_format(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB), DXGI_FORMAT_B8G8R8A8_UNORM_SRGB);
        assert_eq!(compositor_srv_format(DXGI_FORMAT_R8G8B8A8_UNORM), DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(compositor_srv_format(DXGI_FORMAT_B8G8R8A8_UNORM), DXGI_FORMAT_B8G8R8A8_UNORM);
        assert_eq!(compositor_srv_format(DXGI_FORMAT_R10G10B10A2_UNORM), DXGI_FORMAT_R10G10B10A2_UNORM);
        assert_eq!(compositor_srv_format(DXGI_FORMAT_R16G16B16A16_FLOAT), DXGI_FORMAT_R16G16B16A16_FLOAT);
    }

    #[test]
    fn needs_compositor_triggers_for_smaller_plane0() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        let Ok(factory) = (unsafe { CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) }) else {
            return crate::gpu::recomp::runner::skip_test("no DXGI factory");
        };
        let Ok(adapter) = (unsafe { factory.EnumWarpAdapter::<IDXGIAdapter>() }) else {
            return crate::gpu::recomp::runner::skip_test("no WARP");
        };
        let mut dev: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev) }.is_err() {
            return crate::gpu::recomp::runner::skip_test("D3D12CreateDevice(WARP) failed");
        }
        let dev = dev.unwrap();
        let make_tex = |w: u32, h: u32| -> ID3D12Resource {
            let mut r: Option<ID3D12Resource> = None;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: w as u64,
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_TYPELESS,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            unsafe {
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut r,
                )
                .unwrap();
            }
            r.unwrap()
        };
        let full = [0.0f32, 0.0, 1.0, 1.0];
        let sub = [0.0f32, 0.0, 0.75, 0.75];
        let small = make_tex(1280, 720);
        let small_desc = unsafe { small.GetDesc() };
        assert!(!needs_compositor_for_target(&[(small.clone(), small_desc, full)], 1280, 720));
        assert!(needs_compositor_for_target(&[(small.clone(), small_desc, full)], 1920, 1080));
        assert!(needs_compositor_for_target(&[(small.clone(), small_desc, full)], 1280, 1080));
        assert!(needs_compositor_for_target(&[(small.clone(), small_desc, full)], 1920, 720));
        assert!(needs_compositor_for_target(&[(small.clone(), small_desc, sub)], 1280, 720));
        assert!(needs_compositor_for_target(
            &[(small.clone(), small_desc, full), (small.clone(), small_desc, full)],
            1280,
            720
        ));
    }

    #[test]
    fn frame_dump_secs_interval_gating_and_explicit_off_override() {
        // Disabled / invalid UCL_FRAME_DUMP_SECS values parse to None.
        assert_eq!(parse_frame_dump_secs(None), None);
        assert_eq!(parse_frame_dump_secs(Some("")), None);
        assert_eq!(parse_frame_dump_secs(Some("0")), None);
        assert_eq!(parse_frame_dump_secs(Some("0.0")), None);
        assert_eq!(parse_frame_dump_secs(Some("-5")), None);
        assert_eq!(parse_frame_dump_secs(Some("false")), None);
        assert_eq!(parse_frame_dump_secs(Some("OFF")), None);
        assert_eq!(parse_frame_dump_secs(Some("NaN")), None);
        assert_eq!(parse_frame_dump_secs(Some("inf")), None);
        assert_eq!(parse_frame_dump_secs(Some("1e309")), None);
        assert_eq!(parse_frame_dump_secs(Some("invalid")), None);

        // Positive integers and floats parse cleanly.
        assert_eq!(parse_frame_dump_secs(Some("15")), Some(Duration::from_secs(15)));
        assert_eq!(parse_frame_dump_secs(Some(" 2.5 ")), Some(Duration::from_millis(2500)));

        // Policy resolution: legacy UCL_FRAME_DUMP=N stays unchanged when UCL_FRAME_DUMP_SECS is
        // unset; UCL_FRAME_DUMP_SECS enables wall-clock intervals unless UCL_FRAME_DUMP is off.
        assert_eq!(resolve_frame_dump_policy(None, None), FrameDumpPolicy::Off);
        assert_eq!(resolve_frame_dump_policy(Some("15"), None), FrameDumpPolicy::EveryFrames(15));
        assert_eq!(resolve_frame_dump_policy(Some("15"), Some("0")), FrameDumpPolicy::EveryFrames(15));
        assert_eq!(
            resolve_frame_dump_policy(None, Some("15")),
            FrameDumpPolicy::Interval(Duration::from_secs(15))
        );
        assert_eq!(
            resolve_frame_dump_policy(Some("15"), Some("15")),
            FrameDumpPolicy::Interval(Duration::from_secs(15))
        );
        for off in ["off", "OFF", "0", "false"] {
            assert_eq!(
                resolve_frame_dump_policy(Some(off), Some("15")),
                FrameDumpPolicy::Off,
                "UCL_FRAME_DUMP={off} must disable UCL_FRAME_DUMP_SECS"
            );
        }

        // Wall-clock gating with 15 s interval: fast menu burst in first 1.67 s produces 0 dumps;
        // first dump fires at 5 s cap, subsequent dumps fire every 15 s.
        let t0 = Instant::now();
        let policy_15s = FrameDumpPolicy::Interval(Duration::from_secs(15));
        let mut clock = FrameDumpClock::new();
        assert!(!frame_dump_due_at(policy_15s, 0, t0, &mut clock));
        assert!(!frame_dump_due_at(policy_15s, 45, t0 + Duration::from_millis(1670), &mut clock));
        assert!(!frame_dump_due_at(policy_15s, 150, t0 + Duration::from_millis(4999), &mut clock));
        assert!(frame_dump_due_at(policy_15s, 151, t0 + Duration::from_secs(5), &mut clock));
        assert!(!frame_dump_due_at(policy_15s, 500, t0 + Duration::from_millis(19_999), &mut clock));
        assert!(frame_dump_due_at(policy_15s, 501, t0 + Duration::from_secs(20), &mut clock));
        assert!(!frame_dump_due_at(policy_15s, 900, t0 + Duration::from_millis(34_999), &mut clock));
        assert!(frame_dump_due_at(policy_15s, 901, t0 + Duration::from_secs(35), &mut clock));

        // Sub-5 s interval uses the interval itself for the first dump too.
        let policy_2_5s = FrameDumpPolicy::Interval(Duration::from_millis(2500));
        let mut short_clock = FrameDumpClock::new();
        assert!(!frame_dump_due_at(policy_2_5s, 0, t0, &mut short_clock));
        assert!(!frame_dump_due_at(policy_2_5s, 10, t0 + Duration::from_millis(2499), &mut short_clock));
        assert!(frame_dump_due_at(policy_2_5s, 11, t0 + Duration::from_millis(2500), &mut short_clock));
        assert!(!frame_dump_due_at(policy_2_5s, 20, t0 + Duration::from_millis(4999), &mut short_clock));
        assert!(frame_dump_due_at(policy_2_5s, 21, t0 + Duration::from_millis(5000), &mut short_clock));

        // Legacy EveryFrames and Off remain exact.
        let mut legacy_clock = FrameDumpClock::new();
        assert!(!frame_dump_due_at(FrameDumpPolicy::Off, 14, t0 + Duration::from_secs(60), &mut legacy_clock));
        assert!(!frame_dump_due_at(FrameDumpPolicy::EveryFrames(15), 13, t0, &mut legacy_clock));
        assert!(frame_dump_due_at(FrameDumpPolicy::EveryFrames(15), 14, t0, &mut legacy_clock));
        assert!(frame_dump_due_at(FrameDumpPolicy::EveryFrames(15), 29, t0, &mut legacy_clock));
    }

    #[test]
    fn promoted_srgb_display_targets_29_and_91_preserve_guest_desc_copy_resolve_and_compositor_readback() {
        use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_12_0};

        const CHILD: &str = "UCL_TEST_PROMOTED_SRGB_GPU_CHILD";
        let dev = if let Ok(d) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_12_0) {
            d
        } else {
            let Ok(factory) = (unsafe { CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) }) else {
                return crate::gpu::recomp::runner::skip_test("no DXGI factory");
            };
            let Ok(adapter) = (unsafe { factory.EnumWarpAdapter::<IDXGIAdapter>() }) else {
                return crate::gpu::recomp::runner::skip_test("no GPU or WARP");
            };
            let mut d: Option<ID3D12Device> = None;
            if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut d) }.is_err() {
                return crate::gpu::recomp::runner::skip_test("D3D12CreateDevice failed");
            }
            d.unwrap()
        };
        // D3D12CreateDevice(WARP) is a process-wide singleton that deduplicates root signatures
        // against sibling `frame_dump_tests`; isolate WARP runs in a child test process.
        let is_warp = unsafe {
            CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>())
                .and_then(|a| a.GetDesc())
                .is_ok_and(|d| {
                    let luid = dev.GetAdapterLuid();
                    d.AdapterLuid.LowPart == luid.LowPart && d.AdapterLuid.HighPart == luid.HighPart
                })
        };
        if is_warp && std::env::var_os(CHILD).is_none() {
            drop(dev);
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "hle::d3d12x::present::fastpath_tests::promoted_srgb_display_targets_29_and_91_preserve_guest_desc_copy_resolve_and_compositor_readback",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        unsafe {
            let queue: ID3D12CommandQueue = dev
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
            list.Close().expect("initial Close");
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            let mut fence_val = 0u64;
            let mut comp = Compositor::new(&dev).expect("Compositor::new");

            let rtv_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 2,
                    ..Default::default()
                })
                .expect("RTV heap");
            let rtv_inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let srv_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    ..Default::default()
                })
                .expect("SRV heap");

            let submit_and_wait = |list: &ID3D12GraphicsCommandList, fence_val: &mut u64| {
                list.Close().expect("list Close");
                let cl: ID3D12CommandList = list.cast().expect("cast ID3D12CommandList");
                queue.ExecuteCommandLists(&[Some(cl)]);
                *fence_val += 1;
                queue.Signal(&fence, *fence_val).expect("queue Signal");
                fence::wait(&fence, *fence_val, &dev, None, 5000).expect("fence wait");
            };

            let read_pixel = |rb: &ID3D12Resource, fp: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT, x: usize, y: usize| -> [u8; 4] {
                let mut p: *mut c_void = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut p)).expect("Map readback");
                let off = fp.Offset as usize + y * fp.Footprint.RowPitch as usize + x * 4;
                let px = (p as *const u8).add(off).cast::<[u8; 4]>().read_unaligned();
                rb.Unmap(0, None);
                px
            };
            let assert_rgba_close = |got: [u8; 4], exp: [u8; 4], label: &str| {
                for c in 0..4 {
                    assert!(
                        got[c].abs_diff(exp[c]) <= 1,
                        "{label}: channel {c} mismatch: got {got:?}, expected {exp:?}"
                    );
                }
            };

            // Linear RGBA (0.25, 0.5, 0.75, 1.0) -> sRGB bytes (137, 188, 225, 255).
            // Linear RGBA (0.75, 0.25, 0.5, 1.0) -> sRGB bytes (225, 137, 188, 255).
            const CLEAR_A: [f32; 4] = [0.25, 0.5, 0.75, 1.0];
            const CLEAR_B: [f32; 4] = [0.75, 0.25, 0.5, 1.0];
            const W: u32 = 640;
            const H: u32 = 360;

            let cases = [
                (
                    "R8G8B8A8_UNORM_SRGB(29)",
                    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                    DXGI_FORMAT_R8G8B8A8_TYPELESS,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    [137u8, 188, 225, 255],
                    [225u8, 137, 188, 255],
                ),
                (
                    "B8G8R8A8_UNORM_SRGB(91)",
                    DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
                    DXGI_FORMAT_B8G8R8A8_TYPELESS,
                    DXGI_FORMAT_B8G8R8A8_UNORM,
                    [225u8, 188, 137, 255],
                    [188u8, 137, 225, 255],
                ),
            ];

            for (slot, (name, guest_fmt, typeless_fmt, linear_fmt, exp_a, exp_b)) in cases.into_iter().enumerate() {
                // 1. Create promoted *_TYPELESS (27 / 90) display target and register in PROMOTED_SRGB.
                let mut target_opt: Option<ID3D12Resource> = None;
                let target_desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: W as u64,
                    Height: H,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: typeless_fmt,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                };
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &target_desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut target_opt,
                )
                .unwrap_or_else(|e| panic!("{name}: create promoted typeless target: {e}"));
                let target = target_opt.unwrap();
                let target_raw = target.as_raw() as usize;

                struct ForgetPromoted(usize);
                impl Drop for ForgetPromoted {
                    fn drop(&mut self) {
                        super::super::device_x::forget_promoted_srgb(self.0);
                    }
                }
                let mut console_x = [0u8; 0x38];
                let mut pc_d = [0u8; 0x38];
                console_x[0x20..0x24].copy_from_slice(&(guest_fmt.0 as u32).to_le_bytes());
                pc_d[0x20..0x24].copy_from_slice(&(typeless_fmt.0 as u32).to_le_bytes());
                super::super::device_x::note_promoted_srgb_from_descs(target_raw, &console_x, &pc_d);
                let _forget = ForgetPromoted(target_raw);

                assert_eq!(
                    super::super::device_x::promoted_srgb_format(target_raw),
                    Some(guest_fmt.0 as u32),
                    "{name}: promoted_srgb_format must restore concrete guest sRGB"
                );
                let native_desc = native_resource_desc(&target);
                assert_eq!(native_desc.Format, typeless_fmt, "{name}: native GetDesc must stay typeless");
                if let Ok(res2) = target.cast::<ID3D12Resource2>() {
                    let raw2 = res2.as_raw();
                    let slot1 = std::mem::offset_of!(
                        windows::Win32::Graphics::Direct3D12::ID3D12Resource2_Vtbl,
                        GetDesc1
                    ) / std::mem::size_of::<usize>();
                    type GetDesc1Fn = unsafe extern "system" fn(
                        *mut std::ffi::c_void,
                        *mut windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1,
                    ) -> *mut windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1;
                    let f1: GetDesc1Fn = std::mem::transmute(super::super::real::native_fn(raw2, slot1));
                    let mut native_desc1 = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1::default();
                    f1(raw2, &mut native_desc1);
                    assert_eq!(native_desc1.Format, typeless_fmt, "{name}: native GetDesc1 must stay typeless");
                }
                assert_eq!(
                    backbuffer_like(target_raw).expect("promoted display target must be backbuffer_like").Format,
                    typeless_fmt,
                    "{name}: backbuffer_like must preserve native typeless format"
                );
                assert_eq!(compositor_srv_format(typeless_fmt), linear_fmt);

                // 2. Concrete 29 / 91 RTV clear + native linear SRV (28 / 87) + CopyTextureRegion
                //    readback + Compositor linear pass (must preserve sRGB bytes without double-darkening).
                let rtv_target = rtv_heap.GetCPUDescriptorHandleForHeapStart();
                dev.CreateRenderTargetView(
                    &target,
                    Some(&D3D12_RENDER_TARGET_VIEW_DESC {
                        Format: guest_fmt,
                        ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                        ..Default::default()
                    }),
                    rtv_target,
                );
                let mut srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: compositor_srv_format(typeless_fmt),
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    ..Default::default()
                };
                srv_desc.Anonymous.Texture2D.MipLevels = 1;
                dev.CreateShaderResourceView(&target, Some(&srv_desc), srv_heap.GetCPUDescriptorHandleForHeapStart());

                let mut comp_dst_opt: Option<ID3D12Resource> = None;
                let comp_dst_desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: W as u64,
                    Height: H,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: linear_fmt,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                };
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &comp_dst_desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut comp_dst_opt,
                )
                .expect("create compositor dst");
                let comp_dst = comp_dst_opt.unwrap();

                alloc.Reset().expect("alloc Reset 1");
                list.Reset(&alloc, None).expect("list Reset 1");
                list.ClearRenderTargetView(rtv_target, &CLEAR_A, None);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let (rb_copy, fp_copy) =
                    readback_copy(&list, &target, &native_desc).expect("CopyTextureRegion readback");
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
                // Pass a guest-restored sRGB desc (29 / 91) into Compositor::record to prove it
                // inspects the native typeless resource and samples linearly without double-darkening.
                let mut guest_desc = native_desc;
                guest_desc.Format = guest_fmt;
                assert!(
                    comp.record(
                        &dev,
                        &list,
                        &comp_dst,
                        W,
                        H,
                        linear_fmt,
                        &[(target.clone(), guest_desc, [0.0, 0.0, 1.0, 1.0])],
                        slot,
                        None,
                        false,
                    ),
                    "{name}: Compositor::record must succeed"
                );
                list.ResourceBarrier(&[transition(
                    &comp_dst,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let (rb_comp, fp_comp) =
                    readback_copy(&list, &comp_dst, &comp_dst_desc).expect("compositor readback");
                submit_and_wait(&list, &mut fence_val);
                assert!(dev.GetDeviceRemovedReason().is_ok(), "{name}: device removed after copy/compositor");

                for (x, y) in [(0usize, 0usize), (W as usize / 2, H as usize / 2)] {
                    assert_rgba_close(
                        read_pixel(&rb_copy, &fp_copy, x, y),
                        exp_a,
                        &format!("{name} CopyTextureRegion ({x},{y})"),
                    );
                    assert_rgba_close(
                        read_pixel(&rb_comp, &fp_comp, x, y),
                        exp_a,
                        &format!("{name} Compositor linear readback ({x},{y})"),
                    );
                }

                // 3. 4x MSAA concrete 29 / 91 -> ResolveSubresource into promoted 27 / 90 target
                //    with concrete caller format 29 / 91 + readback verification.
                let mut msaa_opt: Option<ID3D12Resource> = None;
                let msaa_desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: W as u64,
                    Height: H,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: guest_fmt,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                };
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &msaa_desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut msaa_opt,
                )
                .unwrap_or_else(|e| panic!("{name}: create 4x MSAA concrete sRGB texture: {e}"));
                let msaa = msaa_opt.unwrap();

                let mut rtv_msaa = rtv_heap.GetCPUDescriptorHandleForHeapStart();
                rtv_msaa.ptr += rtv_inc;
                dev.CreateRenderTargetView(
                    &msaa,
                    Some(&D3D12_RENDER_TARGET_VIEW_DESC {
                        Format: guest_fmt,
                        ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DMS,
                        ..Default::default()
                    }),
                    rtv_msaa,
                );

                alloc.Reset().expect("alloc Reset 2");
                list.Reset(&alloc, None).expect("list Reset 2");
                list.ClearRenderTargetView(rtv_msaa, &CLEAR_B, None);
                list.ResourceBarrier(&[
                    transition(&msaa, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_RESOLVE_SOURCE),
                    transition(&target, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RESOLVE_DEST),
                ]);
                list.ResolveSubresource(&target, 0, &msaa, 0, guest_fmt);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_RESOLVE_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let (rb_resolve, fp_resolve) =
                    readback_copy(&list, &target, &native_desc).expect("resolve readback");
                submit_and_wait(&list, &mut fence_val);
                assert!(dev.GetDeviceRemovedReason().is_ok(), "{name}: device removed after ResolveSubresource");

                for (x, y) in [(0usize, 0usize), (W as usize / 2, H as usize / 2)] {
                    assert_rgba_close(
                        read_pixel(&rb_resolve, &fp_resolve, x, y),
                        exp_b,
                        &format!("{name} ResolveSubresource ({x},{y})"),
                    );
                }
            }
        }
    }

    #[test]
    fn compositor_plane_barriers_defaults_off_and_deduplicates_plane_indices() {
        assert!(!parse_compositor_plane_barriers(None));
        assert!(!parse_compositor_plane_barriers(Some("")));
        assert!(!parse_compositor_plane_barriers(Some("0")));
        assert!(!parse_compositor_plane_barriers(Some("false")));
        assert!(!parse_compositor_plane_barriers(Some("OFF")));
        assert!(parse_compositor_plane_barriers(Some("1")));
        assert!(parse_compositor_plane_barriers(Some(" true ")));
        assert!(parse_compositor_plane_barriers(Some("ON")));

        assert_eq!(unique_compositor_plane_indices(&[0x1000, 0x2000], 0x3000), vec![0, 1]);
        assert_eq!(unique_compositor_plane_indices(&[0x1000, 0x1000, 0x2000], 0x3000), vec![0, 2]);
        assert_eq!(unique_compositor_plane_indices(&[0, 0x3000, 0x2000], 0x3000), vec![2]);
    }

    #[test]
    fn copy_rtvs_in_map_balances_refcounts_and_handles_overlap_and_ranges() {
        let mut map = HashMap::new();
        let mut refs: HashMap<usize, i32> = HashMap::new();
        fn apply(
            m: &mut HashMap<usize, usize>,
            refs: &mut HashMap<usize, i32>,
            n: u32,
            dst: u64,
            src: u64,
            inc: u64,
        ) {
            let rel = copy_rtvs_in_map(m, n, dst, src, inc, |r| {
                *refs.entry(r).or_insert(0) += 1;
            });
            for old in rel {
                *refs.entry(old).or_insert(0) -= 1;
            }
        }

        // Seed [0x100]=1, [0x110]=2, [0x120]=empty, [0x200]=9
        map.insert(0x100, 1);
        refs.insert(1, 1);
        map.insert(0x110, 2);
        refs.insert(2, 1);
        map.insert(0x200, 9);
        refs.insert(9, 1);

        // Populated copy + overwrite: dst=0x200 gets src=0x100 (1); old 9 released.
        apply(&mut map, &mut refs, 1, 0x200, 0x100, 0x10);
        assert_eq!(map.get(&0x200), Some(&1));
        assert_eq!(refs[&1], 2);
        assert_eq!(refs[&9], 0);

        // Empty source clears dst and releases old entry.
        apply(&mut map, &mut refs, 1, 0x200, 0x120, 0x10);
        assert_eq!(map.get(&0x200), None);
        assert_eq!(refs[&1], 1);

        // Self-copy is a no-op.
        apply(&mut map, &mut refs, 2, 0x100, 0x100, 0x10);
        assert_eq!(refs[&1], 1);
        assert_eq!(refs[&2], 1);

        // Overlapping forward copy: [0x100, 0x110] -> [0x110, 0x120].
        // Snapshot ensures [0x120] receives original [0x110]=2, not newly copied 1.
        apply(&mut map, &mut refs, 2, 0x110, 0x100, 0x10);
        assert_eq!(map.get(&0x100), Some(&1));
        assert_eq!(map.get(&0x110), Some(&1));
        assert_eq!(map.get(&0x120), Some(&2));
        assert_eq!(refs[&1], 2);
        assert_eq!(refs[&2], 1);

        // Verify live map matches tracked refcount totals exactly.
        let mut live: HashMap<usize, i32> = HashMap::new();
        for &r in map.values() {
            *live.entry(r).or_insert(0) += 1;
        }
        for (&r, &cnt) in &refs {
            assert_eq!(cnt, *live.get(&r).unwrap_or(&0), "refcount mismatch for res {r}");
        }

        // Multi-range copy piece splitting.
        let pieces = rtv_pieces(&[(0x300, 2), (0x400, 1)], &[(0x100, 1), (0x110, 2)], 0x10);
        assert_eq!(pieces, vec![(0x300, 0x100, 1), (0x310, 0x110, 1), (0x400, 0x120, 1)]);
        for (dst, src, n) in pieces {
            apply(&mut map, &mut refs, n, dst, src, 0x10);
        }
        assert_eq!(map.get(&0x300), Some(&1));
        assert_eq!(map.get(&0x310), Some(&1));
        assert_eq!(map.get(&0x400), Some(&2));
        assert_eq!(refs[&1], 4);
        assert_eq!(refs[&2], 2);
    }

    /// A dump that makes `list.Close()` fail with `E_INVALIDARG` across several
    /// presents keeps the dump trigger armed, replaces the failed open list without submitting it,
    /// leaves `disabled == false`, and still shows every single present with the expected pixels.
    #[test]
    fn failed_close_on_dump_replaces_list_and_shows_every_present() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        let mut dev: Option<ID3D12Device> = None;
        let ok = unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev) }.is_ok();
        let Some(dev) = (ok.then_some(dev).flatten()) else { return };
        unsafe {
            let queue: ID3D12CommandQueue = dev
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
            list.Close().expect("initial Close");
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            let mut fence_val = 0u64;

            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut bb_opt: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut bb_opt,
            )
            .expect("create target");
            let bb = bb_opt.unwrap();
            let rtv_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .expect("RTV heap");
            let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            dev.CreateRenderTargetView(&bb, None, rtv);

            let mut disabled = false;
            let mut dumps_done = 0u32;
            let mut close_failures = 0u32;
            let mut state = (alloc, list);
            let colors: [([f32; 4], [u8; 4]); 4] = [
                ([1.0, 0.0, 0.0, 1.0], [255, 0, 0, 255]),
                ([0.0, 1.0, 0.0, 1.0], [0, 255, 0, 255]),
                ([0.0, 0.0, 1.0, 1.0], [0, 0, 255, 255]),
                ([1.0, 1.0, 0.0, 1.0], [255, 255, 0, 255]),
            ];
            for (i, (clear_f, expected_px)) in colors.into_iter().enumerate() {
                let mut rb_out = None;
                let res = reset_record_close_with_recovery(
                    &mut state,
                    &dev,
                    &mut disabled,
                    true, // armed dump on every present
                    |s| s.0.Reset(),
                    |s| s.1.Reset(&s.0, None),
                    |s| {
                        let new_alloc: ID3D12CommandAllocator =
                            dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let new_list: ID3D12GraphicsCommandList =
                            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &new_alloc, None)?;
                        new_list.Close()?;
                        s.1 = new_list;
                        s.0 = new_alloc;
                        Ok(())
                    },
                    |s, allow_dump| {
                        if allow_dump {
                            // Leave the real D3D12 command list OPEN and return E_INVALIDARG.
                            close_failures += 1;
                            return (
                                true,
                                vec![0u8],
                                Err(windows::core::Error::from_hresult(windows::core::HRESULT(0x8007_0057u32 as i32))),
                            );
                        }
                        s.1.ClearRenderTargetView(rtv, &clear_f, None);
                        s.1.ResourceBarrier(&[transition(
                            &bb,
                            D3D12_RESOURCE_STATE_RENDER_TARGET,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                        let pair = readback_copy(&s.1, &bb, &tex_desc);
                        s.1.ResourceBarrier(&[transition(
                            &bb,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_RENDER_TARGET,
                        )]);
                        rb_out = pair;
                        (false, Vec::new(), s.1.Close())
                    },
                    || dumps_done += 1,
                );
                assert!(res.is_some(), "present {i} must recover and record without dump");
                assert!(!disabled, "present {i} must not disable presenter on dump Close failure");
                assert_eq!(dumps_done, (i + 1) as u32, "dump {i} must be counted as done");
                assert_eq!(close_failures, (i + 1) as u32);

                let cl: ID3D12CommandList = state.1.cast().expect("cast");
                queue.ExecuteCommandLists(&[Some(cl)]);
                fence_val += 1;
                queue.Signal(&fence, fence_val).expect("Signal");
                fence::wait(&fence, fence_val, &dev, None, 5000).expect("fence wait");

                let (rb, fp) = rb_out.expect("readback buffer");
                let mut ptr: *mut c_void = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut ptr)).expect("Map");
                let px = (ptr as *const u8).add(fp.Offset as usize).cast::<[u8; 4]>().read_unaligned();
                rb.Unmap(0, None);
                assert_eq!(px, expected_px, "present {i} must render expected color");
            }
        }
    }
}

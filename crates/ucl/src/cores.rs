//! Titles of the original Xbox and the Xbox 360: unlike the later consoles' x64 code, theirs cannot
//! run on the PC's CPU as it is, so an emulator core runs them. A core is a DLL next to `ucl.exe`
//! (`cores\ucl_x360.dll`, `cores\ucl_xbox.dll`; `UCL_CORES_DIR` names another folder) with the
//! interface of `cores/ucl_core.h`. It is loaded only for such a title, in a child process.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{FreeLibrary, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    GetMonitorInfoW, GetStockObject, MonitorFromWindow, BLACK_BRUSH, MONITORINFO, MONITOR_DEFAULTTONEAREST,
};
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleHandleW, GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
use windows_sys::Win32::UI::HiDpi::{SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::SetFocus;
use windows_sys::Win32::UI::WindowsAndMessaging::*;
use xbox_formats::{companions, Generation, Title};

use crate::hle::{gameinput, kinect};
use crate::launcher::data_root;
use crate::log::Level;

const ABI: u32 = 1;
/// `UCL_CORE_AGAIN`: run it once more in a new process.
const AGAIN: i32 = 100;
/// How long a core may take to end its title after the window was closed.
const STOP_TIMEOUT: Duration = Duration::from_secs(10);

// ---------------------------------------------------------------------------------------
// which titles, which core
// ---------------------------------------------------------------------------------------

/// The older consoles' titles that lie in `folder`. None in a package of a later console: an Xbox
/// One package of an Xbox 360 title brings its own emulator.
pub fn titles_in(folder: &Path) -> Vec<Title> {
    let later = |name: &str| folder.join(name).is_file();
    if later("MicrosoftGame.config") || later("AppxManifest.xml") {
        return Vec::new();
    }
    xbox_formats::titles_in(folder)
}

/// The title `ucl run <target>` names, when it is an older console's.
pub fn title_at(target: &Path) -> Option<Title> {
    if target.is_dir() {
        return titles_in(target).into_iter().next();
    }
    xbox_formats::identify(target).ok().flatten()
}

fn file_name(generation: Generation) -> &'static str {
    match generation {
        Generation::Xbox => "ucl_xbox.dll",
        Generation::Xbox360 => "ucl_x360.dll",
    }
}

fn console(generation: Generation) -> &'static str {
    match generation {
        Generation::Xbox => "original Xbox",
        Generation::Xbox360 => "Xbox 360",
    }
}

fn folder() -> PathBuf {
    match std::env::var_os("UCL_CORES_DIR").filter(|d| !d.is_empty()) {
        Some(dir) => dir.into(),
        None => std::env::current_exe().ok().and_then(|e| Some(e.parent()?.join("cores"))).unwrap_or_default(),
    }
}

/// The core for a console, or what to tell the user.
pub fn find(generation: Generation) -> Result<PathBuf, String> {
    let path = std::path::absolute(folder().join(file_name(generation))).map_err(|e| e.to_string())?;
    if path.is_file() {
        return Ok(path);
    }
    Err(format!(
        "this is an {} title, and the emulator core for that console is not installed: {} is missing",
        console(generation),
        path.display()
    ))
}

pub fn data_dir(title: &Title) -> PathBuf {
    data_root().join(title.identity())
}

fn log_path(title: &Title) -> PathBuf {
    data_dir(title).join("logs").join("ucl.log")
}

/// Runs `title` and waits for it; the exit code of `ucl run`.
pub fn run(title: &Title, in_process: bool) -> i32 {
    if let Err(e) = find(title.generation) {
        eprintln!("ucl: {e}");
        return 2;
    }
    let data = data_dir(title);
    for dir in ["logs", "cache", "pls"] {
        if let Err(e) = std::fs::create_dir_all(data.join(dir)) {
            eprintln!("ucl: {}: {e}", data.join(dir).display());
            return 2;
        }
    }
    let log = log_path(title);
    let _ = std::fs::rename(&log, log.with_file_name("ucl.prev.log"));
    println!("UCL {} – starting '{}'", env!("CARGO_PKG_VERSION"), title.display_name());
    println!("  title: {} {:08X}, {}", console(title.generation), title.title_id, title.path.display());
    println!("  data:  {}", data.display());
    let code = if in_process {
        let code = host(title);
        if code == AGAIN {
            println!("The title restarts itself: start it once more to go on.");
        }
        code
    } else {
        loop {
            match spawn_host(&title.path) {
                Ok(AGAIN) => println!("The title restarts."),
                Ok(code) => break code,
                Err(e) => {
                    eprintln!("ucl: failed to start the emulator process: {e}");
                    return 2;
                }
            }
        }
    };
    println!();
    println!("Title ended with code {code:#x} ({code})");
    println!("Log:    {}", log.display());
    code
}

/// The core gets a process of its own: when it crashes, the library stays.
fn spawn_host(path: &Path) -> std::io::Result<i32> {
    let mut child =
        std::process::Command::new(std::env::current_exe()?).arg("core-host").arg(path).spawn()?;
    let job = crate::child_job::KillOnCloseJob::new();
    if let Some(job) = &job {
        job.assign_child(&child);
    }
    Ok(child.wait()?.code().unwrap_or(-1))
}

/// Ends the process for `main`. After a core has run its threads may be left: they must not see
/// their DLL being torn down.
pub fn exit(code: i32) -> ! {
    if CORE_RAN.load(Ordering::Relaxed) {
        crate::log::flush();
        let _ = std::io::Write::flush(&mut std::io::stdout());
        // SAFETY: ends this process.
        unsafe { TerminateProcess(GetCurrentProcess(), code as u32) };
    }
    std::process::exit(code)
}

static CORE_RAN: AtomicBool = AtomicBool::new(false);

/// `ucl core-host <file>`: the child of `run`.
pub fn host_main(path: &Path) -> i32 {
    match title_at(path) {
        Some(title) => host(&title),
        None => {
            eprintln!("ucl: {} is not an original Xbox or Xbox 360 title", path.display());
            2
        }
    }
}

// ---------------------------------------------------------------------------------------
// the interface (cores/ucl_core.h)
// ---------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Pad {
    connected: u32,
    buttons: u16,
    left_trigger: u8,
    right_trigger: u8,
    /// left x, left y, right x, right y
    sticks: [i16; 4],
}

#[repr(C)]
struct Pose {
    sequence: u32,
    session: u32,
    tracked: u32,
    age_ms: u32,
    joints: [[f32; 4]; kinect::XMP1_JOINTS],
}

#[repr(C)]
struct Host {
    size: u32,
    user: *mut c_void,
    log: unsafe extern "C" fn(*mut c_void, i32, *const c_char),
    pad: unsafe extern "C" fn(*mut c_void, u32, *mut Pad),
    rumble: unsafe extern "C" fn(*mut c_void, u32, u16, u16),
    pose: unsafe extern "C" fn(*mut c_void, *mut Pose) -> i32,
    frame: unsafe extern "C" fn(*mut c_void),
    picture: unsafe extern "C" fn(*mut c_void, *mut u8, u32) -> u32,
}

#[repr(C)]
struct Start {
    size: u32,
    title_id: u32,
    window: *mut c_void,
    title_path: *const c_char,
    data_dir: *const c_char,
    save_dir: *const c_char,
    packages: *const *const c_char,
    discs: *const *const c_char,
    package_count: u32,
    disc_count: u32,
}

struct Core {
    abi: unsafe extern "C" fn() -> u32,
    name: unsafe extern "C" fn() -> *const c_char,
    run: unsafe extern "C" fn(*const Host, *const Start) -> i32,
    stop: unsafe extern "C" fn(),
}

impl Core {
    fn load(path: &Path) -> Result<Core, String> {
        let wide = crate::util::wide(&path.to_string_lossy());
        // the DLLs a core brings lie next to it
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        // SAFETY: `wide` is a NUL-terminated absolute path.
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), flags) };
        if module.is_null() {
            return Err(format!("{}: {}", path.display(), std::io::Error::last_os_error()));
        }
        let export = |name: &CStr| {
            // SAFETY: `module` was just loaded and `name` ends with NUL.
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }
                .ok_or_else(|| format!("{} does not export {}", path.display(), name.to_string_lossy()))
        };
        let core = (|| {
            // SAFETY: the types are those `cores/ucl_core.h` declares for these names.
            unsafe {
                Ok(Core {
                    abi: std::mem::transmute::<unsafe extern "system" fn() -> isize, _>(export(c"ucl_core_abi")?),
                    name: std::mem::transmute::<unsafe extern "system" fn() -> isize, _>(export(c"ucl_core_name")?),
                    run: std::mem::transmute::<unsafe extern "system" fn() -> isize, _>(export(c"ucl_core_run")?),
                    stop: std::mem::transmute::<unsafe extern "system" fn() -> isize, _>(export(c"ucl_core_stop")?),
                })
            }
        })();
        let core: Core = core.inspect_err(|_: &String| {
            // SAFETY: nothing of the module is in use.
            unsafe { FreeLibrary(module) };
        })?;
        // SAFETY: takes nothing.
        let abi = unsafe { (core.abi)() };
        if abi != ABI {
            return Err(format!(
                "{} is for another version of UCL (interface {abi}, this one has {ABI})",
                path.display()
            ));
        }
        Ok(core) // (stays loaded: its threads may outlive the title)
    }
}

unsafe extern "C" fn on_log(_: *mut c_void, level: i32, text: *const c_char) {
    let level = match level {
        i32::MIN..=0 => Level::Error,
        1 => Level::Warn,
        2 => Level::Info,
        _ => Level::Debug,
    };
    if !text.is_null() && crate::log::enabled(level) {
        crate::log::write(level, format_args!("core: {}", CStr::from_ptr(text).to_string_lossy().trim_end()));
    }
}

unsafe extern "C" fn on_pad(_: *mut c_void, index: u32, out: *mut Pad) {
    /// When each slot was last found empty: asking an empty one is slow.
    static EMPTY: Mutex<[Option<Instant>; 4]> = Mutex::new([None; 4]);
    if out.is_null() {
        return;
    }
    *out = Pad::default();
    let slot = index as usize;
    if slot >= 4 || EMPTY.lock().unwrap()[slot].is_some_and(|t| t.elapsed() < Duration::from_secs(1)) {
        return;
    }
    let state = gameinput::xinput_slot(index);
    EMPTY.lock().unwrap()[slot] = state.is_none().then(Instant::now);
    if let Some((buttons, [left_trigger, right_trigger], sticks)) = state {
        *out = Pad { connected: 1, buttons, left_trigger, right_trigger, sticks };
    }
}

unsafe extern "C" fn on_rumble(_: *mut c_void, index: u32, low: u16, high: u16) {
    if index < 4 {
        gameinput::xinput_rumble(index, low, high);
    }
}

unsafe extern "C" fn on_pose(_: *mut c_void, out: *mut Pose) -> i32 {
    kinect::ensure_xmp1_receiver();
    let pose = kinect::latest_pose();
    let Some(at) = pose.received_at.filter(|_| !out.is_null()) else { return 0 };
    *out = Pose {
        sequence: pose.sequence,
        session: pose.session,
        tracked: u32::from(pose.tracked),
        age_ms: at.elapsed().as_millis().min(u128::from(u32::MAX)) as u32,
        joints: pose.joints.map(|j| [j.x, j.y, j.z, j.confidence]),
    };
    1
}

unsafe extern "C" fn on_picture(_: *mut c_void, out: *mut u8, size: u32) -> u32 {
    kinect::ensure_xmp1_receiver();
    match kinect::next_picture() {
        Some(jpeg) if !out.is_null() && jpeg.len() <= size as usize => {
            std::ptr::copy_nonoverlapping(jpeg.as_ptr(), out, jpeg.len());
            jpeg.len() as u32
        }
        _ => 0,
    }
}

static FRAMES: AtomicU64 = AtomicU64::new(0);

unsafe extern "C" fn on_frame(_: *mut c_void) {
    FRAMES.fetch_add(1, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------------------
// the window and the core's thread
// ---------------------------------------------------------------------------------------

/// The user asked for the window to close.
static CLOSING: AtomicBool = AtomicBool::new(false);

const VK_RETURN: WPARAM = 0x0D;
const VK_F11: WPARAM = 0x7A;

/// Between a window of its former place and one that fills its monitor.
unsafe fn toggle_fullscreen(window: HWND) {
    static BEFORE: Mutex<Option<(i32, i32, i32, i32)>> = Mutex::new(None);
    let mut before = BEFORE.lock().unwrap();
    let (style, (x, y, w, h)) = if let Some(place) = before.take() {
        (WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN | WS_VISIBLE, place)
    } else {
        let mut r: RECT = std::mem::zeroed();
        let mut info: MONITORINFO = std::mem::zeroed();
        info.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
        if GetWindowRect(window, &mut r) == 0
            || GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST), &mut info) == 0
        {
            return;
        }
        *before = Some((r.left, r.top, r.right - r.left, r.bottom - r.top));
        let m = info.rcMonitor;
        (WS_POPUP | WS_CLIPCHILDREN | WS_VISIBLE, (m.left, m.top, m.right - m.left, m.bottom - m.top))
    };
    drop(before); // (the calls below come back to `window_proc`)
    SetWindowLongPtrW(window, GWL_STYLE, style as isize);
    SetWindowPos(window, std::ptr::null_mut(), x, y, w, h, SWP_NOZORDER | SWP_FRAMECHANGED);
}

unsafe extern "system" fn window_proc(window: HWND, message: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    let first_press = l & (1 << 30) == 0;
    let alt = l & (1 << 29) != 0;
    match message {
        // (`host` destroys the window once the core no longer draws to it)
        WM_CLOSE => CLOSING.store(true, Ordering::SeqCst),
        WM_KEYDOWN if w == VK_F11 && first_press => toggle_fullscreen(window),
        WM_SYSKEYDOWN if w == VK_RETURN && alt && first_press => toggle_fullscreen(window),
        WM_SYSCHAR if w == VK_RETURN => {} // (else Windows beeps)
        // a core may put a window of its own over this one, from its own thread
        WM_SETFOCUS => {
            let child = GetWindow(window, GW_CHILD);
            if !child.is_null() {
                SetFocus(child);
            }
        }
        WM_SIZE => {
            let (width, height) = ((l & 0xFFFF) as i32, (l >> 16 & 0xFFFF) as i32);
            let child = GetWindow(window, GW_CHILD);
            if !child.is_null() && width > 0 && height > 0 {
                let flags = SWP_NOZORDER | SWP_NOACTIVATE | SWP_ASYNCWINDOWPOS;
                SetWindowPos(child, std::ptr::null_mut(), 0, 0, width, height, flags);
            }
        }
        _ => return DefWindowProcW(window, message, w, l),
    }
    0
}

fn create_window(caption: &str) -> std::io::Result<HWND> {
    let class = crate::util::wide("UclCore");
    let caption = crate::util::wide(caption);
    // SAFETY: the strings and structures outlive the calls; `window_proc` is a window procedure.
    unsafe {
        // the picture gets the monitor's real pixels (fails, and is right already, in the library)
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let instance = GetModuleHandleW(std::ptr::null());
        let mut wc: WNDCLASSEXW = std::mem::zeroed();
        wc.cbSize = std::mem::size_of::<WNDCLASSEXW>() as u32;
        wc.lpfnWndProc = Some(window_proc);
        wc.hInstance = instance;
        wc.hCursor = LoadCursorW(std::ptr::null_mut(), IDC_ARROW);
        wc.hbrBackground = GetStockObject(BLACK_BRUSH);
        wc.lpszClassName = class.as_ptr();
        RegisterClassExW(&wc);
        let mut r = RECT { left: 0, top: 0, right: 1280, bottom: 720 };
        AdjustWindowRectEx(&mut r, WS_OVERLAPPEDWINDOW, 0, 0);
        let window = CreateWindowExW(
            0,
            class.as_ptr(),
            caption.as_ptr(),
            WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            r.right - r.left,
            r.bottom - r.top,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            instance,
            std::ptr::null(),
        );
        if window.is_null() { Err(std::io::Error::last_os_error()) } else { Ok(window) }
    }
}

/// Handles the window's messages, waiting up to 100 ms for the first.
fn pump() {
    // SAFETY: plain message loop of this thread's windows.
    unsafe {
        MsgWaitForMultipleObjects(0, std::ptr::null(), 0, 100, QS_ALLINPUT);
        let mut m: MSG = std::mem::zeroed();
        while PeekMessageW(&mut m, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
            TranslateMessage(&m);
            DispatchMessageW(&m);
        }
    }
}

fn host(title: &Title) -> i32 {
    crate::log::init(Some(&log_path(title)), Level::Info, false);
    match run_core(title) {
        Ok(code) => code,
        Err(e) => {
            crate::xlog_error!("core: {e}");
            eprintln!("ucl: {e}");
            2
        }
    }
}

/// The add-ons and the update to install before `title` starts: those in the folders `dlc` and
/// `updates` beside it, in its data folder and in UCL's.
fn packages(title: &Title) -> Vec<PathBuf> {
    let found = companions::packages_for(title, &[data_dir(title), data_root()]);
    for path in &found.other_updates {
        crate::xlog_warn!("core: this update is for another edition of the title: {}", path.display());
    }
    let packages: Vec<_> = found.add_ons.into_iter().chain(found.update).collect();
    for path in &packages {
        crate::xlog_info!("core: goes with the title: {}", path.display());
    }
    packages
}

fn run_core(title: &Title) -> Result<i32, String> {
    let core = Core::load(&find(title.generation)?)?;
    // SAFETY: a static string, as `cores/ucl_core.h` says.
    let name = unsafe { CStr::from_ptr((core.name)()) }.to_string_lossy().into_owned();
    crate::xlog_info!("core: {name} runs {} ({})", title.identity(), title.path.display());

    let caption = format!("{} – UCL", title.display_name());
    let window = create_window(&caption).map_err(|e| format!("no window: {e}"))?;
    let utf8 = |p: PathBuf| {
        let p = std::path::absolute(&p).unwrap_or(p);
        CString::new(p.to_string_lossy().trim_start_matches("\\\\?\\")).map_err(|e| e.to_string())
    };
    let paths = [utf8(title.path.clone())?, utf8(data_dir(title))?, utf8(data_dir(title).join("pls"))?];
    let packages = packages(title).into_iter().map(utf8).collect::<Result<Vec<_>, _>>()?;
    let discs = companions::discs_of(title).into_iter().map(|d| d.map(utf8).transpose()).collect::<Result<Vec<_>, _>>()?;
    let (title_id, run, address) = (title.title_id, core.run, window as usize);
    let worker = std::thread::Builder::new()
        .name("ucl-core".into())
        .spawn(move || {
            let host = Host {
                size: std::mem::size_of::<Host>() as u32,
                user: std::ptr::null_mut(),
                log: on_log,
                pad: on_pad,
                rumble: on_rumble,
                pose: on_pose,
                frame: on_frame,
                picture: on_picture,
            };
            let packages: Vec<_> = packages.iter().map(|p| p.as_ptr()).collect();
            let discs: Vec<_> = discs.iter().map(|d| d.as_ref().map_or(std::ptr::null(), |d| d.as_ptr())).collect();
            let start = Start {
                size: std::mem::size_of::<Start>() as u32,
                title_id,
                window: address as *mut c_void,
                title_path: paths[0].as_ptr(),
                data_dir: paths[1].as_ptr(),
                save_dir: paths[2].as_ptr(),
                packages: packages.as_ptr(),
                discs: discs.as_ptr(),
                package_count: packages.len() as u32,
                disc_count: discs.len() as u32,
            };
            // SAFETY: both structures and what they point to live until the core returns.
            unsafe { run(&host, &start) }
        })
        .map_err(|e| e.to_string())?;

    CORE_RAN.store(true, Ordering::Relaxed);

    let mut stopping: Option<Instant> = None;
    let mut counted = (Instant::now(), 0);
    while !worker.is_finished() {
        pump();
        match stopping {
            None if CLOSING.load(Ordering::SeqCst) => {
                stopping = Some(Instant::now());
                // SAFETY: the window is this thread's; the core allows `stop` here.
                unsafe {
                    ShowWindow(window, SW_HIDE);
                    (core.stop)();
                }
            }
            Some(since) if since.elapsed() > STOP_TIMEOUT => {
                crate::xlog_warn!("core: did not stop in {} s – ending the process", STOP_TIMEOUT.as_secs());
                exit(1);
            }
            _ => {}
        }
        let (since, before) = counted;
        if stopping.is_none() && since.elapsed() >= Duration::from_secs(1) {
            let now = FRAMES.load(Ordering::Relaxed);
            let fps = (now - before) as f64 / since.elapsed().as_secs_f64();
            let text = crate::util::wide(&format!("{caption} – {fps:.0} FPS"));
            // SAFETY: `text` ends with NUL.
            unsafe { SetWindowTextW(window, text.as_ptr()) };
            counted = (Instant::now(), now);
        }
    }
    let code = worker.join().map_err(|_| "the core's thread panicked".to_string())?;
    // SAFETY: created by this thread, and the core has ended.
    unsafe { DestroyWindow(window) };
    crate::xlog_info!("core: ended with {code} after {} frames", FRAMES.load(Ordering::Relaxed));
    crate::log::flush();
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn the_structures_are_those_of_the_header() {
        assert_eq!((size_of::<Pad>(), offset_of!(Pad, sticks)), (16, 8));
        assert_eq!((size_of::<Pose>(), offset_of!(Pose, joints)), (336, 16));
        assert_eq!((size_of::<Host>(), offset_of!(Host, user), offset_of!(Host, picture)), (64, 8, 56));
        assert_eq!((size_of::<Start>(), offset_of!(Start, window), offset_of!(Start, save_dir)), (64, 8, 32));
        assert_eq!((offset_of!(Start, packages), offset_of!(Start, disc_count)), (40, 60));
        let header = include_str!("../../../cores/ucl_core.h").replace('\r', "");
        assert!(header.contains(&format!("#define UCL_CORE_ABI {ABI}\n")));
        assert!(header.contains(&format!("#define UCL_CORE_AGAIN {AGAIN}\n")));
        assert!(header.contains(&format!("#define UCL_PICTURE_MAX {}\n", kinect::picture::MAX_JPEG)));
    }

    #[test]
    fn an_empty_or_unknown_pad_slot_reads_as_not_connected() {
        let mut pad = Pad { connected: 9, ..Pad::default() };
        unsafe { on_pad(std::ptr::null_mut(), 4, &mut pad) };
        assert_eq!(pad.connected, 0);
    }
}

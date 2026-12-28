//! Xbox One ERA WinRT runtime shim (`vccorlib110.dll`, `combase.dll`, `etwplus.dll`).
//!
//! Only activates when a title imports an ERA-specific DLL (`d3d11_x.dll` or `vccorlib110.dll`),
//! leaving Xbox Series X|S (`d3d12_xs.dll`) and Xbox One GDK (`d3d12_x.dll`) titles completely
//! untouched.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{GetStockObject, UpdateWindow};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AdjustWindowRectEx, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW,
    GetClientRect, LoadCursorW, PeekMessageW, PostMessageW, PostQuitMessage, RegisterClassExW,
    SetTimer, SetWindowTextW, ShowWindow, TranslateMessage, WM_TIMER, CS_HREDRAW, CS_VREDRAW, CW_USEDEFAULT, IDC_ARROW, MSG,
    PM_REMOVE, SW_SHOW, WM_CLOSE, WM_DESTROY, WM_QUIT, WNDCLASSEXW, WS_OVERLAPPEDWINDOW,
    WS_VISIBLE,
};

use super::frame_rate::FrameRate;
use crate::util::{HRESULT, S_OK};

mod vccorlib;
pub use vccorlib::vccorlib_fallback_exports;

const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const REGDB_E_CLASSNOTREG: HRESULT = 0x8004_0154_u32 as i32;

static ERA_MODE: AtomicBool = AtomicBool::new(false);
static ERA_HWND: AtomicIsize = AtomicIsize::new(0);
static ERA_QUIT: AtomicBool = AtomicBool::new(false);
static DISPATCHER_PROCESS_SEEN: AtomicBool = AtomicBool::new(false);
static PENDING_DISPATCH_HANDLERS: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

pub fn set_era_mode(enabled: bool) {
    if enabled && !ERA_MODE.swap(true, Ordering::Relaxed) {
        crate::xlog_info!("era: Xbox One ERA WinRT mode active (XSX/GDK paths isolated)");
    }
}

pub fn is_era_mode() -> bool {
    ERA_MODE.load(Ordering::Relaxed)
}

pub fn era_hwnd() -> HWND {
    ERA_HWND.load(Ordering::Acquire) as HWND
}

// ---------------------------------------------------------------------------------------
// GUID & HSTRING helpers
// ---------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

impl Guid {
    pub const fn new(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> Self {
        Self { data1: d1, data2: d2, data3: d3, data4: d4 }
    }
}

impl std::fmt::Display for Guid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            self.data1,
            self.data2,
            self.data3,
            self.data4[0],
            self.data4[1],
            self.data4[2],
            self.data4[3],
            self.data4[4],
            self.data4[5],
            self.data4[6],
            self.data4[7]
        )
    }
}

pub const IID_IUNKNOWN: Guid = Guid::new(0x00000000, 0x0000, 0x0000, [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46]);
pub const IID_IINSPECTABLE: Guid = Guid::new(0xAF86E2E0, 0xB12D, 0x4C6A, [0x9C, 0x5A, 0xD7, 0xAA, 0x65, 0x10, 0x1E, 0x90]);
pub const IID_IACTIVATION_FACTORY: Guid = Guid::new(0x00000035, 0x0000, 0x0000, [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46]);
pub const IID_IAGILE_OBJECT: Guid = Guid::new(0x94EA2B94, 0xE9CC, 0x49E0, [0xC0, 0xFF, 0xEE, 0x64, 0xCA, 0x8F, 0x5B, 0x90]);
pub const IID_ICORE_APPLICATION: Guid = Guid::new(0x0AACF7A4, 0x5E1D, 0x49DF, [0x80, 0x34, 0xFB, 0x6A, 0x68, 0xBC, 0x5E, 0xD1]);
pub const IID_ICORE_APPLICATION_GPU_POLICY: Guid = Guid::new(0x42A6A529, 0x3CC6, 0x4867, [0xB5, 0xB7, 0x6D, 0x1F, 0xAF, 0x53, 0x25, 0xF9]);
pub const IID_ICORE_APPLICATION_RESOURCE_AVAIL: Guid = Guid::new(0x9FF3799E, 0x6E83, 0x468C, [0xA5, 0xB0, 0x50, 0x1C, 0xE6, 0xBB, 0x0F, 0xA1]);
pub const IID_ICORE_IMMERSIVE_APPLICATION: Guid = Guid::new(0x1ADA0E3E, 0xE4A2, 0x4123, [0xB4, 0x51, 0xDC, 0x96, 0xBF, 0x80, 0x04, 0x19]);
pub const IID_ICORE_APPLICATION_EXIT: Guid = Guid::new(0xCF86461D, 0x261E, 0x4B72, [0x9A, 0xCD, 0x44, 0xED, 0x2A, 0xCE, 0x6A, 0x29]);
pub const IID_ICORE_APPLICATION_VIEW: Guid = Guid::new(0x638BB2DB, 0x451D, 0x4661, [0xB0, 0x99, 0x41, 0x4F, 0x34, 0xFF, 0xB9, 0xF1]);
pub const IID_ICORE_WINDOW: Guid = Guid::new(0x79B9D5F2, 0x879E, 0x4B89, [0xB7, 0x98, 0x79, 0xE4, 0x75, 0x98, 0x03, 0x0C]);
pub const IID_ICORE_WINDOW_STATIC: Guid = Guid::new(0x4D239005, 0x3C2A, 0x41B1, [0x90, 0x22, 0x53, 0x6B, 0xB9, 0xCF, 0x93, 0xB1]);
pub const IID_ICORE_DISPATCHER: Guid = Guid::new(0x60DB2FA8, 0xB705, 0x4FDE, [0xA7, 0xD6, 0xEB, 0xBB, 0x18, 0x91, 0xD3, 0x9E]);
pub const IID_IACTIVATED_EVENT_ARGS: Guid = Guid::new(0xCF651713, 0xCD08, 0x4FD8, [0xB6, 0x97, 0xA2, 0x81, 0xB6, 0x54, 0x4E, 0x2E]);
pub const IID_ILAUNCH_ACTIVATED_EVENT_ARGS: Guid = Guid::new(0xFBC93E26, 0xA14A, 0x4B4F, [0x82, 0xB0, 0x33, 0xBE, 0xD9, 0x20, 0xAF, 0x52]);
pub const IID_IPACKAGE_STATICS: Guid = Guid::new(0x4E534BDF, 0x2960, 0x4878, [0x97, 0xA4, 0x96, 0x24, 0xDE, 0xB7, 0x2F, 0x2D]);
pub const IID_IPACKAGE: Guid = Guid::new(0x163C792F, 0xCB75, 0x413C, [0xBF, 0x23, 0xB1, 0xFE, 0x7B, 0x95, 0xD8, 0x25]);
pub const IID_IPACKAGE_ID: Guid = Guid::new(0x1ADB665E, 0x37C7, 0x4790, [0x99, 0x80, 0xDD, 0x7A, 0xE7, 0x4E, 0x8B, 0xB2]);
pub const IID_ISTORAGE_ITEM: Guid = Guid::new(0x4207A996, 0xCA2F, 0x42F7, [0xBD, 0xE8, 0x8B, 0x10, 0x45, 0x7A, 0x7F, 0x30]);
pub const IID_ISTORAGE_FOLDER: Guid = Guid::new(0x72D1CB78, 0xB3EF, 0x4F75, [0xA8, 0x0B, 0x6F, 0xD9, 0xDA, 0xE2, 0x94, 0x4B]);
const IID_IAPPLICATION_DATA_STATICS: Guid = Guid::new(0x5612147B, 0xE843, 0x45E3, [0x94, 0xD8, 0x06, 0x16, 0x9E, 0x3C, 0x8E, 0x17]);
const IID_IAPPLICATION_DATA: Guid = Guid::new(0xC3DA6FB7, 0xB744, 0x4B45, [0xB0, 0xB8, 0x22, 0x3A, 0x09, 0x38, 0xD0, 0xDC]);
pub const IID_INETWORK_INFORMATION_STATICS: Guid = Guid::new(0x5074F851, 0x950D, 0x4165, [0x9C, 0x15, 0x36, 0x56, 0x19, 0x48, 0x1E, 0xEA]);
pub const IID_ICORE_WINDOW_EVENT_ARGS: Guid = Guid::new(0x272B1EF3, 0xC633, 0x4DA5, [0xA2, 0x6C, 0xC6, 0xD0, 0xF5, 0x6B, 0x29, 0xDA]);
pub const IID_IVISIBILITY_CHANGED_EVENT_ARGS: Guid = Guid::new(0xBF9918EA, 0xD801, 0x4564, [0xA4, 0x95, 0xB1, 0xE8, 0x4F, 0x8A, 0xD0, 0x85]);
pub const IID_IWINDOW_ACTIVATED_EVENT_ARGS: Guid = Guid::new(0x179D65E7, 0x4658, 0x4CB6, [0xAA, 0x13, 0x41, 0xD0, 0x94, 0xEA, 0x25, 0x5E]);

pub type HString = *mut c_void;

type WindowsCreateStringFn =
    unsafe extern "system" fn(source: *const u16, length: u32, string: *mut HString) -> HRESULT;
type WindowsDeleteStringFn = unsafe extern "system" fn(string: HString) -> HRESULT;
type WindowsGetStringRawBufferFn =
    unsafe extern "system" fn(string: HString, length: *mut u32) -> *const u16;
type RoGetActivationFactoryFn = unsafe extern "system" fn(
    activatable_class_id: HString,
    iid: *const Guid,
    factory: *mut *mut c_void,
) -> HRESULT;
type RoActivateInstanceFn =
    unsafe extern "system" fn(activatable_class_id: HString, instance: *mut *mut c_void) -> HRESULT;

pub(super) unsafe fn combase_proc(name: &str) -> Option<usize> {
    let m = crate::resolver::system_module("combase.dll")?;
    let sym = crate::pe::ImportName::Name { hint: 0, name: name.into() };
    crate::resolver::system_proc_in(m, &sym)
}

unsafe fn real_windows_create_string(source: *const u16, length: u32, string: *mut HString) -> HRESULT {
    let Some(p) = combase_proc("WindowsCreateString") else { return E_FAIL; };
    let f: WindowsCreateStringFn = std::mem::transmute(p);
    f(source, length, string)
}

unsafe fn real_windows_delete_string(string: HString) -> HRESULT {
    if string.is_null() {
        return S_OK;
    }
    let Some(p) = combase_proc("WindowsDeleteString") else { return E_FAIL; };
    let f: WindowsDeleteStringFn = std::mem::transmute(p);
    f(string)
}

unsafe fn real_windows_get_string_raw_buffer(string: HString, length: *mut u32) -> *const u16 {
    let Some(p) = combase_proc("WindowsGetStringRawBuffer") else { return ptr::null(); };
    let f: WindowsGetStringRawBufferFn = std::mem::transmute(p);
    f(string, length)
}

unsafe fn real_ro_get_activation_factory(
    activatable_class_id: HString,
    iid: *const Guid,
    factory: *mut *mut c_void,
) -> HRESULT {
    let Some(p) = combase_proc("RoGetActivationFactory") else { return REGDB_E_CLASSNOTREG; };
    let f: RoGetActivationFactoryFn = std::mem::transmute(p);
    f(activatable_class_id, iid, factory)
}

unsafe fn real_ro_activate_instance(
    activatable_class_id: HString,
    instance: *mut *mut c_void,
) -> HRESULT {
    let Some(p) = combase_proc("RoActivateInstance") else { return REGDB_E_CLASSNOTREG; };
    let f: RoActivateInstanceFn = std::mem::transmute(p);
    f(activatable_class_id, instance)
}

pub unsafe fn make_hstring(s: &str) -> HString {
    let wide: Vec<u16> = s.encode_utf16().collect();
    let mut out: HString = ptr::null_mut();
    let _ = real_windows_create_string(wide.as_ptr(), wide.len() as u32, &mut out);
    out
}

pub unsafe fn delete_hstring(h: HString) {
    if !h.is_null() {
        let _ = real_windows_delete_string(h);
    }
}

pub unsafe fn hstring_to_string(h: HString) -> String {
    if h.is_null() {
        return String::new();
    }
    let mut len: u32 = 0;
    let p = real_windows_get_string_raw_buffer(h, &mut len);
    if p.is_null() || len == 0 {
        return String::new();
    }
    String::from_utf16_lossy(std::slice::from_raw_parts(p, len as usize))
}

unsafe fn pcwstr_to_string(p: *const u16) -> String {
    if p.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    while len < 1024 && *p.add(len) != 0 {
        len += 1;
    }
    String::from_utf16_lossy(std::slice::from_raw_parts(p, len))
}

// ---------------------------------------------------------------------------------------
// Win32 host window for ERA CoreWindow
// ---------------------------------------------------------------------------------------

unsafe extern "system" fn era_wndproc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if crate::hle::kbm::on_message(hwnd as *mut c_void, msg, wparam, lparam) {
        return 0;
    }
    match msg {
        WM_CLOSE => {
            crate::hle::kbm::release();
            ERA_QUIT.store(true, Ordering::Release);
            DestroyWindow(hwnd);
            0
        }
        WM_DESTROY => {
            crate::hle::kbm::release();
            ERA_QUIT.store(true, Ordering::Release);
            ERA_HWND.store(0, Ordering::Release);
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

pub fn pump_era_messages() {
    unsafe {
        if !DISPATCHER_PROCESS_SEEN.load(Ordering::Acquire) {
            dispatch_pending_run_async();
        }
        let mut msg: MSG = std::mem::zeroed();
        while PeekMessageW(&mut msg, ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
            if msg.message == WM_QUIT {
                ERA_QUIT.store(true, Ordering::Release);
                break;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

const ERA_TITLE: &str = "UCL (Xbox One ERA)";
const FPS_TIMER: usize = 0x5C1;
static PRESENTED: AtomicU64 = AtomicU64::new(0);

pub(super) fn note_present() {
    let frame = PRESENTED.fetch_add(1, Ordering::Relaxed) + 1;
    crate::stall_watch::note_frame(crate::stall_watch::Api::D3D11, frame);
}

pub fn presented() -> u64 {
    PRESENTED.load(Ordering::Relaxed)
}

fn era_caption(rate: &mut FrameRate, now: Instant, presented: u64) -> String {
    let fps = rate.sample(now, presented);
    format!("{ERA_TITLE} | {fps:.1} FPS")
}

pub fn ensure_era_window() -> HWND {
    let existing = ERA_HWND.load(Ordering::Acquire);
    if existing != 0 {
        return existing as HWND;
    }
    static WIN_INIT: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = WIN_INIT.lock().unwrap();
    let existing = ERA_HWND.load(Ordering::Acquire);
    if existing != 0 {
        return existing as HWND;
    }
    // Create the Win32 window on a dedicated UI thread running a real GetMessageW loop so the
    // window stays visible, focused, and responsive regardless of which thread calls Present().
    let (tx, rx) = std::sync::mpsc::sync_channel::<isize>(1);
    let _ = std::thread::Builder::new()
        .name("ucl-era-window".into())
        .spawn(move || unsafe {
            let hinst = GetModuleHandleW(ptr::null());
            let cls: Vec<u16> = "UclEraCoreWindow\0".encode_utf16().collect();
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(era_wndproc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: ptr::null_mut(),
                hCursor: LoadCursorW(ptr::null_mut(), IDC_ARROW),
                hbrBackground: GetStockObject(4), // BLACK_BRUSH
                lpszMenuName: ptr::null(),
                lpszClassName: cls.as_ptr(),
                hIconSm: ptr::null_mut(),
            };
            RegisterClassExW(&wc);

            let mut rc = windows_sys::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: 1280,
                bottom: 720,
            };
            let style = WS_OVERLAPPEDWINDOW | WS_VISIBLE;
            AdjustWindowRectEx(&mut rc, style, 0, 0);

            let title: Vec<u16> = ERA_TITLE.encode_utf16().chain([0]).collect();
            let hwnd = CreateWindowExW(
                0,
                cls.as_ptr(),
                title.as_ptr(),
                style,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                rc.right - rc.left,
                rc.bottom - rc.top,
                ptr::null_mut(),
                ptr::null_mut(),
                hinst,
                ptr::null(),
            );
            if !hwnd.is_null() {
                ShowWindow(hwnd, SW_SHOW);
                UpdateWindow(hwnd);
                ERA_HWND.store(hwnd as isize, Ordering::Release);
                crate::hle::kbm::attach(hwnd as *mut c_void);
                crate::xlog_info!("era: created CoreWindow HWND={:#x} (1280x720, dedicated UI thread)", hwnd as usize);
            }
            // Only the owner thread changes the caption. Under Wine, GDI updates can
            // paint a stale window surface over the swap chain.
            let mut rate = FrameRate::new(Instant::now(), PRESENTED.load(Ordering::Relaxed));
            let mut shown = String::new();
            if !hwnd.is_null() && !crate::util::under_wine() {
                SetTimer(hwnd, FPS_TIMER, 500, None);
            }
            let _ = tx.send(hwnd as isize);

            let mut msg: MSG = std::mem::zeroed();
            while windows_sys::Win32::UI::WindowsAndMessaging::GetMessageW(&mut msg, ptr::null_mut(), 0, 0) > 0 {
                if msg.hwnd == hwnd && msg.message == WM_TIMER && msg.wParam == FPS_TIMER {
                    let text = era_caption(&mut rate, Instant::now(), PRESENTED.load(Ordering::Relaxed));
                    if text != shown {
                        let wide: Vec<u16> = text.encode_utf16().chain([0]).collect();
                        if SetWindowTextW(hwnd, wide.as_ptr()) != 0 {
                            shown = text;
                        }
                    }
                    continue;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            ERA_QUIT.store(true, Ordering::Release);
            ERA_HWND.store(0, Ordering::Release);
            crate::hle::kbm::release();
            crate::xlog_info!("era: CoreWindow closed — exiting title process");
            // Brief grace period for any in-flight storage flush or title shutdown before exiting,
            // since console ERA titles typically never break out of their main loop on window close.
            std::thread::sleep(std::time::Duration::from_millis(150));
            std::process::exit(0);
        });
    rx.recv().unwrap_or(0) as HWND
}

// ---------------------------------------------------------------------------------------
// Guest IFrameworkViewSource / IFrameworkView callers
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct IFrameworkViewSourceVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    create_view: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct IFrameworkViewVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    initialize: unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT,
    set_window: unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT,
    load: unsafe extern "system" fn(*mut c_void, HString) -> HRESULT,
    run: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    uninitialize: unsafe extern "system" fn(*mut c_void) -> HRESULT,
}

// ---------------------------------------------------------------------------------------
// CoreDispatcher (ICoreDispatcher)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct CoreDispatcherVtbl {
    qi: unsafe extern "system" fn(*mut CoreDispatcherObj, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut CoreDispatcherObj) -> u32,
    release: unsafe extern "system" fn(*mut CoreDispatcherObj) -> u32,
    get_iids: unsafe extern "system" fn(*mut CoreDispatcherObj, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut CoreDispatcherObj, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut CoreDispatcherObj, *mut i32) -> HRESULT,
    get_has_thread_access: unsafe extern "system" fn(*mut CoreDispatcherObj, *mut u8) -> HRESULT,
    process_events: unsafe extern "system" fn(*mut CoreDispatcherObj, i32) -> HRESULT,
    run_async: unsafe extern "system" fn(*mut CoreDispatcherObj, i32, *mut c_void, *mut *mut c_void) -> HRESULT,
    run_idle_async: unsafe extern "system" fn(*mut CoreDispatcherObj, *mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct CoreDispatcherObj {
    vtbl: *const CoreDispatcherVtbl,
    refs: AtomicU32,
}

static CORE_DISPATCHER_VTBL: CoreDispatcherVtbl = CoreDispatcherVtbl {
    qi: disp_qi,
    add_ref: disp_add_ref,
    release: disp_release,
    get_iids: disp_get_iids,
    get_runtime_class_name: disp_get_class_name,
    get_trust_level: disp_get_trust,
    get_has_thread_access: disp_has_thread_access,
    process_events: disp_process_events,
    run_async: disp_run_async,
    run_idle_async: disp_run_idle_async,
};

fn new_core_dispatcher() -> *mut CoreDispatcherObj {
    Box::into_raw(Box::new(CoreDispatcherObj {
        vtbl: &CORE_DISPATCHER_VTBL,
        refs: AtomicU32::new(1),
    }))
}

unsafe extern "system" fn disp_qi(this: *mut CoreDispatcherObj, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_ICORE_DISPATCHER || g == IID_IAGILE_OBJECT {
        disp_add_ref(this);
        *ppv = this as *mut c_void;
        return S_OK;
    }
    crate::xlog_info!("era: CoreDispatcher::QI unknown {g}");
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn disp_add_ref(this: *mut CoreDispatcherObj) -> u32 {
    (*this).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn disp_release(this: *mut CoreDispatcherObj) -> u32 {
    let prev = (*this).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(Box::from_raw(this));
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn disp_get_iids(_: *mut CoreDispatcherObj, c: *mut u32, p: *mut *mut Guid) -> HRESULT {
    if !c.is_null() { *c = 0; }
    if !p.is_null() { *p = ptr::null_mut(); }
    S_OK
}

unsafe extern "system" fn disp_get_class_name(_: *mut CoreDispatcherObj, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.UI.Core.CoreDispatcher"); }
    S_OK
}

unsafe extern "system" fn disp_get_trust(_: *mut CoreDispatcherObj, t: *mut i32) -> HRESULT {
    if !t.is_null() { *t = 0; }
    S_OK
}

unsafe extern "system" fn disp_has_thread_access(_: *mut CoreDispatcherObj, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = 1; }
    S_OK
}

unsafe fn enqueue_dispatched_handler(handler: *mut c_void) {
    if handler.is_null() {
        return;
    }
    let vtbl = *(handler as *const *const usize);
    let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
        std::mem::transmute(*vtbl.add(1));
    add_ref(handler);
    PENDING_DISPATCH_HANDLERS.lock().unwrap().push(handler as usize);
}

unsafe fn dispatch_pending_run_async() {
    let handlers: Vec<usize> = {
        let mut q = PENDING_DISPATCH_HANDLERS.lock().unwrap();
        if q.is_empty() {
            return;
        }
        std::mem::take(&mut *q)
    };
    for raw in handlers {
        let h = raw as *mut c_void;
        let vtbl = *(h as *const *const usize);
        let invoke: unsafe extern "system" fn(*mut c_void) -> HRESULT =
            std::mem::transmute(*vtbl.add(3));
        let release: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(*vtbl.add(2));
        let _ = invoke(h);
        release(h);
    }
}

unsafe extern "system" fn disp_process_events(_: *mut CoreDispatcherObj, options: i32) -> HRESULT {
    // 0=ProcessOneAndAllPending, 1=ProcessOneIfPresent, 2=ProcessUntilQuit, 3=ProcessAllIfPresent
    DISPATCHER_PROCESS_SEEN.store(true, Ordering::Release);
    dispatch_pending_window_events();
    dispatch_pending_run_async();
    let mut msg: MSG = std::mem::zeroed();
    if options == 2 {
        while !ERA_QUIT.load(Ordering::Acquire) {
            dispatch_pending_window_events();
            dispatch_pending_run_async();
            while PeekMessageW(&mut msg, ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                if msg.message == WM_QUIT {
                    ERA_QUIT.store(true, Ordering::Release);
                    return S_OK;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            std::thread::sleep(std::time::Duration::from_millis(8));
        }
    } else {
        while PeekMessageW(&mut msg, ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
            if msg.message == WM_QUIT {
                ERA_QUIT.store(true, Ordering::Release);
                break;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if options == 1 {
                break;
            }
        }
    }
    S_OK
}

unsafe extern "system" fn disp_run_async(_: *mut CoreDispatcherObj, _: i32, handler: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    enqueue_dispatched_handler(handler);
    if !out.is_null() { *out = crate::hle::era_xbox::new_completed_async_action(); }
    S_OK
}

unsafe extern "system" fn disp_run_idle_async(_: *mut CoreDispatcherObj, handler: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    enqueue_dispatched_handler(handler);
    if !out.is_null() { *out = crate::hle::era_xbox::new_completed_async_action(); }
    S_OK
}

// ---------------------------------------------------------------------------------------
// CoreWindow (ICoreWindowEra — exact slot order from EraCoreWindow.h)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct RectF {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
}

#[repr(C)]
struct PointF {
    x: f32,
    y: f32,
}

#[repr(C)]
struct CoreWindowVtbl {
    qi: unsafe extern "system" fn(*mut CoreWindowObj, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut CoreWindowObj) -> u32,
    release: unsafe extern "system" fn(*mut CoreWindowObj) -> u32,
    get_iids: unsafe extern "system" fn(*mut CoreWindowObj, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut CoreWindowObj, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut CoreWindowObj, *mut i32) -> HRESULT,
    get_bounds: unsafe extern "system" fn(*mut CoreWindowObj, *mut RectF) -> HRESULT,
    get_dispatcher: unsafe extern "system" fn(*mut CoreWindowObj, *mut *mut c_void) -> HRESULT,
    get_is_input_enabled: unsafe extern "system" fn(*mut CoreWindowObj, *mut u8) -> HRESULT,
    set_is_input_enabled: unsafe extern "system" fn(*mut CoreWindowObj, u8) -> HRESULT,
    get_visible: unsafe extern "system" fn(*mut CoreWindowObj, *mut u8) -> HRESULT,
    activate: unsafe extern "system" fn(*mut CoreWindowObj) -> HRESULT,
    close: unsafe extern "system" fn(*mut CoreWindowObj) -> HRESULT,
    get_async_key_state: unsafe extern "system" fn(*mut CoreWindowObj, i32, *mut u32) -> HRESULT,
    get_key_state: unsafe extern "system" fn(*mut CoreWindowObj, i32, *mut u32) -> HRESULT,
    add_activated: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void, *mut i64) -> HRESULT,
    remove_activated: unsafe extern "system" fn(*mut CoreWindowObj, i64) -> HRESULT,
    add_character_received: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void, *mut i64) -> HRESULT,
    remove_character_received: unsafe extern "system" fn(*mut CoreWindowObj, i64) -> HRESULT,
    add_closed: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void, *mut i64) -> HRESULT,
    remove_closed: unsafe extern "system" fn(*mut CoreWindowObj, i64) -> HRESULT,
    add_input_enabled: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void, *mut i64) -> HRESULT,
    remove_input_enabled: unsafe extern "system" fn(*mut CoreWindowObj, i64) -> HRESULT,
    add_key_down: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void, *mut i64) -> HRESULT,
    remove_key_down: unsafe extern "system" fn(*mut CoreWindowObj, i64) -> HRESULT,
    add_key_up: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void, *mut i64) -> HRESULT,
    remove_key_up: unsafe extern "system" fn(*mut CoreWindowObj, i64) -> HRESULT,
    add_pointer_moved: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void, *mut i64) -> HRESULT,
    remove_pointer_moved: unsafe extern "system" fn(*mut CoreWindowObj, i64) -> HRESULT,
    add_pointer_entered: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void, *mut i64) -> HRESULT,
    remove_pointer_entered: unsafe extern "system" fn(*mut CoreWindowObj, i64) -> HRESULT,
    add_pointer_exited: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void, *mut i64) -> HRESULT,
    remove_pointer_exited: unsafe extern "system" fn(*mut CoreWindowObj, i64) -> HRESULT,
    add_size_changed: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void, *mut i64) -> HRESULT,
    remove_size_changed: unsafe extern "system" fn(*mut CoreWindowObj, i64) -> HRESULT,
    add_visibility_changed: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void, *mut i64) -> HRESULT,
    remove_visibility_changed: unsafe extern "system" fn(*mut CoreWindowObj, i64) -> HRESULT,
    add_pointer_wheel: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void, *mut i64) -> HRESULT,
    remove_pointer_wheel: unsafe extern "system" fn(*mut CoreWindowObj, i64) -> HRESULT,
    remove_pointer_pressed: unsafe extern "system" fn(*mut CoreWindowObj, i64) -> HRESULT,
    add_pointer_pressed: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void, *mut i64) -> HRESULT,
    remove_pointer_released: unsafe extern "system" fn(*mut CoreWindowObj, i64) -> HRESULT,
    add_pointer_released: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void, *mut i64) -> HRESULT,
    get_pointer_cursor: unsafe extern "system" fn(*mut CoreWindowObj, *mut *mut c_void) -> HRESULT,
    set_pointer_cursor: unsafe extern "system" fn(*mut CoreWindowObj, *mut c_void) -> HRESULT,
    get_pointer_position: unsafe extern "system" fn(*mut CoreWindowObj, *mut PointF) -> HRESULT,
}

#[repr(C)]
struct CoreWindowObj {
    vtbl: *const CoreWindowVtbl,
    refs: AtomicU32,
    dispatcher: *mut CoreDispatcherObj,
    next_token: AtomicU32,
    activated_handlers: std::sync::Mutex<Vec<(i64, usize)>>,
    visibility_handlers: std::sync::Mutex<Vec<(i64, usize)>>,
    pending_activate_events: AtomicBool,
}

static CORE_WINDOW_VTBL: CoreWindowVtbl = CoreWindowVtbl {
    qi: cw_qi,
    add_ref: cw_add_ref,
    release: cw_release,
    get_iids: cw_get_iids,
    get_runtime_class_name: cw_get_class_name,
    get_trust_level: cw_get_trust,
    get_bounds: cw_get_bounds,
    get_dispatcher: cw_get_dispatcher,
    get_is_input_enabled: cw_get_input_enabled,
    set_is_input_enabled: cw_set_input_enabled,
    get_visible: cw_get_visible,
    activate: cw_activate,
    close: cw_close,
    get_async_key_state: cw_get_key_state,
    get_key_state: cw_get_key_state,
    add_activated: cw_add_activated,
    remove_activated: cw_remove_activated,
    add_character_received: cw_add_event,
    remove_character_received: cw_remove_event,
    add_closed: cw_add_event,
    remove_closed: cw_remove_event,
    add_input_enabled: cw_add_event,
    remove_input_enabled: cw_remove_event,
    add_key_down: cw_add_event,
    remove_key_down: cw_remove_event,
    add_key_up: cw_add_event,
    remove_key_up: cw_remove_event,
    add_pointer_moved: cw_add_event,
    remove_pointer_moved: cw_remove_event,
    add_pointer_entered: cw_add_event,
    remove_pointer_entered: cw_remove_event,
    add_pointer_exited: cw_add_event,
    remove_pointer_exited: cw_remove_event,
    add_size_changed: cw_add_event,
    remove_size_changed: cw_remove_event,
    add_visibility_changed: cw_add_visibility_changed,
    remove_visibility_changed: cw_remove_visibility_changed,
    add_pointer_wheel: cw_add_event,
    remove_pointer_wheel: cw_remove_event,
    remove_pointer_pressed: cw_remove_event,
    add_pointer_pressed: cw_add_event,
    remove_pointer_released: cw_remove_event,
    add_pointer_released: cw_add_event,
    get_pointer_cursor: cw_get_pointer_cursor,
    set_pointer_cursor: cw_set_pointer_cursor,
    get_pointer_position: cw_get_pointer_position,
};

fn new_core_window() -> *mut CoreWindowObj {
    let _ = ensure_era_window();
    Box::into_raw(Box::new(CoreWindowObj {
        vtbl: &CORE_WINDOW_VTBL,
        refs: AtomicU32::new(1),
        dispatcher: new_core_dispatcher(),
        next_token: AtomicU32::new(1),
        activated_handlers: std::sync::Mutex::new(Vec::new()),
        visibility_handlers: std::sync::Mutex::new(Vec::new()),
        pending_activate_events: AtomicBool::new(false),
    }))
}

#[repr(C)]
struct VisibilityChangedArgsVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_visible: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    get_handled: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    put_handled: unsafe extern "system" fn(*mut c_void, u8) -> HRESULT,
}

#[repr(C)]
struct VisibilityChangedArgsObj {
    vtbl: *const VisibilityChangedArgsVtbl,
    refs: AtomicU32,
    visible: u8,
    handled: AtomicBool,
}

static VISIBILITY_ARGS_VTBL: VisibilityChangedArgsVtbl = VisibilityChangedArgsVtbl {
    qi: vis_args_qi,
    add_ref: vis_args_add_ref,
    release: vis_args_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: vis_args_class_name,
    get_trust_level: ca_get_trust,
    get_visible: vis_args_get_visible,
    get_handled: vis_args_get_handled,
    put_handled: vis_args_put_handled,
};

fn new_visibility_changed_args(visible: bool) -> *mut c_void {
    Box::into_raw(Box::new(VisibilityChangedArgsObj {
        vtbl: &VISIBILITY_ARGS_VTBL,
        refs: AtomicU32::new(1),
        visible: visible as u8,
        handled: AtomicBool::new(false),
    })) as *mut c_void
}

unsafe extern "system" fn vis_args_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN
        || g == IID_IINSPECTABLE
        || g == IID_IAGILE_OBJECT
        || g == IID_ICORE_WINDOW_EVENT_ARGS
        || g == IID_IVISIBILITY_CHANGED_EVENT_ARGS
    {
        vis_args_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn vis_args_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut VisibilityChangedArgsObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn vis_args_release(this: *mut c_void) -> u32 {
    let obj = this as *mut VisibilityChangedArgsObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn vis_args_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.UI.Core.VisibilityChangedEventArgs"); }
    S_OK
}
unsafe extern "system" fn vis_args_get_visible(this: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const VisibilityChangedArgsObj)).visible; }
    S_OK
}
unsafe extern "system" fn vis_args_get_handled(this: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() {
        *out = (*(this as *const VisibilityChangedArgsObj)).handled.load(Ordering::Relaxed) as u8;
    }
    S_OK
}
unsafe extern "system" fn vis_args_put_handled(this: *mut c_void, v: u8) -> HRESULT {
    (*(this as *const VisibilityChangedArgsObj)).handled.store(v != 0, Ordering::Relaxed);
    S_OK
}

#[repr(C)]
struct WindowActivatedArgsVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_window_activation_state: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_handled: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    put_handled: unsafe extern "system" fn(*mut c_void, u8) -> HRESULT,
}

#[repr(C)]
struct WindowActivatedArgsObj {
    vtbl: *const WindowActivatedArgsVtbl,
    refs: AtomicU32,
    state: i32,
    handled: AtomicBool,
}

static WINDOW_ACTIVATED_ARGS_VTBL: WindowActivatedArgsVtbl = WindowActivatedArgsVtbl {
    qi: act_args_qi,
    add_ref: act_args_add_ref,
    release: act_args_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: act_args_class_name,
    get_trust_level: ca_get_trust,
    get_window_activation_state: act_args_get_state,
    get_handled: act_args_get_handled,
    put_handled: act_args_put_handled,
};

fn new_window_activated_args(state: i32) -> *mut c_void {
    Box::into_raw(Box::new(WindowActivatedArgsObj {
        vtbl: &WINDOW_ACTIVATED_ARGS_VTBL,
        refs: AtomicU32::new(1),
        state,
        handled: AtomicBool::new(false),
    })) as *mut c_void
}

unsafe extern "system" fn act_args_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN
        || g == IID_IINSPECTABLE
        || g == IID_IAGILE_OBJECT
        || g == IID_ICORE_WINDOW_EVENT_ARGS
        || g == IID_IWINDOW_ACTIVATED_EVENT_ARGS
    {
        act_args_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn act_args_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut WindowActivatedArgsObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn act_args_release(this: *mut c_void) -> u32 {
    let obj = this as *mut WindowActivatedArgsObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn act_args_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.UI.Core.WindowActivatedEventArgs"); }
    S_OK
}
unsafe extern "system" fn act_args_get_state(this: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const WindowActivatedArgsObj)).state; }
    S_OK
}
unsafe extern "system" fn act_args_get_handled(this: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() {
        *out = (*(this as *const WindowActivatedArgsObj)).handled.load(Ordering::Relaxed) as u8;
    }
    S_OK
}
unsafe extern "system" fn act_args_put_handled(this: *mut c_void, v: u8) -> HRESULT {
    (*(this as *const WindowActivatedArgsObj)).handled.store(v != 0, Ordering::Relaxed);
    S_OK
}

unsafe fn com_handler_add_ref(handler: *mut c_void) {
    if !handler.is_null() {
        let vtbl = *(handler as *const *const unsafe extern "system" fn(*mut c_void) -> u32);
        (*vtbl.add(1))(handler);
    }
}

unsafe fn com_handler_release(handler: *mut c_void) {
    if !handler.is_null() {
        let vtbl = *(handler as *const *const unsafe extern "system" fn(*mut c_void) -> u32);
        (*vtbl.add(2))(handler);
    }
}

unsafe extern "system" fn cw_qi(this: *mut CoreWindowObj, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_ICORE_WINDOW || g == IID_IAGILE_OBJECT {
        cw_add_ref(this);
        *ppv = this as *mut c_void;
        return S_OK;
    }
    crate::xlog_info!("era: CoreWindow::QI unknown {g}");
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn cw_add_ref(this: *mut CoreWindowObj) -> u32 {
    (*this).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn cw_release(this: *mut CoreWindowObj) -> u32 {
    let prev = (*this).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        let act: Vec<usize> = (*this).activated_handlers.lock().unwrap().drain(..).map(|(_, p)| p).collect();
        let vis: Vec<usize> = (*this).visibility_handlers.lock().unwrap().drain(..).map(|(_, p)| p).collect();
        for p in act.into_iter().chain(vis) {
            com_handler_release(p as *mut c_void);
        }
        disp_release((*this).dispatcher);
        drop(Box::from_raw(this));
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn cw_get_iids(_: *mut CoreWindowObj, c: *mut u32, p: *mut *mut Guid) -> HRESULT {
    if !c.is_null() { *c = 0; }
    if !p.is_null() { *p = ptr::null_mut(); }
    S_OK
}

unsafe extern "system" fn cw_get_class_name(_: *mut CoreWindowObj, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.UI.Core.CoreWindow"); }
    S_OK
}

unsafe extern "system" fn cw_get_trust(_: *mut CoreWindowObj, t: *mut i32) -> HRESULT {
    if !t.is_null() { *t = 0; }
    S_OK
}

unsafe extern "system" fn cw_get_bounds(_: *mut CoreWindowObj, r: *mut RectF) -> HRESULT {
    if !r.is_null() {
        let hwnd = era_hwnd();
        let mut rc = windows_sys::Win32::Foundation::RECT { left: 0, top: 0, right: 1280, bottom: 720 };
        if !hwnd.is_null() {
            let _ = GetClientRect(hwnd, &mut rc);
        }
        *r = RectF {
            x: 0.0,
            y: 0.0,
            width: (rc.right - rc.left).max(1) as f32,
            height: (rc.bottom - rc.top).max(1) as f32,
        };
    }
    S_OK
}

unsafe extern "system" fn cw_get_dispatcher(this: *mut CoreWindowObj, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    disp_add_ref((*this).dispatcher);
    *out = (*this).dispatcher as *mut c_void;
    S_OK
}

unsafe extern "system" fn cw_get_input_enabled(_: *mut CoreWindowObj, v: *mut u8) -> HRESULT {
    if !v.is_null() { *v = 1; }
    S_OK
}

unsafe extern "system" fn cw_set_input_enabled(_: *mut CoreWindowObj, _: u8) -> HRESULT { S_OK }

unsafe extern "system" fn cw_get_visible(_: *mut CoreWindowObj, v: *mut u8) -> HRESULT {
    if !v.is_null() { *v = 1; }
    S_OK
}

unsafe fn dispatch_pending_window_events() {
    let this = CURRENT_WINDOW.load(Ordering::Acquire) as *mut CoreWindowObj;
    if this.is_null() {
        return;
    }
    if !(*this).pending_activate_events.swap(false, Ordering::AcqRel) {
        return;
    }
    let vis_handlers: Vec<*mut c_void> = {
        let guard = (*this).visibility_handlers.lock().unwrap();
        guard
            .iter()
            .map(|&(_, addr)| {
                let p = addr as *mut c_void;
                com_handler_add_ref(p);
                p
            })
            .collect()
    };
    let act_handlers: Vec<*mut c_void> = {
        let guard = (*this).activated_handlers.lock().unwrap();
        guard
            .iter()
            .map(|&(_, addr)| {
                let p = addr as *mut c_void;
                com_handler_add_ref(p);
                p
            })
            .collect()
    };
    if !vis_handlers.is_empty() || !act_handlers.is_empty() {
        crate::xlog_info!(
            "era: CoreDispatcher::ProcessEvents firing {} visibility + {} activated handler(s)",
            vis_handlers.len(),
            act_handlers.len()
        );
    }
    if !vis_handlers.is_empty() {
        let args = new_visibility_changed_args(true);
        for handler in vis_handlers {
            let vtbl = *(handler as *const *const unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT);
            let _ = (*vtbl.add(3))(handler, this as *mut c_void, args);
            com_handler_release(handler);
        }
        vis_args_release(args);
    }
    if !act_handlers.is_empty() {
        // CoreWindowActivationState::CodeActivated = 0
        let args = new_window_activated_args(0);
        for handler in act_handlers {
            let vtbl = *(handler as *const *const unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT);
            let _ = (*vtbl.add(3))(handler, this as *mut c_void, args);
            com_handler_release(handler);
        }
        act_args_release(args);
    }
}

unsafe extern "system" fn cw_activate(this: *mut CoreWindowObj) -> HRESULT {
    let hwnd = ensure_era_window();
    if !hwnd.is_null() {
        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);
    }
    // Queue VisibilityChanged + Activated for delivery during CoreDispatcher::ProcessEvents,
    // matching WinRT's message-loop dispatch order so titles finish Run() setup first.
    (*this).pending_activate_events.store(true, Ordering::Release);
    S_OK
}

unsafe extern "system" fn cw_close(_: *mut CoreWindowObj) -> HRESULT {
    ERA_QUIT.store(true, Ordering::Release);
    let hwnd = era_hwnd();
    if !hwnd.is_null() {
        PostMessageW(hwnd, WM_CLOSE, 0, 0);
    }
    S_OK
}

unsafe extern "system" fn cw_get_key_state(_: *mut CoreWindowObj, _: i32, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = 0; }
    S_OK
}

unsafe extern "system" fn cw_add_activated(this: *mut CoreWindowObj, handler: *mut c_void, tok: *mut i64) -> HRESULT {
    let token = (*this).next_token.fetch_add(1, Ordering::Relaxed) as i64;
    if !handler.is_null() {
        com_handler_add_ref(handler);
        (*this).activated_handlers.lock().unwrap().push((token, handler as usize));
    }
    if !tok.is_null() {
        *tok = token;
    }
    S_OK
}

unsafe extern "system" fn cw_remove_activated(this: *mut CoreWindowObj, token: i64) -> HRESULT {
    let mut removed = Vec::new();
    {
        let mut guard = (*this).activated_handlers.lock().unwrap();
        guard.retain(|&(t, addr)| {
            if t == token {
                removed.push(addr);
                false
            } else {
                true
            }
        });
    }
    for addr in removed {
        com_handler_release(addr as *mut c_void);
    }
    S_OK
}

unsafe extern "system" fn cw_add_visibility_changed(this: *mut CoreWindowObj, handler: *mut c_void, tok: *mut i64) -> HRESULT {
    let token = (*this).next_token.fetch_add(1, Ordering::Relaxed) as i64;
    if !handler.is_null() {
        com_handler_add_ref(handler);
        (*this).visibility_handlers.lock().unwrap().push((token, handler as usize));
    }
    if !tok.is_null() {
        *tok = token;
    }
    S_OK
}

unsafe extern "system" fn cw_remove_visibility_changed(this: *mut CoreWindowObj, token: i64) -> HRESULT {
    let mut removed = Vec::new();
    {
        let mut guard = (*this).visibility_handlers.lock().unwrap();
        guard.retain(|&(t, addr)| {
            if t == token {
                removed.push(addr);
                false
            } else {
                true
            }
        });
    }
    for addr in removed {
        com_handler_release(addr as *mut c_void);
    }
    S_OK
}

unsafe extern "system" fn cw_add_event(this: *mut CoreWindowObj, _: *mut c_void, tok: *mut i64) -> HRESULT {
    if !tok.is_null() {
        *tok = (*this).next_token.fetch_add(1, Ordering::Relaxed) as i64;
    }
    S_OK
}

unsafe extern "system" fn cw_remove_event(_: *mut CoreWindowObj, _: i64) -> HRESULT { S_OK }

unsafe extern "system" fn cw_get_pointer_cursor(_: *mut CoreWindowObj, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = ptr::null_mut(); }
    S_OK
}

unsafe extern "system" fn cw_set_pointer_cursor(_: *mut CoreWindowObj, _: *mut c_void) -> HRESULT { S_OK }

unsafe extern "system" fn cw_get_pointer_position(_: *mut CoreWindowObj, out: *mut PointF) -> HRESULT {
    if !out.is_null() { *out = PointF { x: 0.0, y: 0.0 }; }
    S_OK
}

// ---------------------------------------------------------------------------------------
// CoreApplicationView (ICoreApplicationView)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct CoreAppViewVtbl {
    qi: unsafe extern "system" fn(*mut CoreAppViewObj, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut CoreAppViewObj) -> u32,
    release: unsafe extern "system" fn(*mut CoreAppViewObj) -> u32,
    get_iids: unsafe extern "system" fn(*mut CoreAppViewObj, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut CoreAppViewObj, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut CoreAppViewObj, *mut i32) -> HRESULT,
    get_core_window: unsafe extern "system" fn(*mut CoreAppViewObj, *mut *mut c_void) -> HRESULT,
    add_activated: unsafe extern "system" fn(*mut CoreAppViewObj, *mut c_void, *mut i64) -> HRESULT,
    remove_activated: unsafe extern "system" fn(*mut CoreAppViewObj, i64) -> HRESULT,
    get_is_main: unsafe extern "system" fn(*mut CoreAppViewObj, *mut u8) -> HRESULT,
    get_is_hosted: unsafe extern "system" fn(*mut CoreAppViewObj, *mut u8) -> HRESULT,
}

#[repr(C)]
struct CoreAppViewObj {
    vtbl: *const CoreAppViewVtbl,
    refs: AtomicU32,
    window: *mut CoreWindowObj,
    activated_handler: std::sync::Mutex<Option<usize>>,
    next_token: AtomicU32,
}

static CORE_APP_VIEW_VTBL: CoreAppViewVtbl = CoreAppViewVtbl {
    qi: cav_qi,
    add_ref: cav_add_ref,
    release: cav_release,
    get_iids: cav_get_iids,
    get_runtime_class_name: cav_get_class_name,
    get_trust_level: cav_get_trust,
    get_core_window: cav_get_core_window,
    add_activated: cav_add_activated,
    remove_activated: cav_remove_activated,
    get_is_main: cav_get_is_main,
    get_is_hosted: cav_get_is_hosted,
};

fn new_core_app_view(window: *mut CoreWindowObj) -> *mut CoreAppViewObj {
    unsafe { cw_add_ref(window); }
    Box::into_raw(Box::new(CoreAppViewObj {
        vtbl: &CORE_APP_VIEW_VTBL,
        refs: AtomicU32::new(1),
        window,
        activated_handler: std::sync::Mutex::new(None),
        next_token: AtomicU32::new(1),
    }))
}

unsafe extern "system" fn cav_qi(this: *mut CoreAppViewObj, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_ICORE_APPLICATION_VIEW || g == IID_IAGILE_OBJECT {
        cav_add_ref(this);
        *ppv = this as *mut c_void;
        return S_OK;
    }
    crate::xlog_info!("era: CoreApplicationView::QI unknown {g}");
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn cav_add_ref(this: *mut CoreAppViewObj) -> u32 {
    (*this).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn cav_release(this: *mut CoreAppViewObj) -> u32 {
    let prev = (*this).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        cw_release((*this).window);
        drop(Box::from_raw(this));
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn cav_get_iids(_: *mut CoreAppViewObj, c: *mut u32, p: *mut *mut Guid) -> HRESULT {
    if !c.is_null() { *c = 0; }
    if !p.is_null() { *p = ptr::null_mut(); }
    S_OK
}

unsafe extern "system" fn cav_get_class_name(_: *mut CoreAppViewObj, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.ApplicationModel.Core.CoreApplicationView"); }
    S_OK
}

unsafe extern "system" fn cav_get_trust(_: *mut CoreAppViewObj, t: *mut i32) -> HRESULT {
    if !t.is_null() { *t = 0; }
    S_OK
}

unsafe extern "system" fn cav_get_core_window(this: *mut CoreAppViewObj, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    cw_add_ref((*this).window);
    *out = (*this).window as *mut c_void;
    S_OK
}

unsafe extern "system" fn cav_add_activated(this: *mut CoreAppViewObj, handler: *mut c_void, tok: *mut i64) -> HRESULT {
    if !handler.is_null() {
        let vtbl = *(handler as *const *const unsafe extern "system" fn(*mut c_void) -> u32);
        let add_ref = *vtbl.add(1);
        add_ref(handler);
        *(*this).activated_handler.lock().unwrap() = Some(handler as usize);
    }
    if !tok.is_null() {
        *tok = (*this).next_token.fetch_add(1, Ordering::Relaxed) as i64;
    }
    S_OK
}

unsafe extern "system" fn cav_remove_activated(this: *mut CoreAppViewObj, _: i64) -> HRESULT {
    *(*this).activated_handler.lock().unwrap() = None;
    S_OK
}

unsafe extern "system" fn cav_get_is_main(_: *mut CoreAppViewObj, v: *mut u8) -> HRESULT {
    if !v.is_null() { *v = 1; }
    S_OK
}

unsafe extern "system" fn cav_get_is_hosted(_: *mut CoreAppViewObj, v: *mut u8) -> HRESULT {
    if !v.is_null() { *v = 0; }
    S_OK
}

// ---------------------------------------------------------------------------------------
// CoreApplication (multi-interface COM object: ICoreApplication, GpuPolicy, ResourceAvail,
// CoreImmersiveApplication, CoreApplicationExit, IActivationFactory)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct CoreAppVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_id: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    add_suspending: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_suspending: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    add_resuming: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_resuming: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    get_properties: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_current_view: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    run: unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT,
    run_with_factories: unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT,
}

#[repr(C)]
struct CoreAppGpuPolicyVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_disable_kinect_gpu_res: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    set_disable_kinect_gpu_res: unsafe extern "system" fn(*mut c_void, u8) -> HRESULT,
}

#[repr(C)]
struct CoreAppResourceAvailVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_resource_availability: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    add_changed: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_changed: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
}

#[repr(C)]
struct CoreAppExitVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    exit_app: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    add_exiting: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_exiting: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
}

#[repr(C)]
struct CoreImmersiveAppVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_main_view: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct CoreAppSingleton {
    vtbl_app: *const CoreAppVtbl,
    vtbl_gpu: *const CoreAppGpuPolicyVtbl,
    vtbl_res: *const CoreAppResourceAvailVtbl,
    vtbl_exit: *const CoreAppExitVtbl,
    vtbl_imm: *const CoreImmersiveAppVtbl,
    disable_kinect_gpu_res: AtomicBool,
}

unsafe impl Sync for CoreAppSingleton {}

static CORE_APP_VTBL: CoreAppVtbl = CoreAppVtbl {
    qi: ca_qi_primary,
    add_ref: ca_add_ref,
    release: ca_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: ca_get_class_name,
    get_trust_level: ca_get_trust,
    get_id: ca_get_id,
    add_suspending: ca_add_event,
    remove_suspending: ca_remove_event,
    add_resuming: ca_add_event,
    remove_resuming: ca_remove_event,
    get_properties: ca_get_properties,
    get_current_view: ca_get_current_view,
    run: ca_run,
    run_with_factories: ca_run_with_factories,
};

static CORE_APP_GPU_VTBL: CoreAppGpuPolicyVtbl = CoreAppGpuPolicyVtbl {
    qi: ca_qi_primary,
    add_ref: ca_add_ref,
    release: ca_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: ca_get_class_name,
    get_trust_level: ca_get_trust,
    get_disable_kinect_gpu_res: ca_get_disable_kinect_gpu,
    set_disable_kinect_gpu_res: ca_set_disable_kinect_gpu,
};

static CORE_APP_RES_VTBL: CoreAppResourceAvailVtbl = CoreAppResourceAvailVtbl {
    qi: ca_qi_primary,
    add_ref: ca_add_ref,
    release: ca_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: ca_get_class_name,
    get_trust_level: ca_get_trust,
    get_resource_availability: ca_get_res_avail,
    add_changed: ca_add_event,
    remove_changed: ca_remove_event,
};

static CORE_APP_EXIT_VTBL: CoreAppExitVtbl = CoreAppExitVtbl {
    qi: ca_qi_primary,
    add_ref: ca_add_ref,
    release: ca_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: ca_get_class_name,
    get_trust_level: ca_get_trust,
    exit_app: ca_exit,
    add_exiting: ca_add_event,
    remove_exiting: ca_remove_event,
};

static CORE_APP_IMM_VTBL: CoreImmersiveAppVtbl = CoreImmersiveAppVtbl {
    qi: ca_qi_primary,
    add_ref: ca_add_ref,
    release: ca_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: ca_get_class_name,
    get_trust_level: ca_get_trust,
    get_main_view: ca_get_current_view,
};

static CORE_APP_SINGLETON: CoreAppSingleton = CoreAppSingleton {
    vtbl_app: &CORE_APP_VTBL,
    vtbl_gpu: &CORE_APP_GPU_VTBL,
    vtbl_res: &CORE_APP_RES_VTBL,
    vtbl_exit: &CORE_APP_EXIT_VTBL,
    vtbl_imm: &CORE_APP_IMM_VTBL,
    disable_kinect_gpu_res: AtomicBool::new(false),
};

static CURRENT_VIEW: AtomicIsize = AtomicIsize::new(0);
static CURRENT_WINDOW: AtomicIsize = AtomicIsize::new(0);

fn get_or_create_current_window() -> *mut CoreWindowObj {
    let p = CURRENT_WINDOW.load(Ordering::Acquire);
    if p != 0 {
        return p as *mut CoreWindowObj;
    }
    let w = new_core_window();
    CURRENT_WINDOW.store(w as isize, Ordering::Release);
    w
}

fn get_or_create_current_view() -> *mut CoreAppViewObj {
    let p = CURRENT_VIEW.load(Ordering::Acquire);
    if p != 0 {
        return p as *mut CoreAppViewObj;
    }
    let w = get_or_create_current_window();
    let v = new_core_app_view(w);
    CURRENT_VIEW.store(v as isize, Ordering::Release);
    v
}

unsafe fn query_core_application(riid: &Guid, ppv: *mut *mut c_void) -> HRESULT {
    let base = &CORE_APP_SINGLETON as *const CoreAppSingleton;
    if *riid == IID_IUNKNOWN || *riid == IID_IINSPECTABLE || *riid == IID_ICORE_APPLICATION || *riid == IID_IACTIVATION_FACTORY || *riid == IID_IAGILE_OBJECT {
        *ppv = (&(*base).vtbl_app as *const *const CoreAppVtbl) as *mut c_void;
        return S_OK;
    }
    if *riid == IID_ICORE_APPLICATION_GPU_POLICY {
        *ppv = (&(*base).vtbl_gpu as *const *const CoreAppGpuPolicyVtbl) as *mut c_void;
        return S_OK;
    }
    if *riid == IID_ICORE_APPLICATION_RESOURCE_AVAIL {
        *ppv = (&(*base).vtbl_res as *const *const CoreAppResourceAvailVtbl) as *mut c_void;
        return S_OK;
    }
    if *riid == IID_ICORE_APPLICATION_EXIT {
        *ppv = (&(*base).vtbl_exit as *const *const CoreAppExitVtbl) as *mut c_void;
        return S_OK;
    }
    if *riid == IID_ICORE_IMMERSIVE_APPLICATION {
        *ppv = (&(*base).vtbl_imm as *const *const CoreImmersiveAppVtbl) as *mut c_void;
        return S_OK;
    }
    crate::xlog_info!("era: CoreApplication::QI unknown {riid}");
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn ca_qi_primary(_: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    query_core_application(&*riid, ppv)
}
unsafe extern "system" fn ca_add_ref(_: *mut c_void) -> u32 { 2 }
unsafe extern "system" fn ca_release(_: *mut c_void) -> u32 { 1 }
unsafe extern "system" fn ca_get_iids(_: *mut c_void, c: *mut u32, p: *mut *mut Guid) -> HRESULT {
    if !c.is_null() { *c = 0; }
    if !p.is_null() { *p = ptr::null_mut(); }
    S_OK
}
unsafe extern "system" fn ca_get_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.ApplicationModel.Core.CoreApplication"); }
    S_OK
}
unsafe extern "system" fn ca_get_trust(_: *mut c_void, t: *mut i32) -> HRESULT {
    if !t.is_null() { *t = 0; }
    S_OK
}
unsafe extern "system" fn ca_get_id(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring("Title.App"); }
    S_OK
}
unsafe extern "system" fn ca_add_event(_: *mut c_void, _: *mut c_void, tok: *mut i64) -> HRESULT {
    if !tok.is_null() { *tok = 1; }
    S_OK
}
unsafe extern "system" fn ca_remove_event(_: *mut c_void, _: i64) -> HRESULT { S_OK }
unsafe extern "system" fn ca_get_properties(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = ptr::null_mut(); }
    E_NOTIMPL
}
unsafe extern "system" fn ca_get_current_view(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let v = get_or_create_current_view();
    cav_add_ref(v);
    *out = v as *mut c_void;
    S_OK
}

/// Drives the standard WinRT IFrameworkViewSource -> IFrameworkView lifecycle synchronously on
/// the title's main thread, backed by our Win32 CoreWindow.
unsafe extern "system" fn ca_run(_: *mut c_void, view_source: *mut c_void) -> HRESULT {
    if view_source.is_null() {
        return E_POINTER;
    }
    crate::xlog_info!("era: CoreApplication::Run(viewSource={:#x})", view_source as usize);
    let src_vtbl = *(view_source as *const *const IFrameworkViewSourceVtbl);
    let mut view: *mut c_void = ptr::null_mut();
    let hr = ((*src_vtbl).create_view)(view_source, &mut view);
    crate::xlog_info!("era: CreateView -> hr={:#x} view={:#x}", hr as u32, view as usize);
    if hr < 0 || view.is_null() {
        return hr;
    }

    let view_vtbl = *(view as *const *const IFrameworkViewVtbl);
    let core_view = get_or_create_current_view();
    let core_win = get_or_create_current_window();

    crate::xlog_info!("era: IFrameworkView::Initialize");
    let hr = ((*view_vtbl).initialize)(view, core_view as *mut c_void);
    crate::xlog_info!("era: IFrameworkView::Initialize -> hr={:#x}", hr as u32);
    if hr < 0 {
        return hr;
    }

    crate::xlog_info!("era: IFrameworkView::SetWindow");
    let hr = ((*view_vtbl).set_window)(view, core_win as *mut c_void);
    crate::xlog_info!("era: IFrameworkView::SetWindow -> hr={:#x}", hr as u32);
    if hr < 0 {
        return hr;
    }

    let entry = make_hstring("Title.App");
    crate::xlog_info!("era: IFrameworkView::Load");
    let hr = ((*view_vtbl).load)(view, entry);
    crate::xlog_info!("era: IFrameworkView::Load -> hr={:#x}", hr as u32);
    if hr < 0 {
        return hr;
    }

    // Fire CoreApplicationView::Activated if the title registered a handler
    if let Some(handler_addr) = *(*core_view).activated_handler.lock().unwrap() {
        let handler = handler_addr as *mut c_void;
        let h_vtbl = *(handler as *const *const unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT);
        let invoke = *h_vtbl.add(3);
        let args = new_launch_activated_event_args();
        crate::xlog_info!("era: firing CoreApplicationView::Activated handler");
        let _ = invoke(handler, core_view as *mut c_void, args as *mut c_void);
        lae_release(args as *mut c_void);
    }

    crate::xlog_info!("era: IFrameworkView::Run");
    let hr = ((*view_vtbl).run)(view);
    crate::xlog_info!("era: IFrameworkView::Run returned hr={:#x}", hr as u32);
    let _ = ((*view_vtbl).uninitialize)(view);
    let _ = ((*view_vtbl).release)(view);
    hr
}

unsafe extern "system" fn ca_run_with_factories(_: *mut c_void, _: *mut c_void) -> HRESULT {
    E_NOTIMPL
}
unsafe extern "system" fn ca_get_disable_kinect_gpu(_: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() {
        *out = CORE_APP_SINGLETON.disable_kinect_gpu_res.load(Ordering::Relaxed) as u8;
    }
    S_OK
}
unsafe extern "system" fn ca_set_disable_kinect_gpu(_: *mut c_void, val: u8) -> HRESULT {
    CORE_APP_SINGLETON.disable_kinect_gpu_res.store(val != 0, Ordering::Relaxed);
    S_OK
}
unsafe extern "system" fn ca_get_res_avail(_: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = 0; } // ResourceAvailability_Full
    S_OK
}
unsafe extern "system" fn ca_exit(_: *mut c_void) -> HRESULT {
    ERA_QUIT.store(true, Ordering::Release);
    let hwnd = era_hwnd();
    if !hwnd.is_null() {
        PostMessageW(hwnd, WM_CLOSE, 0, 0);
    }
    S_OK
}

// ---------------------------------------------------------------------------------------
// LaunchActivatedEventArgs (IActivatedEventArgs + ILaunchActivatedEventArgs)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct ActivatedEventArgsVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_kind: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_previous_execution_state: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_splash_screen: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct LaunchActivatedEventArgsVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_arguments: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_tile_id: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
}

#[repr(C)]
struct LaunchActivatedObj {
    vtbl_act: *const ActivatedEventArgsVtbl,
    vtbl_launch: *const LaunchActivatedEventArgsVtbl,
    refs: AtomicU32,
}

static ACTIVATED_ARGS_VTBL: ActivatedEventArgsVtbl = ActivatedEventArgsVtbl {
    qi: lae_qi,
    add_ref: lae_add_ref,
    release: lae_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: lae_class_name,
    get_trust_level: ca_get_trust,
    get_kind: lae_get_kind,
    get_previous_execution_state: lae_get_prev_state,
    get_splash_screen: lae_get_splash,
};

static LAUNCH_ARGS_VTBL: LaunchActivatedEventArgsVtbl = LaunchActivatedEventArgsVtbl {
    qi: lae_launch_qi,
    add_ref: lae_launch_add_ref,
    release: lae_launch_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: lae_class_name,
    get_trust_level: ca_get_trust,
    get_arguments: lae_get_arguments,
    get_tile_id: lae_get_tile_id,
};

fn new_launch_activated_event_args() -> *mut LaunchActivatedObj {
    Box::into_raw(Box::new(LaunchActivatedObj {
        vtbl_act: &ACTIVATED_ARGS_VTBL,
        vtbl_launch: &LAUNCH_ARGS_VTBL,
        refs: AtomicU32::new(1),
    }))
}

unsafe fn lae_from_launch(this: *mut c_void) -> *mut LaunchActivatedObj {
    (this as *mut u8).sub(std::mem::offset_of!(LaunchActivatedObj, vtbl_launch)) as *mut LaunchActivatedObj
}

unsafe extern "system" fn lae_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let obj = this as *mut LaunchActivatedObj;
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IACTIVATED_EVENT_ARGS || g == IID_IAGILE_OBJECT {
        lae_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    if g == IID_ILAUNCH_ACTIVATED_EVENT_ARGS {
        lae_add_ref(this);
        *ppv = &mut (*obj).vtbl_launch as *mut *const LaunchActivatedEventArgsVtbl as *mut c_void;
        return S_OK;
    }
    crate::xlog_info!("era: LaunchActivatedEventArgs::QI unknown {g}");
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn lae_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut LaunchActivatedObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn lae_release(this: *mut c_void) -> u32 {
    let obj = this as *mut LaunchActivatedObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn lae_launch_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    lae_qi(lae_from_launch(this) as *mut c_void, riid, ppv)
}
unsafe extern "system" fn lae_launch_add_ref(this: *mut c_void) -> u32 {
    lae_add_ref(lae_from_launch(this) as *mut c_void)
}
unsafe extern "system" fn lae_launch_release(this: *mut c_void) -> u32 {
    lae_release(lae_from_launch(this) as *mut c_void)
}
unsafe extern "system" fn lae_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.ApplicationModel.Activation.LaunchActivatedEventArgs"); }
    S_OK
}
unsafe extern "system" fn lae_get_kind(_: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = 0; } // ActivationKind::Launch
    S_OK
}
unsafe extern "system" fn lae_get_prev_state(_: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = 0; } // NotRunning
    S_OK
}
unsafe extern "system" fn lae_get_splash(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = ptr::null_mut(); }
    S_OK
}
unsafe extern "system" fn lae_get_arguments(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring(""); }
    S_OK
}
unsafe extern "system" fn lae_get_tile_id(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring("Title.App"); }
    S_OK
}

// ---------------------------------------------------------------------------------------
// CoreWindowStatics (ICoreWindowStatic::GetForCurrentThread)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct CoreWindowStaticVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_for_current_thread: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct CoreWindowStaticObj {
    vtbl: *const CoreWindowStaticVtbl,
}
unsafe impl Sync for CoreWindowStaticObj {}

static CORE_WIN_STATIC_VTBL: CoreWindowStaticVtbl = CoreWindowStaticVtbl {
    qi: cws_qi,
    add_ref: ca_add_ref,
    release: ca_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: ca_get_class_name,
    get_trust_level: ca_get_trust,
    get_for_current_thread: cws_get_for_current_thread,
};

static CORE_WIN_STATIC: CoreWindowStaticObj = CoreWindowStaticObj { vtbl: &CORE_WIN_STATIC_VTBL };

unsafe extern "system" fn cws_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_ICORE_WINDOW_STATIC || g == IID_IACTIVATION_FACTORY || g == IID_IAGILE_OBJECT {
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn cws_get_for_current_thread(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let w = get_or_create_current_window();
    cw_add_ref(w);
    *out = w as *mut c_void;
    S_OK
}

// ---------------------------------------------------------------------------------------
// Windows.ApplicationModel.Package (IPackageStatics -> IPackage -> IPackageId / StorageFolder)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct PackageStaticsVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_current: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct PackageVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_id: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_installed_location: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_is_framework: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    get_dependencies: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct PackageIdVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_version: unsafe extern "system" fn(*mut c_void, *mut [u16; 4]) -> HRESULT,
    get_architecture: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_resource_id: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_publisher: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_publisher_id: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_full_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_family_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
}

#[repr(C)]
struct StorageItemVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    // Xbox One ERA `Windows.Storage.IStorageItem` omits RenameAsync/DeleteAsync/GetBasicPropertiesAsync
    // (read-only package filesystem), placing Name..IsOfType directly at slots 6..10:
    era_get_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    era_get_path: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    era_get_attributes: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    era_get_date_created: unsafe extern "system" fn(*mut c_void, *mut i64) -> HRESULT,
    era_is_of_type: unsafe extern "system" fn(*mut c_void, i32, *mut u8) -> HRESULT,
    // Desktop Windows 8/10 `Windows.Storage.IStorageItem` places Name..IsOfType at slots 11..15:
    get_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_path: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_attributes: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    get_date_created: unsafe extern "system" fn(*mut c_void, *mut i64) -> HRESULT,
    is_of_type: unsafe extern "system" fn(*mut c_void, i32, *mut u8) -> HRESULT,
}

#[repr(C)]
struct PackageStaticsObj { vtbl: *const PackageStaticsVtbl }
#[repr(C)]
struct PackageObj { vtbl: *const PackageVtbl }
#[repr(C)]
struct PackageIdObj { vtbl: *const PackageIdVtbl }
#[repr(C)]
struct InstalledFolderObj { vtbl: *const StorageItemVtbl }
unsafe impl Sync for PackageStaticsObj {}
unsafe impl Sync for PackageObj {}
unsafe impl Sync for PackageIdObj {}
unsafe impl Sync for InstalledFolderObj {}

static PACKAGE_STATICS_VTBL: PackageStaticsVtbl = PackageStaticsVtbl {
    qi: pkg_statics_qi,
    add_ref: ca_add_ref,
    release: ca_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: pkg_class_name,
    get_trust_level: ca_get_trust,
    get_current: pkg_get_current,
};
static PACKAGE_VTBL: PackageVtbl = PackageVtbl {
    qi: super::era_xbox::static_object_qi,
    add_ref: ca_add_ref,
    release: ca_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: pkg_class_name,
    get_trust_level: ca_get_trust,
    get_id: pkg_get_id,
    get_installed_location: pkg_get_installed_location,
    get_is_framework: pkg_get_is_framework,
    get_dependencies: pkg_get_dependencies,
};
static PACKAGE_ID_VTBL: PackageIdVtbl = PackageIdVtbl {
    qi: super::era_xbox::static_object_qi,
    add_ref: ca_add_ref,
    release: ca_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: pkg_class_name,
    get_trust_level: ca_get_trust,
    get_name: pid_name,
    get_version: pid_version,
    get_architecture: pid_arch,
    get_resource_id: pid_empty,
    get_publisher: pid_pub,
    get_publisher_id: pid_pub_id,
    get_full_name: pid_full_name,
    get_family_name: pid_family_name,
};
static INSTALLED_FOLDER_VTBL: StorageItemVtbl = StorageItemVtbl {
    qi: folder_qi,
    add_ref: ca_add_ref,
    release: ca_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: folder_class_name,
    get_trust_level: ca_get_trust,
    era_get_name: folder_get_name,
    era_get_path: folder_get_path,
    era_get_attributes: folder_get_attrs,
    era_get_date_created: folder_get_date,
    era_is_of_type: folder_is_of_type,
    get_name: folder_get_name,
    get_path: folder_get_path,
    get_attributes: folder_get_attrs,
    get_date_created: folder_get_date,
    is_of_type: folder_is_of_type,
};

static PACKAGE_STATICS: PackageStaticsObj = PackageStaticsObj { vtbl: &PACKAGE_STATICS_VTBL };
static PACKAGE_SINGLETON: PackageObj = PackageObj { vtbl: &PACKAGE_VTBL };
static PACKAGE_ID_SINGLETON: PackageIdObj = PackageIdObj { vtbl: &PACKAGE_ID_VTBL };
static INSTALLED_FOLDER_SINGLETON: InstalledFolderObj = InstalledFolderObj { vtbl: &INSTALLED_FOLDER_VTBL };
static LOCAL_FOLDER: InstalledFolderObj = InstalledFolderObj { vtbl: &INSTALLED_FOLDER_VTBL };

// ERA ApplicationDataStatics.Current and ApplicationData.LocalFolder both use slot 6
// for an object getter, the same ABI as PackageStatics.Current.
static APP_DATA_STATICS_VTBL: PackageStaticsVtbl = PackageStaticsVtbl {
    qi: app_data_qi,
    add_ref: ca_add_ref,
    release: ca_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: app_data_class_name,
    get_trust_level: ca_get_trust,
    get_current: app_data_current,
};
static APP_DATA_VTBL: PackageStaticsVtbl = PackageStaticsVtbl {
    get_current: app_data_local_folder,
    ..APP_DATA_STATICS_VTBL
};
static APP_DATA_STATICS: PackageStaticsObj = PackageStaticsObj { vtbl: &APP_DATA_STATICS_VTBL };
static APP_DATA: PackageStaticsObj = PackageStaticsObj { vtbl: &APP_DATA_VTBL };

unsafe extern "system" fn app_data_qi(this: *mut c_void, riid: *const Guid, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = ptr::null_mut();
    if riid.is_null() { return E_POINTER; }
    let g = *riid;
    let statics = this == &APP_DATA_STATICS as *const _ as *mut c_void;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IAGILE_OBJECT
        || (statics && g == IID_IAPPLICATION_DATA_STATICS) || (!statics && g == IID_IAPPLICATION_DATA) {
        *out = this;
        return S_OK;
    }
    E_NOINTERFACE
}
unsafe extern "system" fn app_data_class_name(_: *mut c_void, out: *mut HString) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = make_hstring("Windows.Storage.ApplicationData");
    S_OK
}
unsafe extern "system" fn app_data_current(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = &APP_DATA as *const _ as *mut c_void;
    S_OK
}
unsafe extern "system" fn app_data_local_folder(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = ptr::null_mut();
    if std::fs::create_dir_all(crate::state::data_dir().join("pls")).is_err() { return E_FAIL; }
    *out = &LOCAL_FOLDER as *const _ as *mut c_void;
    S_OK
}
unsafe extern "system" fn folder_qi(this: *mut c_void, riid: *const Guid, out: *mut *mut c_void) -> HRESULT {
    if riid.is_null() || out.is_null() { return E_POINTER; }
    if this == &LOCAL_FOLDER as *const _ as *mut c_void {
        let iid = *riid;
        if iid != IID_IUNKNOWN && iid != IID_IINSPECTABLE && iid != IID_IAGILE_OBJECT
            && iid != IID_ISTORAGE_ITEM && iid != IID_ISTORAGE_FOLDER && iid != super::era_xbox::IID_IWEAK_REFERENCE_SOURCE {
            *out = ptr::null_mut();
            return E_NOINTERFACE;
        }
    }
    super::era_xbox::static_object_qi(this, riid, out)
}

unsafe extern "system" fn pkg_statics_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IACTIVATION_FACTORY || g == IID_IPACKAGE_STATICS || g == IID_IAGILE_OBJECT {
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn pkg_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.ApplicationModel.Package"); }
    S_OK
}
unsafe extern "system" fn folder_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Storage.StorageFolder"); }
    S_OK
}
unsafe extern "system" fn pkg_get_current(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = &PACKAGE_SINGLETON as *const _ as *mut c_void; }
    S_OK
}
unsafe extern "system" fn pkg_get_id(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = &PACKAGE_ID_SINGLETON as *const _ as *mut c_void; }
    S_OK
}
unsafe extern "system" fn pkg_get_installed_location(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = &INSTALLED_FOLDER_SINGLETON as *const _ as *mut c_void; }
    S_OK
}
unsafe extern "system" fn pkg_get_is_framework(_: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = 0; }
    S_OK
}
unsafe extern "system" fn pkg_get_dependencies(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = crate::hle::era_xbox::new_empty_vector_view(); }
    S_OK
}
unsafe extern "system" fn pid_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Title"); }
    S_OK
}
unsafe extern "system" fn pid_version(_: *mut c_void, v: *mut [u16; 4]) -> HRESULT {
    if !v.is_null() { *v = [1, 0, 0, 0]; }
    S_OK
}
unsafe extern "system" fn pid_arch(_: *mut c_void, a: *mut i32) -> HRESULT {
    if !a.is_null() { *a = 9; } // x64
    S_OK
}
unsafe extern "system" fn pid_empty(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring(""); }
    S_OK
}
unsafe extern "system" fn pid_pub(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("CN=Publisher"); }
    S_OK
}
unsafe extern "system" fn pid_pub_id(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("0000000000000"); }
    S_OK
}
unsafe extern "system" fn pid_full_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Title_1.0.0.0_x64__0000000000000"); }
    S_OK
}
unsafe extern "system" fn pid_family_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Title_0000000000000"); }
    S_OK
}
unsafe extern "system" fn folder_stub_1(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = crate::hle::era_xbox::new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn folder_stub_2(_: *mut c_void, _: HString, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = crate::hle::era_xbox::new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn folder_stub_2_i32(_: *mut c_void, _: i32, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = crate::hle::era_xbox::new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn folder_stub_3(_: *mut c_void, _: HString, _: i32, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = crate::hle::era_xbox::new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn folder_get_name(this: *mut c_void, s: *mut HString) -> HRESULT {
    if this == &LOCAL_FOLDER as *const _ as *mut c_void {
        if s.is_null() { return E_POINTER; }
        *s = make_hstring("pls");
    } else if !s.is_null() {
        *s = make_hstring("Mount");
    }
    S_OK
}
unsafe extern "system" fn folder_get_path(this: *mut c_void, s: *mut HString) -> HRESULT {
    if this == &LOCAL_FOLDER as *const _ as *mut c_void {
        if s.is_null() { return E_POINTER; }
        let path = crate::state::config().pls_drive()
            .unwrap_or_else(|| crate::state::data_dir().join("pls").to_string_lossy().into_owned());
        *s = make_hstring(&path);
    } else if !s.is_null() {
        let dir = std::env::current_dir()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| ".".to_string());
        *s = make_hstring(&dir);
    }
    S_OK
}
unsafe extern "system" fn folder_get_attrs(_: *mut c_void, a: *mut u32) -> HRESULT {
    if !a.is_null() { *a = 0x10; } // Directory
    S_OK
}
unsafe extern "system" fn folder_get_date(_: *mut c_void, d: *mut i64) -> HRESULT {
    if !d.is_null() { *d = 0; }
    S_OK
}
unsafe extern "system" fn folder_is_of_type(_: *mut c_void, kind: i32, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = (kind == 2) as u8; } // StorageItemTypes::Folder
    S_OK
}

// ---------------------------------------------------------------------------------------
// Windows.UI.Input.GestureRecognizer (Xbox One ERA extends IGestureRecognizer past slot 63
// with Kinect PressingStarted/PressingUpdated/PressingCompleted events at slots 66/68/70,
// which do not exist on desktop Windows's 64-slot IGestureRecognizer vtable.)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct GestureRecognizerFactoryObj {
    vtbl: *const [usize; 16],
}
unsafe impl Sync for GestureRecognizerFactoryObj {}

#[repr(C)]
struct GestureRecognizerObj {
    vtbl: *const [usize; 96],
    refs: AtomicU32,
    settings: AtomicU32,
    next_token: AtomicU32,
}

unsafe extern "system" fn gr_factory_qi(this: *mut c_void, _riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    *ppv = this;
    S_OK
}
unsafe extern "system" fn gr_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.UI.Input.GestureRecognizer"); }
    S_OK
}
unsafe extern "system" fn gr_activate(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = Box::into_raw(Box::new(GestureRecognizerObj {
        vtbl: gesture_recognizer_vtbl(),
        refs: AtomicU32::new(1),
        settings: AtomicU32::new(0),
        next_token: AtomicU32::new(1),
    }));
    *out = obj as *mut c_void;
    S_OK
}
unsafe extern "system" fn gr_qi(this: *mut c_void, _riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    gr_add_ref(this);
    *ppv = this;
    S_OK
}
unsafe extern "system" fn gr_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut GestureRecognizerObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn gr_release(this: *mut c_void) -> u32 {
    let obj = this as *mut GestureRecognizerObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn gr_get_settings(this: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() {
        *out = (*(this as *mut GestureRecognizerObj)).settings.load(Ordering::Relaxed);
    }
    S_OK
}
unsafe extern "system" fn gr_put_settings(this: *mut c_void, val: u32) -> HRESULT {
    (*(this as *mut GestureRecognizerObj)).settings.store(val, Ordering::Relaxed);
    S_OK
}
unsafe extern "system" fn gr_get_bool_false(_: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = 0; }
    S_OK
}
unsafe extern "system" fn gr_get_f32_zero(_: *mut c_void, out: *mut f32) -> HRESULT {
    if !out.is_null() { *out = 0.0; }
    S_OK
}
unsafe extern "system" fn gr_get_point_zero(_: *mut c_void, out: *mut PointF) -> HRESULT {
    if !out.is_null() { *out = PointF { x: 0.0, y: 0.0 }; }
    S_OK
}
unsafe extern "system" fn gr_add_event(this: *mut c_void, _handler: *mut c_void, tok: *mut i64) -> HRESULT {
    let addr = tok as usize;
    if addr >= 0x10000 && (addr & 7) == 0 {
        *tok = (*(this as *mut GestureRecognizerObj)).next_token.fetch_add(1, Ordering::Relaxed) as i64;
    }
    S_OK
}
unsafe extern "system" fn gr_noop(_: *mut c_void) -> HRESULT { S_OK }

fn gesture_recognizer_factory_vtbl() -> &'static [usize; 16] {
    static V: std::sync::OnceLock<[usize; 16]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [gr_noop as usize; 16];
        s[0] = gr_factory_qi as usize;
        s[1] = ca_add_ref as usize;
        s[2] = ca_release as usize;
        s[3] = ca_get_iids as usize;
        s[4] = gr_class_name as usize;
        s[5] = ca_get_trust as usize;
        s[6] = gr_activate as usize;
        s
    })
}

fn gesture_recognizer_vtbl() -> &'static [usize; 96] {
    static V: std::sync::OnceLock<[usize; 96]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [gr_noop as usize; 96];
        s[0] = gr_qi as usize;
        s[1] = gr_add_ref as usize;
        s[2] = gr_release as usize;
        s[3] = ca_get_iids as usize;
        s[4] = gr_class_name as usize;
        s[5] = ca_get_trust as usize;
        // IGestureRecognizer properties
        s[6] = gr_get_settings as usize;
        s[7] = gr_put_settings as usize;
        s[8] = gr_get_bool_false as usize;  // get_IsInertial
        s[9] = gr_get_bool_false as usize;  // get_IsActive
        s[10] = gr_get_bool_false as usize; // get_ShowGestureFeedback
        s[12] = gr_get_point_zero as usize; // get_PivotCenter
        s[14] = gr_get_f32_zero as usize;   // get_PivotRadius
        s[16] = gr_get_f32_zero as usize;   // get_InertiaTranslationDeceleration
        s[18] = gr_get_f32_zero as usize;   // get_InertiaRotationDeceleration
        s[20] = gr_get_f32_zero as usize;   // get_InertiaExpansionDeceleration
        s[22] = gr_get_f32_zero as usize;   // get_InertiaTranslationDisplacement
        s[24] = gr_get_f32_zero as usize;   // get_InertiaRotationAngle
        s[26] = gr_get_f32_zero as usize;   // get_InertiaExpansion
        s[28] = gr_get_bool_false as usize; // get_ManipulationExact
        s[32] = gr_get_bool_false as usize; // get_CrossSlideHorizontally
        s[34] = gr_get_bool_false as usize; // get_CrossSlideExact
        s[36] = gr_get_bool_false as usize; // get_AutoProcessInertia
        // Events: even slots 46..94 are add_* (including Xbox One Pressing* at 66/68/70),
        // odd slots 47..95 are remove_*.
        let mut slot = 46;
        while slot < 96 {
            s[slot] = gr_add_event as usize;
            slot += 2;
        }
        s
    })
}

fn gesture_recognizer_factory() -> *mut c_void {
    static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *OBJ.get_or_init(|| {
        Box::into_raw(Box::new(GestureRecognizerFactoryObj {
            vtbl: gesture_recognizer_factory_vtbl(),
        })) as usize
    }) as *mut c_void
}

// ---------------------------------------------------------------------------------------
// Offline Windows.Networking.Connectivity.NetworkInformation statics
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct NetworkInfoStaticsVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_connection_profiles: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_internet_connection_profile: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_lan_identifiers: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_host_names: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_proxy_uri_async: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> HRESULT,
    get_sorted_endpoint_pairs: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut *mut c_void) -> HRESULT,
    add_network_status_changed: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_network_status_changed: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
}

#[repr(C)]
struct NetworkInfoStaticsObj {
    vtbl: *const NetworkInfoStaticsVtbl,
}

unsafe impl Sync for NetworkInfoStaticsObj {}

static NETWORK_STATUS_TOKEN: AtomicU64 = AtomicU64::new(1);

static NETWORK_INFO_STATICS_VTBL: NetworkInfoStaticsVtbl = NetworkInfoStaticsVtbl {
    qi: ni_qi,
    add_ref: ca_add_ref,
    release: ca_release,
    get_iids: ca_get_iids,
    get_runtime_class_name: ni_class_name,
    get_trust_level: ca_get_trust,
    get_connection_profiles: ni_empty_vector_view,
    get_internet_connection_profile: ni_get_internet_connection_profile,
    get_lan_identifiers: ni_empty_vector_view,
    get_host_names: ni_empty_vector_view,
    get_proxy_uri_async: ni_get_proxy_uri_async,
    get_sorted_endpoint_pairs: ni_get_sorted_endpoint_pairs,
    add_network_status_changed: ni_add_network_status_changed,
    remove_network_status_changed: ni_remove_network_status_changed,
};

static NETWORK_INFO_STATICS: NetworkInfoStaticsObj = NetworkInfoStaticsObj {
    vtbl: &NETWORK_INFO_STATICS_VTBL,
};

unsafe extern "system" fn ni_qi(this: *mut c_void, riid: *const Guid, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = ptr::null_mut();
    if riid.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IAGILE_OBJECT || g == IID_INETWORK_INFORMATION_STATICS {
        *out = this;
        return S_OK;
    }
    E_NOINTERFACE
}
unsafe extern "system" fn ni_class_name(_: *mut c_void, out: *mut HString) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = make_hstring("Windows.Networking.Connectivity.NetworkInformation");
    S_OK
}
unsafe extern "system" fn ni_empty_vector_view(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = crate::hle::era_xbox::new_empty_vector_view();
    S_OK
}
unsafe extern "system" fn ni_get_internet_connection_profile(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = ptr::null_mut();
    S_OK
}
unsafe extern "system" fn ni_get_proxy_uri_async(_: *mut c_void, _: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = ptr::null_mut(); }
    E_NOTIMPL
}
unsafe extern "system" fn ni_get_sorted_endpoint_pairs(_: *mut c_void, _: *mut c_void, _: u32, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = ptr::null_mut(); }
    E_NOTIMPL
}
unsafe extern "system" fn ni_add_network_status_changed(_: *mut c_void, _: *mut c_void, token: *mut i64) -> HRESULT {
    if token.is_null() { return E_POINTER; }
    *token = NETWORK_STATUS_TOKEN.fetch_add(1, Ordering::Relaxed) as i64;
    S_OK
}
unsafe extern "system" fn ni_remove_network_status_changed(_: *mut c_void, _: i64) -> HRESULT {
    S_OK
}

unsafe fn query_offline_network_info(riid: &Guid, ppv: *mut *mut c_void) -> HRESULT {
    ni_qi(&NETWORK_INFO_STATICS as *const _ as *mut c_void, riid, ppv)
}

// ---------------------------------------------------------------------------------------
// Central activation dispatcher
// ---------------------------------------------------------------------------------------

unsafe fn try_era_activation_factory(
    class_name: &str,
    riid: &Guid,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    {
        static SEEN: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, u32>>> =
            std::sync::OnceLock::new();
        let map = SEEN.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        if let Ok(mut g) = map.lock() {
            let cnt = g.entry(class_name.to_string()).or_insert(0);
            *cnt += 1;
            if *cnt <= 2 {
                crate::xlog_info!("era: GetActivationFactory('{class_name}', {riid})");
            }
        }
    }
    match class_name {
        "Windows.ApplicationModel.Core.CoreApplication" => {
            Some(query_core_application(riid, ppv))
        }
        "Windows.UI.Core.CoreWindow" => {
            Some(cws_qi(&CORE_WIN_STATIC as *const _ as *mut c_void, riid, ppv))
        }
        "Windows.UI.Input.GestureRecognizer" => {
            *ppv = gesture_recognizer_factory();
            Some(S_OK)
        }
        "Windows.ApplicationModel.Package" => {
            Some(pkg_statics_qi(&PACKAGE_STATICS as *const _ as *mut c_void, riid, ppv))
        }
        "Windows.Storage.ApplicationData" => {
            Some(app_data_qi(&APP_DATA_STATICS as *const _ as *mut c_void, riid, ppv))
        }
        "Windows.Networking.Connectivity.NetworkInformation" if crate::hle::offline_network::enabled() => {
            Some(query_offline_network_info(riid, ppv))
        }
        "Windows.ApplicationModel.Store.CurrentApp" => {
            Some(crate::hle::era_xbox::get_activation_factory(class_name, riid, ppv))
        }
        _ if class_name.starts_with("Windows.Kinect.") => {
            Some(crate::hle::kinect::get_activation_factory(class_name, riid, ppv))
        }
        _ if class_name.starts_with("Windows.Xbox.") || class_name.starts_with("Microsoft.Xbox.") => {
            Some(crate::hle::era_xbox::get_activation_factory(class_name, riid, ppv))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------
// Exported hooks for vccorlib110.dll, combase.dll, etwplus.dll
// ---------------------------------------------------------------------------------------

type RealGetActivationFactoryByPcwstrFn =
    unsafe extern "C" fn(*const u16, *const Guid, *mut *mut c_void) -> HRESULT;

unsafe fn hook_get_activation_factory_by_pcwstr(
    fallback_dll: &str,
    class_id: *const u16,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() || riid.is_null() {
        return E_POINTER;
    }
    let name = pcwstr_to_string(class_id);
    if is_era_mode() {
        if let Some(hr) = try_era_activation_factory(&name, &*riid, ppv) {
            return hr;
        }
    }
    // Delegate standard Windows WinRT classes to the matching host vccorlib*.dll
    if let Some(m) = crate::resolver::system_module(fallback_dll) {
        let sym = crate::pe::ImportName::Name {
            hint: 0,
            name: "?GetActivationFactoryByPCWSTR@@YAJPEAXAEAVGuid@Platform@@PEAPEAX@Z".into(),
        };
        if let Some(proc) = crate::resolver::system_proc_in(m, &sym) {
            let f: RealGetActivationFactoryByPcwstrFn = std::mem::transmute(proc);
            let hr = f(class_id, riid, ppv);
            if hr < 0 {
                crate::xlog_warn!("era: real {fallback_dll}!GetActivationFactoryByPCWSTR('{name}', {}) -> {:#x}", *riid, hr as u32);
            }
            return hr;
        }
    }
    *ppv = ptr::null_mut();
    REGDB_E_CLASSNOTREG
}

unsafe extern "C" fn hook_GetActivationFactoryByPCWSTR_110(
    class_id: *const u16,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    hook_get_activation_factory_by_pcwstr("vccorlib110.dll", class_id, riid, ppv)
}

unsafe extern "C" fn hook_GetActivationFactoryByPCWSTR_120(
    class_id: *const u16,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    hook_get_activation_factory_by_pcwstr("vccorlib120.dll", class_id, riid, ppv)
}

unsafe extern "C" fn hook_GetActivationFactoryByPCWSTR_140(
    class_id: *const u16,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    hook_get_activation_factory_by_pcwstr("vccorlib140.dll", class_id, riid, ppv)
}

unsafe extern "system" fn hook_RoGetActivationFactory(
    activatable_class_id: HString,
    iid: *const Guid,
    factory: *mut *mut c_void,
) -> HRESULT {
    if is_era_mode() && !iid.is_null() && !factory.is_null() {
        let name = hstring_to_string(activatable_class_id);
        if let Some(hr) = try_era_activation_factory(&name, &*iid, factory) {
            return hr;
        }
    }
    real_ro_get_activation_factory(activatable_class_id, iid, factory)
}

unsafe extern "system" fn hook_RoActivateInstance(
    activatable_class_id: HString,
    instance: *mut *mut c_void,
) -> HRESULT {
    if is_era_mode() {
        let name = hstring_to_string(activatable_class_id);
        crate::xlog_info!("era: RoActivateInstance('{name}')");
    }
    real_ro_activate_instance(activatable_class_id, instance)
}

pub fn vccorlib110_exports() -> Vec<(&'static str, usize)> {
    vec![(
        "?GetActivationFactoryByPCWSTR@@YAJPEAXAEAVGuid@Platform@@PEAPEAX@Z",
        hook_GetActivationFactoryByPCWSTR_110 as usize,
    )]
}

pub fn vccorlib120_exports() -> Vec<(&'static str, usize)> {
    vec![(
        "?GetActivationFactoryByPCWSTR@@YAJPEAXAEAVGuid@Platform@@PEAPEAX@Z",
        hook_GetActivationFactoryByPCWSTR_120 as usize,
    )]
}

pub fn vccorlib140_exports() -> Vec<(&'static str, usize)> {
    vec![(
        "?GetActivationFactoryByPCWSTR@@YAJPEAXAEAVGuid@Platform@@PEAPEAX@Z",
        hook_GetActivationFactoryByPCWSTR_140 as usize,
    )]
}

pub fn combase_exports() -> Vec<(&'static str, usize)> {
    vec![
        ("CoCreateInstance", super::wasapi::enumerator::create as usize),
        ("RoGetActivationFactory", hook_RoGetActivationFactory as usize),
        ("RoActivateInstance", hook_RoActivateInstance as usize),
    ]
}

// ---------------------------------------------------------------------------------------
// etwplus.dll stubs
// ---------------------------------------------------------------------------------------

unsafe extern "system" fn EtxRegister(_a: *const c_void, _b: *mut c_void) -> u32 { 0 }
unsafe extern "system" fn EtxUnregister(_a: *const c_void, _b: *mut c_void) -> u32 { 0 }
unsafe extern "system" fn EtxEventWrite(
    _a: *const c_void,
    _b: *const c_void,
    _c: *const c_void,
    _d: u32,
    _e: *const c_void,
) -> u32 {
    0
}
unsafe extern "system" fn EtxFillCommonFields_v7(_a: *mut c_void, _b: *mut u8, _c: usize) -> usize {
    0
}

pub fn etwplus_exports() -> Vec<(&'static str, usize)> {
    crate::hle_exports!(EtxRegister, EtxUnregister, EtxEventWrite, EtxFillCommonFields_v7)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn era_application_data_returns_the_title_pls_folder() {
        unsafe {
            let mut factory = ptr::null_mut();
            let class = "Windows.Storage.ApplicationData";
            assert_eq!(try_era_activation_factory(class, &IID_IAPPLICATION_DATA_STATICS, &mut factory), Some(S_OK));
            let mut current = ptr::null_mut();
            let mut folder = ptr::null_mut();
            let mut item = ptr::null_mut();
            let statics = &**(factory as *const *const PackageStaticsVtbl);
            assert_eq!((statics.get_current)(factory, &mut current), S_OK);
            let data = &**(current as *const *const PackageStaticsVtbl);
            assert_eq!((data.get_current)(current, ptr::null_mut()), E_POINTER);
            assert_eq!((data.get_current)(current, &mut folder), S_OK);
            assert!(crate::state::data_dir().join("pls").is_dir());
            assert_ne!(folder, &INSTALLED_FOLDER_SINGLETON as *const _ as *mut c_void);
            let vt = &**(folder as *const *const StorageItemVtbl);
            assert_eq!((vt.qi)(folder, &IID_IPACKAGE_STATICS, &mut item), E_NOINTERFACE);
            assert!(item.is_null());
            assert_eq!((vt.qi)(folder, &IID_ISTORAGE_ITEM, &mut item), S_OK);
            assert_eq!(item, folder);
            let mut path = ptr::null_mut();
            assert_eq!((vt.era_get_path)(item, &mut path), S_OK);
            assert_eq!(hstring_to_string(path), r"S:\");
            delete_hstring(path);
            let mut name = ptr::null_mut();
            assert_eq!((vt.era_get_name)(item, &mut name), S_OK);
            assert_eq!(hstring_to_string(name), "pls");
            delete_hstring(name);
        }
    }

    #[test]
    fn era_caption_uses_elapsed_time_and_clears_a_stale_rate() {
        use std::time::Duration;
        let start = Instant::now();
        let mut rate = FrameRate::new(start, 5);
        let sample = start + Duration::from_millis(1250);
        assert_eq!(era_caption(&mut rate, sample, 80), "UCL (Xbox One ERA) | 60.0 FPS");
        assert_eq!(era_caption(&mut rate, sample + Duration::from_secs(1), 80), "UCL (Xbox One ERA) | 0.0 FPS");
    }

    #[repr(C)]
    struct MockDispatchedHandler {
        vtbl: *const [usize; 4],
        add_refs: AtomicU32,
        releases: AtomicU32,
        invokes: AtomicU32,
    }

    unsafe extern "system" fn mock_qi(_: *mut c_void, _: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
        if !ppv.is_null() { *ppv = ptr::null_mut(); }
        E_NOINTERFACE
    }
    unsafe extern "system" fn mock_add_ref(this: *mut c_void) -> u32 {
        (*(this as *const MockDispatchedHandler)).add_refs.fetch_add(1, Ordering::Relaxed) + 1
    }
    unsafe extern "system" fn mock_release(this: *mut c_void) -> u32 {
        (*(this as *const MockDispatchedHandler)).releases.fetch_add(1, Ordering::Relaxed) + 1
    }
    unsafe extern "system" fn mock_invoke(this: *mut c_void) -> HRESULT {
        (*(this as *const MockDispatchedHandler)).invokes.fetch_add(1, Ordering::Relaxed);
        S_OK
    }

    #[test]
    fn core_dispatcher_run_async_queues_and_invokes_handler_on_process_events() {
        let mock_vtbl: [usize; 4] = [
            mock_qi as usize,
            mock_add_ref as usize,
            mock_release as usize,
            mock_invoke as usize,
        ];
        unsafe {
            let disp = new_core_dispatcher();
            let mut handler = MockDispatchedHandler {
                vtbl: &mock_vtbl,
                add_refs: AtomicU32::new(0),
                releases: AtomicU32::new(0),
                invokes: AtomicU32::new(0),
            };
            let mut action: *mut c_void = ptr::null_mut();
            let hr = disp_run_async(disp, 0, &mut handler as *mut _ as *mut c_void, &mut action);
            assert_eq!(hr, S_OK);
            assert!(!action.is_null());
            assert_eq!(handler.add_refs.load(Ordering::Acquire), 1);
            assert_eq!(handler.invokes.load(Ordering::Acquire), 0, "must defer until ProcessEvents");

            let hr2 = disp_process_events(disp, 3);
            assert_eq!(hr2, S_OK);
            assert_eq!(handler.invokes.load(Ordering::Acquire), 1);
            assert_eq!(handler.releases.load(Ordering::Acquire), 1);

            let vtbl = *(action as *const *const usize);
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(2));
            rel(action);
            disp_release(disp);
        }
    }

    #[test]
    fn package_id_and_guid_display_return_generic_offline_identity() {
        assert_eq!(
            format!("{IID_ICORE_WINDOW}"),
            "79b9d5f2-879e-4b89-b798-79e47598030c"
        );
        unsafe {
            let mut s: HString = ptr::null_mut();
            assert_eq!(pid_name(ptr::null_mut(), &mut s), S_OK);
            assert_eq!(hstring_to_string(s), "Title");
            delete_hstring(s);

            s = ptr::null_mut();
            assert_eq!(ca_get_id(ptr::null_mut(), &mut s), S_OK);
            assert_eq!(hstring_to_string(s), "Title.App");
            delete_hstring(s);

            let mut ver = [0u16; 4];
            assert_eq!(pid_version(ptr::null_mut(), &mut ver), S_OK);
            assert_eq!(ver, [1, 0, 0, 0]);
        }
    }

    #[test]
    fn offline_network_information_reports_no_profile_without_throwing() {
        unsafe {
            let mut factory: *mut c_void = ptr::null_mut();
            assert_eq!(query_offline_network_info(&IID_IPACKAGE_STATICS, &mut factory), E_NOINTERFACE);
            assert!(factory.is_null());

            assert_eq!(query_offline_network_info(&IID_INETWORK_INFORMATION_STATICS, &mut factory), S_OK);
            assert!(!factory.is_null());
            let vt = &**(factory as *const *const NetworkInfoStaticsVtbl);

            let mut profile: *mut c_void = 0x1234 as *mut c_void;
            assert_eq!((vt.get_internet_connection_profile)(factory, ptr::null_mut()), E_POINTER);
            assert_eq!((vt.get_internet_connection_profile)(factory, &mut profile), S_OK);
            assert!(profile.is_null());

            let mut profiles: *mut c_void = ptr::null_mut();
            assert_eq!((vt.get_connection_profiles)(factory, ptr::null_mut()), E_POINTER);
            assert_eq!((vt.get_connection_profiles)(factory, &mut profiles), S_OK);
            assert!(!profiles.is_null());
            let vv = *(profiles as *const *const usize);
            let get_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT = std::mem::transmute(*vv.add(7));
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vv.add(2));
            let mut size = u32::MAX;
            assert_eq!(get_size(profiles, &mut size), S_OK);
            assert_eq!(size, 0);
            rel(profiles);

            let mut token: i64 = 0;
            assert_eq!((vt.add_network_status_changed)(factory, ptr::null_mut(), ptr::null_mut()), E_POINTER);
            assert_eq!((vt.add_network_status_changed)(factory, ptr::null_mut(), &mut token), S_OK);
            assert!(token > 0);
            assert_eq!((vt.remove_network_status_changed)(factory, token), S_OK);
        }
    }
}

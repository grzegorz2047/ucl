#![cfg(feature = "t-core-host")]
use super::*;
use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;

#[link(name = "user32")]
extern "system" {
    #[link_name = "RegisterClassExA"]
    fn native_register_class(c: *const WndClassEx<u8>) -> u16;
    fn UnregisterClassW(class: *const u16, instance: usize) -> i32;
    fn GetClassInfoExW(instance: usize, class: *const u16, out: *mut WndClassEx<u16>) -> i32;
    fn DefWindowProcW(hwnd: *mut c_void, msg: u32, wp: usize, lp: isize) -> isize;
    fn DestroyWindow(hwnd: *mut c_void) -> i32;
    fn GetWindowRect(hwnd: *mut c_void, r: *mut [i32; 4]) -> i32;
    fn GetWindowLongW(hwnd: *mut c_void, index: i32) -> i32;
}

/// Without DWM (Wine) the console window is made off the screens and stays there when the
/// title moves it, still WS_VISIBLE with its 1920x1080 client area.
#[test]
fn console_window_without_dwm_stays_off_the_screens() {
    unsafe {
        let instance = GetModuleHandleW(std::ptr::null()) as usize;
        let class = wide("UclOffScreenConsoleWindowTest");
        let c = WndClassEx::<u16> {
            cb_size: std::mem::size_of::<WndClassEx<u16>>() as u32, style: 0,
            wnd_proc: DefWindowProcW as usize, cls_extra: 0, wnd_extra: 0, instance,
            icon: 0, cursor: 0, background: 0, menu_name: std::ptr::null(),
            class_name: class.as_ptr(), icon_small: 0,
        };
        assert_ne!(RegisterClassExW(&c), 0, "error {}", GetLastError());
        // a fixed point away from (0, 0): the test does not depend on the runner's monitors
        let at = (4 * CONSOLE_W, CONSOLE_H);
        // WS_OVERLAPPEDWINDOW | WS_VISIBLE, as a title asks for it
        let hwnd = make_console_window(Some(at), 0, class.as_ptr(), std::ptr::null(), 0x00CF_0000 | 0x1000_0000, 100, 100, 1280, 720, std::ptr::null_mut(), std::ptr::null_mut(), instance as *mut c_void, std::ptr::null());
        assert!(!hwnd.is_null(), "error {}", GetLastError());
        let (mut made, mut moved) = ([0i32; 4], [0i32; 4]);
        // windows-sys' declaration: kbm.rs declares GetClientRect with its own RECT type
        let mut client = windows_sys::Win32::Foundation::RECT { left: 0, top: 0, right: 0, bottom: 0 };
        GetWindowRect(hwnd, &mut made);
        // the title puts it on the screen (SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE)
        SetWindowPos(hwnd, std::ptr::null_mut(), 0, 0, 0, 0, 0x1 | 0x4 | 0x10);
        GetWindowRect(hwnd, &mut moved);
        windows_sys::Win32::UI::WindowsAndMessaging::GetClientRect(hwnd, &mut client);
        let style = GetWindowLongW(hwnd, -16) as u32;
        DestroyWindow(hwnd);
        assert_eq!((made[0], made[1]), at, "made at {made:?}");
        assert_eq!((moved[0], moved[1]), at, "moved onto the screen: {moved:?}");
        assert_eq!((client.right, client.bottom), (CONSOLE_W, CONSOLE_H));
        assert_ne!(style & 0x1000_0000, 0, "WS_VISIBLE kept: style {style:#x}");

        // Even when a title omits WS_VISIBLE at creation time, the console screen window starts
        // visible (cloaked/off-screen) so `ShowWindow(hwnd, SW_SHOWDEFAULT)` returns non-zero.
        let hwnd2 = make_console_window(Some(at), 0, class.as_ptr(), std::ptr::null(), 0x00CF_0000, 100, 100, 1280, 720, std::ptr::null_mut(), std::ptr::null_mut(), instance as *mut c_void, std::ptr::null());
        assert!(!hwnd2.is_null(), "error {}", GetLastError());
        let style2 = GetWindowLongW(hwnd2, -16) as u32;
        let was_visible = windows_sys::Win32::UI::WindowsAndMessaging::ShowWindow(hwnd2, 10);
        DestroyWindow(hwnd2);
        assert_ne!(UnregisterClassW(class.as_ptr(), instance), 0);
        assert_ne!(style2 & 0x1000_0000, 0, "console window must start WS_VISIBLE: style {style2:#x}");
        assert_ne!(was_visible, 0, "ShowWindow(SW_SHOWDEFAULT) must return non-zero for console window");
    }
}

#[test]
fn register_class_rejects_invalid_sizes_like_windows() {
    unsafe {
        let instance = GetModuleHandleW(std::ptr::null()) as usize;
        let class_name = c"UclInvalidClassSizeTest";
        let wide_name = wide(class_name.to_str().unwrap());
        let mut c = WndClassEx {
            cb_size: 0, style: 0, wnd_proc: DefWindowProcW as usize,
            cls_extra: 0, wnd_extra: 0, instance, icon: 0, cursor: 0,
            background: 0, menu_name: std::ptr::null(),
            class_name: class_name.as_ptr() as *const u8, icon_small: 0,
        };
        let size = std::mem::size_of_val(&c) as u32;
        let mut results = Vec::new();
        for bad_size in [0, 1, size - 1, size + 1, u32::MAX] {
            c.cb_size = bad_size;
            SetLastError(0x1234_5678);
            let native_atom = native_register_class(&c);
            let native_error = GetLastError();
            if native_atom != 0 {
                assert_ne!(UnregisterClassW(wide_name.as_ptr(), instance), 0);
            }
            SetLastError(0x1234_5678);
            let atom = RegisterClassExA(&c);
            let error = GetLastError();
            if atom != 0 {
                assert_ne!(UnregisterClassW(wide_name.as_ptr(), instance), 0);
            }
            eprintln!("cbSize={bad_size}: Windows atom={native_atom:#x}, error={native_error}; UCL atom={atom:#x}, error={error}");
            results.push((bad_size, native_atom, native_error, atom, error));
        }
        for (bad_size, native_atom, native_error, atom, error) in results {
            assert_eq!(native_atom, 0, "Windows must reject cbSize={bad_size}");
            assert_eq!(atom, 0, "UCL must reject cbSize={bad_size}");
            assert_eq!(error, native_error, "cbSize={bad_size}");
        }
    }
}

#[test]
fn register_class_accepts_valid_size_and_preserves_attributes() {
    unsafe {
        let instance = GetModuleHandleW(std::ptr::null()) as usize;
        let class_name = c"UclValidClassSizeTest";
        let wide_name = wide(class_name.to_str().unwrap());
        let c = WndClassEx {
            cb_size: std::mem::size_of::<WndClassEx<u8>>() as u32,
            style: 0x3, wnd_proc: DefWindowProcW as usize,
            cls_extra: 8, wnd_extra: 16, instance, icon: 0, cursor: 0,
            background: 0, menu_name: std::ptr::null(),
            class_name: class_name.as_ptr() as *const u8, icon_small: 0,
        };
        let atom = RegisterClassExA(&c);
        assert_ne!(atom, 0, "valid class: error {}", GetLastError());
        let mut info: WndClassEx<u16> = std::mem::zeroed();
        info.cb_size = std::mem::size_of_val(&info) as u32;
        let found = GetClassInfoExW(instance, wide_name.as_ptr(), &mut info);
        assert_ne!(UnregisterClassW(wide_name.as_ptr(), instance), 0);
        assert_ne!(found, 0);
        assert_eq!(info.style, c.style);
        assert_eq!(info.wnd_proc, c.wnd_proc);
        assert_eq!(info.cls_extra, c.cls_extra);
        assert_eq!(info.wnd_extra, c.wnd_extra);
        assert_eq!(info.instance, instance);
    }
}

#[test]
fn register_class_checks_size_before_reading_remaining_fields() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    unsafe {
        // Only the first eight bytes are readable; the remaining fields lie in
        // the uncommitted second page. Reject cbSize without touching them.
        let base = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE, PAGE_READWRITE);
        assert!(!base.is_null());
        let committed = VirtualAlloc(base, 0x1000, MEM_COMMIT, PAGE_READWRITE);
        if committed.is_null() {
            VirtualFree(base, 0, MEM_RELEASE);
            panic!("commit test page failed");
        }
        let c = (base as *mut u8).add(0x1000 - 8).cast::<WndClassEx<u8>>();
        c.cast::<u32>().write(8);
        SetLastError(0x1234_5678);
        let atom = RegisterClassExA(c);
        let error = GetLastError();
        VirtualFree(base, 0, MEM_RELEASE);
        assert_eq!(atom, 0);
        assert_eq!(error, windows_sys::Win32::Foundation::ERROR_INVALID_PARAMETER);
    }
}

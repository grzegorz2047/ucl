//! An emulator core that emulates nothing: it checks what UCL gives it (`cores/ucl_core.h`), shows
//! a few "frames", asks for its window to be closed and waits to be told to stop.
#![cfg(windows)]

use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[repr(C)]
pub struct Host {
    size: u32,
    user: *mut c_void,
    log: unsafe extern "C" fn(*mut c_void, i32, *const c_char),
    pad: unsafe extern "C" fn(*mut c_void, u32, *mut [u32; 4]),
    rumble: unsafe extern "C" fn(*mut c_void, u32, u16, u16),
    pose: unsafe extern "C" fn(*mut c_void, *mut [u32; 84]) -> i32,
    frame: unsafe extern "C" fn(*mut c_void),
    picture: unsafe extern "C" fn(*mut c_void, *mut u8, u32) -> u32,
}

#[repr(C)]
pub struct Start {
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

#[link(name = "user32", kind = "raw-dylib")]
extern "system" {
    fn PostMessageW(window: *mut c_void, message: u32, w: usize, l: isize) -> i32;
}

const WM_CLOSE: u32 = 0x10;

static STOP: AtomicBool = AtomicBool::new(false);

fn asked_for(name: &str) -> bool {
    std::env::var("UCL_TESTCORE").is_ok_and(|v| v == name)
}

unsafe fn text_of<'a>(p: *const c_char) -> &'a str {
    CStr::from_ptr(p).to_str().unwrap()
}

#[no_mangle]
pub extern "C" fn ucl_core_abi() -> u32 {
    if asked_for("old") { 0 } else { 1 }
}

#[no_mangle]
pub extern "C" fn ucl_core_name() -> *const c_char {
    c"testcore 1".as_ptr()
}

/// # Safety
/// As `cores/ucl_core.h` says.
#[no_mangle]
pub unsafe extern "C" fn ucl_core_run(host: &Host, start: &Start) -> i32 {
    if host.size as usize != std::mem::size_of::<Host>() || start.size as usize != std::mem::size_of::<Start>() {
        return 10;
    }
    if start.package_count != 0 || start.disc_count != 0 {
        return 16; // an original Xbox title has none
    }
    let again = std::path::Path::new(text_of(start.data_dir)).join("again");
    if asked_for("again") && !again.exists() {
        return if std::fs::write(again, "").is_ok() { 100 } else { 15 };
    }
    if asked_for("fail") {
        return 11;
    }
    let line = format!("title {:08X} at {}\0", start.title_id, text_of(start.title_path));
    (host.log)(host.user, 2, line.as_ptr().cast());
    if std::fs::write(std::path::Path::new(text_of(start.save_dir)).join("save.txt"), "saved").is_err() {
        return 12;
    }
    let mut pad = [u32::MAX; 4];
    (host.pad)(host.user, 3, &mut pad);
    if pad[0] > 1 {
        return 13;
    }
    (host.rumble)(host.user, 3, 0, 0);
    let mut picture = [0u8; 64];
    if (host.picture)(host.user, picture.as_mut_ptr(), picture.len() as u32) != 0 {
        return 17; // no phone sends any
    }
    for _ in 0..3 {
        (host.frame)(host.user);
    }
    PostMessageW(start.window, WM_CLOSE, 0, 0);
    let since = Instant::now();
    while !STOP.load(Ordering::SeqCst) {
        if since.elapsed() > Duration::from_secs(20) {
            return 14;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    0
}

#[no_mangle]
pub extern "C" fn ucl_core_stop() {
    STOP.store(true, Ordering::SeqCst);
}

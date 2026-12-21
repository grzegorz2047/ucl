#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn only_loopback_goes_through() {
    let v4 = |a: [u8; 4]| [2, 0, 0, 80, a[0], a[1], a[2], a[3], 0, 0, 0, 0, 0, 0, 0, 0];
    let mut v6 = [0u8; 28];
    v6[0] = 23;
    v6[23] = 1;
    unsafe {
        assert!(loopback(v4([127, 0, 0, 1]).as_ptr(), 16));
        assert!(!loopback(v4([8, 8, 8, 8]).as_ptr(), 16));
        assert!(loopback(v6.as_ptr(), 28));
        v6[8] = 0x20;
        assert!(!loopback(v6.as_ptr(), 28));
        let mapped = |a: [u8; 4]| {
            let mut m = [0u8; 28];
            m[0] = 23;
            m[18..24].copy_from_slice(&[0xff, 0xff, a[0], a[1], a[2], a[3]]);
            m
        };
        assert!(loopback(mapped([127, 0, 0, 1]).as_ptr(), 28));
        assert!(!loopback(mapped([8, 8, 8, 8]).as_ptr(), 28));
        assert_eq!(connect(usize::MAX, v4([8, 8, 8, 8]).as_ptr(), 16), -1);
        assert_eq!(send_request(std::ptr::null_mut(), std::ptr::null(), 0, std::ptr::null(), 0, 0, 0), 0);
    }
}

/// With the system hooks, the system's own functions refuse – found the way a crash
/// reporter can find them, through GetProcAddress, not the title's imports (#305) – and
/// what may go through still reaches the original.
#[test]
fn the_systems_own_network_functions_refuse() {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    install_system_hooks();
    unsafe {
        let f = |dll: &str, name: &[u8]| GetProcAddress(LoadLibraryW(crate::util::wide(dll).as_ptr()), name.as_ptr()).expect("export") as usize;
        let send: unsafe extern "system" fn(*mut c_void, *const u16, u32, *const c_void, u32, u32, usize) -> i32 = std::mem::transmute(f("winhttp.dll", b"WinHttpSendRequest\0"));
        SetLastError(0);
        assert_eq!(send(1 as *mut c_void, std::ptr::null(), 0, std::ptr::null(), 0, 0, 0), 0);
        assert_eq!(GetLastError(), ERROR_WINHTTP_NAME_NOT_RESOLVED);
        let open_url: unsafe extern "system" fn(*mut c_void, *const u16, *const u16, u32, u32, usize) -> *mut c_void = std::mem::transmute(f("wininet.dll", b"InternetOpenUrlW\0"));
        assert!(open_url(1 as *mut c_void, crate::util::wide("https://example.com/").as_ptr(), std::ptr::null(), 0, 0, 0).is_null());
        // a name lookup is refused (11001) – a lookup of localhost reaches the original,
        // which answers something else (an address, or 10093 without WSAStartup)
        let gai: unsafe extern "system" fn(*const u8, *const u8, *const c_void, *mut *mut c_void) -> i32 = std::mem::transmute(f("ws2_32.dll", b"getaddrinfo\0"));
        let mut out = std::ptr::null_mut();
        assert_eq!(gai(b"example.com\0".as_ptr(), std::ptr::null(), std::ptr::null(), &mut out), WSAHOST_NOT_FOUND);
        assert!(out.is_null());
        assert_ne!(gai(b"localhost\0".as_ptr(), std::ptr::null(), std::ptr::null(), &mut out), WSAHOST_NOT_FOUND);
        // GetAddrInfoExW, which the async lookups use, answers local names the same way
        type Ex = unsafe extern "system" fn(*const u16, *const u16, u32, *const c_void, *const c_void, *mut *mut c_void, *const c_void, *mut c_void, *const c_void, *mut c_void) -> i32;
        let gai_ex: Ex = std::mem::transmute(f("ws2_32.dll", b"GetAddrInfoExW\0"));
        let (none, no_ptr) = (std::ptr::null::<c_void>(), std::ptr::null_mut::<c_void>());
        let (host, local) = (crate::util::wide("example.com"), crate::util::wide("localhost"));
        out = std::ptr::null_mut();
        assert_eq!(gai_ex(host.as_ptr(), std::ptr::null(), 0, none, none, &mut out, none, no_ptr, none, no_ptr), WSAHOST_NOT_FOUND);
        assert!(out.is_null());
        assert_ne!(gai_ex(local.as_ptr(), std::ptr::null(), 0, none, none, &mut out, none, no_ptr, none, no_ptr), WSAHOST_NOT_FOUND);
    }
}

/// WSASendMsg, found as the functions above are: a datagram to another host is refused.
/// No socket is needed to see who answers – the hook refuses before it looks at the socket
/// (10051), the system's own function says something else (10038 not a socket, or 10093
/// without WSAStartup), which is also what loopback gets, sent on to it.
#[test]
fn the_systems_wsasendmsg_refuses() {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    #[link(name = "ws2_32", kind = "raw-dylib")]
    extern "system" {
        fn WSAGetLastError() -> i32;
    }
    install_system_hooks();
    unsafe {
        let f = GetProcAddress(LoadLibraryW(crate::util::wide("ws2_32.dll").as_ptr()), b"WSASendMsg\0".as_ptr()).expect("export") as usize;
        let send_msg: unsafe extern "system" fn(usize, *const c_void, u32, *mut u32, *mut c_void, *const c_void) -> i32 = std::mem::transmute(f);
        let mut to = [2u8, 0, 0, 53, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut byte = [0u8];
        // WSABUF { len, buf }, WSAMSG { name, namelen, lpBuffers, dwBufferCount, Control, dwFlags }
        let buf = [1usize, byte.as_mut_ptr() as usize];
        let mut sent = 0u32;
        let mut send = |to: &[u8; 16]| {
            let msg = [to.as_ptr() as usize, 16, buf.as_ptr() as usize, 1, 0, 0, 0];
            WSASetLastError(0);
            assert_eq!(send_msg(usize::MAX, msg.as_ptr() as *const c_void, 0, &mut sent, std::ptr::null_mut(), std::ptr::null()), -1);
            WSAGetLastError()
        };
        assert_eq!(send(&to), WSAENETUNREACH);
        to[4..8].copy_from_slice(&[127, 0, 0, 1]);
        assert_ne!(send(&to), WSAENETUNREACH);
    }
}

#[test]
fn get_adapters_addresses_reports_no_data() {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    install_system_hooks();
    unsafe {
        let f = GetProcAddress(LoadLibraryW(crate::util::wide("iphlpapi.dll").as_ptr()), b"GetAdaptersAddresses\0".as_ptr()).expect("export") as usize;
        type Fn = unsafe extern "system" fn(u32, u32, *mut c_void, *mut c_void, *mut u32) -> u32;
        let gaa: Fn = std::mem::transmute(f);
        let mut size = 1234u32;
        assert_eq!(gaa(0, 0, std::ptr::null_mut(), std::ptr::null_mut(), &mut size), ERROR_NO_DATA);
        assert_eq!(size, 0);
    }
}

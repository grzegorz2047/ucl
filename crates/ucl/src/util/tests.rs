#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn dll_keys() {
    assert_eq!(dll_key("KERNELX"), "kernelx.dll");
    assert_eq!(dll_key("G:\\Bin\\Foo.DLL"), "foo.dll");
    assert_eq!(dll_key("api-ms-win-core-file-l1-1-0.dll"), "api-ms-win-core-file-l1-1-0.dll");
}

#[test]
fn globbing() {
    assert!(glob_match("api-ms-win-core-*", "api-ms-win-core-file-l1-1-0.dll"));
    assert!(!glob_match("api-ms-win-core-*", "api-ms-win-crt-runtime-l1-1-0.dll"));
    assert!(glob_match("xgameruntime*.dll", "xgameruntime.thunks.dll"));
    assert!(glob_match("kernelx.dll", "kernelx.dll"));
}

#[test]
fn globbing_with_several_stars() {
    // an alias for a family of API sets: both stars have to match
    assert!(glob_match("api-ms-win-*-l1-1-*.dll", "api-ms-win-core-file-l1-1-0.dll"));
    assert!(!glob_match("api-ms-win-*-l1-1-*.dll", "api-ms-win-core-file-l1-2-0.dll"));
    assert!(glob_match("a*b*c", "abc"));
    assert!(glob_match("a*b*c", "aXbYbZc"));
    assert!(!glob_match("a*b*c", "acb"));
    assert!(glob_match("*", "anything.dll"));
    assert!(glob_match("**", ""));
    // the parts do not overlap, and the ends of the name are fixed
    assert!(!glob_match("ab*ba", "aba"));
    assert!(!glob_match("a*a", "a"));
    assert!(!glob_match("x*", "ax"));
    assert!(!glob_match("*x", "xa"));
    assert!(glob_match("*.dll", "kernelx.dll"));
    // a name without a star is the whole name
    assert!(!glob_match("kernelx.dll", "kernelx.dll.bak"));
}

#[test]
fn return_specs() {
    assert_eq!(parse_ret("E_NOTIMPL"), Some(0x8000_4001));
    assert_eq!(parse_ret("0x10"), Some(16));
    assert_eq!(parse_ret("-1"), Some(u64::MAX));
    assert_eq!(parse_ret("7"), Some(7));
    assert_eq!(parse_ret("bogus"), None);
}

#[test]
fn cstr_out() {
    let mut buf = [0u8; 8];
    let mut used = 0usize;
    unsafe {
        assert_eq!(write_cstr_out("abc", buf.as_mut_ptr(), 8, &mut used), S_OK);
        assert_eq!(used, 4);
        assert_eq!(&buf[..4], b"abc\0");
        assert_eq!(write_cstr_out("toolongstr", buf.as_mut_ptr(), 8, &mut used), E_NOT_SUFFICIENT_BUFFER);
        assert_eq!(used, 11);
    }
}

#[test]
fn ansi_out_encodes_codepage_and_truncates_on_char_boundaries() {
    use windows_sys::Win32::Foundation::{GetLastError, SetLastError, ERROR_INSUFFICIENT_BUFFER};
    use windows_sys::Win32::Globalization::{GetACP, MultiByteToWideChar, CP_UTF8};

    unsafe fn decode_cp(bytes: &[u8], cp: u32) -> String {
        let nul = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        if nul == 0 {
            return String::new();
        }
        let n = MultiByteToWideChar(cp, 0, bytes.as_ptr(), nul as i32, std::ptr::null_mut(), 0);
        assert!(n > 0);
        let mut w = vec![0u16; n as usize];
        MultiByteToWideChar(cp, 0, bytes.as_ptr(), nul as i32, w.as_mut_ptr(), n);
        String::from_utf16_lossy(&w)
    }

    unsafe {
        // Null / zero-size / empty edge cases.
        let mut tiny = [0xAAu8; 4];
        assert_eq!(write_ansi_out("abc", std::ptr::null_mut(), 4), 0);
        assert_eq!(write_ansi_out("abc", tiny.as_mut_ptr(), 0), 0);
        assert_eq!(write_ansi_out("", tiny.as_mut_ptr(), 1), 0);
        assert_eq!(tiny[0], 0);

        // CP1252: non-ASCII French path encodes as single bytes (0xC9 / 0xE9), not UTF-8.
        let fr = "C:\\Jeux\\Été\\game.exe";
        let mut buf = [0xCCu8; 64];
        let n = write_codepage_out(fr, 1252, buf.as_mut_ptr(), buf.len() as u32);
        assert_eq!(n, 20);
        assert_eq!(buf[n as usize], 0);
        assert_eq!(decode_cp(&buf, 1252), fr);

        // CP1250: Central European diacritics ("Č" = 0xC8, "Ž" = 0x8E) round-trip cleanly.
        let cz = "C:\\Hry\\Český_Život\\game.exe";
        buf.fill(0xCC);
        let n = write_codepage_out(cz, 1250, buf.as_mut_ptr(), buf.len() as u32);
        assert_eq!(n, 27);
        assert_eq!(buf[n as usize], 0);
        assert_eq!(decode_cp(&buf, 1250), cz);

        // CJK character outside CP1252 maps cleanly to the codepage default char ('?').
        let cjk = "C:\\Games\\漢\\game.exe";
        buf.fill(0xCC);
        let n = write_codepage_out(cjk, 1252, buf.as_mut_ptr(), buf.len() as u32);
        assert_eq!(n, 19);
        assert_eq!(buf[n as usize], 0);
        assert_eq!(decode_cp(&buf, 1252), "C:\\Games\\?\\game.exe");

        // Active CP_ACP round-trip through write_ansi_out -> from_ansi_ptr.
        let acp = GetACP();
        let sample = match acp {
            1250 => cz,
            1252 | 65001 => fr,
            _ => "C:\\Games\\Title\\game.exe",
        };
        buf.fill(0xCC);
        let n = write_ansi_out(sample, buf.as_mut_ptr(), buf.len() as u32);
        assert!(n > 0 && (n as usize) < buf.len());
        assert_eq!(buf[n as usize], 0);
        assert_eq!(from_ansi_ptr(buf.as_ptr()).as_deref(), Some(sample));

        // Active CP_ACP with CJK path: round-trips if ACP supports it, else substitutes '?' cleanly.
        buf.fill(0xCC);
        let n = write_ansi_out(cjk, buf.as_mut_ptr(), buf.len() as u32);
        assert!(n > 0 && (n as usize) < buf.len());
        assert_eq!(buf[n as usize], 0);
        let decoded_cjk = from_ansi_ptr(buf.as_ptr()).unwrap();
        assert!(
            decoded_cjk == cjk || decoded_cjk == "C:\\Games\\?\\game.exe",
            "unexpected CP_ACP ({acp}) round-trip for CJK path: {decoded_cjk:?}"
        );

        // DBCS truncation (CP932, 2 bytes per Hiragana char): never splits a lead/trail byte.
        let jp = "あいう";
        buf.fill(0xCC);
        SetLastError(0);
        assert_eq!(write_codepage_out(jp, 932, buf.as_mut_ptr(), 2), 2);
        assert_eq!(GetLastError(), ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(buf[0], 0);

        buf.fill(0xCC);
        SetLastError(0);
        assert_eq!(write_codepage_out(jp, 932, buf.as_mut_ptr(), 4), 4);
        assert_eq!(GetLastError(), ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(decode_cp(&buf, 932), "あ");
        assert_eq!(buf[2], 0);

        buf.fill(0xCC);
        SetLastError(0);
        assert_eq!(write_codepage_out(jp, 932, buf.as_mut_ptr(), 5), 5);
        assert_eq!(GetLastError(), ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(decode_cp(&buf, 932), "あい");
        assert_eq!(buf[4], 0);

        buf.fill(0xCC);
        assert_eq!(write_codepage_out(jp, 932, buf.as_mut_ptr(), 7), 6);
        assert_eq!(decode_cp(&buf, 932), jp);
        assert_eq!(buf[6], 0);

        // UTF-8 truncation with a 4-byte emoji (UTF-16 surrogate pair): never splits codepoint.
        let emoji = "a😀b";
        buf.fill(0xCC);
        SetLastError(0);
        assert_eq!(write_codepage_out(emoji, CP_UTF8, buf.as_mut_ptr(), 5), 5);
        assert_eq!(GetLastError(), ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(&buf[..2], b"a\0");

        buf.fill(0xCC);
        SetLastError(0);
        assert_eq!(write_codepage_out(emoji, CP_UTF8, buf.as_mut_ptr(), 6), 6);
        assert_eq!(GetLastError(), ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(decode_cp(&buf, CP_UTF8), "a😀");
        assert_eq!(buf[5], 0);
    }
}

#[test]
fn pages_writable_and_checked_write_respect_page_protections() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION,
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY,
        PAGE_READWRITE,
    };
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), 5 << 12, MEM_RESERVE, PAGE_NOACCESS) as usize;
        assert_ne!(base, 0);
        // Pages 0..4 committed RW; page 4 stays reserved (uncommitted).
        assert_ne!(VirtualAlloc(base as *const c_void, 4 << 12, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
        std::ptr::write_bytes(base as *mut u8, 0x11, 4 << 12);
        let mut old = 0;
        assert_ne!(VirtualProtect((base + (1 << 12)) as *const c_void, 1 << 12, PAGE_READONLY, &mut old), 0);
        assert_ne!(VirtualProtect((base + (2 << 12)) as *const c_void, 1 << 12, PAGE_NOACCESS, &mut old), 0);
        assert_ne!(VirtualProtect((base + (3 << 12)) as *const c_void, 1 << 12, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);

        // pages_writable accepts committed RW and rejects RO, NOACCESS, GUARD, uncommitted, and 0/overflow.
        assert!(pages_writable(base, 1 << 12));
        assert!(pages_writable(0, 0));
        assert!(!pages_writable(0, 4));
        assert!(!pages_writable(usize::MAX - 2, 8));
        assert!(!pages_writable(base + (1 << 12), 16));
        assert!(!pages_writable(base + (2 << 12), 16));
        assert!(!pages_writable(base + (3 << 12), 16));
        assert!(!pages_writable(base + (4 << 12), 16));
        assert!(!pages_writable(base + (1 << 12) - 4, 8)); // spans RW -> RO

        // write_current_process_checked writes committed RW and rejects RO, NOACCESS, uncommitted.
        let payload = [0xA5u8, 0x5A, 0x3C, 0xC3];
        assert!(write_current_process_checked(base + 16, &payload));
        assert_eq!(std::slice::from_raw_parts((base + 16) as *const u8, payload.len()), &payload);
        assert!(!write_current_process_checked(base + (1 << 12), &payload));
        assert_eq!(*((base + (1 << 12)) as *const u8), 0x11);
        assert!(!write_current_process_checked(base + (2 << 12), &payload));
        assert!(!write_current_process_checked(base + (4 << 12), &payload));
        assert!(!write_current_process_checked(0, &payload));
        assert!(write_current_process_checked(0, &[]));

        // Simulated Wine path rejects guard page without consuming PAGE_GUARD.
        let wine_guard = write_current_process_with(
            base + (3 << 12),
            &payload,
            true,
            |_, _| panic!("Wine path must not invoke NtWriteVirtualMemory"),
            |addr, len| pages_writable(addr, len),
            |addr, data| std::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len()),
        );
        assert!(!wine_guard);
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(VirtualQuery((base + (3 << 12)) as *const c_void, &mut m, std::mem::size_of_val(&m)), 0);
        assert_ne!(m.Protect & PAGE_GUARD, 0, "guard page must remain intact");

        // Simulated Wine path copies into verified RW memory.
        let payload2 = [0xDEu8, 0xAD, 0xBE, 0xEF];
        let wine_ok = write_current_process_with(
            base + 32,
            &payload2,
            true,
            |_, _| panic!("Wine path must not invoke NtWriteVirtualMemory"),
            |addr, len| pages_writable(addr, len),
            |addr, data| std::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len()),
        );
        assert!(wine_ok);
        assert_eq!(std::slice::from_raw_parts((base + 32) as *const u8, payload2.len()), &payload2);

        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn write_current_process_fallback_handles_status_access_denied() {
    let mut dst = [0u8; 4];
    let src = [1u8, 2, 3, 4];
    let addr = dst.as_mut_ptr() as usize;

    // Non-Wine STATUS_ACCESS_DENIED falls back to checked direct copy when writable.
    let ok = unsafe {
        write_current_process_with(
            addr,
            &src,
            false,
            |_, _| (STATUS_ACCESS_DENIED, 0),
            |_, _| true,
            |a, d| std::ptr::copy_nonoverlapping(d.as_ptr(), a as *mut u8, d.len()),
        )
    };
    assert!(ok);
    assert_eq!(dst, src);

    // Non-Wine STATUS_ACCESS_DENIED refuses copy if pages are not writable.
    let mut copied = false;
    let denied_unwritable = unsafe {
        write_current_process_with(
            addr,
            &src,
            false,
            |_, _| (STATUS_ACCESS_DENIED, 0),
            |_, _| false,
            |_, _| copied = true,
        )
    };
    assert!(!denied_unwritable);
    assert!(!copied);

    // Non-Wine non-ACCESS_DENIED failure (e.g. STATUS_ACCESS_VIOLATION) does not fall back.
    let av = unsafe {
        write_current_process_with(
            addr,
            &src,
            false,
            |_, _| (0xC000_0005u32 as i32, 0),
            |_, _| panic!("must not fall back after STATUS_ACCESS_VIOLATION"),
            |_, _| panic!("must not copy after STATUS_ACCESS_VIOLATION"),
        )
    };
    assert!(!av);

    // Partial write does not fall back or report success.
    let partial = unsafe {
        write_current_process_with(
            addr,
            &src,
            false,
            |_, _| (0, 2),
            |_, _| panic!("must not fall back after partial write"),
            |_, _| panic!("must not copy after partial write"),
        )
    };
    assert!(!partial);
}

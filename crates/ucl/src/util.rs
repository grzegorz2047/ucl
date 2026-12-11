//! Small helpers shared by all modules: strings, HRESULTs, GDK-style string outputs.

use std::ffi::c_void;

pub type HRESULT = i32;

pub const S_OK: HRESULT = 0;
pub const S_FALSE: HRESULT = 1;
pub const E_NOTIMPL: HRESULT = 0x8000_4001u32 as i32;
pub const E_NOINTERFACE: HRESULT = 0x8000_4002u32 as i32;
pub const E_POINTER: HRESULT = 0x8000_4003u32 as i32;
pub const E_ABORT: HRESULT = 0x8000_4004u32 as i32;
pub const E_FAIL: HRESULT = 0x8000_4005u32 as i32;
pub const E_PENDING: HRESULT = 0x8000_000Au32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;
pub const E_OUTOFMEMORY: HRESULT = 0x8007_000Eu32 as i32;
pub const E_NOT_SUFFICIENT_BUFFER: HRESULT = 0x8007_007Au32 as i32;
pub const E_NOT_FOUND: HRESULT = 0x8007_0490u32 as i32;
pub const E_NOT_SUPPORTED: HRESULT = 0x8007_0032u32 as i32;

pub fn hresult_from_win32(code: u32) -> HRESULT {
    if code == 0 {
        0
    } else {
        ((code & 0xFFFF) | 0x8007_0000) as i32
    }
}

/// Parse a return value spec used by the stub DB and config: "E_NOTIMPL", "S_OK",
/// "0x80004001", "-1", "42".
pub fn parse_ret(s: &str) -> Option<u64> {
    let t = s.trim();
    let named = match t.to_ascii_uppercase().as_str() {
        "S_OK" | "0" | "FALSE" | "NULL" => Some(0u64),
        "S_FALSE" | "TRUE" => Some(1),
        "E_NOTIMPL" => Some(E_NOTIMPL as u32 as u64),
        "E_NOINTERFACE" => Some(E_NOINTERFACE as u32 as u64),
        "E_FAIL" => Some(E_FAIL as u32 as u64),
        "E_ABORT" => Some(E_ABORT as u32 as u64),
        "E_INVALIDARG" => Some(E_INVALIDARG as u32 as u64),
        "E_NOT_SUPPORTED" => Some(E_NOT_SUPPORTED as u32 as u64),
        _ => None,
    };
    if named.is_some() {
        return named;
    }
    if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return u64::from_str_radix(h, 16).ok();
    }
    if let Some(n) = t.strip_prefix('-') {
        return n.parse::<u64>().ok().map(|v| (v as i64).wrapping_neg() as u64);
    }
    t.parse::<u64>().ok()
}

/// UTF-16, NUL-terminated.
pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

pub unsafe fn wcslen(p: *const u16) -> usize {
    let mut n = 0;
    while *p.add(n) != 0 {
        n += 1;
    }
    n
}

pub unsafe fn from_wide_ptr(p: *const u16) -> Option<String> {
    if p.is_null() {
        return None;
    }
    let n = wcslen(p);
    Some(String::from_utf16_lossy(std::slice::from_raw_parts(p, n)))
}

pub unsafe fn from_cstr_ptr(p: *const u8) -> Option<String> {
    if p.is_null() {
        return None;
    }
    Some(
        std::ffi::CStr::from_ptr(p as *const std::ffi::c_char)
            .to_string_lossy()
            .into_owned(),
    )
}

/// ANSI (current code page) → String. Falls back to lossy UTF-8.
pub unsafe fn from_ansi_ptr(p: *const u8) -> Option<String> {
    from_code_page_ptr(p, windows_sys::Win32::Globalization::CP_ACP)
}

pub(crate) unsafe fn from_file_ansi_ptr(p: *const u8) -> Option<String> {
    use windows_sys::Win32::Globalization::{CP_ACP, CP_OEMCP};
    use windows_sys::Win32::Storage::FileSystem::AreFileApisANSI;
    if p.is_null() {
        return None;
    }
    let code_page = if AreFileApisANSI() != 0 {
        CP_ACP
    } else {
        CP_OEMCP
    };
    from_code_page_ptr(p, code_page)
}

unsafe fn from_code_page_ptr(p: *const u8, code_page: u32) -> Option<String> {
    use windows_sys::Win32::Globalization::MultiByteToWideChar;
    if p.is_null() {
        return None;
    }
    let len = std::ffi::CStr::from_ptr(p as *const std::ffi::c_char).to_bytes().len();
    if len == 0 {
        return Some(String::new());
    }
    let n = MultiByteToWideChar(code_page, 0, p, len as i32, std::ptr::null_mut(), 0);
    if n <= 0 {
        return from_cstr_ptr(p);
    }
    let mut buf = vec![0u16; n as usize];
    MultiByteToWideChar(code_page, 0, p, len as i32, buf.as_mut_ptr(), n);
    Some(String::from_utf16_lossy(&buf))
}

/// The process runs under Wine (its ntdll exports `wine_get_version`).
pub fn under_wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    static WINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // SAFETY: ntdll is always loaded; both names are NUL-terminated.
    *WINE.get_or_init(|| unsafe {
        GetProcAddress(GetModuleHandleA(c"ntdll.dll".as_ptr() as *const u8), c"wine_get_version".as_ptr() as *const u8).is_some()
    })
}

/// NTSTATUS returned by Wine's `NtWriteVirtualMemory` when `wineserver` cannot use `ptrace`
/// (e.g. restricted environments or stubbed `ptrace`), even for `GetCurrentProcess()`.
const STATUS_ACCESS_DENIED: i32 = 0xC000_0022u32 as i32;

/// Whether every page covering `[at, at + len)` is committed, writable, and not a guard page.
pub unsafe fn pages_writable(at: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD};
    if len == 0 {
        return true;
    }
    let Some(limit) = at.checked_add(len) else { return false };
    if at == 0 {
        return false;
    }
    let mut p = at;
    while p < limit {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(p as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0 || m.RegionSize == 0 {
            return false;
        }
        if m.State != MEM_COMMIT || m.Protect & 0xCC == 0 || m.Protect & PAGE_GUARD != 0 {
            return false;
        }
        let end = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        if end <= p {
            return false;
        }
        p = end.min(limit);
    }
    true
}

unsafe fn nt_write_current_process(at: usize, bytes: &[u8]) -> (i32, usize) {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    #[link(name = "ntdll", kind = "raw-dylib")]
    extern "system" {
        fn NtWriteVirtualMemory(process: HANDLE, at: *mut c_void, data: *const c_void, len: usize, done: *mut usize) -> i32;
    }
    let mut done = 0usize;
    let status = NtWriteVirtualMemory(GetCurrentProcess(), at as *mut c_void, bytes.as_ptr().cast(), bytes.len(), &mut done);
    (status, done)
}

unsafe fn write_current_process_with(
    at: usize,
    bytes: &[u8],
    wine: bool,
    try_nt_write: impl FnOnce(usize, &[u8]) -> (i32, usize),
    check_writable: impl FnOnce(usize, usize) -> bool,
    direct_copy: impl FnOnce(usize, &[u8]),
) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if at == 0 || at.checked_add(bytes.len()).is_none() {
        return false;
    }
    if !wine {
        let (status, done) = try_nt_write(at, bytes);
        if status >= 0 && done == bytes.len() {
            return true;
        }
        if status != STATUS_ACCESS_DENIED {
            return false;
        }
    }
    if !check_writable(at, bytes.len()) {
        return false;
    }
    direct_copy(at, bytes);
    true
}

/// Copy `bytes` into the current process at `at`, returning `false` if `[at, at + bytes.len())`
/// is not committed writable memory.
///
/// On native Windows, uses `NtWriteVirtualMemory(GetCurrentProcess(), ...)` so concurrent unmaps
/// return an error status rather than faulting. Under Wine, `NtWriteVirtualMemory` always calls
/// `wineserver` `ptrace` even for `GetCurrentProcess()` and fails with `STATUS_ACCESS_DENIED`
/// whenever `ptrace` is unavailable or restricted; in that case (or on `STATUS_ACCESS_DENIED`),
/// verify page writability via `VirtualQuery` (leaving read-only, no-access, uncommitted, and
/// guard pages untouched) and copy directly.
pub unsafe fn write_current_process_checked(at: usize, bytes: &[u8]) -> bool {
    // (pages committed on first use, which are reserved to the OS: a kernel write there fails)
    crate::hle::kernelx::lazy::ensure_sparse(at, bytes.len());
    write_current_process_with(
        at,
        bytes,
        under_wine(),
        |addr, data| nt_write_current_process(addr, data),
        |addr, len| {
            crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(addr, len))
                || pages_writable(addr, len)
        },
        |addr, data| std::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len()),
    )
}

/// Normalised DLL key: lower-case file name, ".dll" appended when no extension.
pub fn dll_key(name: &str) -> String {
    let base = name.rsplit(['\\', '/']).next().unwrap_or(name);
    let mut s = base.trim().to_ascii_lowercase();
    if !s.contains('.') {
        s.push_str(".dll");
    }
    s
}

/// Simple glob: `*` stands for any run of characters (also none), anywhere and as often as the
/// pattern has it ("api-ms-win-core-*", "api-ms-win-*-l1-1-*.dll"); every other character
/// stands for itself.
pub fn glob_match(pattern: &str, s: &str) -> bool {
    let mut parts = pattern.split('*');
    let Some(mut rest) = s.strip_prefix(parts.next().unwrap_or("")) else { return false };
    let mut parts: Vec<&str> = parts.collect();
    // no `*`: the whole name; else the last part is the tail, and the parts between the stars
    // are taken in order, each at its first place
    let Some(tail) = parts.pop() else { return rest.is_empty() };
    for part in parts {
        match rest.find(part) {
            Some(i) => rest = &rest[i + part.len()..],
            None => return false,
        }
    }
    rest.ends_with(tail)
}

/// GDK-style "copy string into caller buffer" helper: `size` includes the terminator.
pub unsafe fn write_cstr_out(src: &str, buf: *mut u8, size: usize, used: *mut usize) -> HRESULT {
    let needed = src.len() + 1;
    if !used.is_null() {
        *used = needed;
    }
    if buf.is_null() || size < needed {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    std::ptr::copy_nonoverlapping(src.as_ptr(), buf, src.len());
    *buf.add(src.len()) = 0;
    S_OK
}

/// Win32-style "copy wide string" (GetModuleFileNameW semantics): returns chars written
/// (without terminator) or `size` when truncated.
pub unsafe fn write_wide_out(src: &str, buf: *mut u16, size: u32) -> u32 {
    if buf.is_null() || size == 0 {
        return 0;
    }
    let w: Vec<u16> = src.encode_utf16().collect();
    let n = w.len().min(size as usize - 1);
    std::ptr::copy_nonoverlapping(w.as_ptr(), buf, n);
    *buf.add(n) = 0;
    if w.len() >= size as usize {
        windows_sys::Win32::Foundation::SetLastError(122); // ERROR_INSUFFICIENT_BUFFER
        size
    } else {
        n as u32
    }
}

/// Encode `src` into `buf` (capacity `size` bytes, including NUL) using Windows `codepage`
/// (`GetModuleFileNameA` semantics): returns bytes written (without terminator), or `size` with
/// `ERROR_INSUFFICIENT_BUFFER` when truncated. Truncation always stops at a complete character
/// boundary so multi-byte sequences (DBCS / UTF-8) and UTF-16 surrogate pairs are never split.
unsafe fn write_codepage_out(src: &str, codepage: u32, buf: *mut u8, size: u32) -> u32 {
    use windows_sys::Win32::Foundation::{SetLastError, ERROR_INSUFFICIENT_BUFFER};
    use windows_sys::Win32::Globalization::WideCharToMultiByte;

    if buf.is_null() || size == 0 {
        return 0;
    }
    let w: Vec<u16> = src.encode_utf16().collect();
    if w.is_empty() {
        // SAFETY: `buf` is non-null and `size >= 1`.
        *buf = 0;
        return 0;
    }
    let Ok(w_len) = i32::try_from(w.len()) else {
        // SAFETY: `buf` is non-null and `size >= 1`.
        *buf = 0;
        return 0;
    };
    let needed = WideCharToMultiByte(
        codepage,
        0,
        w.as_ptr(),
        w_len,
        std::ptr::null_mut(),
        0,
        std::ptr::null(),
        std::ptr::null_mut(),
    );
    if needed <= 0 {
        // SAFETY: `buf` is non-null and `size >= 1`.
        *buf = 0;
        return 0;
    }
    let cap = (size as usize - 1).min(i32::MAX as usize);
    if (needed as usize) <= cap {
        let written = WideCharToMultiByte(
            codepage,
            0,
            w.as_ptr(),
            w_len,
            buf,
            needed,
            std::ptr::null(),
            std::ptr::null_mut(),
        );
        if written <= 0 {
            // SAFETY: `buf` is non-null and `size >= 1`.
            *buf = 0;
            return 0;
        }
        // SAFETY: `written <= needed <= cap <= size - 1`, so `buf.add(written)` is in bounds.
        *buf.add(written as usize) = 0;
        return written as u32;
    }

    let written = if cap == 0 {
        0
    } else {
        let mut bounds = Vec::with_capacity(src.len() + 1);
        bounds.push(0usize);
        let mut u16_pos = 0usize;
        for ch in src.chars() {
            u16_pos += ch.len_utf16();
            bounds.push(u16_pos);
        }
        let mut lo = 0usize;
        let mut hi = bounds.len() - 1;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let n = WideCharToMultiByte(
                codepage,
                0,
                w.as_ptr(),
                bounds[mid] as i32,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            if n >= 0 && (n as usize) <= cap {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let fit_u16 = bounds[lo];
        if fit_u16 == 0 {
            0
        } else {
            let n = WideCharToMultiByte(
                codepage,
                0,
                w.as_ptr(),
                fit_u16 as i32,
                buf,
                cap as i32,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            n.max(0) as usize
        }
    };
    // SAFETY: `written <= cap <= size - 1`, so `buf.add(written)` is in bounds.
    *buf.add(written) = 0;
    SetLastError(ERROR_INSUFFICIENT_BUFFER);
    size
}

/// Win32-style "copy ANSI string" (GetModuleFileNameA semantics): converts `src` to `CP_ACP`,
/// NUL-terminates, and returns bytes written (without terminator) or `size` when truncated.
pub unsafe fn write_ansi_out(src: &str, buf: *mut u8, size: u32) -> u32 {
    write_codepage_out(src, windows_sys::Win32::Globalization::CP_ACP, buf, size)
}

/// Wrapper to keep raw pointers in statics.
#[derive(Clone, Copy, Debug)]
pub struct SendPtr(pub *mut c_void);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[cfg(test)]
mod tests;

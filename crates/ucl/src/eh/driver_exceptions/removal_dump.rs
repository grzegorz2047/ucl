//! `UCL_DRIVER_REMOVAL_DUMP=1`: a minidump of the process at the moment D3D12 removes the device.
//!
//! The NVIDIA user-mode driver removes the device on its own inside a sparse ExecuteCommandLists;
//! D3D12Core then prints "D3D12: Removing Device." with OutputDebugStringA, which raises
//! DBG_PRINTEXCEPTION_C on that very thread, while the driver's state is still as it was. The
//! vectored handler (`front_handler`, or the crash handler's until the device is made) matches the
//! text; on the first match only, on that thread:
//! * first the dump, written by a second ucl.exe (`--ucl-minidump`, the first thing `main` looks
//!   at), while this thread waits for it (`UCL_DRIVER_REMOVAL_DUMP_WAIT_MS`, 60 s by default,
//!   1 s to 10 min), so the exception's pointers stay valid. Out of process because
//!   MiniDumpWriteDump suspends the other threads of the process it runs in and can then wait for
//!   a heap or driver lock one of them holds. Not the full memory (the process has some 21 GB
//!   private): data segments, what the stacks point to, threads, handles, unloaded modules and
//!   the memory map.
//! * before the child, with `UCL_NV_SHADER_HEAP`, the NVIDIA driver's shader code heaps read onto
//!   the stack (`nv_shader_heap::removal_sample`: no allocation, no lock), logged after it.
//! * then one line with the time, the thread and its callers (and the whole ring of driver
//!   exceptions with `UCL_TRACE_DRIVER_EXCEPTIONS`), the sparse submit ring
//!   (`sparse_submit_ring::log_report`) and the child's result.
//!
//! The thread is inside the driver and D3D12Core with their locks held: until the child runs,
//! nothing here allocates or asks the loader (the command line is made in `arm` and filled in
//! place; CreateProcessW itself may still do both). The callers are named by the driver table or
//! as bare addresses, never through the loader. Past the wait the child is left to finish, not
//! ended: a child ended inside MiniDumpWriteDump would leave our threads suspended.
//!
//! The dump goes next to the log: `removal-<pid>-<uptime ms>.dmp`. Then the exception goes on to
//! the next handler as before. Off by default and never set on the PS5.

use std::ffi::{OsStr, OsString};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use windows_sys::Win32::System::Diagnostics::Debug::{
    EXCEPTION_POINTERS, MINIDUMP_EXCEPTION_INFORMATION, MINIDUMP_TYPE, MiniDumpWithDataSegs, MiniDumpWithFullMemoryInfo, MiniDumpWithHandleData,
    MiniDumpWithIndirectlyReferencedMemory, MiniDumpWithProcessThreadData, MiniDumpWithThreadInfo, MiniDumpWithUnloadedModules,
};

/// The first argument of the child that writes the dump.
pub(crate) const CHILD_FLAG: &str = "--ucl-minidump";
/// What D3D12Core prints when it removes the device (then a full stop and a line feed).
pub(crate) const REMOVING: &[u8] = b"D3D12: Removing Device";
/// bytes of a debug print looked at
pub(crate) const TEXT: usize = 64;
/// DBG_PRINTEXCEPTION_C: [0] length with the zero, [1] the text
const PRINT: u32 = 0x4001_0006;
/// DBG_PRINTEXCEPTION_WIDE_C: [0], [1] the wide text; [2], [3] the same as bytes
const PRINT_WIDE: u32 = 0x4001_000A;
/// how long the faulting thread waits for the child by default, and the bounds of the switch
const WAIT_MS: u32 = 60_000;
const WAIT_MIN_MS: u32 = 1_000;
const WAIT_MAX_MS: u32 = 600_000;
/// digits of the fields `Line::fill` writes: thread (decimal), pointers (hex after `0x`), uptime ms
const TID_DIGITS: usize = 10;
const PTR_DIGITS: usize = 16;
const MS_DIGITS: usize = 12;

/// No full memory: data segments, what the stacks point to, threads, handles, unloaded modules,
/// the memory map, the PEB and TEBs.
pub(crate) const DUMP_TYPE: MINIDUMP_TYPE = MiniDumpWithDataSegs
    | MiniDumpWithIndirectlyReferencedMemory
    | MiniDumpWithThreadInfo
    | MiniDumpWithUnloadedModules
    | MiniDumpWithHandleData
    | MiniDumpWithFullMemoryInfo
    | MiniDumpWithProcessThreadData;

/// The child's steps, in its exit code (`exit_code`).
pub(crate) const STEP_ARGS: u32 = 1;
pub(crate) const STEP_OPEN_PROCESS: u32 = 2;
pub(crate) const STEP_CREATE_FILE: u32 = 3;
pub(crate) const STEP_LOAD_DBGHELP: u32 = 4;
pub(crate) const STEP_FIND_FUNCTION: u32 = 5;
pub(crate) const STEP_WRITE: u32 = 6;

/// What `arm` read and prepared, outside the handler.
struct Armed {
    /// our executable, zero-terminated (its own module, not the main image the title becomes)
    exe: Vec<u16>,
    dir: PathBuf,
    wait_ms: u32,
    /// the child's command line, filled in place at the removal
    line: std::sync::Mutex<Line>,
}

/// `UCL_DRIVER_REMOVAL_DUMP=1`: read once in `arm`; None until then or when off.
static ARMED: OnceLock<Option<Armed>> = OnceLock::new();
/// The first removal took the dump (or tried).
static FIRED: AtomicBool = AtomicBool::new(false);
/// `removal` calls (tests: the hook fires once)
#[cfg(test)]
pub(crate) static REMOVALS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Whether the switch is on (one load).
pub(crate) fn on() -> bool {
    matches!(ARMED.get(), Some(Some(_)))
}

/// From `driver_exceptions::start`: reads the switches; with it on, finds our executable and the
/// folder and says where the dump will go. Whether it is on.
pub(crate) fn arm() -> bool {
    ARMED
        .get_or_init(|| {
            if !matches!(std::env::var("UCL_DRIVER_REMOVAL_DUMP").ok().as_deref().map(str::trim), Some("1" | "true" | "on")) {
                return None;
            }
            let wait_ms = wait_ms(std::env::var("UCL_DRIVER_REMOVAL_DUMP_WAIT_MS").ok().as_deref());
            let dir = crate::log::dir().map(Path::to_path_buf).unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
            let Some(exe) = own_executable() else {
                crate::xlog_warn!("UCL_DRIVER_REMOVAL_DUMP: our executable not found: no dump");
                return None;
            };
            let pid = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessId() };
            let line = Line::new(&OsString::from_wide(&exe[..exe.len() - 1]), &dir, pid);
            crate::xlog_info!(
                "UCL_DRIVER_REMOVAL_DUMP: armed: when D3D12 removes the device, {} writes a minidump into {} (removal-<pid>-<uptime ms>.dmp), waited for up to {wait_ms} ms",
                String::from_utf16_lossy(&exe[..exe.len() - 1]),
                dir.display()
            );
            Some(Armed { exe, dir, wait_ms, line: std::sync::Mutex::new(line) })
        })
        .is_some()
}

/// `UCL_DRIVER_REMOVAL_DUMP_WAIT_MS` read: the default when unset or not a number, else within
/// 1 s to 10 min (never INFINITE, never no wait at all).
pub(crate) fn wait_ms(v: Option<&str>) -> u32 {
    v.and_then(|v| v.trim().parse::<u32>().ok()).map_or(WAIT_MS, |ms| ms.clamp(WAIT_MIN_MS, WAIT_MAX_MS))
}

/// The file of the module this code is in (ucl.exe): GetModuleFileNameW(NULL) would name the
/// title once it is the process's main image.
fn own_executable() -> Option<Vec<u16>> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleFileNameW, GetModuleHandleExW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    };
    unsafe {
        let mut h = std::ptr::null_mut();
        let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        if GetModuleHandleExW(flags, own_executable as *const () as *const u16, &mut h) == 0 {
            return None;
        }
        let mut buf = vec![0u16; 32_768];
        let n = GetModuleFileNameW(h, buf.as_mut_ptr(), buf.len() as u32) as usize;
        if n == 0 || n >= buf.len() {
            return None;
        }
        buf.truncate(n);
        buf.push(0);
        Some(buf)
    }
}

/// Where the bytes of a debug print are: (address, length) of its byte text, for the two print
/// exceptions with their parameters.
pub(crate) fn debug_text(code: u32, params: u32, info: &[usize]) -> Option<(usize, usize)> {
    let (p, n) = match code {
        PRINT if params >= 2 && info.len() >= 2 => (info[1], info[0]),
        PRINT_WIDE if params >= 4 && info.len() >= 4 => (info[3], info[2]),
        _ => return None,
    };
    (p != 0 && n != 0).then_some((p, n))
}

/// Up to `out.len()` bytes of the text at `p` (`len` long) into `out`, when readable; how many.
pub(crate) unsafe fn read_text(p: usize, len: usize, out: &mut [u8]) -> usize {
    let n = len.min(out.len());
    if p == 0 || n == 0 || !super::pages_readable(p, n) {
        return 0;
    }
    std::ptr::copy_nonoverlapping(p as *const u8, out.as_mut_ptr(), n);
    n
}

/// Whether a debug print's bytes (up to its first zero) start with D3D12's removal text.
pub(crate) fn is_removal(text: &[u8]) -> bool {
    let end = text.iter().position(|&b| b == 0).unwrap_or(text.len());
    text[..end].starts_with(REMOVING)
}

/// The handler's call, for every exception: one load with the switch off. On the first removal
/// print, the report and the dump (see the top).
pub(crate) unsafe fn check(info: *mut EXCEPTION_POINTERS) {
    let Some(Some(armed)) = ARMED.get() else { return };
    if FIRED.load(Ordering::Relaxed) || info.is_null() || (*info).ExceptionRecord.is_null() {
        return;
    }
    let rec = &*(*info).ExceptionRecord;
    let Some((p, len)) = debug_text(rec.ExceptionCode as u32, rec.NumberParameters, &rec.ExceptionInformation) else { return };
    let mut text = [0u8; TEXT];
    let n = read_text(p, len, &mut text);
    if !is_removal(&text[..n]) || FIRED.swap(true, Ordering::AcqRel) {
        return;
    }
    removal(armed, info);
}

unsafe fn removal(armed: &Armed, info: *mut EXCEPTION_POINTERS) {
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId};
    #[cfg(test)]
    REMOVALS.fetch_add(1, Ordering::Relaxed);
    let now = crate::log::uptime();
    let (pid, tid) = (GetCurrentProcessId(), GetCurrentThreadId());
    // the callers on the stack (no allocation, no loader)
    let mut frames = [0usize; super::FRAMES];
    let nframes = if (*info).ContextRecord.is_null() { 0 } else { super::walk(&*(*info).ContextRecord, &mut frames, super::FRAMES) };
    let uptime_ms = ((now * 1000.0) as u64).min(10u64.pow(MS_DIGITS as u32) - 1);
    // `UCL_NV_SHADER_HEAP`: the driver's shader code heaps as they are now (onto the stack, no
    // allocation, no lock), logged after the child
    let nv_heaps = crate::gpu::nv_shader_heap::removal_sample();
    // the dump first: the command line was made in `arm` (the lock is ours alone: FIRED)
    let started = std::time::Instant::now();
    let result = {
        let mut line = armed.line.lock().unwrap_or_else(|e| e.into_inner());
        line.fill(tid, info as usize, uptime_ms);
        run_child(&armed.exe, &mut line.wide, armed.wait_ms)
    };
    let ms = started.elapsed().as_millis();
    // then the report: names from the driver table only (the loader's lock may wait for this thread)
    let frames = if (*info).ContextRecord.is_null() {
        "none (no context)".to_string()
    } else {
        frames[..nframes].iter().map(|&a| super::describe_known(a)).collect::<Vec<_>>().join(" < ")
    };
    crate::xlog_error!("UCL_DRIVER_REMOVAL_DUMP: D3D12 removes the device at {now:.3} s on thread {tid}; frames: {frames}");
    super::log_report_by("D3D12 removing the device", false, &mut super::describe_known);
    crate::hle::d3d12x::sparse_submit_ring::log_report("removing device");
    if let Some(s) = &nv_heaps {
        crate::gpu::nv_shader_heap::log_snapshot("removing device", s);
    }
    let path = dump_path(&armed.dir, pid, uptime_ms);
    let size = std::fs::metadata(&path).map(|m| m.len());
    match result {
        Ok(code) => crate::xlog_error!(
            "UCL_DRIVER_REMOVAL_DUMP: {} after {ms} ms: child exit {code:#x} ({}), {}",
            path.display(),
            describe_exit(code),
            match size {
                Ok(s) => format!("{s} bytes"),
                Err(_) => "no file".to_string(),
            }
        ),
        Err(e) => crate::xlog_error!("UCL_DRIVER_REMOVAL_DUMP: {} after {ms} ms: {e}", path.display()),
    }
    crate::log::flush();
}

/// The dump's file in `dir`: `removal-<pid>-<uptime ms, 12 digits>.dmp`.
pub(crate) fn dump_path(dir: &Path, pid: u32, uptime_ms: u64) -> PathBuf {
    dir.join(format!("removal-{pid}-{uptime_ms:012}.dmp"))
}

/// The child's arguments after the executable: the flag, our pid, the faulting thread, the
/// address of its EXCEPTION_POINTERS here, the dump's path. The thread and the address have a
/// fixed width (`Line`).
pub(crate) fn child_args(pid: u32, tid: u32, pointers: usize, path: &Path) -> Vec<OsString> {
    vec![CHILD_FLAG.into(), pid.to_string().into(), format!("{tid:010}").into(), format!("{pointers:#018x}").into(), path.as_os_str().to_owned()]
}

/// The child's command line made in `arm` for thread 0, address 0 and uptime 0 (`dump_path`),
/// zero-terminated, with where those fields are: `fill` writes them in place, so nothing is
/// allocated at the removal.
pub(crate) struct Line {
    pub(crate) wide: Vec<u16>,
    tid_at: usize,
    ptr_at: usize,
    ms_at: usize,
}

impl Line {
    pub(crate) fn new(exe: &OsStr, dir: &Path, pid: u32) -> Line {
        let args = child_args(pid, 0, 0, &dump_path(dir, pid, 0));
        let mut wide = Vec::new();
        push_quoted(exe, &mut wide);
        let mut at = [0usize; 5];
        for (i, a) in args.iter().enumerate() {
            wide.push(b' ' as u16);
            at[i] = wide.len();
            push_quoted(a, &mut wide);
        }
        // (the path ends in ".dmp", then its closing quote when it has one)
        let end = wide.len() - usize::from(wide.last() == Some(&(b'"' as u16)));
        let ms_at = end - ".dmp".len() - MS_DIGITS;
        wide.push(0);
        Line { wide, tid_at: at[2], ptr_at: at[3] + "0x".len(), ms_at }
    }

    /// The thread, the pointers' address and the uptime in ms (below 10^12), in place.
    pub(crate) fn fill(&mut self, tid: u32, pointers: usize, uptime_ms: u64) {
        put_digits(&mut self.wide[self.tid_at..self.tid_at + TID_DIGITS], tid as u64, 10);
        put_digits(&mut self.wide[self.ptr_at..self.ptr_at + PTR_DIGITS], pointers as u64, 16);
        put_digits(&mut self.wide[self.ms_at..self.ms_at + MS_DIGITS], uptime_ms, 10);
    }
}

/// `v` in `radix` (10 or 16, lower case), zero-padded to all of `out`.
fn put_digits(out: &mut [u16], mut v: u64, radix: u64) {
    for c in out.iter_mut().rev() {
        let d = (v % radix) as u8;
        *c = (if d < 10 { b'0' + d } else { b'a' + d - 10 }) as u16;
        v /= radix;
    }
}

/// What the child was asked for.
#[derive(Debug, PartialEq)]
pub(crate) struct ChildArgs {
    pub(crate) pid: u32,
    pub(crate) tid: u32,
    pub(crate) pointers: usize,
    pub(crate) path: PathBuf,
}

/// `child_args` read back (all five, nothing more).
pub(crate) fn parse_child_args(args: &[OsString]) -> Option<ChildArgs> {
    let [flag, pid, tid, pointers, path] = args else { return None };
    if flag != CHILD_FLAG || path.is_empty() {
        return None;
    }
    let pointers = pointers.to_str()?;
    Some(ChildArgs {
        pid: pid.to_str()?.parse().ok()?,
        tid: tid.to_str()?.parse().ok()?,
        pointers: usize::from_str_radix(pointers.strip_prefix("0x")?, 16).ok()?,
        path: PathBuf::from(path),
    })
}

/// One argument onto a command line, quoted as CommandLineToArgvW and the CRT read it back.
pub(crate) fn push_quoted(arg: &OsStr, out: &mut Vec<u16>) {
    let w: Vec<u16> = arg.encode_wide().collect();
    let (quote, slash, space, tab) = (b'"' as u16, b'\\' as u16, b' ' as u16, b'\t' as u16);
    if !w.is_empty() && !w.iter().any(|&c| c == quote || c == space || c == tab) {
        out.extend(w);
        return;
    }
    out.push(quote);
    let mut slashes = 0;
    for c in w {
        if c == slash {
            slashes += 1;
        } else {
            // (backslashes before a quote are doubled, and the quote escaped)
            if c == quote {
                out.extend(std::iter::repeat_n(slash, slashes + 1));
            }
            slashes = 0;
        }
        out.push(c);
    }
    // (and before the closing quote)
    out.extend(std::iter::repeat_n(slash, slashes));
    out.push(quote);
}

/// The whole command line, zero-terminated: the executable, then `args`.
#[cfg(test)]
pub(crate) fn command_line(exe: &OsStr, args: &[OsString]) -> Vec<u16> {
    let mut out = Vec::new();
    push_quoted(exe, &mut out);
    for a in args {
        out.push(b' ' as u16);
        push_quoted(a, &mut out);
    }
    out.push(0);
    out
}

/// The child's exit code for a failed step: the step in the top byte, the error's low 24 bits.
pub(crate) fn exit_code(step: u32, error: u32) -> u32 {
    (step << 24) | (error & 0xFF_FFFF)
}

/// A child's exit code in words.
pub(crate) fn describe_exit(code: u32) -> String {
    let step = match code >> 24 {
        0 if code == 0 => return "dump written".to_string(),
        STEP_ARGS => "arguments",
        STEP_OPEN_PROCESS => "OpenProcess",
        STEP_CREATE_FILE => "CreateFileW",
        STEP_LOAD_DBGHELP => "loading dbghelp.dll",
        STEP_FIND_FUNCTION => "GetProcAddress MiniDumpWriteDump",
        STEP_WRITE => "MiniDumpWriteDump",
        _ => return "ended otherwise (killed or crashed)".to_string(),
    };
    format!("{step} failed, error {:#x}", code & 0xFF_FFFF)
}

/// Starts `exe` (zero-terminated) with the command line `line` (zero-terminated, the executable
/// first; no window, no handles inherited) and waits up to `wait_ms` for it. Its exit code. Past
/// the wait it is left to finish: ended inside MiniDumpWriteDump, it would leave the threads it
/// suspended in our process suspended. Nothing is allocated until the child has started.
pub(crate) fn run_child(exe: &[u16], line: &mut [u16], wait_ms: u32) -> Result<u32, String> {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{
        CreateProcessW, GetExitCodeProcess, WaitForSingleObject, CREATE_NO_WINDOW, PROCESS_INFORMATION, STARTUPINFOW,
    };
    if exe.last() != Some(&0) || line.last() != Some(&0) {
        return Err("the executable or the command line is not zero-terminated".to_string());
    }
    unsafe {
        let mut si: STARTUPINFOW = std::mem::zeroed();
        si.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
        let mut pi: PROCESS_INFORMATION = std::mem::zeroed();
        let ok = CreateProcessW(exe.as_ptr(), line.as_mut_ptr(), std::ptr::null(), std::ptr::null(), 0, CREATE_NO_WINDOW, std::ptr::null(), std::ptr::null(), &si, &mut pi);
        if ok == 0 {
            return Err(format!("CreateProcessW failed, error {}", GetLastError()));
        }
        CloseHandle(pi.hThread);
        let r = match WaitForSingleObject(pi.hProcess, wait_ms) {
            WAIT_OBJECT_0 => {
                let mut code = 0u32;
                if GetExitCodeProcess(pi.hProcess, &mut code) != 0 {
                    Ok(code)
                } else {
                    Err(format!("GetExitCodeProcess failed, error {}", GetLastError()))
                }
            }
            WAIT_TIMEOUT => Err(format!("the child still runs after {wait_ms} ms: left to finish (the dump may show a later moment)")),
            _ => Err(format!("WaitForSingleObject failed, error {}", GetLastError())),
        };
        CloseHandle(pi.hProcess);
        r
    }
}

/// From `main`, before anything else: with `--ucl-minidump` first, writes the dump and gives the
/// exit code; otherwise None. Writes nothing but the dump.
pub fn child_main() -> Option<i32> {
    if std::env::args_os().nth(1).as_deref() != Some(OsStr::new(CHILD_FLAG)) {
        return None;
    }
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let code = match parse_child_args(&args) {
        Some(a) => unsafe { write_dump(&a) },
        None => exit_code(STEP_ARGS, 0),
    };
    Some(code as i32)
}

type MiniDumpWriteDump = unsafe extern "system" fn(
    windows_sys::Win32::Foundation::HANDLE,
    u32,
    windows_sys::Win32::Foundation::HANDLE,
    MINIDUMP_TYPE,
    *const MINIDUMP_EXCEPTION_INFORMATION,
    *const std::ffi::c_void,
    *const std::ffi::c_void,
) -> i32;

/// The child's work: the dump of `a.pid` into `a.path`, with the exception when there is one
/// (`tid`, `pointers` not 0). 0, or `exit_code` of the step that failed.
pub(crate) unsafe fn write_dump(a: &ChildArgs) -> u32 {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, GENERIC_WRITE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{CreateFileW, FlushFileBuffers, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL};
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32};
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_DUP_HANDLE, PROCESS_QUERY_INFORMATION, PROCESS_VM_READ};
    let process = OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ | PROCESS_DUP_HANDLE, 0, a.pid);
    if process.is_null() {
        return exit_code(STEP_OPEN_PROCESS, GetLastError());
    }
    let path: Vec<u16> = a.path.as_os_str().encode_wide().chain([0]).collect();
    let file = CreateFileW(path.as_ptr(), GENERIC_WRITE, 0, std::ptr::null(), CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, std::ptr::null_mut());
    if file == INVALID_HANDLE_VALUE {
        let e = GetLastError();
        CloseHandle(process);
        return exit_code(STEP_CREATE_FILE, e);
    }
    let done = |code: u32| {
        FlushFileBuffers(file);
        CloseHandle(file);
        CloseHandle(process);
        code
    };
    // (the system's: a dbghelp.dll beside ucl.exe is not taken)
    let dbghelp = LoadLibraryExW(windows_sys::w!("dbghelp.dll"), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
    if dbghelp.is_null() {
        return done(exit_code(STEP_LOAD_DBGHELP, GetLastError()));
    }
    let Some(f) = GetProcAddress(dbghelp, b"MiniDumpWriteDump\0".as_ptr()) else {
        return done(exit_code(STEP_FIND_FUNCTION, GetLastError()));
    };
    let write: MiniDumpWriteDump = std::mem::transmute(f);
    let exception = MINIDUMP_EXCEPTION_INFORMATION { ThreadId: a.tid, ExceptionPointers: a.pointers as *mut EXCEPTION_POINTERS, ClientPointers: 1 };
    let with = if a.tid != 0 && a.pointers != 0 { &exception as *const _ } else { std::ptr::null() };
    if write(process, a.pid, file, DUMP_TYPE, with, std::ptr::null(), std::ptr::null()) == 0 {
        return done(exit_code(STEP_WRITE, GetLastError()));
    }
    done(0)
}

#[cfg(test)]
mod tests;

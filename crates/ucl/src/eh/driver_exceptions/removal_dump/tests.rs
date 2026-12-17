#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn the_removal_print_matches_and_other_text_does_not() {
    assert!(is_removal(b"D3D12: Removing Device.\n\0"));
    assert!(is_removal(b"D3D12: Removing Device"));
    // (cut at 64 bytes: no zero seen)
    assert!(is_removal(b"D3D12: Removing Device. And a long tail that goes on past sixty-four"));
    for other in [
        &b"D3D12 ERROR: ID3D12Device::RemoveDevice: Device removal has been triggered\0"[..],
        b"D3D12: Removing Devic",
        b"D3D12: Removing\0Device.",
        b"\0D3D12: Removing Device.",
        b"d3d12: removing device.",
        b"",
    ] {
        assert!(!is_removal(other), "{}", String::from_utf8_lossy(other));
    }
}

#[test]
fn the_text_comes_from_the_two_print_exceptions_only() {
    assert_eq!(debug_text(0x4001_0006, 2, &[24, 0x1234, 0, 0]), Some((0x1234, 24)));
    assert_eq!(debug_text(0x4001_0006, 1, &[24, 0x1234, 0, 0]), None);
    assert_eq!(debug_text(0x4001_0006, 2, &[0, 0x1234, 0, 0]), None);
    assert_eq!(debug_text(0x4001_0006, 2, &[24, 0, 0, 0]), None);
    // the wide print: the bytes are [2], [3]
    assert_eq!(debug_text(0x4001_000A, 4, &[48, 0x1000, 24, 0x2000]), Some((0x2000, 24)));
    assert_eq!(debug_text(0x4001_000A, 2, &[48, 0x1000, 24, 0x2000]), None);
    assert_eq!(debug_text(0x4001_000A, 3, &[48, 0x1000, 24, 0x2000]), None);
    assert_eq!(debug_text(0xC000_0005, 2, &[24, 0x1234, 0, 0]), None);
    assert_eq!(debug_text(0x4001_0006, 2, &[24]), None);
}

#[test]
fn the_text_is_read_when_readable_only_and_at_most_the_buffer() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    let s = b"D3D12: Removing Device.\n\0";
    let mut out = [0u8; TEXT];
    unsafe {
        assert_eq!(read_text(s.as_ptr() as usize, s.len(), &mut out), s.len());
        assert!(is_removal(&out[..s.len()]));
        let long = [b'x'; 200];
        assert_eq!(read_text(long.as_ptr() as usize, long.len(), &mut out), TEXT);
        assert_eq!(read_text(0, 24, &mut out), 0);
        assert_eq!(read_text(s.as_ptr() as usize, 0, &mut out), 0);
        // reserved, not committed
        let p = VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_RESERVE, PAGE_READWRITE);
        assert!(!p.is_null());
        assert_eq!(read_text(p as usize, 24, &mut out), 0);
        VirtualFree(p, 0, MEM_RELEASE);
    }
}

#[test]
fn the_child_s_arguments_are_exact_and_read_back() {
    let path = PathBuf::from(r"C:\x y\logs\removal-1234-56789.dmp");
    let args = child_args(1234, 5678, 0x7ff6_1234_5670, &path);
    let want: Vec<OsString> =
        ["--ucl-minidump", "1234", "0000005678", "0x00007ff612345670",r"C:\x y\logs\removal-1234-56789.dmp"].iter().map(OsString::from).collect();
    assert_eq!(args, want);
    assert_eq!(parse_child_args(&args), Some(ChildArgs { pid: 1234, tid: 5678, pointers: 0x7ff6_1234_5670, path: path.clone() }));
    // anything else is not the child's
    assert_eq!(parse_child_args(&args[..4]), None);
    let mut more = args.clone();
    more.push("x".into());
    assert_eq!(parse_child_args(&more), None);
    let mut bad = args.clone();
    bad[3] = "00007ff612345670".into();
    assert_eq!(parse_child_args(&bad), None);
    bad = args.clone();
    bad[1] = "-1".into();
    assert_eq!(parse_child_args(&bad), None);
    bad = args.clone();
    bad[0] = "run".into();
    assert_eq!(parse_child_args(&bad), None);
    bad = args.clone();
    bad[4] = "".into();
    assert_eq!(parse_child_args(&bad), None);
}

#[test]
fn the_command_line_quotes_as_windows_reads_it() {
    let q = |s: &str| {
        let mut out = Vec::new();
        push_quoted(OsStr::new(s), &mut out);
        String::from_utf16(&out).unwrap()
    };
    assert_eq!(q("plain"), "plain");
    assert_eq!(q(r"C:\a\b.dmp"), r"C:\a\b.dmp");
    assert_eq!(q("a b"), "\"a b\"");
    assert_eq!(q(""), "\"\"");
    assert_eq!(q(r"C:\x y\"), r#""C:\x y\\""#);
    assert_eq!(q(r#"a"b"#), r#""a\"b""#);
    assert_eq!(q(r#"a\"b"#), r#""a\\\"b""#);
    let line = command_line(OsStr::new(r"C:\Program Files\ucl.exe"), &[OsString::from("--ucl-minidump"), OsString::from(r"C:\l g\r.dmp")]);
    assert_eq!(line.last(), Some(&0));
    assert_eq!(String::from_utf16(&line[..line.len() - 1]).unwrap(), r#""C:\Program Files\ucl.exe" --ucl-minidump "C:\l g\r.dmp""#);
}

#[test]
fn the_line_made_in_arm_filled_in_place_is_the_whole_command_line() {
    for (exe, dir) in [(r"C:\Program Files\ucl.exe", r"D:\logs y\run"), (r"C:\ucl\ucl.exe", r"D:\logs")] {
        let (exe, dir) = (OsStr::new(exe), Path::new(dir));
        let mut line = Line::new(exe, dir, 4321);
        assert_eq!(line.wide, command_line(exe, &child_args(4321, 0, 0, &dump_path(dir, 4321, 0))));
        for (tid, pointers, ms) in [(5678, 0x7ff6_1234_5670, 417_109), (u32::MAX, usize::MAX, 999_999_999_999), (1, 0x10, 0)] {
            line.fill(tid, pointers, ms);
            let want = command_line(exe, &child_args(4321, tid, pointers, &dump_path(dir, 4321, ms)));
            assert_eq!(String::from_utf16_lossy(&line.wide), String::from_utf16_lossy(&want));
        }
    }
    assert_eq!(dump_path(Path::new(r"D:\l"), 7, 417_109), PathBuf::from(r"D:\l\removal-7-000000417109.dmp"));
}

#[test]
fn the_wait_switch_is_bounded() {
    assert_eq!(wait_ms(None), 60_000);
    assert_eq!(wait_ms(Some("x")), 60_000);
    assert_eq!(wait_ms(Some(" 5000 ")), 5_000);
    assert_eq!(wait_ms(Some("0")), 1_000);
    // (INFINITE)
    assert_eq!(wait_ms(Some("4294967295")), 600_000);
}

#[test]
fn the_dump_type_is_the_chosen_set_without_full_memory() {
    assert_eq!(DUMP_TYPE, 0x1965);
    assert_eq!(DUMP_TYPE & windows_sys::Win32::System::Diagnostics::Debug::MiniDumpWithFullMemory, 0);
}

#[test]
fn exit_codes_name_the_step() {
    assert_eq!(describe_exit(0), "dump written");
    assert_eq!(exit_code(STEP_OPEN_PROCESS, 5), 0x0200_0005);
    assert_eq!(describe_exit(exit_code(STEP_OPEN_PROCESS, 5)), "OpenProcess failed, error 0x5");
    assert_eq!(describe_exit(exit_code(STEP_WRITE, 0x8007_0057)), "MiniDumpWriteDump failed, error 0x70057");
    assert_eq!(describe_exit(exit_code(STEP_ARGS, 0)), "arguments failed, error 0x0");
    assert_eq!(describe_exit(0xC000_0005), "ended otherwise (killed or crashed)");
    assert_eq!(describe_exit(1), "ended otherwise (killed or crashed)");
}

/// The child's work on a process of its own (this test binary again), with the exception's
/// pointers there: a minidump with its exception stream.
#[test]
fn the_child_writes_a_minidump_of_another_process_with_its_exception() {
    use std::io::BufRead;
    const CHILD: &str = "UCL_TEST_REMOVAL_DUMP_TARGET";
    if std::env::var_os(CHILD).is_some() {
        unsafe {
            use windows_sys::Win32::System::Diagnostics::Debug::{RtlCaptureContext, CONTEXT, EXCEPTION_RECORD};
            // (a CONTEXT is 16-byte aligned: RtlCaptureContext stores XMM registers with aligned moves)
            #[repr(align(16))]
            struct Aligned(CONTEXT);
            let mut aligned = Aligned(std::mem::zeroed());
            let ctx = &mut aligned.0;
            RtlCaptureContext(ctx);
            let mut rec: EXCEPTION_RECORD = std::mem::zeroed();
            rec.ExceptionCode = 0x4001_0006;
            rec.ExceptionAddress = ctx.Rip as *mut _;
            let pointers = EXCEPTION_POINTERS { ExceptionRecord: &mut rec, ContextRecord: ctx };
            let tid = windows_sys::Win32::System::Threading::GetCurrentThreadId();
            println!("target {tid} {:#x}", &pointers as *const _ as usize);
            use std::io::Write;
            let _ = std::io::stdout().flush();
            // (until the parent has its dump and ends it)
            std::thread::sleep(std::time::Duration::from_secs(60));
            std::hint::black_box(&pointers);
        }
        return;
    }
    let mut target = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "eh::driver_exceptions::removal_dump::tests::the_child_writes_a_minidump_of_another_process_with_its_exception", "--nocapture"])
        .env(CHILD, "1")
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = std::io::BufReader::new(target.stdout.take().unwrap()).lines();
    let line = lines.find_map(|l| l.ok().filter(|l| l.starts_with("target "))).expect("the target's line");
    let mut parts = line.split_whitespace().skip(1);
    let tid: u32 = parts.next().unwrap().parse().unwrap();
    let pointers = usize::from_str_radix(parts.next().unwrap().trim_start_matches("0x"), 16).unwrap();
    let path = std::env::temp_dir().join(format!("ucl-removal-dump-test-{}.dmp", std::process::id()));
    let code = unsafe { write_dump(&ChildArgs { pid: target.id(), tid, pointers, path: path.clone() }) };
    let _ = target.kill();
    let _ = target.wait();
    let bytes = std::fs::read(&path).unwrap_or_default();
    let _ = std::fs::remove_file(&path);
    assert_eq!(code, 0, "{}", describe_exit(code));
    assert!(bytes.starts_with(b"MDMP"), "{} bytes", bytes.len());
    // the stream directory: (type, size, offset) × NumberOfStreams at StreamDirectoryRva;
    // ExceptionStream (6) holds the thread id first
    let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let (streams, dir) = (u32_at(8) as usize, u32_at(12) as usize);
    let exception = (0..streams).map(|i| dir + i * 12).find(|&e| u32_at(e) == 6).expect("an exception stream");
    let at = u32_at(exception + 8) as usize;
    assert_eq!(u32_at(at), tid);
    assert_eq!(u32_at(at + 8), 0x4001_0006, "the exception's code");
}

/// The parent's side: the child's exit code, and one past the wait left running.
#[test]
fn the_child_is_waited_for_with_a_bound() {
    let windir = std::env::var_os("SystemRoot").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
    let cmd_path = windir.join(r"System32\cmd.exe");
    let cmd: Vec<u16> = cmd_path.as_os_str().encode_wide().chain([0]).collect();
    let line = |args: &[&str]| command_line(cmd_path.as_os_str(), &args.iter().map(OsString::from).collect::<Vec<_>>());
    assert_eq!(run_child(&cmd, &mut line(&["/c", "exit 7"]), 30_000), Ok(7));
    let slow = run_child(&cmd, &mut line(&["/c", "ping -n 3 127.0.0.1 >nul"]), 300);
    assert!(slow.as_ref().is_err_and(|e| e.contains("still runs after 300 ms")), "{slow:?}");
    let none_path = windir.join("no-such-ucl.exe");
    let none: Vec<u16> = none_path.as_os_str().encode_wide().chain([0]).collect();
    assert!(run_child(&none, &mut command_line(none_path.as_os_str(), &[]), 1000).is_err_and(|e| e.starts_with("CreateProcessW failed")));
    assert!(run_child(&cmd[..cmd.len() - 1], &mut line(&[]), 1000).is_err_and(|e| e.contains("not zero-terminated")));
}

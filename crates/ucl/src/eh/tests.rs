#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn era_data_faults_reach_the_title_once_before_crash_reporting() {
    use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD};
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    };
    use windows_sys::Win32::System::SystemServices::EXCEPTION_NONCONTINUABLE;

    unsafe extern "system" fn title(info: *const EXCEPTION_POINTERS) -> i32 {
        let ctx = &mut *(*info).ContextRecord;
        ctx.Rax += 1;
        ctx.Rcx as i32
    }

    unsafe {
        // Use private pages and a local filter slot: no process-wide handler or
        // fixed guest address is needed to exercise the two dispatch stages.
        let run = |protect, op, flags, guest: bool, result: i32| {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, protect);
            assert!(!page.is_null());
            let mut rec: EXCEPTION_RECORD = std::mem::zeroed();
            rec.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
            rec.ExceptionFlags = flags;
            rec.NumberParameters = 2;
            rec.ExceptionInformation[0] = op;
            rec.ExceptionInformation[1] = page as usize;
            let mut ctx: CONTEXT = std::mem::zeroed();
            ctx.Rcx = result as u64;
            let mut info = EXCEPTION_POINTERS { ExceptionRecord: &mut rec, ContextRecord: &mut ctx };
            assert_eq!(cpp_exception_logger(&mut info), 0);
            let mut calls_at_report = None;
            let filter = AtomicUsize::new(title as usize);
            let pending = AtomicUsize::new(0);
            let returned = dispatch_unhandled(&info, &filter,
                |at, len| guest && at == page as usize && len == 1,
                &pending,
                || {
                    assert_eq!(pending.load(Ordering::Acquire), 1);
                    calls_at_report = Some((*info.ContextRecord).Rax);
                });
            // Only an exception the title did not recover stays counted as a crash.
            assert_eq!(pending.load(Ordering::Acquire), usize::from(result != -1));
            assert_ne!(VirtualFree(page, 0, MEM_RELEASE), 0);
            assert_eq!(returned, result);
            assert_eq!(ctx.Rax, 1);
            calls_at_report
        };
        assert_eq!(run(PAGE_NOACCESS, 0, 0, true, -1), None);
        assert_eq!(run(PAGE_READONLY, 1, 0, true, -1), None);
        assert_eq!(run(PAGE_NOACCESS, 1, 0, true, 0), Some(1));
        assert_eq!(run(PAGE_READONLY, 1, 0, true, 1), Some(1));
        // Native addresses, execute faults and unrelated exceptions retain
        // UCL's normal report-first order.
        assert_eq!(run(PAGE_NOACCESS, 0, 0, false, 0), Some(0));
        assert_eq!(run(PAGE_NOACCESS, 0, 0, false, -1), Some(0));
        assert_eq!(run(PAGE_NOACCESS, 8, 0, true, 0), Some(0));
        assert_eq!(run(PAGE_NOACCESS, 0, EXCEPTION_NONCONTINUABLE, true, 0), Some(0));
        assert_eq!(run(PAGE_READONLY, 0, 0, true, 0), Some(0));
        assert_eq!(run(PAGE_READWRITE, 1, 0, true, 0), Some(0));
    }
}

/// recursion whose frames hold return addresses and saved registers that change as it runs
#[inline(never)]
fn churn_stack(depth: u32, seed: u64) -> u64 {
    let local = std::hint::black_box([seed; 8]);
    if depth == 0 {
        return local.iter().fold(0u64, |a, &x| a.wrapping_add(x));
    }
    churn_stack(depth - 1, seed.wrapping_mul(6364136223846793005).wrapping_add(depth as u64)) ^ local[depth as usize % 8]
}

/// Thread dumps while threads run, start and end around them (#106: a dump read a near-null
/// address inside RtlVirtualUnwind).
#[test]
fn thread_dumps_while_threads_run_and_exit() {
    use std::sync::atomic::AtomicBool;
    static STOP: AtomicBool = AtomicBool::new(false);
    let busy: Vec<_> = (0..4u64)
        .map(|i| std::thread::spawn(move || {
            let mut n = 0u64;
            while !STOP.load(Ordering::Relaxed) {
                n = n.wrapping_add(churn_stack((n % 40) as u32 + 1, n ^ i));
            }
            n
        }))
        .collect();
    let churn: Vec<_> = (0..4u64)
        .map(|i| std::thread::spawn(move || {
            let mut n = 0u64;
            while !STOP.load(Ordering::Relaxed) {
                n = std::thread::spawn(move || churn_stack((n % 24) as u32 + 1, n ^ i)).join().unwrap();
            }
        }))
        .collect();
    for _ in 0..40 {
        dump_threads();
    }
    STOP.store(true, Ordering::Relaxed);
    churn.into_iter().for_each(|t| t.join().unwrap());
    busy.into_iter().for_each(|t| { t.join().unwrap(); });
}

/// A thread dump goes through the frames of a DLL that another thread unloads meanwhile: a
/// dump read its unwind data after it was gone, and the process ended.
#[test]
fn a_dll_unloaded_during_the_unwinding_is_not_read() {
    use std::sync::atomic::AtomicBool;
    use windows_sys::Win32::Foundation::FreeLibrary;
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlLookupFunctionEntry, CONTEXT};
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
    static STOP: AtomicBool = AtomicBool::new(false);
    // (one nothing else in the process loads)
    let load = || unsafe { LoadLibraryA(c"cabinet.dll".as_ptr().cast()) };
    let rip = unsafe {
        let h = load();
        assert!(!h.is_null());
        let at = GetProcAddress(h, c"FDICreate".as_ptr().cast()).expect("FDICreate") as usize as u64 + 4;
        assert!(!RtlLookupFunctionEntry(at, &mut 0, std::ptr::null_mut()).is_null(), "a function with unwind data");
        FreeLibrary(h);
        at
    };
    let loader = std::thread::spawn(move || {
        while !STOP.load(Ordering::Relaxed) {
            unsafe { FreeLibrary(load()) };
        }
    });
    #[repr(align(16))]
    struct Aligned(CONTEXT);
    let stack = vec![0u8; 0x4000];
    let start = std::time::Instant::now();
    while start.elapsed() < std::time::Duration::from_secs(3) {
        let mut c: Aligned = unsafe { std::mem::zeroed() };
        (c.0.Rip, c.0.Rsp) = (rip, stack.as_ptr() as u64);
        assert_eq!(unsafe { unwind(&mut c.0, 1, &stack[..0x2000]) }, [rip as usize]);
    }
    STOP.store(true, Ordering::Relaxed);
    loader.join().unwrap();
}

#[test]
fn the_process_ends_while_another_thread_holds_the_heap() {
    static HELD: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    const CHILD: &str = "UCL_TEST_HEAP_HELD";
    if std::env::var_os(CHILD).is_some() {
        unsafe {
            install_crash_handler();
            assert_ne!(ORIG_NT_TERMINATE.load(Ordering::Acquire), 0, "NtTerminateProcess is not hooked");
            std::thread::spawn(|| {
                let locked = windows_sys::Win32::System::Memory::HeapLock(windows_sys::Win32::System::Memory::GetProcessHeap()) != 0;
                HELD.store(if locked { 1 } else { 2 }, Ordering::Release);
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                }
            });
            let held = loop {
                match HELD.load(Ordering::Acquire) {
                    0 => std::hint::spin_loop(),
                    h => break h,
                }
            };
            assert_eq!(held, 1, "HeapLock failed");
            end_process_now(7);
        }
    }
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "eh::tests::the_process_ends_while_another_thread_holds_the_heap", "--nocapture"])
        .env(CHILD, "1")
        .spawn()
        .unwrap();
    let start = std::time::Instant::now();
    while start.elapsed() < std::time::Duration::from_secs(20) {
        if let Some(status) = child.try_wait().unwrap() {
            assert_eq!(status.code(), Some(7));
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let _ = child.kill();
    panic!("the process did not end while another thread held the heap");
}

#[test]
fn a_second_thread_that_ends_the_process_waits_for_the_first() {
    use std::sync::atomic::AtomicBool;
    let (started, done) = (AtomicBool::new(false), AtomicBool::new(false));
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|s| {
        s.spawn(|| once_for_all(&started, &done, || {
            tx.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
        }));
        rx.recv().unwrap();
        once_for_all(&started, &done, || panic!("ran twice"));
        assert!(done.load(Ordering::Acquire));
    });
}

#[test]
fn the_process_ends_while_other_threads_use_the_log() {
    use std::time::{Duration, Instant};
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapLock, HeapUnlock};
    const CHILD: &str = "UCL_TEST_LOG_HELD";
    match std::env::var(CHILD).as_deref() {
        // The holder of the lock also needs the heap, which ExitProcess locks.
        Ok("alive") => unsafe {
            install_crash_handler();
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let heap = GetProcessHeap();
                loop {
                    let log = crate::log::lock_for_test();
                    let _ = tx.send(());
                    let start = Instant::now();
                    while start.elapsed() < Duration::from_millis(30) {
                        HeapLock(heap);
                        HeapUnlock(heap);
                    }
                    drop(log);
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
            rx.recv().unwrap();
            std::process::exit(7);
        },
        // The holder of the lock is gone.
        Ok("killed") => unsafe {
            install_crash_handler();
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _log = crate::log::lock_for_test();
                tx.send(()).unwrap();
                loop { std::thread::park(); }
            });
            rx.recv().unwrap();
            OTHER_THREADS_KILLED.store(true, Ordering::Release);
            crate::loader::on_tls_event(0);
            end_process_now(7);
        },
        _ => {}
    }
    for (case, runs) in [("alive", 2), ("killed", 1)] {
        for run in 0..runs {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "eh::tests::the_process_ends_while_other_threads_use_the_log", "--nocapture"])
                .env(CHILD, case)
                .spawn()
                .unwrap();
            let start = Instant::now();
            let status = loop {
                if let Some(status) = child.try_wait().unwrap() { break status; }
                if start.elapsed() > Duration::from_secs(20) {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("the process did not end ({case}, run {run})");
                }
                std::thread::sleep(Duration::from_millis(20));
            };
            assert_eq!(status.code(), Some(7), "{case}, run {run}");
        }
    }
}

#[test]
fn bounded_cstr_stops_at_nul_limit_and_unreadable_memory() {
    unsafe {
        let s = b"hello\0tail";
        assert_eq!(bounded_cstr(s.as_ptr() as usize, 64), "hello");
        assert_eq!(bounded_cstr(s.as_ptr() as usize, 3), "hel");
        assert_eq!(bounded_cstr(0, 64), "");
        // a string running to the end of a page followed by an unmapped one
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        let p = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(p, 0);
        assert_ne!(VirtualAlloc(p as *const _, 0x1000, MEM_COMMIT, PAGE_READWRITE) as usize, 0);
        std::ptr::write_bytes(p as *mut u8, b'x', 0x1000);
        assert_eq!(bounded_cstr(p + 0x1000 - 4, 64), "xxxx");
        VirtualFree(p as *mut _, 0, MEM_RELEASE);
    }
}

#[test]
fn finds_both_cookie_checks() {
    let pc = [0x48, 0x3B, 0x0D, 1, 2, 3, 4, 0x75, 0x10, 0x48, 0xC1, 0xC1, 0x10, 0x66, 0xF7, 0xC1, 0xFF, 0xFF, 0x75, 0x01, 0xC3, 0x48, 0xC1, 0xC9, 0x10, 0xE9, 0, 0, 0, 0, 0xCC];
    assert_eq!(find_gs_check(&pc), Some(25));
    let console: Vec<u8> = [0xCC, 0x48, 0x3B, 0x0D, 0x99, 0x7E, 0x54, 0x00, 0xF2, 0x75, 0x12, 0x48, 0xC1, 0xC1, 0x10, 0x66, 0xF7, 0xC1, 0xFF, 0xFF, 0xF2, 0x75, 0x02, 0xF2, 0xC3, 0x48, 0xC1, 0xC9, 0x10, 0xE9, 0x4F, 0x06, 0, 0, 0xCC].to_vec();
    assert_eq!(find_gs_check(&console), Some(29));
    assert_eq!(find_gs_check(&[0x48; 64]), None);
}

#[test]
fn monitorx_and_mwaitx_are_rewritten_at_their_first_fault() {
    use std::sync::{atomic::AtomicBool, Arc};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE};
    let code = unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) as usize };
    assert_ne!(code, 0);
    modules::register_mapped(Arc::new(modules::MappedModule {
        name: "wait_rewrite.exe".into(), path: "wait_rewrite.exe".into(), base: code, size: 0x1000, entry_rva: 0, is_dll: false,
        exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
        initialized: AtomicBool::new(true), stack_reserve: 0,
    }));
    for (offset, before, after) in [
        (0x10usize, [0x0F, 0x01, 0xFA], [0x90, 0x90, 0x90]),
        (0x20usize, [0x0F, 0x01, 0xFB], [0xF3, 0x90, 0x90]),
    ] {
        unsafe {
            std::ptr::copy_nonoverlapping(before.as_ptr(), (code + offset) as *mut u8, before.len());
            let mut ctx: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = std::mem::zeroed();
            ctx.Rip = (code + offset) as u64;
            assert_eq!(emulate_console_only(&mut ctx), -1);
            assert_eq!(ctx.Rip, (code + offset + before.len()) as u64);
            assert_eq!(std::slice::from_raw_parts((code + offset) as *const u8, before.len()), &after);
            // A second exception may already be in flight with RIP at the old instruction.
            // Retry the replacement at the same RIP instead of treating its NOPs as unknown.
            ctx.Rip = (code + offset) as u64;
            assert_eq!(emulate_console_only(&mut ctx), -1);
            assert_eq!(ctx.Rip, (code + offset) as u64);
        }
    }
    forget_rewritten_waits(code, code + 0x1000);
    modules::unregister_mapped(code);
    unsafe { VirtualFree(code as *mut c_void, 0, MEM_RELEASE) };
}

#[test]
fn a_lost_compare_reloads_and_preserves_an_adjacent_rewrite() {
    use std::sync::atomic::AtomicU64;
    let original = u64::from_le_bytes([0x0F, 0x01, 0xFA, 0xCC, 0x0F, 0x01, 0xFB, 0xCC]);
    let cell = AtomicU64::new(original);
    let stale = cell.load(Ordering::Acquire);
    // The other site wins after our initial load, exactly the raw PR's lost-CAS window.
    cell.store(u64::from_le_bytes([0x0F, 0x01, 0xFA, 0xCC, 0xF3, 0x90, 0x90, 0xCC]), Ordering::Release);
    assert!(replace_code_word_from(&cell, 0, &[0x0F, 0x01, 0xFA], &[0x90; 3], stale));
    assert_eq!(cell.load(Ordering::Acquire).to_le_bytes(), [0x90, 0x90, 0x90, 0xCC, 0xF3, 0x90, 0x90, 0xCC]);
}

#[test]
fn concurrent_adjacent_rewrites_preserve_bytes_and_page_protection() {
    use std::sync::{Arc, Barrier};
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION,
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE,
    };
    let page = unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize };
    assert_ne!(page, 0);
    let first = [0x0F, 0x01, 0xFA];
    let second = [0x0F, 0x01, 0xFB];
    unsafe {
        std::ptr::copy_nonoverlapping(first.as_ptr(), page as *mut u8, first.len());
        std::ptr::copy_nonoverlapping(second.as_ptr(), (page + 4) as *mut u8, second.len());
        let mut old = 0u32;
        assert_ne!(VirtualProtect(page as *const c_void, 0x1000, PAGE_EXECUTE_READ, &mut old), 0);
    }
    // Enough simultaneous callers to force the raw PR's word-CAS and page-protection windows
    // to overlap. Serialization makes every caller observe the completed adjacent update.
    const THREADS: usize = 32;
    let start = Arc::new(Barrier::new(THREADS + 1));
    let mut workers = Vec::new();
    for n in 0..THREADS {
        let start = start.clone();
        workers.push(std::thread::spawn(move || {
            start.wait();
            if n & 1 == 0 {
                rewrite_code(page, &first, &[0x90; 3])
            } else {
                rewrite_code(page + 4, &second, &[0xF3, 0x90, 0x90])
            }
        }));
    }
    start.wait();
    for worker in workers {
        assert!(worker.join().unwrap());
    }
    unsafe {
        assert_eq!(std::slice::from_raw_parts(page as *const u8, 3), &[0x90; 3]);
        assert_eq!(std::slice::from_raw_parts((page + 4) as *const u8, 3), &[0xF3, 0x90, 0x90]);
        let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(VirtualQuery(page as *const c_void, &mut info, std::mem::size_of_val(&info)), 0);
        assert_eq!(info.Protect, PAGE_EXECUTE_READ, "concurrent rewrites must restore RX, not stale RWX");
        forget_rewritten_waits(page, page + 0x1000);
        VirtualFree(page as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn a_rewrite_crossing_an_atomic_word_stays_emulated() {
    let mut buf = [0xCCu8; 24];
    let word = (buf.as_mut_ptr() as usize + 7) & !7;
    let at = word + 6;
    let before = [0x0F, 0x01, 0xFA];
    unsafe { std::ptr::copy_nonoverlapping(before.as_ptr(), at as *mut u8, before.len()) };
    assert!(!rewrite_code(at, &before, &[0x90; 3]));
    assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 3) }, &before);
}

/// `67 0F 01 FC`: CLZERO at EAX. rax's upper half set, and memory mapped at both the 64- and
/// the 32-bit address: only the 32-bit one's line is zeroed.
#[test]
fn clzero_with_an_address_size_prefix_zeroes_at_eax() {
    use std::sync::{atomic::AtomicBool, Arc};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
    let alloc = |at: usize| unsafe { VirtualAlloc(at as *const _, 0x1_0000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize };
    let low = (1..64).map(|n| alloc(n << 26)).find(|&p| p != 0).expect("a buffer below 4 GiB");
    let high = (1..256).map(|n| alloc(low + (n << 32))).find(|&p| p != 0).expect("a buffer at low + n << 32");
    let code = alloc(0);
    modules::register_mapped(Arc::new(modules::MappedModule {
        name: "clzero_a32.exe".into(), path: "clzero_a32.exe".into(), base: code, size: 0x1_0000, entry_rva: 0, is_dll: false,
        exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
        initialized: AtomicBool::new(true), stack_reserve: 0,
    }));
    // alone, and as the first of a loop to rdx (add rax, 0x40; cmp rax, rdx; jb back to the 0F)
    for bytes in [&[0x67u8, 0x0F, 0x01, 0xFC][..], &[0x67, 0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4]] {
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), code as *mut u8, bytes.len());
            std::ptr::write_bytes(low as *mut u8, 0xA5, 0x100);
            std::ptr::write_bytes(high as *mut u8, 0xA5, 0x100);
            let mut ctx: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = std::mem::zeroed();
            (ctx.Rip, ctx.Rax, ctx.Rdx) = (code as u64, (high + 0x47) as u64, (high + 0x100) as u64);
            assert_eq!(emulate_console_only(&mut ctx), -1);
            assert_eq!(ctx.Rip, code as u64 + 4);
            let (l, h) = (std::slice::from_raw_parts(low as *const u8, 0x100), std::slice::from_raw_parts(high as *const u8, 0x100));
            assert!(l[0x40..0x80].iter().all(|&b| b == 0) && l[..0x40].iter().chain(&l[0x80..]).all(|&b| b == 0xA5), "the line at EAX");
            assert!(h.iter().all(|&b| b == 0xA5), "nothing at RAX");
        }
    }
    modules::unregister_mapped(code);
}

#[test]
fn cmp_eflags_matches_x86_64_sub_flags() {
    // equal: ZF=1, PF=1 (0 has even parity), CF=AF=SF=OF=0; IF (0x200) preserved
    assert_eq!(cmp_eflags(0x202 | 0x891, 0x100, 0x100), 0x202 | 0x040 | 0x004);
    // 0xD0 - 0xC0 = 0x10 (1 one-bit -> PF=0): all arithmetic flags 0
    assert_eq!(cmp_eflags(0x202 | 0x8D5, 0xD0, 0xC0), 0x202);
    // unsigned borrow + AF + SF: 0x00 - 0x01 = -1 (0xFF has 8 one-bits -> PF=1)
    assert_eq!(cmp_eflags(0x202, 0, 1), 0x202 | 0x001 | 0x004 | 0x010 | 0x080);
    // signed overflow: i64::MIN - 1 = i64::MAX (0xFF -> PF=1, AF=1, OF=1, CF=0, SF=0)
    assert_eq!(cmp_eflags(0x202, 0x8000_0000_0000_0000, 1), 0x202 | 0x004 | 0x010 | 0x800);
}

/// A CLZERO loop patched for a CPU without CLZERO (`patch_clzero_loops`) zeroes the same
/// lines and leaves rax, the flags and every other register as the loop does.
#[test]
fn a_patched_clzero_loop_zeroes_whole_lines_and_keeps_registers() {
    unsafe {
        // clzero; add rax, 0x40; cmp rax, r10; jb -12; setb cl (the flags, seen); ret
        let code = crate::stubs::alloc_code(64);
        let bytes = [0x0Fu8, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x4C, 0x39, 0xD0, 0x72, 0xF4, 0x0F, 0x92, 0xC1, 0xC3];
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), code, bytes.len());
        assert_eq!(patch_clzero_loops(code as usize, bytes.len(), "test"), 1);
        assert_eq!(*code, 0xE8, "a call in the loop's place");
        let run = |start: usize, end: usize| -> (usize, usize, usize, usize) {
            let (rax, rcx, rdi, rdx): (usize, usize, usize, usize);
            std::arch::asm!("call {f}", f = in(reg) code, inout("rax") start => rax, in("r10") end, inout("rcx") 0xAA00usize => rcx, inout("rdi") 0x1111usize => rdi, inout("rdx") 0x2222usize => rdx);
            (rax, rcx, rdi, rdx)
        };
        #[repr(align(64))]
        struct Lines([u8; 64 * 6]);
        let mut m = Lines([0xEE; 64 * 6]);
        let base = m.0.as_mut_ptr() as usize;
        // from the middle of line 1 to the middle of line 3: two passes (rax reaches the end
        // after the second), the lines 1 and 2 whole
        let (rax, rcx, rdi, rdx) = run(base + 64 + 8, base + 64 * 3 + 8);
        assert_eq!(rax, base + 64 * 3 + 8);
        assert_eq!(rcx, 0xAA00, "rcx is the caller's but for cl: rax is not below the end");
        assert_eq!((rdi, rdx), (0x1111, 0x2222), "no other register changes");
        assert!(m.0[..64].iter().all(|&b| b == 0xEE) && m.0[64..64 * 3].iter().all(|&b| b == 0) && m.0[64 * 3..].iter().all(|&b| b == 0xEE));
        // end at or before the start: one line, as the loop's first pass
        m.0.fill(0xEE);
        let (rax, _, _, _) = run(base + 64 * 2, base + 64);
        assert_eq!(rax, base + 64 * 3);
        assert!(m.0[..64 * 2].iter().all(|&b| b == 0xEE) && m.0[64 * 2..64 * 3].iter().all(|&b| b == 0) && m.0[64 * 3..].iter().all(|&b| b == 0xEE));
    }
}

#[test]
fn clzero_loop_aligns_updates_flags_and_falls_back_when_end_le_start() {
    use std::sync::{atomic::AtomicBool, Arc};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize };
    let (buf, code) = (alloc(), alloc());
    assert_ne!(buf, 0);
    assert_ne!(code, 0);
    modules::register_mapped(Arc::new(modules::MappedModule {
        name: "clzero_loop_test.exe".into(), path: "clzero_loop_test.exe".into(), base: code, size: 0x1000, entry_rva: 0, is_dll: false,
        exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
        initialized: AtomicBool::new(true), stack_reserve: 0,
    }));
    // clzero; add rax, 0x40; cmp rax, rdx; jb -12
    let loop_bytes: [u8; 12] = [0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4];
    unsafe {
        std::ptr::copy_nonoverlapping(loop_bytes.as_ptr(), code as *mut u8, loop_bytes.len());

        // 1) Aligned exact multiple: [0x40..0x100), Rax -> 0x100, ZF=1, CF=0
        std::ptr::write_bytes(buf as *mut u8, 0xA5, 0x140);
        let mut ctx: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = std::mem::zeroed();
        (ctx.Rip, ctx.Rax, ctx.Rdx, ctx.EFlags) = (code as u64, (buf + 0x40) as u64, (buf + 0x100) as u64, 0x202 | 0x001);
        assert_eq!(emulate_console_only(&mut ctx), -1);
        assert_eq!(ctx.Rip, code as u64 + 12);
        assert_eq!(ctx.Rax, (buf + 0x100) as u64);
        assert_eq!(ctx.EFlags, 0x202 | 0x040 | 0x004);
        let s = std::slice::from_raw_parts(buf as *const u8, 0x140);
        assert!(s[..0x40].iter().all(|&b| b == 0xA5));
        assert!(s[0x40..0x100].iter().all(|&b| b == 0));
        assert!(s[0x100..0x140].iter().all(|&b| b == 0xA5));

        // 2) Unaligned start + non-64B-multiple length: start = +0x50, end = +0xC0 -> 2 cache lines [0x40..0xC0), Rax -> +0xD0, ZF=0, CF=0
        std::ptr::write_bytes(buf as *mut u8, 0xA5, 0x140);
        ctx = std::mem::zeroed();
        (ctx.Rip, ctx.Rax, ctx.Rdx, ctx.EFlags) = (code as u64, (buf + 0x50) as u64, (buf + 0xC0) as u64, 0x202 | 0x041);
        assert_eq!(emulate_console_only(&mut ctx), -1);
        assert_eq!(ctx.Rip, code as u64 + 12);
        assert_eq!(ctx.Rax, (buf + 0xD0) as u64);
        assert_eq!(ctx.EFlags, 0x202);
        let s = std::slice::from_raw_parts(buf as *const u8, 0x140);
        assert!(s[..0x40].iter().all(|&b| b == 0xA5));
        assert!(s[0x40..0xC0].iter().all(|&b| b == 0));
        assert!(s[0xC0..0x140].iter().all(|&b| b == 0xA5));

        // 3) end <= start: executes the single first clzero line [0x40..0x80) and steps only 3 bytes so add/cmp/jb runs natively
        for end in [buf + 0x40, buf] {
            std::ptr::write_bytes(buf as *mut u8, 0xA5, 0x140);
            ctx = std::mem::zeroed();
            (ctx.Rip, ctx.Rax, ctx.Rdx, ctx.EFlags) = (code as u64, (buf + 0x53) as u64, end as u64, 0x202);
            assert_eq!(emulate_console_only(&mut ctx), -1);
            assert_eq!(ctx.Rip, code as u64 + 3);
            assert_eq!(ctx.Rax, (buf + 0x53) as u64);
            let s = std::slice::from_raw_parts(buf as *const u8, 0x140);
            assert!(s[..0x40].iter().all(|&b| b == 0xA5));
            assert!(s[0x40..0x80].iter().all(|&b| b == 0));
            assert!(s[0x80..0x140].iter().all(|&b| b == 0xA5));
        }
    }
    modules::unregister_mapped(code);
    unsafe {
        VirtualFree(buf as *mut _, 0, MEM_RELEASE);
        VirtualFree(code as *mut _, 0, MEM_RELEASE);
    }
}

/// The code bytes of an instruction that raised an exception: its own page without asking,
/// the next page only as far as it is there – and an instruction that ends its page, with
/// nothing mapped after it, is still emulated.
#[test]
fn code_bytes_on_the_instructions_page_are_not_asked_about() {
    use std::sync::{atomic::AtomicBool, Arc};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    unsafe {
        let code = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        let buf = VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert!(code != 0 && buf != 0);
        // 16 bytes or more left on the page; fewer, with the next page there
        assert_eq!(code_bytes_at(code + 0x100, 16), 16);
        assert_eq!(code_bytes_at(code + 0xFF0, 16), 16);
        assert_eq!(code_bytes_at(code + 0xFFD, 16), 16);
        // … and with the next page not there: what is left of this one
        assert_ne!(VirtualFree((code + 0x1000) as *mut _, 0x1000, MEM_DECOMMIT), 0);
        assert_eq!(code_bytes_at(code + 0xFFD, 16), 3);
        assert_eq!(code_bytes_at(code + 0xFFF, 16), 1);
        assert_eq!(code_bytes_at(code + 0x800, 16), 16);

        // clzero in the last three bytes of the page
        modules::register_mapped(Arc::new(modules::MappedModule {
            name: "page_end.exe".into(), path: "page_end.exe".into(), base: code, size: 0x2000, entry_rva: 0, is_dll: false,
            exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
            initialized: AtomicBool::new(true), stack_reserve: 0,
        }));
        std::ptr::copy_nonoverlapping([0x0Fu8, 0x01, 0xFC].as_ptr(), (code + 0xFFD) as *mut u8, 3);
        std::ptr::write_bytes(buf as *mut u8, 0xA5, 0x100);
        let mut ctx: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = std::mem::zeroed();
        (ctx.Rip, ctx.Rax) = ((code + 0xFFD) as u64, (buf + 0x47) as u64);
        assert_eq!(emulate_console_only(&mut ctx), -1);
        assert_eq!(ctx.Rip as usize, code + 0x1000);
        let b = std::slice::from_raw_parts(buf as *const u8, 0x100);
        assert!(b[0x40..0x80].iter().all(|&x| x == 0) && b[..0x40].iter().chain(&b[0x80..]).all(|&x| x == 0xA5));
        modules::unregister_mapped(code);
        VirtualFree(code as *mut _, 0, MEM_RELEASE);
        VirtualFree(buf as *mut _, 0, MEM_RELEASE);
    }
}
#[test]
fn clwb_single_step_keeps_code_and_normal_faults_still_patch() {
    use std::sync::{atomic::AtomicBool, Arc};
    use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION,
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE,
    };
    struct Code(usize);
    impl Drop for Code {
        fn drop(&mut self) {
            modules::unregister_mapped(self.0);
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE); }
        }
    }
    // Ordinary CLWBs only: no recognized loop or local batching is involved.
    for instruction in [
        &[0x66, 0x0F, 0xAE, 0x30][..],                  // [rax]
        &[0x66, 0x0F, 0xAE, 0x74, 0x24, 0x08][..],     // [rsp+8]
        &[0x66, 0x41, 0x0F, 0xAE, 0x30][..],           // [r8]
    ] {
        for flags in [0x302, 0x202] { // TF on, then the normal hot-patching control
            unsafe {
                let code = Code(VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize);
                assert_ne!(code.0, 0);
                let mut original = [0xCCu8; 16];
                original[..instruction.len()].copy_from_slice(instruction);
                std::ptr::copy_nonoverlapping(original.as_ptr(), code.0 as *mut u8, original.len());
                let mut old = 0;
                assert_ne!(VirtualProtect(code.0 as *const _, 0x1000, PAGE_EXECUTE_READ, &mut old), 0);
                modules::register_mapped(Arc::new(modules::MappedModule {
                    name: "clwb_single_step.exe".into(), path: "clwb_single_step.exe".into(),
                    base: code.0, size: 0x1000, entry_rva: 0, is_dll: false,
                    exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()),
                    no_thread_calls: AtomicBool::new(false), initialized: AtomicBool::new(true), stack_reserve: 0,
                }));
                let mut ctx: CONTEXT = std::mem::zeroed();
                (ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.R8, ctx.Rsp, ctx.EFlags) = (0x1234, 0x2345, 0x3456, 0x4567, 0x5678, flags);
                for _ in 0..if flags & 0x100 != 0 { 2 } else { 1 } {
                    ctx.Rip = code.0 as u64;
                    assert_eq!(emulate_console_only(&mut ctx), -1);
                    assert_eq!(ctx.Rip, (code.0 + instruction.len()) as u64);
                    assert_eq!((ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.R8, ctx.Rsp, ctx.EFlags), (0x1234, 0x2345, 0x3456, 0x4567, 0x5678, flags));
                    let actual = std::slice::from_raw_parts(code.0 as *const u8, original.len());
                    if flags & 0x100 != 0 {
                        assert_eq!(actual, original, "TF must not replace one CLWB with several instructions on a later visit");
                    } else {
                        assert!(actual[..instruction.len()].iter().all(|&b| b == 0x90), "retain normal hot-patching");
                        assert_eq!(actual[instruction.len()..], original[instruction.len()..]);
                    }
                    let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                    assert_ne!(VirtualQuery(code.0 as *const _, &mut m, std::mem::size_of_val(&m)), 0);
                    assert_eq!(m.Protect, PAGE_EXECUTE_READ);
                }
            }
        }
    }
}

/// CLZERO over memory committed on first use (`kernelx::lazy`) leaves those pages alone –
/// zeros already – and zeroes the rest.
#[test]
fn clzero_leaves_lazy_pages_alone_and_zeroes_the_rest() {
    use crate::hle::kernelx::lazy::{self, PAGE};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    unsafe {
        let r = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(r != 0 && !VirtualAlloc((r + PAGE) as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        std::ptr::write_bytes((r + PAGE) as *mut u8, 0xFF, PAGE);
        lazy::mark_sparse(r, PAGE);
        assert!(is_writable(r, 64), "lazy: writable, as committed zeros");
        zero_lines(r + 0x40, 2 * PAGE - 0x80);
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(VirtualQuery(r as *const _, &mut m, std::mem::size_of_val(&m)), 0);
        assert!(m.State != MEM_COMMIT && lazy::sparse_is_marked(r), "left uncommitted");
        let page = std::slice::from_raw_parts((r + PAGE) as *const u8, PAGE);
        assert!(page[..PAGE - 0x40].iter().all(|&b| b == 0) && page[PAGE - 0x40..].iter().all(|&b| b == 0xFF));
        lazy::unmark_sparse(r, PAGE);
        VirtualFree(r as *mut _, 0, MEM_RELEASE);
    }
}

#[test]
fn threads_behind_a_starved_one_on_the_same_processor_are_unreachable() {
    let thread = |tid, state, priority, context_switches| crate::ram_telemetry::win32::SystemThreadState {
        tid, state, priority, context_switches, base_priority: priority,
    };
    // Thread 1 stays ready on processor 4, 2 gets its turn on 8, 3 begins to wait on 1.
    let ready = [(thread(1, 1, 12, 5), (0, 4)), (thread(2, 1, 12, 5), (0, 8)), (thread(3, 1, 12, 5), (0, 1))];
    let now = [
        thread(1, 1, 12, 5), thread(2, 1, 12, 6), thread(3, 5, 12, 6),
        thread(4, 5, 8, 0), thread(5, 5, 15, 0), thread(6, 5, 8, 0), thread(7, 5, 8, 0),
        thread(8, 2, 12, 9), thread(9, 5, 8, 0),
    ];
    // 4, 5 and the running 8 share the processor of 1, 6 that of 2. 7 can run anywhere,
    // and 9 is pinned in another processor group.
    let pinned = |tid| match tid {
        1 | 4 | 5 | 8 => Some((0, 4)),
        2 | 6 => Some((0, 8)),
        3 => Some((0, 1)),
        9 => Some((1, 4)),
        _ => None,
    };
    assert_eq!(unreachable(&ready, &now, pinned), std::collections::HashMap::from([(1, 12), (4, 12)]));
    assert!(unreachable(&ready[1..], &now, pinned).is_empty());
}

#![cfg(feature = "t-core-host")]
use super::*;
use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureContext;

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

#[test]
fn module_names_match_in_any_case_and_only_whole() {
    assert_eq!(kind_of_name(&wide("nvwgf2umx.dll")), Some(0));
    assert_eq!(kind_of_name(&wide("NVWGF2UMX.DLL")), Some(0));
    assert_eq!(kind_of_name(&wide("nvwgf2um.dll")), Some(1));
    assert_eq!(kind_of_name(&wide("d3d12core.dll")), Some(2));
    assert_eq!(kind_of_name(&wide("D3D12.dll")), Some(3));
    assert_eq!(kind_of_name(&wide("DXGI.dll")), Some(4));
    assert_eq!(kind_of_name(&wide("NvGpuComp64.dll")), Some(5));
    assert_eq!(kind_of_name(&wide("KernelBase.dll")), Some(6));
    assert_eq!(kind_of_name(&wide("ntdll.dll")), Some(7));
    for other in ["xnvwgf2umx.dll", "nvwgf2umx.dll.bak", "d3d12", "", "kernel32.dll", "d3d12\u{e9}.dll"] {
        assert_eq!(kind_of_name(&wide(other)), None, "{other}");
    }
}

#[test]
fn the_table_matches_addresses_inside_its_modules_only() {
    let t = Table::new();
    t.add(0, 0x1000_0000, 0x10_0000); // nvwgf2umx
    t.add(2, 0x2000_0000, 0x8000); // D3D12Core
    t.add(6, 0x3000_0000, 0x1000); // KERNELBASE
    t.add(0, 0x1000_0000, 0x10_0000); // (again: not twice)
    t.add(3, 0, 0x1000); // (nothing at 0)
    assert_eq!(t.at(0x1000_0000), Some((0, 0x1000_0000)));
    assert_eq!(t.driver_at(0x100F_FFFF), Some(0));
    assert_eq!(t.driver_at(0x1010_0000), None, "the end is outside");
    assert_eq!(t.driver_at(0x0FFF_FFFF), None);
    assert_eq!(t.driver_at(0x2000_7FFF), Some(2));
    assert_eq!(t.driver_at(0x3000_0010), None, "KERNELBASE is no driver");
    assert_eq!(t.describe(0x3000_0010).as_deref(), Some("KERNELBASE.dll+0x10"));
    assert_eq!(t.driver_based(0x2000_0000), Some(2));
    assert_eq!(t.driver_based(0x2000_0010), None, "a base, not an address inside");
    assert_eq!(t.driver_based(0x3000_0000), None);
    assert_eq!(t.describe(0x2000_0123).as_deref(), Some("D3D12Core.dll+0x123"));
    assert_eq!(t.describe(0x5000_0000), None);
    assert_eq!(t.slots.iter().filter(|s| s.base.load(Ordering::Relaxed) != 0).count(), 3);
    assert!(t.summary().contains("nvwgf2umx.dll at 0x10000000+0x100000"), "{}", t.summary());
    assert!(t.summary().contains("dxgi.dll not loaded"), "{}", t.summary());
    // unloaded, and its slot taken by the next one
    t.remove(0x1000_0000);
    assert_eq!(t.driver_at(0x1000_0010), None);
    t.add(4, 0x4000_0000, 0x2000);
    assert_eq!(t.driver_at(0x4000_1FFF), Some(4));
    assert_eq!(t.driver_at(0x1000_0010), None);
}

fn record(v: u64) -> Record {
    let mut r = Record::EMPTY;
    r.at = v as f64;
    r.thread = v as u32;
    r.code = 0xC000_0005;
    r.address = v as usize * 8;
    r.params = 2;
    r.info = [v as usize, v as usize + 1, v as usize + 2, v as usize + 3];
    r.module = (v % DRIVERS as u64) as u8;
    r.via = (v % 3) as u8;
    let name = format!(".?AV{v}@@");
    r.name[..name.len()].copy_from_slice(name.as_bytes());
    r.frames = [v as usize; FRAMES];
    r.nframes = (v % FRAMES as u64) as u8 + 1;
    r
}

#[test]
fn the_ring_keeps_the_last_records_in_order() {
    let ring = Box::new(Ring::new());
    assert!(ring.snapshot().is_empty());
    for v in 0..10 {
        assert_eq!(ring.push(&record(v)), Some(v));
    }
    let s = ring.snapshot();
    assert_eq!(s.iter().map(|&(n, _)| n).collect::<Vec<_>>(), (0..10).collect::<Vec<_>>());
    assert!(s.iter().all(|&(n, r)| r == record(n)));
    // around the ring: the oldest go
    for v in 10..(RING as u64 * 2 + 5) {
        ring.push(&record(v));
    }
    let s = ring.snapshot();
    let first = RING as u64 + 5;
    assert_eq!(s.iter().map(|&(n, _)| n).collect::<Vec<_>>(), (first..first + RING as u64).collect::<Vec<_>>());
    assert!(s.iter().all(|&(n, r)| r == record(n)));
    assert_eq!(s[0].1.type_name(), format!(".?AV{first}@@"));
    assert_eq!(ring.head(), RING as u64 * 2 + 5);
    assert_eq!(ring.dropped(), 0);
}

#[test]
fn concurrent_writers_never_mix_a_record() {
    const THREADS: u64 = 8;
    const EACH: u64 = 4000;
    static RING_C: Ring = Ring::new();
    static DONE: AtomicBool = AtomicBool::new(false);
    let check = |s: &[(u64, Record)]| {
        assert!(s.len() <= RING);
        assert!(s.windows(2).all(|w| w[0].0 < w[1].0), "numbers in order, each once");
        for &(_, r) in s {
            assert_eq!(r, record(r.thread as u64), "a record mixed from two");
        }
    };
    let reader = std::thread::spawn(move || {
        let mut looks = 0;
        while !DONE.load(Ordering::Acquire) {
            check(&RING_C.snapshot());
            looks += 1;
        }
        looks
    });
    let writers: Vec<_> = (0..THREADS)
        .map(|t| {
            std::thread::spawn(move || {
                for i in 0..EACH {
                    RING_C.push(&record(t * EACH + i));
                }
            })
        })
        .collect();
    writers.into_iter().for_each(|w| w.join().unwrap());
    DONE.store(true, Ordering::Release);
    assert!(reader.join().unwrap() > 0);
    check(&RING_C.snapshot());
    assert_eq!(RING_C.head(), THREADS * EACH);
    assert!(RING_C.dropped() < THREADS * EACH / 2, "dropped {}", RING_C.dropped());
    // with the writers gone, one more round fills every slot again
    let total = THREADS * EACH + RING as u64;
    for v in THREADS * EACH..total {
        assert_eq!(RING_C.push(&record(v)), Some(v));
    }
    let s = RING_C.snapshot();
    check(&s);
    assert_eq!(s.iter().map(|&(n, _)| n).collect::<Vec<_>>(), (total - RING as u64..total).collect::<Vec<_>>());
}

/// A PE32+ image of `size` bytes: headers, then a throw info whose first catchable type is named
/// `name` (None: its descriptor's name runs to the image's end without a zero).
fn image(size: usize, name: Option<&[u8]>) -> Vec<u8> {
    let mut b = vec![0u8; size];
    let put = |b: &mut Vec<u8>, at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    b[0..2].copy_from_slice(b"MZ");
    put(&mut b, 0x3C, 0x80);
    put(&mut b, 0x80, 0x4550);
    b[0x98..0x9A].copy_from_slice(&0x20Bu16.to_le_bytes());
    put(&mut b, 0x98 + 56, size as u32);
    // ThrowInfo at 0x1000: catchable type array at 0x1040 { 1, 0x1080 }; CatchableType at 0x1080
    // { properties, descriptor 0x1100 }; TypeDescriptor at 0x1100 { vftable, spare, name }
    put(&mut b, 0x100C, 0x1040);
    put(&mut b, 0x1040, 1);
    put(&mut b, 0x1044, 0x1080);
    put(&mut b, 0x1084, 0x1100);
    match name {
        Some(n) => b[0x1110..0x1110 + n.len()].copy_from_slice(n),
        None => b[0x1110..].fill(b'A'),
    }
    b
}

#[test]
fn the_thrown_type_is_read_inside_the_image() {
    let img = image(0x2000, Some(b".?AVbad_alloc@std@@\0"));
    let base = img.as_ptr() as usize;
    let mut out = [0xFFu8; NAME];
    unsafe {
        assert_eq!(image_size(base), Some(0x2000));
        assert_eq!(throw_type_name(base, base + 0x1000, &mut out), 19);
    }
    assert_eq!(&out[..20], b".?AVbad_alloc@std@@\0");
    assert!(out[19..].iter().all(|&b| b == 0));
    let mut r = Record::EMPTY;
    r.name = out;
    assert_eq!(r.type_name(), ".?AVbad_alloc@std@@");
}

#[test]
fn a_long_type_name_is_cut_and_a_bad_throw_info_gives_none() {
    let long = [b'x'; 100];
    let mut named = long.to_vec();
    named.push(0);
    let img = image(0x2000, Some(&named));
    let base = img.as_ptr() as usize;
    let mut out = [0u8; NAME];
    unsafe {
        assert_eq!(throw_type_name(base, base + 0x1000, &mut out), NAME - 1);
        assert_eq!(&out[..NAME - 1], &long[..NAME - 1]);
        assert_eq!(out[NAME - 1], 0);
        // the throw info outside the image
        assert_eq!(throw_type_name(base, base + 0x2000, &mut out), 0);
        assert_eq!(throw_type_name(base, base.wrapping_sub(0x100), &mut out), 0);
        assert_eq!(throw_type_name(0, base + 0x1000, &mut out), 0);
        assert!(out.iter().all(|&b| b == 0));
    }
    // a catchable type array beyond the image's end
    let mut img = image(0x2000, Some(b"T\0"));
    img[0x100C..0x1010].copy_from_slice(&0x5000u32.to_le_bytes());
    let base = img.as_ptr() as usize;
    unsafe { assert_eq!(throw_type_name(base, base + 0x1000, &mut out), 0) };
    // no catchable types
    let mut img = image(0x2000, Some(b"T\0"));
    img[0x1040..0x1044].fill(0);
    let base = img.as_ptr() as usize;
    unsafe { assert_eq!(throw_type_name(base, base + 0x1000, &mut out), 0) };
    // not an image
    let mut img = image(0x2000, Some(b"T\0"));
    img[0] = b'X';
    let base = img.as_ptr() as usize;
    unsafe {
        assert_eq!(image_size(base), None);
        assert_eq!(throw_type_name(base, base + 0x1000, &mut out), 0);
    }
}

#[test]
fn a_name_without_its_zero_stops_at_the_image_end() {
    // (the descriptor's name begins 0x10 bytes before the end of a 0x1120-byte image)
    let img = image(0x1120, None);
    let base = img.as_ptr() as usize;
    let mut out = [0u8; NAME];
    unsafe { assert_eq!(throw_type_name(base, base + 0x1000, &mut out), 0x10) };
    assert_eq!(&out[..0x10], &[b'A'; 0x10]);
    assert!(out[0x10..].iter().all(|&b| b == 0));
}

/// `f` with the context of this frame: the frames it unwinds to are still there while `f` runs
/// (below them).
#[inline(never)]
fn in_frame<R>(f: impl FnOnce(&CONTEXT) -> R) -> R {
    #[repr(align(16))]
    struct Aligned(CONTEXT);
    let mut c = Aligned(unsafe { std::mem::zeroed() });
    unsafe { RtlCaptureContext(&mut c.0) };
    std::hint::black_box(f(&c.0))
}

fn exception(code: u32, at: usize) -> EXCEPTION_RECORD {
    let mut r: EXCEPTION_RECORD = unsafe { std::mem::zeroed() };
    r.ExceptionCode = code as i32;
    r.ExceptionAddress = at as *mut _;
    r
}

#[test]
fn an_exception_in_a_module_is_kept_with_its_stack() {
    let (t, ring) = (Table::new(), Box::new(Ring::new()));
    let rip = in_frame(|ctx| {
        let rip = ctx.Rip as usize;
        let mut rec = exception(0xC000_0005, rip);
        rec.NumberParameters = 2;
        rec.ExceptionInformation[0] = 1;
        rec.ExceptionInformation[1] = 0x1234;
        unsafe {
            // not in a module of the table: nothing
            assert!(!note_in(&t, &ring, &rec, ctx, 1.0));
            assert_eq!(ring.head(), 0);
            t.add(0, rip - 0x10, 0x100);
            assert!(note_in(&t, &ring, &rec, ctx, 2.5));
        }
        rip
    });
    let s = ring.snapshot();
    assert_eq!(s.len(), 1);
    let r = s[0].1;
    assert_eq!((r.at, r.code, r.address, r.params, r.module, r.via), (2.5, 0xC000_0005, rip, 2, 0, VIA_ADDRESS));
    assert_eq!(r.info, [1, 0x1234, 0, 0]);
    assert_eq!(r.thread, unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() });
    assert!(r.nframes >= 3, "{} frames", r.nframes);
    assert_eq!(r.frames[0], rip);
    assert!(r.frames[1..r.nframes as usize].iter().all(|&a| a != 0));
    assert_eq!(r.type_name(), "");
    let line = r.line(&mut |a| t.describe(a).unwrap_or_else(|| format!("{a:#x}")));
    assert!(line.starts_with("exception 0xc0000005 at nvwgf2umx.dll+0x10 on thread "), "{line}");
    assert!(line.contains("2 parameters [0x1, 0x1234]"), "{line}");
}

#[test]
fn a_cpp_throw_with_the_driver_s_type_is_kept_with_its_name() {
    let img = image(0x2000, Some(b".?AV_com_error@@\0"));
    let base = img.as_ptr() as usize;
    let (t, ring) = (Table::new(), Box::new(Ring::new()));
    t.add(2, base, img.len());
    let mut rec = exception(CPP, 0x7FF0_0000_1000);
    rec.NumberParameters = 4;
    rec.ExceptionInformation[..4].copy_from_slice(&[0x1993_0520, 0x5555, base + 0x1000, base]);
    in_frame(|ctx| unsafe { assert!(note_in(&t, &ring, &rec, ctx, 3.0)) });
    let r = ring.snapshot()[0].1;
    assert_eq!((r.module, r.via), (2, VIA_THROW_INFO));
    assert_eq!(r.type_name(), ".?AV_com_error@@");
    let line = r.line(&mut |a| format!("{a:#x}"));
    assert!(line.contains("(thrown with D3D12Core.dll's type)") && line.contains(", type .?AV_com_error@@"), "{line}");
    // a throw of another image's type, raised elsewhere: nothing
    rec.ExceptionInformation[3] = base + 0x10;
    in_frame(|ctx| unsafe { assert!(!note_in(&t, &ring, &rec, ctx, 3.5)) });
    assert_eq!(ring.head(), 1);
}

#[test]
fn a_raise_from_the_driver_counts_by_its_caller() {
    let (t, ring) = (Table::new(), Box::new(Ring::new()));
    let frames = in_frame(|ctx| {
        let mut frames = [0usize; FRAMES];
        let n = unsafe { walk(ctx, &mut frames, FRAMES) };
        assert!(n >= 3, "{n} frames");
        // the exception's address stands for KERNELBASE!RaiseException, its caller for the driver
        t.add(6, frames[0], 1);
        let rec = exception(0x8000_0003, frames[0]);
        unsafe { assert!(!note_in(&t, &ring, &rec, ctx, 1.0), "no caller in the driver") };
        t.add(1, frames[1], 1);
        unsafe { assert!(note_in(&t, &ring, &rec, ctx, 1.0)) };
        frames
    });
    let r = ring.snapshot()[0].1;
    assert_eq!((r.module, r.via), (1, 1));
    assert_eq!(&r.frames[..2], &frames[..2]);
    assert!(r.line(&mut |a| format!("{a:#x}")).contains("(raised by caller 1, in nvwgf2um.dll)"));
}

/// `f` with the context of a frame 13 calls below `deep12`'s, each caller another function (a
/// recursion would return to one address).
#[inline(never)]
fn deep0(f: &mut dyn FnMut(&CONTEXT)) {
    in_frame(|c| f(c));
    std::hint::black_box(());
}

macro_rules! deeper {
    ($($name:ident < $next:ident),*) => {$(
        #[inline(never)]
        fn $name(f: &mut dyn FnMut(&CONTEXT)) {
            $next(f);
            std::hint::black_box(());
        }
    )*};
}
deeper!(deep1 < deep0, deep2 < deep1, deep3 < deep2, deep4 < deep3, deep5 < deep4, deep6 < deep5, deep7 < deep6, deep8 < deep7, deep9 < deep8, deep10 < deep9, deep11 < deep10, deep12 < deep11);

#[test]
fn an_exception_elsewhere_counts_by_a_caller_up_to_the_eighth() {
    // (the exception's address stands for one in a CRT or a heap of ntdll, outside the table)
    for (depth, kept) in [(1, true), (6, true), (CALLER_DEPTH, true), (CALLER_DEPTH + 1, false)] {
        let (t, ring) = (Table::new(), Box::new(Ring::new()));
        deep12(&mut |ctx| {
            let mut frames = [0usize; FRAMES];
            let n = unsafe { walk(ctx, &mut frames, FRAMES) };
            assert!(n > CALLER_DEPTH + 1, "{n} frames");
            assert!((1..n).all(|i| !frames[..i].contains(&frames[i])), "each frame once: {frames:x?}");
            let rec = exception(0xC000_0005, frames[0]);
            unsafe { assert!(!note_in(&t, &ring, &rec, ctx, 1.0), "no caller in the driver") };
            t.add(5, frames[depth], 1);
            unsafe { assert_eq!(note_in(&t, &ring, &rec, ctx, 1.0), kept, "a driver frame at caller {depth}") };
        });
        if kept {
            let r = ring.snapshot()[0].1;
            assert_eq!((r.module, r.via as usize), (5, depth));
            assert!(r.nframes as usize > CALLER_DEPTH + 1, "the whole stack for one kept: {}", r.nframes);
            assert!(r.line(&mut |a| format!("{a:#x}")).contains(&format!("(raised by caller {depth}, in nvgpucomp64.dll)")));
        }
    }
}

#[test]
fn ucl_s_own_kinds_are_not_walked_for_a_caller() {
    let (t, ring) = (Table::new(), Box::new(Ring::new()));
    in_frame(|ctx| {
        let mut frames = [0usize; FRAMES];
        let n = unsafe { walk(ctx, &mut frames, FRAMES) };
        assert!(n >= 2, "{n} frames");
        t.add(0, frames[1], 1);
        for code in [0xC000_001D, 0x8000_0004, 0x406D_1388, STACK_OVERFLOW] {
            unsafe { assert!(!note_in(&t, &ring, &exception(code, frames[0]), ctx, 1.0), "{code:#x}") };
        }
        // in the driver itself they count
        t.add(1, frames[0], 1);
        unsafe { assert!(note_in(&t, &ring, &exception(0xC000_001D, frames[0]), ctx, 1.0)) };
    });
    assert_eq!(ring.head(), 1);
}

#[test]
fn with_the_switch_unset_nothing_is_recorded() {
    if std::env::var_os("UCL_TRACE_DRIVER_EXCEPTIONS").is_some() {
        return;
    }
    // (the global table is empty without the switch; an address in it would not be looked at)
    in_frame(|ctx| {
        TABLE.add(0, ctx.Rip as usize, 1);
        unsafe { note(&exception(0xC000_0005, ctx.Rip as usize), ctx) };
        TABLE.remove(ctx.Rip as usize);
    });
    assert!(!on());
    assert_eq!(RECORDS.head(), 0);
    assert!(RECORDS.snapshot().is_empty());
}

#[test]
fn the_live_log_writes_the_first_sixteen_per_module() {
    let ring = Box::new(Ring::new());
    let mut live = Live::new();
    let mut describe = |a: usize| format!("{a:#x}");
    assert!(live.drain(&ring, &mut describe).is_empty());
    let push = |module: u8, k: u64| {
        let mut r = record(k);
        r.module = module;
        ring.push(&r);
    };
    for k in 0..20 {
        push(0, k);
    }
    push(2, 20);
    push(2, 21);
    let lines = live.drain(&ring, &mut describe);
    assert_eq!(lines.len(), 18, "{lines:#?}");
    assert!(lines[0].starts_with("driver exception #0 at 0.000 s: exception 0xc0000005 at 0x0"), "{}", lines[0]);
    assert!(lines[15].contains("the last of nvwgf2umx.dll logged as it comes"), "{}", lines[15]);
    assert!(lines[16].starts_with("driver exception #20 "), "{}", lines[16]);
    assert!(live.drain(&ring, &mut describe).is_empty(), "nothing new");
    // more than the ring holds between two looks
    for k in 0..(RING as u64 + 6) {
        push(3, 100 + k);
    }
    let lines = live.drain(&ring, &mut describe);
    assert_eq!(lines.len(), 17, "{lines:#?}");
    assert_eq!(lines[16], "driver exceptions: 6 more not logged as they came (overwritten, dropped or still being written)");
}

#[test]
fn the_report_lists_the_ring_newest_last_with_ages() {
    let ring = Box::new(Ring::new());
    let mut describe = |a: usize| format!("{a:#x}");
    assert_eq!(report_lines(&ring, 5.0, &mut describe), ["0 kept of 0 seen (0 dropped while their slot was written), newest last"]);
    ring.push(&record(3));
    ring.push(&record(4));
    let lines = report_lines(&ring, 5.0, &mut describe);
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0], "2 kept of 2 seen (0 dropped while their slot was written), newest last");
    assert!(lines[1].starts_with("#0 -2.000 s: exception 0xc0000005 at 0x18"), "{}", lines[1]);
    assert!(lines[2].starts_with("#1 -1.000 s: "), "{}", lines[2]);
}

/// RaiseException with `code`; this function is put into the table as a driver's (the 1 KB
/// around it). A handler at the end of the chain goes on after it.
#[inline(never)]
fn raise_here(code: u32) {
    #[repr(align(16))]
    struct Aligned(CONTEXT);
    let mut c = Aligned(unsafe { std::mem::zeroed() });
    unsafe {
        RtlCaptureContext(&mut c.0);
        TABLE.add(1, c.0.Rip as usize - 0x200, 0x400);
        windows_sys::Win32::System::Diagnostics::Debug::RaiseException(code, 0, 0, std::ptr::null());
    }
    std::hint::black_box(());
}

const TEST_CODE: u32 = 0xE0C1_0001;

unsafe extern "system" fn go_on(info: *mut EXCEPTION_POINTERS) -> i32 {
    if (*(*info).ExceptionRecord).ExceptionCode as u32 == TEST_CODE {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    0
}

/// In a process of its own with the switch on: the crash handler's call records until `front`,
/// then the front handler's alone (each exception once).
#[test]
fn with_the_switch_the_front_handler_takes_over_from_the_crash_handler_s() {
    const CHILD: &str = "UCL_TEST_DRIVER_EXCEPTIONS_FRONT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        unsafe {
            crate::eh::install_crash_handler();
            assert!(on());
            // (after the crash handler's: it sees the exception first)
            windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(0, Some(go_on));
            raise_here(TEST_CODE);
            assert_eq!(RECORDS.head(), 1, "the crash handler's call");
            assert!(!FRONT.load(Ordering::Acquire));
            front();
            assert!(FRONT.load(Ordering::Acquire));
            raise_here(TEST_CODE);
            assert_eq!(RECORDS.head(), 2, "the front handler's, and only that one");
            let s = RECORDS.snapshot();
            assert!(s.iter().all(|(_, r)| r.code == TEST_CODE && r.module == 1 && r.via == 1), "{s:?}");
            assert!(front_state().starts_with("the front of the vectored chain since "), "{}", front_state());
        }
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "eh::driver_exceptions::tests::with_the_switch_the_front_handler_takes_over_from_the_crash_handler_s", "--nocapture"])
        .env(CHILD, "1")
        .env("UCL_TRACE_DRIVER_EXCEPTIONS", "1")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{}", String::from_utf8_lossy(&out.stdout));
}

/// In a process of its own with `UCL_DRIVER_REMOVAL_DUMP` alone: the front handler goes in place,
/// keeps no records, and takes the removal's print once. (The child it starts is this test binary,
/// which refuses `--ucl-minidump` at once: only the hook is shown here, `write_dump` has its own.)
#[test]
fn with_the_dump_switch_alone_the_front_handler_takes_the_removal_print_once() {
    const CHILD: &str = "UCL_TEST_REMOVAL_DUMP_FRONT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        use windows_sys::Win32::System::Diagnostics::Debug::OutputDebugStringA;
        let removals = || removal_dump::REMOVALS.load(Ordering::Relaxed);
        unsafe {
            crate::eh::install_crash_handler();
            assert!(removal_dump::on() && !on());
            windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(0, Some(go_on));
            raise_here(TEST_CODE);
            assert_eq!(RECORDS.head(), 0, "no records with the dump switch alone");
            OutputDebugStringA(b"D3D12: something else\n\0".as_ptr());
            assert_eq!(removals(), 0);
            front();
            assert!(FRONT.load(Ordering::Acquire), "the dump switch puts the front handler in place");
            OutputDebugStringA(b"D3D12: Removing Device.\n\0".as_ptr());
            assert_eq!(removals(), 1, "the front handler's hook");
            OutputDebugStringA(b"D3D12: Removing Device.\n\0".as_ptr());
            assert_eq!(removals(), 1, "once only");
            raise_here(TEST_CODE);
            assert_eq!(RECORDS.head(), 0);
        }
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "eh::driver_exceptions::tests::with_the_dump_switch_alone_the_front_handler_takes_the_removal_print_once", "--nocapture"])
        .env(CHILD, "1")
        .env("UCL_DRIVER_REMOVAL_DUMP", "1")
        .env("UCL_DRIVER_REMOVAL_DUMP_WAIT_MS", "5000")
        .env_remove("UCL_TRACE_DRIVER_EXCEPTIONS")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{}", String::from_utf8_lossy(&out.stdout));
}

/// In a process of its own with the switch on: the start with the crash handler, the modules
/// loaded already, and one loaded later through the loader's notification.
#[test]
fn with_the_switch_the_loader_notification_fills_the_table() {
    const CHILD: &str = "UCL_TEST_DRIVER_EXCEPTIONS_CHILD";
    if std::env::var_os(CHILD).is_some() {
        use windows_sys::Win32::Foundation::FreeLibrary;
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, LoadLibraryW};
        unsafe {
            crate::eh::install_crash_handler();
            assert!(on());
            let ntdll = GetModuleHandleW(windows_sys::w!("ntdll.dll")) as usize;
            assert!(TABLE.at(ntdll + 0x1000).is_some_and(|(k, b)| k == 7 && b == ntdll), "{}", TABLE.summary());
            for name in [windows_sys::w!("d3d12.dll"), windows_sys::w!("dxgi.dll")] {
                let h = GetModuleHandleW(name) as usize;
                if h != 0 {
                    assert!(TABLE.driver_at(h).is_some(), "loaded before the start: {}", TABLE.summary());
                }
            }
            let core = windows_sys::w!("D3D12Core.dll");
            if !GetModuleHandleW(core).is_null() {
                eprintln!("D3D12Core.dll was loaded already: the notification is not shown by it");
                return;
            }
            let h = LoadLibraryW(core);
            if h.is_null() {
                eprintln!("no D3D12Core.dll on this system");
                return;
            }
            let size = image_size(h as usize).unwrap();
            assert_eq!(TABLE.driver_based(h as usize), Some(2), "{}", TABLE.summary());
            assert_eq!(TABLE.driver_at(h as usize + size - 1), Some(2));
            assert_eq!(TABLE.driver_at(h as usize + size), None);
            FreeLibrary(h);
            if GetModuleHandleW(core).is_null() {
                assert_eq!(TABLE.driver_at(h as usize), None, "unloaded: {}", TABLE.summary());
            }
            assert_eq!(RECORDS.head(), 0, "nothing raised");
        }
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "eh::driver_exceptions::tests::with_the_switch_the_loader_notification_fills_the_table", "--nocapture"])
        .env(CHILD, "1")
        .env("UCL_TRACE_DRIVER_EXCEPTIONS", "1")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{}", String::from_utf8_lossy(&out.stdout));
}

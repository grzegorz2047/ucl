#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn stub_returns_configured_value_and_counts_calls() {
    let addr = make_stub("unit.dll", "Answer", 42);
    let f: extern "system" fn(usize, usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(addr) };
    assert_eq!(f(1, 2, 3, 4, 5), 42);
    assert_eq!(f(0, 0, 0, 0, 0), 42);
    let info = all_stubs().into_iter().find(|s| s.name == "Answer").unwrap();
    assert_eq!(info.calls.load(Ordering::Relaxed), 2);
    assert_ne!(info.first_caller.load(Ordering::Relaxed), 0);
    // same key → same thunk
    assert_eq!(make_stub("UNIT.dll", "Answer", 1), addr);
}

#[test]
fn builtin_db_parses_with_overrides() {
    let mut ov = std::collections::BTreeMap::new();
    ov.insert("kernelx.dll!Foo".to_string(), "7".to_string());
    ov.insert("xgameplatform.dll!PerAlias".to_string(), "0".to_string());
    ov.insert("xgameruntime.dll!CanonicalFn".to_string(), "1".to_string());
    let db = StubDb::parse(BUILTIN_DB, &ov);
    assert_eq!(db.return_for("kernelx.dll", "Foo"), 7);
    assert_eq!(db.return_for("xgameruntime.dll", "XSomethingUnknown"), 0x8000_4001);
    assert_eq!(db.return_for("kernelx.dll", "SomethingUnknown"), 0);
    assert_eq!(db.ordinal_name("d3d12_x.dll", 7), Some("D3D12CreateDevice"));
    // Routed HLE aliases inherit canonical module defaults while preserving per-alias overrides.
    assert_eq!(db.return_for_with_fallback("xgameplatform.dll", Some("xgameruntime.dll"), "XUnknown"), 0x8000_4001);
    assert_eq!(db.return_for_with_fallback("d3d12x.dll", Some("d3d12_xs.dll"), "D3D12Unknown"), 0x8000_4001);
    assert_eq!(db.return_for_with_fallback("xgameplatform.dll", Some("xgameruntime.dll"), "PerAlias"), 0);
    assert_eq!(db.return_for_with_fallback("xgameplatform.dll", Some("xgameruntime.dll"), "CanonicalFn"), 1);
    assert_eq!(db.return_for_with_fallback("xgameplatform.dll", Some("xgameruntime.dll"), "XGameUiShowErrorDialogAsync"), 0x8000_4004);
    assert_eq!(db.return_for_with_fallback("advapi32legacy.dll", Some("kernelx.dll"), "SomethingUnknown"), 0);
}

#[test]
fn make_stub_info_is_race_free_under_concurrency() {
    use std::sync::{Arc, Barrier};

    const THREADS: usize = 8;
    const ITERS: usize = 50;

    for iter in 0..ITERS {
        let func = format!("ConcurrentRaceFn_{iter}");
        let barrier = Arc::new(Barrier::new(THREADS));
        let handles: Vec<_> = (0..THREADS)
            .map(|t| {
                let barrier = Arc::clone(&barrier);
                let func = func.clone();
                let dll = if t % 2 == 0 { "RaceStub.dll" } else { "racestub.dll" };
                std::thread::spawn(move || {
                    barrier.wait();
                    let (addr, info) = make_stub_info(dll, &func, 0x8000_4001);
                    (addr, info as *const StubInfo as usize)
                })
            })
            .collect();

        let results: Vec<(usize, usize)> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let first = results[0];
        assert_ne!(first.0, 0);
        for &r in &results[1..] {
            assert_eq!(r, first, "iter {iter}: concurrent callers received different stubs");
        }
        assert_eq!(
            info_of_stub(first.0).map(|i| i as *const StubInfo as usize),
            Some(first.1)
        );
        let count = all_stubs()
            .into_iter()
            .filter(|s| s.dll.eq_ignore_ascii_case("racestub.dll") && s.name == func)
            .count();
        assert_eq!(count, 1, "iter {iter}: duplicate StubInfo pushed to ALL");
    }
}

#[test]
fn stub_thunk_unwinds_through_pdata_to_its_caller() {
    use std::sync::atomic::AtomicUsize;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        RtlCaptureContext, RtlLookupFunctionEntry, RtlVirtualUnwind, CONTEXT, UNW_FLAG_NHANDLER,
    };

    static THUNK_ADDR: AtomicUsize = AtomicUsize::new(0);
    static SAW_THUNK_FRAME: AtomicUsize = AtomicUsize::new(0);
    static UNWOUND_CALLER: AtomicUsize = AtomicUsize::new(0);

    fn hook(_info: &StubInfo, caller: usize) {
        let thunk = THUNK_ADDR.load(Ordering::Acquire);
        #[repr(align(16))]
        struct Aligned(CONTEXT);
        unsafe {
            let mut ctx: Aligned = std::mem::zeroed();
            RtlCaptureContext(&mut ctx.0);
            for _ in 0..16 {
                let rip = ctx.0.Rip;
                if rip == 0 {
                    break;
                }
                let mut base = 0u64;
                let f = RtlLookupFunctionEntry(rip, &mut base, std::ptr::null_mut());
                assert!(!f.is_null(), "missing .pdata for frame {rip:#x} while unwinding stub hook");
                let mut data = std::ptr::null_mut();
                let mut frame = 0u64;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, rip, f, &mut ctx.0, &mut data, &mut frame, std::ptr::null_mut());
                if base as usize == thunk {
                    SAW_THUNK_FRAME.store(1, Ordering::Release);
                    UNWOUND_CALLER.store(ctx.0.Rip as usize, Ordering::Release);
                    assert_eq!(ctx.0.Rip as usize, caller, "unwound caller must match stub return address");
                    break;
                }
            }
        }
    }

    let (addr, info) = make_stub_info("UnwindTest.dll", "UnwindStubFn", 0x1234);
    THUNK_ADDR.store(addr, Ordering::Release);
    info.hook.store(hook as StubHook as usize, Ordering::Release);
    let f: extern "system" fn() -> u64 = unsafe { std::mem::transmute(addr) };
    assert_eq!(f(), 0x1234);
    assert_eq!(SAW_THUNK_FRAME.load(Ordering::Acquire), 1, "unwind never saw the stub thunk's .pdata frame");
    assert_ne!(UNWOUND_CALLER.load(Ordering::Acquire), 0);
}

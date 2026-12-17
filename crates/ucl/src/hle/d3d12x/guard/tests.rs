#![cfg(feature = "t-d3d12x-misc")]
use super::*;

extern "system" fn original(a: u64, b: u64, c: u64, d: u64, e: u64, f: f64) -> u64 {
    a + 10 * b + 100 * c + 1000 * d + 10000 * e + (f * 100000.0) as u64
}

extern "system" fn console(a: u64, b: u64, c: u64, d: u64, e: u64, f: f64) -> u64 {
    original(a, b, c, d, e, f) + 7
}

#[test]
fn split_sends_non_game_callers_to_the_pc_method() {
    let s = make_split(console as usize, original as usize);
    let f: extern "system" fn(u64, u64, u64, u64, u64, f64) -> u64 = unsafe { std::mem::transmute(s) };
    assert_eq!(f(1, 2, 3, 4, 5, 6.0), 654321);
}

extern "system" fn newer(a: u64, b: u64, c: u64, d: u64, e: u64, f: f64) -> u64 {
    original(a, b, c, d, e, f) + 9
}

/// Non-game callers reach the PC method whatever the layout, with every argument (stack
/// and floating-point ones too) intact; the layout flag is read at each call.
#[test]
fn layout_split_keeps_the_runtime_on_the_pc_method() {
    static NEWER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let s = make_layout_split(LayoutTargets { older: console as usize, newer: newer as usize, pc: original as usize, newer_layout: &NEWER });
    let f: extern "system" fn(u64, u64, u64, u64, u64, f64) -> u64 = unsafe { std::mem::transmute(s) };
    assert_eq!(f(1, 2, 3, 4, 5, 6.0), 654321);
    NEWER.store(true, std::sync::atomic::Ordering::Release);
    assert_eq!(f(1, 2, 3, 4, 5, 6.0), 654321);
    // the choice itself
    let t = LayoutTargets { older: 1, newer: 2, pc: 3, newer_layout: &NEWER };
    assert_eq!(unsafe { pick_layout(0, &t) }, 3, "not from a game image");
}

extern "system" fn halves(a: u64, b: u64, c: u64, d: u64, e: u64, f: f64) -> f64 {
    original(a, b, c, d, e, f) as f64 / 2.0
}

/// Integer, stack and floating-point arguments reach the original and its result (integer
/// or floating-point) comes back through the call-through tracer.
#[test]
fn call_tracer_forwards_arguments_and_results() {
    let t = make_call_tracer(original as usize, "unit!original".into());
    let f: extern "system" fn(u64, u64, u64, u64, u64, f64) -> u64 = unsafe { std::mem::transmute(t) };
    assert_eq!(f(1, 2, 3, 4, 5, 6.0), 654321);
    let t = make_call_tracer(halves as usize, "unit!halves".into());
    let f: extern "system" fn(u64, u64, u64, u64, u64, f64) -> f64 = unsafe { std::mem::transmute(t) };
    assert_eq!(f(1, 2, 3, 4, 5, 6.0), 327160.5);
}

static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

unsafe extern "system" fn note_first(_caller: usize, data: u64, frame: *const u64) -> usize {
    SEEN.store(*frame.add(0x80 / 8) * 100 + data, std::sync::atomic::Ordering::Relaxed);
    0
}

/// The hook before a call sees its first argument (the object) and its data; the original
/// then gets every argument and its result goes back.
#[test]
fn a_hook_before_a_call_sees_the_object_and_forwards_everything() {
    let t = make_before(original as usize, 7, note_first);
    let f: extern "system" fn(u64, u64, u64, u64, u64, f64) -> u64 = unsafe { std::mem::transmute(t) };
    assert_eq!(f(1, 2, 3, 4, 5, 6.0), 654321);
    assert_eq!(SEEN.load(std::sync::atomic::Ordering::Relaxed), 107);
}

#[test]
fn guard_forwards_calls_that_do_not_come_from_a_game_image() {
    let info = stubs::new_info("unit.dll", "IGuard::#7", 0);
    let g = make_guard(original as usize, info);
    let f: extern "system" fn(u64, u64, u64, u64, u64, f64) -> u64 = unsafe { std::mem::transmute(g) };
    // all integer args, a stack arg and a float arg survive the round trip
    assert_eq!(f(1, 2, 3, 4, 5, 6.0), 654321);
    assert_eq!(info.calls.load(std::sync::atomic::Ordering::Relaxed), 0);
}

#[test]
fn guard_thunk_unwinds_through_pdata_to_its_caller() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        RtlCaptureContext, RtlLookupFunctionEntry, RtlVirtualUnwind, CONTEXT, UNW_FLAG_NHANDLER,
    };

    static THUNK_ADDR: AtomicUsize = AtomicUsize::new(0);
    static SAW_THUNK_FRAME: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn decide_check(caller: usize, target: u64, _frame: *const u64) -> usize {
        let thunk = THUNK_ADDR.load(Ordering::Acquire);
        #[repr(align(16))]
        struct Aligned(CONTEXT);
        let mut ctx: Aligned = std::mem::zeroed();
        RtlCaptureContext(&mut ctx.0);
        for _ in 0..16 {
            let rip = ctx.0.Rip;
            if rip == 0 {
                break;
            }
            let mut base = 0u64;
            let f = RtlLookupFunctionEntry(rip, &mut base, std::ptr::null_mut());
            assert!(!f.is_null(), "missing .pdata for frame {rip:#x} while unwinding guard thunk");
            let mut data = std::ptr::null_mut();
            let mut frame = 0u64;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, rip, f, &mut ctx.0, &mut data, &mut frame, std::ptr::null_mut());
            if base as usize == thunk {
                SAW_THUNK_FRAME.store(1, Ordering::Release);
                assert_eq!(ctx.0.Rip as usize, caller, "unwound caller must match guard return address");
                assert_eq!((ctx.0.Rcx, ctx.0.Rdx, ctx.0.R8, ctx.0.R9), (1, 2, 3, 4));
                break;
            }
        }
        target as usize
    }

    let t = thunk(Tail::JumpToResult, original as usize as u64, decide_check as usize);
    THUNK_ADDR.store(t, Ordering::Release);
    let f: extern "system" fn(u64, u64, u64, u64, u64, f64) -> u64 = unsafe { std::mem::transmute(t) };
    assert_eq!(f(1, 2, 3, 4, 5, 6.0), 654321);
    assert_eq!(SAW_THUNK_FRAME.load(Ordering::Acquire), 1, "unwind never saw the guard thunk's .pdata frame");
}

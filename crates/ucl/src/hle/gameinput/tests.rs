#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn xinput_buttons_map_to_gameinput() {
    // A + B + D-pad up + start
    assert_eq!(buttons_from_xinput(0x1000 | 0x2000 | 0x0001 | 0x0010), A | B | DPAD_UP | MENU);
    assert_eq!(ui_navigation(A | B | DPAD_LEFT), 0x4 | 0x8 | 0x40);
    assert_eq!(std::mem::offset_of!(DeviceInfo, supported_input), 104);
}

#[test]
fn readings_come_and_go() {
    unsafe {
        let reading = OwnedReading::new(GamepadState { buttons: A, ..Default::default() }, 1, 1);
        let mut r = std::ptr::null_mut();
        assert_eq!(current_reading(KIND_GAMEPAD, std::ptr::null_mut(), &mut r, || Some(reading.clone())), S_OK);
        assert_eq!(r, reading.0);
        let mut s = GamepadState::default();
        assert!(reading_gamepad(r, &mut s));
        assert_eq!(s.buttons, A);
        let mut d = std::ptr::null_mut();
        reading_device(r, &mut d);
        assert_eq!(d, device());
        assert_eq!(reading_release(r), 1);
        assert_eq!(
            current_reading(0x10, std::ptr::null_mut(), &mut r, || panic!("keyboard kind")),
            GAMEINPUT_E_READING_NOT_FOUND
        );
        assert!(r.is_null());
    }
}

fn record_test_reading(history: &mut ReadingHistory, buttons: u32, now: u64) -> OwnedReading {
    assert!(history.record(GamepadState { buttons, ..Default::default() }, now));
    history.readings.back().unwrap().clone()
}

#[test]
fn adjacent_readings_preserve_a_tap_after_idle() {
    let pressed_at = HISTORY_US + 2;
    let now = pressed_at + 3;
    let history = Mutex::new(ReadingHistory::new());
    let (neutral, pressed, released) = {
        let mut stream = history.lock().unwrap();
        let neutral = record_test_reading(&mut stream, 0, 1);
        let pressed = record_test_reading(&mut stream, A, pressed_at);
        assert!(!stream.record(pressed.reading().state, pressed_at + 1));
        let released = record_test_reading(&mut stream, 0, pressed_at + 2);
        assert_eq!(stream.readings.back().unwrap().0, released.0);
        (neutral, pressed, released)
    };
    // Use the same out-pointer and filtering path as the IGameInput vtable.
    let mut out = std::ptr::null_mut();
    unsafe {
        let any_device = std::ptr::null_mut();
        assert_eq!(adjacent_reading::<true>(&history, neutral.0, KIND_GAMEPAD, any_device, &mut out, now), S_OK);
        assert_eq!(out, pressed.0);
        let mut state = GamepadState::default();
        assert!(reading_gamepad(out, &mut state));
        assert_eq!(state.buttons, A);
        assert_eq!(reading_timestamp(out), pressed_at);
        assert!(reading_sequence(out, KIND_GAMEPAD) > reading_sequence(neutral.0, KIND_GAMEPAD));
        reading_release(out);

        assert_eq!(adjacent_reading::<true>(&history, pressed.0, KIND_GAMEPAD, any_device, &mut out, now), S_OK);
        assert_eq!(out, released.0);
        assert!(reading_gamepad(out, &mut state));
        assert_eq!(state.buttons, 0);
        reading_release(out);

        let gamepad = device().cast();
        assert_eq!(adjacent_reading::<false>(&history, released.0, KIND_GAMEPAD, gamepad, &mut out, now), S_OK);
        assert_eq!(out, pressed.0);
        reading_release(out);

        assert_eq!(
            adjacent_reading::<true>(&history, released.0, KIND_GAMEPAD, gamepad, &mut out, now),
            GAMEINPUT_E_READING_NOT_FOUND
        );
        assert!(out.is_null());
    }
}

#[test]
fn adjacent_readings_check_inputs_and_keep_caller_references_alive() {
    use std::ptr::{dangling_mut, null_mut};
    let history = Mutex::new(ReadingHistory::new());
    let (old, latest) = {
        let mut stream = history.lock().unwrap();
        let old = record_test_reading(&mut stream, A, 1);
        let latest = record_test_reading(&mut stream, 0, HISTORY_US + 1);
        (old, latest)
    };
    let valid = KIND_GAMEPAD;
    let mut out = dangling_mut();
    unsafe {
        assert_eq!(adjacent_reading::<true>(&history, old.0, valid, null_mut(), null_mut(), 1), E_POINTER);
        assert_eq!(adjacent_reading::<true>(&history, null_mut(), valid, null_mut(), &mut out, 1), E_POINTER);
        assert!(out.is_null());
        assert_eq!(
            adjacent_reading::<true>(&history, old.0, 0x10, null_mut(), &mut out, 1),
            GAMEINPUT_E_READING_NOT_FOUND
        );
        assert_eq!(
            adjacent_reading::<true>(&history, old.0, valid, dangling_mut::<Object>().cast(), &mut out, 1),
            GAMEINPUT_E_READING_NOT_FOUND
        );

        // At the retention boundary the old reading is still available.
        assert_eq!(adjacent_reading::<false>(&history, latest.0, valid, null_mut(), &mut out, HISTORY_US + 1), S_OK);
        assert_eq!(out, old.0);
        let caller_ref = out;
        drop(old);
        assert_eq!(
            adjacent_reading::<false>(&history, latest.0, valid, null_mut(), &mut out, HISTORY_US + 2),
            GAMEINPUT_E_READING_NOT_FOUND
        );
        assert!(out.is_null());
        // The predecessor cannot advance when its successor is also expired,
        // even though that successor remains available as the current reading.
        assert_eq!(
            adjacent_reading::<true>(&history, caller_ref, valid, null_mut(), &mut out, 2 * HISTORY_US + 2),
            GAMEINPUT_E_REFERENCE_READING_TOO_OLD
        );
        assert!(out.is_null());
        assert_eq!(reading_timestamp(caller_ref), 1);
        let mut state = GamepadState::default();
        assert!(reading_gamepad(caller_ref, &mut state));
        assert_eq!(state.buttons, A);
        reading_release(caller_ref);

        assert_eq!(
            adjacent_reading::<false>(&history, latest.0, valid, null_mut(), &mut out, 3 * HISTORY_US),
            GAMEINPUT_E_READING_NOT_FOUND
        );
        assert!(out.is_null());
    }
    let stream = history.lock().unwrap();
    assert_eq!(stream.readings.len(), 1);
    assert_eq!(stream.readings.back().unwrap().0, latest.0);
}

#[test]
fn current_reading_returns_distinct_handles_while_idle_and_walks_history() {
    let history = Mutex::new(ReadingHistory::new());
    {
        let mut stream = history.lock().unwrap();
        assert!(stream.record(GamepadState::default(), 1));
    }

    let mut r1 = std::ptr::null_mut();
    let mut r2 = std::ptr::null_mut();
    let mut out = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            current_reading(KIND_GAMEPAD, device().cast(), &mut r1, || history.lock().unwrap().latest_reading()),
            S_OK
        );
        assert_eq!(
            current_reading(KIND_GAMEPAD, device().cast(), &mut r2, || history.lock().unwrap().latest_reading()),
            S_OK
        );
        assert_ne!(r1, r2, "consecutive idle GetCurrentReading calls must return distinct COM handles");
        assert_eq!(reading_sequence(r1, KIND_GAMEPAD), reading_sequence(r2, KIND_GAMEPAD));
        assert_eq!(reading_timestamp(r1), reading_timestamp(r2));
        assert_eq!(reading_release(r1), 0, "distinct handle owns its own COM refcount");

        // While still idle, GetNextReading from the distinct handle reports no newer reading.
        assert_eq!(
            adjacent_reading::<true>(&history, r2, KIND_GAMEPAD, device().cast(), &mut out, 2),
            GAMEINPUT_E_READING_NOT_FOUND
        );
        assert!(out.is_null());

        // After an idle gap longer than HISTORY_US, a tap moves the initial reading to predecessor.
        let pressed_at = HISTORY_US + 2;
        let now = pressed_at + 3;
        let (pressed, released) = {
            let mut stream = history.lock().unwrap();
            let pressed = record_test_reading(&mut stream, A, pressed_at);
            let released = record_test_reading(&mut stream, 0, pressed_at + 2);
            (pressed, released)
        };

        assert_eq!(
            adjacent_reading::<true>(&history, r2, KIND_GAMEPAD, device().cast(), &mut out, now),
            S_OK
        );
        assert_eq!(out, pressed.0);
        reading_release(out);

        assert_eq!(
            adjacent_reading::<true>(&history, pressed.0, KIND_GAMEPAD, device().cast(), &mut out, now),
            S_OK
        );
        assert_eq!(out, released.0);
        reading_release(out);

        // A fresh current handle for the latest reading can also walk backwards.
        let mut r3 = std::ptr::null_mut();
        assert_eq!(
            current_reading(KIND_GAMEPAD, device().cast(), &mut r3, || history.lock().unwrap().latest_reading()),
            S_OK
        );
        assert_ne!(r3, released.0);
        assert_eq!(
            adjacent_reading::<false>(&history, r3, KIND_GAMEPAD, device().cast(), &mut out, now),
            S_OK
        );
        assert_eq!(out, pressed.0);
        reading_release(out);

        assert_eq!(reading_release(r3), 0);
        assert_eq!(reading_release(r2), 0);
    }
}

#[test]
fn get_current_reading_consecutive_idle_calls_return_distinct_pointers() {
    let mut r1 = std::ptr::null_mut();
    let mut r2 = std::ptr::null_mut();
    unsafe {
        assert_eq!(get_current_reading(input(), KIND_GAMEPAD, device().cast(), &mut r1), S_OK);
        assert_eq!(get_current_reading(input(), KIND_GAMEPAD, device().cast(), &mut r2), S_OK);
        assert!(!r1.is_null());
        assert!(!r2.is_null());
        assert_ne!(r1, r2, "polling GetCurrentReading twice without input must not return the same pointer");
        let mut s1 = GamepadState::default();
        let mut s2 = GamepadState::default();
        assert!(reading_gamepad(r1, &mut s1));
        assert!(reading_gamepad(r2, &mut s2));
        let mut d = std::ptr::null_mut();
        reading_device(r1, &mut d);
        assert_eq!(d, device());
        assert_eq!(reading_release(r1), 0);
        assert_eq!(reading_release(r2), 0);
    }
}

#[test]
fn press_script_parses_buttons_and_times() {
    let v = parse_presses("14:A, 18.5:down,20:Rb,junk,3:NOPE", "1,2.5");
    assert_eq!(v, vec![(1.0, A), (2.5, A), (14.0, A), (18.5, DPAD_DOWN), (20.0, RIGHT_SHOULDER)]);
    assert!(parse_presses("", "").is_empty());
}

#[test]
fn keyboard_mouse_config_gates_keyboard_and_kbm_but_keeps_scripted() {
    let mut s = GamepadState { buttons: B, left_x: 0.25, ..Default::default() };
    let mut keyboard_called = false;
    let mut kbm_called = false;
    let mut scripted_called = false;

    merge_host_inputs(
        &mut s,
        false,
        || {
            keyboard_called = true;
            MENU
        },
        |st| {
            kbm_called = true;
            st.left_x = 1.0;
            st.buttons |= X;
        },
        || {
            scripted_called = true;
            A
        },
    );
    assert!(!keyboard_called, "keyboard() must not run when keyboard_mouse = false");
    assert!(!kbm_called, "kbm::apply() must not run when keyboard_mouse = false");
    assert!(scripted_called, "scripted() must still run when keyboard_mouse = false");
    assert_eq!(s.buttons, B | A);
    assert_eq!(s.left_x, 0.25);

    let mut s2 = GamepadState::default();
    merge_host_inputs(
        &mut s2,
        true,
        || MENU,
        |st| {
            st.left_x = -1.0;
            st.buttons |= Y;
        },
        || A,
    );
    assert_eq!(s2.buttons, MENU | Y | A);
    assert_eq!(s2.left_x, -1.0);
}

#[test]
fn query_interface_validates_iids_and_refcounts() {
    type QiFn = unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT;
    const UNKNOWN_IID: GUID = GUID::from_u128(0xdeadbeef_1234_5678_9abc_def012345678);

    unsafe fn call_qi(obj: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        let vtbl = *(obj as *const *const usize);
        let f: QiFn = std::mem::transmute(*vtbl);
        f(obj, iid, out)
    }

    unsafe {
        let sentinel = 0x1234usize as *mut c_void;

        // IGameInput
        let g = input() as *mut c_void;
        let mut out = sentinel;
        assert_eq!(call_qi(g, &IID_IUNKNOWN, &mut out), S_OK);
        assert_eq!(out, g);
        out = sentinel;
        assert_eq!(call_qi(g, &IID_IGAMEINPUT, &mut out), S_OK);
        assert_eq!(out, g);
        for bad in [&IID_IGAMEINPUT_DEVICE, &IID_IGAMEINPUT_READING, &UNKNOWN_IID] {
            out = sentinel;
            assert_eq!(call_qi(g, bad, &mut out), E_NOINTERFACE);
            assert!(out.is_null(), "failed QueryInterface must zero *out");
        }
        out = sentinel;
        assert_eq!(call_qi(g, std::ptr::null(), &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(call_qi(g, &IID_IGAMEINPUT, std::ptr::null_mut()), E_POINTER);

        // IGameInputDevice
        let d = device() as *mut c_void;
        out = sentinel;
        assert_eq!(call_qi(d, &IID_IUNKNOWN, &mut out), S_OK);
        assert_eq!(out, d);
        out = sentinel;
        assert_eq!(call_qi(d, &IID_IGAMEINPUT_DEVICE, &mut out), S_OK);
        assert_eq!(out, d);
        for bad in [&IID_IGAMEINPUT, &IID_IGAMEINPUT_READING, &UNKNOWN_IID] {
            out = sentinel;
            assert_eq!(call_qi(d, bad, &mut out), E_NOINTERFACE);
            assert!(out.is_null());
        }
        out = sentinel;
        assert_eq!(call_qi(d, std::ptr::null(), &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(call_qi(d, &IID_IGAMEINPUT_DEVICE, std::ptr::null_mut()), E_POINTER);

        // IGameInputReading (refcounted)
        let r = OwnedReading::new(GamepadState::default(), 1, now_us()).into_raw();
        let rp = r as *mut c_void;
        out = sentinel;
        assert_eq!(call_qi(rp, &IID_IUNKNOWN, &mut out), S_OK);
        assert_eq!(out, rp);
        assert_eq!((*r).refs.load(Ordering::Acquire), 2);
        out = sentinel;
        assert_eq!(call_qi(rp, &IID_IGAMEINPUT_READING, &mut out), S_OK);
        assert_eq!(out, rp);
        assert_eq!((*r).refs.load(Ordering::Acquire), 3);
        for bad in [&IID_IGAMEINPUT, &IID_IGAMEINPUT_DEVICE, &UNKNOWN_IID] {
            out = sentinel;
            assert_eq!(call_qi(rp, bad, &mut out), E_NOINTERFACE);
            assert!(out.is_null());
            assert_eq!((*r).refs.load(Ordering::Acquire), 3, "failed QI must not AddRef");
        }
        out = sentinel;
        assert_eq!(call_qi(rp, std::ptr::null(), &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!((*r).refs.load(Ordering::Acquire), 3);
        assert_eq!(call_qi(rp, &IID_IGAMEINPUT_READING, std::ptr::null_mut()), E_POINTER);
        assert_eq!((*r).refs.load(Ordering::Acquire), 3);

        assert_eq!(reading_release(r), 2);
        assert_eq!(reading_release(r), 1);
        assert_eq!(reading_release(r), 0);
    }
}

struct CallbackGate {
    entered: (Mutex<bool>, Condvar),
    proceed: (Mutex<bool>, Condvar),
    calls: AtomicU32,
    finished: std::sync::atomic::AtomicBool,
}

impl CallbackGate {
    fn new() -> Self {
        Self {
            entered: (Mutex::new(false), Condvar::new()),
            proceed: (Mutex::new(false), Condvar::new()),
            calls: AtomicU32::new(0),
            finished: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn on_callback(&self) {
        let n = self.calls.fetch_add(1, Ordering::AcqRel);
        if n == 0 {
            {
                let mut e = self.entered.0.lock().unwrap();
                *e = true;
                self.entered.1.notify_all();
            }
            let mut p = self.proceed.0.lock().unwrap();
            while !*p {
                p = self.proceed.1.wait(p).unwrap();
            }
            self.finished.store(true, Ordering::Release);
        }
    }

    fn wait_entered(&self) {
        let mut e = self.entered.0.lock().unwrap();
        while !*e {
            e = self.entered.1.wait(e).unwrap();
        }
    }

    fn release(&self) {
        let mut p = self.proceed.0.lock().unwrap();
        *p = true;
        self.proceed.1.notify_all();
    }
}

unsafe extern "system" fn gated_reading_cb(_token: u64, ctx: *mut c_void, _reading: *mut Reading, _overflow: bool) {
    let gate = &*(ctx as *const CallbackGate);
    gate.on_callback();
}

unsafe extern "system" fn gated_device_cb(_token: u64, ctx: *mut c_void, _dev: *mut Object, _ts: u64, _cur: u32, _prev: u32) {
    let gate = &*(ctx as *const CallbackGate);
    gate.on_callback();
}

static READING_CB_TEST_LOCK: Mutex<()> = Mutex::new(());

// These tests drive dispatch explicitly so no host input changes can
// invoke their callbacks or hold up their synchronization handshake.
fn track_test_reading_callback(context: *mut c_void, cb: ReadingCallback) -> u64 {
    let token = TOKENS.fetch_add(1, Ordering::Relaxed) + 1;
    track_reading_callback(token, context, cb, 0);
    token
}

fn dispatch_test_reading(buttons: u32) {
    let reading = OwnedReading::new(GamepadState { buttons, ..Default::default() }, 1, now_us());
    dispatch_reading_callbacks(&reading, 0);
}

#[test]
fn callback_history_filters_old_readings_and_reports_overrun() {
    let _serial = READING_CB_TEST_LOCK.lock().unwrap();
    unsafe extern "system" fn record_delivery(_token: u64, ctx: *mut c_void, _r: *mut Reading, overrun: bool) {
        // SAFETY: the test keeps this counter alive until unregistering.
        unsafe { &*ctx.cast::<AtomicU32>() }.store(if overrun { 2 } else { 1 }, Ordering::Relaxed);
    }
    let mut history = ReadingHistory::new();
    let initial = record_test_reading(&mut history, 0, 1);
    let sequence = history.sequence();
    let delivered = AtomicU32::new(0);
    let token = TOKENS.fetch_add(1, Ordering::Relaxed) + 1;
    track_reading_callback(token, (&raw const delivered).cast_mut().cast(), record_delivery, sequence);
    dispatch_reading_callbacks(&initial, 0);
    let delivered_before = delivered.load(Ordering::Relaxed);

    history.record(GamepadState { buttons: A, ..Default::default() }, 2);
    let latest = record_test_reading(&mut history, 0, HISTORY_US + 3);
    let recovered = history.next_after(sequence).unwrap();
    dispatch_reading_callbacks(&recovered, sequence);
    assert!(unsafe { unregister_callback(input(), token, 0) });
    assert_eq!(delivered_before, 0, "pre-registration readings aren't dispatched");
    assert_eq!(recovered.0, latest.0);
    assert_eq!(delivered.load(Ordering::Relaxed), 2, "expired unread readings set overrun");
}

#[test]
fn unregister_reading_callback_waits_for_in_flight_and_prevents_uaf() {
    let _serial = READING_CB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gate = Arc::new(CallbackGate::new());
    let g = input();
    let token = track_test_reading_callback(Arc::as_ptr(&gate) as *mut c_void, gated_reading_cb);

    let dispatch_thread = std::thread::spawn(|| {
        dispatch_test_reading(A);
    });
    gate.wait_entered();

    // Zero and short timeouts must fail while the callback is still in flight.
    unsafe {
        assert!(!unregister_callback(g, token, 0));
        assert!(!unregister_callback(g, token, 15_000));
    }
    assert!(!gate.finished.load(Ordering::Acquire));

    let gate_rel = Arc::clone(&gate);
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        gate_rel.release();
    });

    // Unregister must wait until the in-flight invocation completes before returning true.
    let ok = unsafe { unregister_callback(g, token, 5_000_000) };
    assert!(ok);
    assert!(gate.finished.load(Ordering::Acquire), "callback must finish before UnregisterCallback returns true");
    releaser.join().unwrap();
    dispatch_thread.join().unwrap();

    // Subsequent dispatches must never invoke the unregistered callback again.
    let calls_before = gate.calls.load(Ordering::Acquire);
    dispatch_test_reading(B);
    assert_eq!(gate.calls.load(Ordering::Acquire), calls_before);
}

#[test]
fn stop_then_unregister_still_waits_for_in_flight_callback() {
    let _serial = READING_CB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gate = Arc::new(CallbackGate::new());
    let g = input();
    let token = track_test_reading_callback(Arc::as_ptr(&gate) as *mut c_void, gated_reading_cb);

    let dispatch_thread = std::thread::spawn(|| {
        dispatch_test_reading(X);
    });
    gate.wait_entered();

    // StopCallback must not discard tracking while an invocation is still running.
    unsafe { stop_callback(g, token) };
    assert!(!gate.finished.load(Ordering::Acquire));

    let gate_rel = Arc::clone(&gate);
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        gate_rel.release();
    });

    // u64::MAX (UINT64_MAX) must wait indefinitely without overflowing Instant.
    assert!(unsafe { unregister_callback(g, token, u64::MAX) });
    assert!(gate.finished.load(Ordering::Acquire));
    releaser.join().unwrap();
    dispatch_thread.join().unwrap();
}

#[test]
fn self_unregister_from_inside_callback_does_not_deadlock() {
    let _serial = READING_CB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct SelfCtx {
        calls: AtomicU32,
        unreg_ok: std::sync::atomic::AtomicBool,
    }
    unsafe extern "system" fn self_unreg_cb(token: u64, ctx: *mut c_void, _reading: *mut Reading, _overflow: bool) {
        let c = &*(ctx as *const SelfCtx);
        c.calls.fetch_add(1, Ordering::AcqRel);
        let ok = unregister_callback(input(), token, u64::MAX);
        c.unreg_ok.store(ok, Ordering::Release);
    }

    let ctx = Box::new(SelfCtx {
        calls: AtomicU32::new(0),
        unreg_ok: std::sync::atomic::AtomicBool::new(false),
    });
    track_test_reading_callback(&*ctx as *const SelfCtx as *mut c_void, self_unreg_cb);
    dispatch_test_reading(Y);
    assert_eq!(ctx.calls.load(Ordering::Acquire), 1);
    assert!(ctx.unreg_ok.load(Ordering::Acquire));

    // Must not fire again after self-unregister.
    dispatch_test_reading(MENU);
    assert_eq!(ctx.calls.load(Ordering::Acquire), 1);
}

#[test]
fn unregister_async_device_callback_waits_for_enum_thread() {
    let gate = Arc::new(CallbackGate::new());
    let g = input();
    let mut token = 0u64;
    unsafe {
        assert_eq!(
            register_device_callback(g, std::ptr::null_mut(), KIND_GAMEPAD, STATUS, 1, Arc::as_ptr(&gate) as *mut c_void, Some(gated_device_cb), &mut token),
            S_OK
        );
    }

    gate.wait_entered();
    assert!(!unsafe { unregister_callback(g, token, 0) });
    assert!(!gate.finished.load(Ordering::Acquire));

    let gate_rel = Arc::clone(&gate);
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        gate_rel.release();
    });

    assert!(unsafe { unregister_callback(g, token, 5_000_000) });
    assert!(gate.finished.load(Ordering::Acquire));
    releaser.join().unwrap();
}

#[test]
fn after_present_button_excludes_preparation_and_preserves_old_scripts() {
    let delay = after_present_setting(" 60.58 ", false);
    assert_eq!(delay, Some(60.58));
    for first in [83.006, 154.421, 410.0] {
        let start = first + delay.unwrap();
        assert_eq!(after_present_a(start, None, delay), 0);
        assert_eq!(after_present_a(start - 0.001, Some(first), delay), 0);
        assert_eq!(after_present_a(start, Some(first), delay), A);
        assert_eq!(after_present_a(start + 0.199, Some(first), delay), A);
        assert_eq!(after_present_a(start + 0.2, Some(first), delay), 0);
        assert_eq!(after_present_a(start + 1.0, Some(first), delay), 0);
    }
    assert_eq!(after_present_setting("1", true), None);
    assert_eq!(after_present_a(1.0, Some(1.0), None), 0);
}

#[test]
fn after_present_button_rejects_bad_offsets_and_multiple_taps() {
    for s in ["", "-1", "inf", "NaN", "1,3", "0:A", "bad"] {
        assert_eq!(after_present_setting(s, false), None);
    }
    assert_eq!(after_present_setting("0", false), Some(0.0));
}

#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn default_profile_preserves_keyboard_and_mouse_bindings() {
    use InputKey::{Backspace, Down, Enter, Escape, Left, LeftCtrl, LeftShift, MouseLeft, MouseMiddle,
        MouseRight, PhysicalA, PhysicalD, PhysicalE, PhysicalQ, PhysicalS, PhysicalW, Right, Space, Tab, Up};
    let profile = InputProfile::default();
    for (key, expected) in [
        (Space, A), (Enter, A), (Escape, B), (Backspace, B), (Up, DPAD_UP),
        (Down, DPAD_DOWN), (Left, DPAD_LEFT), (Right, DPAD_RIGHT), (Tab, VIEW), (InputKey::P, MENU),
    ] {
        assert_eq!(profile.navigation_buttons(|input| input == key), expected);
    }
    for (key, expected) in [(PhysicalQ, X), (PhysicalE, Y), (LeftShift, LEFT_STICK),
        (LeftCtrl, RIGHT_STICK), (MouseMiddle, RIGHT_STICK)] {
        let mut state = GamepadState::default();
        profile.apply_keys(&mut state, |input| input == key);
        assert_eq!(state.buttons, expected);
    }
    for (key, expected) in [(PhysicalW, (0.0, 1.0)), (PhysicalA, (-1.0, 0.0)),
        (PhysicalS, (0.0, -1.0)), (PhysicalD, (1.0, 0.0))] {
        let mut state = GamepadState::default();
        profile.apply_keys(&mut state, |input| input == key);
        assert_eq!((state.left_x, state.left_y), expected);
    }
    let mut state = GamepadState::default();
    profile.apply_keys(&mut state, |input| input == MouseLeft);
    assert_eq!((state.left_trigger, state.right_trigger), (0.0, 1.0));
    profile.apply_keys(&mut state, |input| input == MouseRight);
    assert_eq!((state.left_trigger, state.right_trigger), (1.0, 1.0));
    assert_eq!(profile.wheel_up as u32, RIGHT_SHOULDER);
    assert_eq!(profile.wheel_down as u32, LEFT_SHOULDER);
}

#[test]
fn profile_inherits_defaults_and_can_replace_or_clear_bindings() {
    let legacy: crate::config::Config = toml::from_str("mouse_sensitivity = 2.0").unwrap();
    assert!(legacy.input_profile.is_default());
    let config: crate::config::Config = toml::from_str(r#"
            [input_profile]
            move_up = ["up"]
            dpad_up = []
            a = ["num0"]
            right_trigger = ["mouse_right"]
            left_trigger = ["mouse_left"]
            wheel_up = "y"
            wheel_down = "unbound"
        "#).unwrap();
    let p = &config.input_profile;
    let mut state = GamepadState { buttons: MENU, left_trigger: 0.25, ..Default::default() };
    p.apply_keys(&mut state, |key| matches!(key, InputKey::Up | InputKey::MouseRight));
    assert_eq!(state, GamepadState {
        buttons: MENU, left_y: 1.0, left_trigger: 0.25, right_trigger: 1.0, ..Default::default()
    });
    assert_eq!(p.navigation_buttons(|key| matches!(key, InputKey::Up | InputKey::Space)), 0);
    assert_eq!(p.navigation_buttons(|key| key == InputKey::Num0), A);
    assert_eq!(p.navigation_buttons(|key| key == InputKey::Escape), B);
    let mut wheel = Wheel::default();
    wheel.notches(1);
    assert_eq!(wheel.step(0.01, p.wheel_up as u32, p.wheel_down as u32), Y);
    let mut wheel = Wheel::default();
    wheel.notches(-1);
    assert_eq!(wheel.step(0.01, p.wheel_up as u32, p.wheel_down as u32), 0);

    let boot_json = serde_json::to_string(&config).unwrap();
    let host_config: crate::config::Config = serde_json::from_str(&boot_json).unwrap();
    assert_eq!(host_config.input_profile, *p);
    assert!(toml::from_str::<crate::config::Config>("[input_profile]\na = [\"typo\"]").is_err());
    assert!(toml::from_str::<crate::config::Config>("[input_profile]\nunknown = []").is_err());
}

#[test]
fn movement_keys_make_a_unit_stick() {
    assert_eq!(stick_from_keys(false, false, false, false), (0.0, 0.0));
    assert_eq!(stick_from_keys(true, false, false, false), (0.0, 1.0));
    assert_eq!(stick_from_keys(false, true, false, false), (-1.0, 0.0));
    let (x, y) = stick_from_keys(true, false, false, true);
    assert!((x - y).abs() < 1e-6 && (x * x + y * y - 1.0).abs() < 1e-6);
    // opposite keys cancel
    assert_eq!(stick_from_keys(true, true, true, true), (0.0, 0.0));
}

#[test]
fn mouse_speed_becomes_a_deflection() {
    // resting
    assert_eq!(stick_from_mouse(5.0, 0.0, 1.0), (0.0, 0.0));
    // slow movement starts past the dead zone, to the right
    let (x, y) = stick_from_mouse(100.0, 0.0, 1.0);
    assert!(x > START && x < 0.2 && y == 0.0);
    // fast movement: full deflection; the mouse moving down tilts the stick down
    let (x, y) = stick_from_mouse(0.0, 10_000.0, 1.0);
    assert!(x == 0.0 && (y + 1.0).abs() < 1e-6);
    // sensitivity scales the speed
    let (a, _) = stick_from_mouse(1000.0, 0.0, 1.0);
    let (b, _) = stick_from_mouse(1000.0, 0.0, 2.0);
    assert!(b > a);
}

#[test]
fn velocity_follows_the_counts_and_settles() {
    let mut v = Velocity::default();
    for _ in 0..50 {
        v.update(8, -4, 0.004); // 2000 counts/s right, 1000 up
    }
    assert!((v.x - 2000.0).abs() < 20.0 && (v.y + 1000.0).abs() < 10.0);
    for _ in 0..50 {
        v.update(0, 0, 0.004);
    }
    assert!(v.x.abs() < REST_SPEED && v.y.abs() < REST_SPEED);
}

#[test]
fn wheel_notches_press_bumpers_one_by_one() {
    let mut w = Wheel::default();
    w.notches(2);
    w.notches(-1); // net one notch up
    let mut presses = Vec::new();
    let mut last = 0;
    for _ in 0..100 {
        let b = w.step(0.01, RIGHT_SHOULDER, LEFT_SHOULDER);
        if b != 0 && b != last {
            presses.push(b);
        }
        last = b;
    }
    assert_eq!(presses, vec![RIGHT_SHOULDER]);
    w.notches(-2);
    let held: Vec<u32> = (0..30).map(|_| w.step(0.01, RIGHT_SHOULDER, LEFT_SHOULDER)).collect();
    // held for NOTCH_HOLD, released for NOTCH_GAP, then the second press
    assert_eq!(held.iter().filter(|&&b| b == LEFT_SHOULDER).count(), 10);
    assert!(held[..5].iter().all(|&b| b == LEFT_SHOULDER) && held[5..10].iter().all(|&b| b == 0));
}

#[test]
fn scancodes_map_to_distinct_vks_and_fall_back_safely() {
    const MAPVK_VK_TO_VSC: u32 = 0;
    const MAPVK_VSC_TO_VK: u32 = 1;
    let layout = keyboard_layout_for_window(std::ptr::null_mut());
    assert!(!layout.is_null(), "current thread should have an active Windows keyboard layout");

    let cluster = [SC_Q, SC_W, SC_E, SC_A, SC_S, SC_D];
    let mut seen_vks = Vec::new();
    for &(sc, fb) in &cluster {
        let vk = scancode_to_vk(sc, fb, layout);
        // SAFETY: pure Win32 lookup on the current thread's HKL.
        let vk_basic = unsafe { MapVirtualKeyExW(sc, MAPVK_VSC_TO_VK, layout) } as i32;
        assert_eq!(vk, vk_basic, "MAPVK_VSC_TO_VK and MAPVK_VSC_TO_VK_EX should agree for scancode {sc:#x}");
        assert_ne!(vk, 0);
        assert!(!seen_vks.contains(&vk), "scancode {sc:#x} collided with another key's VK {vk:#x}");
        seen_vks.push(vk);

        // Round-trip VK -> scancode verifies we resolved the physical key position.
        // SAFETY: pure Win32 lookup on the current thread's HKL.
        let roundtrip = unsafe { MapVirtualKeyExW(vk as u32, MAPVK_VK_TO_VSC, layout) };
        assert_eq!(roundtrip, sc, "VK {vk:#x} should round-trip back to physical scancode {sc:#x}");
    }

    // Verify MAPVK_VSC_TO_VK_EX distinguishes Left Shift (0x2A -> VK_LSHIFT 0xA0) whereas
    // MAPVK_VSC_TO_VK collapses it to generic VK_SHIFT (0x10).
    // SAFETY: pure Win32 lookup on the current thread's HKL.
    let lshift_basic = unsafe { MapVirtualKeyExW(0x2A, MAPVK_VSC_TO_VK, layout) };
    let lshift_ex = scancode_to_vk(0x2A, 0xA0, layout) as u32;
    assert_eq!(lshift_basic, 0x10);
    assert_eq!(lshift_ex, 0xA0);

    // Fallback when layout is null or scancode has no mapping.
    assert_eq!(scancode_to_vk(SC_W.0, SC_W.1, std::ptr::null_mut()), SC_W.1);
    assert_eq!(scancode_to_vk(0xFFFF, SC_Q.1, layout), SC_Q.1);
}

#[test]
fn focus_loss_resets_mouse_velocity_and_wheel_state() {
    // Seed raw deltas and active MOUSE state (velocity, in-flight & pending wheel notches, remainder).
    DX.store(250, Ordering::Relaxed);
    DY.store(-180, Ordering::Relaxed);
    WHEEL.store(240, Ordering::Relaxed);
    {
        let mut g = MOUSE.lock().unwrap_or_else(|e| e.into_inner());
        let mut v = Velocity::default();
        for _ in 0..20 {
            v.update(40, -20, 0.004);
        }
        let mut w = Wheel::default();
        w.notches(3);
        assert_eq!(w.step(0.01, RIGHT_SHOULDER, LEFT_SHOULDER), RIGHT_SHOULDER);
        *g = Some(Mouse {
            last: Instant::now(),
            velocity: v,
            wheel: w,
            wheel_rest: 90,
        });
        let m = g.as_ref().unwrap();
        assert!(m.velocity.x.abs() > REST_SPEED && m.velocity.y.abs() > REST_SPEED);
    }

    // With no focused UCL window (`WINDOW == 0`), `apply` treats focus as lost and resets everything.
    // (another test's window may be attached and in front: it is put back afterwards)
    let mut s = GamepadState::default();
    let window = WINDOW.swap(0, Ordering::AcqRel);
    apply(&mut s);
    let _ = WINDOW.compare_exchange(0, window, Ordering::AcqRel, Ordering::Acquire);
    assert_eq!(s, GamepadState::default());
    assert_eq!(DX.load(Ordering::Relaxed), 0);
    assert_eq!(DY.load(Ordering::Relaxed), 0);
    assert_eq!(WHEEL.load(Ordering::Relaxed), 0);

    let mut g = MOUSE.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.as_mut().expect("mouse state should remain allocated");
    assert_eq!(m.velocity, Velocity::default());
    assert_eq!(m.wheel_rest, 0);
    for _ in 0..20 {
        assert_eq!(m.wheel.step(0.01, RIGHT_SHOULDER, LEFT_SHOULDER), 0, "stale wheel notches must not fire after refocusing");
    }
}

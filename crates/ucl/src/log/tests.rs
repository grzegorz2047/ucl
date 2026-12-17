#![cfg(feature = "t-core-host")]
use super::*;

static LOG_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn a_panic_is_in_the_log() {
    let _guard = LOG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::temp_dir().join(format!("ucl-log-panics-{}.log", std::process::id()));
    *FILE.lock().unwrap() = Some(File::create(&path).unwrap());
    log_panics();
    let died = std::thread::Builder::new().name("ucl-dies".into()).spawn(|| panic!("gone for the run")).unwrap().join();
    *FILE.lock().unwrap() = None;
    let log = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(died.is_err());
    assert!(log.contains("thread 'ucl-dies' panicked at ") && log.contains("gone for the run"), "the log: {log:?}");
}

#[test]
fn format_origin_handles_leap_day_tz_rollover_and_qpc() {
    // 1970-01-01T00:00:00.000Z
    assert_eq!(
        format_origin(0, 0, 12345, 10_000_000),
        "log origin: utc 1970-01-01T00:00:00.000Z, local 1970-01-01T00:00:00.000+00:00, qpc 12345 (freq 10000000 Hz)",
    );
    // 2024-02-29T23:59:59.005Z with +01:00 rolls over into 2024-03-01T00:59:59.005+01:00
    let leap_ms = (days_from_civil(2024, 2, 29) * 86_400 + 23 * 3600 + 59 * 60 + 59) * 1000 + 5;
    assert_eq!(
        format_origin(leap_ms, 60, 999_888_777, 10_000_000),
        "log origin: utc 2024-02-29T23:59:59.005Z, local 2024-03-01T00:59:59.005+01:00, qpc 999888777 (freq 10000000 Hz)",
    );
    // Negative timezone offset crossing backwards to prior day
    let midnight_ms = days_from_civil(2026, 1, 1) * 86_400 * 1000 + 42;
    assert_eq!(
        format_origin(midnight_ms, -300, 42, 24_000_000),
        "log origin: utc 2026-01-01T00:00:00.042Z, local 2025-12-31T19:00:00.042-05:00, qpc 42 (freq 24000000 Hz)",
    );
}

#[test]
fn init_logs_uptime_origin_with_wall_clock_ms_and_qpc_once() {
    let _guard = LOG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_level = LEVEL.load(Ordering::Relaxed);
    let prev_echo = ECHO.load(Ordering::Relaxed);
    let prev_logged = ORIGIN_LOGGED.swap(false, Ordering::AcqRel);

    let p1 = std::env::temp_dir().join(format!("ucl-log-origin-1-{}.log", std::process::id()));
    let p2 = std::env::temp_dir().join(format!("ucl-log-origin-2-{}.log", std::process::id()));
    init(Some(&p1), Level::Error, false);
    // Second init must not emit a duplicate origin line.
    init(Some(&p2), Level::Error, false);
    *FILE.lock().unwrap() = None;

    LEVEL.store(prev_level, Ordering::Relaxed);
    ECHO.store(prev_echo, Ordering::Relaxed);
    ORIGIN_LOGGED.store(prev_logged, Ordering::Release);

    let log1 = std::fs::read_to_string(&p1).unwrap();
    let log2 = std::fs::read_to_string(&p2).unwrap();
    let _ = std::fs::remove_file(&p1);
    let _ = std::fs::remove_file(&p2);

    let o = origin();
    assert!(o.qpf > 0 && o.qpc > 0, "QPC/QPF must be positive: qpc={} qpf={}", o.qpc, o.qpf);
    assert!(o.tz_offset_min.abs() <= 14 * 60, "unexpected tz offset: {}", o.tz_offset_min);
    assert_eq!(log1.matches("log origin: utc ").count(), 1, "log1={log1:?}");
    assert!(log1.contains(", local "), "log1={log1:?}");
    assert!(log1.contains(&format!(", qpc {} (freq {} Hz)", o.qpc, o.qpf)), "log1={log1:?}");
    assert_eq!(log2.matches("log origin: utc ").count(), 0, "second init must not duplicate origin: {log2:?}");
}

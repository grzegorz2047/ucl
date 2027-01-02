#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn low_commit_is_logged_under_the_mark_and_at_each_halving() {
    assert!(!low_commit_logged(LOW_COMMIT, 0), "at the mark: not yet");
    assert!(low_commit_logged(LOW_COMMIT - 1, 0));
    assert!(!low_commit_logged(5 << 30, 7 << 30), "less, but not half of what was logged last");
    assert!(low_commit_logged(3 << 30, 7 << 30));
    assert!(low_commit_logged(0, 1), "none left");
    assert!(!low_commit_logged(9 << 30, 1 << 30), "back above the mark");
}

#[test]
fn the_system_commit_is_known_and_under_its_limit() {
    let (commit, limit) = system_commit();
    assert!(commit > 0 && commit <= limit, "{commit} of {limit}");
}

#[test]
fn process_memory_breakdown_formats_owners_ws_and_page_fault_rate() {
    use crate::hle::d3d12x::memory_report::{Kind, Part, ProcessMemoryInfo, Segment, Snapshot};
    let proc_mem = ProcessMemoryInfo {
        private_bytes: 16_000 << 20,
        working_set_bytes: 2_400 << 20,
        page_fault_count: 150_000,
    };
    let owner = Snapshot {
        commit: Some(16_000 << 20),
        local: Some(Segment { usage: 4_800 << 20, budget: 5_226 << 20 }),
        non_local: Some(Segment { usage: 5_100 << 20, budget: 7_395 << 20 }),
        parts: vec![
            Part::new("UMA window", Kind::Commit, 3_400 << 20),
            Part::new("sparse CPU copy", Kind::Commit, 700 << 20),
            Part::new("D3D12 heaps", Kind::Commit, 6_500 << 20),
        ],
        aside_allocators: None,
        live_psos: None,
        view_at_textures: None,
    };
    let line = format_process_memory_breakdown(
        proc_mem,
        Some(120_000),
        30_000,
        1_200 << 20,
        35_000 << 20,
        48_000 << 20,
        &owner,
        (900 << 20, 1_450 << 20),
        1_500,
        120 << 20,
        1_200,
        200,
        80,
    );
    assert!(line.contains("priv 16000 MB, ws 2400 MB, page_faults +30000 (1000/s), avail_phys 1200 MB, sys_commit 35000/48000 MB"), "{line}");
    assert!(line.contains("commit_owners(UMA 3400 MB [used 900 peak 1450], sparse_cpu 700 MB, d3d12_heaps 6500 MB [local 4800, non_local_other 1700], other 5400 MB)"), "{line}");
    assert!(line.contains("live_psos 1500 (120.0 MiB DXIL), retained 1200 (unused_60f 200, unused_600f 80)"), "{line}");
}

#[test]
fn peek_log_reads_checked_and_logs_only_on_change() {
    assert!(!PeekLog::from_env_str("").is_enabled());
    assert!(!PeekLog::from_env_str("  ").is_enabled());

    let mut buf = [0x11u64, 0x22, 0x33];
    let base = buf.as_ptr() as usize;
    let mut pl = PeekLog::from_env_str("0x0:2,0x10:1");
    assert!(pl.is_enabled());
    assert_eq!(
        pl.poll_lines(base),
        vec!["peek (2 s) image+0x0: 11 22", "peek (2 s) image+0x10: 33"]
    );
    assert!(pl.poll_lines(base).is_empty(), "unchanged words must not re-log");

    buf[1] = 0xDEAD_BEEF;
    let base = buf.as_ptr() as usize;
    assert_eq!(pl.poll_lines(base), vec!["peek (2 s) image+0x0: 11 deadbeef"]);
    assert!(pl.poll_lines(base).is_empty());

    // Unreadable / overflowing addresses report `?` without crashing.
    let mut bad = PeekLog::from_env_str("0x0:1");
    assert_eq!(bad.poll_lines(0), vec!["peek (2 s) image+0x0: ?"]);
    assert!(bad.poll_lines(0).is_empty());
    let mut ovf = PeekLog::from_env_str("0x10:1");
    assert_eq!(ovf.poll_lines(usize::MAX - 4), vec!["peek (2 s) image+0x10: ?"]);
}

#[test]
fn parse_zero_scan_mode_defaults_off_and_recognizes_window_and_full() {
    for off in [None, Some(""), Some("0"), Some("off"), Some("OFF"), Some("false"), Some("no"), Some("bogus")] {
        assert_eq!(parse_zero_scan_mode(off), ZeroScanMode::Off, "expected Off for {off:?}");
    }
    assert_eq!(parse_zero_scan_mode(Some("window")), ZeroScanMode::Window);
    assert_eq!(parse_zero_scan_mode(Some(" WINDOW ")), ZeroScanMode::Window);
    for full in [Some("full"), Some("FULL"), Some("1"), Some("on"), Some("true"), Some("yes")] {
        assert_eq!(parse_zero_scan_mode(full), ZeroScanMode::Full, "expected Full for {full:?}");
    }
}

#[test]
fn parse_deferred_mem_census_defaults_off() {
    for off in [None, Some(""), Some("0"), Some("off"), Some("OFF"), Some("false"), Some("no"), Some("bogus")] {
        assert!(!parse_deferred_mem_census_env(off), "expected false for {off:?}");
    }
    for on in [Some("1"), Some(" 1 "), Some("true"), Some("TRUE"), Some("on"), Some("yes")] {
        assert!(parse_deferred_mem_census_env(on), "expected true for {on:?}");
    }
}

#[test]
fn a_switch_this_program_does_not_read_is_unknown() {
    assert!(KNOWN_SWITCHES.is_sorted());
    let set = ["PATH", "UCL_NO_SUCH_SWITCH", "UCL_TILE_TELEMETRY", "UCL_A_TYPO"].map(str::to_owned);
    assert_eq!(unknown_switches(set.into_iter()), ["UCL_A_TYPO", "UCL_NO_SUCH_SWITCH"]);
    // (named by the list of cache-neutral settings only)
    assert!(!KNOWN_SWITCHES.contains(&"UCL_X_SPIN"));
}

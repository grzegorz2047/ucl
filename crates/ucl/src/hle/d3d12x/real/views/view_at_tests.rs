#![cfg(feature = "t-d3d12x-real")]
use std::time::{Duration, Instant};

use super::view_at::*;
use super::*;
use crate::hle::d3d12x::memory_report::Segment;

fn sample_key(va: u64, tag: u8) -> ViewAtKey {
    let mut desc = [0u8; 0x38];
    desc[0] = 3; // Texture2D
    desc[0x10] = tag;
    (va, view_at_key(desc))
}

#[test]
fn env_parsing_and_wine_guard() {
    assert!(!parse_flag_env(None, false));
    assert!(!parse_flag_env(Some("0"), false));
    assert!(parse_flag_env(Some("1"), false));
    assert!(parse_flag_env(Some(" 1 "), false));
    // Every new switch is ignored under Wine so PS5 stays unchanged.
    assert!(!parse_flag_env(Some("1"), true));

    assert_eq!(parse_idle_ms(None), 5000);
    assert_eq!(parse_idle_ms(Some("")), 5000);
    assert_eq!(parse_idle_ms(Some("abc")), 5000);
    assert_eq!(parse_idle_ms(Some("-5")), 5000);
    assert_eq!(parse_idle_ms(Some("0")), 0);
    assert_eq!(parse_idle_ms(Some(" 2500 ")), 2500);

    // Prerequisite truth table: active iff requested && srv_tracking && late_release.
    for req in [false, true] {
        for srv_ok in [false, true] {
            for late_ok in [false, true] {
                assert_eq!(
                    active_with(req, srv_ok, late_ok),
                    req && srv_ok && late_ok,
                    "active_with({req}, {srv_ok}, {late_ok})"
                );
            }
        }
    }
}

/// Runs in an isolated child process with `UCL_VIEW_AT_RELEASE=1` and `UCL_VRAM_DEFERRED_LAZY` /
/// `UCL_TEXTURE_BUDGET_EVICT` explicitly removed so `srv_tracking_enabled()` is guaranteed false
/// regardless of parallel tests setting `SRV_TRACKING_FOR_TEST`.
#[test]
fn active_requires_srv_tracking_and_late_release_prerequisites() {
    const CHILD: &str = "UCL_TEST_VIEW_AT_PREREQ_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::real::views::view_at_tests::active_requires_srv_tracking_and_late_release_prerequisites",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_VIEW_AT_RELEASE", "1")
            .env("UCL_ACTIVITY", "1")
            .env_remove("UCL_VRAM_DEFERRED_LAZY")
            .env_remove("UCL_TEXTURE_BUDGET_EVICT")
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&output.stdout);
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.code() == Some(0) && out.contains("1 passed"),
            "prereq child failed ({:?}):\nstdout:\n{out}\nstderr:\n{err}",
            output.status,
        );
        return;
    }

    assert!(
        !super::super::super::vram::srv_tracking_enabled(),
        "isolated prereq child must start with srv_tracking_enabled() == false"
    );
    assert!(!active(), "view-at release must be a no-op without srv_tracking_enabled()");
    assert!(!sampler_enabled());
    assert_eq!(sweep_now(), 0);
    assert!(status_line(None).is_none());
    // Even with UCL_ACTIVITY=1, switch-off leaves `memory_report`'s view-at sub-figure None.
    assert!(live_bytes_for(0).is_none());
}

#[test]
fn descriptor_counting_write_overwrite_clear_copy_self_copy_and_heap_release() {
    let mut reg = ViewAtRegistry::default();
    let t0 = Instant::now();
    let idle = Duration::from_secs(5);
    let k1 = sample_key(0x1000_0000, 1);
    let k2 = sample_key(0x2000_0000, 2);

    assert_eq!(
        reg.finish_miss(k1, 1, 0x101, BackingKind::Committed, 128 << 10, PinFlags::NONE, t0, idle, true),
        FinishMiss::Inserted(0x101)
    );
    assert_eq!(
        reg.finish_miss(k2, 2, 0x202, BackingKind::SmallTex, 16 << 10, PinFlags::NONE, t0, idle, true),
        FinishMiss::Inserted(0x202)
    );
    reg.release_in_flight(0x101);
    reg.release_in_flight(0x202);
    assert_eq!(reg.live_bytes_for(0), (128 + 16) << 10);
    assert_eq!(reg.live_bytes_for(1), 128 << 10);
    assert_eq!(reg.live_bytes_for(2), 16 << 10);
    assert_eq!(reg.live_bytes_for(3), 0);
    reg.assert_invariants();

    // Write r1 into slot 0 (+1).
    reg.adjust_descs(&[(0x101, 1)]);
    assert_eq!(reg.by_key[&k1].live_descs, 1);
    reg.assert_invariants();

    // Copy duplicate r1 -> slot 1 (+1).
    reg.adjust_descs(&[(0x101, 1)]);
    assert_eq!(reg.by_key[&k1].live_descs, 2);

    // Self-copy produces zero net delta (must not drop live_descs).
    reg.adjust_descs(&[(0x101, 0)]);
    assert_eq!(reg.by_key[&k1].live_descs, 2);

    // Overwrite slot 1 with r2 (-1 for r1, +1 for r2).
    reg.adjust_descs(&[(0x101, -1), (0x202, 1)]);
    assert_eq!(reg.by_key[&k1].live_descs, 1);
    assert_eq!(reg.by_key[&k2].live_descs, 1);

    // Copy overwrite slot 0 (was r1) with r2 (-1 for r1, +1 for r2).
    reg.adjust_descs(&[(0x101, -1), (0x202, 1)]);
    assert_eq!(reg.by_key[&k1].live_descs, 0);
    assert_eq!(reg.by_key[&k2].live_descs, 2);
    reg.assert_invariants();

    // Clear slot (r2: -1), then heap release drops remaining slot of r2 (-1).
    reg.adjust_descs(&[(0x202, -1)]);
    assert_eq!(reg.by_key[&k2].live_descs, 1);
    reg.adjust_descs(&[(0x202, -1)]);
    assert_eq!(reg.by_key[&k2].live_descs, 0);
    reg.assert_invariants();
}

#[test]
fn every_pinned_rule_blocks_release_individually() {
    let t0 = Instant::now();
    let idle = Duration::from_secs(5);
    let later = t0 + Duration::from_secs(10);

    let rules = [
        ("UAV", PinFlags::UAV, true, false, false),
        ("NO_CONSOLE_SLOT", PinFlags::NO_CONSOLE_SLOT, false, true, false),
        ("NON_SHARED_SLOT", PinFlags::NON_SHARED_SLOT, false, true, false),
        ("COPY_NON_SHARED", PinFlags::COPY_NON_SHARED, false, true, false),
        ("NO_TSHARP", PinFlags::NO_TSHARP, false, true, false),
        ("DEPTH_TWIN", PinFlags::DEPTH_TWIN, false, false, true),
        ("RAW_OVERWRITE", PinFlags::RAW_OVERWRITE, false, true, false),
    ];

    for (i, &(name, flag, exp_uav, exp_non_shared, exp_twin)) in rules.iter().enumerate() {
        let mut reg = ViewAtRegistry::default();
        let key = sample_key(0x3000_0000 + (i as u64) * 0x10000, i as u8);
        let res = 0x3000 + i;
        assert_eq!(
            reg.finish_miss(key, 1, res, BackingKind::Committed, 64 << 10, PinFlags::NONE, t0, idle, true),
            FinishMiss::Inserted(res)
        );
        reg.release_in_flight(res);
        assert!(
            ViewAtRegistry::releasable(&reg.by_key[&key], later, idle),
            "{name}: baseline unpinned entry must be releasable"
        );
        reg.pin(res, flag);
        reg.assert_invariants();
        let entry = &reg.by_key[&key];
        assert!(entry.pinned.contains(flag), "{name}: flag must be recorded");
        assert_eq!(entry.pinned.is_uav(), exp_uav, "{name}: uav bucket");
        assert_eq!(entry.pinned.is_non_shared(), exp_non_shared, "{name}: non-shared bucket");
        assert_eq!(entry.pinned.is_twin(), exp_twin, "{name}: twin bucket");
        assert!(
            !ViewAtRegistry::releasable(entry, later, idle),
            "{name}: pinned entry must never be releasable"
        );
        assert!(
            reg.take_releasable(later, idle, SWEEP_BATCH_LIMIT).is_empty(),
            "{name}: sweep must skip pinned entry"
        );
    }
}

#[test]
fn releasable_boundaries_idle_in_flight_live_descs_and_pinned() {
    let t0 = Instant::now();
    let idle = Duration::from_secs(5);
    let base = ViewAtEntry {
        seq: 1,
        device: 1,
        res: 0x4001,
        backing_res: 0,
        backing: BackingKind::Committed,
        bytes: 64 << 10,
        created_at: t0,
        last_hit: t0,
        last_hit_frame: 0,
        live_descs: 0,
        named_descs: 0,
        in_flight: 0,
        pinned: PinFlags::NONE,
        seen_hit_after_first_idle: false,
        in_idle_queue: false,
    };

    // Idle boundary: 4999 ms is NOT releasable, 5000 ms IS releasable.
    assert!(!ViewAtRegistry::releasable(&base, t0 + Duration::from_millis(4999), idle));
    assert!(ViewAtRegistry::releasable(&base, t0 + Duration::from_millis(5000), idle));
    assert!(ViewAtRegistry::releasable(&base, t0 + Duration::from_millis(9000), idle));

    // Active tracked descriptor blocks release.
    assert!(!ViewAtRegistry::releasable(&ViewAtEntry { live_descs: 1, ..base.clone() }, t0 + Duration::from_secs(60), idle));

    // Active shared console-heap name (`console_heap::NAMES`) blocks release even when live_descs == 0.
    assert!(!ViewAtRegistry::releasable(&ViewAtEntry { named_descs: 1, ..base.clone() }, t0 + Duration::from_secs(60), idle));

    // In-flight lease blocks release even when live_descs == 0 and idle window elapsed.
    assert!(!ViewAtRegistry::releasable(&ViewAtEntry { in_flight: 1, ..base.clone() }, t0 + Duration::from_secs(60), idle));

    // Pinned flag blocks release.
    assert!(!ViewAtRegistry::releasable(&ViewAtEntry { pinned: PinFlags::UAV, ..base.clone() }, t0 + Duration::from_secs(60), idle));

    // Null resource is never releasable.
    assert!(!ViewAtRegistry::releasable(&ViewAtEntry { res: 0, ..base }, t0 + Duration::from_secs(60), idle));
}

#[test]
fn sweep_removes_key_next_miss_counts_made_again_and_tracks_hit_after_idle() {
    let mut reg = ViewAtRegistry::default();
    let t0 = Instant::now();
    let idle = Duration::from_secs(5);
    let key = sample_key(0x5000_0000, 7);

    assert_eq!(
        reg.finish_miss(key, 1, 0x501, BackingKind::Committed, 2 << 20, PinFlags::NONE, t0, idle, true),
        FinishMiss::Inserted(0x501)
    );
    reg.release_in_flight(0x501);
    reg.assert_invariants();

    // Hit at +2 s (< idle): neither counter bumps.
    assert_eq!(reg.lookup_hit(&key, t0 + Duration::from_secs(2), idle, true, PinFlags::NONE), LookupHit::Hit(0x501));
    reg.release_in_flight(0x501);
    assert_eq!((reg.hit_after_first_idle, reg.hit_after_idle_gap), (0, 0));

    // Hit at +6 s (>= 5 s since created_at, only 4 s since last_hit): first_idle=1, gap=0.
    assert_eq!(reg.lookup_hit(&key, t0 + Duration::from_secs(6), idle, true, PinFlags::NONE), LookupHit::Hit(0x501));
    reg.release_in_flight(0x501);
    assert_eq!((reg.hit_after_first_idle, reg.hit_after_idle_gap), (1, 0));

    // Hit at +12 s (6 s since last_hit): first_idle stays 1 (once per resource), gap=1.
    assert_eq!(reg.lookup_hit(&key, t0 + Duration::from_secs(12), idle, true, PinFlags::NONE), LookupHit::Hit(0x501));
    reg.release_in_flight(0x501);
    assert_eq!((reg.hit_after_first_idle, reg.hit_after_idle_gap), (1, 1));

    // Hit at +20 s (8 s since last_hit): first_idle stays 1, gap=2.
    assert_eq!(reg.lookup_hit(&key, t0 + Duration::from_secs(20), idle, true, PinFlags::NONE), LookupHit::Hit(0x501));
    reg.release_in_flight(0x501);
    assert_eq!((reg.hit_after_first_idle, reg.hit_after_idle_gap), (1, 2));
    reg.assert_invariants();

    // Sweep at +24 s (< 5 s since +20 s): still too fresh.
    assert!(reg.take_releasable(t0 + Duration::from_secs(24), idle, SWEEP_BATCH_LIMIT).is_empty());

    // Sweep at +25 s: releases 0x501 and removes key from MADE.
    let swept = reg.take_releasable(t0 + Duration::from_secs(25), idle, SWEEP_BATCH_LIMIT);
    assert_eq!(swept.iter().map(|s| s.res).collect::<Vec<_>>(), vec![0x501]);
    assert!(reg.by_key.is_empty());
    assert!(reg.by_res.is_empty());
    assert_eq!(reg.released_count, 1);
    assert_eq!(reg.released_committed_bytes, 2 << 20);
    assert_eq!(reg.released_total_bytes(), 2 << 20);
    reg.assert_invariants();

    // Next lookup on the same key is a Miss; finish_miss inserts new resource and counts made_again.
    assert!(matches!(
        reg.lookup_hit(&key, t0 + Duration::from_secs(30), idle, true, PinFlags::NONE),
        LookupHit::Miss { .. }
    ));
    assert_eq!(
        reg.finish_miss(key, 1, 0x502, BackingKind::Committed, 2 << 20, PinFlags::NONE, t0 + Duration::from_secs(30), idle, true),
        FinishMiss::Inserted(0x502)
    );
    assert_eq!(reg.made_again_after_release, 1);
    assert_eq!(reg.by_key.len(), 1);
    assert_eq!(reg.by_res.get(&0x502), Some(&key));
    reg.assert_invariants();
}

#[test]
fn double_miss_race_keeps_winner_and_returns_duplicate_for_release() {
    let mut reg = ViewAtRegistry::default();
    let t0 = Instant::now();
    let idle = Duration::from_secs(5);
    let key = sample_key(0x6000_0000, 9);

    // Both threads observe a miss before either finishes creating.
    assert!(matches!(reg.lookup_hit(&key, t0, idle, true, PinFlags::NONE), LookupHit::Miss { .. }));
    assert!(matches!(reg.lookup_hit(&key, t0, idle, true, PinFlags::NONE), LookupHit::Miss { .. }));

    // Thread 1 wins insert with res 0x601.
    assert_eq!(
        reg.finish_miss(key, 1, 0x601, BackingKind::SmallTex, 32 << 10, PinFlags::NONE, t0, idle, true),
        FinishMiss::Inserted(0x601)
    );
    assert_eq!(reg.by_key[&key].in_flight, 1);

    // Thread 2 finishes creating duplicate res 0x602 (with a concurrent UAV pin) ->
    // returns winner 0x601 + duplicate 0x602 to drop, and merges UAV pin onto winner.
    assert_eq!(
        reg.finish_miss(key, 1, 0x602, BackingKind::SmallTex, 32 << 10, PinFlags::UAV, t0, idle, false),
        FinishMiss::Duplicate { winner: 0x601, duplicate: 0x602 }
    );
    assert_eq!(reg.by_key.len(), 1);
    assert_eq!(reg.by_key[&key].res, 0x601);
    assert_eq!(reg.by_key[&key].in_flight, 1);
    assert!(reg.by_key[&key].pinned.contains(PinFlags::UAV));
    assert_eq!(reg.by_res.get(&0x601), Some(&key));
    assert!(!reg.by_res.contains_key(&0x602));

    // A third thread whose creation failed (0) after winner won still returns winner without clobbering.
    assert_eq!(
        reg.finish_miss(key, 1, 0, BackingKind::Committed, 0, PinFlags::NONE, t0, idle, true),
        FinishMiss::Inserted(0x601)
    );
    assert_eq!(reg.by_key[&key].in_flight, 2);
    assert!(reg.failed.is_empty());
    reg.assert_invariants();

    // Switch-off untracked path also resolves double-miss races without touching idle_queue.
    let mut off_reg = ViewAtRegistry::default();
    let k_off = sample_key(0x6100_0000, 3);
    assert!(matches!(off_reg.lookup_hit_untracked(&k_off), LookupHit::Miss { .. }));
    assert_eq!(off_reg.finish_miss_untracked(k_off, 1, 0x611), FinishMiss::Inserted(0x611));
    assert_eq!(
        off_reg.finish_miss_untracked(k_off, 1, 0x612),
        FinishMiss::Duplicate { winner: 0x611, duplicate: 0x612 }
    );
    assert_eq!(off_reg.lookup_hit_untracked(&k_off), LookupHit::Hit(0x611));
    assert!(off_reg.idle_queue.is_empty());
}

#[test]
fn idle_queue_sweep_batch_cap_carries_over_oldest_first() {
    let mut reg = ViewAtRegistry::default();
    let t0 = Instant::now();
    let idle = Duration::from_secs(5);

    // 300 eligible entries with staggered timestamps (oldest first: i = 0..300).
    for i in 0..300usize {
        let key = sample_key(0x8000_0000 + (i as u64) * 0x1000, (i & 0xFF) as u8);
        let res = 0x8000 + i;
        assert_eq!(
            reg.finish_miss(
                key,
                1,
                res,
                BackingKind::Committed,
                64 << 10,
                PinFlags::NONE,
                t0 + Duration::from_millis(i as u64),
                idle,
                false,
            ),
            FinishMiss::Inserted(res)
        );
    }
    // 20 referenced and 20 pinned entries that must never enter idle_queue or sweep.
    for i in 0..20usize {
        let k_ref = sample_key(0x8100_0000 + (i as u64) * 0x1000, i as u8);
        let r_ref = 0x81000 + i;
        reg.finish_miss(k_ref, 1, r_ref, BackingKind::Committed, 64 << 10, PinFlags::NONE, t0, idle, false);
        reg.adjust_descs(&[(r_ref, 1)]);

        let k_pin = sample_key(0x8200_0000 + (i as u64) * 0x1000, i as u8);
        let r_pin = 0x82000 + i;
        reg.finish_miss(k_pin, 1, r_pin, BackingKind::Committed, 64 << 10, PinFlags::UAV, t0, idle, false);
    }
    reg.assert_invariants();
    assert_eq!(reg.idle_queue.len(), 300);

    let sweep_t = t0 + Duration::from_secs(60);
    let b1 = reg.take_releasable(sweep_t, idle, SWEEP_BATCH_LIMIT);
    assert_eq!(b1.len(), SWEEP_BATCH_LIMIT);
    assert_eq!(
        b1.iter().map(|s| s.res).collect::<Vec<_>>(),
        (0x8000..(0x8000 + SWEEP_BATCH_LIMIT)).collect::<Vec<_>>()
    );
    reg.assert_invariants();

    let b2 = reg.take_releasable(sweep_t, idle, SWEEP_BATCH_LIMIT);
    assert_eq!(b2.len(), SWEEP_BATCH_LIMIT);
    assert_eq!(
        b2.iter().map(|s| s.res).collect::<Vec<_>>(),
        ((0x8000 + SWEEP_BATCH_LIMIT)..(0x8000 + 2 * SWEEP_BATCH_LIMIT)).collect::<Vec<_>>()
    );
    reg.assert_invariants();

    let b3 = reg.take_releasable(sweep_t, idle, SWEEP_BATCH_LIMIT);
    assert_eq!(b3.len(), 300 - 2 * SWEEP_BATCH_LIMIT);
    assert_eq!(
        b3.iter().map(|s| s.res).collect::<Vec<_>>(),
        ((0x8000 + 2 * SWEEP_BATCH_LIMIT)..(0x8000 + 300)).collect::<Vec<_>>()
    );
    reg.assert_invariants();

    assert!(reg.take_releasable(sweep_t, idle, SWEEP_BATCH_LIMIT).is_empty());
    assert_eq!(reg.by_key.len(), 40);
    assert!(reg.idle_queue.is_empty());
    reg.assert_invariants();
}

#[test]
fn released_keys_history_is_bounded_and_handles_rerelease() {
    let mut reg = ViewAtRegistry::with_released_key_cap(4);
    let t0 = Instant::now();
    let idle = Duration::from_secs(5);
    let sweep_t = t0 + Duration::from_secs(60);

    let keys: Vec<ViewAtKey> = (0..6u8)
        .map(|i| sample_key(0x9000_0000 + (i as u64) * 0x10000, i))
        .collect();

    // Release K0, K1, K2, K3 -> fills cap 4.
    for (i, &k) in keys[0..4].iter().enumerate() {
        reg.finish_miss(k, 1, 0x9000 + i, BackingKind::Committed, 64 << 10, PinFlags::NONE, t0, idle, false);
    }
    assert_eq!(reg.take_releasable(sweep_t, idle, SWEEP_BATCH_LIMIT).len(), 4);
    assert_eq!(reg.released_keys.len(), 4);
    reg.assert_invariants();

    // Recreate K0 -> made_again = 1, then release K0 again (fresh generation).
    reg.finish_miss(keys[0], 1, 0x9100, BackingKind::Committed, 64 << 10, PinFlags::NONE, t0, idle, false);
    assert_eq!(reg.made_again_after_release, 1);
    assert_eq!(
        reg.take_releasable(sweep_t, idle, SWEEP_BATCH_LIMIT).iter().map(|s| s.res).collect::<Vec<_>>(),
        vec![0x9100]
    );

    // Release K4 -> exceeds cap 4; must evict oldest (K1), NOT re-released K0!
    reg.finish_miss(keys[4], 1, 0x9104, BackingKind::Committed, 64 << 10, PinFlags::NONE, t0, idle, false);
    assert_eq!(
        reg.take_releasable(sweep_t, idle, SWEEP_BATCH_LIMIT).iter().map(|s| s.res).collect::<Vec<_>>(),
        vec![0x9104]
    );
    assert_eq!(reg.released_keys.len(), 4);
    assert!(!reg.released_keys.contains_key(&keys[1]), "oldest released key K1 must be evicted");
    assert!(reg.released_keys.contains_key(&keys[0]), "re-released K0 must stay in bounded history");
    reg.assert_invariants();

    // Recreating K0 increments made_again to 2; recreating evicted K1 does not.
    reg.finish_miss(keys[0], 1, 0x9200, BackingKind::Committed, 64 << 10, PinFlags::NONE, t0, idle, false);
    assert_eq!(reg.made_again_after_release, 2);
    reg.finish_miss(keys[1], 1, 0x9201, BackingKind::Committed, 64 << 10, PinFlags::NONE, t0, idle, false);
    assert_eq!(reg.made_again_after_release, 2);
    reg.assert_invariants();
}

#[test]
fn pages_bytes_updates_via_direct_and_materialized_backing_handle() {
    let mut reg = ViewAtRegistry::default();
    let t0 = Instant::now();
    let idle = Duration::from_secs(5);
    let k_dir = sample_key(0xA000_0000, 1);
    let k_def = sample_key(0xA010_0000, 2);

    // Direct Pages entry starts at 0 mapped bytes, updates on map/unmap, tracks mapped_pages_targets.
    reg.finish_miss(k_dir, 1, 0xA001, BackingKind::Pages, 0, PinFlags::NONE, t0, idle, false);
    assert_eq!(reg.stats.pages_bytes, 0);
    assert!(reg.mapped_pages_targets.is_empty());
    reg.note_pages_bytes(0xA001, 256 << 10);
    assert_eq!(reg.stats.pages_bytes, 256 << 10);
    assert_eq!(reg.live_bytes_for(1), 256 << 10);
    assert_eq!(reg.mapped_pages_targets.get(&0xA001), Some(&0xA001));
    reg.note_pages_bytes(0xA001, 64 << 10);
    assert_eq!(reg.stats.pages_bytes, 64 << 10);
    reg.assert_invariants();

    // Deferred placeholder materializes to a separate reserved `backing_res` with 0 mapped bytes,
    // then `note_pages_bytes(backing_res, ...)` updates the placeholder entry via `by_backing_res`.
    reg.finish_miss(k_def, 1, 0xA002, BackingKind::Pages, 0, PinFlags::NONE, t0, idle, false);
    reg.note_materialized(0xA002, 0xB002, false, 0);
    assert_eq!(reg.stats.pages_bytes, 64 << 10);
    assert!(!reg.mapped_pages_targets.contains_key(&0xA002));
    reg.note_pages_bytes(0xB002, 512 << 10);
    assert_eq!(reg.stats.pages_bytes, (64 + 512) << 10);
    assert_eq!(reg.by_key[&k_def].bytes, 512 << 10);
    assert_eq!(reg.mapped_pages_targets.get(&0xA002), Some(&0xB002));
    reg.assert_invariants();

    let swept = reg.take_releasable(t0 + Duration::from_secs(60), idle, SWEEP_BATCH_LIMIT);
    assert_eq!(swept.len(), 2);
    assert_eq!(swept.iter().map(|s| s.bytes).sum::<u64>(), (64 + 512) << 10);
    assert!(reg.by_backing_res.is_empty());
    assert!(reg.mapped_pages_targets.is_empty());
    // Caller records exact exclusive vs unique mapped pages queried from vram::PAGES.
    reg.record_swept_pages(64 << 10, (64 + 512) << 10);
    assert_eq!(reg.released_pages_excl_bytes, 64 << 10);
    assert_eq!(reg.released_pages_mapped_bytes, (64 + 512) << 10);
    assert_eq!(reg.released_total_bytes(), 64 << 10);
    reg.assert_invariants();
}

#[test]
fn status_line_format_and_deltas() {
    const MB: u64 = 1 << 20;
    const KB: u64 = 1 << 10;
    let mut reg = ViewAtRegistry::default();
    let t0 = Instant::now();
    let idle = Duration::from_secs(5);

    let k_comm = sample_key(0x7000_0000, 1);
    let k_small = sample_key(0x7010_0000, 2);
    let k_pages = sample_key(0x7020_0000, 3);
    let k_uav = sample_key(0x7030_0000, 4);
    let k_ns = sample_key(0x7040_0000, 5);
    let k_twin = sample_key(0x7050_0000, 6);
    let k_gone = sample_key(0x7060_0000, 7);

    reg.finish_miss(k_comm, 1, 0x701, BackingKind::Committed, 10 * MB, PinFlags::NONE, t0, idle, false);
    reg.finish_miss(k_small, 1, 0x702, BackingKind::SmallTex, 4 * MB, PinFlags::NONE, t0, idle, false);
    reg.finish_miss(k_pages, 1, 0x703, BackingKind::Pages, 8 * MB, PinFlags::NONE, t0, idle, false);
    reg.finish_miss(k_uav, 1, 0x704, BackingKind::Committed, 2 * MB, PinFlags::UAV, t0, idle, false);
    reg.finish_miss(k_ns, 1, 0x705, BackingKind::Committed, 3 * MB, PinFlags::NON_SHARED_SLOT, t0, idle, false);
    reg.finish_miss(k_twin, 1, 0x706, BackingKind::Pages, 5 * MB, PinFlags::DEPTH_TWIN, t0, idle, false);
    reg.finish_miss(k_gone, 1, 0x707, BackingKind::Committed, 6 * MB, PinFlags::NONE, t0, idle, false);

    // Keep k_comm and k_pages referenced by live descriptors; k_small has live_descs == 0.
    reg.adjust_descs(&[(0x701, 1), (0x703, 2)]);
    // Hit k_comm after idle to exercise hit>idle counters.
    assert_eq!(reg.lookup_hit(&k_comm, t0 + Duration::from_secs(6), idle, false, PinFlags::NONE), LookupHit::Hit(0x701));
    // Keep k_small fresh so only k_gone sweeps at t0 + 6 s.
    assert_eq!(reg.lookup_hit(&k_small, t0 + Duration::from_secs(4), idle, false, PinFlags::NONE), LookupHit::Hit(0x702));
    let swept = reg.take_releasable(t0 + Duration::from_secs(6), idle, SWEEP_BATCH_LIMIT);
    assert_eq!(swept.iter().map(|s| s.res).collect::<Vec<_>>(), vec![0x707]);
    // Recreate k_gone to bump made_again_after_release = 1 (with 1 live desc).
    reg.finish_miss(k_gone, 1, 0x708, BackingKind::Committed, 6 * MB, PinFlags::NONE, t0 + Duration::from_secs(7), idle, false);
    reg.adjust_descs(&[(0x708, 1)]);
    reg.assert_invariants();

    // Live pages breakdown: 9 MB exclusive / 11 MB unique mapped (2 MB shared deduplicated).
    // Total live deduplicated = committed 21 + small-tex units 4 + pages unique 11 = 36 MB.
    let pages_live = PagesBreakdown {
        exclusive_bytes: 9 * MB,
        unique_mapped_bytes: 11 * MB,
    };
    let zero_coherent = super::super::super::title_textures::CoherentDownloadStats::default();
    let line1 = reg.format_status_line(
        Some(Segment { usage: 7965 * MB, budget: 5226 * MB }),
        HostMemSample {
            host_avail: Some(4096 * MB),
            proc_commit: Some(9216 * MB),
            sys_commit: Some(18432 * MB),
            sys_commit_limit: Some(24576 * MB),
        },
        pages_live,
        zero_coherent,
    );
    assert_eq!(
        line1,
        "view-at: resources 7 / 36 MB (committed 21, small-tex units 4, pages 9/11 MB excl/mapped), no descriptor 1 / 4 MB, pinned 3 (uav 1, non-shared 1, twin 1), released 1 (+1) / 6 MB (+6) [committed 6, small-tex units 0, pages idle/mapped 0/0 MB], made again after release 1 (+1), hit>idle 1 (+1) gap 1 (+1), skipped: still named 0 / 0 MB (sweep 0 (+0)), unshadowed with writers 0 (+0) (0 B), coherent downloads 0 (+0) / 0 MB (+0); local 7965 MB, os budget 5226 MB, over 2995 MB, host avail 4096 MB, proc commit 9216 MB, sys commit 18432/24576 MB",
    );

    // D3 sub-MB delta consistency: two 700 KiB small-tex releases across consecutive ticks:
    // tick 2: 6 MB + 700 KiB = 6 MB (+0), tick 3: 6 MB + 1400 KiB = 7 MB (+1) (delta of rounded totals!).
    let k_sub1 = sample_key(0x7070_0000, 8);
    let k_sub2 = sample_key(0x7080_0000, 9);
    reg.finish_miss(k_sub1, 1, 0x709, BackingKind::SmallTex, 700 * KB, PinFlags::NONE, t0, idle, false);
    assert_eq!(reg.take_releasable(t0 + Duration::from_secs(6), idle, SWEEP_BATCH_LIMIT).len(), 1);
    // Also exercise non-zero still-named, sweep-skipped, unshadowed-with-writers, and coherent downloads.
    reg.adjust_named_descs(&[(0x702, 1)], t0 + Duration::from_secs(6));
    let _ = reg.commit_releasable(
        t0 + Duration::from_secs(6),
        idle,
        &[],
        &[(0x701, reg.by_key[&k_comm].seq)],
    );
    let coherent1 = super::super::super::title_textures::CoherentDownloadStats {
        unshadowed_with_writers_count: 3,
        unshadowed_with_writers_bytes: 98_304,
        coherent_download_writes_count: 2,
        coherent_download_writes_bytes: 700 * KB,
    };
    let line2 = reg.format_status_line(
        Some(Segment { usage: 5000 * MB, budget: 5500 * MB }),
        HostMemSample {
            host_avail: Some(8192 * MB),
            proc_commit: Some(4096 * MB),
            sys_commit: Some(10240 * MB),
            sys_commit_limit: Some(24576 * MB),
        },
        pages_live,
        coherent1,
    );
    assert!(
        line2.contains("released 2 (+1) / 6 MB (+0) [committed 6, small-tex units 0, pages idle/mapped 0/0 MB]"),
        "sub-MB tick 1 mismatch: {line2}"
    );
    assert!(
        line2.contains("no descriptor 0 / 0 MB")
            && line2.contains("skipped: still named 1 / 4 MB (sweep 1 (+1)), unshadowed with writers 3 (+3) (98304 B), coherent downloads 2 (+2) / 0 MB (+0)"),
        "S1/S2 telemetry tick 1 mismatch: {line2}"
    );
    reg.finish_miss(k_sub2, 1, 0x70A, BackingKind::SmallTex, 700 * KB, PinFlags::NONE, t0, idle, false);
    assert_eq!(reg.take_releasable(t0 + Duration::from_secs(6), idle, SWEEP_BATCH_LIMIT).len(), 1);
    let coherent2 = super::super::super::title_textures::CoherentDownloadStats {
        unshadowed_with_writers_count: 5,
        unshadowed_with_writers_bytes: 163_840,
        coherent_download_writes_count: 3,
        coherent_download_writes_bytes: 1400 * KB,
    };
    let line3 = reg.format_status_line(
        Some(Segment { usage: 5000 * MB, budget: 5500 * MB }),
        HostMemSample {
            host_avail: Some(8192 * MB),
            proc_commit: Some(4096 * MB),
            sys_commit: Some(10240 * MB),
            sys_commit_limit: Some(24576 * MB),
        },
        pages_live,
        coherent2,
    );
    assert!(
        line3.contains("released 3 (+1) / 7 MB (+1) [committed 6, small-tex units 1, pages idle/mapped 0/0 MB]"),
        "sub-MB tick 2 must report +1 matching 7 - 6 MB: {line3}"
    );
    assert!(
        line3.contains("skipped: still named 1 / 4 MB (sweep 1 (+0)), unshadowed with writers 5 (+2) (163840 B), coherent downloads 3 (+1) / 1 MB (+1)"),
        "S1/S2 telemetry tick 2 mismatch: {line3}"
    );
}

#[test]
fn buffer_overwrite_keeps_entry_non_idle_while_names_holds_it_and_refreshes_idle_on_release() {
    let mut reg = ViewAtRegistry::default();
    let t0 = Instant::now();
    let idle = Duration::from_secs(5);
    let key = sample_key(0x7500_0000, 11);
    let res = 0x7501usize;

    assert_eq!(
        reg.finish_miss(key, 1, res, BackingKind::Committed, 4 << 20, PinFlags::NONE, t0, idle, true),
        FinishMiss::Inserted(res)
    );
    // Published to two shared-heap slots (both tracked in TRACKED_SRVS and named in console_heap::NAMES).
    reg.adjust_named_descs(&[(res, 2)], t0);
    reg.adjust_descs(&[(res, 2)]);
    reg.release_in_flight(res);
    reg.assert_invariants();
    assert_eq!(reg.stats.no_desc_count, 0);
    assert_eq!(reg.stats.still_named_count, 0);

    // Overwriting both console slots with Buffer SRV/UAV/CBV clears TRACKED_SRVS (`live_descs -> 0`)
    // while `console_heap::NAMES` still holds both shared descriptors (`named_descs == 2`).
    reg.adjust_descs(&[(res, -2)]);
    reg.assert_invariants();
    assert_eq!(reg.by_key[&key].live_descs, 0);
    assert_eq!(reg.by_key[&key].named_descs, 2);
    assert_eq!(reg.stats.no_desc_count, 0, "still-named entry must not count as no_desc");
    assert_eq!(reg.stats.still_named_count, 1);
    assert_eq!(reg.stats.still_named_bytes, 4 << 20);
    assert!(reg.idle_queue.is_empty(), "still-named entry must not enter idle_queue");
    assert!(
        !ViewAtRegistry::releasable(&reg.by_key[&key], t0 + Duration::from_secs(60), idle),
        "still-named entry must never be releasable"
    );
    assert!(reg.take_releasable(t0 + Duration::from_secs(60), idle, SWEEP_BATCH_LIMIT).is_empty());

    // Overwriting one shared slot drops named_descs 2 -> 1: still not idle.
    reg.adjust_named_descs(&[(res, -1)], t0 + Duration::from_secs(10));
    reg.assert_invariants();
    assert_eq!(reg.by_key[&key].named_descs, 1);
    assert_eq!(reg.stats.still_named_count, 1);
    assert!(reg.take_releasable(t0 + Duration::from_secs(60), idle, SWEEP_BATCH_LIMIT).is_empty());

    // Clearing the final shared slot at t0 + 20 s drops named_descs -> 0 and refreshes last_hit,
    // granting a full idle window AFTER NAMES stops naming the resource.
    reg.adjust_named_descs(&[(res, -1)], t0 + Duration::from_secs(20));
    reg.assert_invariants();
    assert_eq!(reg.by_key[&key].named_descs, 0);
    assert_eq!(reg.by_key[&key].last_hit, t0 + Duration::from_secs(20));
    assert_eq!(reg.stats.still_named_count, 0);
    assert_eq!(reg.stats.no_desc_count, 1);
    assert_eq!(reg.idle_queue.len(), 1);
    assert!(
        reg.take_releasable(t0 + Duration::from_secs(24), idle, SWEEP_BATCH_LIMIT).is_empty(),
        "must wait full idle window after final NAMES slot clears"
    );
    let swept = reg.take_releasable(t0 + Duration::from_secs(25), idle, SWEEP_BATCH_LIMIT);
    assert_eq!(swept.iter().map(|s| s.res).collect::<Vec<_>>(), vec![res]);
    reg.assert_invariants();
}

#[test]
fn sweep_defense_in_depth_skips_still_named_entries_and_counts_them() {
    struct Cleanup(Vec<usize>);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            for &r in &self.0 {
                test_remove_synthetic(r);
            }
            super::super::super::vram::set_srv_tracking_for_test(false);
        }
    }

    let _vram_lock = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _va_guard = TestViewAtGuard::enable(5000, false);
    super::super::super::vram::set_srv_tracking_for_test(true);

    let r_named = 0x7600_0001usize;
    let r_free = 0x7600_0002usize;
    let _cleanup = Cleanup(vec![r_named, r_free]);
    test_insert_synthetic(r_named, 0);
    test_insert_synthetic(r_free, 0);

    let before_skipped = test_sweep_skipped_still_named();
    let t1 = Instant::now() + Duration::from_secs(10);
    let mut released = Vec::new();
    let count = sweep_at_with_named_check(
        t1,
        Duration::from_secs(5),
        |r| r == r_named,
        |entries| released.extend(entries.iter().map(|e| e.res)),
    );
    assert!(released.contains(&r_free), "unnamed idle entry must sweep");
    assert!(!released.contains(&r_named), "entry still named in NAMES must be skipped");
    assert_eq!(count, released.len());
    assert!(test_entry_snapshot(r_named).is_some(), "skipped entry must stay in MADE");
    assert_eq!(
        test_sweep_skipped_still_named(),
        before_skipped + 1,
        "skipped still-named entry must increment sweep_skipped_still_named"
    );
    test_assert_registry_invariants();

    // Deferred entry's last_hit was refreshed to t1: too fresh at t1 + 4 s, sweeps at t1 + 6 s once unnamed.
    let mut released2 = Vec::new();
    sweep_at_with_named_check(
        t1 + Duration::from_secs(4),
        Duration::from_secs(5),
        |_| false,
        |entries| released2.extend(entries.iter().map(|e| e.res)),
    );
    assert!(!released2.contains(&r_named), "deferred entry must wait idle window after skip");

    let mut released3 = Vec::new();
    sweep_at_with_named_check(
        t1 + Duration::from_secs(6),
        Duration::from_secs(5),
        |_| false,
        |entries| released3.extend(entries.iter().map(|e| e.res)),
    );
    assert!(released3.contains(&r_named), "once unnamed and idle again, entry must sweep");
    assert!(test_entry_snapshot(r_named).is_none());
    test_assert_registry_invariants();
}

/// On-device Stage 1 integration test (isolated child process):
/// 1. `dev_create_srv_at_x` `in_flight` lease stays active all the way into `dev_create_srv_inner`
///    immediately before `vram::track_srv_with_lease` (on both miss and hit).
/// 2. Deferred materialization retains `TRACKED_SRVS` / `live_descs > 0` across
///    `flush_deferred_srv_rewrites` and `copy_console_slots`, AND lazy-level reserved textures
///    report exact mapped-page bytes (0 -> mip 0 -> 0 across `map_levels` / `unmap_levels`).
/// 3. Overwriting all slots -> non-idle check via `last_hit + 1 s` -> sweep with `UCL_VIEW_AT_NAME=1`
///    sets `"ucl view-at released"` and holds the resource in `late_release` until queue fence signals.
/// 4. Next miss on the same `(va, rdesc)` increments `made_again_after_release`.
/// 5. Production double-miss branch (`FinishMiss::Duplicate`): winner returned, duplicate released
///    through `late_release`.
/// 6. Every on-device pinned rule verified with exact `PinFlags` bits:
///    `NON_SHARED_SLOT`, `NO_CONSOLE_SLOT`, `COPY_NON_SHARED`, `RAW_OVERWRITE` (via copy from
///    raw-overwritten source), `DEPTH_TWIN` (creation & `Resolve::Twin`), `UAV` (both
///    `dev_create_uav_at_x` pre-create hook & direct `dev_create_uav_x`), and `NO_TSHARP`
///    (buffer SRV hitting the fail-closed fallthrough after `srv_tsharp_from_desc`).
#[test]
fn gpu_view_at_srv_lifecycle_in_flight_retention_pins_and_fence_gated_release() {
    const CHILD: &str = "UCL_TEST_VIEW_AT_RELEASE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::real::views::view_at_tests::gpu_view_at_srv_lifecycle_in_flight_retention_pins_and_fence_gated_release",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "512")
            .env("UCL_VRAM_DEFERRED_SMALL_MIN_KB", "64")
            .env("UCL_VIEW_AT_RELEASE", "1")
            .env("UCL_VIEW_AT_NAME", "1")
            .env("UCL_VIEW_AT_IDLE_MS", "5000")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env_remove("UCL_LATE_RELEASE")
            .env_remove("UCL_VRAM_PAGES_TIER1")
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&output.stdout);
        let err = String::from_utf8_lossy(&output.stderr);
        if output.status.code() == Some(0) {
            if let Some(reason) = out.lines().find_map(|l| l.strip_prefix("CHILD_SKIP: ")) {
                crate::gpu::recomp::runner::skip_test(reason);
                return;
            }
        }
        assert!(
            output.status.code() == Some(0) && out.contains("1 passed"),
            "child failed ({:?}):\nstdout:\n{out}\nstderr:\n{err}",
            output.status,
        );
        return;
    }

    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT,
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_UNKNOWN,
        DXGI_SAMPLE_DESC,
    };

    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
            crate::gpu::recomp::runner::child_skip("no D3D12 hardware GPU");
        };
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
        if dev
            .CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                &mut sm as *mut _ as *mut c_void,
                std::mem::size_of_val(&sm) as u32,
            )
            .is_err()
            || sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0
        {
            crate::gpu::recomp::runner::child_skip("GPU lacks SM 6.6 ResourceDescriptorHeap");
        }
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        if dev
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                &mut opts as *mut _ as *mut c_void,
                std::mem::size_of_val(&opts) as u32,
            )
            .is_err()
            || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_1.0
        {
            crate::gpu::recomp::runner::child_skip("GPU lacks D3D12 Tiled Resources Tier 1");
        }
        if !super::super::super::late_release::enabled() {
            crate::gpu::recomp::runner::child_skip("UCL_LATE_RELEASE=0 disables late_release");
        }

        assert!(crate::gpu::uma::get().is_some(), "UMA init failed in test subprocess");
        assert!(super::super::super::vram::srv_tracking_enabled(), "UCL_VRAM_DEFERRED_LAZY must enable SRV tracking");
        assert!(view_at::active(), "UCL_VIEW_AT_RELEASE must be active");

        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

        // Initialize the shared global shader-visible PC view heap and create all three test
        // heaps BEFORE adopting `dev`:
        // - `shared_heap`: registered with `shared = true` -> `shared_srv != 0`
        // - `stage_heap`: registered with `shared = false` -> `shared_srv == 0`
        // - `raw_pc_heap`: unregistered raw PC heap -> `console_heap::slot == None`
        assert!(
            super::super::super::console_heap::shared_heap(&dev),
            "shared global view heap must initialize"
        );
        let shared_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 64,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("shared mirror heap");
        let shared_key = shared_heap.as_raw() as usize;
        assert!(super::super::super::console_heap::register(
            shared_key,
            32,
            shared_heap.GetCPUDescriptorHandleForHeapStart().ptr as u64,
            0,
            inc,
            false,
            true,
            true,
        ));
        let shared_base = super::super::super::console_heap::start(shared_key).expect("shared heap start");
        let shared_cpu = |k: u64| shared_base + k * super::super::super::console_heap::SLOT as u64;
        assert_ne!(
            super::super::super::console_heap::slot(shared_cpu(0)).unwrap().shared_srv,
            0,
            "shared console heap must have shared_srv != 0"
        );

        let stage_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 16,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("staging heap");
        let stage_key = stage_heap.as_raw() as usize;
        assert!(super::super::super::console_heap::register(
            stage_key,
            8,
            stage_heap.GetCPUDescriptorHandleForHeapStart().ptr as u64,
            0,
            inc,
            false,
            false,
            false,
        ));
        let stage_base = super::super::super::console_heap::start(stage_key).expect("stage heap start");
        let stage_cpu = |k: u64| stage_base + k * super::super::super::console_heap::SLOT as u64;
        assert_eq!(
            super::super::super::console_heap::slot(stage_cpu(0)).unwrap().shared_srv,
            0,
            "staging console heap must have shared_srv == 0"
        );

        let raw_pc_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 4,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("raw pc heap");
        let raw_pc_cpu = raw_pc_heap.GetCPUDescriptorHandleForHeapStart().ptr as u64;
        assert!(
            super::super::super::console_heap::slot(raw_pc_cpu).is_none(),
            "raw PC heap must not be in console_heap"
        );

        adopt(dev.as_raw(), Kind::Device);
        view_at::test_reset_registry();

        // 0. Verify `sweep_at_with` enforces `SWEEP_BATCH_LIMIT` (kills `SWEEP_BATCH_LIMIT -> usize::MAX`).
        for i in 0..(SWEEP_BATCH_LIMIT + 5) {
            view_at::test_insert_synthetic(0x60000 + i, 0);
        }
        let batch_t = Instant::now() + Duration::from_secs(60);
        let mut batch1 = 0usize;
        assert_eq!(
            view_at::sweep_at_with(batch_t, Duration::from_secs(5), |entries| batch1 = entries.len()),
            SWEEP_BATCH_LIMIT,
            "sweep_at_with must cap releases at SWEEP_BATCH_LIMIT"
        );
        assert_eq!(batch1, SWEEP_BATCH_LIMIT);
        let mut batch2 = 0usize;
        assert_eq!(
            view_at::sweep_at_with(batch_t, Duration::from_secs(5), |entries| batch2 = entries.len()),
            5
        );
        assert_eq!(batch2, 5);
        assert_eq!(view_at::sweep_at_with(batch_t, Duration::from_secs(5), |_| {}), 0);
        view_at::test_reset_registry();

        // Create an adopted direct command queue and register it so `late_release` fences against it.
        let q_desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&q_desc).expect("CreateCommandQueue");
        super::super::super::present::track_queue(queue.as_raw() as usize);

        // Backing memory for placed textures in readable address space (16 MiB for large mipmapped test).
        let backing = vec![0u8; 16 * 1024 * 1024];
        let base_va = ((backing.as_ptr() as usize) + 0xFFFF) & !0xFFFF;

        let make_rdesc_mips = |width: u64, height: u32, mips: u16, fmt: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS| -> [u8; 0x38] {
            let d = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: width,
                Height: height,
                DepthOrArraySize: 1,
                MipLevels: mips,
                Format: fmt,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: flags,
            };
            std::mem::transmute(d)
        };
        let make_rdesc = |width: u64, height: u32, fmt: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS| -> [u8; 0x38] {
            make_rdesc_mips(width, height, 1, fmt, flags)
        };
        let make_buf_rdesc = |width: u64| -> [u8; 0x38] {
            let d = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
            };
            std::mem::transmute(d)
        };
        let make_srv_at_buf_mips = |va: u64, fmt: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, mips: u32| -> [u8; 0x40] {
            let mut buf = [0u8; 0x40];
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: fmt,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: mips,
                        PlaneSlice: 0,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            };
            std::ptr::copy_nonoverlapping(
                &srv as *const _ as *const u8,
                buf.as_mut_ptr(),
                std::mem::size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>(),
            );
            buf[0x28..0x30].copy_from_slice(&va.to_le_bytes());
            buf
        };
        let make_srv_at_buf = |va: u64, fmt: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT| -> [u8; 0x40] {
            make_srv_at_buf_mips(va, fmt, 1)
        };
        let null_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };

        let rdesc_a = make_rdesc(256, 256, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let srv_a = make_srv_at_buf(base_va as u64, DXGI_FORMAT_R8G8B8A8_UNORM);

        // 1. Miss + `in_flight` lease protection right before `track_srv_with_lease` inside `dev_create_srv_inner`.
        let captured_res = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let cap1 = captured_res.clone();
        view_at::set_test_between_hit_and_track(move |raw| {
            assert_ne!(raw, 0, "view-at resource must be created");
            cap1.store(raw, Ordering::SeqCst);
            let snap = view_at::test_entry_snapshot(raw).expect("entry in MADE");
            assert_eq!(snap.0, 0, "live_descs is still 0 right before track_srv");
            assert_eq!(snap.1, 1, "in_flight must still be 1 inside dev_create_srv_inner before track_srv");
            let last_hit = view_at::test_entry_last_hit(raw).unwrap();
            let swept = view_at::sweep_at(last_hit + Duration::from_secs(60), Duration::ZERO);
            assert_eq!(swept, 0, "sweep must NOT release entry while in_flight > 0");
        });
        dev_create_srv_at_x(dev.as_raw(), rdesc_a.as_ptr(), srv_a.as_ptr(), shared_cpu(0));
        let res_a = captured_res.load(Ordering::SeqCst);
        assert_ne!(res_a, 0);
        let snap_after_miss = view_at::test_entry_snapshot(res_a).expect("entry still live after miss");
        assert_eq!((snap_after_miss.0, snap_after_miss.1), (1, 0), "live_descs=1, in_flight=0 after dev_create_srv_at_x");

        // Cache hit + `in_flight` protection right before `track_srv_with_lease`.
        let hit_saw_lease = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hit_flag = hit_saw_lease.clone();
        view_at::set_test_between_hit_and_track(move |raw| {
            assert_eq!(raw, res_a);
            let snap = view_at::test_entry_snapshot(raw).expect("entry in MADE on hit");
            assert_eq!(snap.1, 1, "in_flight must be 1 on cache hit before track_srv");
            hit_flag.store(true, Ordering::SeqCst);
        });
        dev_create_srv_at_x(dev.as_raw(), rdesc_a.as_ptr(), srv_a.as_ptr(), shared_cpu(1));
        assert!(hit_saw_lease.load(Ordering::SeqCst));
        assert_eq!(view_at::test_entry_snapshot(res_a).unwrap().0, 2);

        // 2. Materialization retention: `res_a` (256 KiB >= 64 KiB `UCL_VRAM_DEFERRED_SMALL_MIN_KB`)
        //    must start deferred, retain `TRACKED_SRVS` / `live_descs == 2` across materialization +
        //    `flush_deferred_srv_rewrites`, and retain slot 2 across `copy_console_slots`.
        assert!(
            super::super::super::vram::is_deferred(res_a),
            "256 KiB view-at texture must start deferred under UCL_VRAM_DEFERRED_SMALL_MIN_KB=64"
        );
        assert_eq!(view_at::test_entry_snapshot(res_a).unwrap().4, 0, "unmaterialized deferred bytes start at 0");
        let _real = super::super::super::vram::materialize_deferred(
            res_a,
            false,
            super::super::super::vram::MaterializeWhy::View,
        )
        .expect("materialize deferred view-at texture");
        super::super::super::vram::flush_deferred_srv_rewrites();
        let slot0 = super::super::super::console_heap::slot(shared_cpu(0)).unwrap();
        assert!(
            super::super::super::vram::is_srv_tracked_for_test(&slot0),
            "materialized view-at SRV must remain in TRACKED_SRVS"
        );
        let snap_mat = view_at::test_entry_snapshot(res_a).unwrap();
        assert_eq!(snap_mat.0, 2, "live_descs must remain 2 after deferred materialization");
        assert!(snap_mat.4 > 0, "materialized committed view-at entry must report resident bytes > 0");
        // Copy slot 0 -> slot 2 via console_heap copy path (`copy_console_slots`).
        assert!(copy_console_slots(
            dev.as_raw(),
            1,
            shared_cpu(2),
            shared_cpu(0),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32,
        ));
        let slot2 = super::super::super::console_heap::slot(shared_cpu(2)).unwrap();
        assert!(
            super::super::super::vram::is_srv_tracked_for_test(&slot2),
            "copied view-at SRV must remain tracked after copy_console_slots"
        );
        assert_eq!(view_at::test_entry_snapshot(res_a).unwrap().0, 3);

        // 2b. Lazy-level reserved texture mapped-page & exclusive vs shared (`SAME_VA`) accounting:
        //     Two 1024x1024x4 textures at the exact same VA (`UNORM` + `UNORM_SRGB`) share pages via
        //     `Page.users == 2`:
        //     - Initially 0 B mapped before `map_levels`;
        //     - After mapping mip 0 on both, `pages_exclusive_and_unique_bytes` reports `(0, mip0)`
        //       for one alone and `(mip0, mip0)` (deduplicated) for both;
        //     - Sweeping the first alone records 0 exclusive pages released; after it drains, the
        //       second is exclusive (`users == 1`), `unmap_levels` drops to 0, re-mapping and
        //       sweeping it records `mip0` exclusive pages released.
        let va_big = (base_va + 0x40_0000) as u64;
        let rdesc_big1 = make_rdesc_mips(1024, 1024, 4, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let srv_big1 = make_srv_at_buf_mips(va_big, DXGI_FORMAT_R8G8B8A8_UNORM, 4);
        let cap_big1 = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let cb1 = cap_big1.clone();
        view_at::set_test_between_hit_and_track(move |raw| cb1.store(raw, Ordering::SeqCst));
        dev_create_srv_at_x(dev.as_raw(), rdesc_big1.as_ptr(), srv_big1.as_ptr(), shared_cpu(15));
        let res_big1 = cap_big1.load(Ordering::SeqCst);
        assert!(super::super::super::vram::is_deferred(res_big1));
        let real_big1 = super::super::super::vram::materialize_deferred(
            res_big1,
            false,
            super::super::super::vram::MaterializeWhy::View,
        )
        .expect("materialize large deferred texture 1");
        assert_eq!(
            super::super::super::vram::materialized_is_reserved(res_big1),
            Some(true),
            "1024x1024x4 deferred texture must materialize as lazy-level reserved"
        );
        let snap_lazy0 = view_at::test_entry_snapshot(res_big1).unwrap();
        assert_eq!(snap_lazy0.3, BackingKind::Pages);
        assert_eq!(snap_lazy0.4, 0, "lazy-level reserved texture must report 0 mapped bytes before map_levels");
        let mapped_lvls = super::super::super::vram::map_levels(&real_big1, Some(&[0]));
        assert!(!mapped_lvls.is_empty(), "map_levels must map mip 0");
        let bytes_mip0 = view_at::test_entry_snapshot(res_big1).unwrap().4;
        assert!(
            bytes_mip0 > 0 && bytes_mip0 <= (4 << 20),
            "mapping mip 0 must report only mip 0 mapped bytes (got {bytes_mip0})"
        );
        let target_big1 = real_big1.as_raw() as usize;
        assert_eq!(
            super::super::super::vram::pages_exclusive_and_unique_bytes(&[target_big1]),
            (bytes_mip0, bytes_mip0),
            "single user of mip 0 pages must be 100% exclusive"
        );

        // Second texture at the same VA shares mip 0 pages (`Page.users == 2`).
        let rdesc_big2 = make_rdesc_mips(1024, 1024, 4, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, D3D12_RESOURCE_FLAG_NONE);
        let srv_big2 = make_srv_at_buf_mips(va_big, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 4);
        let cap_big2 = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let cb2 = cap_big2.clone();
        view_at::set_test_between_hit_and_track(move |raw| cb2.store(raw, Ordering::SeqCst));
        dev_create_srv_at_x(dev.as_raw(), rdesc_big2.as_ptr(), srv_big2.as_ptr(), shared_cpu(16));
        let res_big2 = cap_big2.load(Ordering::SeqCst);
        let real_big2 = super::super::super::vram::materialize_deferred(
            res_big2,
            false,
            super::super::super::vram::MaterializeWhy::View,
        );
        let target_big2 = if let Some(ref r2) = real_big2 {
            let _ = super::super::super::vram::map_levels(r2, Some(&[0]));
            r2.as_raw() as usize
        } else {
            let ptr2 = res_big2 as *mut c_void;
            if let Some(r2) = ID3D12Resource::from_raw_borrowed(&ptr2) {
                let _ = super::super::super::vram::map_levels(r2, Some(&[0]));
            }
            res_big2
        };
        assert_eq!(
            super::super::super::vram::pages_exclusive_and_unique_bytes(&[target_big1]),
            (0, bytes_mip0),
            "shared SAME_VA mip 0 pages must report 0 exclusive bytes for one texture alone"
        );
        assert_eq!(
            super::super::super::vram::pages_exclusive_and_unique_bytes(&[target_big1, target_big2]),
            (bytes_mip0, bytes_mip0),
            "both SAME_VA textures together must deduplicate shared pages and be exclusive as a pair"
        );

        // Sweep `res_big2` alone while `res_big1` stays live -> 0 exclusive pages released!
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &null_srv, shared_cpu(16));
        let big2_hit = view_at::test_entry_last_hit(res_big2).unwrap();
        assert_eq!(view_at::sweep_at(big2_hit + Duration::from_secs(60), Duration::from_secs(5)), 1);
        assert_eq!(
            view_at::test_released_pages_bytes(),
            (0, bytes_mip0),
            "sweeping one of two SAME_VA sharers must record 0 exclusive idle pages, bytes_mip0 mapped"
        );
        drop(real_big2);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !super::super::super::late_release::held_empty_for_test() && Instant::now() < deadline {
            super::super::super::late_release::drain_known(true);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(super::super::super::late_release::held_empty_for_test());
        // Once `res_big2` drained, `res_big1` is sole user again (`users == 1`).
        assert_eq!(
            super::super::super::vram::pages_exclusive_and_unique_bytes(&[target_big1]),
            (bytes_mip0, bytes_mip0)
        );
        let freed = super::super::super::vram::unmap_levels(&real_big1, &[0]);
        assert!(freed > 0);
        assert_eq!(
            view_at::test_entry_snapshot(res_big1).unwrap().4,
            0,
            "unmap_levels must drop mapped page bytes back to 0"
        );
        // Re-map mip 0 and sweep `res_big1` alone -> now counts `bytes_mip0` exclusive idle pages!
        assert!(!super::super::super::vram::map_levels(&real_big1, Some(&[0])).is_empty());
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &null_srv, shared_cpu(15));
        let big1_hit = view_at::test_entry_last_hit(res_big1).unwrap();
        assert_eq!(view_at::sweep_at(big1_hit + Duration::from_secs(60), Duration::from_secs(5)), 1);
        assert_eq!(
            view_at::test_released_pages_bytes(),
            (bytes_mip0, 2 * bytes_mip0),
            "sweeping sole remaining user must record exclusive idle pages released"
        );
        drop(real_big1);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !super::super::super::late_release::held_empty_for_test() && Instant::now() < deadline {
            super::super::super::late_release::drain_known(true);
            std::thread::sleep(Duration::from_millis(5));
        }

        // 3. Overwrite slots 0, 1, 2 with null SRVs -> live_descs drops to 0.
        for k in 0..3 {
            dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &null_srv, shared_cpu(k));
        }
        assert_eq!(view_at::test_entry_snapshot(res_a).unwrap().0, 0);

        // Not idle yet -> deterministic `last_hit + 1 s` check (never assumes wall-clock < 5 s).
        let res_a_last_hit = view_at::test_entry_last_hit(res_a).expect("res_a last_hit");
        assert_eq!(view_at::sweep_at(res_a_last_hit + Duration::from_secs(1), Duration::from_secs(5)), 0);

        // Block `queue` behind a fence so `late_release` MUST hold `res_a` until `gate.Signal(1)`.
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
        queue.Wait(&gate, 1).expect("queue.Wait");

        let swept = view_at::sweep_at(res_a_last_hit + Duration::from_secs(60), Duration::from_secs(5));
        assert_eq!(swept, 1, "idle unreferenced view-at resource must sweep");
        assert!(view_at::test_entry_snapshot(res_a).is_none(), "swept resource removed from MADE");
        assert_eq!(view_at::test_registry_counts(), (0, 3, 0));

        // While `gate == 0`, `late_release` must still hold `res_a` alive AND its debug name must
        // be set to `"ucl view-at released"` (`UCL_VIEW_AT_NAME=1`).
        super::super::super::late_release::drain_known(true);
        assert!(
            !super::super::super::late_release::held_empty_for_test(),
            "released view-at resource must remain held in late_release until queue fence signals"
        );
        let mut name_buf = [0u16; 64];
        let mut name_bytes = (name_buf.len() * 2) as u32;
        let ptr_a = res_a as *mut c_void;
        let borrowed = ID3D12Resource::from_raw_borrowed(&ptr_a).expect("res_a still alive in late_release");
        borrowed
            .GetPrivateData(
                &windows::Win32::Graphics::Direct3D::WKPDID_D3DDebugObjectNameW,
                &mut name_bytes,
                Some(name_buf.as_mut_ptr() as *mut c_void),
            )
            .expect("UCL_VIEW_AT_NAME=1 must SetName on released view-at resource");
        let name_str = String::from_utf16_lossy(&name_buf[..(name_bytes as usize / 2)]);
        assert_eq!(name_str.trim_end_matches('\0'), "ucl view-at released");

        // Signal queue fence -> `late_release::drain_known(true)` completes final release.
        gate.Signal(1).expect("gate.Signal");
        let deadline = Instant::now() + Duration::from_secs(5);
        while !super::super::super::late_release::held_empty_for_test() && Instant::now() < deadline {
            super::super::super::late_release::drain_known(true);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            super::super::super::late_release::held_empty_for_test(),
            "late_release must drain view-at resource once queue fence completes"
        );

        // 4. Next miss on the same key increments `made_again_after_release` (keep slot 0 live
        //    until step 7 so step 5's sweep only releases `winner_res`).
        dev_create_srv_at_x(dev.as_raw(), rdesc_a.as_ptr(), srv_a.as_ptr(), shared_cpu(0));
        assert_eq!(view_at::test_registry_counts(), (1, 3, 1));

        // 5. Production double-miss race (`FinishMiss::Duplicate`):
        //    Nested `resource_at_pinned` wins insert before outer calls `finish_miss` ->
        //    outer must bind `winner` (not `duplicate`) and drop `duplicate` through `late_release`.
        let gate_dup: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence dup");
        queue.Wait(&gate_dup, 1).expect("queue.Wait dup");
        let rdesc_dup = make_rdesc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let va_dup = (base_va + 0x0C_0000) as u64;
        let srv_dup = make_srv_at_buf(va_dup, DXGI_FORMAT_R8G8B8A8_UNORM);
        let dev_addr = dev.as_raw() as usize;
        let winner_cap = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let dup_cap = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let wc = winner_cap.clone();
        let dc = dup_cap.clone();
        let rdesc_dup_copy = rdesc_dup;
        view_at::set_test_after_create_before_finish_miss(move |_key, outer_created| {
            dc.store(outer_created, Ordering::SeqCst);
            let inner = view_at::resource_at_pinned(
                dev_addr as *mut c_void,
                rdesc_dup_copy.as_ptr(),
                va_dup,
                PinFlags::NONE,
            );
            wc.store(inner.raw() as usize, Ordering::SeqCst);
            drop(inner);
        });
        let bound_cap = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let bc = bound_cap.clone();
        view_at::set_test_between_hit_and_track(move |raw| bc.store(raw, Ordering::SeqCst));
        dev_create_srv_at_x(dev.as_raw(), rdesc_dup.as_ptr(), srv_dup.as_ptr(), shared_cpu(14));
        let winner_res = winner_cap.load(Ordering::SeqCst);
        let dup_res = dup_cap.load(Ordering::SeqCst);
        let bound_res = bound_cap.load(Ordering::SeqCst);
        assert_ne!(winner_res, 0);
        assert_ne!(dup_res, 0);
        assert_ne!(winner_res, dup_res, "nested miss must create a distinct COM object");
        assert_eq!(bound_res, winner_res, "outer double-miss must return winner, not duplicate");
        assert!(view_at::test_entry_snapshot(dup_res).is_none(), "duplicate must not be registered in MADE");
        assert_eq!(view_at::test_entry_snapshot(winner_res).unwrap().0, 1);
        super::super::super::late_release::drain_known(true);
        assert!(
            !super::super::super::late_release::held_empty_for_test(),
            "duplicate created on double-miss must be Released through late_release (not leaked)"
        );
        gate_dup.Signal(1).expect("gate_dup.Signal");
        let deadline = Instant::now() + Duration::from_secs(5);
        while !super::super::super::late_release::held_empty_for_test() && Instant::now() < deadline {
            super::super::super::late_release::drain_known(true);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(super::super::super::late_release::held_empty_for_test());
        // Pin or clear winner: clear slot 14 so winner stays unreferenced? No, keep slot 14 live
        // until the final sweep check or clear it now and sweep it cleanly.
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &null_srv, shared_cpu(14));
        let dup_hit = view_at::test_entry_last_hit(winner_res).unwrap();
        assert_eq!(view_at::sweep_at(dup_hit + Duration::from_secs(60), Duration::from_secs(5)), 1);

        // 6. On-device pinned rules (every rule asserted on its exact PinFlags bit):
        //    (a) NON_SHARED_SLOT (staging console heap)
        let rdesc_ns = make_rdesc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let srv_ns = make_srv_at_buf((base_va + 0x10_0000) as u64, DXGI_FORMAT_R8G8B8A8_UNORM);
        let cap_ns = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c = cap_ns.clone();
        view_at::set_test_after_create_before_finish_miss(move |_, raw| c.store(raw, Ordering::SeqCst));
        dev_create_srv_at_x(dev.as_raw(), rdesc_ns.as_ptr(), srv_ns.as_ptr(), stage_cpu(0));
        let res_ns = cap_ns.load(Ordering::SeqCst);
        assert!(
            view_at::test_entry_snapshot(res_ns).unwrap().2.contains(PinFlags::NON_SHARED_SLOT),
            "staging slot write must pin NON_SHARED_SLOT"
        );
        assert_eq!(view_at::test_entry_snapshot(res_ns).unwrap().1, 0, "NON_SHARED_SLOT must release in_flight");

        //    (b) NO_CONSOLE_SLOT (unregistered PC heap)
        let rdesc_nc = make_rdesc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let srv_nc = make_srv_at_buf((base_va + 0x14_0000) as u64, DXGI_FORMAT_R8G8B8A8_UNORM);
        let cap_nc = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c = cap_nc.clone();
        view_at::set_test_after_create_before_finish_miss(move |_, raw| c.store(raw, Ordering::SeqCst));
        dev_create_srv_at_x(dev.as_raw(), rdesc_nc.as_ptr(), srv_nc.as_ptr(), raw_pc_cpu);
        let res_nc = cap_nc.load(Ordering::SeqCst);
        assert!(
            view_at::test_entry_snapshot(res_nc).unwrap().2.contains(PinFlags::NO_CONSOLE_SLOT),
            "raw PC descriptor handle must pin NO_CONSOLE_SLOT"
        );
        assert_eq!(view_at::test_entry_snapshot(res_nc).unwrap().1, 0, "NO_CONSOLE_SLOT must release in_flight");

        //    (c) COPY_NON_SHARED (copy tracked shared slot -> non-shared staging slot)
        let rdesc_cp = make_rdesc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let srv_cp = make_srv_at_buf((base_va + 0x18_0000) as u64, DXGI_FORMAT_R8G8B8A8_UNORM);
        let cap_cp = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c = cap_cp.clone();
        view_at::set_test_between_hit_and_track(move |raw| c.store(raw, Ordering::SeqCst));
        dev_create_srv_at_x(dev.as_raw(), rdesc_cp.as_ptr(), srv_cp.as_ptr(), shared_cpu(4));
        let res_cp = cap_cp.load(Ordering::SeqCst);
        assert!(!view_at::test_entry_snapshot(res_cp).unwrap().2.is_pinned());
        assert!(copy_console_slots(
            dev.as_raw(),
            1,
            stage_cpu(1),
            shared_cpu(4),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32,
        ));
        assert!(
            view_at::test_entry_snapshot(res_cp).unwrap().2.contains(PinFlags::COPY_NON_SHARED),
            "copying tracked shared slot into non-shared slot must pin COPY_NON_SHARED"
        );
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &null_srv, shared_cpu(4));

        //    (d) RAW_OVERWRITE via `copy_console_slots` from raw-patched tracked source (Item 1)
        let rdesc_raw = make_rdesc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let srv_raw = make_srv_at_buf((base_va + 0x1A_0000) as u64, DXGI_FORMAT_R8G8B8A8_UNORM);
        let cap_raw = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c = cap_raw.clone();
        view_at::set_test_between_hit_and_track(move |raw| c.store(raw, Ordering::SeqCst));
        dev_create_srv_at_x(dev.as_raw(), rdesc_raw.as_ptr(), srv_raw.as_ptr(), shared_cpu(12));
        let res_raw = cap_raw.load(Ordering::SeqCst);
        assert!(!view_at::test_entry_snapshot(res_raw).unwrap().2.is_pinned());
        // Patch the source slot's console T# words in place, then copy into shared slot 13.
        let slot12 = super::super::super::console_heap::slot(shared_cpu(12)).unwrap();
        let mut patched_words = [0u32; 8];
        std::ptr::copy_nonoverlapping(slot12.at as *const u32, patched_words.as_mut_ptr(), 8);
        patched_words[2] ^= 0x1234_5678;
        super::super::super::console_heap::write(&slot12, &patched_words);
        assert!(copy_console_slots(
            dev.as_raw(),
            1,
            shared_cpu(13),
            shared_cpu(12),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32,
        ));
        assert!(
            view_at::test_entry_snapshot(res_raw).unwrap().2.contains(PinFlags::RAW_OVERWRITE),
            "copying from a raw-overwritten tracked source must pin RAW_OVERWRITE"
        );
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &null_srv, shared_cpu(12));
        assert_eq!(view_at::test_entry_snapshot(res_raw).unwrap().0, 0);

        //    (e) DEPTH_TWIN at creation (`ALLOW_DEPTH_STENCIL` without `ALLOW_UNORDERED_ACCESS`)
        let rdesc_ds = make_rdesc(64, 64, DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        let srv_ds = make_srv_at_buf((base_va + 0x1C_0000) as u64, DXGI_FORMAT_R32_FLOAT);
        let cap_ds = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c = cap_ds.clone();
        view_at::set_test_between_hit_and_track(move |raw| c.store(raw, Ordering::SeqCst));
        dev_create_srv_at_x(dev.as_raw(), rdesc_ds.as_ptr(), srv_ds.as_ptr(), shared_cpu(5));
        let res_ds = cap_ds.load(Ordering::SeqCst);
        assert!(
            view_at::test_entry_snapshot(res_ds).unwrap().2.contains(PinFlags::DEPTH_TWIN),
            "ALLOW_DEPTH_STENCIL resource_at must pin DEPTH_TWIN"
        );
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &null_srv, shared_cpu(5));

        //    (f) DEPTH_TWIN via `depth_uav::Resolve::Twin` in `dev_create_uav_inner` (Item 10b)
        let rdesc_twin = make_rdesc(
            64,
            64,
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let srv_twin = make_srv_at_buf((base_va + 0x1E_0000) as u64, DXGI_FORMAT_R32_FLOAT);
        let cap_twin = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c = cap_twin.clone();
        view_at::set_test_between_hit_and_track(move |raw| c.store(raw, Ordering::SeqCst));
        dev_create_srv_at_x(dev.as_raw(), rdesc_twin.as_ptr(), srv_twin.as_ptr(), shared_cpu(9));
        let res_twin = cap_twin.load(Ordering::SeqCst);
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &null_srv, shared_cpu(9));
        // Clear creation-time pin so we prove `Resolve::Twin` independently sets `DEPTH_TWIN`.
        view_at::test_clear_pins_for_test(res_twin);
        assert!(!view_at::test_entry_snapshot(res_twin).unwrap().2.is_pinned());
        let depth_uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_FLOAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
            },
        };
        dev_create_uav_x(dev.as_raw(), res_twin as *mut c_void, std::ptr::null_mut(), &depth_uav_desc, shared_cpu(9));
        let twin_pins = view_at::test_entry_snapshot(res_twin).unwrap().2;
        assert!(twin_pins.contains(PinFlags::DEPTH_TWIN), "Resolve::Twin must pin DEPTH_TWIN");
        assert!(twin_pins.contains(PinFlags::UAV), "direct dev_create_uav_x must also pin UAV");

        //    (g) UAV via `dev_create_uav_at_x` (pre-create hook verifies atomic UAV pin + sweep immunity)
        let rdesc_uav = make_rdesc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let mut uav_buf = [0u8; 0x40];
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
            },
        };
        std::ptr::copy_nonoverlapping(
            &uav as *const _ as *const u8,
            uav_buf.as_mut_ptr(),
            std::mem::size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>(),
        );
        uav_buf[0x28..0x30].copy_from_slice(&((base_va + 0x20_0000) as u64).to_le_bytes());
        let cap_uav_at = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let cu = cap_uav_at.clone();
        view_at::set_test_between_uav_hit_and_create(move |raw| {
            cu.store(raw, Ordering::SeqCst);
            let snap = view_at::test_entry_snapshot(raw).expect("uav_at entry in MADE");
            assert!(
                snap.2.contains(PinFlags::UAV),
                "dev_create_uav_at_x must atomically pin UAV before dev_create_uav_inner"
            );
            let lh = view_at::test_entry_last_hit(raw).unwrap();
            assert_eq!(
                view_at::sweep_at(lh + Duration::from_secs(60), Duration::ZERO),
                0,
                "sweep must not release uav_at resource between resource_at and uav creation"
            );
        });
        dev_create_uav_at_x(dev.as_raw(), rdesc_uav.as_ptr(), uav_buf.as_ptr(), shared_cpu(6));
        let res_uav_at = cap_uav_at.load(Ordering::SeqCst);
        assert!(view_at::test_entry_snapshot(res_uav_at).unwrap().2.contains(PinFlags::UAV));

        //    (h) UAV via direct `dev_create_uav_x` on an unpinned view-at texture (kills line 1229 alone)
        let rdesc_uav2 = make_rdesc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let srv_uav2 = make_srv_at_buf((base_va + 0x24_0000) as u64, DXGI_FORMAT_R8G8B8A8_UNORM);
        let cap_uav2 = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let cu2 = cap_uav2.clone();
        view_at::set_test_between_hit_and_track(move |raw| cu2.store(raw, Ordering::SeqCst));
        dev_create_srv_at_x(dev.as_raw(), rdesc_uav2.as_ptr(), srv_uav2.as_ptr(), shared_cpu(7));
        let res_uav2 = cap_uav2.load(Ordering::SeqCst);
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &null_srv, shared_cpu(7));
        assert!(!view_at::test_entry_snapshot(res_uav2).unwrap().2.is_pinned());
        dev_create_uav_x(dev.as_raw(), res_uav2 as *mut c_void, std::ptr::null_mut(), &uav, shared_cpu(7));
        assert!(
            view_at::test_entry_snapshot(res_uav2).unwrap().2.contains(PinFlags::UAV),
            "direct dev_create_uav_x must pin UAV"
        );

        //    (i) NO_TSHARP (valid BUFFER SRV on view-at buffer hits the unified `!tracked_tsharp` pin)
        let rdesc_buf1 = make_buf_rdesc(256);
        let lease_buf1 = view_at::resource_at_pinned(dev.as_raw(), rdesc_buf1.as_ptr(), (base_va + 0x28_0000) as u64, PinFlags::NONE);
        let res_buf1 = lease_buf1.raw() as usize;
        assert_ne!(res_buf1, 0);
        drop(lease_buf1);
        let buf_srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: 16,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            },
        };
        dev_create_srv_x(dev.as_raw(), res_buf1 as *mut c_void, &buf_srv_desc, shared_cpu(10));
        assert!(
            view_at::test_entry_snapshot(res_buf1).unwrap().2.contains(PinFlags::NO_TSHARP),
            "BUFFER SRV on view-at resource must pin NO_TSHARP"
        );
        assert!(dev.GetDeviceRemovedReason().is_ok(), "device must stay healthy after all SRV/UAV paths");

        // 7. Clear slot 0 (recreated `res_a` from step 4) and sweep after 60 s:
        //    ONLY that 1 unpinned resource may sweep; all 9 pinned resources (a..i) must stay in `MADE`.
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &null_srv, shared_cpu(0));
        let swept2 = view_at::sweep_at(Instant::now() + Duration::from_secs(60), Duration::from_secs(5));
        assert_eq!(swept2, 1, "only the 1 unpinned resource may sweep; all 9 pinned resources must stay");
        assert_eq!(view_at::test_registry_counts().0, 9);
        view_at::test_assert_registry_invariants();

        super::super::super::late_release::drain_known(true);
        drop((shared_heap, stage_heap, raw_pc_heap, queue, gate, gate_dup, dev, backing));
    }
}

#[test]
fn hard_pressure_periodic_sweep_policy_tightens_idle_and_raises_batch_cap() {
    let base = Duration::from_millis(5000);
    assert_eq!(
        effective_periodic_sweep_policy(base, false),
        (Duration::from_millis(5000), SWEEP_BATCH_LIMIT)
    );
    assert_eq!(
        effective_periodic_sweep_policy(base, true),
        (
            Duration::from_millis(PERIODIC_HARD_IDLE_MS),
            PERIODIC_HARD_SWEEP_BATCH_LIMIT,
        )
    );
    // Explicit shorter idle must not be lengthened under hard pressure.
    let short = Duration::from_millis(100);
    assert_eq!(
        effective_periodic_sweep_policy(short, true),
        (short, PERIODIC_HARD_SWEEP_BATCH_LIMIT)
    );
}

#[test]
fn pressure_sweep_limit_drains_backlog_and_protects_pinned_named_live_and_in_flight() {
    let mut reg = ViewAtRegistry::default();
    let t0 = Instant::now();
    let hard_idle = Duration::from_millis(250);

    // 300 cold unreferenced entries (64 KiB each): exceeds SWEEP_BATCH_LIMIT (128), fits in 1024.
    for i in 0..300usize {
        let key = sample_key(0x9000_0000 + (i as u64) * 0x1000, (i & 0xFF) as u8);
        let res = 0x90000 + i;
        assert_eq!(
            reg.finish_miss(key, 1, res, BackingKind::Committed, 64 << 10, PinFlags::NONE, t0, hard_idle, false),
            FinishMiss::Inserted(res)
        );
    }
    // Protected entries: pinned UAV, active tracked descriptor, named console descriptor, and in-flight lease.
    let k_pin = sample_key(0x9100_0000, 1);
    reg.finish_miss(k_pin, 1, 0x91001, BackingKind::Committed, 64 << 10, PinFlags::UAV, t0, hard_idle, false);

    let k_live = sample_key(0x9100_1000, 2);
    reg.finish_miss(k_live, 1, 0x91002, BackingKind::Committed, 64 << 10, PinFlags::NONE, t0, hard_idle, false);
    reg.adjust_descs(&[(0x91002, 1)]);

    let k_named = sample_key(0x9100_2000, 3);
    reg.finish_miss(k_named, 1, 0x91003, BackingKind::Committed, 64 << 10, PinFlags::NONE, t0, hard_idle, false);
    reg.adjust_named_descs(&[(0x91003, 1)], t0);

    let k_flight = sample_key(0x9100_3000, 4);
    reg.finish_miss(k_flight, 1, 0x91004, BackingKind::Committed, 64 << 10, PinFlags::NONE, t0, hard_idle, true);

    // Fresh entry below hard_idle boundary (t0 + 100 ms -> only 150 ms old at t0 + 250 ms).
    let k_fresh = sample_key(0x9100_4000, 5);
    reg.finish_miss(
        k_fresh,
        1,
        0x91005,
        BackingKind::Committed,
        64 << 10,
        PinFlags::NONE,
        t0 + Duration::from_millis(100),
        hard_idle,
        false,
    );
    reg.assert_invariants();

    // At t0 + 250 ms with HARD_PRESSURE_SWEEP_BATCH_LIMIT (1024): all 300 cold unreferenced
    // entries sweep in ONE pass while all 5 protected/fresh entries stay intact.
    let swept = reg.take_releasable(t0 + hard_idle, hard_idle, HARD_PRESSURE_SWEEP_BATCH_LIMIT);
    assert_eq!(swept.len(), 300);
    assert_eq!(reg.by_key.len(), 5);
    for protected in [0x91001usize, 0x91002, 0x91003, 0x91004, 0x91005] {
        assert!(reg.by_res.contains_key(&protected), "protected entry {protected:#x} must remain live");
    }
    reg.assert_invariants();
}

#[test]
fn frame_floor_prevents_low_fps_active_texture_thrash_and_honors_wall_ceiling() {
    let mut reg = ViewAtRegistry::default();
    let t0 = Instant::now();
    let hard_idle = Duration::from_millis(PERIODIC_HARD_IDLE_MS);

    let key = sample_key(0x9200_0000, 1);
    let res = 0x92001usize;
    assert_eq!(
        reg.finish_miss(key, 1, res, BackingKind::Committed, 64 << 10, PinFlags::NONE, t0, hard_idle, false),
        FinishMiss::Inserted(res)
    );
    reg.by_key.get_mut(&key).unwrap().last_hit_frame = 100;

    // 2 s elapsed (>= 1000 ms hard_idle), but fewer than HARD_MIN_IDLE_FRAMES (16) frames presented:
    // active-frame texture at ~1-2 FPS must NOT be swept.
    let t_low_fps = t0 + Duration::from_secs(2);
    assert!(
        !ViewAtRegistry::releasable_with_frames(&reg.by_key[&key], t_low_fps, hard_idle, 102, HARD_MIN_IDLE_FRAMES),
        "must not sweep active-frame texture before min_idle_frames elapsed"
    );
    assert!(
        reg.peek_releasable_with_frames(t_low_fps, hard_idle, 102, HARD_MIN_IDLE_FRAMES, 16).is_empty(),
        "peek must skip entries below min_idle_frames"
    );
    let one_short = 100 + HARD_MIN_IDLE_FRAMES - 1;
    assert!(
        reg.peek_releasable_with_frames(t_low_fps, hard_idle, one_short, HARD_MIN_IDLE_FRAMES, 16).is_empty(),
        "entry must remain protected until full HARD_MIN_IDLE_FRAMES have elapsed"
    );

    // Loading-screen fallback: presents stalled at frame 100, below 30 s wall ceiling stays live,
    // at 30 s wall ceiling (`FRAME_FLOOR_WALL_CEILING`) sweeps cleanly.
    assert!(
        reg.peek_releasable_with_frames(
            t0 + FRAME_FLOOR_WALL_CEILING - Duration::from_secs(1),
            hard_idle,
            100,
            HARD_MIN_IDLE_FRAMES,
            16,
        )
        .is_empty(),
        "stalled presents below wall ceiling must still respect frame floor"
    );
    let wall_ready = reg.peek_releasable_with_frames(
        t0 + FRAME_FLOOR_WALL_CEILING,
        hard_idle,
        100,
        HARD_MIN_IDLE_FRAMES,
        16,
    );
    assert_eq!(wall_ready.len(), 1, "wall ceiling must allow stale sweep when presents pause");

    // Once HARD_MIN_IDLE_FRAMES (16) frames have elapsed, normal sweep commits cleanly.
    let ready_frame = 100 + HARD_MIN_IDLE_FRAMES;
    let ready = reg.peek_releasable_with_frames(t_low_fps, hard_idle, ready_frame, HARD_MIN_IDLE_FRAMES, 16);
    assert_eq!(ready.len(), 1);
    let swept = reg.commit_releasable_with_frames(t_low_fps, hard_idle, ready_frame, HARD_MIN_IDLE_FRAMES, &ready, &[]);
    assert_eq!(swept.iter().map(|s| s.res).collect::<Vec<_>>(), vec![res]);

    // Pre-Present loading screen (`now_frame == 0`): frame floor is inactive and wall-clock idle applies.
    let key2 = sample_key(0x9200_1000, 2);
    let res2 = 0x92002usize;
    reg.finish_miss(key2, 1, res2, BackingKind::Committed, 64 << 10, PinFlags::NONE, t0, hard_idle, false);
    let pre_present = reg.peek_releasable_with_frames(t_low_fps, hard_idle, 0, HARD_MIN_IDLE_FRAMES, 16);
    assert_eq!(pre_present.len(), 1);
    reg.assert_invariants();
}

#[test]
fn incremental_view_at_budget_and_non_reentrant_sweep_guard() {
    assert_eq!(incremental_view_at_budget(0, SWEEP_BATCH_LIMIT), 0);
    assert_eq!(incremental_view_at_budget(10, 0), 0);
    assert_eq!(incremental_view_at_budget(1, SWEEP_BATCH_LIMIT), 1);
    assert_eq!(incremental_view_at_budget(4, SWEEP_BATCH_LIMIT), 1);
    assert_eq!(incremental_view_at_budget(5, SWEEP_BATCH_LIMIT), 2);
    assert_eq!(incremental_view_at_budget(16, SWEEP_BATCH_LIMIT), 4);
    assert_eq!(incremental_view_at_budget(1000, SWEEP_BATCH_LIMIT), SWEEP_BATCH_LIMIT);

    struct Cleanup(Vec<usize>);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            for &r in &self.0 {
                test_remove_synthetic(r);
            }
            super::super::super::vram::set_srv_tracking_for_test(false);
        }
    }

    let _vram_lock = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _va_guard = TestViewAtGuard::enable(5000, false);
    super::super::super::vram::set_srv_tracking_for_test(true);
    test_reset_registry();

    let keys: Vec<usize> = (0..8).map(|i| 0x7700_0000 + i).collect();
    let _cleanup = Cleanup(keys.clone());
    for &r in &keys {
        test_insert_synthetic(r, 0);
    }

    let future = Instant::now() + Duration::from_secs(60);
    let mut nested_called = false;
    let mut nested_result = usize::MAX;
    let mut swept_first = Vec::new();
    let count1 = sweep_incremental_at_with_named_check(
        future,
        Duration::from_secs(5),
        |_res| {
            if !nested_called {
                nested_called = true;
                // Re-entrant / concurrent periodic sweep while VIEW_AT_SWEEP_LOCK is held must return 0 immediately.
                nested_result = sweep_incremental_at_with_named_check(future, Duration::from_secs(5), |_| false, |_| {});
            }
            false
        },
        |entries| swept_first.extend(entries.iter().map(|e| e.res)),
    );
    assert!(nested_called);
    assert_eq!(nested_result, 0, "re-entrant periodic sweep must skip immediately via VIEW_AT_SWEEP_LOCK");
    assert_eq!(count1, 2, "ceil(8 / 4) == 2 idle entries on first incremental sweep");
    assert_eq!(swept_first.len(), 2);
    test_assert_registry_invariants();

    // Remaining 6 entries sweep ceil(6 / 4) == 2 on next incremental pass.
    let count2 = sweep_incremental_at_with_named_check(future, Duration::from_secs(5), |_| false, |_| {});
    assert_eq!(count2, 2);
    // Remaining 4 entries sweep ceil(4 / 4) == 1.
    let count3 = sweep_incremental_at_with_named_check(future, Duration::from_secs(5), |_| false, |_| {});
    assert_eq!(count3, 1);
    test_assert_registry_invariants();
}

#[test]
fn pressure_sweep_waits_for_in_flight_periodic_sweep_while_periodic_skips() {
    use std::sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    };

    struct Cleanup(Vec<usize>);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            for &r in &self.0 {
                test_remove_synthetic(r);
            }
            super::super::super::vram::set_srv_tracking_for_test(false);
        }
    }

    struct WakeOnDrop(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for WakeOnDrop {
        fn drop(&mut self) {
            let (lock, cv) = &*self.0;
            *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
            cv.notify_all();
        }
    }

    let _vram_lock = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _va_guard = TestViewAtGuard::enable(5000, false);
    super::super::super::vram::set_srv_tracking_for_test(true);
    test_reset_registry();

    let keys: Vec<usize> = (0..8).map(|i| 0x7800_0000 + i).collect();
    let _cleanup = Cleanup(keys.clone());
    for &r in &keys {
        test_insert_synthetic(r, 0);
    }

    let future = Instant::now() + Duration::from_secs(60);
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (t2_started_tx, t2_started_rx) = std::sync::mpsc::channel();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let _wake_on_drop = WakeOnDrop(Arc::clone(&gate));
    let t1_released = Arc::new(AtomicBool::new(false));
    let t2_entered = Arc::new(AtomicBool::new(false));

    // Thread 1: non-blocking incremental periodic sweep (`ceil(8 / 4) == 2`) that pauses inside
    // `release_fn` while holding `VIEW_AT_SWEEP_LOCK`.
    let gate_t1 = Arc::clone(&gate);
    let t1_released_w = Arc::clone(&t1_released);
    let t1 = std::thread::spawn(move || {
        let _va_guard = TestViewAtGuard::enable(5000, false);
        let mut swept = Vec::new();
        let count = sweep_incremental_at_with_named_check(
            future,
            Duration::from_secs(5),
            |_| false,
            |entries| {
                swept.extend(entries.iter().map(|e| e.res));
                entered_tx.send(()).unwrap();
                let (lock, cv) = &*gate_t1;
                let mut go = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*go {
                    go = cv.wait(go).unwrap_or_else(|e| e.into_inner());
                }
                t1_released_w.store(true, Ordering::Release);
            },
        );
        (count, swept)
    });

    // Wait until Thread 1 holds `VIEW_AT_SWEEP_LOCK` inside `release_fn`.
    entered_rx.recv().unwrap();

    // (a) Concurrent non-blocking periodic sweep skips immediately and returns 0.
    let skipped = sweep_incremental_at_with_named_check(future, Duration::from_secs(5), |_| false, |_| {});
    assert_eq!(
        skipped, 0,
        "concurrent periodic sweep must skip immediately while VIEW_AT_SWEEP_LOCK is held"
    );

    // (b) Blocking hard pressure sweep (batch 6) waits for Thread 1 instead of returning (0, 0).
    let t1_released_r = Arc::clone(&t1_released);
    let t2_entered_w = Arc::clone(&t2_entered);
    let t2 = std::thread::spawn(move || {
        let _va_guard = TestViewAtGuard::enable(5000, false);
        let mut swept = Vec::new();
        t2_started_tx.send(()).unwrap();
        let res = sweep_at_with_named_check_limit_frames(
            future,
            Duration::from_secs(5),
            0,
            0,
            6,
            |_| {
                assert!(
                    t1_released_r.load(Ordering::Acquire),
                    "blocking pressure sweep must wait for Thread 1 to finish before entering sweep"
                );
                t2_entered_w.store(true, Ordering::Release);
                false
            },
            |entries| swept.extend(entries.iter().map(|e| e.res)),
        );
        (res, swept)
    });

    t2_started_rx.recv().unwrap();
    std::thread::sleep(Duration::from_millis(20));
    assert!(
        !t2_entered.load(Ordering::Acquire),
        "blocking pressure sweep must wait on VIEW_AT_SWEEP_LOCK while Thread 1 holds it"
    );

    // Unblock Thread 1 and verify Thread 2 drains the remaining 6 idle entries.
    {
        let (lock, cv) = &*gate;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cv.notify_all();
    }

    let (count1, swept1) = t1.join().unwrap();
    let ((count2, bytes2), swept2) = t2.join().unwrap();
    assert_eq!(count1, 2, "Thread 1 incremental sweep must sweep ceil(8 / 4) == 2 entries");
    assert_eq!(swept1.len(), 2);
    assert!(t2_entered.load(Ordering::Acquire));
    assert_eq!(count2, 6, "Thread 2 blocking pressure sweep must wait and drain remaining 6 entries, not 0");
    assert_eq!(swept2.len(), 6);
    assert_eq!(bytes2, 6 * (64 << 10));
    let mut all_swept: Vec<usize> = swept1.into_iter().chain(swept2).collect();
    all_swept.sort_unstable();
    assert_eq!(all_swept, keys, "all 8 idle entries must be swept exactly once across both threads");
    test_assert_registry_invariants();
}

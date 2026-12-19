#![cfg(feature = "t-d3d12x-real")]
use super::*;
const GIB: u64 = 1 << 30;

#[test]
fn big_compiles_follow_the_commit_left_over_the_reserve() {
    let each = BIG_COMPILE_COMMIT;
    // 20 GiB free, 6 GiB reserved: nine at 1.5 GiB each, ten with a bind waiting
    assert_eq!(big_slots(1, false, Some(20 * GIB), 6 * GIB, each, 31), 9);
    assert_eq!(big_slots(2, true, Some(20 * GIB), 6 * GIB, each, 31), 10);
    // the compile threads cap it
    assert_eq!(big_slots(1, false, Some(200 * GIB), 6 * GIB, each, 15), 15);
    // short of commit, or not known: one and two, as before
    assert_eq!(big_slots(1, false, Some(7 * GIB), 6 * GIB, each, 31), 1);
    assert_eq!(big_slots(2, true, Some(7 * GIB), 6 * GIB, each, 31), 2);
    assert_eq!(big_slots(1, false, None, 6 * GIB, each, 31), 1);
    assert_eq!(big_slots(2, true, None, 6 * GIB, each, 31), 2);
}

#[test]
fn big_compiles_are_capped_by_physical_ram_not_pagefile_unless_disabled() {
    let each = BIG_COMPILE_COMMIT;

    // Kill-switch parser.
    assert!(parse_ram_cap_enabled(None));
    assert!(parse_ram_cap_enabled(Some("1")));
    assert!(!parse_ram_cap_enabled(Some("0")));
    assert!(!parse_ram_cap_enabled(Some(" false ")));
    assert!(!parse_ram_cap_enabled(Some("OFF")));

    // 16 GiB RAM with huge 48 GiB pagefile (25 GiB commit free, 2 GiB avail phys):
    // legacy (ram_cap=false) explodes to 12/13; ram_cap=true holds strictly to 1 bg / 2 wanted.
    assert_eq!(big_slots_with_ram(1, false, Some(25 * GIB), Some((16 * GIB, 2 * GIB)), 6 * GIB, each, 15, false), 12);
    assert_eq!(big_slots_with_ram(2, true, Some(25 * GIB), Some((16 * GIB, 2 * GIB)), 6 * GIB, each, 15, false), 13);
    assert_eq!(big_slots_with_ram(1, false, Some(25 * GIB), Some((16 * GIB, 2 * GIB)), 6 * GIB, each, 15, true), 1);
    assert_eq!(big_slots_with_ram(2, true, Some(25 * GIB), Some((16 * GIB, 2 * GIB)), 6 * GIB, each, 15, true), 2);

    // 16 GiB RAM even at cold boot with 11 GiB avail phys is still tier-capped to 1 bg / 2 wanted.
    assert_eq!(big_slots_with_ram(1, false, Some(35 * GIB), Some((16 * GIB, 11 * GIB)), 6 * GIB, each, 15, true), 1);
    assert_eq!(big_slots_with_ram(2, true, Some(35 * GIB), Some((16 * GIB, 11 * GIB)), 6 * GIB, each, 15, true), 2);

    // 32 GiB RAM with ample free RAM caps at 2 bg / 3 wanted; under tight RAM (4 GiB) drops to 1 / 2.
    assert_eq!(big_slots_with_ram(1, false, Some(40 * GIB), Some((32 * GIB, 18 * GIB)), 6 * GIB, each, 15, true), 2);
    assert_eq!(big_slots_with_ram(2, true, Some(40 * GIB), Some((32 * GIB, 18 * GIB)), 6 * GIB, each, 15, true), 3);
    assert_eq!(big_slots_with_ram(1, false, Some(40 * GIB), Some((32 * GIB, 4 * GIB)), 6 * GIB, each, 15, true), 1);
    assert_eq!(big_slots_with_ram(2, true, Some(40 * GIB), Some((32 * GIB, 4 * GIB)), 6 * GIB, each, 15, true), 2);

    // 64 GiB RAM scales freely by min(commit_free, avail_phys) up to compile threads.
    assert_eq!(big_slots_with_ram(1, false, Some(50 * GIB), Some((64 * GIB, 30 * GIB)), 6 * GIB, each, 15, true), 15);
    assert_eq!(big_slots_with_ram(1, false, Some(50 * GIB), Some((64 * GIB, 12 * GIB)), 6 * GIB, each, 15, true), 4);
}

#[test]
fn bulk_phase_expands_wanted_huge_slots_bounded_by_commit_headroom_and_ram_tier() {
    let each = BIG_COMPILE_COMMIT;
    let phys16 = Some((16 * GIB, 1 * GIB));

    // Gameplay / Idle (`bulk=false`): strictly capped at 2 on 16 GiB RAM.
    assert_eq!(big_slots_for_phase(2, true, Some(14 * GIB), phys16, 6 * GIB, each, 12, true, false, 12), 2);

    // BulkCompile (`bulk=true`) + wanted on 12-thread / 16 GiB RAM with 14 GiB commit free:
    // (14 - 4) / 1.5 = 6, capped at bulk_ram_tier_big_cap(16 GiB, 12) = 4.
    assert_eq!(big_slots_for_phase(2, true, Some(14 * GIB), phys16, 6 * GIB, each, 12, true, true, 12), 4);

    // Tight commit (7 GiB free -> (7 - 4) / 1.5 = 2) throttles back down to 2 so it cannot OOM.
    assert_eq!(big_slots_for_phase(2, true, Some(7 * GIB), phys16, 6 * GIB, each, 12, true, true, 12), 2);
    assert_eq!(big_slots_for_phase(2, true, Some(9 * GIB), phys16, 6 * GIB, each, 12, true, true, 12), 3);

    // Non-wanted builds stay at 1 even in BulkCompile.
    assert_eq!(big_slots_for_phase(1, false, Some(14 * GIB), phys16, 6 * GIB, each, 12, true, true, 12), 1);

    // 32 GiB RAM + 12 cores can reach up to 6 slots in BulkCompile when commit allows.
    assert_eq!(
        big_slots_for_phase(2, true, Some(20 * GIB), Some((32 * GIB, 4 * GIB)), 6 * GIB, each, 12, true, true, 12),
        6
    );
}

#[test]
fn cached_blob_slots_expand_in_bulk_phase_and_step_down_under_memory_pressure() {
    const MIB: u64 = 1 << 20;
    // Gameplay / Idle scales with live memory headroom:
    // - ample (>= 2 GiB phys, >= 6 GiB commit): (4, 5)
    // - moderate (>= 768 MiB phys, >= 4 GiB commit): (3, 4) — including 16 GiB hosts starting at 1.99 GiB
    // - tight (< 768 MiB phys or < 4 GiB commit or unknown): (1, 2) (bg capped at 1)
    assert_eq!(cached_blob_slots_for_phase(false, 16, Some(8 * GIB), Some(20 * GIB)), (4, 5));
    assert_eq!(cached_blob_slots_for_phase(false, 16, Some(1990 * MIB), Some(15 * GIB)), (3, 4));
    assert_eq!(cached_blob_slots_for_phase(false, 16, Some(900 * MIB), Some(14 * GIB)), (3, 4));
    assert_eq!(cached_blob_slots_for_phase(false, 16, Some(768 * MIB), Some(4 * GIB)), (3, 4));
    assert_eq!(cached_blob_slots_for_phase(false, 16, Some(767 * MIB), Some(14 * GIB)), (1, 2));
    assert_eq!(cached_blob_slots_for_phase(false, 16, Some(512 * MIB), Some(14 * GIB)), (1, 2));
    assert_eq!(cached_blob_slots_for_phase(false, 16, Some(1600 * MIB), Some(3 * GIB)), (1, 2));
    assert_eq!(cached_blob_slots_for_phase(false, 16, None, None), (1, 2));

    // BulkCompile with ample physical RAM (>= 2 GiB) and commit (>= 6 GiB):
    // scales to (6, 8) on a 16-thread CPU and (4, 6) on a 12-thread CPU.
    assert_eq!(cached_blob_slots_for_phase(true, 16, Some(2 * GIB), Some(8 * GIB)), (6, 8));
    assert_eq!(cached_blob_slots_for_phase(true, 12, Some(3 * GIB), Some(10 * GIB)), (4, 6));

    // Moderate headroom (>= 768 MiB phys, >= 4 GiB commit) steps down to (4, 5) in BulkCompile.
    assert_eq!(cached_blob_slots_for_phase(true, 16, Some(1600 * MIB), Some(4 * GIB)), (4, 5));
    assert_eq!(cached_blob_slots_for_phase(true, 16, Some(768 * MIB), Some(4 * GIB)), (4, 5));

    // Low RAM (< 768 MiB phys) or tight commit (< 4 GiB) or unknown tightens to (1, 2) to prevent
    // parallel driver-blob swap storms under genuine memory pressure.
    assert_eq!(cached_blob_slots_for_phase(true, 16, Some(767 * MIB), Some(14 * GIB)), (1, 2));
    assert_eq!(cached_blob_slots_for_phase(true, 16, Some(500 * MIB), Some(14 * GIB)), (1, 2));
    assert_eq!(cached_blob_slots_for_phase(true, 16, Some(4 * GIB), Some(3 * GIB)), (1, 2));
    assert_eq!(cached_blob_slots_for_phase(true, 16, None, None), (1, 2));

    // 768/1024 MiB phys + 4/5 GiB commit hysteresis: 16 GiB hosts at 1.99 GiB phys / 10 GiB commit
    // stay unthrottled; throttle latches below 768 MiB phys or 4 GiB commit and releases only once
    // both recover to >= 1024 MiB phys and >= 5 GiB commit.
    assert!(!update_cached_blob_ram_throttle(false, Some(1990 * MIB), Some(10 * GIB)));
    assert!(!update_cached_blob_ram_throttle(false, Some(768 * MIB), Some(4 * GIB)));
    assert!(update_cached_blob_ram_throttle(false, Some(767 * MIB), Some(10 * GIB)));
    assert!(update_cached_blob_ram_throttle(false, Some(4 * GIB), Some(3900 * MIB)));
    assert!(update_cached_blob_ram_throttle(true, Some(900 * MIB), Some(10 * GIB)));
    assert!(update_cached_blob_ram_throttle(true, Some(2 * GIB), Some(4500 * MIB)));
    assert!(!update_cached_blob_ram_throttle(true, Some(1024 * MIB), Some(5 * GIB)));
    assert_eq!(cached_blob_slots_with_throttle(true, 16, Some(2500 * MIB), Some(10 * GIB), true), (1, 2));

    // Throttle cause telemetry separately attributes RAM hysteresis vs hard VRAM reclaim.
    assert_eq!(CachedBlobThrottleCause::from_flags(false, false), CachedBlobThrottleCause::None);
    assert_eq!(CachedBlobThrottleCause::from_flags(true, false), CachedBlobThrottleCause::RamHysteresis);
    assert_eq!(CachedBlobThrottleCause::from_flags(false, true), CachedBlobThrottleCause::HardReclaim);
    assert_eq!(CachedBlobThrottleCause::from_flags(true, true), CachedBlobThrottleCause::RamAndHardReclaim);
    let tracker = CachedBlobThrottleTracker::new();
    tracker.record_admission();
    assert_eq!(tracker.observe(CachedBlobThrottleCause::RamHysteresis), Some(CachedBlobThrottleCause::None));
    assert_eq!(tracker.observe(CachedBlobThrottleCause::RamHysteresis), None);
    tracker.record_admission();
    assert_eq!(tracker.observe(CachedBlobThrottleCause::RamAndHardReclaim), Some(CachedBlobThrottleCause::RamHysteresis));
    tracker.record_admission();
    assert_eq!(tracker.observe(CachedBlobThrottleCause::HardReclaim), Some(CachedBlobThrottleCause::RamAndHardReclaim));
    tracker.record_admission();
    assert_eq!(tracker.observe(CachedBlobThrottleCause::None), Some(CachedBlobThrottleCause::HardReclaim));
    let summary = tracker.format_summary();
    assert!(summary.contains("cached-blob throttle=none"), "{summary}");
    assert!(summary.contains("ram_hysteresis_hits=1, hard_reclaim_hits=1"), "{summary}");
    assert!(summary.contains("admitted ok=1, ram=1, hard=1, both=1"), "{summary}");

    // Effective cap disables the +1 blocked emergency overflow when `allow_blocked_overflow` is
    // false (throttled `SlotsMode::CachedBlob`), while preserving it for unthrottled/cold lanes.
    assert_eq!(effective_slot_cap(1, 2, false, false, false), 1);
    assert_eq!(effective_slot_cap(1, 2, false, false, true), 2);
    assert_eq!(effective_slot_cap(1, 2, false, true, true), 2, "throttled cached blob must not overflow +1");
    assert_eq!(effective_slot_cap(1, 2, true, true, true), 3, "unthrottled / cold lanes retain +1 blocked slot");

    // Adaptive cached-blob speculative cap: at most 1 speculative preload unthrottled (so a shrink
    // from (3, 4) -> (1, 2) never leaves both slots held by preloads) and 0 when throttled.
    assert_eq!(cached_blob_ahead_cap(false), 1);
    assert_eq!(cached_blob_ahead_cap(true), 0);
}

#[test]
fn speculative_direct_mesh_policy_and_unified_gate_event_format() {
    assert_eq!(speculative_direct_mesh_max_bytes_for(None), 100 << 10);
    assert_eq!(speculative_direct_mesh_max_bytes_for(Some("")), 100 << 10);
    assert_eq!(speculative_direct_mesh_max_bytes_for(Some("0")), 0);
    assert_eq!(speculative_direct_mesh_max_bytes_for(Some("256")), 256 << 10);
    assert_eq!(speculative_direct_mesh_max_bytes_for(Some("unlimited")), usize::MAX);
    assert_eq!(speculative_direct_mesh_max_bytes_for(Some("ALL")), usize::MAX);
    assert_eq!(speculative_direct_mesh_max_bytes_for(Some("bogus")), 100 << 10);

    let adm = SlotAdmission {
        lane: "cached_blob",
        class: GateClass::Blocked,
        wanted: true,
        blocked: true,
        ahead: false,
        occupied: 2,
        ahead_active: 1,
        cap: 2,
        most: 1,
        wanted_cap: 2,
        ahead_cap: 0,
        avail_bytes: Some(500 << 20),
        floor_bytes: 768 << 20,
        reason: "ram-hysteresis",
    };
    let line = format_gate_grant(
        42,
        adm,
        "direct mesh",
        155_988,
        true,
        std::time::Duration::from_millis(610),
        std::time::Duration::from_millis(133),
        "ucl-pso-0",
    );
    for needle in [
        "gate event epoch=42",
        "pool=cached_blob",
        "owner=pso_compile",
        "class=blocked",
        "wanted=true",
        "blocked=true",
        "ahead=false",
        "occupied=2",
        "cap_bg=1",
        "cap_wanted=2",
        "cap_ahead=0",
        "ahead_active=1",
        "avail_bytes=524288000",
        "floor_bytes=805306368",
        "pending_bytes=null",
        "request_bytes=null",
        "dxil_bytes=155988",
        "decision=admit",
        "reason=ram-hysteresis",
        "wait_us=610000",
        "driver_us=133000",
        "kind=\"direct mesh\"",
        "cached=true",
        "thread=ucl-pso-0",
    ] {
        assert!(line.contains(needle), "missing {needle} in {line}");
    }
    let defer_line = format_speculative_defer_event("direct mesh", 200_000, 102_400, "ucl-pso-pre-0");
    for needle in [
        "pool=cached_blob",
        "class=ahead",
        "floor_bytes=null",
        "pending_bytes=null",
        "request_bytes=null",
        "dxil_bytes=200000",
        "max_dxil_bytes=102400",
        "decision=defer",
        "reason=speculative_direct_mesh_cap",
        "cached=null",
    ] {
        assert!(defer_line.contains(needle), "missing {needle} in {defer_line}");
    }
    assert!(cached_blob_throttle_summary().contains("spec_dm_deferred="));
}

mod cached_mesh_pressure {
    use super::*;
    use std::cell::Cell;
    use std::time::Duration;

    type Sample = fn() -> Option<(u64, u64, u64)>;

    fn low() -> Option<(u64, u64, u64)> {
        Some((16 * GIB, 1035 << 20, 16 * GIB))
    }

    fn high() -> Option<(u64, u64, u64)> {
        Some((16 * GIB, 3 * GIB, 16 * GIB))
    }

    // The test lane fixes the ordinary capacity to avoid sampling the host.
    // Inject mesh pressure independently, with one poll before cancellation.
    fn try_once(slots: &'static Slots, class: GateClass, mesh: Option<Sample>) -> Option<SlotGuard> {
        let tried = Cell::new(false);
        try_compile_turn_inner(
            slots,
            || true,
            || class == GateClass::Blocked,
            || class == GateClass::Wanted,
            || class == GateClass::Ahead,
            || class == GateClass::Late,
            || tried.replace(true),
            mesh,
        )
    }

    #[test]
    fn only_large_adaptive_mesh_hits_are_selected() {
        let adaptive = SlotsMode::CachedBlob;
        assert!(cached_mesh_candidate(adaptive, "direct mesh", 64 << 10));
        assert!(cached_mesh_candidate(adaptive, "direct mesh", 286392));
        assert!(!cached_mesh_candidate(adaptive, "direct mesh", (64 << 10) - 1));
        assert!(!cached_mesh_candidate(adaptive, "compute", 512 << 10));
        assert!(!cached_mesh_candidate(adaptive, "direct mesh retry", 512 << 10));
        for mode in [SlotsMode::Fixed, SlotsMode::Big, SlotsMode::CachedBlobFixed] {
            assert!(!cached_mesh_candidate(mode, "direct mesh", 128 << 10));
        }
    }

    #[test]
    fn admission_requires_physical_and_commit_recovery() {
        let check = |old, gib: u64, mib: u64, free: u64| {
            cached_mesh_limit(old, Some((gib * GIB, mib << 20, free * GIB)))
        };
        assert_eq!(cached_mesh_limit(false, None), Some(2 * GIB));
        assert_eq!(check(false, 16, 2047, 18), Some(2 * GIB));
        assert_eq!(check(false, 16, 2048, 18), None);
        assert!(check(true, 16, 2559, 18).is_some());
        assert!(check(true, 16, 2560, 4).is_some());
        assert_eq!(check(true, 16, 2560, 5), None);
        assert_eq!(check(false, 32, 768, 6), None);
        assert_eq!(check(false, 32, 767, 6), Some(768 << 20));
        assert_eq!(check(true, 32, 1024, 5), None);
        assert!(check(true, 32, 1023, 5).is_some());
        assert!(check(false, 32, 4096, 3).is_some());
    }

    #[test]
    fn pressure_serializes_even_blocked_mesh_without_serializing_cheap_hits() {
        static LANE: Slots = Slots::new_cached_blob_fixed(4, 5);
        let first = try_once(&LANE, GateClass::Blocked, Some(low)).unwrap();
        for class in [GateClass::Ahead, GateClass::Late, GateClass::Normal, GateClass::Wanted, GateClass::Blocked] {
            assert!(try_once(&LANE, class, Some(low)).is_none());
            assert_eq!(try_once(&LANE, class, None).unwrap().admission().class, class);
        }
        assert_eq!(*LANE.n.lock().unwrap(), 1);
        assert_eq!(LANE.mesh_active.load(Ordering::Relaxed), 1);
        assert_eq!(LANE.ahead_active.load(Ordering::Relaxed), 0);
        assert_eq!(LANE.urgent.load(Ordering::Relaxed), 0);
        assert_eq!(LANE.wanted_waiting.load(Ordering::Relaxed), 0);
        assert_eq!(LANE.blocked_waiting.load(Ordering::Relaxed), 0);
        drop(first);
        assert_eq!(LANE.mesh_active.load(Ordering::Relaxed), 0);
        assert!(try_once(&LANE, GateClass::Wanted, Some(low)).is_some());
    }

    #[test]
    fn pressure_drop_counts_loads_already_in_flight_then_reopens() {
        static LANE: Slots = Slots::new_cached_blob_fixed(4, 5);
        let a = try_once(&LANE, GateClass::Ahead, Some(high)).unwrap();
        let b = try_once(&LANE, GateClass::Wanted, Some(high)).unwrap();
        assert!(try_once(&LANE, GateClass::Blocked, Some(low)).is_none());
        drop(a);
        assert!(try_once(&LANE, GateClass::Blocked, Some(low)).is_none());
        let c = try_once(&LANE, GateClass::Blocked, Some(high)).unwrap();
        assert_eq!(LANE.mesh_active.load(Ordering::Relaxed), 2);
        drop((b, c));
        assert_eq!(*LANE.n.lock().unwrap(), 0);
        assert_eq!(LANE.mesh_active.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn blocked_waiter_promotes_and_advances_on_release() {
        static LANE: Slots = Slots::new_cached_blob_fixed(4, 5);
        let holder = try_once(&LANE, GateClass::Wanted, Some(low)).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let since = std::time::Instant::now();
            let polls = Cell::new(0);
            let held = try_compile_turn_inner(
                &LANE, || true, || polls.get() >= 2, || false, || true, || false,
                || {
                    polls.set(polls.get() + 1);
                    // The preceding poll registered the promoted blocked waiter.
                    if polls.get() == 3 { tx.send(()).unwrap() }
                    since.elapsed() >= Duration::from_secs(8)
                },
                Some(low),
            );
            held.map(|g| g.admission().class)
        });
        rx.recv_timeout(Duration::from_secs(4)).unwrap();
        assert_eq!(LANE.blocked_waiting.load(Ordering::Acquire), 1);
        assert!(try_once(&LANE, GateClass::Wanted, None).is_none());
        assert!(try_once(&LANE, GateClass::Blocked, None).is_some());
        drop(holder);
        assert_eq!(worker.join().unwrap(), Some(GateClass::Blocked));
        assert_eq!(LANE.blocked_waiting.load(Ordering::Acquire), 0);
        assert_eq!(LANE.mesh_active.load(Ordering::Relaxed), 0);
    }
}

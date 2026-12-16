//! Unit tests for Step 0 RAM telemetry (`ram-only-no-paging`).

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

use super::idle_dup::{compute_owner_idle_dup, OwnerIdleDup};
use super::ledger::{
    partition_va_regions, KnownOwnerRanges, KnownResidentTracker, OwnerId, VaKind, VaRegionInput,
    WsFaultKind,
};
use super::report::{
    format_1hz_line, format_verdict_line, load_etw_sidecar, sanitize_clean_room_token,
    write_atomic, EtwHardFaultsSidecar, RamReport, ETW_SIDECAR_FILE_NAME, REPORT_FILE_NAME,
};
use super::win32::{
    parse_system_process_info, parse_ws_changes_ex, parse_ws_ex_flags, sample_page_addresses,
    MonotonicU32, ProcessMemorySample, SystemProcessInformationHeader, WsChangeRaw, WsWatchState,
    BLOCK_BYTES, PAGE_BYTES, PRIVATE_MINUS_WS_PROXY_NOTE, SMALL_SPAN_FULL_THRESHOLD,
    WS_SAMPLE_STRIDE,
};
use super::workers::WorkerTracker;
use super::{parse_switches, run_isolated_tick_for_test, Switches};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ucl-ram-telemetry-test-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

struct DirCleanup(PathBuf);
impl Drop for DirCleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn system_process_info_abi_parser_and_u32_wraparound() {
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(std::mem::size_of::<SystemProcessInformationHeader>(), 0x100);
        assert_eq!(
            std::mem::offset_of!(SystemProcessInformationHeader, next_entry_offset),
            0x00
        );
        assert_eq!(
            std::mem::offset_of!(SystemProcessInformationHeader, working_set_private_size),
            0x08
        );
        assert_eq!(
            std::mem::offset_of!(SystemProcessInformationHeader, hard_fault_count),
            0x10
        );
        assert_eq!(
            std::mem::offset_of!(SystemProcessInformationHeader, unique_process_id),
            0x50
        );
        assert_eq!(
            std::mem::offset_of!(SystemProcessInformationHeader, working_set_size),
            0x90
        );
        assert_eq!(
            std::mem::offset_of!(SystemProcessInformationHeader, private_page_count),
            0xC8
        );
    }

    // Build a synthetic two-entry SystemProcessInformation buffer with unaligned padding between
    // records and confirm target PID extraction.
    let hdr_size = std::mem::size_of::<SystemProcessInformationHeader>();
    let stride = hdr_size + 24; // trailing thread/name slack
    let mut buf = vec![0u8; stride + hdr_size + 16];

    let first = SystemProcessInformationHeader {
        next_entry_offset: stride as u32,
        unique_process_id: 1001,
        hard_fault_count: 42,
        working_set_private_size: 16 << 20,
        working_set_size: 32 << 20,
        private_page_count: 64 << 20,
        page_fault_count: 500,
        ..Default::default()
    };
    let second = SystemProcessInformationHeader {
        next_entry_offset: 0,
        unique_process_id: 4242,
        hard_fault_count: 777,
        working_set_private_size: 128 << 20,
        working_set_size: 256 << 20,
        private_page_count: 512 << 20,
        page_fault_count: 9001,
        ..Default::default()
    };
    unsafe {
        std::ptr::write_unaligned(
            buf.as_mut_ptr() as *mut SystemProcessInformationHeader,
            first,
        );
        std::ptr::write_unaligned(
            buf.as_mut_ptr().add(stride) as *mut SystemProcessInformationHeader,
            second,
        );
    }

    let got = parse_system_process_info(&buf, 4242).expect("must find second entry");
    assert_eq!(got.pid, 4242);
    assert_eq!(got.hard_fault_count, 777);
    assert_eq!(got.working_set_private_bytes, Some(128 << 20));
    assert_eq!(got.working_set_bytes, 256 << 20);
    assert_eq!(got.private_commit_bytes, 512 << 20);
    assert_eq!(got.page_fault_count, 9001);
    assert!(parse_system_process_info(&buf, 9999).is_none());
    assert!(parse_system_process_info(&buf[..16], 1001).is_none());

    // Monotonic u32 wraparound across u32::MAX -> 0 -> 5.
    let mut ctr = MonotonicU32::new();
    assert_eq!(ctr.total_since_start(), None);
    assert_eq!(ctr.update(u32::MAX - 2), 0);
    assert_eq!(ctr.total_since_start(), Some(0));
    assert_eq!(ctr.process_total(), Some(u64::from(u32::MAX - 2)));
    assert_eq!(ctr.update(u32::MAX), 2);
    assert_eq!(ctr.update(0), 1);
    assert_eq!(ctr.update(5), 5);
    assert_eq!(ctr.total_since_start(), Some(8));
    assert_eq!(ctr.process_total(), Some(u64::from(u32::MAX - 2) + 8));
}

#[test]
fn live_pmc_ex2_and_proxy_labelling() {
    // Explicit proxy labelling check (platform-neutral).
    let synthetic = ProcessMemorySample::from_parts(
        100 << 20,
        120 << 20,
        350 << 20,
        Some(80 << 20),
        "pmc_ex2",
        Some(10 << 20),
        1234,
    );
    assert_eq!(synthetic.private_minus_ws_proxy_bytes, 250 << 20);
    assert_eq!(
        synthetic.private_minus_ws_proxy_note,
        PRIVATE_MINUS_WS_PROXY_NOTE
    );
    assert_eq!(synthetic.private_working_set_source, "pmc_ex2");

    // Live Windows query on current process.
    #[cfg(windows)]
    {
        let pid = super::win32::current_pid();
        let sp = super::win32::query_system_process_info(pid);
        let pmc = super::win32::query_current_process_memory(
            sp.and_then(|s| s.working_set_private_bytes),
        )
        .expect("K32GetProcessMemoryInfo must succeed for current process");
        assert!(pmc.working_set_bytes > 0);
        assert!(pmc.private_commit_bytes > 0);
        assert_eq!(pmc.private_minus_ws_proxy_note, PRIVATE_MINUS_WS_PROXY_NOTE);
        assert_eq!(
            pmc.private_minus_ws_proxy_bytes,
            pmc.private_commit_bytes.saturating_sub(pmc.working_set_bytes)
        );
        assert!(
            matches!(
                pmc.private_working_set_source,
                "pmc_ex2" | "sys_proc_info" | "unavailable"
            ),
            "unexpected source: {}",
            pmc.private_working_set_source
        );
        if pmc.private_working_set_source != "unavailable" {
            assert!(pmc.private_working_set_bytes.is_some());
        }
    }
}

#[test]
fn query_working_set_ex_bitfield_and_rotating_sampling() {
    // Bit 0 = Valid, bits 4..=14 = Win32Protection (e.g. PAGE_READWRITE = 0x04), bit 15 = Shared.
    let flags_valid_priv = 1usize | (0x04usize << 4);
    let st_priv = parse_ws_ex_flags(flags_valid_priv);
    assert!(st_priv.valid);
    assert!(!st_priv.shared);
    assert_eq!(st_priv.win32_protection, 0x04);

    let flags_valid_shared = 1usize | (0x02usize << 4) | (1usize << 15);
    let st_shared = parse_ws_ex_flags(flags_valid_shared);
    assert!(st_shared.valid);
    assert!(st_shared.shared);
    assert_eq!(st_shared.win32_protection, 0x02);

    let flags_invalid = 0x04usize << 4;
    let st_inv = parse_ws_ex_flags(flags_invalid);
    assert!(!st_inv.valid);
    assert!(!st_inv.shared);

    // Small span (< 64 KiB) MUST sample 1:1 regardless of stride or phase.
    let small_len = SMALL_SPAN_FULL_THRESHOLD - PAGE_BYTES; // 60 KiB = 15 pages
    let (small_addrs, small_stride) = sample_page_addresses(0x1000_0000, small_len, 7, WS_SAMPLE_STRIDE);
    assert_eq!(small_stride, 1);
    assert_eq!(small_addrs.len(), small_len / PAGE_BYTES);

    // Large span (256 KiB = 64 pages) rotating across all 16 phases visits EVERY page exactly once.
    let large_base = 0x2000_0000usize;
    let large_len = 256 << 10;
    let mut visited = HashSet::new();
    for phase in 0..WS_SAMPLE_STRIDE {
        let (addrs, stride) = sample_page_addresses(large_base, large_len, phase, WS_SAMPLE_STRIDE);
        assert_eq!(stride, WS_SAMPLE_STRIDE);
        assert_eq!(addrs.len(), 4);
        for a in addrs {
            assert!(visited.insert(a), "duplicate page sampled across phases: {a:#x}");
        }
    }
    assert_eq!(visited.len(), large_len / PAGE_BYTES);

    // Live Windows QueryWorkingSetEx check on a freshly touched 64 KiB allocation.
    #[cfg(windows)]
    {
        let mut buf = vec![0x5Au8; 128 << 10];
        for i in (0..buf.len()).step_by(PAGE_BYTES) {
            buf[i] = (i & 0xFF) as u8;
        }
        let base = buf.as_ptr() as usize;
        let sample = super::win32::query_working_set_ex_ranges(
            &[(base, buf.len())],
            0,
            WS_SAMPLE_STRIDE,
        );
        assert!(sample.sampled_pages > 0);
        assert!(sample.valid_pages > 0);
        assert!(sample.estimated_resident_bytes > 0);
        assert!(sample.estimated_resident_bytes <= buf.len() as u64);
        assert!(!sample.valid_page_vas.is_empty());
        drop(buf);
    }
}

#[test]
fn ws_watch_sentinel_lost_events_and_coverage_ratio() {
    // Batch with 3 observed faults followed by an overflow sentinel (FaultingPc == 0, FaultingVa == 17 lost).
    let raw = [
        WsChangeRaw {
            faulting_pc: 0x7FF7_0001,
            faulting_va: 0x1000_1234,
            thread_id: 10,
            flags: 0,
        },
        WsChangeRaw {
            faulting_pc: 0x7FF7_0002,
            faulting_va: 0x1000_2500,
            thread_id: 10,
            flags: 0,
        },
        WsChangeRaw {
            faulting_pc: 0x7FF7_0003,
            faulting_va: 0x1000_3FFF,
            thread_id: 11,
            flags: 0,
        },
        WsChangeRaw {
            faulting_pc: 0,
            faulting_va: 17, // overflow sentinel: 17 lost events
            thread_id: 0,
            flags: 0,
        },
        // Trailing garbage after sentinel must be ignored.
        WsChangeRaw {
            faulting_pc: 0x7FF7_DEAD,
            faulting_va: 0x9999_0000,
            thread_id: 99,
            flags: 0,
        },
    ];
    let batch = parse_ws_changes_ex(&raw);
    assert_eq!(batch.events.len(), 3);
    assert_eq!(batch.events[0].0, 0x1000_1000);
    assert_eq!(batch.events[1].0, 0x1000_2000);
    assert_eq!(batch.events[2].0, 0x1000_3000);
    assert!(batch.overflow);
    assert_eq!(batch.lost_events, 17);

    // Normal clean batch terminated by (0, 0).
    let clean = parse_ws_changes_ex(&[
        WsChangeRaw {
            faulting_pc: 0x7FF7_1000,
            faulting_va: 0x2000_0000,
            thread_id: 1,
            flags: 0,
        },
        WsChangeRaw::default(),
    ]);
    assert_eq!(clean.events.len(), 1);
    assert!(!clean.overflow);
    assert_eq!(clean.lost_events, 0);

    let mut st = WsWatchState::new();
    assert_eq!(st.coverage_ratio(), None, "unavailable WS-watch must report None");
    st.available = true;
    assert_eq!(st.coverage_ratio(), Some(1.0));
    st.record_batch(&batch); // 3 observed, 17 lost, 1 overflow poll
    st.record_batch(&clean); // +1 observed, +0 lost
    assert_eq!(st.observed_events, 4);
    assert_eq!(st.lost_events, 17);
    assert_eq!(st.overflow_polls, 1);
    let ratio = st.coverage_ratio().expect("coverage ratio");
    assert!((ratio - (4.0 / 21.0)).abs() < 1e-9);
}

#[test]
fn known_resident_tracker_generation_state_machine() {
    let mut tracker = KnownResidentTracker::new();
    let blk = 0x5000_0000usize;
    let p0 = blk;
    let p1 = blk + PAGE_BYTES;
    let p2 = blk + 2 * PAGE_BYTES;

    // 1. Sequential first-touch of distinct pages in the same 64 KiB block must ALL be
    //    classified as InitialWsAddition (no false-positive refaults!).
    assert_eq!(tracker.classify_ws_addition(p0), WsFaultKind::InitialWsAddition);
    assert_eq!(tracker.classify_ws_addition(p1), WsFaultKind::InitialWsAddition);

    // 2. Re-faulting p0 in the SAME generation after it was already resident IS an evicted refault.
    assert_eq!(
        tracker.classify_ws_addition(p0),
        WsFaultKind::EvictedRefaultKnownResident
    );

    // 3. QueryWorkingSetEx observing p2 resident makes a subsequent WS addition of p2 an evicted refault.
    tracker.note_resident_pages(&[p2]);
    assert_eq!(
        tracker.classify_ws_addition(p2),
        WsFaultKind::EvictedRefaultKnownResident
    );

    // 4. `memory_changes` invalidation over [blk, blk + 64 KiB) bumps the block generation and
    //    resets residency so fresh allocations at the reused VA start as InitialWsAddition again.
    let gen_before = tracker.block_generation(p0).unwrap();
    tracker.invalidate_ranges(Some(&[(blk, blk + BLOCK_BYTES)]));
    assert_eq!(tracker.block_generation(p0), Some(gen_before + 1));
    assert_eq!(tracker.classify_ws_addition(p0), WsFaultKind::InitialWsAddition);
    assert_eq!(
        tracker.classify_ws_addition(p0),
        WsFaultKind::EvictedRefaultKnownResident
    );

    // 5. Dropped change history (`None`) bumps global generation and clears all tracked blocks.
    let global_before = tracker.global_generation();
    tracker.invalidate_ranges(None);
    assert_eq!(tracker.global_generation(), global_before + 1);
    assert_eq!(tracker.classify_ws_addition(p0), WsFaultKind::InitialWsAddition);
}

#[test]
fn disjoint_alias_once_attribution_and_other_commit_pct() {
    // Construct overlapping aliases across UMA committed, sparse CPU copy, UMA aperture,
    // kernelx buckets, and XMem hook, plus an unclaimed private heap and mapped DXCache region.
    let regions = vec![
        VaRegionInput {
            base: 0x1000_0000,
            alloc_base: 0x1000_0000,
            size: 10 << 20, // 10 MiB private
            is_commit: true,
            kind: VaKind::Private,
            protect: 0x04,
        },
        VaRegionInput {
            base: 0x2000_0000,
            alloc_base: 0x2000_0000,
            size: 10 << 20, // 10 MiB private (8 MiB XMem + 2 MiB unclaimed other)
            is_commit: true,
            kind: VaKind::Private,
            protect: 0x04,
        },
        VaRegionInput {
            base: 0x3000_0000,
            alloc_base: 0x3000_0000,
            size: 4 << 20, // 4 MiB mapped DXCache
            is_commit: true,
            kind: VaKind::Mapped,
            protect: 0x02,
        },
        VaRegionInput {
            base: 0x4000_0000,
            alloc_base: 0x4000_0000,
            size: 6 << 20, // 6 MiB image
            is_commit: true,
            kind: VaKind::Image,
            protect: 0x20,
        },
    ];

    // Intentional alias: `sparse_cpu_copy` and `uma_aperture` and `kernelx_gpu_fallback` ALL
    // overlap the first 6 MiB of [0x1000_0000, 0x10A0_0000) which belongs to `uma_committed`.
    let known = KnownOwnerRanges {
        uma_committed: vec![(0x1000_0000, 6 << 20)],
        sparse_cpu_copy: vec![(0x1000_0000, 10 << 20)], // overlaps 6 MiB with uma_committed -> must get only 4 MiB!
        uma_aperture: vec![(0x1000_0000, 10 << 20)],    // fully shadowed -> 0 MiB
        kernelx_gpu_fallback: vec![(0x1000_0000, 10 << 20)], // fully shadowed -> 0 MiB
        kernelx_cpu_plain: Vec::new(),
        kernelx_phys_pool: Vec::new(),
        title_xmem_hook: vec![(0x2000_0000, 8 << 20)],
    };
    let mut dxcache_bases = HashSet::new();
    dxcache_bases.insert(0x3000_0000);

    let part = partition_va_regions(&regions, &known, &dxcache_bases);
    assert_eq!(part.va_commit_private_bytes, 20 << 20);
    assert_eq!(part.committed_by_owner[OwnerId::UmaCommitted as usize], 6 << 20);
    assert_eq!(part.committed_by_owner[OwnerId::SparseCpuCopy as usize], 4 << 20);
    assert_eq!(part.committed_by_owner[OwnerId::UmaOtherAperture as usize], 0);
    assert_eq!(part.committed_by_owner[OwnerId::KernelxGpuFallback as usize], 0);
    assert_eq!(part.committed_by_owner[OwnerId::TitleXmemHook as usize], 8 << 20);
    assert_eq!(part.committed_by_owner[OwnerId::DriverOrHeapOther as usize], 2 << 20);
    assert_eq!(part.committed_by_owner[OwnerId::MappedNvDxcache as usize], 4 << 20);
    assert_eq!(part.committed_by_owner[OwnerId::ImageModules as usize], 6 << 20);

    // Strict conservation: sum of all private owners == va_commit_private_bytes (alias counted once!).
    let private_sum = [
        OwnerId::UmaCommitted,
        OwnerId::SparseCpuCopy,
        OwnerId::UmaOtherAperture,
        OwnerId::KernelxGpuFallback,
        OwnerId::KernelxCpuPlain,
        OwnerId::KernelxPhysPool,
        OwnerId::TitleXmemHook,
        OwnerId::DriverOrHeapOther,
    ]
    .iter()
    .map(|&o| part.committed_by_owner[o as usize])
    .sum::<u64>();
    assert_eq!(private_sum, part.va_commit_private_bytes);

    // 2 MiB other / 20 MiB private == 10.0%.
    let pct = part.other_commit_pct().expect("other_commit_pct");
    assert!((pct - 10.0).abs() < 1e-9);

    // Interval lookup agrees with precedence.
    assert_eq!(part.intervals.owner_of(0x1000_1000), OwnerId::UmaCommitted);
    assert_eq!(part.intervals.owner_of(0x1070_0000), OwnerId::SparseCpuCopy);
    assert_eq!(part.intervals.owner_of(0x2010_0000), OwnerId::TitleXmemHook);
    assert_eq!(part.intervals.owner_of(0x2090_0000), OwnerId::DriverOrHeapOther);
    assert_eq!(part.intervals.owner_of(0x3000_4000), OwnerId::MappedNvDxcache);
}

#[test]
fn idle_and_gpu_duplicated_intersection_with_honest_nulls() {
    let b0 = 0x6000_0000usize;
    let b1 = b0 + BLOCK_BYTES;
    let b2 = b1 + BLOCK_BYTES;
    let b3 = b2 + BLOCK_BYTES;

    let res_blocks = vec![
        (b0, BLOCK_BYTES as u64), // hot (written 2 s ago), GPU-duplicated
        (b1, BLOCK_BYTES as u64), // idle 20 s, GPU-duplicated
        (b2, BLOCK_BYTES as u64), // idle 90 s (never written, uptime = 90 s), GPU-duplicated (half-block)
        (b3, BLOCK_BYTES as u64), // idle 90 s, NOT GPU-duplicated
    ];
    let mut writes = BTreeMap::new();
    let now_ms = 90_000u64;
    let uptime_ms = 90_000u64;
    writes.insert(b0, now_ms - 2_000);
    writes.insert(b1, now_ms - 20_000);

    // GPU-duplicated spans cover b0 (full), b1 (full), and the first half of b2.
    let gpu_dup = vec![(b0, b2 + BLOCK_BYTES / 2)];

    let got = compute_owner_idle_dup(
        OwnerId::SparseCpuCopy,
        true,
        &res_blocks,
        &writes,
        &gpu_dup,
        now_ms,
        uptime_ms,
    );
    assert_eq!(
        got,
        OwnerIdleDup {
            idle_10s_bytes: Some(3 * BLOCK_BYTES as u64), // b1 + b2 + b3
            idle_60s_bytes: Some(2 * BLOCK_BYTES as u64), // b2 + b3
            gpu_duplicated_bytes: Some(2 * BLOCK_BYTES as u64 + (BLOCK_BYTES as u64) / 2), // b0 + b1 + half b2
            reclaimable_idle_10s_gpu_dup_bytes: Some(BLOCK_BYTES as u64 + (BLOCK_BYTES as u64) / 2), // b1 + half b2
            reclaimable_idle_60s_gpu_dup_bytes: Some((BLOCK_BYTES as u64) / 2), // half b2
        }
    );

    // Untracked owner (e.g. DriverOrHeapOther or KernelxCpuPlain) MUST return honest `None` for idle!
    let untracked = compute_owner_idle_dup(
        OwnerId::DriverOrHeapOther,
        true,
        &res_blocks,
        &writes,
        &gpu_dup,
        now_ms,
        uptime_ms,
    );
    assert_eq!(untracked, OwnerIdleDup::default());

    let cpu_plain = compute_owner_idle_dup(
        OwnerId::KernelxCpuPlain,
        true,
        &res_blocks,
        &writes,
        &gpu_dup,
        now_ms,
        uptime_ms,
    );
    assert_eq!(cpu_plain.idle_10s_bytes, None);
    assert_eq!(cpu_plain.idle_60s_bytes, None);
    assert_eq!(cpu_plain.reclaimable_idle_10s_gpu_dup_bytes, None);
    assert_eq!(cpu_plain.reclaimable_idle_60s_gpu_dup_bytes, None);
}

#[test]
fn worker_concurrent_sum_peak_distinguishes_overlapping_vs_sequential() {
    let sample = |ws_mb: u64, pws_mb: u64, commit_mb: u64| {
        ProcessMemorySample::from_parts(
            ws_mb << 20,
            ws_mb << 20,
            commit_mb << 20,
            Some(pws_mb << 20),
            "pmc_ex2",
            None,
            0,
        )
    };

    let mut tracker = WorkerTracker::new();
    // Workers 101 and 102 run simultaneously: 300 MiB + 450 MiB = 750 MiB concurrent peak.
    tracker.on_spawn(101, "compute");
    tracker.on_spawn(102, "compute");
    tracker.record_poll_samples(&[(101, sample(300, 280, 400)), (102, sample(450, 420, 500))]);
    // Worker 101 shrinks then exits; worker 102 exits.
    tracker.on_exit(101, Some(sample(100, 90, 200)));
    tracker.on_exit(102, None);

    // Worker 103 runs sequentially AFTER 101 & 102 exited: 500 MiB alone (< 750 MiB concurrent peak).
    tracker.on_spawn(103, "graphics");
    tracker.record_poll_samples(&[(103, sample(500, 480, 600))]);
    tracker.on_exit(103, None);

    let snap = tracker.snapshot();
    assert_eq!(snap.total_spawned, 3);
    assert_eq!(snap.active_count, 0);
    assert_eq!(snap.concurrent_peak_count, 2);
    assert_eq!(snap.max_single_worker_peak_ws_bytes, Some(500 << 20));
    assert_eq!(snap.concurrent_peak_working_set_bytes, Some(750 << 20));
    assert_eq!(snap.concurrent_peak_private_ws_bytes, Some(700 << 20));
    assert_eq!(snap.concurrent_peak_commit_bytes, Some(900 << 20));
    // Sum of individual peaks = 300 + 450 + 500 = 1250 MiB (distinct from simultaneous 750 MiB peak).
    assert_eq!(snap.sum_of_worker_peaks_ws_bytes, Some(1250 << 20));
}

#[test]
fn switch_precedence_and_atomic_json_roundtrip_with_etw_sidecar() {
    // Default OFF when master and all items are unset.
    let off = parse_switches(None, [None; 7]);
    assert_eq!(off, Switches::all_off());
    assert!(!off.any_enabled());

    // Master=1 enables all items, with per-item overrides disabling specific items.
    let mut items = [None; 7];
    items[2] = Some("0"); // VA_WALK=0
    items[5] = Some("false"); // WORKERS=false
    let m_on = parse_switches(Some("1"), items);
    assert!(m_on.paging);
    assert!(m_on.resident);
    assert!(!m_on.va_walk);
    assert!(m_on.ws_watch);
    assert!(m_on.idle_dup);
    assert!(!m_on.workers);
    assert!(m_on.dxcache);

    // Master=0 forces ALL items OFF even if an item env var is set to 1.
    let mut forced = [None; 7];
    forced[0] = Some("1");
    forced[3] = Some("true");
    let m_off = parse_switches(Some("0"), forced);
    assert_eq!(m_off, Switches::all_off());

    // Master unset + individual opt-in enables ONLY that item.
    let mut single = [None; 7];
    single[0] = Some("on");
    let s_only = parse_switches(None, single);
    assert!(s_only.paging);
    assert!(!s_only.resident);
    assert!(!s_only.va_walk);
    assert!(s_only.any_enabled());

    // Atomic JSON roundtrip + optional ETW sidecar merge.
    let dir = temp_test_dir("roundtrip");
    let _cleanup = DirCleanup(dir.clone());
    let sidecar = EtwHardFaultsSidecar {
        status: "captured".to_string(),
        root_pid: Some(1234),
        tracked_pids_count: Some(3),
        duration_s: Some(120.5),
        total_hard_faults: Some(420),
        pagefile_hard_faults: Some(12),
        file_backed_hard_faults: Some(380),
        nv_dxcache_hard_faults: Some(25),
        unresolved_hard_faults: Some(3),
        steady_after_60s_pagefile_hard_faults: Some(0),
        steady_after_60s_file_backed_hard_faults: Some(40),
        note: Some("clean_capture".to_string()),
    };
    let sidecar_path = dir.join(ETW_SIDECAR_FILE_NAME);
    std::fs::write(&sidecar_path, serde_json::to_string_pretty(&sidecar).unwrap()).unwrap();
    let loaded_etw = load_etw_sidecar(&dir).expect("load etw sidecar");
    assert_eq!(loaded_etw, sidecar);

    let report = RamReport {
        version: 1,
        reason: "test_roundtrip".to_string(),
        uptime_s: 120.5,
        switches: m_on,
        etw_hardfaults: Some(loaded_etw),
        ..RamReport::default()
    };
    let report_path = dir.join(REPORT_FILE_NAME);
    write_atomic(&report_path, &report).expect("atomic write");
    let raw_json = std::fs::read_to_string(&report_path).expect("read written json");
    let parsed: RamReport = serde_json::from_str(&raw_json).expect("deserialize RamReport");
    assert_eq!(parsed, report);
    // Verify unknown/unrun fields serialize as JSON `null`.
    assert!(raw_json.contains("\"translation_cache_bytes\": null"));
}

#[test]
fn telemetry_tick_does_not_initialize_uma() {
    let dir = temp_test_dir("no-uma-init");
    let _cleanup = DirCleanup(dir.clone());
    let uma_before = crate::gpu::uma::existing().is_some();
    let report = run_isolated_tick_for_test(&dir);
    let uma_after = crate::gpu::uma::existing().is_some();
    assert_eq!(
        uma_before, uma_after,
        "Step 0 telemetry tick MUST NEVER lazily initialize UMA"
    );
    // In an isolated unit-test run without prior UMA init, UMA remains uninitialized.
    if !uma_before {
        assert!(crate::gpu::uma::existing().is_none());
    }
    assert_eq!(report.version, 1);
    assert_eq!(report.subcounts.translation_cache_bytes, None);
}

#[test]
fn privacy_sanitization_strips_paths_and_emits_clean_room_outputs() {
    // Direct token sanitizer checks.
    assert_eq!(
        sanitize_clean_room_token(r"C:\Users\u\AppData\Local\NVIDIA\DXCache\0001.toc"),
        "redacted"
    );
    assert_eq!(
        sanitize_clean_room_token(r"\Device\HarddiskVolume3\dir\bin.exe"),
        "redacted"
    );
    assert_eq!(sanitize_clean_room_token("/tmp/dir/run"), "redacted");
    assert_eq!(sanitize_clean_room_token("skipped_not_elevated"), "skipped_not_elevated");

    // Malformed ETW sidecar carrying a raw Windows path in `status`/`note` MUST be redacted on load.
    let dir = temp_test_dir("privacy");
    let _cleanup = DirCleanup(dir.clone());
    let bad_sidecar = r#"{
        "status": "C:\\Users\\u\\AppData\\Local\\NVIDIA\\DXCache\\0002.bin",
        "note": "D:\\tmp\\tool.exe",
        "pagefile_hard_faults": 0
    }"#;
    std::fs::write(dir.join(ETW_SIDECAR_FILE_NAME), bad_sidecar).unwrap();
    let sanitized = load_etw_sidecar(&dir).expect("load sanitized sidecar");
    assert_eq!(sanitized.status, "redacted");
    assert_eq!(sanitized.note.as_deref(), Some("redacted"));

    // End-to-end check on full tick report + 1 Hz log + verdict line.
    let report = run_isolated_tick_for_test(&dir);
    let json = serde_json::to_string_pretty(&report).unwrap();
    let line_1hz = format_1hz_line(&report);
    let verdict = format_verdict_line(&report);

    for output in [&json, &line_1hz, &verdict] {
        let lower = output.to_ascii_lowercase();
        assert!(!lower.contains("appdata"), "privacy leak (appdata) in output");
        assert!(!lower.contains("\\users\\"), "privacy leak (\\users\\) in output");
        assert!(!lower.contains("dxcache\\"), "privacy leak (dxcache\\) in output");
        assert!(!lower.contains(".exe"), "privacy leak (.exe) in output");
        assert!(!lower.contains("c:\\"), "privacy leak (c:\\) in output");
        assert!(!lower.contains("d:\\"), "privacy leak (d:\\) in output");
    }
    assert!(line_1hz.contains(PRIVATE_MINUS_WS_PROXY_NOTE));
    assert!(verdict.contains(PRIVATE_MINUS_WS_PROXY_NOTE));
}

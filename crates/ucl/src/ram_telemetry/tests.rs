#![cfg(feature = "t-core-host")]
//! Unit tests for Step 0 RAM telemetry (`ram-only-no-paging`).

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

use super::idle_dup::{compute_owner_idle_dup, OwnerIdleDup};
use super::ledger::{
    partition_va_regions, D3d12TrackedHeaps, KnownOwnerRanges, KnownResidentTracker, OwnerId,
    VaKind, VaRegionInput, WsFaultKind, VA_ACCOUNTING_NOTE,
};
use super::report::{
    format_1hz_line, format_verdict_line, load_etw_sidecar, sanitize_clean_room_token,
    write_atomic, EtwHardFaultsSidecar, RamReport, RunIdentity, DRIVER_OR_HEAP_SPLIT_NOTE,
    ETW_SIDECAR_FILE_NAME, ETW_SIDECAR_START_SKEW_S, REPORT_FILE_NAME,
};
use super::win32::{
    is_driver_nocache_or_wc_protect, next_ws_watch_sleep_ms, parse_system_process_info,
    parse_ws_changes_ex, parse_ws_ex_flags, sample_page_addresses, MonotonicU32,
    ProcessMemorySample, SystemProcessInformationHeader, WsChangeRaw, WsWatchState, BLOCK_BYTES,
    DEFAULT_WS_WATCH_ENTRIES, PAGE_BYTES, PRIVATE_MINUS_WS_PROXY_NOTE, SMALL_SPAN_FULL_THRESHOLD,
    WS_SAMPLE_STRIDE, WS_WATCH_ACTIVE_POLL_MS, WS_WATCH_IDLE_POLL_MS, WS_WATCH_MIN_POLL_MS,
};
use super::workers::WorkerTracker;
use super::{
    parse_switches, resolve_run_id, resolve_run_identity, run_isolated_tick_for_test, Switches,
};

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
fn system_thread_states_follow_their_process_header() {
    use super::win32::{parse_system_thread_states, SystemThreadState};
    let hdr_size = std::mem::size_of::<SystemProcessInformationHeader>();
    let hdr = SystemProcessInformationHeader {
        number_of_threads: 2,
        unique_process_id: 4242,
        ..Default::default()
    };
    let mut buf = vec![0u8; hdr_size + 2 * 0x50];
    unsafe { std::ptr::write_unaligned(buf.as_mut_ptr() as *mut SystemProcessInformationHeader, hdr) };
    for (i, fields) in [[11u32, 0, 12, 8, 700, 1], [12, 0, 15, 15, 9, 5]].iter().enumerate() {
        for (j, v) in fields.iter().enumerate() {
            let at = hdr_size + i * 0x50 + 0x30 + j * 4;
            buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    let ready = SystemThreadState { tid: 11, priority: 12, base_priority: 8, context_switches: 700, state: 1 };
    let waiting = SystemThreadState { tid: 12, priority: 15, base_priority: 15, context_switches: 9, state: 5 };
    assert_eq!(parse_system_thread_states(&buf, 4242), [ready, waiting]);
    // A record cut off by the end of the buffer is left out.
    assert_eq!(parse_system_thread_states(&buf[..buf.len() - 1], 4242), [ready]);
    assert!(parse_system_thread_states(&buf, 1).is_empty());

    #[cfg(windows)]
    {
        let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        let live = super::win32::query_system_thread_states(super::win32::current_pid());
        assert!(live.iter().any(|t| t.tid == me && t.state == 2), "{live:?}");
    }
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
            None,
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

    let part = partition_va_regions(&regions, &known, &dxcache_bases, None);
    assert_eq!(part.va_commit_private_bytes, 20 << 20);
    assert_eq!(part.va_mapped_bytes, 4 << 20);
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
    let b4 = b3 + BLOCK_BYTES;

    let res_blocks = vec![
        (b0, BLOCK_BYTES as u64), // hot (written 2 s ago), GPU-duplicated
        (b1, BLOCK_BYTES as u64), // idle 20 s, GPU-duplicated
        (b2, BLOCK_BYTES as u64), // idle 90 s (written at t=0), GPU-duplicated (half-block)
        (b3, BLOCK_BYTES as u64), // idle 90 s (written at t=0), NOT GPU-duplicated
        (b4, BLOCK_BYTES as u64), // no observed write (must NOT substitute process uptime)
    ];
    let mut writes = BTreeMap::new();
    let now_ms = 90_000u64;
    let uptime_ms = 90_000u64;
    writes.insert(b0, now_ms - 2_000);
    writes.insert(b1, now_ms - 20_000);
    writes.insert(b2, 0);
    writes.insert(b3, 0);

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
            idle_10s_bytes: Some(3 * BLOCK_BYTES as u64), // b1 + b2 + b3 (NOT b4!)
            idle_60s_bytes: Some(2 * BLOCK_BYTES as u64), // b2 + b3 (NOT b4!)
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
    let identity = RunIdentity {
        run_id: "run-roundtrip-1234".to_string(),
        pid: 1234,
        started_at_unix_s: 1_700_000_100,
        require_run_id: false,
    };
    let sidecar = EtwHardFaultsSidecar {
        status: "captured".to_string(),
        run_id: Some(identity.run_id.clone()),
        target_pid: Some(identity.pid),
        started_at_unix_s: Some(identity.started_at_unix_s),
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
    let loaded_etw = load_etw_sidecar(&dir, &identity).expect("load etw sidecar");
    assert_eq!(loaded_etw, sidecar);

    let report = RamReport {
        version: 1,
        run_id: identity.run_id,
        pid: identity.pid,
        started_at_unix_s: identity.started_at_unix_s,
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
    assert_eq!(report.pid, std::process::id());
    assert!(!report.run_id.is_empty());
    assert!(report.started_at_unix_s > 0);
    assert_eq!(report.attribution.va_accounting_note, VA_ACCOUNTING_NOTE);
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

    // Run ID resolution sanitizes untrusted env values and falls back cleanly on paths.
    assert_eq!(
        resolve_run_id(Some("custom-run-01"), 4242, 1_700_000_100, 99),
        "custom-run-01"
    );
    let fallback_id = resolve_run_id(Some(r"C:\Users\u\bad.exe"), 4242, 1_700_000_100, 99);
    assert!(fallback_id.starts_with("run-4242-1700000100-"));

    // Malformed ETW sidecar carrying a raw Windows path in `status`/`note` MUST be redacted on load.
    let dir = temp_test_dir("privacy");
    let _cleanup = DirCleanup(dir.clone());
    let identity = RunIdentity {
        run_id: "run-privacy-4242".to_string(),
        pid: 4242,
        started_at_unix_s: 1_700_000_100,
        require_run_id: false,
    };
    let bad_sidecar = r#"{
        "status": "C:\\Users\\u\\AppData\\Local\\NVIDIA\\DXCache\\0002.bin",
        "run_id": "run-privacy-4242",
        "target_pid": 4242,
        "started_at_unix_s": 1700000100,
        "note": "D:\\tmp\\tool.exe",
        "pagefile_hard_faults": 0
    }"#;
    std::fs::write(dir.join(ETW_SIDECAR_FILE_NAME), bad_sidecar).unwrap();
    let sanitized = load_etw_sidecar(&dir, &identity).expect("load sanitized sidecar");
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

#[test]
fn atomic_report_writer_preserves_last_good_on_failure_and_overwrites_cleanly() {
    let dir = temp_test_dir("atomic-preserve");
    let _cleanup = DirCleanup(dir.clone());
    let report_path = dir.join(REPORT_FILE_NAME);

    let initial = RamReport {
        version: 1,
        run_id: "run-atomic-1".to_string(),
        pid: 1001,
        started_at_unix_s: 1_700_000_100,
        reason: "initial_good".to_string(),
        uptime_s: 10.0,
        ..RamReport::default()
    };
    write_atomic(&report_path, &initial).expect("initial atomic write");
    let parsed_initial: RamReport =
        serde_json::from_str(&std::fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(parsed_initial, initial);

    // Normal atomic overwrite replaces the previous report cleanly.
    let updated = RamReport {
        reason: "updated_good".to_string(),
        uptime_s: 25.0,
        ..initial.clone()
    };
    write_atomic(&report_path, &updated).expect("normal atomic overwrite");
    let parsed_updated: RamReport =
        serde_json::from_str(&std::fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(parsed_updated, updated);

    // Replacement failure MUST preserve the last-good report untouched and clean up only the temp file.
    #[cfg(windows)]
    {
        struct ClearReadOnly(PathBuf);
        impl Drop for ClearReadOnly {
            fn drop(&mut self) {
                if let Ok(meta) = std::fs::metadata(&self.0) {
                    let mut perms = meta.permissions();
                    perms.set_readonly(false);
                    let _ = std::fs::set_permissions(&self.0, perms);
                }
            }
        }

        let mut perms = std::fs::metadata(&report_path)
            .expect("metadata")
            .permissions();
        perms.set_readonly(true);
        std::fs::set_permissions(&report_path, perms).expect("set read-only");
        let guard = ClearReadOnly(report_path.clone());

        let failing = RamReport {
            reason: "should_not_replace".to_string(),
            uptime_s: 99.0,
            ..updated.clone()
        };
        let err = write_atomic(&report_path, &failing);
        assert!(
            err.is_err(),
            "atomic replacement of a read-only target must fail on Windows"
        );

        let preserved: RamReport =
            serde_json::from_str(&std::fs::read_to_string(&report_path).expect("still exists"))
                .expect("still valid json");
        assert_eq!(preserved, updated);

        let remaining: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(remaining, vec![REPORT_FILE_NAME.to_string()]);

        drop(guard);

        write_atomic(&report_path, &failing).expect("overwrite after clearing read-only");
        let parsed_after: RamReport =
            serde_json::from_str(&std::fs::read_to_string(&report_path).unwrap()).unwrap();
        assert_eq!(parsed_after, failing);
    }

    #[cfg(not(windows))]
    {
        let dir_target = dir.join("dir-target");
        std::fs::create_dir(&dir_target).unwrap();
        assert!(write_atomic(&dir_target, &updated).is_err());
        assert!(dir_target.is_dir());
    }
}

#[test]
fn etw_sidecar_validation_rejects_stale_and_foreign_runs() {
    let dir = temp_test_dir("etw-validate");
    let _cleanup = DirCleanup(dir.clone());
    let sidecar_path = dir.join(ETW_SIDECAR_FILE_NAME);

    let expected = RunIdentity {
        run_id: "run-4242-1700000500-0".to_string(),
        pid: 4242,
        started_at_unix_s: 1_700_000_500,
        require_run_id: false,
    };
    let base_sidecar = EtwHardFaultsSidecar {
        status: "captured".to_string(),
        run_id: Some(expected.run_id.clone()),
        target_pid: Some(expected.pid),
        started_at_unix_s: Some(expected.started_at_unix_s),
        root_pid: Some(expected.pid),
        pagefile_hard_faults: Some(7),
        ..EtwHardFaultsSidecar::default()
    };

    let write_and_load = |sc: &EtwHardFaultsSidecar| {
        std::fs::write(&sidecar_path, serde_json::to_string_pretty(sc).unwrap()).unwrap();
        load_etw_sidecar(&dir, &expected)
    };

    // 1. Exact matching pid + run_id + timestamp is accepted.
    let ok = write_and_load(&base_sidecar).expect("matching sidecar must load");
    assert_eq!(ok.pagefile_hard_faults, Some(7));

    // 2. Absent run_id with matching pid and timestamp within 60 s skew is accepted.
    let no_run_id_skew_ok = EtwHardFaultsSidecar {
        run_id: None,
        started_at_unix_s: Some(expected.started_at_unix_s - ETW_SIDECAR_START_SKEW_S),
        ..base_sidecar.clone()
    };
    assert!(write_and_load(&no_run_id_skew_ok).is_some());

    // 3. Mismatched target_pid is rejected even if run_id matches.
    let wrong_pid = EtwHardFaultsSidecar {
        target_pid: Some(9999),
        ..base_sidecar.clone()
    };
    assert!(write_and_load(&wrong_pid).is_none());

    // 4. Missing target_pid is rejected.
    let missing_pid = EtwHardFaultsSidecar {
        target_pid: None,
        ..base_sidecar.clone()
    };
    assert!(write_and_load(&missing_pid).is_none());

    // 5. Mismatched run_id is rejected even if target_pid matches.
    let wrong_run_id = EtwHardFaultsSidecar {
        run_id: Some("run-other-4242".to_string()),
        ..base_sidecar.clone()
    };
    assert!(write_and_load(&wrong_run_id).is_none());

    // 6. Empty/whitespace run_id is rejected.
    let blank_run_id = EtwHardFaultsSidecar {
        run_id: Some("   ".to_string()),
        ..base_sidecar.clone()
    };
    assert!(write_and_load(&blank_run_id).is_none());

    // 7. Stale timestamp older than process start minus 60 s skew is rejected.
    let stale_ts = EtwHardFaultsSidecar {
        started_at_unix_s: Some(expected.started_at_unix_s - ETW_SIDECAR_START_SKEW_S - 1),
        ..base_sidecar.clone()
    };
    assert!(write_and_load(&stale_ts).is_none());

    // 8. Missing timestamp is rejected.
    let missing_ts = EtwHardFaultsSidecar {
        started_at_unix_s: None,
        ..base_sidecar
    };
    assert!(write_and_load(&missing_ts).is_none());
}

#[test]
fn gfx_records_queued_bytes_add_before_send_and_rollback_on_failure() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    use crate::hle::d3d12x::gfx_records::{note_dequeued_bytes, send_with_queued_bytes};

    // 1. Add-before-send + consumer dequeue returns to exact zero.
    let queued = Arc::new(AtomicU64::new(0));
    let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
    assert!(send_with_queued_bytes(&tx, vec![1u8; 128], &queued, true));
    assert_eq!(queued.load(Ordering::Relaxed), 128);
    assert!(send_with_queued_bytes(&tx, vec![2u8; 256], &queued, true));
    assert_eq!(queued.load(Ordering::Relaxed), 384);

    let p1 = rx.recv().unwrap();
    note_dequeued_bytes(p1.len() as u64, &queued, true);
    assert_eq!(queued.load(Ordering::Relaxed), 256);
    let p2 = rx.recv().unwrap();
    note_dequeued_bytes(p2.len() as u64, &queued, true);
    assert_eq!(queued.load(Ordering::Relaxed), 0);

    // 2. Rollback on send failure (disconnected receiver) never overcounts.
    drop(rx);
    assert!(!send_with_queued_bytes(&tx, vec![3u8; 512], &queued, true));
    assert_eq!(queued.load(Ordering::Relaxed), 0);

    // 3. Saturating subtraction prevents underflow on extra dequeue calls.
    note_dequeued_bytes(999, &queued, true);
    assert_eq!(queued.load(Ordering::Relaxed), 0);

    // 4. Disabled tracking (`track = false`) performs zero counter mutations.
    let (tx_off, rx_off) = std::sync::mpsc::channel::<Vec<u8>>();
    assert!(send_with_queued_bytes(&tx_off, vec![4u8; 64], &queued, false));
    assert_eq!(queued.load(Ordering::Relaxed), 0);
    let p_off = rx_off.recv().unwrap();
    note_dequeued_bytes(p_off.len() as u64, &queued, false);
    assert_eq!(queued.load(Ordering::Relaxed), 0);
    drop(rx_off);
    assert!(!send_with_queued_bytes(&tx_off, vec![5u8; 64], &queued, false));
    assert_eq!(queued.load(Ordering::Relaxed), 0);

    // 5. Fast concurrent consumer cannot race ahead of producer add.
    let (tx_conc, rx_conc) = std::sync::mpsc::channel::<Vec<u8>>();
    let q_cons = Arc::clone(&queued);
    let consumer = std::thread::spawn(move || {
        let mut count = 0usize;
        for payload in rx_conc.iter() {
            note_dequeued_bytes(payload.len() as u64, &q_cons, true);
            count += 1;
        }
        count
    });
    const TOTAL: usize = 2_000;
    for i in 0..TOTAL {
        let len = (i % 257) + 1;
        assert!(send_with_queued_bytes(&tx_conc, vec![0xAAu8; len], &queued, true));
    }
    drop(tx_conc);
    assert_eq!(consumer.join().unwrap(), TOTAL);
    assert_eq!(queued.load(Ordering::Acquire), 0);
}

#[test]
fn driver_nocache_heaps_splits_0x404_and_0x204_from_unclassified_other_and_tracks_d3d12_heaps() {
    assert!(is_driver_nocache_or_wc_protect(0x404)); // PAGE_READWRITE | PAGE_WRITECOMBINE
    assert!(is_driver_nocache_or_wc_protect(0x204)); // PAGE_READWRITE | PAGE_NOCACHE
    assert!(!is_driver_nocache_or_wc_protect(0x04)); // PAGE_READWRITE

    let regions = vec![
        VaRegionInput {
            base: 0x1000_0000,
            alloc_base: 0x1000_0000,
            size: 10 << 20, // 10 MiB WC driver heap (0x404)
            is_commit: true,
            kind: VaKind::Private,
            protect: 0x404,
        },
        VaRegionInput {
            base: 0x2000_0000,
            alloc_base: 0x2000_0000,
            size: 6 << 20, // 6 MiB NC driver heap (0x204)
            is_commit: true,
            kind: VaKind::Private,
            protect: 0x204,
        },
        VaRegionInput {
            base: 0x3000_0000,
            alloc_base: 0x3000_0000,
            size: 4 << 20, // 4 MiB normal RW unclassified process/driver heap (0x04)
            is_commit: true,
            kind: VaKind::Private,
            protect: 0x04,
        },
    ];
    let part = partition_va_regions(&regions, &KnownOwnerRanges::default(), &HashSet::new(), None);
    assert_eq!(part.va_commit_private_bytes, 20 << 20);
    assert_eq!(part.committed_by_owner[OwnerId::DriverNocacheHeaps as usize], 16 << 20);
    assert_eq!(part.committed_by_owner[OwnerId::DriverOrHeapOther as usize], 4 << 20);
    assert_eq!(part.intervals.owner_of(0x1000_1000), OwnerId::DriverNocacheHeaps);
    assert_eq!(part.intervals.owner_of(0x2000_1000), OwnerId::DriverNocacheHeaps);
    assert_eq!(part.intervals.owner_of(0x3000_1000), OwnerId::DriverOrHeapOther);
    // Strict conservation: disjoint split equals total private VA commit with zero double-counting.
    assert_eq!(
        part.committed_by_owner[OwnerId::DriverNocacheHeaps as usize]
            + part.committed_by_owner[OwnerId::DriverOrHeapOther as usize],
        part.va_commit_private_bytes
    );
    // Remaining `other_commit_pct` counts ONLY unclassified cached private memory (4 / 20 = 20%).
    assert!((part.other_commit_pct().unwrap() - 20.0).abs() < 1e-9);
    assert_eq!(part.top_other_bases.len(), 1);
    assert_eq!(part.top_other_bases[0].alloc_base, 0x3000_0000);

    // Tracked D3D12 heaps extraction from `memory_report::Part` sums D3D12 objects without
    // double-counting UMA windows or sparse CPU copy.
    use crate::hle::d3d12x::memory_report::{Kind, Part};
    let parts = vec![
        Part { owner: "UMA window", kind: Kind::Commit, bytes: 4096 << 20 },
        Part { owner: "UMA window", kind: Kind::NonLocal, bytes: 4096 << 20 },
        Part { owner: "sparse CPU copy", kind: Kind::Commit, bytes: 512 << 20 },
        Part { owner: "target pages", kind: Kind::Video, bytes: 100 << 20 },
        Part { owner: "target slack incl cooling", kind: Kind::Video, bytes: 20 << 20 },
        Part { owner: "arenas", kind: Kind::Video, bytes: 64 << 20 },
        Part { owner: "sparse tiles", kind: Kind::Video, bytes: 200 << 20 },
        Part { owner: "tracked committed sampled textures", kind: Kind::Video, bytes: 300 << 20 },
        Part { owner: "small-texture heaps", kind: Kind::Video, bytes: 32 << 20 },
        Part { owner: "L0 spilled textures", kind: Kind::NonLocal, bytes: 48 << 20 },
        Part { owner: "texture upload staging", kind: Kind::NonLocal, bytes: 16 << 20 },
    ];
    let heaps = D3d12TrackedHeaps::from_memory_report_parts(&parts);
    assert_eq!(heaps.vram_target_pools_bytes, 120 << 20);
    assert_eq!(heaps.vram_arenas_bytes, 64 << 20);
    assert_eq!(heaps.sparse_pools_bytes, 200 << 20);
    assert_eq!(heaps.placed_and_committed_bytes, 332 << 20);
    assert_eq!(heaps.non_local_fallback_bytes, 64 << 20);
    assert_eq!(heaps.pools_and_arenas_bytes(), 384 << 20);
    assert_eq!(heaps.total_bytes(), 780 << 20);
    assert!(!DRIVER_OR_HEAP_SPLIT_NOTE.is_empty());
}

#[test]
fn ws_watch_defaults_to_large_buffer_and_adaptive_cadence() {
    let st = WsWatchState::new();
    assert_eq!(st.buffer_entries, DEFAULT_WS_WATCH_ENTRIES);
    assert!(st.buffer_entries >= 65_536);

    assert_eq!(next_ws_watch_sleep_ms(0, true, WS_WATCH_IDLE_POLL_MS), WS_WATCH_MIN_POLL_MS);
    assert_eq!(next_ws_watch_sleep_ms(50, false, WS_WATCH_IDLE_POLL_MS), WS_WATCH_ACTIVE_POLL_MS);
    assert_eq!(next_ws_watch_sleep_ms(0, false, WS_WATCH_MIN_POLL_MS), WS_WATCH_ACTIVE_POLL_MS);
    assert_eq!(next_ws_watch_sleep_ms(0, false, WS_WATCH_ACTIVE_POLL_MS), WS_WATCH_IDLE_POLL_MS);
}

#[test]
fn etw_sidecar_requires_matching_run_id_when_env_run_id_is_set() {
    let dir = temp_test_dir("etw-require-run-id");
    let _cleanup = DirCleanup(dir.clone());
    let sidecar_path = dir.join(ETW_SIDECAR_FILE_NAME);

    let strict_id = resolve_run_identity(Some("explicit-run-42"), 4242, 1_700_000_500, 123);
    assert!(strict_id.require_run_id);
    assert_eq!(strict_id.run_id, "explicit-run-42");

    let relaxed_id = resolve_run_identity(None, 4242, 1_700_000_500, 123);
    assert!(!relaxed_id.require_run_id);

    let blank_env_id = resolve_run_identity(Some("   "), 4242, 1_700_000_500, 123);
    assert!(!blank_env_id.require_run_id);

    let write_sidecar = |run_id: Option<&str>| {
        let sc = EtwHardFaultsSidecar {
            status: "captured".to_string(),
            run_id: run_id.map(str::to_string),
            target_pid: Some(4242),
            started_at_unix_s: Some(1_700_000_500),
            pagefile_hard_faults: Some(3),
            ..EtwHardFaultsSidecar::default()
        };
        std::fs::write(&sidecar_path, serde_json::to_string_pretty(&sc).unwrap()).unwrap();
    };

    // 1. Missing `run_id` in sidecar MUST be rejected when `UCL_RAM_RUN_ID` is set (`require_run_id == true`),
    //    even though PID and timestamp match exactly!
    write_sidecar(None);
    assert!(
        load_etw_sidecar(&dir, &strict_id).is_none(),
        "missing run_id must be rejected when UCL_RAM_RUN_ID is configured"
    );
    //    (When `UCL_RAM_RUN_ID` is NOT set, absent run_id still falls back to PID + timestamp.)
    assert!(load_etw_sidecar(&dir, &relaxed_id).is_some());

    // 2. Blank `run_id` is rejected in strict mode.
    write_sidecar(Some("   "));
    assert!(load_etw_sidecar(&dir, &strict_id).is_none());

    // 3. Mismatched `run_id` is rejected in strict mode.
    write_sidecar(Some("other-run-99"));
    assert!(load_etw_sidecar(&dir, &strict_id).is_none());

    // 4. Exact matching `run_id` + PID + timestamp is accepted in strict mode.
    write_sidecar(Some("explicit-run-42"));
    let loaded = load_etw_sidecar(&dir, &strict_id).expect("exact run_id must load");
    assert_eq!(loaded.run_id.as_deref(), Some("explicit-run-42"));
    assert_eq!(loaded.pagefile_hard_faults, Some(3));
}

#[test]
fn ws_watch_cpu_ms_and_l0_spill_bytes_serialize_cleanly() {
    #[cfg(windows)]
    {
        let cpu_ms = super::win32::current_thread_cpu_ms()
            .expect("GetThreadTimes(GetCurrentThread()) must succeed on Windows");
        assert!(cpu_ms.is_finite() && cpu_ms >= 0.0);
    }

    let report = RamReport {
        version: 1,
        run_id: "run-ws-cpu-test".to_string(),
        pid: 7777,
        started_at_unix_s: 1_700_000_900,
        reason: "ws_watch_cpu_test".to_string(),
        uptime_s: 12.5,
        ws_watch: super::report::WsWatchReport {
            enabled: true,
            available: true,
            observed_events: Some(42),
            lost_events: Some(0),
            overflow_polls: Some(0),
            coverage_ratio: Some(1.0),
            total_initial_ws_addition_pages: Some(42),
            total_evicted_refault_known_resident_pages: Some(0),
            evicted_refault_bytes_per_min: Some(0.0),
            ws_watch_cpu_ms: Some(12.375),
        },
        verdict: super::report::RamVerdict {
            status: "partial".to_string(),
            l0_spill_bytes_total_mb: Some(64.0),
            l0_fallback_placed_mb: Some(1418.5),
            ..super::report::RamVerdict::default()
        },
        ..RamReport::default()
    };

    let json = serde_json::to_string_pretty(&report).expect("serialize RamReport");
    assert!(
        json.contains("\"ws_watch_cpu_ms\": 12.375"),
        "expected ws_watch_cpu_ms field in JSON: {json}"
    );
    assert!(
        json.contains("\"l0_spill_bytes_total_mb\": 64.0"),
        "expected l0_spill_bytes_total_mb field in JSON: {json}"
    );
    assert!(
        json.contains("\"l0_fallback_placed_mb\": 1418.5"),
        "expected l0_fallback_placed_mb field in JSON: {json}"
    );
    let parsed: RamReport = serde_json::from_str(&json).expect("deserialize RamReport");
    assert_eq!(parsed, report);

    // Backwards compatibility: legacy JSON omitting `l0_fallback_placed_mb` deserializes as `None`.
    let legacy_json: String = json
        .lines()
        .filter(|line| !line.contains("\"l0_fallback_placed_mb\""))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!legacy_json.contains("l0_fallback_placed_mb"));
    let legacy_parsed: RamReport =
        serde_json::from_str(&legacy_json).expect("deserialize legacy RamReport");
    assert_eq!(legacy_parsed.verdict.l0_spill_bytes_total_mb, Some(64.0));
    assert_eq!(legacy_parsed.verdict.l0_fallback_placed_mb, None);

    let verdict_line = format_verdict_line(&report);
    assert!(
        verdict_line.contains("l0_spill=64.0MB"),
        "expected l0_spill metric on verdict line: {verdict_line}"
    );
    assert!(
        verdict_line.contains("l0_fallback=1418.5MB"),
        "expected l0_fallback metric on verdict line: {verdict_line}"
    );
}

#[test]
fn bvh_walk_cache_peak_mb_serializes_roundtrips_and_defaults_none_on_legacy_json() {
    let report = RamReport {
        version: 1,
        run_id: "run-bvh-cache-test".to_string(),
        pid: 8888,
        started_at_unix_s: 1_700_001_000,
        reason: "bvh_cache_test".to_string(),
        uptime_s: 15.0,
        verdict: super::report::RamVerdict {
            status: "measured".to_string(),
            bvh_walk_cache_peak_mb: Some(64.5),
            ..super::report::RamVerdict::default()
        },
        ..RamReport::default()
    };

    let json = serde_json::to_string_pretty(&report).expect("serialize RamReport");
    assert!(
        json.contains("\"bvh_walk_cache_peak_mb\": 64.5"),
        "expected bvh_walk_cache_peak_mb field in JSON: {json}"
    );
    let parsed: RamReport = serde_json::from_str(&json).expect("deserialize RamReport");
    assert_eq!(parsed, report);

    // Legacy JSON omitting `bvh_walk_cache_peak_mb` must deserialize with default `None`.
    let legacy_json: String = json
        .lines()
        .filter(|line| !line.contains("\"bvh_walk_cache_peak_mb\""))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!legacy_json.contains("bvh_walk_cache_peak_mb"));
    let legacy_parsed: RamReport =
        serde_json::from_str(&legacy_json).expect("deserialize legacy RamReport");
    assert_eq!(legacy_parsed.verdict.bvh_walk_cache_peak_mb, None);

    let verdict_line = format_verdict_line(&report);
    assert!(
        verdict_line.contains("bvh_cache=64.5MB"),
        "expected bvh_cache metric on verdict line: {verdict_line}"
    );

    let legacy_verdict_line = format_verdict_line(&legacy_parsed);
    assert!(
        legacy_verdict_line.contains("bvh_cache=nullMB"),
        "expected null bvh_cache metric on legacy verdict line: {legacy_verdict_line}"
    );

    #[cfg(windows)]
    {
        let uma_before = crate::gpu::uma::existing().is_some();
        let avail_mb = super::cached_avail_phys_mb();
        assert!(avail_mb.is_some(), "cached_avail_phys_mb must succeed on Windows");
        assert_eq!(
            uma_before,
            crate::gpu::uma::existing().is_some(),
            "cached_avail_phys_mb must never initialize UMA"
        );
    }
}

#[test]
fn monotonic_u32_ignores_small_backward_jitter_while_handling_true_wraparound() {
    // Delayed out-of-order / backward jitter sequence 50001 -> 50000 -> 50002 must yield
    // total delta +1 (never +2^32 and never double-counting +2 by lowering last_raw).
    let mut jitter = MonotonicU32::new();
    assert_eq!(jitter.update(50_001), 0);
    assert_eq!(jitter.update(50_000), 0);
    assert_eq!(jitter.total_since_start(), Some(0));
    assert_eq!(jitter.process_total(), Some(50_001));
    assert_eq!(jitter.update(50_002), 1);
    assert_eq!(jitter.total_since_start(), Some(1));
    assert_eq!(jitter.process_total(), Some(50_002));

    // Repeated / larger backward jitter below 2^31 keeps the high-water mark intact.
    assert_eq!(jitter.update(49_000), 0);
    assert_eq!(jitter.update(50_001), 0);
    assert_eq!(jitter.update(50_002), 0);
    assert_eq!(jitter.update(50_005), 3);
    assert_eq!(jitter.total_since_start(), Some(4));
    assert_eq!(jitter.process_total(), Some(50_005));

    // Genuine u32 wraparound: 0xFFFF_FFF0 -> 0x10 (+32).
    let mut wrap = MonotonicU32::new();
    assert_eq!(wrap.update(0xFFFF_FFF0), 0);
    assert_eq!(wrap.update(0x10), 32);
    assert_eq!(wrap.total_since_start(), Some(32));
    assert_eq!(wrap.process_total(), Some(u64::from(0xFFFF_FFF0u32) + 32));

    // Backward jitter right after wraparound is also ignored without double-counting.
    assert_eq!(wrap.update(0x0E), 0);
    assert_eq!(wrap.update(0x15), 5);
    assert_eq!(wrap.total_since_start(), Some(37));
    assert_eq!(wrap.process_total(), Some(u64::from(0xFFFF_FFF0u32) + 37));
}

#[test]
fn paging_state_rejects_out_of_order_commits_and_repeated_final_flush_is_idempotent() {
    let sp = |hf: u32| {
        Some(super::win32::SystemProcessSample {
            pid: 4242,
            hard_fault_count: hf,
            ..Default::default()
        })
    };

    // 1. Delayed out-of-order commit sequence 50001 -> (delayed 50000) -> 50002 yields +1.
    let mut ps = super::PagingState::default();
    assert!(ps.commit_sample(super::PagingSample {
        seq: 2,
        uptime_s: 61.0,
        sys_proc: sp(50_001),
        pmc: None,
    }));
    // Stale sample with lower sequence (and lower raw count + timestamp) is dropped completely.
    assert!(!ps.commit_sample(super::PagingSample {
        seq: 1,
        uptime_s: 60.0,
        sys_proc: sp(50_000),
        pmc: None,
    }));
    assert_eq!(ps.hard_faults.total_since_start(), Some(0));
    assert_eq!(ps.hard_faults.process_total(), Some(50_001));
    assert!(ps.commit_sample(super::PagingSample {
        seq: 3,
        uptime_s: 63.0,
        sys_proc: sp(50_002),
        pmc: None,
    }));
    assert_eq!(ps.hard_faults.total_since_start(), Some(1));
    assert_eq!(ps.hard_faults.process_total(), Some(50_002));
    assert!((ps.hard_faults_per_s_peak.unwrap() - 0.5).abs() < 1e-9);
    assert!((ps.hard_faults_per_s_steady.unwrap() - 0.5).abs() < 1e-9);

    // Even if an in-order sequence observes transient backward OS jitter, MonotonicU32 guards it.
    assert!(ps.commit_sample(super::PagingSample {
        seq: 4,
        uptime_s: 65.0,
        sys_proc: sp(50_001),
        pmc: None,
    }));
    assert_eq!(ps.hard_faults.total_since_start(), Some(1));
    assert!((ps.hard_faults_per_s_peak.unwrap() - 0.5).abs() < 1e-9);
    assert!(ps.commit_sample(super::PagingSample {
        seq: 5,
        uptime_s: 67.0,
        sys_proc: sp(50_003),
        pmc: None,
    }));
    assert_eq!(ps.hard_faults.total_since_start(), Some(2));

    // Genuine wraparound 0xFFFF_FFF0 -> 0x10 (+32) still works through PagingState.
    let mut wrap_ps = super::PagingState::default();
    assert!(wrap_ps.commit_sample(super::PagingSample {
        seq: 1,
        uptime_s: 60.0,
        sys_proc: sp(0xFFFF_FFF0),
        pmc: None,
    }));
    assert!(wrap_ps.commit_sample(super::PagingSample {
        seq: 2,
        uptime_s: 62.0,
        sys_proc: sp(0x10),
        pmc: None,
    }));
    assert_eq!(wrap_ps.hard_faults.total_since_start(), Some(32));
    assert!((wrap_ps.hard_faults_per_s_steady.unwrap() - 16.0).abs() < 1e-9);

    // 2. Repeated final flushes and post-final snapshots/ticks are strictly idempotent and keep
    //    `ram-report.json` identical to the first finalized verdict report.
    let dir = temp_test_dir("repeated-final-flush");
    let _cleanup = DirCleanup(dir.clone());
    let report_path = dir.join(REPORT_FILE_NAME);
    let state = std::sync::Mutex::new(super::SamplerState::new(
        Switches {
            paging: true,
            ..Switches::all_off()
        },
        dir,
    ));

    let snap = super::flush_state(&state, "snapshot", false, false).expect("snapshot flush");
    assert_eq!(snap.reason, "snapshot");
    let first_final =
        super::flush_state(&state, "run_seconds", true, false).expect("first final flush");
    assert_eq!(first_final.reason, "run_seconds");
    let raw1 = std::fs::read_to_string(&report_path).expect("ram-report.json after first final");
    // (the text, not the parsed report: a parsed fraction can differ from the written one in its
    // last bit)
    assert_eq!(raw1.trim_end(), serde_json::to_string_pretty(&first_final).unwrap());

    // Advance wall clock, then invoke repeated final flush, late snapshot, and late run_tick.
    std::thread::sleep(std::time::Duration::from_millis(15));
    let second_final =
        super::flush_state(&state, "end_title", true, false).expect("second final flush");
    assert_eq!(second_final, first_final);
    let late_snap =
        super::flush_state(&state, "late_snapshot", false, false).expect("post-final snapshot");
    assert_eq!(late_snap, first_final);
    super::run_tick(&state, 4);

    let raw2 = std::fs::read_to_string(&report_path).expect("ram-report.json after repeats");
    assert_eq!(raw2, raw1, "repeated final flush / late tick must not overwrite final JSON");
    assert_eq!(
        state.lock().unwrap().finalized_report.as_ref(),
        Some(&first_final)
    );
}
